"""用日本剪輯影片「燒在畫面上的日文字幕」做逐字答案（OCR 模型：Hugging Face kha-white/manga-ocr-base）。

  .venv\\Scripts\\python.exe -X utf8 tuning\\ocr_ref\\make_ref.py <YouTube 網址或影片檔> [--name 主播名]
  .venv\\Scripts\\python.exe -X utf8 tuning\\ocr_ref\\make_ref.py <網址> --band 0.70,0.95   # 字幕位置特殊時手動指定

步驟：
1. 用 yt-dlp 下載 720p 影像＋聲音到 `cache/nightly/`（處理完刪除；`--keep-video` 保留）。
   360p 的字幕字高只有約 40 像素，筆畫多的字（社、員）會糊掉讀錯；720p 才讀得對。
2. 字幕區固定取畫面下方 72%～97%（剪輯頻道幾乎都放這裡；`--band` 可改）。
   曾試過用「0.5 秒內沒動的邊緣」自動找，會被聊天室、靜止的遊戲畫面干擾，抓得太高。
3. 每 0.25 秒一張畫面，字幕區有變化才重新 OCR：
   - 綜藝字幕是「填色＋深色描邊＋白色外框」，直接讀幾乎全錯。取「被深色描邊圍住的區域」＝字的填色，
     轉成白底黑字再讀（反過來：深色字＋淺色外框也試）。
   - 只留字幕那一行（字的大小相近、排在同一列的連通區塊），旁邊的聊天室小字切掉。
   - 整行讀一次、切成幾段讀一次，取信心高的（信心＝逐字機率平均）。
   - 換字幕 0.5 秒後再讀一次，只留 0.5 秒內沒動的區塊（Live2D 的衣服、頭髮貼著字幕時會被當成字）。
4. 連續畫面讀出的文字相近（或一邊包含另一邊：逐字跳出的動畫字幕）就是同一句：
   時間＝第一張到最後一張，文字取「靜止區塊」那次、信心最高的。
   再合併被打斷的同一句、去掉句尾裝飾圖示讀成的雜字（…へく）、去掉整部出現 5 次以上的看板。
5. 輸出到 `tuning/benchmark/ocr/`（格式同 heldout）：
   - `<id>.pcm`：16kHz 單聲道 16 位元
   - `<id>.ja_lines.json`：每句字幕 start、end、text、conf（OCR 信心）
   - `<id>.ja.json`：停頓 2 秒以上就分段的段落（評分用）
   - `<id>.meta.json`：標題、頻道、網址、主播、長度
OCR 也會錯：用 `check_ref.py` 和 Whisper 結果比對抽查後才當答案。
"""
from __future__ import annotations

import argparse
import difflib
import json
import math
import re
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

CACHE = ROOT / "cache" / "nightly"
OUT = ROOT / "tuning" / "benchmark" / "ocr"
MODEL = "kha-white/manga-ocr-base"
STEP = 0.25
DEFAULT_BAND = (0.72, 0.97)   # 剪輯頻道的字幕幾乎都在畫面下方這一段；自動偵測（find_band）會被聊天室、靜止的遊戲畫面干擾


# ---------- 下載 ----------

def download(url: str, height: int = 720) -> tuple[Path, Path | None, dict]:
    """影像、聲音分開下載（不需要 ffmpeg 合併）。"""
    import yt_dlp

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    import yt_gate

    yt_gate.before_download()   # 一天最多 3 部、隔 2 小時，避免被 YouTube 擋（12-25）
    CACHE.mkdir(parents=True, exist_ok=True)
    base = {"quiet": True, "noplaylist": True, "no_warnings": True, "noprogress": True, **yt_gate.YDL_SLEEP}
    try:
        with yt_dlp.YoutubeDL({**base, "format": f"bv*[height<={height}][ext=mp4]/bv*[height<={height}]",
                               "outtmpl": str(CACHE / "%(id)s.video.%(ext)s")}) as y:
            info = y.extract_info(url, download=True)
            video = Path(y.prepare_filename(info))
        with yt_dlp.YoutubeDL({**base, "format": "ba[ext=m4a]/ba", "outtmpl": str(CACHE / "%(id)s.audio.%(ext)s")}) as y:
            audio = Path(y.prepare_filename(y.extract_info(url, download=True)))
    except yt_dlp.utils.DownloadError:
        yt_gate.refused()   # 4 小時後才能再試
        raise
    return video, audio, info


# ---------- 畫面 ----------

def iter_frames(path: Path, step: float):
    """每 step 秒一張彩色畫面。"""
    import av

    with av.open(str(path)) as c:
        s = c.streams.video[0]
        s.thread_type = "AUTO"
        nxt = 0.0
        for f in c.decode(s):
            if f.time is None or f.time + 1e-6 < nxt:
                continue
            while nxt <= f.time:
                nxt += step
            yield float(f.time), f.to_ndarray(format="rgb24")


# ---------- 字幕那一行 ----------

def fill_mask(band: np.ndarray, ring: str, thr: int, gray: bool = False) -> np.ndarray:
    """被描邊圍住的區域＝字的填色。ring="dark"：深色描邊圍住淺色字；"light"：淺色外框圍住深色字。
    和畫面邊緣相連的區域是背景（或字外面那一圈白框），去掉。
    亮度預設用 HSV 的 V（紅色描邊、粉紅填色分得開）；gray=True 用灰階（藍底白字：藍色的 V 很高、灰階很暗）。"""
    import cv2

    v = cv2.cvtColor(band, cv2.COLOR_RGB2GRAY) if gray else cv2.cvtColor(band, cv2.COLOR_RGB2HSV)[..., 2]
    wall = (v < thr) if ring == "dark" else (v > thr)
    wall = cv2.dilate(wall.astype(np.uint8), np.ones((2, 2), np.uint8))   # 壓縮會讓描邊斷掉一點點
    n, lab, st, _ = cv2.connectedComponentsWithStats(1 - wall, connectivity=4)
    ok = np.ones(n, bool)
    ok[np.unique(np.concatenate([lab[0], lab[-1], lab[:, 0], lab[:, -1]]))] = False
    ok[st[:, 4] < 6] = False
    return ok[lab] & (wall == 0)


def text_line(mask: np.ndarray, min_h: int, still: np.ndarray | None = None):
    """字幕那一行：先找最大的字所在的那一列，再收進同一列、間距不大的連通區塊（聊天室小字、遠處雜點不收）。
    still：0.5 秒內沒變的像素。字幕是靜止的，Live2D 的衣服、頭髮會晃，大半會動的區塊不算字。
    回傳 (外框 y0, y1, x0, x1, 只留選到的字的遮罩)，找不到回傳 None。"""
    import cv2

    n, lab, st, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    comps = [i for i in range(1, n) if st[i, 4] >= 15]
    if still is not None and comps:
        frac = np.bincount(lab.ravel(), weights=still.ravel().astype(np.float32), minlength=n) / np.maximum(st[:, 4], 1)
        comps = [i for i in comps if frac[i] >= 0.6]
    if not comps:
        return None
    hmax = max(st[i, 3] for i in comps)
    if hmax < min_h:
        return None
    big = [i for i in comps if st[i, 3] >= 0.45 * hmax]
    main = max(big, key=lambda i: st[i, 4])
    cy = st[main, 1] + st[main, 3] / 2
    row = [i for i in big if abs(st[i, 1] + st[i, 3] / 2 - cy) < 0.5 * hmax]
    y0 = min(st[i, 1] for i in row)
    y1 = max(st[i, 1] + st[i, 3] for i in row)
    # 同一列：中心落在這一行裡的區塊（含「ー」「っ」這類小字），左右間距超過 0.7 個字高就斷開
    # （1.5 會把字幕左右的背景雜點也接進來，整行變長、讀錯）
    line = sorted((i for i in comps if y0 <= st[i, 1] + st[i, 3] / 2 <= y1), key=lambda i: st[i, 0])
    groups: list[list[int]] = []
    for i in line:
        if groups and st[i, 0] - max(st[j, 0] + st[j, 2] for j in groups[-1]) <= 0.7 * hmax:
            groups[-1].append(i)
        else:
            groups.append([i])
    g = max(groups, key=lambda grp: sum(st[i, 4] for i in grp if i in big))
    x0 = min(st[i, 0] for i in g)
    x1 = max(st[i, 0] + st[i, 2] for i in g)
    y0 = min(y0, min(st[i, 1] for i in g))
    y1 = max(y1, max(st[i, 1] + st[i, 3] for i in g))
    if x1 - x0 < 1.5 * hmax:     # 一兩個字以下多半是圖示
        return None
    sel = np.zeros(n, bool)
    sel[g] = True
    return y0, y1, x0, x1, sel[lab]


def crop_bw(mask: np.ndarray, box, pad: int) -> np.ndarray:
    y0, y1, x0, x1 = box[:4]
    m = np.zeros((y1 - y0 + 2 * pad, x1 - x0 + 2 * pad), bool)
    m[pad:pad + y1 - y0, pad:pad + x1 - x0] = mask[y0:y1, x0:x1]
    return m


def chunks(m: np.ndarray, ratio: float = 4.0) -> list[np.ndarray]:
    """太長的一行縮成 224×224 會擠壞字：在字與字的空隙切成幾段。"""
    h, w = m.shape
    parts = math.ceil(w / (h * ratio))
    if parts <= 1:
        return [m]
    col = m.sum(axis=0)
    cuts = [0]
    for k in range(1, parts):
        ideal = int(w * k / parts)
        lo, hi = max(cuts[-1] + h // 2, ideal - h // 2), min(w - h // 2, ideal + h // 2)
        if lo >= hi:
            continue
        cuts.append(lo + int(np.argmin(col[lo:hi])))
    cuts.append(w)
    return [m[:, a:b] for a, b in zip(cuts, cuts[1:]) if b - a > 4]


# ---------- OCR ----------

class Ocr:
    def __init__(self, device: str | None = None):
        import torch
        from transformers import AutoTokenizer, ViTImageProcessor, VisionEncoderDecoderModel

        self.torch = torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.proc = ViTImageProcessor.from_pretrained(MODEL)
        # 只用來解碼，不需要 MeCab 斷詞（避免另外安裝 fugashi）
        self.tok = AutoTokenizer.from_pretrained(MODEL, word_tokenizer_type="basic")
        self.model = VisionEncoderDecoderModel.from_pretrained(MODEL).to(self.device).eval()

    def read_many(self, imgs: list[np.ndarray]) -> list[tuple[str, float]]:
        """一批圖：逐字取最可能的字（greedy），信心＝每個字機率的平均（beam search 的分數分不出讀對讀錯）。"""
        from PIL import Image

        if not imgs:
            return []
        ims = [Image.fromarray(i).convert("L").convert("RGB") for i in imgs]
        x = self.proc(ims, return_tensors="pt").pixel_values.to(self.device)
        with self.torch.no_grad():
            out = self.model.generate(x, max_length=64, num_beams=1, do_sample=False,
                                      output_scores=True, return_dict_in_generate=True)
        probs = self.torch.stack([self.torch.softmax(sc.float(), -1).max(-1).values for sc in out.scores], 1)
        res = []
        pad = self.tok.pad_token_id
        for k, seq in enumerate(out.sequences):
            text = self.tok.decode(seq, skip_special_tokens=True)
            # 已經結束的序列後面補的是 pad，不算信心
            toks = seq[1:1 + probs.shape[1]]
            valid = (toks != pad).cpu().numpy()
            p = probs[k].cpu().numpy()[valid[:probs.shape[1]]]
            res.append((post(text), float(p.mean()) if p.size else 0.0))
        return res

    def read(self, img: np.ndarray) -> tuple[str, float]:
        return self.read_many([img])[0]

    def close(self):
        del self.model
        if self.device == "cuda":
            self.torch.cuda.empty_cache()


def bw3(m: np.ndarray) -> np.ndarray:
    v = np.where(m, 0, 255).astype(np.uint8)
    return np.stack([v] * 3, -1)


def candidates(band: np.ndarray, min_h: int, still: np.ndarray | None = None) -> list[list[np.ndarray]]:
    """同一張字幕區的幾種讀法，每種是一串要接起來的圖：
    深色描邊（兩種門檻）× 整行／切段、淺色外框整行。
    兩行的強調字幕只讀到最大那一行（試過一行一行讀再接起來，單行字幕反而讀錯）。"""
    out = []
    pad = max(4, min_h // 3)
    for ring, thr, gray in (("dark", 130, False), ("dark", 170, False), ("light", 200, False), ("dark", 110, True)):
        m = fill_mask(band, ring, thr, gray)
        box = text_line(m, min_h, still)
        if box is None:
            continue
        line = crop_bw(box[4], box, pad)
        out.append([bw3(line)])
        parts = chunks(line)
        if len(parts) > 1 and ring == "dark":
            out.append([bw3(p) for p in parts])
    return out


def ocr_band(ocr: Ocr, band: np.ndarray, min_h: int, still: np.ndarray | None = None) -> tuple[str, float]:
    cands = candidates(band, min_h, still)
    flat = [img for c in cands for img in c]
    reads = ocr.read_many(flat)
    best, k = ("", 0.0), 0
    for c in cands:
        rs = reads[k:k + len(c)]
        k += len(c)
        text = "".join(r[0] for r in rs)
        conf = min(r[1] for r in rs)
        if conf > best[1] and len(JA.findall(text)) >= 2:
            best = (text, conf)
    return best


def post(text: str) -> str:
    """manga-ocr 官方的後處理：去空白、… 統一、半形轉全形。"""
    import unicodedata

    text = "".join(text.split())
    text = text.replace("…", "...")
    text = re.sub("[・.]{2,}", lambda m: (m.end() - m.start()) * ".", text)
    return unicodedata.normalize("NFKC", text).replace("...", "…")


MIN_CONF = 0.85
JA = re.compile(r"[ぁ-んァ-ヺ一-鿿々]")


def _key(t: str) -> str:
    return "".join(JA.findall(t))


def read_video(path: Path, band: tuple[float, float], ocr: Ocr) -> list[dict]:
    """逐張畫面 OCR，連續畫面文字相近的合成一句。"""
    import cv2

    reads: list[tuple[float, str, float, bool]] = []
    prev = None
    last = ("", 0.0, False)
    hist: list[np.ndarray] = []
    lag = max(1, round(0.5 / STEP))
    recheck: float | None = None
    for t, rgb in iter_frames(path, STEP):
        h = rgb.shape[0]
        b = rgb[int(band[0] * h):int(band[1] * h)]
        g = cv2.cvtColor(b, cv2.COLOR_RGB2GRAY).astype(np.int16)
        hist = (hist + [g])[-(lag + 1):]
        small = cv2.resize(b, (160, max(1, round(b.shape[0] * 160 / b.shape[1]))), interpolation=cv2.INTER_AREA)
        small = small.astype(np.int16)
        min_h = max(12, h // 30)
        # 字幕區有變化就重讀（這時還分不出哪裡靜止，先不過濾，時間才準）；
        # 0.5 秒後再讀一次，只留靜止的區塊（去掉 Live2D 衣服、頭髮被當成字）
        if prev is None or np.abs(small - prev).mean() > 2.0:
            last = (*ocr_band(ocr, b, min_h), False)
            recheck = t + 0.5 - 1e-6
        elif recheck is not None and t >= recheck and len(hist) > lag:
            recheck = None
            r = ocr_band(ocr, b, min_h, np.abs(g - hist[0]) < 12)
            if r[0]:
                last = (*r, True)
        prev = small
        reads.append((t, *last))
    groups: list[dict] = []
    for t, text, conf, still in reads:
        k = _key(text)
        if not k:
            continue
        cur = groups[-1] if groups else None
        if cur and t - cur["end"] <= STEP * 2 + 1e-6 and _same_line(cur["key"], k):
            cur["end"] = t + STEP
            cur["reads"].append((text, conf, still))
            if len(k) > len(cur["key"]):
                cur["key"] = k
            continue
        groups.append({"start": t, "end": t + STEP, "key": k, "reads": [(text, conf, still)]})
    out = []
    for gr in groups:
        if len(gr["reads"]) < 2:      # 只出現一張畫面的多半是轉場殘影
            continue
        rs = [r for r in gr["reads"] if r[2]] or gr["reads"]
        longest = max(len(_key(r[0])) for r in rs)
        text, conf, _ = max(rs, key=lambda r: (len(_key(r[0])) >= 0.8 * longest, r[1]))
        if conf < MIN_CONF:
            continue
        out.append({"start": round(gr["start"], 2), "end": round(gr["end"], 2), "text": clean(text),
                    "conf": round(conf, 3)})
    return out


def _same_line(a: str, b: str) -> bool:
    """同一句字幕：文字相近，或一邊包含另一邊（逐字跳出的動畫字幕）。"""
    return a in b or b in a or difflib.SequenceMatcher(None, a, b).ratio() >= 0.5


def drop_overlays(lines: list[dict], times: int = 5) -> list[dict]:
    """同一串文字在整部影片出現很多次＝固定看板（例：「#マリン航海記でトゥイート」「パラレルストーリー」），不是字幕。
    OCR 對看板每次讀得略有不同（アトゥイート／セトゥイート、パラレルスト／ハフレルストー），用相似度數。"""
    key = [_key(ln["text"]) for ln in lines]

    def near(a: str, b: str) -> bool:
        if len(a) < 3 or len(b) < 3:
            return a == b
        return difflib.SequenceMatcher(None, a, b).ratio() >= 0.6

    cnt = [sum(1 for k2 in key if near(k, k2)) for k in key]
    return [ln for ln, n in zip(lines, cnt) if n < times]


def merge_repeats(lines: list[dict], gap: float = 1.5) -> list[dict]:
    """同一句字幕中間被別的畫面打斷（轉場、看板閃過）會切成兩句一樣的：合併。"""
    out: list[dict] = []
    for ln in lines:
        if out and ln["start"] - out[-1]["end"] <= gap and _same_line(_key(out[-1]["text"]), _key(ln["text"])):
            prev = out[-1]
            prev["end"] = ln["end"]
            if len(_key(ln["text"])) > len(_key(prev["text"])) or                     (len(_key(ln["text"])) == len(_key(prev["text"])) and ln["conf"] > prev["conf"]):
                prev["text"], prev["conf"] = ln["text"], ln["conf"]
            continue
        out.append(dict(ln))
    return out


# 句尾的裝飾圖示（汗滴、愛心、角色衣服一角）常被讀成「へ」「く」「ぐ」這類字，接在「…」「!」後面
TRAIL = re.compile(r"(?<=[…!?！？.〜~])[へくぐご«»◆〈〉《》/:]+[、,.]?$")
LEAD = re.compile(r"^[・«»◆/*]+")


def clean(text: str) -> str:
    return LEAD.sub("", TRAIL.sub("", text))


def paragraphs(lines: list[dict], gap: float = 2.0, max_len: float = 120.0) -> list[dict]:
    out: list[dict] = []
    for ln in lines:
        if out and ln["start"] - out[-1]["end"] < gap and ln["end"] - out[-1]["start"] < max_len:
            out[-1]["end"] = ln["end"]
            out[-1]["text"] += ln["text"]
        else:
            out.append({"start": ln["start"], "end": ln["end"], "text": ln["text"]})
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="燒在畫面上的日文字幕 → 逐字答案")
    ap.add_argument("src", help="YouTube 網址或本機影片檔")
    ap.add_argument("--name", default="", help="主播名（寫進 meta）")
    ap.add_argument("--keep-video", action="store_true", help="處理完不刪影片")
    ap.add_argument("--audio", default="", help="本機影片檔沒有聲音時，另外指定聲音檔")
    ap.add_argument("--band", default="", help="手動指定字幕區 y0,y1（佔畫面高度的比例，例 0.75,0.95）")
    ap.add_argument("--height", type=int, default=720, help="下載的畫質")
    ap.add_argument("--train", action="store_true",
                    help="存到 tuning/train_data/ja/（Whisper 訓練資料），不放進評分組")
    args = ap.parse_args()
    out = ROOT / "tuning" / "train_data" / "ja" if args.train else OUT

    if re.match(r"https?://", args.src):
        video, audio_file, info = download(args.src, args.height)
    else:
        video, audio_file = Path(args.src), (Path(args.audio) if args.audio else None)
        info = {"id": video.name.split(".")[0]}
        old = out / f"{info['id']}.meta.json"     # 重跑本機影片：沿用之前下載時記的標題、網址
        if old.exists():
            m = json.loads(old.read_text(encoding="utf-8"))
            info.update(title=m.get("title", ""), channel=m.get("channel", ""), webpage_url=m.get("url", args.src))
    vid = info["id"]
    print(f"[ocr] {vid}：{info.get('title', '')}", flush=True)

    from live_translator.audio.file_source import load_audio

    audio = load_audio(str(audio_file or video))
    out.mkdir(parents=True, exist_ok=True)
    (np.clip(audio, -1, 1) * 32767).astype("<i2").tofile(out / f"{vid}.pcm")

    band = tuple(float(v) for v in args.band.split(",")) if args.band else DEFAULT_BAND
    print(f"[ocr] 字幕區 y={band[0]:.2f}～{band[1]:.2f}（畫面高度比例）", flush=True)
    ocr = Ocr()
    lines = drop_overlays(merge_repeats(read_video(video, band, ocr)))
    ocr.close()
    (out / f"{vid}.ja_lines.json").write_text(json.dumps(lines, ensure_ascii=False, indent=0), encoding="utf-8")
    (out / f"{vid}.ja.json").write_text(json.dumps(paragraphs(lines), ensure_ascii=False, indent=0),
                                        encoding="utf-8")
    meta = {"id": vid, "title": info.get("title", ""), "channel": info.get("channel", ""),
            "url": info.get("webpage_url", args.src), "vtuber": args.name,
            "minutes": round(audio.size / 16000 / 60, 1), "band": [round(band[0], 3), round(band[1], 3)],
            "lines": len(lines)}
    (out / f"{vid}.meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"[ocr] 完成：{len(lines)} 句，{meta['minutes']} 分鐘 → {out}", flush=True)
    if not args.keep_video:
        for p in (video, audio_file):
            if p is not None and p.parent == CACHE:
                p.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
