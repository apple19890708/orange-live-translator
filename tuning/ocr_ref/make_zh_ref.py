"""用中文剪輯影片「燒在畫面上的繁中字幕」做翻譯的中文答案（給 eval_translation.py 的 zh_ocr 組）。

  .venv\\Scripts\\python.exe -X utf8 tuning\\ocr_ref\\make_zh_ref.py <YouTube 網址> [--name 主播名]

OCR 模型：RapidOCR（`rapidocr_onnxruntime`）＋作者 Hugging Face `SWHL/RapidOCR` 的
`PP-OCRv4/ch_PP-OCRv4_rec_server_infer.onnx`（伺服器版辨識，90.5MB，11-26 使用者同意下載）。

已知限制（11-26 在 `PmYe22A0ssg` 抽查）：
- 模型以簡體為主：會輸出簡體字（没、们、来），評分時 chrF 會先轉成繁體，所以不影響。
- 字典缺部分繁體字（麼、獅、説 等），讀到會直接漏掉；「什」後面補「麼」。
- 約 1/4 的句子有錯字或漏字（多半一兩個字），**只能當同一批影片、不同設定之間的相對比較**。

步驟：
1. 用 make_ref.py 的 download() 下載 360p 影像＋聲音到 `cache/nightly/`（處理完刪除）。
2. 每 0.5 秒一張畫面，取下方 70%～97%；字幕區和上一張差很多才重新 OCR。
3. 只留字最大的那一行（字幕），信心 < 0.8 的框不要；連續相同的文字合併成一句（start～end）。
4. 輸出到 `tuning/benchmark/zh_ocr/`：`<id>.pcm`、`<id>.ref.json`（start、end、text）、`<id>.meta.json`。
"""
from __future__ import annotations

import argparse
import difflib
import json
import re
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / "src"))

from make_ref import CACHE, download, iter_frames  # noqa: E402

OUT = ROOT / "tuning" / "benchmark" / "zh_ocr"
REPO, REC = "SWHL/RapidOCR", "PP-OCRv4/ch_PP-OCRv4_rec_server_infer.onnx"
BAND = (0.70, 0.97)
STEP = 0.5
THREADS = 8   # 不限制的話會用滿全部執行緒，兩部一起跑會互搶而慢 3～12 倍（12-24）
_HAN = re.compile(r"[一-鿿]")


def build_ocr():
    from huggingface_hub import hf_hub_download
    import onnxruntime as ort
    from rapidocr_onnxruntime import RapidOCR

    rec = hf_hub_download(REPO, REC)
    ocr = RapidOCR(rec_model_path=rec, intra_op_num_threads=THREADS)
    # 12-24：這個辨識模型會算到「極小數」，處理器算這種數慢好幾倍；當成 0 之後讀字快約 3 倍，結果與信心分數完全相同
    so = ort.SessionOptions()
    so.intra_op_num_threads, so.log_severity_level = THREADS, 3
    so.add_session_config_entry("session.set_denormal_as_zero", "1")
    ocr.text_rec.session.session = ort.InferenceSession(rec, so, providers=["CPUExecutionProvider"])
    return ocr


def read_line(ocr, img: np.ndarray, min_score: float = 0.8) -> str:
    """畫面下方最大的那一行字。"""
    res, _ = ocr(img)
    items = [(b, t) for b, t, s in (res or []) if s >= min_score]
    if not items:
        return ""
    hs = [abs(b[2][1] - b[0][1]) for b, _ in items]
    mh = max(hs)
    if mh <= 0:  # 偶爾整框高度是 0（12-15 H0b0PC7m9yg），當作沒讀到字
        return ""
    keep = [(b, t) for (b, t), h in zip(items, hs) if h >= mh * 0.7]
    keep.sort(key=lambda x: (round(x[0][0][1] / mh), x[0][0][0]))
    return fix("".join(t for _, t in keep))


_KANA = re.compile(r"[ぁ-んァ-ヶ]")
# 字幕前面的說話者小圖示、標籤會讀成「#LLh-」「(FREE」這類字，去掉（11-26 抽查 i7yW0cljAoE）
_PREFIX = re.compile(r"^(?:[#＃]\s*(?:LLh?)?[-\s]*|\(FREE\s*|[：:]\s*)")


def fix(t: str) -> str:
    t = t.replace("·", "，").strip(" ·.、")
    t = re.sub(r"什(?![麼么麽])", "什麼", t)   # 字典沒有「麼」，讀到會漏掉
    t = re.sub(r"[#＃]\s*(?:LLh?)?-?", "", t)   # 句子中間也會出現
    t = re.sub(r"OUT\s*(?:KEE\s*I?)?", "", t)   # 百灯キョーコ的說話者圖示（11-27 抽查 Ux8VXZrxptw）
    return _PREFIX.sub("", t).strip()


# 畫面上一直在跑的計數器（訂閱數 2,002,021、倒數 1:23:45）會和字幕讀成同一行（12-14，LaWrN2yjX-0）
_COUNTER = re.compile(r"\d{1,3}(?:[,，.]\d{3}){2}|\d{1,2}[:：]\d{2}(?:[:：]\d{2})?")
_TAIL = re.compile(r"[,，.:：]*\d[\d,，.:：]*[^\w\s」』）)]?$")


def drop_counter(lines: list[dict], share: float = 0.2, near: int = 8) -> list[dict]:
    """行尾的計數器去掉。整部至少兩成的行尾有完整計數器才動手；只讀到後幾碼的，要和前後幾行的計數器接近才算，
    句子自己的數字（「如果是486」）留著。"""
    full = []
    for ln in lines:
        m = _TAIL.search(ln["text"])
        c = _COUNTER.search(m.group()) if m else None
        full.append(re.sub(r"\D", "", c.group()) if c else "")
    if sum(map(bool, full)) < max(5, len(lines) * share):
        return lines

    def is_counter(i: int, tail: str) -> bool:
        if full[i]:
            return True
        d = re.sub(r"\D", "", tail)
        if re.search(r"\d[,，.:：]\d{2}", tail) or (d.startswith("0") and len(d) >= 3):
            return True
        for v in filter(None, full[max(0, i - near):i + near + 1]):
            if abs(int(v[-len(d):]) - int(d)) <= 15 or (len(d) <= 2 and d in v[-3:]):
                return True
        return False

    out: list[dict] = []
    for i, ln in enumerate(lines):
        m = _TAIL.search(ln["text"])
        t = ln["text"][:m.start()] if m and is_counter(i, m.group()) else ln["text"]
        if t != ln["text"] and out and out[-1]["text"] == t and ln["start"] - out[-1]["end"] < 0.1:
            out[-1] = {**out[-1], "end": ln["end"]}   # 只差計數器而被拆成兩句的，接回來
        else:
            out.append({**ln, "text": t})
    return out


def clean(lines: list[dict]) -> list[dict]:
    """去掉標籤前綴；有假名的是遊戲畫面的日文（選單、實況欄），不是字幕。"""
    out = []
    for ln in drop_counter(lines):
        t = fix(ln["text"])
        if _KANA.search(t) or len(_HAN.findall(t)) < 2:
            continue
        out.append({**ln, "text": t})
    return out


def read_video(video: Path, ocr) -> list[dict]:
    lines: list[dict] = []
    prev_band, prev_text = None, ""
    for t, fr in iter_frames(video, STEP):
        h = fr.shape[0]
        band = fr[int(h * BAND[0]):int(h * BAND[1])]
        small = band[::4, ::4].astype(np.int16)
        if prev_band is not None and np.mean(np.abs(small - prev_band)) < 3:
            text = prev_text   # 畫面幾乎沒變：沿用上一張
        else:
            text = read_line(ocr, band[:, :, ::-1].copy())
        prev_band, prev_text = small, text
        if len(_HAN.findall(text)) < 2:
            continue
        if lines and lines[-1]["end"] >= t - STEP - 0.01 and _same(lines[-1]["text"], text):
            lines[-1]["end"] = round(t + STEP, 2)
            lines[-1]["_seen"].append(text)
            continue
        lines.append({"start": round(t, 2), "end": round(t + STEP, 2), "text": text, "_seen": [text]})
    out = []
    for ln in lines:
        if ln["end"] - ln["start"] < 0.9:   # 只出現一張的多半是轉場、雜訊
            continue
        best = max(set(ln["_seen"]), key=ln["_seen"].count)   # 同一句讀到最多次的寫法
        out.append({"start": ln["start"], "end": ln["end"], "text": best})
    # 頻道片頭的店名看板（符咪燒肉屋）不是字幕
    out = [ln for ln in out if "符咪" not in ln["text"]]
    return clean(drop_overlays(out))


def _same(a: str, b: str) -> bool:
    return a == b or difflib.SequenceMatcher(None, a, b).ratio() >= 0.8


def drop_overlays(lines: list[dict], times: int = 5) -> list[dict]:
    """整部出現很多次的同一行（頻道名、看板）不是字幕。"""
    from collections import Counter

    c = Counter(ln["text"] for ln in lines)
    return [ln for ln in lines if c[ln["text"]] < times]


def main() -> None:
    ap = argparse.ArgumentParser(description="燒在畫面上的繁中字幕 → 翻譯的中文答案")
    ap.add_argument("url", nargs="?")
    ap.add_argument("--reclean", action="store_true", help="只重新清理已有的 ref.json（不重新 OCR）")
    ap.add_argument("--name", default="")
    ap.add_argument("--keep-video", action="store_true")
    ap.add_argument("--train", action="store_true",
                    help="存到 tuning/train_data/zh/（翻譯範例與將來的訓練資料），不放進評分組")
    ap.add_argument("--local", action="store_true",
                    help="影音已經在 cache/nightly/：完全不連 YouTube，網址只用來取影片編號；標題用 --title 給")
    ap.add_argument("--title", default="")
    args = ap.parse_args()
    out = ROOT / "tuning" / "train_data" / "zh" if args.train else OUT
    if args.reclean:
        for f in sorted(out.glob("*.ref.json")):
            old = json.loads(f.read_text(encoding="utf-8"))
            new = clean(old)
            f.write_text(json.dumps(new, ensure_ascii=False, indent=0), encoding="utf-8")
            m = f.with_name(f.name.replace(".ref.json", ".meta.json"))
            meta = json.loads(m.read_text(encoding="utf-8"))
            meta["lines"] = len(new)
            m.write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
            print(f"{f.name}: {len(old)} → {len(new)} 句")
        return

    if args.local:
        v = re.split(r"v=|/", args.url)[-1].split("&")[0]
        video, audio_file = CACHE / f"{v}.video.mp4", CACHE / f"{v}.audio.m4a"
        info = {"id": v, "title": args.title, "webpage_url": args.url}
    else:
        video, audio_file, info = download(args.url, 360)   # 手冊同意的是 360p
    vid = info["id"]
    print(f"[zh-ocr] {vid}：{info.get('title', '')}", flush=True)
    from live_translator.audio.file_source import load_audio

    audio = load_audio(str(audio_file or video))
    out.mkdir(parents=True, exist_ok=True)
    (np.clip(audio, -1, 1) * 32767).astype("<i2").tofile(out / f"{vid}.pcm")
    lines = read_video(video, build_ocr())
    (out / f"{vid}.ref.json").write_text(json.dumps(lines, ensure_ascii=False, indent=0), encoding="utf-8")
    meta = {"id": vid, "title": info.get("title", ""), "channel": info.get("channel", ""),
            "url": info.get("webpage_url", args.url), "vtuber": args.name,
            "minutes": round(audio.size / 16000 / 60, 1), "lines": len(lines),
            "ocr": f"{REPO}/{REC}"}
    (out / f"{vid}.meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"[zh-ocr] 完成：{len(lines)} 句，{meta['minutes']} 分鐘 → {out}", flush=True)
    if not args.keep_video:
        for p in (video, audio_file):
            if p is not None and p.parent == CACHE:
                p.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
