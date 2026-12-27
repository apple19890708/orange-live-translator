"""用中英雙語剪輯「燒在畫面上的字幕」做英文主播的答案：英文行＝辨識答案，中文行＝翻譯答案（12-07）。

  .venv\\Scripts\\python.exe -X utf8 tuning\\ocr_ref\\make_en_ref.py <影片ID> [<影片ID> ...] --name 主播名

給英文新人組（`tuning/benchmark/newtalent_en/`）用。剪輯頻道「DD烤肉MAN」的【中英字幕】版面：
畫面下方置中，上面一行大字是繁中、下面一行小字是英文原話（12-07 在 `xay2vzkswUk` 確認）。

OCR：RapidOCR 內建模型（安裝時已附，不用下載）。英文幾乎全對，但偶爾把空格吃掉
（andIneededtoconfirm），所以英文評分只比字母和數字（`eval_asr_multi.py` 的英文組）。
中文會混簡體字（没、属），chrF 評分會先轉繁體，不影響。

步驟：
1. 用 yt-dlp 下載 720p 影像＋聲音到 `cache/nightly/`（處理完刪除；`--keep-video` 保留）。
2. 先每 3 秒抽一張整張畫面完整讀字（找字位置＋讀字），找出中文列、英文列的位置（多數在下方，也有在中間偏上的）；
   之後每 0.5 秒一張，只對這兩列直接讀字（快約 40 倍；背景一直在動，「畫面沒變就不讀」省不了）。
3. 找列位置時排除遊戲選單、聊天室：
   - 有 2 個以上漢字、置中、字最大的那一行 → 中文；中文行正下方那一列英文（常被切成好幾個框）→ 英文。
4. 連續畫面讀到相近的中文＝同一句（start～end），讀到最多次的寫法當答案；只出現一張的（<0.9 秒）丟掉。
   英文以中文行切句：同一段時間內讀到的英文取最一致的寫法（背景在動時每張讀出來會略有不同）。
5. 輸出：`<id>.pcm`、`<id>.en_lines.json`（英文每一行）、`<id>.en.json`（停頓 2 秒以上分段，辨識評分用）、
   `<id>.ref.json`（中文每一行，翻譯評分用）、`<id>.meta.json`。
"""
from __future__ import annotations

import argparse
import difflib
import json
import re
import shutil
import subprocess
import sys
from collections import Counter
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / "src"))

from make_ref import CACHE, iter_frames  # noqa: E402

OUT = ROOT / "tuning" / "benchmark" / "newtalent_en"
YTDLP = ROOT / ".venv" / "Scripts" / "yt-dlp.exe"
STEP = 0.5
_HAN = re.compile(r"[一-鿿]")
_LAT = re.compile(r"[A-Za-z]")
_ICON = re.compile(r"^\s*X+\s*")   # 字幕旁的小圖示（南瓜的 ✕ 眼睛）讀成句首的 X（12-07 xay2vzkswUk）


def download(vid: str) -> tuple[Path, Path, dict]:
    """用 yt-dlp 指令下載（12-07：Python 介面下載影像會 403，指令列可以）。"""
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    import yt_gate

    yt_gate.before_download()   # 一天最多 3 部、隔 2 小時，避免被 YouTube 擋（12-25）
    CACHE.mkdir(parents=True, exist_ok=True)
    for kind, fmt in (("video", "bv*[height<=720][ext=mp4]/bv*[height<=720]"), ("audio", "ba[ext=m4a]/ba")):
        subprocess.run([str(YTDLP), "-q", "--no-warnings", *yt_gate.CLI_SLEEP, "-f", fmt, "--write-info-json",
                        "-o", str(CACHE / f"%(id)s.{kind}.%(ext)s"), "--", vid], check=False)
        if not any(p.suffix in (".mp4", ".webm", ".m4a", ".opus") for p in CACHE.glob(f"{vid}.{kind}.*")):
            yt_gate.refused()   # 4 小時後才能再試
            raise SystemExit(f"{vid} 下載失敗，4 小時後才能再試")
    video = next(p for p in CACHE.glob(f"{vid}.video.*") if p.suffix in (".mp4", ".webm"))
    audio = next(p for p in CACHE.glob(f"{vid}.audio.*") if p.suffix in (".m4a", ".webm", ".opus"))
    info = json.loads((CACHE / f"{vid}.audio.info.json").read_text(encoding="utf-8"))
    return video, audio, info


def split_lines(res, width: int) -> tuple[str, str, tuple | None]:
    """OCR 結果 → （中文行, 英文行, 兩列的位置）。中文行要置中；英文行是中文行正下方那一列（常被切成好幾個框）。"""
    boxes = []
    for b, t, s in res or []:
        if s < 0.8:
            continue
        x0, x1 = min(p[0] for p in b), max(p[0] for p in b)
        y0, y1 = min(p[1] for p in b), max(p[1] for p in b)
        boxes.append((y0, y1, x0, x1, t))
    zh = [b for b in boxes if len(_HAN.findall(b[4])) >= 2 and abs((b[2] + b[3]) / 2 - width / 2) < width * 0.25]
    if not zh:   # 英文行一定跟著中文行（單獨的英文多半是遊戲畫面）
        return "", "", None
    top = max(zh, key=lambda b: b[1] - b[0])   # 字最大的那一行
    row = sorted([b for b in boxes if _HAN.search(b[4]) and abs(b[0] - top[0]) < (top[1] - top[0]) / 2], key=lambda b: b[2])
    zh_text, zh_bottom = "".join(b[4] for b in row), top[1]
    en = [b for b in boxes if not _HAN.search(b[4]) and _LAT.search(b[4]) and zh_bottom - 10 <= b[0] <= zh_bottom + (top[1] - top[0])
          and width * 0.1 < (b[2] + b[3]) / 2 < width * 0.9]
    en_text, rows = "", None
    if en:
        first = min(en, key=lambda b: b[0])
        row = sorted([b for b in en if abs(b[0] - first[0]) < (first[1] - first[0]) / 2], key=lambda b: b[2])
        en_text = " ".join(b[4] for b in row)
        rows = (top[0], top[1], min(b[0] for b in row), max(b[1] for b in row))
    return zh_text, en_text, rows


def _same(a: str, b: str) -> bool:
    return a == b or difflib.SequenceMatcher(None, a, b).ratio() >= 0.8


def merge(seq: list[tuple[float, str]]) -> list[dict]:
    lines: list[dict] = []
    for t, text in seq:
        if not text:
            continue
        if lines and lines[-1]["end"] >= t - STEP - 0.01 and _same(lines[-1]["_seen"][-1], text):
            lines[-1]["end"] = round(t + STEP, 2)
            lines[-1]["_seen"].append(text)
            continue
        lines.append({"start": round(t, 2), "end": round(t + STEP, 2), "_seen": [text]})
    out = []
    for ln in lines:
        if ln["end"] - ln["start"] < 0.9:
            continue
        best = max(set(ln["_seen"]), key=ln["_seen"].count)
        out.append({"start": ln["start"], "end": ln["end"], "text": best})
    return out


def medoid(texts: list[str]) -> str:
    """和其他讀法最像的那一個（OCR 每張略有不同時，取最一致的寫法）。"""
    texts = [t for t in texts if t]
    if not texts:
        return ""
    uniq = list(set(texts))
    return max(uniq, key=lambda a: sum(difflib.SequenceMatcher(None, a, b).ratio() for b in texts))


def find_rows(video: Path, ocr, every: float = 3.0, n: int = 40) -> tuple[int, int, int, int]:
    """抽樣畫面完整讀字（找字位置＋讀字，一張約 2～3 秒），找出中文列、英文列的上下位置（整張畫面的像素）。
    看整張畫面：多數剪輯字幕在下方，但也有放在畫面中間偏上的（12-07 Q0u_7Gq9mf8）。
    取出現最多次的位置（以 20 像素分組），遊戲畫面裡偶爾讀到的中英文字不會影響。"""
    import av

    with av.open(str(video)) as c:   # 平均抽整部（Liz 那部前 2 分鐘是出道影片旁白，字幕位置不同，12-07）
        dur = float(c.duration or 0) / 1_000_000
    every = max(every, dur / (n * 1.5))
    found = []
    for t, fr in iter_frames(video, every):
        res, _ = ocr(fr[:, :, ::-1].copy())
        rows = split_lines(res, fr.shape[1])[2]
        if rows:
            found.append(rows)
    if not found:
        raise RuntimeError("找不到中英兩列字幕")
    key = Counter(round(r[0] / 20) for r in found).most_common(1)[0][0]
    found = [r for r in found if round(r[0] / 20) == key]
    return tuple(int(np.median([r[k] for r in found])) for k in range(4))


def ocr_frames(video: Path, ocr) -> list:
    """每 STEP 秒讀一次 [(t, 中文, 英文)]。先用 find_rows 找到兩列的位置，之後只對這兩列直接讀字
    （不找字位置，一張約 0.05 秒，比完整讀字快約 40 倍）。結果存在 cache/nightly/<id>.ocr.json。"""
    cache = video.with_name(video.name.split(".")[0] + ".ocr.json")
    if cache.exists():
        return json.loads(cache.read_text(encoding="utf-8"))
    zy0, zy1, ey0, ey1 = find_rows(video, ocr)
    print(f"  字幕列位置：中文 {zy0}～{zy1}、英文 {ey0}～{ey1}", flush=True)
    out = []
    for t, fr in iter_frames(video, STEP):
        w = fr.shape[1]
        x0, x1 = int(w * 0.03), int(w * 0.97)
        zh_img = fr[max(0, zy0 - 4):zy1 + 4, x0:x1, ::-1].copy()
        en_img = fr[max(0, ey0 - 6):ey1 + 6, x0:x1, ::-1].copy()
        (zt, zs), = ocr(zh_img, use_det=False, use_cls=False)[0] or [("", 0.0)]
        (et, es), = ocr(en_img, use_det=False, use_cls=False)[0] or [("", 0.0)]
        zh = zt.strip() if zs >= 0.7 and len(_HAN.findall(zt)) >= 2 else ""
        en = et.strip() if es >= 0.7 and zh and len(_LAT.findall(et)) >= 2 and not _HAN.search(et) else ""
        out.append((float(t), zh, en))
    cache.write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")
    return out


def read_video(video: Path, ocr) -> tuple[list[dict], list[dict]]:
    frames = ocr_frames(video, ocr)   # (t, zh, en)
    zh = merge([(t, z) for t, z, _ in frames])
    en = []
    for ln in zh:   # 以中文行切句：英文取同一段時間內最一致的讀法
        e = medoid([_ICON.sub("", x) for t, _, x in frames if ln["start"] <= t < ln["end"]])
        if e:
            en.append({"start": ln["start"], "end": ln["end"], "text": e})
    return zh, en


def paragraphs_en(lines: list[dict], gap: float = 2.0, max_len: float = 120.0) -> list[dict]:
    out: list[dict] = []
    for ln in lines:
        if out and ln["start"] - out[-1]["end"] < gap and ln["end"] - out[-1]["start"] < max_len:
            out[-1]["end"] = ln["end"]
            out[-1]["text"] += " " + ln["text"]
        else:
            out.append(dict(ln))
    return out


def build(vid: str, name: str, keep: bool, ocr) -> str:
    video, audio_file, info = download(vid)
    from live_translator.audio.file_source import load_audio

    audio = load_audio(str(audio_file))
    OUT.mkdir(parents=True, exist_ok=True)
    (np.clip(audio, -1, 1) * 32767).astype("<i2").tofile(OUT / f"{vid}.pcm")
    zh, en = read_video(video, ocr)
    dump = lambda p, x: p.write_text(json.dumps(x, ensure_ascii=False, indent=0), encoding="utf-8")
    dump(OUT / f"{vid}.en_lines.json", en)
    dump(OUT / f"{vid}.en.json", paragraphs_en(en))
    dump(OUT / f"{vid}.ref.json", zh)
    meta = {"id": vid, "title": info.get("title", ""), "channel": info.get("channel", ""),
            "url": f"https://www.youtube.com/watch?v={vid}", "streamer": name,
            "duration": round(audio.size / 16000, 1), "lang": "en"}
    (OUT / f"{vid}.meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
    if not keep:
        for p in CACHE.glob(f"{vid}.*"):
            p.unlink(missing_ok=True)
    return f"{vid} {meta['duration'] / 60:.1f} 分　英文 {len(en)} 行、中文 {len(zh)} 行　{meta['title'][:40]}"


def main() -> None:
    ap = argparse.ArgumentParser(description="中英雙語燒錄字幕 → 英文辨識答案＋中文翻譯答案")
    ap.add_argument("ids", nargs="+")
    ap.add_argument("--name", default="")
    ap.add_argument("--keep-video", action="store_true")
    args = ap.parse_args()
    from rapidocr_onnxruntime import RapidOCR

    ocr = RapidOCR()
    for vid in args.ids:
        print(build(vid, args.name, args.keep_video, ocr), flush=True)
    if not args.keep_video and CACHE.exists() and not any(CACHE.iterdir()):
        shutil.rmtree(CACHE, ignore_errors=True)


if __name__ == "__main__":
    main()
