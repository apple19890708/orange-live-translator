r"""用 YouTube 剪輯影片「上傳者提供的字幕（CC）」做基準答案：日文字幕＝辨識答案，繁中字幕＝翻譯答案。

  .venv\Scripts\python.exe -X utf8 tuning\tools\make_cc_ref.py <影片ID> [<影片ID> ...] --out tuning\benchmark\newtalent --name 主播名

和 ocr_ref/make_ref.py（燒在畫面上的字幕、要 OCR）不同：CC 是文字檔，不用下載影像、沒有 OCR 錯字。
只用「上傳者提供的字幕」（subtitles），不用 YouTube 自動字幕（automatic_captions）。

步驟：
1. yt-dlp 下載聲音（m4a，約 1MB／分鐘）和 ja／zh-Hant 字幕（json3）到 `cache/newtalent/`，處理完刪除。
2. 字幕整理：只收台詞位置（出現最多次的字幕位置）的字幕，去掉別的位置的註解、名牌；再去掉剪輯者的註解
   （※ 開頭、全形括號裡的補充）、片頭片尾超過 12 秒的標題行。
   `--from-subs <資料夾>`：只用已下載的字幕重建答案（不重下聲音）。
3. 輸出（格式同 heldout）：
   - `<id>.pcm`：16kHz 單聲道 16 位元
   - `<id>.ja_lines.json`：日文字幕每一行；`<id>.ja.json`：停頓 2 秒以上就分段的段落（辨識評分用）
   - `<id>.ref.json`：繁中字幕每一行（翻譯評分用）
   - `<id>.meta.json`：標題、頻道、網址、主播、長度、字幕軌名稱
"""
from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import sys
from collections import Counter
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
sys.path.insert(0, str(HERE.parent / "ocr_ref"))
from make_ref import paragraphs  # noqa: E402

YTDLP = ROOT / ".venv" / "Scripts" / "yt-dlp.exe"
NOTE = re.compile(r"[（(][^（）()]*[）)]|【[^】]*】|※.*$")


def json3_lines(path: Path) -> list[dict]:
    data = json.loads(path.read_text(encoding="utf-8"))
    out = []
    events = [ev for ev in data.get("events", []) if ev.get("segs") and "tStartMs" in ev
              and "".join(s.get("utf8", "") for s in ev["segs"]).strip("\u200b \n")]
    # 台詞固定在同一個位置（通常是畫面下方中間）；別的位置是剪輯者的註解、主播名牌、留言（12-07）
    pos = Counter(ev.get("wpWinPosId") for ev in events)
    main_pos = pos.most_common(1)[0][0] if pos else None
    for ev in events:
        if ev.get("wpWinPosId") != main_pos:
            continue
        segs = ev["segs"]
        text = "".join(s.get("utf8", "") for s in segs).replace("\n", " ").strip()
        text = NOTE.sub("", text).strip()
        if not text:
            continue
        start = ev["tStartMs"] / 1000
        out.append({"start": round(start, 3), "end": round(start + ev.get("dDurationMs", 0) / 1000, 3), "text": text})
    # 片頭片尾的標題行（一直掛在畫面上）
    while out and out[0]["end"] - out[0]["start"] > 12:
        out.pop(0)
    while out and out[-1]["end"] - out[-1]["start"] > 12:
        out.pop()
    return out


def to_pcm(src: Path, dst: Path) -> float:
    import av

    c = av.open(str(src))
    rs = av.AudioResampler(format="s16", layout="mono", rate=16000)
    chunks = []
    for f in c.decode(audio=0):
        for g in rs.resample(f):
            chunks.append(g.to_ndarray().reshape(-1))
    for g in rs.resample(None):
        chunks.append(g.to_ndarray().reshape(-1))
    a = np.concatenate(chunks).astype("<i2")
    a.tofile(dst)
    return len(a) / 16000


def pick(files: list[Path], lang: str) -> Path | None:
    """ja 或 zh-Hant 的字幕檔（軌名可能帶後綴，例 ja-8yztapuhZMQ）；不要 zh-Hans。"""
    for f in sorted(files):
        code = f.name.split(".")[-2]
        if code == lang or code.startswith(lang + "-"):
            if lang == "zh-Hant" or not code.startswith("zh"):
                return f
    return None


def write_refs(vid: str, out: Path, ja: Path, zh: Path | None) -> tuple[int, int]:
    ja_lines = json3_lines(ja)
    zh_lines = json3_lines(zh) if zh else []
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{vid}.ja_lines.json").write_text(json.dumps(ja_lines, ensure_ascii=False, indent=0), encoding="utf-8")
    (out / f"{vid}.ja.json").write_text(json.dumps(paragraphs(ja_lines), ensure_ascii=False, indent=0), encoding="utf-8")
    if zh_lines:
        (out / f"{vid}.ref.json").write_text(json.dumps(zh_lines, ensure_ascii=False, indent=0), encoding="utf-8")
    return len(ja_lines), len(zh_lines)


def build(vid: str, out: Path, tmp: Path, name: str) -> str:
    tmp.mkdir(parents=True, exist_ok=True)
    url = f"https://www.youtube.com/watch?v={vid}"
    r = subprocess.run([str(YTDLP), "--js-runtimes", "node", "-f", "bestaudio[ext=m4a]/bestaudio", "--write-subs", "--sub-langs", "ja.*,zh-Hant.*",
                        "--sub-format", "json3", "--write-info-json", "-o", str(tmp / "%(id)s.%(ext)s"), "--", vid],
                       capture_output=True, text=True, encoding="utf-8", errors="replace")
    subs = [p for p in tmp.glob(f"{vid}.*.json3")]
    ja, zh = pick(subs, "ja"), pick(subs, "zh-Hant")
    audio = next((p for p in tmp.glob(f"{vid}.*") if p.suffix in (".m4a", ".webm", ".opus")), None)
    if not (ja and audio):
        return f"{vid} 略過：沒有日文人工字幕或聲音（{r.stderr[-200:].strip()}）"
    info = json.loads((tmp / f"{vid}.info.json").read_text(encoding="utf-8"))
    nja, nzh = write_refs(vid, out, ja, zh)
    dur = to_pcm(audio, out / f"{vid}.pcm")
    meta = {"id": vid, "title": info.get("title", ""), "channel": info.get("channel", ""), "url": url,
            "streamer": name, "duration": round(dur, 1), "tracks": {"ja": ja.name.split(".")[-2],
                                                                     "zh": zh.name.split(".")[-2] if zh else None}}
    (out / f"{vid}.meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
    return f"{vid} {dur / 60:.1f} 分　日文 {nja} 行、繁中 {nzh} 行　{meta['title'][:40]}"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("ids", nargs="+")
    ap.add_argument("--out", default=str(HERE.parent / "benchmark" / "newtalent"))
    ap.add_argument("--name", default="")
    ap.add_argument("--keep", action="store_true", help="保留 cache/newtalent/ 的下載檔")
    ap.add_argument("--from-subs", help="只用這個資料夾裡已下載的字幕（json3）重建答案，不下載")
    args = ap.parse_args()
    if args.from_subs:
        subs = list(Path(args.from_subs).glob("*.json3"))
        for vid in args.ids:
            mine = [p for p in subs if p.name.startswith(vid + ".")]
            ja, zh = pick(mine, "ja"), pick(mine, "zh-Hant")
            if not ja:
                print(f"{vid} 略過：沒有日文字幕檔")
                continue
            nja, nzh = write_refs(vid, Path(args.out), ja, zh)
            print(f"{vid} 日文 {nja} 行、繁中 {nzh} 行")
        return
    tmp = ROOT / "cache" / "newtalent"
    for vid in args.ids:
        print(build(vid, Path(args.out), tmp, args.name), flush=True)
    if not args.keep:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()
