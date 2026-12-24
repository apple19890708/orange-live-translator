"""影片字幕翻譯（路線 A：YouTube 日文字幕 → 翻譯）的基準，和即時聽譯（eval_translation.py）用同一批人工中文答案、同一套 chrF。

  .venv\\Scripts\\python.exe tuning\\eval_subs.py                       調校組＋對照組＋中文 OCR 組
  .venv\\Scripts\\python.exe tuning\\eval_subs.py --resegment --note "碎片接成句子"

用途：兩條路線互相比較、交叉優化（11-26 使用者：讓使用者自己選，但要拿兩邊比對、互相優化）。
- YouTube 的日文字幕第一次抓下來存在基準資料夾（`<影片>.yt-ja.json3`），之後都用同一份，分數才能比較。
- 一律用日文字幕翻（影片有官方繁中字幕時 App 會直接用，但那樣就沒有翻譯可以評分）。
- 字幕的處理（去聲音標記、合併碎片）和 App 共用 `subtitles/youtube.py` 的 `prepare_cues`。
報告：tuning/reports/subs-時間.md（只留最新 40 份）。
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "src"))

from eval_translation import BENCH, HELDOUT, ZH_OCR, chrf, set_value  # noqa: E402

from live_translator.config import load_config, load_glossary  # noqa: E402
from live_translator.subtitles.youtube import _pick, prepare_cues, translate_cues  # noqa: E402
from live_translator.translate import build_translator  # noqa: E402


def ja_track(vid: str, folder: Path) -> tuple[bytes, bool] | None:
    """日文字幕（官方優先，沒有就用自動字幕）。回傳 (json3 原始內容, 是否自動字幕)；第一次下載後存起來。"""
    raw_p, info_p = folder / f"{vid}.yt-ja.json3", folder / f"{vid}.yt-ja.info.json"
    if raw_p.exists() and info_p.exists():
        return raw_p.read_bytes(), json.loads(info_p.read_text(encoding="utf-8"))["auto"]
    import yt_dlp

    with yt_dlp.YoutubeDL({"skip_download": True, "quiet": True, "no_warnings": True}) as ydl:
        info = ydl.extract_info(f"https://www.youtube.com/watch?v={vid}", download=False)
        subs, auto = info.get("subtitles") or {}, info.get("automatic_captions") or {}
        picked, is_auto = _pick(subs, ["ja", "ja-*"]), False
        if not picked:
            picked, is_auto = _pick(auto, ["ja-orig"]) or _pick(auto, ["ja"]), True
        if not picked:
            return None
        raw = ydl.urlopen(picked[1]["url"]).read()
    raw_p.write_bytes(raw)
    info_p.write_text(json.dumps({"track": picked[0], "auto": is_auto}, ensure_ascii=False), encoding="utf-8")
    return raw, is_auto


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("ids", nargs="*")
    ap.add_argument("--group", choices=["all", "mae", "heldout", "zh_ocr"], default="all",
                    help="all＝調校組＋對照組＋中文 OCR 組")
    ap.add_argument("--set", action="append", default=[])
    ap.add_argument("--resegment", nargs="?", const=True, default=None,
                    help="不給＝App 目前的預設（E88 句子合併）；--resegment off＝不處理；--resegment＝E87；--resegment sentence＝E88")
    ap.add_argument("--note", default="")
    args = ap.parse_args()

    cfg = load_config()
    for kv in args.set:
        k, _, v = kv.partition("=")
        set_value(cfg, k, v)
    glossary = load_glossary(cfg.translate.get("glossary"), cfg.translate.get("auto_glossary"))
    translator = build_translator(cfg.translate, glossary)

    groups = {"mae": BENCH, "heldout": HELDOUT, "zh_ocr": ZH_OCR}
    items = [p for g, d in groups.items() if args.group in ("all", g) for p in sorted(d.glob("*.ref.json"))]
    if args.ids:
        items = [p for p in items if p.name.split(".")[0] in args.ids]
    stamp = datetime.now().strftime("%Y%m%d-%H%M")
    lines = [f"# 影片字幕翻譯基準 {stamp}", "", f"- 設定變更：{args.set or '（目前設定）'}；碎片接成句子：{args.resegment or "預設"}"]
    if args.note:
        lines.append(f"- 這次的修改：{args.note}")
    rows, details = [], []
    for p in items:
        vid = p.name.split(".")[0]
        got = ja_track(vid, p.parent)
        if got is None:
            print(f"{vid}：沒有日文字幕，略過", flush=True)
            continue
        raw, is_auto = got
        refs = json.loads(p.read_text(encoding="utf-8"))
        mode = False if args.resegment == "off" else args.resegment
        cues = prepare_cues(raw, "ja", auto=is_auto, resegment=mode)
        # 和 eval_translation.py 一樣：只比較人工字幕有涵蓋的時段
        cues = [c for c in cues if any(c.start < r["end"] + 1.5 and c.end > r["start"] - 1.5 for r in refs)]
        for _ in translate_cues(cues, translator, lang="ja"):
            pass
        ours = "".join(c.target for c in cues)
        score = chrf(ours, "".join(r["text"] for r in refs), group=p.parent.name)
        rows.append((vid, score, len(refs), len(cues), p.parent.name, "自動" if is_auto else "官方"))
        print(f"{vid} chrF {score:.1f}（{'自動' if is_auto else '官方'}字幕）", flush=True)
        details += [f"## {vid}　chrF {score:.1f}", "", "| 時間 | 人工字幕 | 字幕翻譯 | YouTube 日文字幕 |", "|---|---|---|---|"]
        for r in refs:
            mine = [c for c in cues if c.start < r["end"] and c.end > r["start"]]
            details.append(f"| {r['start']:6.1f} | {r['text']} | {' '.join(c.target for c in mine)} | "
                           f"{' '.join(c.source for c in mine)} |".replace("\n", " "))
        details.append("")

    def mean(g):
        xs = [s for _, s, _, _, grp, _ in rows if grp == g]
        return sum(xs) / len(xs) if xs else None
    parts = [f"{name}{v:.1f}" for name, v in (("調校組（mae）", mean("mae")), ("對照組（heldout）", mean("heldout")),
                                              ("中文OCR組（zh_ocr）", mean("zh_ocr"))) if v is not None]
    summary = "　".join(parts)
    lines += ["", f"**平均 chrF：{summary}**", "", "| 影片 | 組別 | chrF | 人工字幕句數 | 字幕句數 | 日文字幕 |", "|---|---|---|---|---|---|"]
    lines += [f"| {v} | {g} | {s:.1f} | {n} | {m} | {a} |" for v, s, n, m, g, a in rows]
    out = HERE / "reports" / f"subs-{stamp}.md"
    out.write_text("\n".join(lines + [""] + details), encoding="utf-8")
    from live_translator.housekeeping import prune
    prune(HERE / "reports", "subs-*.md", keep=40)
    print(f"\n平均 chrF {summary}；報告：{out}")
    translator.unload()


if __name__ == "__main__":
    main()
