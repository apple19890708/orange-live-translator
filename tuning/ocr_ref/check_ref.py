"""抽查 OCR 答案的品質：和 Whisper 離線精聽逐句比對。

  .venv\\Scripts\\python.exe -X utf8 tuning\\ocr_ref\\check_ref.py <影片 id> [--n 20]

兩邊都可能錯，所以看的是「一致程度」（整部串起來對齊，不用逐句時間窗）：
- 一致（OCR 的字在 Whisper 裡對不到的 ≤ 10%）的句子比例越高，OCR 越可信。
- 涵蓋率：Whisper 聽到的字落在 OCR 字幕時間內的比例；太低＝字幕漏抓很多。
- 對不到最多的句子列出來，人工（Claude）判斷是 OCR 讀錯、Whisper 聽錯，還是字幕本來就沒照念。
結果印在畫面上，並寫到 `tuning/reports/ocr-check-<id>.md`。
"""
from __future__ import annotations

import argparse
import difflib
import json
import random
from types import SimpleNamespace
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from eval_asr import cer_ops, normalize  # noqa: E402

OUT = ROOT / "tuning" / "benchmark" / "ocr"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("vid")
    ap.add_argument("--n", type=int, default=20)
    args = ap.parse_args()
    from live_translator.asr.streamer import WhisperEngine
    from live_translator.audio.file_source import load_audio
    from live_translator.config import load_config
    from live_translator.refine import transcribe_file

    lines = json.loads((OUT / f"{args.vid}.ja_lines.json").read_text(encoding="utf-8"))
    # Whisper 精聽結果存起來，改 OCR 後重新抽查不用再聽一次
    cache = ROOT / "cache" / "nightly" / "analysis" / f"{args.vid}.whisper.json"
    if cache.exists():
        hyp = [SimpleNamespace(**h) for h in json.loads(cache.read_text(encoding="utf-8"))]
    else:
        cfg = load_config(ROOT / "tuning" / "test_config.yaml")
        eng = WhisperEngine(dict(cfg.asr))
        hyp = transcribe_file(load_audio(str(OUT / f"{args.vid}.pcm")), cfg, eng)
        eng.close()
        cache.parent.mkdir(parents=True, exist_ok=True)
        cache.write_text(json.dumps([{"start": x.start, "end": x.end, "source": x.source} for x in hyp],
                                    ensure_ascii=False), encoding="utf-8")
    # 涵蓋率：Whisper 聽到的字，有多少落在某句 OCR 字幕的時間內（太低＝字幕漏抓很多）
    def covered(x) -> bool:
        mid = (x.start + x.end) / 2
        return any(ln["start"] - 0.7 <= mid <= ln["end"] + 0.7 for ln in lines)
    wall = sum(len(normalize(x.source)) for x in hyp)
    wcov = sum(len(normalize(x.source)) for x in hyp if covered(x))

    # 整部串起來對齊（Whisper 的段落比字幕長，逐句用時間窗切會對不上）：
    # 每句 OCR 的字有多少在 Whisper 裡對得到；對不到的句子列出來人工判斷是誰錯。
    ref_parts = [normalize(ln["text"]) for ln in lines]
    ref = "".join(ref_parts)
    hyp_s = "".join(normalize(x.source) for x in hyp)
    s, d, i, n = cer_ops(hyp_s, ref)
    amap: list[int | None] = [None] * len(ref)
    for tag, i1, i2, j1, _ in difflib.SequenceMatcher(None, ref, hyp_s, autojunk=False).get_opcodes():
        if tag == "equal":
            for k in range(i2 - i1):
                amap[i1 + k] = j1 + k
    rows, pos = [], 0
    for ln, r in zip(lines, ref_parts):
        js = [amap[k] for k in range(pos, pos + len(r)) if amap[k] is not None]
        pos += len(r)
        if not r:
            continue
        h = hyp_s[max(0, min(js) - 2):max(js) + 3] if js else ""
        rows.append((ln, h, 1 - len(js) / len(r)))
    agree = sum(1 for _, _, c in rows if c <= 0.10)
    L = [f"# OCR 答案抽查：{args.vid}", "",
         f"- OCR {len(rows)} 句、{n} 字；和 Whisper 精聽一致（對不到的字 ≤10%）的句子 {agree / max(1, len(rows)):.0%}",
         f"- 涵蓋率：Whisper 聽到的字有 {wcov / max(1, wall):.0%} 落在 OCR 字幕的時間內（{wcov}／{wall} 字）",
         f"- 以 OCR 當答案時 Whisper 的成績（整部對齊）：錯 {s}、漏 {d}（漏聽＋聽錯 {(s + d) / max(1, n):.1%}）、"
         f"多 {i}（多半是字幕沒收的話）",
         "- 差異包含寫法不同（咄嗟／とっさ）與 Whisper 自己聽錯；下表人工判斷 OCR 明顯讀錯的字。", "",
         "| 時間 | 信心 | OCR | Whisper 對應處 | 對不到 |", "|---|---|---|---|---|"]
    random.seed(0)
    sample = sorted(random.sample(rows, min(args.n, len(rows))), key=lambda r: r[0]["start"])
    worst = sorted(rows, key=lambda r: -r[2])[:15]
    for title, group in (("抽樣", sample), ("對不到最多的 15 句", worst)):
        L.append(f"| **{title}** | | | | |")
        for ln, h, c in group:
            L.append(f"| {ln['start']:.1f} | {ln.get('conf', 0):.2f} | {ln['text']} | {h} | {c:.0%} |")
    out = ROOT / "tuning" / "reports" / f"ocr-check-{args.vid}.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L[:5]))
    print(f"→ {out}")


if __name__ == "__main__":
    main()
