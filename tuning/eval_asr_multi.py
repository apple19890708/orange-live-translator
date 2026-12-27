"""多段辨識基準：公告參考稿（A）＋鈐 Mae 4 部的日文標準答案，同時量「即時模式」與「直播後精聽」的 CER。

  .venv\\Scripts\\python.exe tuning\\eval_asr_multi.py
  .venv\\Scripts\\python.exe tuning\\eval_asr_multi.py --set refine.hotwords=true --only refine

即時模式套用修正清單（使用者實際看到的就是修正後的字）。只評答案涵蓋的時段。
平均有兩種：各段平均（每段同等重要）與字數加權（長的段落影響較大）。
`--ocr`：另外評 `benchmark/ocr/`（OCR 剪輯字幕做的答案，主播都沒調校過）。OCR 本身約有 3～4% 錯字，
兩種設定都對同一份答案評，所以只看「兩者的差」，不看絕對數字。
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "src"))
sys.path.insert(0, str(HERE.parent / "scripts"))

from eval_asr import cer, cer_ops, normalize  # noqa: E402
from eval_translation import bench_title, set_value, title_hw_for  # noqa: E402
from run_cases import REVISE_STATS, fix_seed, recognize  # noqa: E402

from live_translator.asr.streamer import build_engine  # noqa: E402
from live_translator.audio.file_source import load_audio  # noqa: E402
from live_translator.config import apply_corrections, glossary_hotwords, load_config, load_corrections, load_glossary  # noqa: E402
from live_translator.refine import transcribe_file  # noqa: E402


def en_norm(t: str) -> str:
    """英文組只比小寫字母和數字（OCR 答案偶爾把空格吃掉：andIneededtoconfirm）。"""
    return re.sub(r"[^a-z0-9]", "", t.lower())


def items(ocr: bool = False, newtalent: bool = False, newtalent_en: bool = False):
    yield "公告A", HERE / "benchmark" / "utano_announce.pcm", [
        {"start": 0, "end": 1e9, "text": (HERE / "benchmark" / "utano_announce_ref.txt").read_text(encoding="utf-8")}]
    for p in sorted((HERE / "benchmark" / "mae").glob("*.ja.json")):
        vid = p.name.split(".")[0]
        yield vid, p.with_name(f"{vid}.pcm"), json.loads(p.read_text(encoding="utf-8"))
    # 對照組（沒調校過的主播，只驗證不調校）
    for p in sorted((HERE / "benchmark" / "heldout").glob("*.ja.json")):
        vid = p.name.split(".")[0]
        yield "對照:" + vid, p.with_name(f"{vid}.pcm"), json.loads(p.read_text(encoding="utf-8"))
    if ocr:
        for p in sorted((HERE / "benchmark" / "ocr").glob("*.ja.json")):
            vid = p.name.split(".")[0]
            yield "OCR:" + vid, p.with_name(f"{vid}.pcm"), json.loads(p.read_text(encoding="utf-8"))
    if newtalent:   # 新人組：2024～2026 出道的成員，剪輯頻道的人工日文 CC（tools/make_cc_ref.py，12-07）
        for p in sorted((HERE / "benchmark" / "newtalent").glob("*.ja.json")):
            vid = p.name.split(".")[0]
            yield "新人:" + vid, p.with_name(f"{vid}.pcm"), json.loads(p.read_text(encoding="utf-8"))
    if newtalent_en:   # 英文新人組：中英雙語剪輯的英文行 OCR（ocr_ref/make_en_ref.py，12-07）
        for p in sorted((HERE / "benchmark" / "newtalent_en").glob("*.en.json")):
            vid = p.name.split(".")[0]
            yield "英新:" + vid, p.with_name(f"{vid}.pcm"), json.loads(p.read_text(encoding="utf-8"))


def chunk_ops(lines, chunks):
    """逐段對齊（整段一起對齊太慢），加總錯字、漏字、多字。"""
    tot = [0, 0, 0, 0]
    for c in chunks:
        hyp = "".join(l.source for l in lines if c["start"] - 0.5 <= (l.start + l.end) / 2 <= c["end"] + 0.5)
        for k, v in enumerate(cer_ops(hyp, c["text"])):
            tot[k] += v
    return tot


def in_chunks(lines, chunks):
    out = []
    for c in chunks:
        sel = [l for l in lines if c["start"] - 0.5 <= (l.start + l.end) / 2 <= c["end"] + 0.5]
        out.append("".join(l.source for l in sel))
    return "".join(out)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", action="append", default=[])
    ap.add_argument("--only", choices=["live", "refine"])
    ap.add_argument("--ocr", action="store_true", help="另外評 OCR 答案組（benchmark/ocr）")
    ap.add_argument("--ocr-only", action="store_true", help="只評 OCR 答案組")
    ap.add_argument("--newtalent", action="store_true", help="另外評新人組（benchmark/newtalent）")
    ap.add_argument("--newtalent-only", action="store_true", help="只評新人組")
    ap.add_argument("--newtalent-en", action="store_true", help="只評英文新人組（benchmark/newtalent_en，只比英文字母）")
    args = ap.parse_args()
    fix_seed()
    cfg = load_config()
    for kv in args.set:
        k, _, v = kv.partition("=")
        set_value(cfg, k, v)
    gpath, auto = cfg.translate.get("glossary"), cfg.translate.get("auto_glossary")
    glossary, corrections = load_glossary(gpath, auto), load_corrections(gpath, auto)
    engine = build_engine(cfg.asr)
    engine.add_hotwords("ja", glossary_hotwords(cfg.asr, glossary, cfg.translate.get("auto_glossary")))

    thw = title_hw_for(cfg)
    modes = [args.only] if args.only else ["live", "refine"]
    res = {m: [] for m in modes}
    for name, audio_path, chunks in items(args.ocr or args.ocr_only, args.newtalent or args.newtalent_only, args.newtalent_en):
        if args.ocr_only and not name.startswith("OCR:"):
            continue
        if args.newtalent_only and not name.startswith("新人:"):
            continue
        if args.newtalent_en != name.startswith("英新:"):
            continue
        if name.startswith("英新:"):
            chunks = [{**c, "text": en_norm(c["text"])} for c in chunks]
        audio = load_audio(str(audio_path))
        if thw is not None:
            added = thw.apply(engine, bench_title(audio_path))
            print(f"{name} 標題提示詞：{' '.join(added) or '（無）'}", flush=True)
        ref = "".join(c["text"] for c in chunks)
        n = len(normalize(ref))
        row = [f"{name:14s}"]
        for m in modes:
            if m == "live":
                lines = recognize(audio, cfg, engine, corrections)
            else:
                lines = transcribe_file(audio, cfg, engine)
                for l in lines:
                    l.source = apply_corrections(l.source, corrections)
            if name.startswith("英新:"):
                for l in lines:
                    l.source = en_norm(l.source)
            c = cer(in_chunks(lines, chunks), ref)
            s, d, i, nn = chunk_ops(lines, chunks)
            miss = (s + d) / max(1, nn)
            res[m].append((c, n, name.split(":")[0] if ":" in name else "調校", miss, (s, d, i, nn)))
            row.append(f"{m} {c * 100:5.1f}%（漏聽＋聽錯 {miss * 100:4.1f}%：錯 {s}、漏 {d}、多 {i}）")
        print("  ".join(row), flush=True)
    tag = args.set or "目前設定"
    for m in modes:
        tuned = [(c, n) for c, n, g, _, _ in res[m] if g == "調校"]
        held = [(c, n) for c, n, g, _, _ in res[m] if g == "對照"]
        miss_t = [x for _, _, g, x, _ in res[m] if g == "調校"]
        miss_h = [x for _, _, g, x, _ in res[m] if g == "對照"]
        if tuned:
            avg = sum(c for c, _ in tuned) / len(tuned)
            wavg = sum(c * n for c, n in tuned) / sum(n for _, n in tuned)
            extra = f"　對照組 {sum(c for c, _ in held) / len(held) * 100:.1f}%" if held else ""
            print(f"[{tag}] {m}：調校組 各段平均 {avg * 100:.1f}%　字數加權 {wavg * 100:.1f}%{extra}")
            # 調校組的答案是剪輯者字幕、會跳過一些話：主要看「漏聽＋聽錯」（不算答案沒收的字）
            mh = f"　對照組 {sum(miss_h) / len(miss_h) * 100:.1f}%" if miss_h else ""
            print(f"[{tag}] {m}：漏聽＋聽錯 調校組 {sum(miss_t) / len(miss_t) * 100:.1f}%{mh}")
        for grp, label in (("新人", "新人組"), ("英新", "英文新人組")):
            ops_g = [ops for _, _, g, _, ops in res[m] if g == grp]
            if ops_g:
                miss_g = [x for _, _, g, x, _ in res[m] if g == grp]
                s, d, i, n = (sum(o[k] for o in ops_g) for k in range(4))
                print(f"[{tag}] {m}：{label} {len(ops_g)} 部 漏聽＋聽錯 各部平均 {sum(miss_g) / len(miss_g) * 100:.1f}%"
                      f"　字數加權 {(s + d) / max(1, n) * 100:.1f}%（錯 {s}、漏 {d}、多 {i}、答案 {n} 字）")
        ocr = [ops for _, _, g, _, ops in res[m] if g == "OCR"]
        if ocr:
            miss_o = [x for _, _, g, x, _ in res[m] if g == "OCR"]
            s, d, i, n = (sum(o[k] for o in ocr) for k in range(4))
            print(f"[{tag}] {m}：OCR 組 {len(ocr)} 部 漏聽＋聽錯 各部平均 {sum(miss_o) / len(miss_o) * 100:.1f}%"
                  f"　字數加權 {(s + d) / max(1, n) * 100:.1f}%（錯 {s}、漏 {d}、多 {i}、答案 {n} 字）")
    if cfg.asr.get("revise_after_s"):
        print(f"[{tag}] 延遲修正：重聽 {REVISE_STATS['checked']} 句、換掉 {REVISE_STATS['changed']} 句")


if __name__ == "__main__":
    main()
