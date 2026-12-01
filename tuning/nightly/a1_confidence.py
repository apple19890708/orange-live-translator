"""A1 離線統計：Whisper 自己的信心（avg_logprob、字機率最低值）能不能找出「聽錯的句子」。

  .venv\\Scripts\\python.exe -X utf8 tuning\\nightly\\a1_confidence.py [--ocr]

做法：照即時模式跑基準（調校組、對照組，可加 OCR 組）與案例 C09～C13（不套修正清單），
定稿時記下每句的信心；再把每句答案字幕（chunk）的「漏聽＋聽錯」和落在裡面的定稿句信心對起來，
看低信心的句子錯誤率是不是明顯比較高、門檻設在哪裡會觸發多少比例。
結果印在畫面（第二版：逐句對逐行答案，對照組 2MQ7＋ --ocr 加 OCR 組），並存 `tuning/reports/a1-confidence-YYYYMMDD.json`（夜間報告用，數量上限由 housekeeping 清）。
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "tuning"))
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import yaml  # noqa: E402
from eval_asr import cer_ops  # noqa: E402
from eval_asr_multi import items  # noqa: E402
from run_cases import recognize  # noqa: E402

from live_translator.asr import streamer as st  # noqa: E402
from live_translator.audio.file_source import load_audio  # noqa: E402
from live_translator.config import glossary_hotwords, load_config, load_corrections, load_glossary  # noqa: E402


def patch_engine(engine) -> list:
    """包一層 transcribe：定稿時另外記下信心（不改變辨識結果）。"""
    log: list = []
    model = engine.model
    orig = model.transcribe

    def wrapped(audio, *a, **kw):
        if kw.get("beam_size", 1) > 1:
            kw["word_timestamps"] = True  # 只為了拿每個字的機率；不影響辨識文字
        segs, info = orig(audio, *a, **kw)
        segs = list(segs)
        if kw.get("beam_size", 1) > 1:  # 只有定稿用 beam
            alp = [s.avg_logprob for s in segs if s.text.strip()]
            words = [w for s in segs for w in (s.words or []) if w.word.strip()]
            low = min(words, key=lambda w: w.probability) if words else None
            log.append({"min_alp": min(alp) if alp else 0.0,
                        "mean_alp": float(np.mean(alp)) if alp else 0.0,
                        "nsp": max((s.no_speech_prob for s in segs), default=0.0),
                        "cr": max((s.compression_ratio for s in segs), default=0.0),
                        "temp": max((s.temperature for s in segs), default=0.0),
                        "min_wp": low.probability if low else 1.0, "low_word": low.word if low else "",
                        "n_low": sum(1 for w in words if w.probability < 0.3),
                        "text": "".join(s.text for s in segs)})
        return iter(segs), info

    model.transcribe = wrapped
    return log


def run_one(audio, cfg, engine, log, corrections):
    """回傳定稿句子，每句帶 conf（最接近的那次定稿信心）。"""
    start = len(log)
    lines = recognize(audio, cfg, engine, corrections)
    recs = log[start:]
    # 用文字比對把定稿句和信心紀錄配起來（重新斷句可能合併／拆開，取包含關係最好的）
    out = []
    for ln in lines:
        best, score = None, -1
        for r in recs:
            a, b = ln.source.replace(" ", ""), r["text"].replace(" ", "")
            if not a or not b:
                continue
            ov = len(set(a) & set(b)) / max(1, len(set(a)))
            if (a in b or b in a):
                ov += 1
            if ov > score:
                best, score = r, ov
        out.append({"start": ln.start, "end": ln.end, "text": ln.source,
                    **({k: best[k] for k in ("min_alp", "mean_alp", "nsp", "cr", "temp", "min_wp", "low_word", "n_low")} if best else {})})
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ocr", action="store_true")
    args = ap.parse_args()
    cfg = load_config()
    gpath, auto = cfg.translate.get("glossary"), cfg.translate.get("auto_glossary")
    glossary, corrections = load_glossary(gpath, auto), load_corrections(gpath, auto)
    engine = st.build_engine(cfg.asr)
    engine.add_hotwords("ja", glossary_hotwords(cfg.asr, glossary, auto))
    log = patch_engine(engine)

    result = {"finals": [], "cases": []}
    # 逐行答案：對照組 2MQ7 的人工字幕（591 行）＋ OCR 組（剪輯字幕逐行）
    srcs = [("對照:2MQ7yk14EaI", ROOT / "tuning/benchmark/heldout/2MQ7yk14EaI.pcm",
             ROOT / "tuning/benchmark/heldout/2MQ7yk14EaI.ja_lines.json")]
    if args.ocr:
        srcs += [("OCR:" + q.name.split(".")[0], q.with_name(q.name.split(".")[0] + ".pcm"), q)
                 for q in sorted((ROOT / "tuning/benchmark/ocr").glob("*.ja.json"))]
    for name, path, refp in srcs:
        refs = json.loads(refp.read_text(encoding="utf-8"))
        lines = run_one(load_audio(str(path)), cfg, engine, log, corrections)
        for l in lines:
            sel = [r for r in refs if l["start"] - 0.3 <= (r["start"] + r["end"]) / 2 <= l["end"] + 0.3]
            if not sel or "min_wp" not in l:
                continue
            ref = "".join(r["text"] for r in sel)
            s_, d_, i_, n_ = cer_ops(l["text"], ref)
            result["finals"].append({"vid": name, **l, "ref": ref, "s": s_, "d": d_, "i": i_, "n": n_})
        print(f"{name}: {len(lines)} 句", flush=True)

    cases = yaml.safe_load((ROOT / "tuning" / "cases" / "cases.yaml").read_text(encoding="utf-8"))
    for c in cases:
        if c["id"] not in ("C09", "C10", "C11", "C12", "C13"):
            continue
        audio = load_audio(str(ROOT / "tuning" / "cases" / c["audio"]))
        lines = run_one(audio, cfg, engine, log, {})  # 不套修正清單：看原始聽錯的句子
        result["cases"].append({"id": c["id"], "title": c["title"], "lines": lines})
        for l in lines:
            print(f"  {c['id']} 整句 {l.get('min_alp', float('nan')):6.3f} 最低字 {l.get('min_wp', 1):.2f}「{l.get('low_word', '')}」 {l['text']}", flush=True)

    rows = [r for r in result["finals"] if r["n"] > 0]
    tot_s = sum(r["s"] for r in rows) or 1
    err = lambda b: sum(r["s"] + r["d"] for r in b) / max(1, sum(r["n"] for r in b)) * 100  # noqa: E731
    print("")
    print(f"定稿句 {len(rows)} 句（有對到答案）；整體 漏聽＋聽錯 {err(rows):.1f}%")
    for key, edges in (("min_wp", [0, 0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 1.01]),
                       ("min_alp", [-9, -1.0, -0.8, -0.6, -0.4, -0.2, 0.1])):
        print(f"  依 {key}：")
        for lo, hi in zip(edges, edges[1:]):
            bb = [r for r in rows if lo <= r[key] < hi]
            if bb:
                print(f"    [{lo:5.2f},{hi:5.2f})：{len(bb):4d} 句（{len(bb) / len(rows) * 100:4.1f}%）"
                      f"漏聽＋聽錯 {err(bb):5.1f}%　佔全部錯字 {sum(r['s'] for r in bb) / tot_s * 100:4.1f}%")
    out = ROOT / "tuning" / "reports" / f"a1-confidence-{dt.date.today():%Y%m%d}.json"
    out.write_text(json.dumps(result, ensure_ascii=False, indent=0), encoding="utf-8")
    from live_translator.housekeeping import prune

    prune(out.parent, "a1-confidence-*.json", keep=10)
    print(f"存到 {out}")


if __name__ == "__main__":
    main()
