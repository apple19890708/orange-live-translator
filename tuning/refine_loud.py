"""精聽「大聲但沒有字的地方再聽一次」（refine.fill_loud，I28）的成對比較。

  .venv/Scripts/python.exe -X utf8 tuning/refine_loud.py base                       # 只做一次：存每部的精聽結果
  .venv/Scripts/python.exe -X utf8 tuning/refine_loud.py try rms=0.05,s=2,lp=-0.8 rms=0.05,s=3,lp=-0.6

同一份精聽結果，差別只有補進去的句子，所以沒有跑次變動。--show 列出補了哪些字。
結果存在 cache/nightly/refine_base/，收工時刪除。"""
import argparse
import pickle
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "src"), str(HERE.parent / "scripts")]
from eval_asr_multi import chunk_ops, items  # noqa: E402
from run_cases import fix_seed  # noqa: E402

from live_translator.asr.streamer import build_engine  # noqa: E402
from live_translator.audio.file_source import load_audio  # noqa: E402
from live_translator.config import apply_corrections, load_config, load_corrections  # noqa: E402
from live_translator.refine import _fill_loud_gaps, loud_gaps, transcribe_file  # noqa: E402

STORE = HERE.parent / "cache" / "nightly" / "refine_base"

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["base", "try"])
    ap.add_argument("specs", nargs="*")
    ap.add_argument("--show", action="store_true")
    ap.add_argument("--only", default="", help="只跑名稱開頭是這個的，例：新人")
    ap.add_argument("--until", default="99:99", help="到這個時間就不再開始下一部，例：18:28")
    a = ap.parse_args()
    import psutil

    me = psutil.Process()   # 使用者可能正在用電腦：最低優先權、最多 4 個執行緒
    me.nice(psutil.IDLE_PRIORITY_CLASS)
    me.cpu_affinity(me.cpu_affinity()[-4:])
    fix_seed()
    cfg = load_config()
    fixes = load_corrections(cfg.translate.get("glossary"), cfg.translate.get("auto_glossary"))
    engine = build_engine(cfg.asr)
    STORE.mkdir(parents=True, exist_ok=True)
    tests = [(n, p, c) for n, p, c in items(ocr=True, newtalent=True) if n.startswith(a.only)]
    specs = [dict(kv.split("=") for kv in s.split(",")) for s in a.specs]
    total: dict = {}
    for name, path, chunks in tests:
        f = STORE / (name.replace(":", "_") + ".pkl")
        if time.strftime("%H:%M") >= a.until:
            print("時間到，先停在這裡")
            break
        if a.mode == "try" and not f.exists():
            continue
        audio = load_audio(str(path))
        if a.mode == "base":
            if not f.exists():
                t = time.time()
                f.write_bytes(pickle.dumps(transcribe_file(audio, cfg, engine)))
                print(f"{name} {audio.size / 16000:.0f} 秒聲音花 {time.time() - t:.0f} 秒", flush=True)
            continue
        base = pickle.loads(f.read_bytes())
        group = name.split(":")[0] if ":" in name else "調校"

        def ops(lines):
            out = [type(ln)(ln.start, ln.end, apply_corrections(ln.source, fixes)) for ln in lines]
            return chunk_ops(out, chunks)

        row = [ops(base)]
        for sp in specs:
            rc = {**cfg.refine, "fill_loud_rms": float(sp["rms"]), "fill_loud_s": float(sp["s"]),
                  "fill_loud_logprob": float(sp["lp"])}
            new = _fill_loud_gaps(audio, engine, rc, "ja", base)
            row.append(ops(new))
            if a.show:
                old = {id(x) for x in base}
                print(f"{name} {sp} 空白 {len(loud_gaps(audio, base, float(sp['rms']), float(sp['s'])))} 處")
                for ln in new:
                    if id(ln) not in old:
                        print(f"    {ln.start:7.1f} {ln.source}")
        for i, o in enumerate(row):
            total.setdefault(group, [[0] * 4 for _ in row])
            total[group][i] = [x + y for x, y in zip(total[group][i], o)]
        print(f"{name:18s} " + " → ".join(f"{(s + d) / n * 100:5.2f}%(多{i})" for s, d, i, n in row), flush=True)
    for g, row in total.items():
        print(f"【{g}】 " + " → ".join(f"{(s + d) / n * 100:5.2f}%(錯{s} 漏{d} 多{i})" for s, d, i, n in row))
