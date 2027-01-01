"""IdolSongsJp 聽歌考卷計分（終極目標 1）：同一首歌比「完整混音」和「純人聲」，差距＝去掉伴奏最多能幫多少。

  .venv/Scripts/python.exe -X utf8 tuning/idol_exam.py --group tune            # 只拿來調整的 8 首
  .venv/Scripts/python.exe -X utf8 tuning/idol_exam.py --only f02-aoharu_syndrome --kinds mix
  .venv/Scripts/python.exe -X utf8 tuning/idol_exam.py --report                # 只看已經考過的成績

聽法和 E244 的歌曲重聽相同：整段給 Whisper、不用 VAD、不沿用前文、調到 -22 dBFS（refine._transcribe）。
分數是漏聽＋聽錯。歌詞括號裡的合唱、喊聲不算答案（聽到了會算在「多」），另外列出算進去的分數。
漢字／假名寫法不同也會算錯，所以絕對數字偏高，主要看兩種聲音的差。輸出只有數字，聽到的句子存在本機的 finals_*.json。"""
import argparse
import json
import re
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
for p in (HERE, HERE.parent / "src", HERE.parent / "scripts"):
    sys.path.insert(0, str(p))
DIR = HERE / "benchmark" / "song" / "idol"
# 12-27 還沒看任何成績前就分好（女團、男團各半，交錯取），只驗收的不可以拿來調設定
TEST = {"f02", "f04", "f06", "f08", "m02", "m04", "m06"}
_PAREN = re.compile(r"[（(【][^）)】]*[）)】]")


def answers(lines: list[str]) -> tuple[str, str]:
    """（主唱歌詞, 含括號的全部歌詞）。括號可能跨行，所以先接起來再拿掉。"""
    from song_exam import norm

    text = "\n".join(lines)
    return norm(_PAREN.sub("", text)), norm(text)


def report(rows: dict) -> None:
    from collections import defaultdict

    tot = defaultdict(lambda: [0] * 4)
    for key, r in sorted(rows.items()):
        i, kind = key.split("|")
        g = "驗收" if i[:3] in TEST else "調整"
        s, d, x, n = r["main"]
        tot[g, kind] = [a + b for a, b in zip(tot[g, kind], r["main"])]
        fs, fd, _, fn = r["full"]
        print(f"{g} {i:28s} {kind:5s} {(s + d) / n * 100:5.1f}%（錯 {s} 漏 {d} 多 {x}／{n}）含括號 {(fs + fd) / fn * 100:5.1f}%")
    for (g, kind), (s, d, x, n) in sorted(tot.items()):
        print(f"平均 {g} {kind:5s} 漏聽＋聽錯 {(s + d) / n * 100:.1f}%（錯 {s / n * 100:.1f} 漏 {d / n * 100:.1f}）多 {x / n * 100:.1f}%")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--group", choices=["tune", "test", "all"], default="all")
    ap.add_argument("--only", nargs="*", default=[])
    ap.add_argument("--kinds", nargs="*", default=["mix", "vocal"], help="mix、vocal，sep_run.py 先做好的 uvr、mel，或 fill（混音先聽，空白處去伴奏重聽，和 refine.song_separate 同一段程式）")
    ap.add_argument("--sep-model", default="models/separate/mel-roformer.int8.onnx", help="fill 用的去伴奏模型")
    ap.add_argument("--name", default="base", help="成績檔的名稱，換設定時用不同名稱")
    ap.add_argument("--report", action="store_true")
    a = ap.parse_args()
    out = DIR / f"finals_{a.name}.json"
    rows = json.loads(out.read_text(encoding="utf-8")) if out.exists() else {}
    if a.report:
        return report(rows)
    import numpy as np
    from eval_asr import cer_ops
    from song_exam import norm

    from live_translator.asr.streamer import WhisperEngine
    from live_translator.config import load_config
    from live_translator.refine import _fill_song_gaps, _transcribe

    cfg = load_config()
    engine, sep = WhisperEngine(dict(cfg.asr)), None
    for s in json.loads((DIR / "idol.json").read_text(encoding="utf-8")):
        i = s["id"]
        if (a.only and i not in a.only) or a.group not in ("all", "test" if i[:3] in TEST else "tune"):
            continue
        main_, full = answers(s["lyrics"])
        for kind in a.kinds:
            if f"{i}|{kind}" in rows:   # 中途停掉可以接著考
                continue
            if kind in ("uvr", "mel"):
                x = np.load(HERE.parent / "cache" / "exp" / "sep" / f"{kind}_{i}.npy")
            else:
                x = np.fromfile(DIR / f"{i}.{'mix' if kind == 'fill' else kind}.pcm", "<i2").astype(np.float32) / 32768
            raw = x
            x = (x * min(8.0, 10 ** (-22 / 20) / max(1e-4, float(np.sqrt((x * x).mean()))))).astype(np.float32)
            t = time.time()
            got = _transcribe(x, engine, dict(cfg.get("refine") or {}), "ja", False, vad=False, min_logprob=-0.8)
            used = 0.0
            if kind == "fill":
                from live_translator.separate import Separator

                sep = sep or Separator(HERE.parent / a.sep_model)
                got, used = _fill_song_gaps(raw, engine, dict(cfg.get("refine") or {}), "ja", got, 0.0, x.size / 16000,
                                            sep, -22, 1e9)
                print(f"   去伴奏 {used:.0f} 秒（{used / x.size * 1600000:.0f}%）")
            hyp = norm("".join(g.source for g in got))
            rows[f"{i}|{kind}"] = {"main": cer_ops(hyp, main_), "full": cer_ops(hyp, full), "sec": round(time.time() - t, 1),
                                   "lines": [[round(g.start, 1), round(g.end, 1), g.source] for g in got]}
            out.write_text(json.dumps(rows, ensure_ascii=False), encoding="utf-8")   # 每首存一次
            print(i, kind, f"{time.time() - t:.0f} 秒", flush=True)
    report(rows)


if __name__ == "__main__":
    main()
