"""精聽遇到歌時改成「整段聽＋調大聲」的試驗（終極目標 1，E242 的後續）。

  .venv/Scripts/python.exe -X utf8 tuning/song_refine.py --spans      # 只看哪些時段判斷成歌（不用顯示卡）
  .venv/Scripts/python.exe -X utf8 tuning/song_refine.py              # 整場精聽：現在的做法 vs 歌曲段落換掉

整場錄音照實際使用的流程跑（不是只切出歌），所以歌的前後聊天、判斷錯的時段都算在內。
歌詞有著作權：只印數字，不印歌詞。"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
for p in (HERE, HERE.parent / "src", HERE.parent / "scripts"):
    sys.path.insert(0, str(p))

import numpy as np  # noqa: E402

SR = 16000


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--spans", action="store_true")
    ap.add_argument("--clip", nargs="*", default=[], help="檔名:起:迄，只跑這幾段（長錄音整場精聽可能很久）")
    ap.add_argument("--separate", action="store_true", help="改比：整段聽 vs 整段聽＋空白處去伴奏重聽（refine.song_separate，E256）")
    ap.add_argument("--show", action="store_true")
    a = ap.parse_args()
    from live_translator.refine import read_live_srt, song_spans, transcribe_file
    from song_exam import SONG, norm, score_song

    songs = json.loads((SONG / "exam.json").read_text(encoding="utf-8"))
    files = sorted({s["pcm"] for s in songs}) + ["rock_20261224_200249.pcm", "rock_20261224_200904.pcm"]
    engine = cfg = None
    total: dict = {}
    jobs = [(c.split(":")[0], float(c.split(":")[1]), float(c.split(":")[2])) for c in a.clip] or [(f, 0.0, 1e9) for f in files]
    for f, lo, hi in jobs:
        audio = np.fromfile(SONG / f, "<i2").astype(np.float32)[int(lo * SR):int(min(hi, 1e6) * SR)] / 32768
        spans = song_spans(audio)
        mine = [{**s, "start": s["start"] - lo, "end": s["end"] - lo,
                 "lines": [{**x, "start": x["start"] - lo, "end": x["end"] - lo} for x in s["lines"]]}
                for s in songs if s["pcm"] == f and s["start"] >= lo and s["end"] <= hi]
        print(f"{f}（{audio.size / SR / 60:.0f} 分）歌曲時段 {len(spans)} 段、共 {sum(b - a for a, b in spans) / 60:.1f} 分："
              + "、".join(f"{a:.0f}～{b:.0f}" for a, b in spans), flush=True)
        for s in mine:
            x, y = s["lines"][0]["start"], s["lines"][-1]["end"]
            got = sum(max(0.0, min(b, y) - max(a, x)) for a, b in spans)
            print(f"   {s['id']:12s} {x:.0f}～{y:.0f}，蓋到 {got / (y - x) * 100:.0f}%")
        if a.spans:
            continue
        if engine is None:
            from live_translator.asr.streamer import WhisperEngine
            from live_translator.config import load_config

            cfg = load_config()
            engine = WhisperEngine(dict(cfg.asr))
        srt = next((q.with_suffix(".srt") for q in (HERE.parent / "logs").glob("live-*.pcm") if q.samefile(SONG / f)), None)
        live = None
        if srt and srt.exists():   # 實際使用時會用當場的即時字幕補漏聽
            live = [type(x)(x.start - lo, x.end - lo, x.source) for x in read_live_srt(srt) if lo <= x.start and x.end <= hi]
        print(f"   即時字幕：{len(live) if live else '沒有'}")
        t = time.time()
        cfg["refine"]["song_whole"], cfg["refine"]["song_separate"] = "on" if a.separate else "off", False
        old = transcribe_file(audio, cfg, engine, live=live)
        t1 = time.time()
        cfg["refine"]["song_whole"], cfg["refine"]["song_separate"] = "on", a.separate
        new = transcribe_file(audio, cfg, engine, live=live)
        inside = lambda ln: any(p <= (ln.start + ln.end) / 2 <= q for p, q in spans)   # noqa: E731
        k = lambda v: [(round(ln.start, 2), ln.source) for ln in v if not inside(ln)]   # noqa: E731
        print(f"   歌曲以外的句子：{len(k(old))} 句，{'完全相同' if k(old) == k(new) else '有差異'}")
        if a.show:
            print("\n".join(f"      {ln.start:7.1f} {ln.source}" for ln in new if inside(ln)))
        n = [sum(len(norm(ln.source)) for ln in v if inside(ln)) for v in (old, new)]
        print(f"   現在的精聽 {t1 - t:.0f} 秒、開啟後 {time.time() - t1:.0f} 秒；歌曲時段字數 {n[0]} → {n[1]}", flush=True)
        for s in mine:
            row = []
            for name, v in (("現在", old), ("整段聽", new)):
                part = [type(ln)(ln.start - s["start"], ln.end - s["start"], ln.source) for ln in v]
                o = score_song(s, part)
                k = (s["group"], name)
                total[k] = [m + w for m, w in zip(total.get(k, [0] * 4), o)]
                row.append(f"{name} {(o[0] + o[1]) / o[3] * 100:5.1f}%（錯 {o[0]} 漏 {o[1]} 多 {o[2]}／{o[3]}）")
            print(f"   {s['group']} {s['id']:12s} " + "  ".join(row), flush=True)
    for (g, name), o in total.items():
        print(f"平均 {g} {name} 漏聽＋聽錯 {(o[0] + o[1]) / o[3] * 100:.1f}% 多 {o[2] / o[3] * 100:.1f}%")


if __name__ == "__main__":
    main()
