"""分辨說話者：聲音記憶的幾種用法（終極目標 2，接 E261）。只用處理器。
預設一次一題、綁在 4 個執行緒（使用者玩遊戲時的上限）；確定沒人用電腦才加 --jobs、--cores。

  .venv/Scripts/python.exe -X utf8 tuning/diar_memory.py live off off2 seed60 seed120

live＝即時設定、off＝精聽設定、off2＝精聽聽兩遍（第二遍帶著第一遍最後的聲音記憶從頭聽）、
seedN＝即時，但每 N 秒用精聽設定重聽最近 10 分鐘，把聲音記憶換成重聽的（即時只用得到當時以前的聲音）。
考題：真實 3 部（diar_cues.json，亂猜約 50）＋合成對話（不同人、不同亂數），合成的一句一題。
合成的句子時間來自 cache/asr_finals/（eval_translation.py --reuse-asr 留下的聽寫）。"""
import argparse
import json
import pickle
import random
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "src")]
import numpy as np  # noqa: E402

from diar_exam import build, label, pcm  # noqa: E402
from diar_real import score  # noqa: E402

SR = 16000
PEOPLE = ["Hbi4avt9bH4", "q1rMeIHisV4", "TKSfzRnnUto", "JFVqAnxfRNo", "fcbtuK3c-vk", "OFl-6uUPnbA",
          "U5mW08Yq3wA", "QHgP0HhbxCs", "9SbKGy803eI"]   # 各是不同主播的單人影片


def sentences(vid):
    fs = sorted((HERE.parent / "cache" / "asr_finals").glob(f"{vid}-*.pkl"), key=lambda p: p.stat().st_mtime)
    return [(f.start, f.end, f.source) for f in pickle.load(open(fs[-1], "rb"))] if fs else None


def diar(kind, threads):
    from live_translator.asr.speakers import LIVE, OFFLINE, Diarizer, model_path
    return Diarizer(model_path(), **(LIVE if kind == "live" else OFFLINE), threads=threads)


def run(d, x, end=True):
    for i in range(0, len(x), SR * 30):
        d.feed(x[i:i + SR * 30])
    if end:
        d.feed(np.zeros(0, np.float32), end=True)
    return d.activity


def match(a, b):
    """b 的第幾聲道＝a 的第幾聲道（同一段時間說話最重疊的配對）。回傳 p，b[:, p[i]] 對應 a[:, i]。"""
    from scipy.optimize import linear_sum_assignment
    n = min(len(a), len(b))
    a, b = (a[:n] > 0.5).astype(float), (b[:n] > 0.5).astype(float)
    return linear_sum_assignment(-(a.T @ b))[1]


def activity(x, how, threads):
    if how in ("live", "off"):
        return run(diar(how, threads), x)
    if how == "off2":
        d = diar("off", threads)
        run(d, x)
        mem = d.mem
        d.reset()
        mem.fifo = mem.fifo[:0]
        d.mem = mem
        return run(d, x)
    every, d, o = int(how[4:]), diar("live", threads), diar("off", threads)
    out, perm, pos = [], np.arange(8), 0
    while pos < len(x):
        nxt = min(len(x), pos + every * SR)
        d.feed(x[pos:nxt], end=nxt == len(x))
        out.append(d.activity[:, perm])
        d.parts, pos = [], nxt
        if pos < len(x):
            sofar = np.concatenate(out)
            a0 = max(0, pos - 600 * SR) // 1280
            o.reset()
            again = run(o, x[a0 * 1280:pos])
            perm = match(sofar[a0:], again)
            fifo = d.mem.fifo
            d.mem.cache, d.mem.probs, d.mem.compressed = o.mem.cache, o.mem.probs, o.mem.compressed
            d.mem.fifo = fifo
    return np.concatenate(out)


def job(name, spec, how, threads):
    import psutil
    psutil.Process().nice(psutil.IDLE_PRIORITY_CLASS)
    t = time.time()
    if isinstance(spec, dict):
        act = np.repeat(activity(pcm(name), how, threads) > 0.5, 8, 0)
        return name, how, score(act, spec["me"], spec["other"]), time.time() - t
    from scipy.optimize import linear_sum_assignment
    vids, seed, sec = spec
    x, turns = build(vids, {v: sentences(v) for v in vids}, sec, seed)
    lab = label(np.repeat(activity(x, how, threads) > 0.5, 8, 0), [(b, e) for b, e, _ in turns])
    m = np.zeros((len(vids), 8))
    for l, (_, _, w) in zip(lab, turns):
        if l >= 0:
            m[w, l] += 1
    r, c = linear_sum_assignment(-m)
    return name, how, m[r, c].sum() / len(turns) * 100, time.time() - t


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("how", nargs="+")
    ap.add_argument("--mix", type=int, default=6, help="合成對話幾組")
    ap.add_argument("--first", type=int, default=0, help="從第幾組開始（換一批沒看過的來驗證）")
    ap.add_argument("--sec", type=float, default=300)
    ap.add_argument("--jobs", type=int, default=1)
    ap.add_argument("--cores", type=int, default=4, help="最多用幾個執行緒（全部工作合計）")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--no-real", action="store_true")
    a = ap.parse_args()
    import psutil

    me = psutil.Process()
    me.nice(psutil.IDLE_PRIORITY_CLASS)
    me.cpu_affinity(me.cpu_affinity()[-a.cores:])   # 子行程會沿用
    have = [v for v in PEOPLE if sentences(v)]
    exams = {} if a.no_real else json.loads((HERE / "benchmark" / "diar_cues.json").read_text(encoding="utf-8"))
    n_real = len(exams)
    for s in range(a.first, a.first + a.mix):
        vids = random.Random(s).sample(have, 3 + s % 3)
        exams[f"合成{s}（{len(vids)}人）"] = (vids, s, a.sec)
    got = {}
    t0 = time.time()
    with ProcessPoolExecutor(a.jobs) as ex:
        for f in as_completed([ex.submit(job, n, s, h, a.threads) for h in a.how for n, s in exams.items()]):
            n, h, v, dt = f.result()
            got[n, h] = v
            print(f"  {n} {h} {v:.1f}（{dt:.0f} 秒）", flush=True)
    print(f"{'':16s}" + "".join(f"{h:>9s}" for h in a.how) + f"　共 {time.time() - t0:.0f} 秒")
    for n in exams:
        print(f"{n:16s}" + "".join(f"{got[n, h]:9.1f}" for h in a.how))
    names = list(exams)
    for title, part in (("真實平均", names[:n_real]), ("合成平均", names[n_real:])):
        if part:
            print(f"{title:16s}" + "".join(f"{np.mean([got[n, h] for n in part]):9.1f}" for h in a.how))
