"""分辨說話者的真實多人考題（終極目標 2，E261）：熱千めら 講話固定帶「のじゃ」，所以多人影片裡這些句子一定是她。

  .venv/Scripts/python.exe -X utf8 tuning/diar_real.py 25,6,264,222 340,40,40,300

參數是 step,look,fifo,update（見 asr/speakers.py 的 LIVE、OFFLINE），只用處理器，即時設定一組約 5 分鐘。
考題在 tuning/benchmark/diar_cues.json（只有時間）：me＝她的句子、other＝確定是別人的句子（叫她名字、用別人的自稱）。
分數＝（她的句子標成同一人的比例＋別人的句子沒標成她的比例）÷2，亂猜約 50%。句數少，差 10 分以內當成一樣。"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "src")]
import numpy as np  # noqa: E402

from diar_exam import app, label, pcm  # noqa: E402


def score(act: np.ndarray, me: list, other: list) -> float:
    a, b = np.array(label(act, me)), np.array(label(act, other))
    return max(((a == k).mean() + (b != k).mean()) / 2 for k in range(act.shape[1])) * 100


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("specs", nargs="+", help="step,look,fifo,update")
    ap.add_argument("--threads", type=int, default=4)
    a = ap.parse_args()
    import psutil

    psutil.Process().nice(psutil.IDLE_PRIORITY_CLASS if os.name == "nt" else 19)
    cues = json.loads((HERE / "benchmark" / "diar_cues.json").read_text(encoding="utf-8"))
    print("考題", {v: (len(c["me"]), len(c["other"])) for v, c in cues.items()})
    for spec in a.specs:
        t, got = time.time(), [score(app(pcm(v), spec, a.threads), c["me"], c["other"]) for v, c in cues.items()]
        print(f"{spec:18s} " + " ".join(f"{x:5.1f}" for x in got) + f"　平均 {np.mean(got):.1f}（{time.time() - t:.0f} 秒）", flush=True)
