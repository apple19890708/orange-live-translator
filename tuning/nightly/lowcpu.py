"""用最低優先權、最後 4 個執行緒跑一支腳本（使用者可能在用電腦）：python tuning/nightly/lowcpu.py 腳本.py 參數…
好幾個一起跑時都擠在同一組執行緒，合計不會超過 4 個。子行程會沿用。"""
import runpy
import sys
from pathlib import Path

import psutil

me = psutil.Process()
me.nice(psutil.IDLE_PRIORITY_CLASS)
me.cpu_affinity(list(range(psutil.cpu_count()))[-4:])
if sys.argv[1] == "-m":
    sys.argv = sys.argv[2:]
    sys.path.insert(0, "")
    runpy.run_module(sys.argv[0], run_name="__main__", alter_sys=True)
else:
    sys.argv = sys.argv[1:]
    sys.path[0] = str(Path(sys.argv[0]).resolve().parent)
    runpy.run_path(sys.argv[0], run_name="__main__")
