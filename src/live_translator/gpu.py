"""讓 CTranslate2 找得到 pip 安裝的 CUDA DLL（cuBLAS、cuDNN）。要在 import faster_whisper 之前呼叫。"""
from __future__ import annotations

import os
import subprocess
import sys
from functools import lru_cache
from pathlib import Path

_done = False


def setup_cuda_dlls() -> list[str]:
    global _done
    if _done or sys.platform != "win32":
        return []
    _done = True
    added = []
    for sp in map(Path, sys.path):
        nv = sp / "nvidia"
        if not nv.is_dir():
            continue
        for bin_dir in nv.glob("*/bin"):
            os.add_dll_directory(str(bin_dir))
            os.environ["PATH"] = str(bin_dir) + os.pathsep + os.environ.get("PATH", "")
            added.append(str(bin_dir))
    return added


@lru_cache(maxsize=1)
def total_vram_mb() -> int:
    """第一張 NVIDIA 顯示卡的顯示記憶體總量（MB）；查不到回傳 0。"""
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=memory.total", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=10,
                             creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)).stdout
        return int(float(out.strip().splitlines()[0]))
    except Exception:
        return 0
