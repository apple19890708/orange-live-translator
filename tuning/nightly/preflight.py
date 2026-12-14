"""夜間任務開工檢查：使用者的程式在不在用、Ollama、顯示卡、硬碟。

  .venv\\Scripts\\python.exe tuning\\nightly\\preflight.py

結束碼：0 = 可以用顯示卡；2 = 使用者的程式正在用（不要跑評測）；3 = Ollama 沒開（不要跑翻譯評測）；
4 = 不在執行期間或已暫停；5 = 另一個對話正在跑夜間工作（LOCK 檔 3 小時內更新過）。
"""
from __future__ import annotations

import ctypes
import json
import shutil
import socket
import subprocess
import sys
import time
import urllib.request
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
LOGS = ROOT / "logs"
# 12-09 起改成使用者呼叫才開始（不再每晚自動跑），所以沒有試跑期限。
# 這次做到幾點：tuning/nightly/END_AT（例：2026-12-10 07:00，使用者說「做到幾點」時寫入）；
# 沒有這個檔案、或時間已經過了 → 開始後 8 小時。收尾時刪掉 END_AT。
RUN_HOURS = 8


def end_time(now: datetime | None = None) -> datetime:
    from datetime import timedelta

    now = now or datetime.now()
    f = ROOT / "tuning" / "nightly" / "END_AT"
    try:
        t = datetime.strptime(f.read_text(encoding="utf-8").strip(), "%Y-%m-%d %H:%M")
        if t > now:
            return t
    except (OSError, ValueError):
        pass
    return now + timedelta(hours=RUN_HOURS)


def pid_alive(pid: int) -> bool:
    k = ctypes.windll.kernel32
    h = k.OpenProcess(0x1000, False, pid)   # PROCESS_QUERY_LIMITED_INFORMATION
    if not h:
        return False
    code = ctypes.c_ulong()
    k.GetExitCodeProcess(h, ctypes.byref(code))
    k.CloseHandle(h)
    return code.value == 259                 # STILL_ACTIVE


def is_our_app(pid: int) -> bool:
    """app.pid 的編號是不是真的是本程式。電腦重開後，編號可能被別的程式拿去用（12-13 誤判過）。
    讀不到命令列時當成「是」：寧可少跑評測，也不要和使用者搶顯示卡。"""
    if not pid_alive(pid):
        return False
    try:
        r = subprocess.run(
            ["powershell", "-NoProfile", "-Command",
             f"[Console]::OutputEncoding=[Text.Encoding]::UTF8; "
             f"$p = Get-CimInstance Win32_Process -Filter 'ProcessId={pid}'; $p.Name + '|' + $p.CommandLine"],
            capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=20)
        return looks_like_app(r.stdout)
    except (OSError, subprocess.SubprocessError):
        return True


def looks_like_app(info: str) -> bool:
    """info＝「執行檔名稱|命令列」。"""
    name, _, cmd = info.strip().partition("|")
    if not name:
        return True     # 讀不到
    if "python" not in name.lower():
        return False
    return not cmd or "live_translator" in cmd


def port_open(port: int) -> bool:
    with socket.socket() as s:
        s.settimeout(0.5)
        return s.connect_ex(("127.0.0.1", port)) == 0


def newest_pcm_growing() -> tuple[str, bool]:
    pcms = sorted(LOGS.glob("live-*.pcm"), key=lambda p: p.stat().st_mtime)
    if not pcms:
        return "", False
    p = pcms[-1]
    a = p.stat().st_size
    time.sleep(5)
    return p.name, p.stat().st_size > a


def main() -> int:
    out: dict = {"時間": datetime.now().strftime("%Y-%m-%d %H:%M")}
    end = end_time()
    out["這次結束時間"] = f"{end:%Y-%m-%d %H:%M}（{end:%H:%M} 前 30 分開始收尾）"
    out["暫停開關"] = (ROOT / "tuning" / "nightly" / "PAUSE").exists()
    lock = ROOT / "tuning" / "nightly" / "LOCK"
    out["另一個對話在跑"] = lock.exists() and time.time() - lock.stat().st_mtime < 3 * 3600

    pid = None
    try:
        pid = int((LOGS / "app.pid").read_text().strip())
    except (OSError, ValueError):
        pass
    out["程式行程"] = bool(pid and is_our_app(pid))
    out["8765 有人在聽"] = port_open(8765)
    name, growing = newest_pcm_growing()
    out["最新錄音"] = name
    out["錄音還在變大"] = growing
    in_use = out["程式行程"] or out["8765 有人在聽"] or growing

    try:
        with urllib.request.urlopen("http://127.0.0.1:11434/api/ps", timeout=3) as r:
            ps = json.load(r).get("models", [])
        out["Ollama"] = "有開"
        out["Ollama 載入中"] = [m["name"] for m in ps]
        ollama_ok = True
    except Exception:
        out["Ollama"] = "沒開"
        ollama_ok = False

    try:
        used, total = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used,memory.total", "--format=csv,noheader,nounits"],
            text=True).split(",")
        out["顯示記憶體"] = f"{int(used) / 1024:.1f}／{int(total) / 1024:.1f} GB"
    except Exception as e:
        out["顯示記憶體"] = f"讀不到（{e}）"
    out["D 槽剩餘"] = f"{shutil.disk_usage(ROOT).free / 2**30:.0f} GB"

    dirty = subprocess.run(["git", "status", "--short"], cwd=ROOT, capture_output=True, text=True,
                           encoding="utf-8").stdout.splitlines()
    out["開工時未提交的檔案"] = dirty

    for k, v in out.items():
        print(f"{k}：{v}")
    if out["暫停開關"]:
        print("→ 已暫停（tuning/nightly/PAUSE）：不要做事")
        return 4
    if out["另一個對話在跑"]:
        print("→ 另一個對話正在跑夜間工作（tuning/nightly/LOCK）：不要跑評測")
        return 5
    if in_use:
        print("→ 使用者的程式正在用：不要跑用顯示卡的評測")
        return 2
    if not ollama_ok:
        print("→ Ollama 沒開：不要跑翻譯評測")
        return 3
    print("→ 可以開始")
    return 0


if __name__ == "__main__":
    sys.exit(main())
