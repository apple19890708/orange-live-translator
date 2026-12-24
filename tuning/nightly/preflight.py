"""夜間任務開工檢查：使用者的程式在不在用、Ollama、顯示卡、硬碟。

  .venv\\Scripts\\python.exe tuning\\nightly\\preflight.py

結束碼：0 = 可以用顯示卡；2 = 使用者的程式正在用（不要跑評測）；3 = Ollama 沒開（不要跑翻譯評測）；
4 = 不在執行期間或已暫停；5 = 另一個對話正在跑夜間工作（LOCK 檔 3 小時內更新過）；
6 = 平日自動觸發但今天已經跑完，或太晚觸發（18:00 以後）。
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
# 12-20 使用者決定：週一到週五 07:00～19:00 自動跑（排程每小時觸發一次，比較晚開電腦就從開機後開始）。
# 這次做到幾點：
#   1. tuning/nightly/END_AT（例：2026-12-10 07:00，使用者說「做到幾點」時由對話寫入）
#   2. 沒有 END_AT、平日 18:00 前開始 → 當天 19:00（DAY_END）
#   3. 其他（例：週末使用者按 Run now）→ 開始後 8 小時
# 收尾時刪掉 END_AT。
RUN_HOURS = 8
DAY_END = 19          # 平日自動跑的結束時刻
DAY_LAST_START = 18   # 這個時刻以後開始的平日自動跑，剩不到一小時，不做


def manual_end(now: datetime) -> datetime | None:
    f = ROOT / "tuning" / "nightly" / "END_AT"
    try:
        t = datetime.strptime(f.read_text(encoding="utf-8").strip(), "%Y-%m-%d %H:%M")
        return t if t > now else None
    except (OSError, ValueError):
        return None


def weekday_auto(now: datetime) -> bool:
    """平日白天的自動跑（沒有 END_AT 時）。"""
    return now.weekday() < 5 and now.hour < DAY_LAST_START


def end_time(now: datetime | None = None) -> datetime:
    from datetime import timedelta

    now = now or datetime.now()
    t = manual_end(now)
    if t:
        return t
    if weekday_auto(now):
        return now.replace(hour=DAY_END, minute=0, second=0, microsecond=0)
    return now + timedelta(hours=RUN_HOURS)


def done_today(now: datetime | None = None) -> bool:
    """沒有 END_AT 的自動觸發：今天已經寫過早報（跑完了）就不再跑。使用者指定時間的不受影響。"""
    now = now or datetime.now()
    if manual_end(now):
        return False
    return (ROOT / "tuning" / "reports" / f"nightly-{now:%Y%m%d}.md").exists()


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
    now = datetime.now()
    if done_today(now):
        print("→ 今天已經跑完（有今天的早報）：不要做事，直接結束")
        return 6
    if not manual_end(now) and now.weekday() < 5 and DAY_LAST_START <= now.hour < DAY_END:
        print(f"→ 平日 {DAY_LAST_START}:00 以後才觸發，到 {DAY_END}:00 不到一小時：不要做事，直接結束")
        return 6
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
