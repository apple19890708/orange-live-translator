"""自動更新（12-08 使用者要求：發新版後，朋友下次開啟程式就自動更新，不用自己下載解壓縮）。

開啟程式時、載入模型和開連線之前執行：
1. 查 GitHub Releases 最新版（只送一個查詢，不帶任何使用者資料）；沒有比目前新就照常啟動。
2. 下載 `OrangeLiveTranslate-版本.zip` 和核對檔 `.sha256.txt` 到 `cache/update/`，核對指紋。
3. 解壓縮，確認裡面的 VERSION 和標籤一致，再覆蓋到安裝資料夾。不會碰 config.yaml、glossary.yaml、
   user_state.json、logs/（包裡本來就沒有）；正在使用中的 exe 先改名成 .old，下次開啟時刪掉。
4. 執行新版的 `install.ps1 -Update`（不問問題：補裝新版需要的套件、缺的模型），輸出寫到 `logs/update.log`。
5. 重新啟動程式。`cache/update/` 用完就刪。

不會自動更新的情況：開發用的資料夾（有 .git）、設定 `update.auto: false`、`update.repo` 空白、
用 --file／--no-overlay 測試。下載或核對失敗：照常用舊版啟動，同一版當天不再試。
"""
from __future__ import annotations

import hashlib
import os
import shutil
import subprocess
import sys
import threading
import zipfile
from datetime import date
from pathlib import Path
from typing import Callable

from . import __version__
from .updates import is_newer

PRIVATE = {"config.yaml", "glossary.yaml", "user_state.json"}
PRIVATE_DIRS = {"logs", "cache", ".venv", ".git", "tuning"}
NAME = "OrangeLiveTranslate"


def enabled(cfg_update: dict, root: Path) -> bool:
    cfg_update = cfg_update or {}
    repo = str(cfg_update.get("repo") or "").strip()
    if (root / ".git").exists():   # 開發用的資料夾：程式碼由 git 管，不能被安裝包蓋掉
        return False
    return bool(cfg_update.get("auto", True)) and bool(repo) and "/" in repo


def fetch_release(repo: str, timeout: float = 5.0) -> dict | None:
    import httpx

    try:
        r = httpx.get(f"https://api.github.com/repos/{repo}/releases/latest", timeout=timeout,
                      headers={"Accept": "application/vnd.github+json",
                               "User-Agent": "OrangeLiveTranslate-update-check"})
        return r.json() if r.status_code == 200 else None
    except Exception:
        return None


def pick_assets(release: dict) -> tuple[str, str, str] | None:
    """回傳 (版本, zip 網址, 核對檔網址)；Release 沒附這兩個檔案就是 None。"""
    version = str(release.get("tag_name", "")).lstrip("vV")
    urls = {a.get("name"): a.get("browser_download_url") for a in release.get("assets") or []}
    z, s = urls.get(f"{NAME}-{version}.zip"), urls.get(f"{NAME}-{version}.sha256.txt")
    if not (version and z and s):
        return None
    return version, z, s


def sha_ok(path: Path, sha_text: str) -> bool:
    want = (sha_text.split() or [""])[0].strip().lower()
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return len(want) == 64 and h.hexdigest() == want


def download(url: str, dst: Path, progress: Callable[[int, int], None] | None = None, timeout: float = 30.0) -> None:
    import httpx

    with httpx.stream("GET", url, follow_redirects=True, timeout=timeout,
                      headers={"User-Agent": "OrangeLiveTranslate-update"}) as r:
        r.raise_for_status()
        total = int(r.headers.get("content-length") or 0)
        done = 0
        with open(dst, "wb") as f:
            for chunk in r.iter_bytes(1 << 16):
                f.write(chunk)
                done += len(chunk)
                if progress:
                    progress(done, total)


def extract(zip_path: Path, dst: Path) -> Path:
    """解壓縮並回傳包裡的程式資料夾（OrangeLiveTranslate/）；路徑不安全（../）就拒絕。"""
    if dst.exists():
        shutil.rmtree(dst)
    dst.mkdir(parents=True)
    with zipfile.ZipFile(zip_path) as z:
        for name in z.namelist():
            target = (dst / name).resolve()
            if not str(target).startswith(str(dst.resolve())):
                raise ValueError(f"安裝包裡有不安全的路徑：{name}")
        z.extractall(dst)
    top = dst / NAME
    return top if top.is_dir() else dst


def apply_files(src: Path, root: Path) -> int:
    """把新版檔案覆蓋到安裝資料夾；不碰使用者的私人檔案。回傳覆蓋的檔案數。"""
    n = 0
    for f in sorted(src.rglob("*")):
        if not f.is_file():
            continue
        rel = f.relative_to(src)
        if rel.name in PRIVATE or (rel.parts and rel.parts[0] in PRIVATE_DIRS):
            continue
        out = root / rel
        out.parent.mkdir(parents=True, exist_ok=True)
        try:
            shutil.copy2(f, out)
        except PermissionError:
            # 正在執行的 exe 不能覆蓋，但可以改名：舊的改成 .old，下次開啟時刪掉
            old = out.with_name(out.name + ".old")
            if old.exists():
                old.unlink()
            os.replace(out, old)
            shutil.copy2(f, out)
        n += 1
    return n


def cleanup_old(root: Path) -> None:
    for old in root.glob("*.old"):
        try:
            old.unlink()
        except OSError:
            pass


def run_installer(root: Path, log_path: Path, timeout: float = 1800) -> int:
    """執行新版 install.ps1 -Update（補裝套件、缺的模型；不問問題），回傳結束碼。"""
    log_path.parent.mkdir(parents=True, exist_ok=True)
    # 腳本讀不懂（語法錯誤）時 $LASTEXITCODE 是空的、會被當成成功，所以用 try 接住並回傳 1
    cmd = ["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-Command",
           "[Console]::OutputEncoding = [Text.Encoding]::UTF8; $ErrorActionPreference = 'Stop'; "
           "try { & '.\\install.ps1' -Update; if ($LASTEXITCODE -ne 0) { exit 1 }; exit 0 } "
           "catch { Write-Output $_; exit 1 }"]
    with open(log_path, "w", encoding="utf-8") as log:
        try:
            return subprocess.run(cmd, cwd=str(root), stdout=log, stderr=subprocess.STDOUT,
                                  stdin=subprocess.DEVNULL, timeout=timeout,
                                  creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)).returncode
        except subprocess.TimeoutExpired:
            log.write("\n更新逾時\n")
            return 1


def restart(root: Path, argv: list[str]) -> None:
    """用同一個 Python 重新啟動程式，並更新 logs/app.pid（exe 用它判斷程式是否在執行）。"""
    logs = root / "logs"
    logs.mkdir(exist_ok=True)
    env = dict(os.environ)
    env["PYTHONPATH"] = str(root / "src")
    log = open(logs / "app.log", "a", encoding="utf-8")
    proc = subprocess.Popen([sys.executable, "-m", "live_translator", *argv], cwd=str(root), env=env,
                            stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)
                            | getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0))
    (logs / "app.pid").write_text(str(proc.pid))


def update_to(root: Path, version: str, zip_url: str, sha_url: str,
              say: Callable[[str], None]) -> str:
    """下載、核對、覆蓋、補裝。回傳 "ok"、"skipped"（還沒動到檔案）或 "partial"（檔案已覆蓋、補裝失敗）。"""
    work = root / "cache" / "update"
    work.mkdir(parents=True, exist_ok=True)
    try:
        zip_path = work / f"{NAME}-{version}.zip"
        say(f"發現新版 {version}，下載中…")
        shown = {"pct": -10}

        def progress(done: int, total: int) -> None:
            pct = done * 100 // total if total else 0
            if pct >= shown["pct"] + 10:   # 每 10% 更新一次，紀錄不要洗版
                shown["pct"] = pct
                say(f"發現新版 {version}，下載中… {pct}%")

        download(zip_url, zip_path, progress)
        sha_path = work / "sha256.txt"
        download(sha_url, sha_path)
        if not sha_ok(zip_path, sha_path.read_text(encoding="utf-8", errors="replace")):
            say("新版檔案核對不符，這次先不更新")
            return "skipped"
        src = extract(zip_path, work / "new")
        if (src / "VERSION").read_text(encoding="utf-8").strip() != version:
            say("新版檔案的版本不符，這次先不更新")
            return "skipped"
    except Exception as e:
        print(f"[update] 下載失敗：{e!r}")
        say("下載新版失敗，這次先用舊版")
        shutil.rmtree(work, ignore_errors=True)
        return "skipped"
    try:
        n = apply_files(src, root)
        print(f"[update] 已覆蓋 {n} 個檔案 → {version}")
    except Exception as e:
        print(f"[update] 覆蓋檔案失敗：{e!r}")
        shutil.rmtree(work, ignore_errors=True)
        return "partial"
    shutil.rmtree(work, ignore_errors=True)
    say(f"更新到 {version}：補裝新版需要的套件（可能要幾分鐘，請不要關機）…")
    code = run_installer(root, root / "logs" / "update.log")
    return "ok" if code == 0 else "partial"


def find_update(cfg_update: dict, root: Path,
                fetch: Callable[[str], dict | None] = fetch_release) -> tuple[str, str, str] | None:
    """有可以自動更新的新版就回傳 (版本, zip 網址, 核對檔網址)。"""
    cleanup_old(root)
    if not enabled(cfg_update, root):
        return None
    from .user_state import load_state

    release = fetch(str(cfg_update["repo"]).strip())
    if not release:
        return None
    assets = pick_assets(release)
    if not assets or not is_newer(assets[0], __version__):
        return None
    if load_state().get("update_failed") == f"{assets[0]}@{date.today().isoformat()}":
        return None   # 今天已經失敗過，不要每次開啟都重試
    return assets


def maybe_update(cfg_update: dict, root: Path, argv: list[str],
                 fetch: Callable[[str], dict | None] = fetch_release,
                 run: Callable[..., str] = update_to,
                 relaunch: Callable[[Path, list[str]], None] = restart,
                 ui_factory: Callable[[], "_Progress"] | None = None) -> bool:
    """有新版就更新並重新啟動，回傳 True（呼叫的人要直接結束）；沒有更新回傳 False，照常啟動。
    要在主執行緒呼叫（更新視窗在主執行緒，下載和補裝在背景執行緒）。"""
    found = find_update(cfg_update, root, fetch)
    if not found:
        return False
    from .user_state import save_state

    version = found[0]
    ui = (ui_factory or _Progress)()
    try:
        result = ui.run_bg(lambda: run(root, *found, ui.say))
    except Exception as e:
        print(f"[update] 自動更新出錯：{e!r}")
        result = "skipped"
    if result == "ok":
        ui.done(f"已更新到 {version}，重新開啟中…")
        relaunch(root, argv)
        return True
    save_state(update_failed=f"{version}@{date.today().isoformat()}")
    if result == "partial":
        ui.done(f"更新到 {version} 沒有完成：請在安裝資料夾雙擊「安裝.bat」再執行一次。"
                "（詳細記錄在 logs 資料夾的 update.log）", ms=15000)
        relaunch(root, argv)
        return True
    ui.done(None)
    return False


class _Progress:
    """更新時的小視窗（畫面上方中間）。在主執行緒建立；背景執行緒用訊號更新文字。沒有視窗環境時只印出。"""

    def __init__(self):
        self.win = None
        try:
            from PySide6.QtCore import QObject, Qt, Signal
            from PySide6.QtWidgets import QApplication, QLabel

            class Bridge(QObject):
                text = Signal(str)

            self.app = QApplication.instance() or QApplication([])
            w = QLabel("檢查新版…")
            w.setWindowTitle("Orange Live Translate 更新")
            w.setWindowFlags(Qt.WindowStaysOnTopHint | Qt.FramelessWindowHint | Qt.Tool)
            w.setStyleSheet("QLabel{background:#222;color:white;padding:14px 22px;border-radius:8px;"
                            "font-family:'Microsoft JhengHei';font-size:15px;}")
            w.setWordWrap(True)
            w.setFixedWidth(520)
            self.bridge = Bridge()
            self.bridge.text.connect(lambda t: (w.setText(t), w.adjustSize()))
            g = self.app.primaryScreen().availableGeometry()
            w.adjustSize()
            w.move(g.center().x() - 260, g.top() + 80)
            w.show()
            self.win = w
            self.app.processEvents()
        except Exception:
            self.win = None

    def say(self, text: str) -> None:
        print(f"[update] {text}", flush=True)
        if self.win is not None:
            self.bridge.text.emit(text)   # 跨執行緒：Qt 會排到主執行緒處理

    def run_bg(self, fn: Callable[[], str]) -> str:
        """在背景執行緒跑 fn，主執行緒持續處理視窗事件（下載時視窗不會卡住）。"""
        if self.win is None:
            return fn()
        out: dict = {}

        def work():
            try:
                out["v"] = fn()
            except Exception as e:
                out["e"] = e

        t = threading.Thread(target=work, daemon=True)
        t.start()
        while t.is_alive():
            self.app.processEvents()
            t.join(0.05)
        self.app.processEvents()
        if "e" in out:
            raise out["e"]
        return out["v"]

    def done(self, text: str | None, ms: int = 2500) -> None:
        if text:
            self.say(text)
        if self.win is None:
            return
        from PySide6.QtCore import QEventLoop, QTimer

        if text:
            loop = QEventLoop()
            QTimer.singleShot(ms, loop.quit)
            loop.exec()
        self.win.close()
        self.app.processEvents()


