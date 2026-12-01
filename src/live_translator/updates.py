"""檢查新版：每天最多一次，查 GitHub Releases 最新版本，比目前新就通知（參考知了 Cicada，11-30）。

只送出一個查詢（不帶任何使用者資料、聲音、字幕）；設定 `update.repo` 空白或 `update.check: false` 就完全不查。
通知只開下載頁，不會自動下載或安裝。
"""
from __future__ import annotations

import threading
from datetime import date
from typing import Callable

from . import __version__


def parse_version(v: str) -> tuple[int, ...]:
    """「v0.3.1」「0.3.1」→ (0, 3, 1)；看不懂的部分略過。"""
    parts = []
    for x in str(v).strip().lstrip("vV").split("."):
        digits = "".join(ch for ch in x if ch.isdigit())
        if not digits:
            break
        parts.append(int(digits))
    return tuple(parts)


def is_newer(remote: str, local: str = __version__) -> bool:
    r, l = parse_version(remote), parse_version(local)
    return bool(r) and r > l


def fetch_latest(repo: str, timeout: float = 5.0) -> tuple[str, str] | None:
    """回傳 (版本標籤, 下載頁網址)；查不到、沒網路就是 None。"""
    import httpx

    try:
        r = httpx.get(f"https://api.github.com/repos/{repo}/releases/latest", timeout=timeout,
                      headers={"Accept": "application/vnd.github+json",
                               "User-Agent": "OrangeLiveTranslate-update-check"})
        if r.status_code != 200:
            return None
        data = r.json()
        return str(data.get("tag_name", "")), str(data.get("html_url", ""))
    except Exception:
        return None


def due_today(state: dict, today: str | None = None) -> bool:
    return state.get("update_checked") != (today or date.today().isoformat())


def check_in_background(cfg_update: dict, notify: Callable[[str, str], None],
                        fetch: Callable[[str], tuple[str, str] | None] = fetch_latest) -> threading.Thread | None:
    """設定允許、今天還沒查過才查；有新版就呼叫 notify(版本, 網址)。回傳背景執行緒（不查就是 None）。"""
    repo = str((cfg_update or {}).get("repo") or "").strip()
    if not (cfg_update or {}).get("check", True) or not repo or "/" not in repo:
        return None
    from .user_state import load_state, save_state

    if not due_today(load_state()):
        return None

    def run():
        latest = fetch(repo)
        if latest is None:
            return
        save_state(update_checked=date.today().isoformat())
        tag, url = latest
        if is_newer(tag):
            notify(tag.lstrip("vV"), url or f"https://github.com/{repo}/releases/latest")

    t = threading.Thread(target=run, daemon=True)
    t.start()
    return t
