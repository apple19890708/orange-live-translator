"""自動清理：程式和調校工具會一直產生的檔案都要有上限，不能無限變大（11-26 使用者要求）。

- 新的、會持續產生檔案的功能，都要在這裡（或寫檔的地方）加上數量或大小上限。
- 只清自己產生、可以重新產生或已經記錄過結果的檔案；使用者的設定、詞彙表、基準答案不動。
"""
from __future__ import annotations

import threading
from pathlib import Path

LOG_CHECK_S = 600   # 程式開著時，每幾秒檢查一次 Ollama 紀錄檔的大小


def prune(directory: Path, pattern: str, keep: int | None = None, max_mb: float | None = None) -> list[Path]:
    """只留最新的 keep 個檔案、且總大小不超過 max_mb（舊的先刪）。回傳刪掉的檔案。"""
    directory = Path(directory)
    if not directory.is_dir():
        return []
    files = sorted((p for p in directory.glob(pattern) if p.is_file()),
                   key=lambda p: p.stat().st_mtime, reverse=True)
    removed: list[Path] = []
    total = 0.0
    for i, p in enumerate(files):
        size = p.stat().st_size / 1024 / 1024
        too_many = keep is not None and i >= keep
        too_big = max_mb is not None and total + size > max_mb and i > 0
        if too_many or too_big:
            try:
                p.unlink()
                removed.append(p)
            except OSError:
                pass
        else:
            total += size
    return removed


def startup_cleanup(cfg) -> None:
    """程式啟動時清一次：字幕紀錄、影片字幕快取、Ollama 的紀錄檔。"""
    from .config import ROOT

    log = cfg.get("log", {}) or {}
    logs = ROOT / "logs"
    keep_srt = int(log.get("keep_srt", 100) or 0)
    n = 0
    if keep_srt > 0:
        for pat in ("live-*.srt", "live-*.meta.json", "live-*.refined.md", "live-*.flags.jsonl"):
            n += len(prune(logs, pat, keep=keep_srt))
    subs_mb = float(log.get("subs_cache_mb", 200) or 0)
    if subs_mb > 0:
        n += len(prune(ROOT / "cache" / "subs", "*.json", max_mb=subs_mb))
        n += len(prune(ROOT / "cache" / "subs", "*.tmp", keep=0))
    docs_mb = float(log.get("docs_cache_mb", 50) or 0)
    if docs_mb > 0:
        n += len(prune(ROOT / "cache" / "docs", "*.json", max_mb=docs_mb))
        n += len(prune(ROOT / "cache" / "docs", "*.tmp", keep=0))
    if n:
        print(f"[清理] 刪掉 {n} 個舊的字幕紀錄／翻譯快取")
    if (cfg.get("translate", {}) or {}).get("provider", "ollama") == "ollama":
        from .translate.ollama import trim_ollama_log

        freed = trim_ollama_log(float(log.get("trim_ollama_log_mb", 500) or 0))
        if freed:
            print(f"[清理] 清掉 Ollama 紀錄檔 {freed / 1024 / 1024:.0f}MB")
        watch_ollama_log(float(log.get("trim_ollama_log_mb", 500) or 0))


_watching = False


def watch_ollama_log(limit_mb: float, every_s: float = LOG_CHECK_S, stop: threading.Event | None = None) -> threading.Thread | None:
    """程式開著時也定期檢查 Ollama 紀錄檔（只在啟動時清的話，長時間聽譯會一直長；12-13 有過 55GB）。
    背景執行緒，程式結束就跟著結束；重複呼叫只會開一個。limit_mb <= 0 就不做。"""
    global _watching
    if limit_mb <= 0 or (_watching and stop is None):
        return None
    if stop is None:
        _watching = True
        stop = threading.Event()

    def loop() -> None:
        from .translate import ollama

        while not stop.wait(every_s):
            try:
                freed = ollama.trim_ollama_log(limit_mb)
                if freed:
                    print(f"[清理] 清掉 Ollama 紀錄檔 {freed / 1024 / 1024:.0f}MB")
            except Exception as e:  # noqa: BLE001  清理失敗不影響聽譯，下次再試
                print(f"[清理] Ollama 紀錄檔檢查失敗：{e!r}")

    t = threading.Thread(target=loop, name="ollama-log-watch", daemon=True)
    t.start()
    return t
