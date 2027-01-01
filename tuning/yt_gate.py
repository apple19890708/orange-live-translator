"""優化任務向 YouTube 下載前的關卡（12-25 使用者：可以每天抓多部，但不要一次請求太多）。

一天抓幾部不設上限（2027-01-01 使用者：沒有要求過「每天最多 3 部」，那是 Claude 自己加的）；兩部之間至少隔 GAP_H 小時；程式抓字幕被擋的期間不下載；
下載被拒（403、429、要求登入）就等 RETRY_H 小時再試（12-25 使用者要求）。
用指令列直接跑 yt-dlp 時：下載前先跑 `python tuning/yt_gate.py`（結束碼 0 才能下載），被拒絕就跑 `python tuning/yt_gate.py refused`。
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
STATE = ROOT / "cache" / "youtube_tuning.json"
GAP_H = 2.0
RETRY_H = 4.0
# 每個請求之間、每個檔案之間停幾秒
# js_runtimes：yt-dlp 抓 YouTube 需要 JavaScript 執行環境（預設只認 deno，這台裝的是 Node）和 yt-dlp-ejs 套件；
# 少了會時好時壞、聲音常被拒絕（403），2027-01-01 查到
YDL_SLEEP = {"sleep_interval_requests": 3, "sleep_interval": 10, "max_sleep_interval": 30,
             "js_runtimes": {"node": {}}}
CLI_SLEEP = ["--sleep-requests", "3", "--sleep-interval", "10", "--max-sleep-interval", "30",
             "--js-runtimes", "node"]


def _read(p: Path) -> dict:
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def _today(state: Path) -> dict:
    d = _read(state)
    today = time.strftime("%Y-%m-%d")
    return d if d.get("date") == today else {"date": today, "count": 0, "last": d.get("last", 0),
                                              "retry_after": d.get("retry_after", 0)}


def _write(state: Path, d: dict) -> None:
    state.parent.mkdir(parents=True, exist_ok=True)
    state.write_text(json.dumps(d), encoding="utf-8")


def before_download(state: Path = STATE, app_state: Path | None = None) -> None:
    d = _today(state)
    if time.time() < float(_read(app_state or ROOT / "cache" / "youtube_limits.json").get("blocked_until", 0)):
        raise SystemExit("YouTube 正在擋，先不下載")
    retry = float(d.get("retry_after", 0))
    if time.time() < retry:
        raise SystemExit(f"剛被 YouTube 拒絕過，{time.strftime('%m-%d %H:%M', time.localtime(retry))} 後再試")
    nxt = float(d.get("last", 0)) + GAP_H * 3600
    if time.time() < nxt:
        raise SystemExit(f"離上一部不到 {GAP_H:g} 小時，{time.strftime('%H:%M', time.localtime(nxt))} 後再抓")
    _write(state, {**d, "count": d["count"] + 1, "last": time.time()})


def refused(state: Path = STATE) -> None:
    """下載被拒：RETRY_H 小時內不再試。"""
    _write(state, {**_today(state), "retry_after": time.time() + RETRY_H * 3600})


if __name__ == "__main__":
    if sys.argv[1:] == ["refused"]:
        refused()
        print(f"記下來了，{RETRY_H:g} 小時後才能再試")
    else:
        before_download()
        print("可以下載 1 部")
