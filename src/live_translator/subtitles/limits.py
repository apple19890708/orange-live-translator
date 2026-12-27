"""控制向 YouTube 抓字幕的次數，避免被當成機器人擋掉（12-24 起被擋：429、「confirm you're not a bot」）。

- 影片開著滿 OPEN_WAIT 秒才抓：Shorts 一直滑、影片點錯馬上換掉，都不會抓。
- 兩次抓取至少隔 GAP 秒，一小時最多 PER_HOUR 次。
- 沒有字幕、直播中的影片記一段時間，重新整理或重新連線時不再問一次。
- 被擋時先停 COOLDOWN 秒，之後每次又被擋就加倍（最長 COOLDOWN_MAX）。停止期間完全不送請求。
狀態存在 cache/youtube_limits.json（重開程式也記得；筆數有上限，不會越來越大）。
"""
from __future__ import annotations

import json
import re
import threading
import time
from pathlib import Path
from typing import Callable

from ..config import ROOT

STATE = ROOT / "cache" / "youtube_limits.json"
OPEN_WAIT = 3.0
GAP = 15.0
PER_HOUR = 20
COOLDOWN = 3600.0
COOLDOWN_MAX = 12 * 3600.0
REMEMBER = {"no_subs": 6 * 3600.0, "live": 600.0}
MAX_REMEMBER = 200

_BLOCK_RE = re.compile(r"not a bot|HTTP Error 429|Too Many Requests", re.I)


class Blocked(Exception):
    """暫時不向 YouTube 抓字幕；訊息直接顯示給使用者。"""


def is_block_error(e: BaseException) -> bool:
    return bool(_BLOCK_RE.search(str(e)))


class FetchLimits:
    def __init__(self, path: Path | None = None, clock: Callable[[], float] = time.time,
                 sleep: Callable[[float], None] = time.sleep):
        self.path = path or STATE
        self._clock, self._sleep = clock, sleep
        self._lock = threading.Lock()
        d = self._load()
        self.blocked_until = float(d.get("blocked_until", 0))
        self.strikes = int(d.get("strikes", 0))
        self.times: list[float] = [float(t) for t in d.get("times", [])][-PER_HOUR:]
        self.known: dict[str, list] = dict(d.get("known", {}))

    def _load(self) -> dict:
        try:
            d = json.loads(self.path.read_text(encoding="utf-8"))
            return d if isinstance(d, dict) else {}
        except (OSError, ValueError):
            return {}

    def _save(self) -> None:
        now = self._clock()
        keep = [(v, r) for v, r in self.known.items() if now - r[1] < REMEMBER.get(r[0], 0)]
        self.known = dict(sorted(keep, key=lambda x: x[1][1])[-MAX_REMEMBER:])
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.path.with_suffix(".tmp")
            tmp.write_text(json.dumps({"blocked_until": self.blocked_until, "strikes": self.strikes,
                                       "times": self.times, "known": self.known}), encoding="utf-8")
            tmp.replace(self.path)
        except OSError as e:
            print(f"[subs] 抓取限制的狀態存不進去：{e!r}")

    def remembered(self, video_id: str) -> str:
        """最近問過、確定沒字幕或直播中的影片回傳 "no_subs"／"live"，其他回傳空字串。"""
        kind, t = self.known.get(video_id, ("", 0.0))
        return kind if kind and self._clock() - t < REMEMBER.get(kind, 0) else ""

    def check_blocked(self) -> None:
        if self._clock() < self.blocked_until:
            raise Blocked(f"YouTube 暫時不讓程式抓字幕，{self._at(self.blocked_until)} 後再試；現在可以先用即時聽譯")

    def before_fetch(self, check: Callable[[], None] | None = None) -> None:
        """要送請求前呼叫：等到可以送為止。check 在影片已經換掉時丟例外（就不抓了）；沒給 check 時不等 OPEN_WAIT。"""
        self.check_blocked()
        start = self._clock()
        ready = start + OPEN_WAIT if check else start
        while True:
            if check:
                check()
            now = self._clock()
            recent = [t for t in self.times if now - t < 3600]
            if len(recent) >= PER_HOUR:
                raise Blocked(f"一小時內已經抓了 {PER_HOUR} 部影片的字幕，為了不被 YouTube 擋，"
                              f"{self._at(recent[0] + 3600)} 後再試；現在可以先用即時聽譯")
            until = max(ready, recent[-1] + GAP if recent else 0.0)
            if now >= until:
                break
            self._sleep(min(0.25, until - now))
        with self._lock:
            self.times = [*recent, now][-PER_HOUR:]
            self._save()

    def ok(self) -> None:
        with self._lock:
            self.blocked_until, self.strikes = 0.0, 0
            self._save()

    def remember(self, video_id: str, kind: str) -> None:
        """抓得到影片資料、但沒有字幕或正在直播：YouTube 沒有擋。"""
        with self._lock:
            self.blocked_until, self.strikes = 0.0, 0
            self.known[video_id] = [kind, self._clock()]
            self._save()

    def blocked(self) -> None:
        with self._lock:
            wait = min(COOLDOWN * 2 ** self.strikes, COOLDOWN_MAX)
            self.strikes = min(self.strikes + 1, 10)
            self.blocked_until = self._clock() + wait
            self._save()
        print(f"[subs] 被 YouTube 擋（請求太多次），{wait / 3600:.0f} 小時內不再抓")

    @staticmethod
    def _at(t: float) -> str:
        lt = time.localtime(t)
        day = "" if time.strftime("%Y%m%d", lt) == time.strftime("%Y%m%d") else "明天 "
        return day + time.strftime("%H:%M", lt)


_shared: FetchLimits | None = None


def shared() -> FetchLimits:
    global _shared
    if _shared is None:
        _shared = FetchLimits()
    return _shared
