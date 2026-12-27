"""判斷現在是不是在唱歌（唱歌優化計畫第 1 階段，I37）。

兩個條件都成立才算：
1. 分頁標題像歌回（歌枠、KARAOKE、Singing…），設定 `asr.song_mode: on` 時不看標題；
2. 聲音持續不斷：最近約 10 秒「最小聲的時候」和平均音量差不多。唱歌有伴奏墊著，聊天每句之間會安靜下來。
   12-24 量三位主播：唱歌多在 0.5～0.8，同一場的聊天多在 0.03～0.25。
所以同一場歌回的聊天、一般雜談的背景音樂都不會受影響。
"""
from __future__ import annotations

import re
from collections import deque

import numpy as np

SONG_TITLE = re.compile(r"歌枠|歌回|歌雜|歌雑|うたわく|弾き語り|カラオケ|karaoke|\bsing(?:ing)?\b|歌ってみ|歌います|歌う|歌って|唱歌",
                        re.I)


def is_song_title(title: str) -> bool:
    return bool(SONG_TITLE.search(title or ""))


class SongDetector:
    def __init__(self, on: float = 0.42, off: float = 0.33, window: float = 10.0, min_rms: float = 0.008):
        self.on, self.off, self.window, self.min_rms = on, off, window, min_rms
        self.levels: deque[tuple[float, float]] = deque()   # (秒數, 音量)
        self.total = 0.0
        self.singing = False

    def reset(self) -> None:
        self.levels.clear()
        self.total, self.singing = 0.0, False

    def feed(self, chunk: np.ndarray, dur: float) -> bool:
        self.levels.append((dur, float(np.sqrt(np.mean(chunk * chunk))) if chunk.size else 0.0))
        self.total += dur
        while self.total - self.levels[0][0] >= self.window:
            self.total -= self.levels.popleft()[0]
        if self.total < 0.8 * self.window:
            return self.singing
        r = np.fromiter((v for _, v in self.levels), float)
        mean = float(r.mean())
        ratio = float(np.percentile(r, 10)) / mean if mean > 1e-6 else 0.0
        self.singing = mean >= self.min_rms and ratio >= (self.off if self.singing else self.on)
        return self.singing


def looks_babble(text: str, recent=()) -> bool:
    """像是亂編的字：同一小段重複到佔大半句，或和前幾句一模一樣（不看標點、大小寫）。"""
    t = re.sub(r"[\W_]+", "", text or "").lower()
    if not t:
        return True
    for unit in range(1, len(t) // 3 + 1):
        for i in range(0, min(unit, len(t) - 3 * unit) + 1):
            u, n = t[i:i + unit], 1
            while t.startswith(u, i + n * unit):
                n += 1
            if n >= 3 and n * unit >= 0.7 * len(t):
                return True
    return sum(re.sub(r"[\W_]+", "", r).lower() == t for r in recent) >= (1 if len(t) <= 12 else 2)
