"""字幕事件與事件匯流排（給浮動視窗、WebSocket、SRT 紀錄共用）。"""
from __future__ import annotations

import threading
from dataclasses import asdict, dataclass, field
from typing import Callable


@dataclass
class SubtitleEvent:
    id: int
    state: str              # "partial"（辨識中）/ "final"（定稿，尚未翻譯）/ "translated"
                            # "drop"（取消辨識中）/ "retract"（收回已顯示的句子：被合併到下一句重聽）
                            # "speaker"（只補標：這個 id 的句子是第 speaker 個人說的；source、target 是空的）
    source: str             # 日文原文
    target: str = ""        # 中文譯文
    start: float = 0.0      # 相對於開始擷取的秒數
    end: float = 0.0
    lang: str = ""          # 原文語言 ja / en
    type: str = field(default="subtitle")
    song: bool = False      # 唱歌時的句子（asr.song_mode）：翻譯時同一首歌重複的歌詞沿用第一次的譯文
    speaker: int = 0        # 第幾個說話者（1～8）；0＝不知道，或整場只有一個人；
                            # 兩位數＝這句混了兩個人，例：21＝說話者 2 講得多、說話者 1 也有講
    more: int = 0           # 同一句因為換人說話切成好幾句時，後面還有幾句；翻譯時會一起翻（E248）

    def to_dict(self) -> dict:
        return asdict(self)


SONG_NOTE_SOURCE = "♪"      # 不是主播說的話，是「歌曲中、聽不清楚」的提示
SONG_NOTE = "♪ 歌曲中（聽不清楚歌詞）"


# 每個人一種顏色（深色字幕視窗用），順序＝說話者 1～8；顏色旁邊一定另外有編號，不只靠顏色分辨
SPEAKER_COLORS = ("#FFD166", "#7FD1FF", "#FF9EC4", "#9BE58A", "#D3B0FF", "#FFB37A", "#7CE8D5", "#E3E3E3")


def speaker_mark(n: int) -> str:
    """畫面上的標示：①、②…，混了兩個人就 ①②（0＝不標）。"""
    return "".join("①②③④⑤⑥⑦⑧"[int(c) - 1] for c in str(n)) + " " if n else ""


def speaker_tag(n: int) -> str:
    """字幕紀錄裡寫在譯文前面的標示：「說話者1：」「說話者1、2：」（0＝不標）。"""
    return f"說話者{'、'.join(str(n))}：" if n else ""


def speaker_color(n: int, colors: tuple[str, ...] = SPEAKER_COLORS) -> str:
    """講得最多的那個人的顏色。"""
    return colors[int(str(n)[0]) - 1]


Listener = Callable[[SubtitleEvent], None]


class EventBus:
    def __init__(self) -> None:
        self._listeners: list[Listener] = []
        self._lock = threading.Lock()

    def subscribe(self, fn: Listener) -> None:
        with self._lock:
            self._listeners.append(fn)

    def publish(self, ev: SubtitleEvent) -> None:
        with self._lock:
            listeners = list(self._listeners)
        for fn in listeners:
            try:
                fn(ev)
            except Exception as e:  # 一個顯示端壞掉不影響其他
                print(f"[events] listener error: {e!r}")
