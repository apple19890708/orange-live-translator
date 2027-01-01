"""把中文直接蓋在遊戲的台詞上（12-28 使用者：用程式偵測，再將上面的字幕直接覆蓋）。

- 不會擋滑鼠：點擊會穿過去，照樣按得到遊戲。
- 遊戲被別的視窗蓋住、縮到最小時自動收起來；視窗移動會跟著走。
- 不用實心色塊：把日文那一小條背景模糊掉、邊緣淡出，中文加描邊寫上去（12-28 使用者：色塊太擋畫面）。
- 台詞換掉的瞬間就收起來，下一句翻好才再出現。
"""
from __future__ import annotations

import numpy as np
from PySide6.QtCore import QRect, Qt, QTimer
from PySide6.QtGui import QColor, QFont, QFontMetrics, QImage, QPainter
from PySide6.QtWidgets import QWidget

from .region import logical_rect

FLAGS = Qt.TextWrapAnywhere | Qt.AlignLeft | Qt.AlignVCenter
FAMILY = "Microsoft JhengHei UI"


def text_color(bg: tuple[int, int, int]) -> QColor:
    """底色亮用深色字、底色暗用白字。"""
    r, g, b = bg
    return QColor("#1b1b1f") if 0.299 * r + 0.587 * g + 0.114 * b > 140 else QColor("#ffffff")


def soft_back(img: np.ndarray, rect: tuple[int, int, int, int], line_h: int) -> QImage:
    """遊戲畫面裡這一塊（左, 上, 寬, 高）的模糊版：縮到看不出筆畫，再由 Qt 平滑放大；四邊淡出。"""
    x, y, w, h = rect
    part = img[y:y + h, x:x + w].astype(np.float32)
    s = max(3, int(line_h * 0.55))
    rows = [part[a:a + s] for a in range(0, part.shape[0], s)]
    small = np.array([[np.median(r[:, a:a + s].reshape(-1, 3), axis=0) for a in range(0, part.shape[1], s)]
                      for r in rows], np.uint8)
    sh, sw = small.shape[:2]
    big = QImage(small.copy().tobytes(), sw, sh, sw * 3, QImage.Format_RGB888).copy().scaled(
        w, h, Qt.IgnoreAspectRatio, Qt.SmoothTransformation).convertToFormat(QImage.Format_RGBA8888)
    buf = np.frombuffer(big.constBits(), np.uint8).reshape(h, w, 4).copy()
    edge = max(2, line_h // 5)
    ax = np.minimum(1, (np.minimum(np.arange(w), np.arange(w)[::-1]) + 1) / edge)
    ay = np.minimum(1, (np.minimum(np.arange(h), np.arange(h)[::-1]) + 1) / edge)
    buf[..., 3] = (np.outer(ay, ax) * 255).astype(np.uint8)
    return QImage(buf.tobytes(), w, h, w * 4, QImage.Format_RGBA8888).copy()


def cover_box(box: tuple[int, int, int, int], line_h: int, size: tuple[int, int]) -> tuple[int, int, int, int]:
    """中文要蓋的範圍（左, 上, 寬, 高）：左右各多一個字寬（找字的步驟偶爾漏掉句首的「『」或句尾的「。」）；
    日文很短時加寬，中文才放得下。不超出遊戲畫面。"""
    w, h = size
    pad, side = max(4, line_h // 5), int(1.3 * line_h)
    x0, y0, x1, y1 = box
    x0, y0 = max(0, x0 - side), max(0, y0 - pad)
    x1 = min(w, max(x1 + side, x0 + min(int(0.35 * w), 14 * line_h)))
    y1 = min(h, y1 + pad)
    return x0, y0, x1 - x0, y1 - y0


def fit_font(text: str, w: int, h: int, start: int, smallest: int = 13) -> tuple[QFont, int]:
    """找出放得進這個範圍的最大字級；最小字級還放不下就回傳需要的高度。"""
    size = max(smallest, start)
    while True:
        f = QFont(FAMILY)
        f.setPixelSize(size)
        f.setBold(True)
        need = QFontMetrics(f).boundingRect(QRect(0, 0, max(1, w), 10000), FLAGS, text).height()
        if need <= h or size <= smallest:
            return f, max(h, need)
        size -= 1


class CoverWindow(QWidget):
    def __init__(self):
        super().__init__(None, Qt.FramelessWindowHint | Qt.WindowStaysOnTopHint | Qt.Tool
                         | Qt.WindowTransparentForInput | Qt.WindowDoesNotAcceptFocus)
        self.setAttribute(Qt.WA_TranslucentBackground)
        self.setAttribute(Qt.WA_ShowWithoutActivating)
        self.source = None         # screen.target.WindowSource
        self.layout_ = None        # screen.reader.Layout
        self.eid: int | None = None
        self.text = ""
        self.gone = True           # 畫面上的台詞已經不是這一句
        self._placed = None
        self._pad = self._indent = 4
        self._font = QFont(FAMILY)
        self._back: QImage | None = None
        self._timer = QTimer(self)
        self._timer.setInterval(100)
        self._timer.timeout.connect(self.place)

    # ---- 這一句的狀態 ----
    def start(self, source) -> None:
        self.stop()
        self.source = source
        self._timer.start()

    def stop(self) -> None:
        self._timer.stop()
        self.source = self.layout_ = self.eid = self._placed = None
        self.text, self.gone = "", True
        self.hide()

    def pending(self, eid: int, layout) -> None:
        """讀到新的一句，等翻譯。"""
        self.eid, self.layout_, self.text, self.gone, self._placed = eid, layout, "", False, None
        self.place()

    def translated(self, eid: int, text: str) -> bool:
        """翻好了；不是目前這一句就不理。"""
        if eid != self.eid or not text:
            return False
        self.text, self._placed = text, None
        self.place()
        return True

    def leave(self) -> None:
        self.gone = True
        self.hide()

    def again(self, layout) -> None:
        self.gone, self.layout_, self._placed = False, layout, None
        self.place()

    # ---- 位置 ----
    def place(self) -> None:
        if self.source is None or self.layout_ is None or not self.text or self.gone:
            if self.isVisible():
                self.hide()
            return
        from ..screen.target import visible_at

        r = self.source.rect()
        la = self.layout_
        if r is None or not la.size[0]:
            self.hide()
            return
        k = r[2] / la.size[0]      # 擷取到的畫面和螢幕上的大小不同時（Windows 放大的舊遊戲）照比例換算
        area = cover_box(la.box, la.line_h, la.size)
        x, y, w, h = (round(v * k) for v in area)
        phys = (r[0] + x, r[1] + y, w, h)
        if not visible_at(self.source.hwnd, phys[0] + w // 2, phys[1] + h // 2):
            self.hide()            # 遊戲被別的視窗蓋住了
            self._placed = None
            return
        if phys != self._placed:
            g = logical_rect(phys)
            if g is None:
                self.hide()
                return
            pad = max(4, round(g.height() * 0.06))
            scale = g.width() / max(1, w)
            self._indent = max(pad, round((la.box[0] - area[0]) * k * scale))   # 中文從日文原本的開頭寫起
            self._font, need = fit_font(self.text, g.width() - self._indent - pad, g.height() - 2 * pad,
                                        round(la.line_h * k * scale * 0.72))
            g.setHeight(max(g.height(), need + 2 * pad))
            self._pad = pad
            self._back = soft_back(la.image, area, la.line_h) if la.image is not None else None
            self.setGeometry(g)
            self._placed = phys
            self.update()
        if not self.isVisible():
            self.show()
            # 只能擷取螢幕的遊戲：不能截到自己的中文。能直接擷取視窗的就不用，玩家截圖也看得到中文
            from .window import set_capture_hidden

            set_capture_hidden(int(self.winId()), bool(self.source.fallback))

    def paintEvent(self, _):
        if self.layout_ is None:
            return
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        p.setRenderHint(QPainter.SmoothPixmapTransform)
        if self._back is not None:
            p.drawImage(self.rect(), self._back)
        else:
            p.fillRect(self.rect(), QColor(*self.layout_.color))
        p.setFont(self._font)
        m = self._pad
        r = self.rect().adjusted(self._indent, m, -m, -m)
        ink = text_color(self.layout_.color)
        p.setPen(QColor("#ffffff") if ink.lightness() < 128 else QColor("#1b1b1f"))
        o = max(1, self._font.pixelSize() // 14)
        for dx in (-o, 0, o):      # 描邊：背景再花也看得清楚
            for dy in (-o, 0, o):
                if dx or dy:
                    p.drawText(r.translated(dx, dy), FLAGS, self.text)
        p.setPen(ink)
        p.drawText(r, FLAGS, self.text)


class Covers:
    """蓋在遊戲上的中文：平常的台詞一個（main）；畫面上有好幾段字時每一段各一個（items）。"""

    MOST = 12

    def __init__(self):
        self.source = None
        self.main: CoverWindow | None = None
        self.items: list[CoverWindow] = []

    def start(self, source) -> None:
        self.stop()
        self.source = source

    def stop(self) -> None:
        self.source = None
        self._drop(self.items)
        if self.main is not None:
            self.main.stop()
            self.main.deleteLater()
            self.main = None

    def _new(self) -> CoverWindow:
        c = CoverWindow()
        c.start(self.source)
        return c

    def _drop(self, items: list[CoverWindow]) -> None:
        for c in list(items):
            c.stop()
            c.deleteLater()
        self.items = [c for c in self.items if c not in items]

    def pending(self, eid: int, layout) -> None:
        if layout.many:
            if len(self.items) >= self.MOST:
                self._drop(self.items[:1])
            self.items.append(self._new())
            self.items[-1].pending(eid, layout)
            return
        self._drop(self.items)
        if self.main is None:
            self.main = self._new()
        self.main.pending(eid, layout)

    def translated(self, eid: int, text: str) -> bool:
        return any(c.translated(eid, text) for c in [self.main, *self.items] if c is not None)

    def leave(self, layout=None) -> None:
        """layout：只收那一段；沒給就全部收起來（台詞的中文留著，同一句回來時再蓋上去）。"""
        if layout is not None:
            self._drop([c for c in self.items if c.layout_ is layout])
            return
        self._drop(self.items)
        if self.main is not None:
            self.main.leave()

    def again(self, layout) -> None:
        if self.main is not None:
            self.main.again(layout)
