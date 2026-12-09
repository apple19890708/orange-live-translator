"""字幕視窗上方的工具列：滑鼠移到字幕上才出現，移開一下就收起來。

左邊：程式圖示、暫停／繼續；中間：聽譯語言 → 繁中；右邊：更多、設定、字幕紀錄、關閉。
12-09 使用者參考別家的字幕視窗：上方一條工具列、可以拉寬度。
"""
from __future__ import annotations

from PySide6.QtCore import QRectF, QSize, Qt
from PySide6.QtGui import QColor, QFont, QPainter, QPainterPath, QPixmap
from PySide6.QtWidgets import QHBoxLayout, QLabel, QToolButton, QWidget

BAR_H = 46
# 字幕視窗拉窄時工具列依序藏起來的東西（12-09 使用者要能縮小）：比這個寬度窄就藏
HIDE_LOGO_BELOW = 440
HIDE_PILL_BELOW = 370
# Windows 內建的圖示字型（Windows 11 是 Fluent，Windows 10 是 MDL2，編碼相同）
ICON_FONTS = ["Segoe Fluent Icons", "Segoe MDL2 Assets"]
GLYPH = {"more": chr(0xE712), "settings": chr(0xE713), "close": chr(0xE711), "list": chr(0xE8FD),
         "min": chr(0xE921)}

LANG_SHORT = {"auto": "自動", "ja": "日文", "en": "英文"}

_BTN_CSS = (
    "QToolButton { background: transparent; color: #e6e6e6; border: none; border-radius: 8px; }"
    "QToolButton:hover { background: rgba(255,255,255,0.14); }"
    "QToolButton:pressed { background: rgba(255,255,255,0.22); }"
    "QToolButton::menu-indicator { image: none; width: 0px; }"
)


def _icon_font(px: int) -> QFont:
    f = QFont()
    f.setFamilies(ICON_FONTS)
    f.setPixelSize(px)
    return f


def _text_font(px: int, bold: bool = False) -> QFont:
    f = QFont("Microsoft JhengHei UI")
    f.setPixelSize(px)
    f.setBold(bold)
    return f


class IconButton(QToolButton):
    def __init__(self, glyph: str, tip: str, parent=None, size: int = 32):
        super().__init__(parent)
        self.setText(GLYPH.get(glyph, glyph))
        self.setFont(_icon_font(15))
        self.setToolTip(tip)
        self.setFixedSize(size, size)
        self.setCursor(Qt.PointingHandCursor)
        self.setStyleSheet(_BTN_CSS)
        self.setPopupMode(QToolButton.InstantPopup)


class RecordButton(QToolButton):
    """紅色圓鈕：聽譯中顯示「暫停」符號；暫停時變灰色、顯示「繼續」三角形。"""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.paused = False
        self.setFixedSize(30, 30)
        self.setCursor(Qt.PointingHandCursor)
        self.setStyleSheet("QToolButton { border: none; background: transparent; }")
        self._sync_tip()

    def set_paused(self, on: bool) -> None:
        self.paused = on
        self._sync_tip()
        self.update()

    def _sync_tip(self) -> None:
        self.setToolTip("繼續聽譯" if self.paused else "暫停聽譯")

    def paintEvent(self, _):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        r = QRectF(self.rect()).adjusted(1, 1, -1, -1)
        base = QColor("#5a5a5e") if self.paused else QColor("#e5484d")
        if self.underMouse():
            base = base.lighter(115)
        p.setPen(Qt.NoPen)
        p.setBrush(base)
        p.drawEllipse(r)
        p.setBrush(QColor("white"))
        c = r.center()
        if self.paused:   # 三角形（繼續）
            path = QPainterPath()
            path.moveTo(c.x() - 4, c.y() - 6)
            path.lineTo(c.x() + 6.5, c.y())
            path.lineTo(c.x() - 4, c.y() + 6)
            path.closeSubpath()
            p.drawPath(path)
        else:             # 兩條直線（暫停）
            p.drawRoundedRect(QRectF(c.x() - 5, c.y() - 6, 3.6, 12), 1, 1)
            p.drawRoundedRect(QRectF(c.x() + 1.4, c.y() - 6, 3.6, 12), 1, 1)
        p.end()


class Toolbar(QWidget):
    """只負責外觀和按鈕；按了要做什麼由 OverlayWindow 接上（選單、callback）。"""

    def __init__(self, icon: QPixmap, parent=None):
        super().__init__(parent)
        self.setFixedHeight(BAR_H)
        self.setMouseTracking(True)
        outer = QHBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        # 收起來時只藏裡面這一層，工具列的高度保留，字幕才不會上下跳
        self.inner = QWidget(self)
        self.inner.setMouseTracking(True)
        outer.addWidget(self.inner)
        lay = QHBoxLayout(self.inner)
        lay.setContentsMargins(12, 8, 10, 4)
        lay.setSpacing(6)

        self.logo = logo = QLabel(self.inner)
        logo.setPixmap(icon)
        logo.setFixedSize(QSize(26, 26))
        logo.setScaledContents(True)
        logo.setToolTip("Orange Live Translate")
        logo.setAttribute(Qt.WA_TransparentForMouseEvents)
        self.btn_rec = RecordButton(self.inner)
        lay.addWidget(logo)
        lay.addSpacing(2)
        lay.addWidget(self.btn_rec)
        lay.addStretch(1)

        # 中間的膠囊：聽譯語言 → 繁中
        self.pill = QWidget(self.inner)
        self.pill.setObjectName("pill")
        self.pill.setMouseTracking(True)
        self.pill.setAttribute(Qt.WA_StyledBackground)
        self.pill.setStyleSheet(
            "#pill { background: rgba(255,255,255,0.10); border: 1px solid rgba(255,255,255,0.16);"
            " border-radius: 16px; }")
        self.pill.setFixedHeight(34)
        pl = QHBoxLayout(self.pill)
        pl.setContentsMargins(6, 2, 4, 2)
        pl.setSpacing(2)
        self.btn_lang = QToolButton(self.pill)
        self.btn_lang.setToolTip("聽譯語言（說話的人講的語言）")
        self.btn_lang.setPopupMode(QToolButton.InstantPopup)
        self.btn_lang.setCursor(Qt.PointingHandCursor)
        self.btn_lang.setFont(_text_font(13, bold=True))
        self.btn_lang.setFixedHeight(26)
        self.btn_lang.setStyleSheet(_BTN_CSS + "QToolButton { padding: 0 8px; }")
        arrow = QLabel("→", self.pill)
        arrow.setFont(_text_font(13))
        arrow.setStyleSheet("color: #8a8a8a; padding: 0 2px;")
        target = QLabel("繁中", self.pill)
        target.setFont(_text_font(13, bold=True))
        target.setStyleSheet("color: #e6e6e6; padding: 0 10px 0 4px;")
        target.setToolTip("翻成台灣繁體中文")
        for w in (arrow, target):
            w.setAttribute(Qt.WA_TransparentForMouseEvents)
        pl.addWidget(self.btn_lang)
        pl.addWidget(arrow)
        pl.addWidget(target)
        lay.addWidget(self.pill)
        lay.addStretch(1)

        self.btn_more = IconButton("more", "所有選項", self.inner)
        self.btn_settings = IconButton("settings", "字幕外觀", self.inner)
        self.btn_history = IconButton("list", "字幕紀錄（也可以雙擊字幕）", self.inner)
        self.btn_history.setPopupMode(QToolButton.DelayedPopup)
        self.btn_min = IconButton("min", "縮小（字幕收成一個小圓鈕，按一下展開）", self.inner)
        self.btn_min.setPopupMode(QToolButton.DelayedPopup)
        self.btn_close = IconButton("close", "隱藏字幕視窗或結束程式", self.inner)
        for b in (self.btn_more, self.btn_settings, self.btn_history, self.btn_min, self.btn_close):
            lay.addWidget(b)

        self.shown = True
        self.set_language("auto")

    def set_shown(self, on: bool) -> None:
        self.shown = on
        self.inner.setVisible(on)

    def set_paused(self, on: bool) -> None:
        self.btn_rec.set_paused(on)

    def set_language(self, code: str) -> None:
        self.btn_lang.setText(f"{LANG_SHORT.get(code, code)} ▾")

    def fit(self, w: int) -> None:
        """字幕視窗寬度變了：窄的時候先藏圖示，再藏中間的語言膠囊（語言在「⋯」選單裡也能切）。"""
        self.logo.setVisible(w >= HIDE_LOGO_BELOW)
        self.pill.setVisible(w >= HIDE_PILL_BELOW)

    def mouseMoveEvent(self, e):
        e.ignore()   # 交給字幕視窗判斷是不是在左右邊緣（拉寬度）
