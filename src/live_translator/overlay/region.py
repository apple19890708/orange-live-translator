"""畫面翻譯用：框選遊戲對話框的區域、提示目前讀的是哪一塊。

座標：Qt 視窗用的是「邏輯座標」（受 Windows 顯示比例影響），截圖要的是實體像素。
每個螢幕的實體位置用 Win32 EnumDisplayMonitors 取得，再用螢幕名稱（\\\\.\\DISPLAY1）對到 Qt 的 QScreen。
"""
from __future__ import annotations

from typing import Callable

from PySide6.QtCore import QPoint, QRect, Qt, QTimer
from PySide6.QtGui import QColor, QCursor, QFont, QGuiApplication, QPainter, QPen
from PySide6.QtWidgets import QWidget

Rect = tuple[int, int, int, int]   # (左, 上, 寬, 高)，實體像素

ACCENT = QColor("#E8552B")


def monitors() -> dict[str, Rect]:
    """每個螢幕的實體像素位置：{"\\\\.\\DISPLAY1": (左, 上, 寬, 高)}。"""
    import ctypes
    from ctypes import wintypes

    user32 = ctypes.windll.user32

    class MONITORINFOEXW(ctypes.Structure):
        _fields_ = [("cbSize", wintypes.DWORD), ("rcMonitor", wintypes.RECT), ("rcWork", wintypes.RECT),
                    ("dwFlags", wintypes.DWORD), ("szDevice", wintypes.WCHAR * 32)]

    out: dict[str, Rect] = {}
    proc_t = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HMONITOR, wintypes.HDC,
                                ctypes.POINTER(wintypes.RECT), wintypes.LPARAM)

    def cb(hmon, _hdc, _rc, _lp):
        mi = MONITORINFOEXW()
        mi.cbSize = ctypes.sizeof(MONITORINFOEXW)
        if user32.GetMonitorInfoW(hmon, ctypes.byref(mi)):
            r = mi.rcMonitor
            out[mi.szDevice] = (r.left, r.top, r.right - r.left, r.bottom - r.top)
        return True

    try:
        old = user32.SetThreadDpiAwarenessContext(ctypes.c_void_p(-4))
    except (AttributeError, OSError):
        old = None
    try:
        user32.EnumDisplayMonitors(None, None, proc_t(cb), 0)
    finally:
        if old is not None:
            user32.SetThreadDpiAwarenessContext(ctypes.c_void_p(old))
    return out


def to_physical(local: QRect, origin: Rect, dpr: float) -> Rect:
    """螢幕內的邏輯座標（相對螢幕左上角）→ 整個桌面的實體像素。"""
    return (origin[0] + round(local.x() * dpr), origin[1] + round(local.y() * dpr),
            max(1, round(local.width() * dpr)), max(1, round(local.height() * dpr)))


def to_logical(rect: Rect, origin: Rect, dpr: float, screen_topleft: QPoint) -> QRect:
    return QRect(screen_topleft.x() + round((rect[0] - origin[0]) / dpr),
                 screen_topleft.y() + round((rect[1] - origin[1]) / dpr),
                 round(rect[2] / dpr), round(rect[3] / dpr))


def _screen_origin(screen) -> Rect:
    """這個 QScreen 的實體位置；對不到（非 Windows）就用 Qt 的座標乘上比例。"""
    try:
        m = monitors().get(screen.name())
    except Exception:  # noqa: BLE001
        m = None
    if m:
        return m
    g, d = screen.geometry(), screen.devicePixelRatio()
    return (round(g.x() * d), round(g.y() * d), round(g.width() * d), round(g.height() * d))


def logical_rect(rect: Rect) -> QRect | None:
    """實體像素的區域 → Qt 邏輯座標（找出它在哪個螢幕）。"""
    cx, cy = rect[0] + rect[2] // 2, rect[1] + rect[3] // 2
    for screen in QGuiApplication.screens():
        o = _screen_origin(screen)
        if o[0] <= cx < o[0] + o[2] and o[1] <= cy < o[1] + o[3]:
            return to_logical(rect, o, screen.devicePixelRatio(), screen.geometry().topLeft())
    return None


class RegionSelector(QWidget):
    """蓋住滑鼠所在的螢幕，顯示當下畫面（變暗），拖曳框出要讀的區域。Esc 取消。"""

    def __init__(self, on_done: Callable[[Rect | None], None]):
        super().__init__(None, Qt.FramelessWindowHint | Qt.WindowStaysOnTopHint | Qt.Tool)
        self.on_done = on_done
        screen = QGuiApplication.screenAt(QCursor.pos()) or QGuiApplication.primaryScreen()
        self.screen_ = screen
        self.origin = _screen_origin(screen)
        self.shot = screen.grabWindow(0)
        self.setGeometry(screen.geometry())
        self.setCursor(Qt.CrossCursor)
        self.start: QPoint | None = None
        self.sel = QRect()
        self._done = False

    def paintEvent(self, _):
        p = QPainter(self)
        p.drawPixmap(self.rect(), self.shot)
        p.fillRect(self.rect(), QColor(0, 0, 0, 120))
        if not self.sel.isNull():
            p.drawPixmap(self.sel, self.shot, QRect(
                round(self.sel.x() * self.shot.devicePixelRatio()), round(self.sel.y() * self.shot.devicePixelRatio()),
                round(self.sel.width() * self.shot.devicePixelRatio()),
                round(self.sel.height() * self.shot.devicePixelRatio())))
            p.setPen(QPen(ACCENT, 2))
            p.drawRect(self.sel)
        p.setFont(QFont("Microsoft JhengHei UI", 16, QFont.Bold))
        box = QRect(0, 40, self.width(), 80)
        p.fillRect(QRect(self.width() // 2 - 360, 30, 720, 90), QColor(20, 20, 24, 220))
        p.setPen(QColor("white"))
        p.drawText(box, Qt.AlignHCenter | Qt.AlignTop, "拖曳框住要翻譯的地方")
        p.setFont(QFont("Microsoft JhengHei UI", 11))
        p.setPen(QColor("#bbb"))
        p.drawText(box.adjusted(0, 40, 0, 0), Qt.AlignHCenter | Qt.AlignTop,
                   "框裡每一段字都會翻，不要框到按鈕比較快。要改回自動找台詞：選單「讀整個遊戲視窗」。按 Esc 取消")

    def mousePressEvent(self, e):
        if e.button() == Qt.RightButton:
            self._finish(None)
            return
        self.start = e.position().toPoint()
        self.sel = QRect(self.start, self.start)
        self.update()

    def mouseMoveEvent(self, e):
        if self.start is not None:
            self.sel = QRect(self.start, e.position().toPoint()).normalized()
            self.update()

    def mouseReleaseEvent(self, e):
        if self.start is None:
            return
        self.start = None
        if self.sel.width() < 20 or self.sel.height() < 12:
            self.sel = QRect()
            self.update()
            return
        self._finish(to_physical(self.sel, self.origin, self.screen_.devicePixelRatio()))

    def keyPressEvent(self, e):
        if e.key() == Qt.Key_Escape:
            self._finish(None)

    def _finish(self, rect: Rect | None) -> None:
        if self._done:
            return
        self._done = True
        self.close()
        self.on_done(rect)

    def closeEvent(self, e):
        super().closeEvent(e)
        if not self._done:
            self._done = True
            self.on_done(None)

    def open(self) -> None:
        self.show()
        self.raise_()
        self.activateWindow()


class RegionFlash(QWidget):
    """在讀字的區域外面閃一下框線，提示目前讀的是哪裡。不會被截到（避免讀到框線）。"""

    def __init__(self, rect: Rect, ms: int = 1500):
        super().__init__(None, Qt.FramelessWindowHint | Qt.WindowStaysOnTopHint | Qt.Tool
                         | Qt.WindowTransparentForInput | Qt.WindowDoesNotAcceptFocus)
        self.setAttribute(Qt.WA_TranslucentBackground)
        self.setAttribute(Qt.WA_ShowWithoutActivating)
        r = logical_rect(rect)
        if r is None:
            return
        self.setGeometry(r.adjusted(-4, -4, 4, 4))
        QTimer.singleShot(ms, self.close)

    def showEvent(self, e):
        super().showEvent(e)
        from .window import set_capture_hidden

        set_capture_hidden(int(self.winId()), True)

    def paintEvent(self, _):
        p = QPainter(self)
        p.setPen(QPen(ACCENT, 3, Qt.DashLine))
        p.drawRect(self.rect().adjusted(1, 1, -2, -2))
