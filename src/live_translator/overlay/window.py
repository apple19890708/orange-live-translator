"""PySide6 浮動字幕視窗：置頂、半透明、可拖曳、左右邊緣可以拉寬度，可切換滑鼠穿透。
滑鼠移到字幕上會出現工具列（toolbar.py）；系統匣選單有全部選項。"""
from __future__ import annotations

from collections import OrderedDict
from typing import Callable

from PySide6.QtCore import QEvent, QObject, QPoint, QPropertyAnimation, QRectF, QSettings, Qt, QTimer, Signal
from PySide6.QtGui import (QAction, QActionGroup, QColor, QCursor, QFont, QIcon, QKeySequence, QPainter,
                           QPainterPath, QPixmap, QShortcut)
from PySide6.QtWidgets import (QApplication, QHBoxLayout, QLabel, QLayout, QMenu, QPushButton,
                               QSystemTrayIcon, QTextBrowser, QVBoxLayout, QWidget, QCheckBox)

from ..events import SubtitleEvent, speaker_color, speaker_mark
from .toolbar import BAR_H, Toolbar


VISIBILITY = {"auto": "只在聽譯時顯示", "always": "一直顯示", "hidden": "隱藏"}
MIN_WIDTH = 280        # 12-09 使用者要能縮小；窄的時候工具列會藏起圖示和語言膠囊（toolbar.py）
EDGE = 8               # 左右邊緣幾個像素內可以拉寬度
FONT_SIZES = (("小", 20), ("中", 26), ("大", 32), ("特大", 40))
OPACITIES = (("淡", 0.45), ("中", 0.75), ("深", 0.9))


def should_show(mode: str, listening: bool | None, idle: bool = False) -> bool:
    """字幕視窗要不要顯示。listening=None 是還在載入模型（顯示載入進度）。
    idle＝聽譯中但一段時間沒人說話：auto 模式下先藏起來，有新字幕再出現（參考知了 Cicada，11-30）。"""
    if mode == "hidden":
        return False
    if mode == "always":
        return True
    return listening is not False and not idle


# 錄影、截圖、直播畫面擷取時不要拍到字幕視窗（Windows 10 2004 起；舊版 Windows 會失敗，就照常顯示）
WDA_NONE, WDA_EXCLUDEFROMCAPTURE = 0x0, 0x11


def set_capture_hidden(win_id: int, hidden: bool) -> bool:
    import sys

    if sys.platform != "win32" or not win_id:
        return False
    import ctypes

    try:
        return bool(ctypes.windll.user32.SetWindowDisplayAffinity(
            ctypes.c_void_p(win_id), WDA_EXCLUDEFROMCAPTURE if hidden else WDA_NONE))
    except Exception:
        return False


class _Bridge(QObject):
    event = Signal(object)
    status = Signal(str)
    language = Signal(str)
    quit = Signal()
    engine = Signal(str)
    listening = Signal(bool)
    visibility = Signal(str)
    update = Signal(str, str)
    screen = Signal(bool)
    notice = Signal(str)
    speakers = Signal(bool)
    cover = Signal(str, int, object)


def _make_icon(size: int = 64) -> QIcon:
    pm = QPixmap(size, size)
    pm.fill(Qt.transparent)
    p = QPainter(pm)
    p.setRenderHint(QPainter.Antialiasing)
    k = size / 64
    p.setBrush(QColor("#2b6cb0"))
    p.setPen(Qt.NoPen)
    p.drawRoundedRect(QRectF(4 * k, 8 * k, 56 * k, 48 * k), 10 * k, 10 * k)
    p.setPen(QColor("white"))
    f = QFont("Microsoft JhengHei")
    f.setBold(True)
    f.setPixelSize(int(34 * k))
    p.setFont(f)
    p.drawText(pm.rect(), Qt.AlignCenter, "譯")
    p.end()
    return QIcon(pm)


def _fmt_time(t: float) -> str:
    t = int(t)
    return f"{t // 3600:d}:{t // 60 % 60:02d}:{t % 60:02d}" if t >= 3600 else f"{t // 60:02d}:{t % 60:02d}"


HISTORY_FONT = (10, 15, 40)   # 字幕紀錄字的大小：最小、預設、最大（px）


class HistoryWindow(QWidget):
    """完整字幕紀錄：可捲動、可選取複製。停在最底下時會自動跟著新字幕捲動。
    字的大小：上方 －／＋ 按鈕、Ctrl＋滾輪、Ctrl＋加減號（12-09 使用者），會記住。"""

    def __init__(self, font_size: int | None = None):
        super().__init__(None, Qt.Window | Qt.WindowStaysOnTopHint)
        self.setWindowTitle("字幕紀錄 - Orange Live Translate")
        self.resize(640, 720)
        self.settings = QSettings("live-translator", "history")
        try:
            size = int(self.settings.value("font_size", font_size or HISTORY_FONT[1]))
        except (TypeError, ValueError):
            size = HISTORY_FONT[1]
        self.font_size = max(HISTORY_FONT[0], min(HISTORY_FONT[2], size))
        self._items: list[SubtitleEvent] = []
        self._speakers: dict[int, int] = {}
        self._flagged: set[int] = set()
        # 開著字幕紀錄時先把字幕視窗藏起來（同樣的字不用看兩次，12-09 使用者）；OverlayWindow 設定 on_change
        self.on_change: Callable[[], None] | None = None
        self.hide_overlay = str(self.settings.value("hide_overlay", True)).lower() in ("true", "1")

        bar = QWidget(self)
        bar.setStyleSheet(
            "QWidget { background:#202022; color:#bbb; font-family:'Microsoft JhengHei UI'; font-size:13px; }"
            "QPushButton { background:#2e2e32; color:#eee; border:1px solid #444; border-radius:6px;"
            " min-width:28px; min-height:24px; font-size:15px; }"
            "QPushButton:hover { background:#3a3a40; }")
        hl = QHBoxLayout(bar)
        hl.setContentsMargins(10, 6, 10, 6)
        hl.setSpacing(6)
        hl.addWidget(QLabel("字的大小"))
        self.btn_smaller = QPushButton("－")
        self.btn_smaller.setToolTip("字變小（Ctrl＋滾輪往下、Ctrl＋減號）")
        self.btn_smaller.clicked.connect(lambda: self.set_font_size(self.font_size - 1))
        self.size_label = QLabel()
        self.size_label.setMinimumWidth(28)
        self.size_label.setAlignment(Qt.AlignCenter)
        self.btn_bigger = QPushButton("＋")
        self.btn_bigger.setToolTip("字變大（Ctrl＋滾輪往上、Ctrl＋加號）")
        self.btn_bigger.clicked.connect(lambda: self.set_font_size(self.font_size + 1))
        for w in (self.btn_smaller, self.size_label, self.btn_bigger):
            hl.addWidget(w)
        hl.addStretch(1)
        self.chk_hide = QCheckBox("開著紀錄時隱藏字幕視窗")
        self.chk_hide.setChecked(self.hide_overlay)
        self.chk_hide.toggled.connect(self._toggle_hide_overlay)
        hl.addWidget(self.chk_hide)

        self.view = QTextBrowser(self)
        self.view.setOpenLinks(False)
        self.view.viewport().installEventFilter(self)   # Ctrl＋滾輪改字的大小
        # 自動捲到最新（12-09 使用者）：停在最底下就跟著新字幕；往上捲了就停在那裡，捲回最底下再恢復。
        # 文字排版是延後做的，所以等捲軸範圍變了（rangeChanged）再決定要捲到哪裡
        self._follow = True
        self._anchor: float = 0.0          # 沒跟著最新時要停的位置（像素）
        self._anchor_ratio: float | None = None   # 改字的大小時：停在原本的比例
        self._quiet = False                # 程式自己捲動時，不當成使用者捲動
        self._user = False                 # 只有使用者的動作（滾輪、拖捲軸、按鍵）才算；排版完自己跳的不算
        vbar = self.view.verticalScrollBar()
        vbar.actionTriggered.connect(self._on_user_action)
        vbar.valueChanged.connect(self._on_scroll)
        vbar.rangeChanged.connect(self._on_range)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(0)
        lay.addWidget(bar)
        lay.addWidget(self.view)
        for keys, step in (("Ctrl+=", 1), ("Ctrl++", 1), ("Ctrl+-", -1)):
            QShortcut(QKeySequence(keys), self, activated=lambda d=step: self.set_font_size(self.font_size + d))
        QShortcut(QKeySequence("Ctrl+0"), self, activated=lambda: self.set_font_size(HISTORY_FONT[1]))
        geo = self.settings.value("geometry")
        if geo is not None:
            self.restoreGeometry(geo)
        self._apply_font()

    def _toggle_hide_overlay(self, on: bool) -> None:
        self.hide_overlay = on
        self.settings.setValue("hide_overlay", on)
        self._changed()

    def _changed(self) -> None:
        if self.on_change is not None:
            self.on_change()

    def showEvent(self, e):
        super().showEvent(e)
        self._changed()

    def hideEvent(self, e):
        super().hideEvent(e)
        self._changed()

    def set_font_size(self, size: int) -> None:
        size = max(HISTORY_FONT[0], min(HISTORY_FONT[2], int(size)))
        if size == self.font_size:
            return
        self.font_size = size
        self.settings.setValue("font_size", size)
        self._apply_font()

    def _apply_font(self) -> None:
        self.view.setStyleSheet(
            f"QTextBrowser {{ background:#161616; color:#eee; font-size:{self.font_size}px;"
            " font-family:'Microsoft JhengHei UI'; border:none; padding:8px; }}")
        self.size_label.setText(str(self.font_size))
        self.btn_smaller.setEnabled(self.font_size > HISTORY_FONT[0])
        self.btn_bigger.setEnabled(self.font_size < HISTORY_FONT[2])
        if self._items:   # 重畫；沒跟著最新時，捲動位置按比例保留
            bar = self.view.verticalScrollBar()
            if not self._follow:
                self._anchor_ratio = bar.value() / bar.maximum() if bar.maximum() else 1.0
            self._render()
            self._on_range(bar.minimum(), bar.maximum())

    def _set_scroll(self, v: int) -> None:
        self._quiet = True
        self.view.verticalScrollBar().setValue(v)
        self._quiet = False

    def _on_user_action(self, _action: int) -> None:
        self._user = True

    def _on_scroll(self, v: int) -> None:
        user, self._user = self._user, False
        if self._quiet or not user:
            if not self._quiet:   # 文字框自己跳（例如排版後捲到游標）：拉回該停的地方
                QTimer.singleShot(0, lambda: self._on_range(0, self.view.verticalScrollBar().maximum()))
            return
        bar = self.view.verticalScrollBar()
        self._follow = v >= bar.maximum() - 4
        self._anchor = v
        self._anchor_ratio = None

    def _on_range(self, _lo: int, hi: int) -> None:
        if self._follow:
            self._set_scroll(hi)
        elif self._anchor_ratio is not None:
            self._set_scroll(round(self._anchor_ratio * hi))
        else:
            self._set_scroll(min(int(self._anchor), hi))

    def eventFilter(self, obj, e):
        if e.type() == QEvent.Wheel and e.modifiers() & Qt.ControlModifier:
            dy = e.angleDelta().y()
            if dy:
                self.set_font_size(self.font_size + (1 if dy > 0 else -1))
            return True
        return super().eventFilter(obj, e)

        # 每句後面的「⚑」：點了就標記「這句怪怪的」（OverlayWindow 設定 on_flag(id)）
        self.on_flag: Callable[[int], None] | None = None
        self.view.anchorClicked.connect(self._on_link)

    def _on_link(self, url) -> None:
        s = url.toString()
        if s.startswith("flag:") and self.on_flag is not None:
            self.on_flag(int(s[5:]))

    @staticmethod
    def _html(ev: SubtitleEvent, flagged: bool = False, small: int = 12, speaker: int = 0) -> str:
        from html import escape

        tgt = escape(ev.target) if ev.state == "translated" else "<span style='color:#777'>翻譯中…</span>"
        mark = ""
        if ev.state == "translated":
            mark = (f" <span style='color:#E8552B;font-size:{small}px'>✓ 已標記</span>" if flagged else
                    f" <a href='flag:{ev.id}' style='color:#777;font-size:{small}px;text-decoration:none'>⚑ 這句怪怪的</a>")
        if speaker:
            tgt = f"<span style='color:{speaker_color(speaker)}'>{speaker_mark(speaker)}{tgt}</span>"
        return (f"<div style='margin-bottom:10px'><span style='color:#6a9fd8;font-size:{small}px'>"
                f"{_fmt_time(ev.start)}</span> <span style='color:#aaa'>{escape(ev.source)}</span><br>"
                f"<b>{tgt}</b>{mark}</div>")

    def _render(self) -> None:
        small = max(9, round(self.font_size * 0.8))   # 時間、「這句怪怪的」跟著字的大小
        self._quiet = True   # setHtml 會把捲軸歸零，不是使用者捲的
        try:
            self.view.setHtml("".join(self._html(e, e.id in self._flagged, small, self._speakers.get(e.id, 0))
                                      for e in self._items))
        finally:
            self._quiet = False

    def set_items(self, items: list[SubtitleEvent], flagged: set[int] | None = None,
                  speakers: dict[int, int] | None = None) -> None:
        self._items = list(items)
        self._speakers = dict(speakers or {})
        self._flagged = set(flagged or ())
        self._render()
        bar = self.view.verticalScrollBar()
        self._on_range(bar.minimum(), bar.maximum())

    def closeEvent(self, e):
        self.settings.setValue("geometry", self.saveGeometry())
        super().closeEvent(e)


class MiniBubble(QWidget):
    """字幕視窗縮小後的小圓鈕（12-09 使用者）：可以拖曳，按一下展開字幕視窗。"""

    SIZE = 68   # 12-09 使用者：44 太小

    def __init__(self, on_restore: Callable[[], None]):
        super().__init__(None, Qt.FramelessWindowHint | Qt.WindowStaysOnTopHint | Qt.Tool
                         | Qt.WindowDoesNotAcceptFocus)
        self.setAttribute(Qt.WA_ShowWithoutActivating)
        self.setAttribute(Qt.WA_TranslucentBackground)
        self.setFixedSize(self.SIZE, self.SIZE)
        self.setCursor(Qt.PointingHandCursor)
        self.setToolTip("字幕已縮小：按一下展開（可以拖曳移動）")
        self.on_restore = on_restore
        self.paused = False
        self._icon = _make_icon(96).pixmap(96, 96)
        self._press: QPoint | None = None
        self._moved = False

    def paintEvent(self, _):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        r = QRectF(self.rect()).adjusted(1, 1, -1, -1)
        p.setPen(QColor(255, 255, 255, 60))
        p.setBrush(QColor(28, 28, 31, 230))
        p.drawEllipse(r)
        p.drawPixmap(QRectF(r.center().x() - 21, r.center().y() - 21, 42, 42), self._icon,
                     QRectF(self._icon.rect()))
        # 右下角小圓點：紅＝聽譯中，灰＝暫停
        p.setPen(QColor(28, 28, 31))
        p.setBrush(QColor("#5a5a5e") if self.paused else QColor("#e5484d"))
        p.drawEllipse(QRectF(r.right() - 19, r.bottom() - 19, 17, 17))
        p.end()

    def mousePressEvent(self, e):
        if e.button() == Qt.LeftButton:
            self._press = e.globalPosition().toPoint() - self.pos()
            self._start = e.globalPosition().toPoint()
            self._moved = False

    def mouseMoveEvent(self, e):
        if self._press is not None:
            gp = e.globalPosition().toPoint()
            if (gp - self._start).manhattanLength() > 4:
                self._moved = True
            if self._moved:
                self.move(gp - self._press)

    def mouseReleaseEvent(self, e):
        if self._press is not None and not self._moved:
            self.on_restore()
        self._press = None


class OverlayWindow(QWidget):
    def __init__(self, cfg, on_pause: Callable[[bool], None] | None = None,
                 on_quit: Callable[[], None] | None = None,
                 on_language: Callable[[str], None] | None = None, language: str = "auto",
                 on_engine: Callable[[str], None] | None = None, engine: str = "whisper",
                 on_visibility: Callable[[str], None] | None = None):
        # WindowDoesNotAcceptFocus＋WA_ShowWithoutActivating：出現、隱藏時不搶走遊戲或瀏覽器的鍵盤焦點
        super().__init__(None, Qt.FramelessWindowHint | Qt.WindowStaysOnTopHint | Qt.Tool
                         | Qt.WindowDoesNotAcceptFocus)
        self.setAttribute(Qt.WA_ShowWithoutActivating)
        self.cfg = cfg
        self.on_pause = on_pause
        self.on_quit = on_quit
        self.on_language = on_language
        self.on_engine = on_engine
        self.on_visibility = on_visibility
        self.engine = engine
        self.language = language
        self.max_lines = int(cfg.get("lines", 2))
        self.show_source = bool(cfg.get("show_source", True))
        self.opacity = float(cfg.get("opacity", 0.75))
        self.items: "OrderedDict[int, SubtitleEvent]" = OrderedDict()
        # 字幕歷史（定稿、已翻譯），給滾輪往回看與「字幕紀錄」視窗用
        self.history: "OrderedDict[int, SubtitleEvent]" = OrderedDict()
        self.speakers: dict[int, int] = {}    # 句子 id → 第幾個說話者（分辨說話者，標示會比字幕晚到）
        self.scroll = 0                       # 往回捲了幾句；0 = 顯示最新
        self.history_win: HistoryWindow | None = None
        self._scroll_timer = QTimer(self)
        self._scroll_timer.setSingleShot(True)
        self._scroll_timer.timeout.connect(self._scroll_to_live)
        self._drag: QPoint | None = None
        self.click_through = False
        self.paused = False
        self.settings = QSettings("live-translator", "overlay")
        try:   # 工具列「字幕外觀」調過背景深淺就以那個為準
            self.opacity = float(self.settings.value("opacity", self.opacity))
        except (TypeError, ValueError):
            pass
        # 什麼時候顯示字幕視窗（11-26 使用者：只看影片字幕翻譯時，這條空的視窗一直擋著）
        #   auto＝只在聽譯時顯示（預設）、always＝一直顯示、hidden＝隱藏（字幕紀錄、系統匣照常）
        self.visibility = str(self.settings.value("visibility", cfg.get("visibility", "auto")))
        if self.visibility not in VISIBILITY:
            self.visibility = "auto"
        self.listening: bool | None = None   # None＝還在載入（照常顯示載入進度）

        # 沒人說話時自動隱藏（auto 模式）：最後一則字幕後 idle_hide_sec 秒；0＝不隱藏
        self.idle = False
        self.idle_hide_sec = float(self.settings.value("idle_hide_sec", cfg.get("idle_hide_sec", 0)))   # 12-09 預設不藏
        self._idle_timer = QTimer(self)
        self._idle_timer.setSingleShot(True)
        self._idle_timer.timeout.connect(self._on_idle)
        # 滑鼠停在字幕上一下就變淡，看得到、點得到下面的影片；用滾輪、拖曳時恢復
        self.hover_opacity = float(cfg.get("hover_opacity", 1.0))   # 12-09 使用者：滑鼠移上去不要變淡
        self._hover_timer = QTimer(self)
        self._hover_timer.setSingleShot(True)
        self._hover_timer.timeout.connect(self._hover_fade)
        self._fade = QPropertyAnimation(self, b"windowOpacity", self)
        self._fade.setDuration(250)
        # 錄影、截圖時不拍到字幕（預設關：有人就是要錄有字幕的畫面）
        self.capture_hidden = str(self.settings.value(
            "capture_hidden", cfg.get("hide_from_capture", False))).lower() in ("true", "1")

        self.setAttribute(Qt.WA_TranslucentBackground)
        self.setWindowTitle("Orange Live Translate")
        # 寬度可以從左右邊緣拉（12-09 使用者），拉過就記住；高度跟著字幕行數
        self.setMinimumWidth(MIN_WIDTH)
        self.resize(self._initial_width(), 10)
        self.setMouseTracking(True)
        self._resize_edge: tuple | None = None   # 正在拉寬度：(哪一邊, 起點 x, 原本的位置與大小)
        self._last_w = self.width()
        # 工具列：滑鼠移到字幕上才出現，移開 1.2 秒後收起來
        self._bar_timer = QTimer(self)
        self._bar_timer.setSingleShot(True)
        self._bar_timer.timeout.connect(self._maybe_hide_bar)

        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 10)
        outer.setSpacing(0)
        outer.setSizeConstraint(QLayout.SetNoConstraint)
        self.bar = Toolbar(_make_icon(52).pixmap(52, 52), self)
        outer.addWidget(self.bar)
        body = QWidget(self)
        body.setMouseTracking(True)
        outer.addWidget(body)
        self.layout_ = QVBoxLayout(body)
        self.layout_.setContentsMargins(18, 2, 18, 0)
        self.layout_.setSpacing(2)
        # 字的大小：使用引導或系統匣調過就以那個為準（存在 QSettings），否則用設定檔
        self.font_size = int(self.settings.value("font_size", cfg.get("font_size", 26)))
        self.src_font = QFont("Meiryo UI", int(cfg.get("source_font_size", 16)))
        self.tgt_font = QFont("Microsoft JhengHei UI", self.font_size, QFont.Bold)
        self.show_source = str(self.settings.value("show_source", self.show_source)).lower() in ("true", "1")
        self.status_label = QLabel("")
        self.status_label.setFont(QFont("Microsoft JhengHei UI", 11))
        self.status_label.setStyleSheet("color:#9ad;")
        self.labels: list[tuple[QLabel, QLabel]] = []
        for _ in range(self.max_lines + 1):
            s, t = QLabel(), QLabel()
            for lb, font in ((s, self.src_font), (t, self.tgt_font)):
                lb.setFont(font)
                lb.setWordWrap(True)
                lb.setAlignment(Qt.AlignHCenter)
                lb.setTextFormat(Qt.PlainText)
                lb.setAttribute(Qt.WA_TransparentForMouseEvents)   # 拖曳、拉寬度交給視窗
                self.layout_.addWidget(lb)
            self.labels.append((s, t))
        self.scroll_label = QLabel("")
        self.scroll_label.setFont(QFont("Microsoft JhengHei UI", 11))
        self.scroll_label.setStyleSheet("color:#f0c060;")
        self.scroll_label.setAlignment(Qt.AlignHCenter)
        self.scroll_label.setVisible(False)
        for lb in (self.scroll_label, self.status_label):
            lb.setAttribute(Qt.WA_TransparentForMouseEvents)
        self.layout_.addWidget(self.scroll_label)
        self.layout_.addWidget(self.status_label)

        self.bridge = _Bridge()
        self.bridge.event.connect(self._on_event)
        self.bridge.status.connect(self._on_status)
        self.bridge.language.connect(self._sync_language)
        self.bridge.quit.connect(self._quit)
        self.bridge.engine.connect(self._sync_engine)
        self.bridge.notice.connect(self._show_notice)
        self.bridge.listening.connect(self._on_listening)
        self.bridge.visibility.connect(self._apply_visibility_mode)
        self.bridge.update.connect(self._on_update)
        self.bridge.screen.connect(self._sync_screen)
        self.bridge.speakers.connect(self._sync_speakers)
        self.bridge.cover.connect(self._on_cover)
        self.update_url = ""
        # 畫面翻譯（讀遊戲對話框的字）：app.py 設定 on_screen(區域或 None)；區域存在 QSettings
        # 傳給它的是遊戲視窗（screen.target.WindowSource），認不出視窗時才是螢幕上的一塊區域
        self.on_screen: Callable[[object], None] | None = None
        self.screen_on = False
        self.cover = None                      # 蓋在遊戲台詞上的中文（cover.Covers）
        self.covering = False                  # 已經蓋上去過：不用再另外顯示字幕視窗
        # 遊戲的語言（日文／英文）：app.py 設定 on_screen_lang(lang)；選擇存在 QSettings
        self.on_screen_lang: Callable[[str], None] | None = None
        # 「這句怪怪的」：app.py 設定 on_flag(字幕)，記下來給調校用；回傳 False＝沒辦法記（沒存字幕紀錄）
        self.on_flag: Callable[[SubtitleEvent], bool] | None = None
        self.flagged: set[int] = set()
        self._selector = None
        self._target = None                    # 目前在讀的遊戲視窗（或螢幕上的一塊）
        self._flash = None
        self.minimized = False                 # 工具列「—」縮小成小圓鈕（不記住，下次開啟照常顯示）
        self.bubble: MiniBubble | None = None
        self._setup_tray()
        self._setup_bar()
        self._restore_position()
        self._render()

    # ---- 執行緒安全的入口 ----
    def push(self, ev: SubtitleEvent) -> None:
        self.bridge.event.emit(ev)

    def request_quit(self) -> None:
        """執行緒安全：從別的執行緒要求關閉程式。"""
        self.bridge.quit.emit()

    def set_status(self, text: str) -> None:
        self.bridge.status.emit(text)

    def set_listening(self, on: bool) -> None:
        """執行緒安全：開始／停止聽譯（auto 模式下決定要不要顯示視窗）。"""
        self.bridge.listening.emit(on)

    def set_visibility(self, mode: str) -> None:
        """執行緒安全：auto／always／hidden（系統匣選單或 Chrome 擴充功能選單）。"""
        if mode in VISIBILITY:
            self.bridge.visibility.emit(mode)

    def notify_update(self, version: str, url: str) -> None:
        """執行緒安全：有新版（updates.py 在背景查到）。"""
        self.bridge.update.emit(version, url)

    def _on_update(self, version: str, url: str) -> None:
        self.update_url = url
        self.act_update.setText(f"有新版 {version}：開啟下載頁…")
        self.act_update.setVisible(True)
        self._balloon = "update"
        self.tray.showMessage("Orange Live Translate", f"有新版 {version}，點這裡開啟下載頁",
                              QSystemTrayIcon.Information, 8000)

    def _open_update(self) -> None:
        if self.update_url:
            from PySide6.QtCore import QUrl
            from PySide6.QtGui import QDesktopServices

            QDesktopServices.openUrl(QUrl(self.update_url))

    def should_show(self) -> bool:
        if self.minimized:   # 縮小成小圓鈕了
            return False
        h = self.history_win
        if h is not None and h.isVisible() and h.hide_overlay:   # 開著字幕紀錄：先藏起來，關掉再出現
            return False
        # 中文已經直接蓋在遊戲上：字幕視窗收起來，有狀態訊息（載入中、等遊戲開啟）才出現
        if self.covering and self.visibility == "auto" and not self.status_label.text():
            return False
        return should_show(self.visibility, self.listening, self.idle)

    def _on_listening(self, on: bool) -> None:
        self.listening = on
        self.idle = False
        self._kick_idle()
        self._update_visible()

    # ---- 沒人說話時自動隱藏 ----
    def _kick_idle(self) -> None:
        """有新字幕：取消隱藏，重新計時。"""
        if self.idle_hide_sec > 0:
            self._idle_timer.start(int(self.idle_hide_sec * 1000))
        else:
            self._idle_timer.stop()

    def _on_idle(self) -> None:
        # 正在看舊字幕、滑鼠停在上面、有狀態訊息（載入中、已暫停）時不藏；
        # 畫面翻譯時也不藏（玩家可能還在讀這一句，遊戲不像直播一直有人說話）
        if self.scroll > 0 or self.underMouse() or self.status_label.text() or self.screen_on:
            self._kick_idle()
            return
        self.idle = True
        self._update_visible()

    def _toggle_idle_hide(self, on: bool) -> None:
        self.idle_hide_sec = float(self.cfg.get("idle_hide_sec", 8) or 8) if on else 0
        self.settings.setValue("idle_hide_sec", self.idle_hide_sec)
        self.idle = False
        self._kick_idle()
        self._update_visible()

    def _apply_visibility_mode(self, mode: str) -> None:
        if self.minimized:   # 從系統匣或擴充功能改了顯示方式：取消縮小，照新的方式
            self.minimized = False
            if self.bubble is not None:
                self.bubble.hide()
        self.visibility = mode
        self.settings.setValue("visibility", mode)
        if mode in self.vis_actions:
            self.vis_actions[mode].setChecked(True)
        self._update_visible()
        if self.on_visibility:
            self.on_visibility(mode)

    def _update_visible(self) -> None:
        if self.should_show():
            if not self.isVisible():
                self.show()
        elif self.isVisible():
            self.hide()

    # ---- 事件處理 ----
    def _on_status(self, text: str) -> None:
        self.status_label.setText(text)
        self.status_label.setVisible(bool(text))
        self._render()
        if self.covering:
            self._update_visible()

    def _on_event(self, ev: SubtitleEvent) -> None:
        if ev.state == "speaker":   # 只補標是誰說的：不算新字幕，不重設自動隱藏
            self.speakers[ev.id] = ev.speaker
            while len(self.speakers) > 3000:
                self.speakers.pop(next(iter(self.speakers)))
            if ev.id in self.items or self.scroll > 0:
                self._render()
            if self.history_win is not None and self.history_win.isVisible():
                self.history_win.set_items(list(self.history.values()), self.flagged, self.speakers)
            return
        if ev.state == "retract":
            self.items.pop(ev.id, None)
        elif ev.state == "drop":
            cur = self.items.get(ev.id)
            if cur and cur.state == "partial":
                del self.items[ev.id]
        else:
            cur = self.items.get(ev.id)
            if cur and cur.state == "partial" and ev.state == "partial" and not ev.target and cur.target:
                # 辨識中的字更新了，暫定譯文先留著，等下一次暫定譯文或定稿
                ev = SubtitleEvent(ev.id, "partial", ev.source, cur.target, ev.start, ev.end, ev.lang)
            # 翻譯完成（或已定稿）後不要被晚到的 partial（例：晚到的暫定譯文）蓋掉
            late = cur and ev.state != "translated" and (
                cur.state == "translated" or (cur.state == "final" and ev.state == "partial"))
            if not late:
                self.items[ev.id] = ev
            self.items.move_to_end(ev.id)
            self.items = OrderedDict(sorted(self.items.items()))
        while len(self.items) > self.max_lines + 1:
            self.items.popitem(last=False)
        self._update_history(ev)
        if self.cover is not None and ev.state == "translated" and self.cover.translated(ev.id, ev.target):
            self.covering = True
        self._render()
        if ev.state in ("partial", "final", "translated"):
            self.idle = False
            self._kick_idle()
            self._update_visible()

    def _update_history(self, ev: SubtitleEvent) -> None:
        if ev.state in ("drop", "retract"):
            self.history.pop(ev.id, None)
        elif ev.state in ("final", "translated"):
            cur = self.history.get(ev.id)
            if cur and cur.state == "translated" and ev.state != "translated":
                return
            is_new = ev.id not in self.history
            self.history[ev.id] = ev
            if is_new and self.scroll > 0:
                self.scroll += 1  # 正在看舊字幕時，新字幕進來不要讓畫面跳動
            while len(self.history) > 3000:
                self.history.popitem(last=False)
        else:
            return
        if self.history_win is not None and self.history_win.isVisible():
            self.history_win.set_items(list(self.history.values()), self.flagged, self.speakers)

    # ---- 滑鼠停在字幕上變淡 ----
    def _fade_to(self, value: float) -> None:
        if abs(self.windowOpacity() - value) < 0.01:
            return
        self._fade.stop()
        self._fade.setStartValue(self.windowOpacity())
        self._fade.setEndValue(value)
        self._fade.start()

    def _hover_hold(self, ms: int = 1500) -> None:
        """正在用滾輪、拖曳、移動滑鼠：先恢復清楚，停下一陣子後再變淡。"""
        self._fade_to(1.0)
        if self.hover_opacity < 1 and self.underMouse():
            self._hover_timer.start(ms)

    def _hover_fade(self) -> None:
        # 滑鼠在工具列上、選單開著、正在拖曳或拉寬度時不變淡（要看清楚按鈕）
        if (QApplication.activePopupWidget() is not None or self._in_bar()
                or self._drag is not None or self._resize_edge is not None):
            return
        self._fade_to(self.hover_opacity)

    def _in_bar(self) -> bool:
        return self.bar.shown and 0 <= self.mapFromGlobal(QCursor.pos()).y() < BAR_H

    def enterEvent(self, e):
        self._bar_timer.stop()
        self._show_bar(True)
        if self.hover_opacity < 1 and self._drag is None:
            self._hover_timer.start(800)
        super().enterEvent(e)

    def leaveEvent(self, e):
        self._hover_timer.stop()
        self._fade_to(1.0)
        if self._resize_edge is None:
            self.unsetCursor()
        self._bar_timer.start(1200)
        super().leaveEvent(e)

    # ---- 工具列 ----
    def _show_bar(self, on: bool) -> None:
        if self.bar.shown != on:
            self.bar.set_shown(on)
            self.update()

    def _maybe_hide_bar(self) -> None:
        if (self.underMouse() or QApplication.activePopupWidget() is not None
                or self._drag is not None or self._resize_edge is not None):
            self._bar_timer.start(1200)
            return
        self._show_bar(False)

    def _setup_bar(self) -> None:
        b = self.bar
        b.btn_rec.clicked.connect(self.act_pause.toggle)
        lang_menu = QMenu(self)
        lang_menu.addActions(list(self.lang_actions.values()))
        b.btn_lang.setMenu(lang_menu)
        b.btn_more.setMenu(self.menu)
        self.settings_menu = QMenu(self)
        self.settings_menu.aboutToShow.connect(self._fill_settings_menu)
        self._fill_settings_menu()
        b.btn_settings.setMenu(self.settings_menu)
        b.btn_history.clicked.connect(self.open_history)
        close_menu = QMenu(self)
        close_menu.addAction("隱藏字幕視窗（之後從右下角「譯」圖示打開）").triggered.connect(self._hide_window)
        close_menu.addAction("結束程式").triggered.connect(self._quit)
        b.btn_min.clicked.connect(self.minimize)
        b.btn_close.setMenu(close_menu)
        b.set_language(self.language)
        b.set_paused(self.paused)
        b.set_shown(False)
        b.fit(self.width())

    def _fill_settings_menu(self) -> None:
        """工具列齒輪：字的大小、背景深淺、顯示原文等（每次打開重建，勾選才會是最新的）。"""
        m = self.settings_menu
        m.clear()
        fm = m.addMenu("字的大小")
        for label, size in FONT_SIZES:
            a = fm.addAction(label)
            a.setCheckable(True)
            a.setChecked(self.font_size == size)
            a.triggered.connect(lambda _=False, x=size: self.set_font_size(x))
        om = m.addMenu("背景深淺")
        for label, value in OPACITIES:
            a = om.addAction(label)
            a.setCheckable(True)
            a.setChecked(abs(self.opacity - value) < 0.01)
            a.triggered.connect(lambda _=False, x=value: self.set_opacity(x))
        m.addSeparator()
        for a in (self.act_source, self.act_idle, self.act_capture, self.act_through, self.act_save_gpu,
                  self.act_speakers):
            m.addAction(a)
        m.addSeparator()
        m.addAction("寬度恢復預設").triggered.connect(self.reset_width)
        m.addAction("字幕視窗移回下方中間").triggered.connect(self.reset_position)
        m.addAction("使用引導…").triggered.connect(lambda: self.on_onboarding and self.on_onboarding())

    def set_opacity(self, value: float) -> None:
        self.opacity = max(0.1, min(1.0, float(value)))
        self.settings.setValue("opacity", self.opacity)
        self.update()

    # ---- 縮小成小圓鈕 ----
    def minimize(self) -> None:
        if self.minimized:
            return
        self.minimized = True
        if self.bubble is None:
            self.bubble = MiniBubble(self.restore)
        self.bubble.paused = self.paused
        # 小圓鈕放在字幕框右上角（工具列下面），展開時字幕框回到相對的位置
        s = MiniBubble.SIZE
        self.bubble.move(self.x() + self.width() - s - 8, self.y() + BAR_H)
        self._update_visible()
        self.bubble.show()

    def restore(self) -> None:
        if not self.minimized:
            return
        self.minimized = False
        if self.bubble is not None:
            b = self.bubble
            self.move(b.x() + MiniBubble.SIZE + 8 - self.width(), b.y() - BAR_H)
            self.settings.setValue("pos", self.pos())
            b.hide()
        self.idle = False
        self._kick_idle()
        self._update_visible()
        if self.should_show():
            self.raise_()

    def _hide_window(self) -> None:
        self._apply_visibility_mode("hidden")
        self.tray.showMessage("Orange Live Translate",
                              "字幕視窗已隱藏。要再打開：按右下角「譯」圖示 →「字幕視窗」→「只在聽譯時顯示」",
                              QSystemTrayIcon.Information, 6000)

    # ---- 寬度 ----
    def _max_width(self) -> int:
        scr = self.screen() or QApplication.primaryScreen()
        return scr.availableGeometry().width() if scr is not None else 4000

    def _initial_width(self) -> int:
        try:
            w = int(self.settings.value("width", self.cfg.get("width", 1100)))
        except (TypeError, ValueError):
            w = int(self.cfg.get("width", 1100))
        return max(MIN_WIDTH, min(self._max_width(), w))

    def set_width(self, w: int, anchor: str = "left") -> None:
        """改寬度；anchor＝right 時右邊固定不動（從左邊緣拉）。"""
        w = max(MIN_WIDTH, min(self._max_width(), int(w)))
        x = self.x() + self.width() - w if anchor == "right" else self.x()
        self.setGeometry(x, self.y(), w, self.height())
        self.bar.fit(self.width())

    def reset_width(self) -> None:
        cx = self.x() + self.width() // 2
        self.set_width(int(self.cfg.get("width", 1100)))
        self.move(cx - self.width() // 2, self.y())
        self._save_geometry()

    def _save_geometry(self) -> None:
        self.settings.setValue("width", self.width())
        self.settings.setValue("pos", self.pos())

    def _fit_height(self) -> None:
        """高度跟著字幕行數和寬度（換行）調整，寬度不動。"""
        lay = self.layout()
        lay.invalidate()
        h = self.heightForWidth(self.width()) if self.hasHeightForWidth() else -1
        if h <= 0:
            h = lay.totalSizeHint().height()
        if h != self.height():
            self.resize(self.width(), h)

    def resizeEvent(self, e):
        super().resizeEvent(e)
        if self.width() != self._last_w:   # 寬度變了，換行跟著變，高度要重算
            self._last_w = self.width()
            self.bar.fit(self.width())
            QTimer.singleShot(0, self._fit_height)

    def _edge_at(self, pos) -> str | None:
        if self.click_through:
            return None
        top = 0 if self.bar.shown else BAR_H - 8
        if pos.y() < top:
            return None
        if pos.x() <= EDGE:
            return "left"
        if pos.x() >= self.width() - EDGE:
            return "right"
        return None

    def showEvent(self, e):
        super().showEvent(e)
        if self.capture_hidden or self.screen_on:
            set_capture_hidden(int(self.winId()), True)

    # ---- 畫面翻譯 ----
    def screen_lang(self) -> str | None:
        """系統匣選的遊戲語言 ja／en；沒選過回傳 None（用 config 的 screen.language）。"""
        v = str(self.settings.value("screen_lang", "") or "")
        return v if v in ("ja", "en") else None

    def show_screen_lang(self, lang: str) -> None:
        """只更新系統匣的勾選（啟動時 app.py 告訴目前用哪個語言）。"""
        for code, a in self.screen_lang_actions.items():
            a.blockSignals(True)
            a.setChecked(code == lang)
            a.blockSignals(False)

    def _choose_screen_lang(self, lang: str) -> None:
        self.settings.setValue("screen_lang", lang)
        self.show_screen_lang(lang)
        if self.on_screen_lang:
            self.on_screen_lang(lang)

    def _toggle_screen(self, on: bool) -> None:
        if on == self.screen_on:
            return
        if on and self.screen_target() is None:
            self._uncheck_screen()
            self.tray.showMessage("Orange Live Translate", "沒找到遊戲視窗：請先開遊戲，再到系統匣「畫面翻譯」→「選擇遊戲視窗」",
                                  QSystemTrayIcon.Information, 5000)
            return
        self._set_screen(on)

    def _uncheck_screen(self) -> None:
        self.act_screen.blockSignals(True)
        self.act_screen.setChecked(False)
        self.act_screen.blockSignals(False)

    # ---- 認遊戲程式 ----
    def screen_target(self, resume: bool = False):
        """要讀的遊戲視窗。上次那個遊戲還開著就用它，否則用最上面、不是瀏覽器或聊天軟體的視窗。
        resume＝開程式時接著讀：遊戲還沒開也先等著。都找不到回傳 None。"""
        from ..screen.target import WindowSource, list_windows, pick_game

        key = str(self.settings.value("screen_game", "") or "")
        if resume and not key:     # 還沒選過遊戲：開程式時不要自己抓一個視窗來讀
            return None
        game = pick_game(list_windows(), key)
        if game is None or (resume and key and game.key != key):
            return WindowSource(None, key, self._screen_crop(key)) if resume and key else None
        self.settings.setValue("screen_game", game.key)
        return WindowSource(game, crop=self._screen_crop(game.key))

    def _screen_crop(self, key: str) -> tuple | None:
        """這個遊戲只讀視窗裡的哪一塊（比例）；沒框過就是整個視窗。"""
        name, _, v = str(self.settings.value("screen_crop", "") or "").rpartition("=")
        try:
            r = tuple(float(x) for x in v.split(","))
        except ValueError:
            return None
        return r if name == key and len(r) == 4 and r[2] > 0 and r[3] > 0 else None

    def _fill_game_menu(self) -> None:
        from ..screen.target import NOT_GAMES, list_windows

        self.game_menu.clear()
        now = str(self.settings.value("screen_game", "") or "")
        wins = sorted(list_windows(), key=lambda g: g.exe in NOT_GAMES)   # 像遊戲的排前面
        for g in wins[:20]:
            a = self.game_menu.addAction(g.title[:40].replace("&", "&&"))
            a.setCheckable(True)
            a.setChecked(g.key == now)
            a.triggered.connect(lambda _=False, g=g: self._choose_game(g))
        if not wins:
            self.game_menu.addAction("沒有開著的視窗").setEnabled(False)

    def _choose_game(self, game) -> None:
        self.settings.setValue("screen_game", game.key)
        self._set_screen(True)

    def _toggle_cover(self, on: bool) -> None:
        self.settings.setValue("screen_cover", on)
        self._start_cover(self._target if self.screen_on else None)

    def _start_cover(self, target) -> None:
        """開始或停止把中文蓋在遊戲上。"""
        self.covering = False
        if target is None or not hasattr(target, "grab") or not self.act_cover.isChecked():
            if self.cover is not None:
                self.cover.stop()
        else:
            if self.cover is None:
                from .cover import Covers

                self.cover = Covers()
            self.cover.start(target)
        self._update_visible()

    def cover_update(self, what: str, eid: int = 0, layout=None) -> None:
        """執行緒安全：讀字的執行緒通知台詞的位置（pending）、換掉了（gone）、又出現了（again）。"""
        self.bridge.cover.emit(what, eid, layout)

    def _on_cover(self, what: str, eid: int, layout) -> None:
        if self.cover is None or self.cover.source is None:
            return
        if what == "pending":
            self.cover.pending(eid, layout)
        elif what == "again":
            self.cover.again(layout)
        else:
            self.cover.leave(layout)

    def _set_screen(self, on: bool, target=None) -> None:
        self._target = (target or self.screen_target()) if on else None
        if on and self._target is None:
            on = False
        self.screen_on = on
        self.act_screen.blockSignals(True)
        self.act_screen.setChecked(on)
        self.act_screen.blockSignals(False)
        # 讀字時一定不能截到自己的中文字幕；關掉後恢復使用者原本的設定
        ok = set_capture_hidden(int(self.winId()), on or self.capture_hidden)
        if on and not ok:
            self.tray.showMessage("Orange Live Translate",
                                  "這個版本的 Windows 無法讓截圖略過字幕視窗，請把字幕視窗移到框選區域外面",
                                  QSystemTrayIcon.Warning, 5000)
        self._start_cover(self._target)
        if on:
            self._flash_region()
            if getattr(self._target, "title", ""):
                self.notice(f"正在讀：{self._target.title}\n不是這個的話，到系統匣「畫面翻譯」→「選擇遊戲視窗」改")
        if self.on_screen:
            self.on_screen(self._target)

    def _choose_region(self) -> None:
        from .region import RegionSelector

        if self._selector is not None:
            return

        def done(rect):
            self._selector = None
            if rect is None:
                return
            from ..screen.target import client_rect, list_windows

            # 框到哪個遊戲視窗：記成「視窗裡的哪一塊」，視窗移動、改大小都還對得上
            cx, cy = rect[0] + rect[2] // 2, rect[1] + rect[3] // 2
            for g in list_windows():
                c = client_rect(g.hwnd)
                if c and c[0] <= cx < c[0] + c[2] and c[1] <= cy < c[1] + c[3]:
                    x0, y0 = max(rect[0], c[0]), max(rect[1], c[1])
                    x1, y1 = min(rect[0] + rect[2], c[0] + c[2]), min(rect[1] + rect[3], c[1] + c[3])
                    crop = ((x0 - c[0]) / c[2], (y0 - c[1]) / c[3], (x1 - x0) / c[2], (y1 - y0) / c[3])
                    self.settings.setValue("screen_game", g.key)
                    self.settings.setValue("screen_crop", g.key + "=" + ",".join(f"{v:.4f}" for v in crop))
                    self._set_screen(True)
                    return
            self._set_screen(True, tuple(int(x) for x in rect))   # 認不出視窗：照舊讀螢幕上這一塊

        self._selector = RegionSelector(done)
        self._selector.open()

    def _whole_window(self) -> None:
        """不要只讀框選的那一塊，改回讀整個遊戲視窗。"""
        self.settings.setValue("screen_crop", "")
        if self.screen_on:
            self._set_screen(True)

    def _flash_region(self) -> None:
        from .region import RegionFlash

        t = self._target
        r = t.rect() if hasattr(t, "rect") else t
        if r:
            self._flash = RegionFlash(r)
            self._flash.show()

    def set_screen_active(self, on: bool) -> None:
        """執行緒安全：app.py 啟動畫面翻譯失敗時關掉勾選。"""
        self.bridge.screen.emit(on)

    def _sync_screen(self, on: bool) -> None:
        if on != self.screen_on:
            self.screen_on = on
            self.act_screen.blockSignals(True)
            self.act_screen.setChecked(on)
            self.act_screen.blockSignals(False)
            set_capture_hidden(int(self.winId()), on or self.capture_hidden)
            if not on:
                self._target = None
                self._start_cover(None)

    def _toggle_capture_hidden(self, on: bool) -> None:
        self.capture_hidden = on
        self.settings.setValue("capture_hidden", on)
        ok = set_capture_hidden(int(self.winId()), on or self.screen_on)
        if on and not ok:
            self.tray.showMessage("Orange Live Translate", "這個版本的 Windows 不支援錄影時隱藏字幕（需要 Windows 10 2004 以上）",
                                  QSystemTrayIcon.Warning, 3000)

    # ---- 往回看舊字幕 ----
    def wheelEvent(self, e):
        self._hover_hold()
        steps = int(e.angleDelta().y() / 120) or (1 if e.angleDelta().y() > 0 else -1)
        n = len(self.history)
        self.scroll = max(0, min(self.scroll + steps, max(0, n - self.max_lines)))
        if self.scroll > 0:
            self._scroll_timer.start(30_000)  # 30 秒沒動作就回到即時字幕
        self._render()

    def _scroll_to_live(self):
        self.scroll = 0
        self._render()

    def mouseDoubleClickEvent(self, e):
        self.open_history()

    def open_history(self):
        if self.history_win is None:
            self.history_win = HistoryWindow()
            self.history_win.on_flag = self._flag_by_id
            self.history_win.on_change = self._update_visible
        elif not self.history_win.isVisible():
            self.history_win._follow = True   # 重新打開：從最新的開始看
        self.history_win.set_items(list(self.history.values()), self.flagged, self.speakers)
        self.history_win.show()
        self.history_win.raise_()
        self.history_win.activateWindow()

    def open_records(self):
        from .records import RecordsWindow

        if getattr(self, "records_win", None) is None:
            self.records_win = RecordsWindow()
        else:
            self.records_win.refresh()
        self.records_win.show()
        self.records_win.raise_()
        self.records_win.activateWindow()

    def open_documents(self):
        if getattr(self, "documents_win", None) is None:
            if self.on_documents is None:
                return
            self.documents_win = self.on_documents()
        self.documents_win.show()
        self.documents_win.raise_()
        self.documents_win.activateWindow()

    def _render(self) -> None:
        if self.scroll > 0:
            hist = list(self.history.values())
            end = len(hist) - self.scroll
            rows = hist[max(0, end - self.max_lines):end]
            self.scroll_label.setText(f"▲ 舊字幕 {end}/{len(hist)}　滾輪往下回到最新（雙擊開啟完整紀錄）")
            self.scroll_label.setVisible(True)
        else:
            self.scroll_label.setVisible(False)
            visible = list(self.items.values())
            # 最多顯示 max_lines 句定稿＋1 句辨識中
            finals = [e for e in visible if e.state != "partial"][-self.max_lines:]
            partial = [e for e in visible if e.state == "partial"][-1:]
            rows = finals + partial
        for i, (s, t) in enumerate(self.labels):
            if i < len(rows):
                ev = rows[i]
                s.setText(ev.source)
                s.setVisible(self.show_source or ev.state != "translated")
                if ev.state == "partial":
                    s.setStyleSheet("color:#bbbbbb;")
                    # 暫定譯文（長句還沒講完時先翻的）：灰色，定稿後整句重翻蓋掉
                    t.setText(ev.target or "")
                    t.setStyleSheet("color:#aaaaaa;")
                    t.setVisible(bool(ev.target))
                elif ev.state == "final":
                    s.setStyleSheet("color:#dddddd;")
                    t.setText("…")
                    t.setStyleSheet("color:#888888;")
                    t.setVisible(True)
                else:
                    s.setStyleSheet("color:#c8c8c8;")
                    who = self.speakers.get(ev.id, 0)   # 多人直播：每個人一個編號＋顏色
                    t.setText(speaker_mark(who) + ev.target)
                    t.setStyleSheet(f"color:{speaker_color(who) if who else '#ffffff'};")
                    t.setVisible(True)
            else:
                s.setVisible(False)
                t.setVisible(False)
        self._fit_height()

    # ---- 外觀 ----
    def paintEvent(self, _):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        r = QRectF(self.rect()).adjusted(0.5, 0.5, -0.5, -0.5)
        if not self.bar.shown:
            # 工具列收起來時那一條完全透明（滑鼠點得到下面的東西），字幕不會上下跳
            r.setTop(BAR_H - 8 + 0.5)
        path = QPainterPath()
        path.addRoundedRect(r, 14, 14)
        p.fillPath(path, QColor(28, 28, 31, int(255 * self.opacity)))
        if not self.click_through:
            p.setPen(QColor(255, 255, 255, 40))
            p.drawPath(path)

    def sizeHint(self):
        sh = super().sizeHint()
        sh.setWidth(self.width())
        return sh

    # ---- 拖曳 ----
    def mousePressEvent(self, e):
        if e.button() != Qt.LeftButton:
            return
        self._hover_timer.stop()
        self._fade_to(1.0)
        gp = e.globalPosition().toPoint()
        edge = self._edge_at(e.position().toPoint())
        if edge:   # 左右邊緣：拉寬度
            self._resize_edge = (edge, gp.x(), self.geometry())
            return
        self._drag = gp - self.frameGeometry().topLeft()

    def mouseMoveEvent(self, e):
        gp = e.globalPosition().toPoint()
        if self._resize_edge is not None:
            edge, x0, g = self._resize_edge
            dx = gp.x() - x0
            w = max(MIN_WIDTH, min(self._max_width(), g.width() + (dx if edge == "right" else -dx)))
            x = g.x() if edge == "right" else g.x() + g.width() - w   # 拉左邊時右邊不動
            self.setGeometry(x, self.y(), w, self.height())
            return
        if self._drag is not None:
            self.move(gp - self._drag)
            return
        if self._edge_at(e.position().toPoint()):
            self.setCursor(Qt.SizeHorCursor)
        else:
            self.unsetCursor()
        if self.hover_opacity < 1:
            self._hover_hold(800)

    def mouseReleaseEvent(self, e):
        if self._resize_edge is not None:
            self._resize_edge = None
            self._save_geometry()
            self._hover_hold()
            return
        self._drag = None
        self.settings.setValue("pos", self.pos())
        self._hover_hold()

    def contextMenuEvent(self, e):
        rows = self.flag_candidates()
        if not rows or self.on_flag is None:
            self.menu.exec(e.globalPos())
            return
        # 右鍵字幕：最上面先列出畫面上的句子，點一下就標記「這句怪怪的」，下面是原本的選單
        menu = QMenu(self)
        title = menu.addAction("這句怪怪的（點一下標記，之後拿來改進）")
        title.setEnabled(False)
        for ev in reversed(rows):
            text = ev.target if len(ev.target) <= 28 else ev.target[:27] + "…"
            a = menu.addAction(("✓ 已標記：" if ev.id in self.flagged else "⚑ ") + text)
            a.setEnabled(ev.id not in self.flagged)
            a.triggered.connect(lambda _=False, x=ev: self.flag(x))
        menu.addSeparator()
        menu.addActions(self.menu.actions())
        menu.exec(e.globalPos())

    # ---- 「這句怪怪的」標記 ----
    def flag_candidates(self) -> list[SubtitleEvent]:
        """可以標記的句子：最新幾句已翻好的（往回捲時就是捲到的那幾句），舊的在前。"""
        if self.scroll > 0:
            hist = list(self.history.values())
            end = len(hist) - self.scroll
            rows = hist[max(0, end - self.max_lines):end]
        else:   # 最新的幾句已翻好的（剛被擠掉的那句也還能標）
            rows = [e for e in self.history.values() if e.state == "translated"][-self.max_lines:]
        return [e for e in rows if e.state == "translated" and e.target]

    def flag(self, ev: SubtitleEvent) -> bool:
        if self.on_flag is None or ev.id in self.flagged:
            return False
        ok = bool(self.on_flag(ev))
        if ok:
            self.flagged.add(ev.id)
            self._flash_status("已標記這句，謝謝！之後會用錄音找出是聽錯還是翻錯")
        else:
            self._flash_status("沒辦法標記：設定裡關掉了字幕紀錄（log.save_srt）")
        if self.history_win is not None and self.history_win.isVisible():
            self.history_win.set_items(list(self.history.values()), self.flagged, self.speakers)
        return ok

    def _flag_latest(self) -> None:
        rows = self.flag_candidates() if self.scroll == 0 else []
        rows = rows or [e for e in self.history.values() if e.state == "translated" and e.target][-1:]
        if rows:
            self.flag(rows[-1])
        else:
            self._flash_status("還沒有翻好的字幕可以標記")

    def _flag_by_id(self, eid: int) -> None:
        ev = self.history.get(eid)
        if ev is not None:
            self.flag(ev)

    def _flash_status(self, text: str, ms: int = 4000) -> None:
        old = self.status_label.text()
        self._on_status(text)
        QTimer.singleShot(ms, lambda: self.status_label.text() == text and self._on_status(old))

    def _restore_position(self):
        pos = self.settings.value("pos")
        if isinstance(pos, QPoint):
            # 12-09 上方多了工具列的空間：舊版存的位置往上移，字幕留在原本的地方（只做一次）
            if not self.settings.value("toolbar_v1") and QApplication.platformName() != "offscreen":
                pos = QPoint(pos.x(), pos.y() - BAR_H)
                self.settings.setValue("pos", pos)
            self.move(pos)
        else:
            screen = QApplication.primaryScreen().availableGeometry()
            self.move(screen.center().x() - self.width() // 2, screen.bottom() - 220 - BAR_H)
        if QApplication.platformName() != "offscreen":
            self.settings.setValue("toolbar_v1", True)

    # ---- 系統匣 ----
    def _setup_tray(self):
        self.menu = QMenu()
        self.act_pause = QAction("暫停", self, checkable=True)
        self.act_pause.toggled.connect(self._toggle_pause)
        self.act_through = QAction("滑鼠穿透（鎖定位置）", self, checkable=True)
        self.act_through.toggled.connect(self._toggle_click_through)
        self.act_source = QAction("顯示原文", self, checkable=True)
        self.act_source.setChecked(self.show_source)
        self.act_source.toggled.connect(self._toggle_source)
        act_history = QAction("字幕紀錄…（雙擊字幕框）", self)
        act_history.triggered.connect(self.open_history)
        act_records = QAction("直播紀錄…（以前的場次、點句子播放錄音）", self)
        act_records.triggered.connect(self.open_records)
        self.on_onboarding: Callable[[], None] | None = None   # app.py 設定：開啟使用引導
        act_guide = QAction("使用引導…", self)
        act_guide.triggered.connect(lambda: self.on_onboarding and self.on_onboarding())
        self.on_documents: Callable[[], object] | None = None   # app.py 設定：建立「翻譯文件」視窗
        self.act_documents = QAction("翻譯文件…（txt、srt、csv 整份翻成中文）", self)
        self.act_documents.triggered.connect(self.open_documents)
        act_flag = QAction("剛剛那句怪怪的（標記，之後拿來改進）", self)
        act_flag.triggered.connect(self._flag_latest)
        act_clear = QAction("清除字幕", self)
        act_clear.triggered.connect(self._clear)
        act_quit = QAction("結束", self)
        act_quit.triggered.connect(self._quit)
        # 聽譯語言（手動切換）
        lang_menu = self.menu.addMenu("聽譯語言")
        self.lang_group = QActionGroup(self)
        self.lang_actions: dict[str, QAction] = {}
        for code, label in (("auto", "自動（日文／英文）"), ("ja", "日文"), ("en", "英文")):
            a = QAction(label, self, checkable=True)
            a.setChecked(code == self.language)
            a.triggered.connect(lambda _=False, c=code: self._choose_language(c))
            self.lang_group.addAction(a)
            lang_menu.addAction(a)
            self.lang_actions[code] = a
        # 省顯示卡模式：app.py 用 setup_save_gpu 打開（有作用的電腦才顯示）
        self.on_save_gpu: Callable[[bool], None] | None = None
        self.act_save_gpu = QAction("省顯示卡模式（玩遊戲時用）", self, checkable=True)
        self.act_save_gpu.setVisible(False)
        self.act_save_gpu.toggled.connect(lambda on: self.on_save_gpu and self.on_save_gpu(on))
        self.menu.addAction(self.act_save_gpu)
        # 分辨說話者：app.py 用 setup_speakers 打開
        self.on_speakers: Callable[[bool], None] | None = None
        self.act_speakers = QAction("分辨說話者（多人直播用）", self, checkable=True)
        self.act_speakers.setVisible(False)
        self.act_speakers.toggled.connect(lambda on: self.on_speakers and self.on_speakers(on))
        self.menu.addAction(self.act_speakers)
        # 辨識模型選單：12-09 使用者要求拿掉 anime-whisper（動畫腔）後只剩 Whisper，不再顯示選單
        #（config 的 asr.engine 仍可指定其他引擎，給開發測試用）
        self.engine_actions: dict[str, QAction] = {}
        # 字幕視窗什麼時候顯示
        vis_menu = self.menu.addMenu("字幕視窗")
        self.vis_group = QActionGroup(self)
        self.vis_actions: dict[str, QAction] = {}
        for code, label in VISIBILITY.items():
            a = QAction(label, self, checkable=True)
            a.setChecked(code == self.visibility)
            a.triggered.connect(lambda _=False, c=code: self._apply_visibility_mode(c))
            self.vis_group.addAction(a)
            vis_menu.addAction(a)
            self.vis_actions[code] = a
        vis_menu.addSeparator()
        self.act_idle = QAction("沒人說話時自動隱藏", self, checkable=True)
        self.act_idle.setChecked(self.idle_hide_sec > 0)
        self.act_idle.toggled.connect(self._toggle_idle_hide)
        self.act_capture = QAction("錄影、截圖時不拍到字幕", self, checkable=True)
        self.act_capture.setChecked(self.capture_hidden)
        self.act_capture.toggled.connect(self._toggle_capture_hidden)
        vis_menu.addAction(self.act_idle)
        vis_menu.addAction(self.act_capture)
        # 畫面翻譯：讀遊戲對話框上的日文（不用聽聲音）
        scr_menu = self.menu.addMenu("畫面翻譯（遊戲字幕）")
        self.act_screen = QAction("讀畫面上的字來翻譯", self, checkable=True)
        self.act_screen.toggled.connect(self._toggle_screen)
        self.game_menu = QMenu("選擇遊戲視窗", scr_menu)
        self.game_menu.aboutToShow.connect(self._fill_game_menu)
        self.act_cover = QAction("中文直接蓋在遊戲台詞上", self, checkable=True)
        self.act_cover.setChecked(str(self.settings.value("screen_cover", "true")).lower() != "false")
        self.act_cover.toggled.connect(self._toggle_cover)
        act_whole = QAction("讀整個遊戲視窗（自動找台詞）", self)
        act_whole.triggered.connect(self._whole_window)
        act_region = QAction("自己框選要翻的地方…", self)
        act_region.triggered.connect(self._choose_region)
        act_show_region = QAction("顯示目前的區域", self)
        act_show_region.triggered.connect(self._flash_region)
        scr_menu.addAction(self.act_screen)
        scr_menu.addMenu(self.game_menu)
        for a in (self.act_cover, act_whole, act_region, act_show_region):
            scr_menu.addAction(a)
        # 遊戲的語言：只跑那個語言的讀字和翻譯模型，另一個不載入（12-03 使用者：不要每次都全部跑）
        scr_menu.addSeparator()
        self.screen_lang_group = QActionGroup(self)
        self.screen_lang_actions: dict[str, QAction] = {}
        for code, label in (("ja", "遊戲是日文"), ("en", "遊戲是英文")):
            a = QAction(label, self, checkable=True)
            a.setChecked(code == self.screen_lang())
            a.triggered.connect(lambda _=False, c=code: self._choose_screen_lang(c))
            self.screen_lang_group.addAction(a)
            scr_menu.addAction(a)
            self.screen_lang_actions[code] = a
        self.menu.addSeparator()
        self.menu.addAction(self.act_documents)
        for a in (act_flag, act_history, act_records, self.act_pause, self.act_through, self.act_source, act_clear):
            self.menu.addAction(a)
        self.menu.addSeparator()
        self.act_update = QAction("", self)
        self.act_update.setVisible(False)
        self.act_update.triggered.connect(self._open_update)
        self.menu.addAction(self.act_update)
        self.menu.addAction(act_guide)
        self.menu.addAction(act_quit)
        from .. import __version__

        self.tray = QSystemTrayIcon(_make_icon(), self)
        self.tray.setToolTip(f"Orange Live Translate {__version__}\n按一下開啟選單（最下面是「結束」）")
        self.tray.setContextMenu(self.menu)
        # 左鍵也開選單（12-08 使用者：想要好找的地方關閉程式，不要再點一次 exe）
        self.tray.activated.connect(self._tray_clicked)
        self._balloon = ""   # 目前的系統匣通知是哪一種：點「有新版」才開下載頁
        self.tray.messageClicked.connect(self._message_clicked)
        self.tray.show()
        # 剛開始用的前 3 次開啟：提醒程式在右下角系統匣、從那裡結束（測試的 offscreen 不算次數）
        n = int(self.settings.value("tray_hint_shown", 0) or 0)
        if n < 3 and QApplication.platformName() != "offscreen":
            self.settings.setValue("tray_hint_shown", n + 1)
            QTimer.singleShot(1500, self._show_tray_hint)

    def _tray_clicked(self, reason) -> None:
        if reason == QSystemTrayIcon.Trigger:   # 左鍵單擊（右鍵 Qt 會自己開選單）
            self.menu.popup(QCursor.pos())

    def _show_tray_hint(self) -> None:
        if self._balloon == "update":   # 已經在顯示「有新版」就不蓋掉
            return
        self._balloon = "hint"
        self.tray.showMessage("Orange Live Translate 已開啟",
                              "程式在右下角的「譯」圖示（看不到時按 ^ 展開）。\n按一下圖示可以設定或「結束」。",
                              QSystemTrayIcon.Information, 6000)

    def _message_clicked(self) -> None:
        if self._balloon == "update":
            self._open_update()

    # ---- 省顯示卡模式 ----
    def setup_save_gpu(self, on: bool, callback: Callable[[bool], None]) -> None:
        """顯示「省顯示卡模式」選項；on＝上次的選擇（只打勾，不觸發切換）。"""
        self.act_save_gpu.setChecked(on)
        self.act_save_gpu.setVisible(True)
        self.on_save_gpu = callback

    def setup_speakers(self, on: bool, callback: Callable[[bool], None]) -> None:
        """顯示「分辨說話者」選項；on＝上次的選擇（只打勾，不觸發切換）。"""
        self.act_speakers.setChecked(on)
        self.act_speakers.setVisible(True)
        self.on_speakers = callback

    def _sync_speakers(self, on: bool) -> None:
        """啟動失敗時把勾選改回來（不再觸發切換）。"""
        self.act_speakers.blockSignals(True)
        self.act_speakers.setChecked(on)
        self.act_speakers.blockSignals(False)

    def notice(self, text: str) -> None:
        """執行緒安全：右下角跳出短通知。"""
        self.bridge.notice.emit(text)

    def _show_notice(self, text: str) -> None:
        self._balloon = "notice"
        self.tray.showMessage("Orange Live Translate", text, QSystemTrayIcon.Information, 4000)

    # ---- 辨識模型 ----
    def set_engine(self, kind: str) -> None:
        self.bridge.engine.emit(kind)

    def _sync_engine(self, kind: str) -> None:
        self.engine = kind
        if kind in self.engine_actions:
            self.engine_actions[kind].setChecked(True)

    def _choose_engine(self, kind: str) -> None:
        if kind == self.engine:
            return
        if self.on_engine:
            self.on_engine(kind)

    # ---- 語言 ----
    def set_language(self, lang: str) -> None:
        """執行緒安全：別處（例如 Chrome 擴充功能）切換語言時同步選單。"""
        self.bridge.language.emit(lang)

    def _sync_language(self, lang: str) -> None:
        self.language = lang
        self.bar.set_language(lang)
        if lang in self.lang_actions:
            self.lang_actions[lang].setChecked(True)

    def _choose_language(self, lang: str) -> None:
        self._sync_language(lang)
        if self.on_language:
            self.on_language(lang)
        names = {"auto": "自動", "ja": "日文", "en": "英文"}
        self.tray.showMessage("Orange Live Translate", f"聽譯語言：{names.get(lang, lang)}",
                              QSystemTrayIcon.Information, 1500)

    def _toggle_pause(self, on: bool):
        self.paused = on
        self.bar.set_paused(on)
        if self.bubble is not None:
            self.bubble.paused = on
            self.bubble.update()
        if self.on_pause:
            self.on_pause(on)
        self._on_status("已暫停" if on else "")

    def _toggle_click_through(self, on: bool):
        self.click_through = on
        self.setWindowFlag(Qt.WindowTransparentForInput, on)
        if on:   # 穿透後點不到工具列，提醒從哪裡取消
            self.unsetCursor()
            self._show_bar(False)
            self.tray.showMessage("Orange Live Translate",
                                  "字幕視窗已鎖定（滑鼠穿透）。要取消：按右下角「譯」圖示 →「滑鼠穿透」",
                                  QSystemTrayIcon.Information, 5000)
        if self.should_show():   # 改視窗旗標會把視窗藏起來，要重新顯示
            self.show()
        self.update()

    def _toggle_source(self, on: bool):
        self.show_source = on
        self.settings.setValue("show_source", on)
        self._render()

    def set_font_size(self, size: int) -> None:
        """譯文字的大小（原文跟著按比例），立刻套用並記住。"""
        self.font_size = max(14, min(60, int(size)))
        self.settings.setValue("font_size", self.font_size)
        self.tgt_font.setPointSize(self.font_size)
        self.src_font.setPointSize(max(10, round(self.font_size * 0.6)))
        for s, t in self.labels:
            s.setFont(self.src_font)
            t.setFont(self.tgt_font)
        self._render()

    def reset_position(self) -> None:
        """字幕視窗移回螢幕下方中間。"""
        screen = QApplication.primaryScreen().availableGeometry()
        self.move(screen.center().x() - self.width() // 2, screen.bottom() - 220 - BAR_H)
        self.settings.setValue("pos", self.pos())

    def _clear(self):
        # 只清畫面，字幕紀錄保留
        self.items.clear()
        self.scroll = 0
        self._render()

    def _quit(self):
        if self.minimized:
            self.restore()   # 存的是展開時的位置
        self.settings.setValue("pos", self.pos())
        if self.on_quit:
            self.on_quit()
        QApplication.quit()
