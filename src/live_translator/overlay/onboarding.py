"""第一次使用的引導（參考知了 Cicada 的四步引導，11-30）。

歡迎 → 安裝擴充功能（連上就打勾）→ 試試看（第一句字幕出現就打勾）→ 字幕外觀（字的大小立刻套用）。
只在第一次開啟時出現（user_state.json 的 onboarded；已經有直播紀錄的舊使用者不出現），系統匣「使用引導…」可以再開。
"""
from __future__ import annotations

from pathlib import Path
from typing import Callable

STEPS = ["歡迎", "擴充功能", "試試看", "字幕外觀"]


def should_onboard(state: dict, logdir: Path) -> bool:
    """還沒看過引導、而且沒有任何直播紀錄（舊使用者不打擾）。"""
    if state.get("onboarded"):
        return False
    return not any(Path(logdir).glob("live-*.srt"))


def step_checks(status: dict, ext_connected: bool, got_subtitle: bool) -> dict[str, bool]:
    """各步驟的完成狀態（介面上的打勾）。"""
    return {"loaded": bool(status.get("live")), "extension": bool(ext_connected),
            "capturing": bool(status.get("capturing")), "subtitle": bool(got_subtitle)}


_CSS = """
QWidget#root { background:#F3F4F6; }
QLabel { color:#15171C; font-family:'Microsoft JhengHei UI'; font-size:14px; }
QLabel#title { font-size:24px; font-weight:bold; }
QLabel#hint { color:#6B7080; font-size:13px; }
QLabel#ok { color:#1E8E3E; font-weight:bold; }
QLabel#wait { color:#6B7080; }
QPushButton { font-family:'Microsoft JhengHei UI'; font-size:14px; padding:8px 18px; border-radius:8px;
              border:1px solid #D5D8DE; background:#FFFFFF; color:#15171C; }
QPushButton#primary { background:#15171C; color:#FFFFFF; border:none; font-weight:bold; }
QPushButton#flat { border:none; background:transparent; color:#5A5F6B; }
QFrame#card { background:#FFFFFF; border-radius:12px; }
QFrame#preview { background:#15171C; border-radius:10px; }
QCheckBox { font-family:'Microsoft JhengHei UI'; font-size:14px; color:#15171C; }
"""


def _build_class():
    from PySide6.QtCore import QObject, Qt, QTimer, Signal
    from PySide6.QtGui import QGuiApplication, QPainter, QColor
    from PySide6.QtWidgets import (QCheckBox, QFrame, QHBoxLayout, QLabel, QPushButton, QSlider,
                                   QStackedWidget, QVBoxLayout, QWidget)

    class _Bridge(QObject):
        subtitle = Signal(object)

    class Progress(QWidget):
        """上方分段進度條＋步驟名稱。"""

        def __init__(self):
            super().__init__()
            self.step = 0
            self.setFixedHeight(34)

        def paintEvent(self, _):
            p = QPainter(self)
            p.setRenderHint(QPainter.Antialiasing)
            n, gap = len(STEPS), 8
            w = (self.width() - gap * (n - 1)) / n
            f = p.font()
            f.setFamily("Microsoft JhengHei UI")
            f.setPixelSize(12)
            p.setFont(f)
            for i, name in enumerate(STEPS):
                x = i * (w + gap)
                p.setPen(Qt.NoPen)
                p.setBrush(QColor("#15171C" if i <= self.step else "#D5D8DE"))
                p.drawRoundedRect(int(x), 0, int(w), 4, 2, 2)
                p.setPen(QColor("#15171C" if i == self.step else "#6B7080"))
                p.drawText(int(x), 10, int(w), 20, Qt.AlignLeft | Qt.AlignVCenter, name)

    class OnboardingWindow(QWidget):
        def __init__(self, get_status: Callable[[], dict], ext_connected: Callable[[], bool],
                     overlay=None, extension_dir: Path | None = None,
                     on_done: Callable[[], None] | None = None):
            super().__init__(None, Qt.Window)
            from ..config import ROOT

            self.get_status, self.ext_connected = get_status, ext_connected
            self.overlay, self.on_done = overlay, on_done
            self.extension_dir = Path(extension_dir or ROOT / "extension")
            self.got_subtitle = False
            self.bridge = _Bridge()
            self.bridge.subtitle.connect(self._on_subtitle)
            self.setObjectName("root")
            self.setStyleSheet(_CSS)
            self.setWindowTitle("開始使用 - Orange Live Translate")
            self.resize(720, 560)

            self.progress = Progress()
            self.pages = QStackedWidget()
            self.checks: dict[str, QLabel] = {}
            for build in (self._page_welcome, self._page_extension, self._page_try, self._page_style):
                self.pages.addWidget(build())
            self.btn_back = QPushButton("上一步", objectName="flat")
            self.btn_back.clicked.connect(lambda: self._go(self.pages.currentIndex() - 1))
            self.btn_skip = QPushButton("略過引導", objectName="flat")
            self.btn_skip.clicked.connect(self._finish)
            self.btn_next = QPushButton("繼續 →", objectName="primary")
            self.btn_next.clicked.connect(self._next)
            bottom = QHBoxLayout()
            bottom.addWidget(self.btn_back)
            bottom.addWidget(self.btn_skip)
            bottom.addStretch(1)
            bottom.addWidget(self.btn_next)
            lay = QVBoxLayout(self)
            lay.setContentsMargins(36, 28, 36, 24)
            lay.addWidget(self.progress)
            lay.addSpacing(12)
            lay.addWidget(self.pages, 1)
            lay.addLayout(bottom)
            self._timer = QTimer(self)
            self._timer.timeout.connect(self._poll)
            self._timer.start(500)
            self._go(0)

        # ---- 共用 ----
        def _page(self, title: str, hint: str) -> tuple[QWidget, QVBoxLayout]:
            w = QWidget()
            v = QVBoxLayout(w)
            v.setContentsMargins(0, 0, 0, 0)
            v.addWidget(QLabel(title, objectName="title"))
            h = QLabel(hint, objectName="hint")
            h.setWordWrap(True)
            v.addWidget(h)
            v.addSpacing(10)
            return w, v

        def _check(self, key: str, waiting: str, done: str) -> QLabel:
            lb = QLabel(f"○ {waiting}", objectName="wait")
            lb.setProperty("texts", (waiting, done))
            self.checks[key] = lb
            return lb

        # ---- 各頁 ----
        def _page_welcome(self):
            w, v = self._page("把影片的聲音即時翻成中文字幕",
                              "日文、英文都可以。辨識和翻譯都在這台電腦的顯示卡上跑，聲音不會上傳到任何地方，也不用付費。")
            card = QFrame(objectName="card")
            c = QVBoxLayout(card)
            c.setContentsMargins(20, 16, 20, 16)
            for line in ("1. 在 Chrome 裝好擴充功能（下一步）",
                         "2. 打開影片，按擴充功能的「聽譯這個分頁」",
                         "3. 中文字幕會出現在畫面上的浮動視窗"):
                c.addWidget(QLabel(line))
            v.addWidget(card)
            v.addSpacing(12)
            v.addWidget(self._check("loaded", "正在載入辨識與翻譯模型（第一次約 30 秒～1 分鐘）…", "模型已載入"))
            v.addStretch(1)
            return w

        def _page_extension(self):
            w, v = self._page("安裝 Chrome 擴充功能（只要做一次）",
                              "擴充功能負責把影片分頁的聲音交給這個程式。")
            card = QFrame(objectName="card")
            c = QVBoxLayout(card)
            c.setContentsMargins(20, 16, 20, 16)
            row1 = QHBoxLayout()
            row1.addWidget(QLabel("1. 在 Chrome 網址列貼上並開啟："))
            b1 = QPushButton("複製 chrome://extensions")
            b1.clicked.connect(lambda: self._copy("chrome://extensions", b1))
            row1.addWidget(b1)
            row1.addStretch(1)
            c.addLayout(row1)
            c.addWidget(QLabel("2. 打開右上角的「開發人員模式」"))
            row3 = QHBoxLayout()
            row3.addWidget(QLabel("3. 按「載入未封裝項目」，選這個資料夾："))
            b3 = QPushButton("複製資料夾路徑")
            b3.clicked.connect(lambda: self._copy(str(self.extension_dir), b3))
            row3.addWidget(b3)
            row3.addStretch(1)
            c.addLayout(row3)
            path = QLabel(str(self.extension_dir), objectName="hint")
            path.setTextInteractionFlags(Qt.TextSelectableByMouse)
            c.addWidget(path)
            v.addWidget(card)
            v.addSpacing(12)
            v.addWidget(self._check("extension", "等待擴充功能連線…（裝好後會自動打勾）", "擴充功能已連線"))
            v.addStretch(1)
            return w

        def _page_try(self):
            w, v = self._page("放一段影片試試",
                              "打開任何一部日文或英文影片（例如 YouTube），按 Chrome 工具列的擴充功能圖示 →「聽譯這個分頁」。")
            v.addWidget(self._check("capturing", "等待開始聽譯…", "正在聽譯"))
            v.addWidget(self._check("subtitle", "等待第一句字幕…", "字幕出來了！"))
            v.addSpacing(8)
            prev = QFrame(objectName="preview")
            pv = QVBoxLayout(prev)
            pv.setContentsMargins(18, 14, 18, 14)
            self.prev_src = QLabel("（字幕會顯示在這裡，也會出現在畫面上的浮動視窗）")
            self.prev_src.setStyleSheet("color:#B8BCC6;font-size:13px;")
            self.prev_tgt = QLabel("")
            self.prev_tgt.setStyleSheet("color:#FFFFFF;font-size:20px;font-weight:bold;")
            for lb in (self.prev_src, self.prev_tgt):
                lb.setWordWrap(True)
                lb.setAlignment(Qt.AlignHCenter)
                pv.addWidget(lb)
            v.addWidget(prev)
            tip = QLabel("字幕視窗可以拖曳；滑鼠停在上面會變淡；滾輪可以往回看；雙擊開啟完整紀錄。", objectName="hint")
            tip.setWordWrap(True)
            v.addWidget(tip)
            v.addStretch(1)
            return w

        def _page_style(self):
            w, v = self._page("調整字幕", "隨時可以從右下角系統匣的「譯」圖示再調整。")
            card = QFrame(objectName="card")
            c = QVBoxLayout(card)
            c.setContentsMargins(20, 16, 20, 16)
            size = getattr(self.overlay, "font_size", 26)
            self.size_label = QLabel(f"中文字的大小：{size}")
            slider = QSlider(Qt.Horizontal)
            slider.setRange(16, 48)
            slider.setValue(size)
            slider.valueChanged.connect(self._set_size)
            c.addWidget(self.size_label)
            c.addWidget(slider)
            self.cb_source = QCheckBox("同時顯示原文（日文／英文）")
            self.cb_source.setChecked(bool(getattr(self.overlay, "show_source", True)))
            self.cb_source.toggled.connect(lambda on: self.overlay and self.overlay.act_source.setChecked(on))
            self.cb_idle = QCheckBox("沒人說話時自動隱藏字幕")
            self.cb_idle.setChecked(getattr(self.overlay, "idle_hide_sec", 8) > 0)
            self.cb_idle.toggled.connect(lambda on: self.overlay and self.overlay.act_idle.setChecked(on))
            c.addWidget(self.cb_source)
            c.addWidget(self.cb_idle)
            reset = QPushButton("字幕視窗移回畫面下方")
            reset.clicked.connect(lambda: self.overlay and self.overlay.reset_position())
            row = QHBoxLayout()
            row.addWidget(reset)
            row.addStretch(1)
            c.addLayout(row)
            v.addWidget(card)
            v.addStretch(1)
            return w

        # ---- 動作 ----
        def _copy(self, text: str, button) -> None:
            QGuiApplication.clipboard().setText(text)
            button.setText("已複製 ✓")

        def _set_size(self, n: int) -> None:
            self.size_label.setText(f"中文字的大小：{n}")
            if self.overlay is not None:
                self.overlay.set_font_size(n)

        def push(self, ev) -> None:
            """執行緒安全：字幕事件（接在 EventBus 上）。"""
            if getattr(ev, "state", "") == "translated" and not self.got_subtitle:
                self.bridge.subtitle.emit(ev)

        def _on_subtitle(self, ev) -> None:
            self.got_subtitle = True
            self.prev_src.setText(ev.source)
            self.prev_tgt.setText(ev.target)
            self._poll()

        def _poll(self) -> None:
            try:
                st = self.get_status() or {}
            except Exception:
                st = {}
            try:
                ext = bool(self.ext_connected())
            except Exception:
                ext = False
            for key, ok in step_checks(st, ext, self.got_subtitle).items():
                lb = self.checks.get(key)
                if lb is None:
                    continue
                waiting, done = lb.property("texts")
                lb.setText(f"√ {done}" if ok else f"○ {waiting}")
                lb.setObjectName("ok" if ok else "wait")
                lb.style().unpolish(lb)   # objectName 換了，重新套用樣式（打勾變綠色）
                lb.style().polish(lb)

        def _go(self, i: int) -> None:
            i = max(0, min(i, self.pages.count() - 1))
            self.pages.setCurrentIndex(i)
            self.progress.step = i
            self.progress.update()
            self.btn_back.setVisible(i > 0)
            self.btn_next.setText("完成" if i == self.pages.count() - 1 else "繼續 →")
            self._poll()

        def _next(self) -> None:
            if self.pages.currentIndex() == self.pages.count() - 1:
                self._finish()
            else:
                self._go(self.pages.currentIndex() + 1)

        def _finish(self) -> None:
            if self.on_done:
                self.on_done()
            self.close()

        def closeEvent(self, e):
            self._timer.stop()
            super().closeEvent(e)

    return OnboardingWindow


_cls = None


def OnboardingWindow(*args, **kwargs):  # noqa: N802
    global _cls
    if _cls is None:
        _cls = _build_class()
    return _cls(*args, **kwargs)
