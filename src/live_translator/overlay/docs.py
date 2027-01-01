"""「翻譯文件」視窗：選檔案或直接拖進來，整份翻成台灣繁體中文，譯文另存在原始檔旁邊。

開啟：系統匣「翻譯文件…」，或 `run.bat doc`。
"""
from __future__ import annotations

import os
import threading
from pathlib import Path
from typing import Callable

from PySide6.QtCore import QObject, Qt, Signal
from PySide6.QtWidgets import (QCheckBox, QFileDialog, QHBoxLayout, QLabel, QProgressBar, QPushButton,
                               QVBoxLayout, QWidget)

from ..documents import SUFFIXES, Cancelled, DocumentError, Result, translate_document

HINT = ("把檔案拖進來，或按「選擇檔案…」。支援 txt、srt、csv（日文或英文）。\n"
        "原始檔不會改，譯文會另存在同一個資料夾。")


class _Signals(QObject):
    progress = Signal(int, int)
    finished = Signal(object, str)   # Result 或 None、訊息


class DocumentWindow(QWidget):
    def __init__(self, make: Callable[[dict], object], hold: Callable[[], bool] = lambda: False,
                 on_busy: Callable[[bool], None] = lambda on: None):
        """make(詞彙表)：建立翻譯器；hold：即時字幕正在用時先等；on_busy：開始／結束翻譯時通知。"""
        super().__init__()
        self.make, self.hold, self.on_busy = make, hold, on_busy
        self.queue: list[Path] = []
        self.current: Path | None = None
        self.last: Path | None = None
        self.stop = threading.Event()
        self.thread: threading.Thread | None = None
        self.lines: list[str] = []
        self.setWindowTitle("翻譯文件")
        self.setAcceptDrops(True)
        self.resize(520, 260)
        self.sig = _Signals()
        self.sig.progress.connect(self._progress)
        self.sig.finished.connect(self._finished)

        self.info = QLabel(HINT)
        self.info.setWordWrap(True)
        self.info.setAlignment(Qt.AlignTop | Qt.AlignLeft)
        self.bar = QProgressBar()
        self.bar.setVisible(False)
        self.both = QCheckBox("中日對照（原文和譯文都留）")
        self.btn_pick = QPushButton("選擇檔案…")
        self.btn_pick.clicked.connect(self.pick)
        self.btn_stop = QPushButton("停止")
        self.btn_stop.clicked.connect(self.cancel)
        self.btn_stop.setEnabled(False)
        self.btn_open = QPushButton("打開譯文")
        self.btn_open.clicked.connect(lambda: self.last and os.startfile(self.last))
        self.btn_open.setEnabled(False)
        row = QHBoxLayout()
        for b in (self.btn_pick, self.btn_stop, self.btn_open):
            row.addWidget(b)
        box = QVBoxLayout(self)
        box.addWidget(self.info, 1)
        box.addWidget(self.bar)
        box.addWidget(self.both)
        box.addLayout(row)

    # ---- 選檔案 ----
    def pick(self) -> None:
        pat = " ".join(f"*{s}" for s in SUFFIXES)
        files, _ = QFileDialog.getOpenFileNames(self, "選擇要翻譯的檔案", "", f"文件 ({pat})")   # 要用半形括號：全形的 Qt 認不得，會一個檔案都不顯示
        self.add([Path(f) for f in files])

    def dragEnterEvent(self, e):   # noqa: N802
        if e.mimeData().hasUrls():
            e.acceptProposedAction()

    def dropEvent(self, e):   # noqa: N802
        self.add([Path(u.toLocalFile()) for u in e.mimeData().urls() if u.isLocalFile()])

    def add(self, files: list[Path]) -> None:
        for f in files:
            if f.suffix.lower() in SUFFIXES and f.is_file():
                self.queue.append(f)
            else:
                self._log(f"✗ {f.name}：目前只支援 {'、'.join(SUFFIXES)}")
        if self.current is None:
            self._next()

    # ---- 翻譯 ----
    def _next(self) -> None:
        if not self.queue:
            self.bar.setVisible(False)
            self.btn_stop.setEnabled(False)
            return
        self.current = self.queue.pop(0)
        self.stop.clear()
        self.bar.setRange(0, 0)
        self.bar.setVisible(True)
        self.btn_stop.setEnabled(True)
        self._show()
        self.on_busy(True)
        self.thread = threading.Thread(target=self._work, args=(self.current, self.both.isChecked()), daemon=True)
        self.thread.start()

    def _work(self, path: Path, both: bool) -> None:
        try:
            r = translate_document(path, self.make, bilingual=both, on_progress=self.sig.progress.emit,
                                   cancelled=self.stop.is_set, hold=self.hold)
        except Cancelled:
            self.sig.finished.emit(None, f"■ {path.name}：已停止，再翻同一份會接著翻")
        except (DocumentError, OSError) as e:
            self.sig.finished.emit(None, f"✗ {path.name}：{e}")
        except Exception as e:  # noqa: BLE001  視窗不能因為一份檔案壞掉就卡住
            print(f"[doc] {e!r}")
            self.sig.finished.emit(None, f"✗ {path.name}：翻譯出錯（{type(e).__name__}）")
        else:
            bad = f"，{r.failed} 段翻不出來、保留原樣" if r.failed else ""
            self.sig.finished.emit(r, f"✓ {r.path.parent.name}\\{r.path.name}（{r.total} 段，{r.seconds:.0f} 秒{bad}）")

    def _progress(self, done: int, total: int) -> None:
        self.bar.setRange(0, max(1, total))
        self.bar.setValue(done)

    def _finished(self, result: Result | None, message: str) -> None:
        self.current = None
        if result is not None:
            self.last = result.path
            self.btn_open.setEnabled(True)
        self._log(message)
        if not self.queue:
            self.on_busy(False)
        self._next()

    def cancel(self) -> None:
        self.queue.clear()
        self.stop.set()

    # ---- 顯示 ----
    def _log(self, text: str) -> None:
        self.lines = [*self.lines, text][-6:]
        self._show()

    def _show(self) -> None:
        now = []
        if self.current is not None:
            wait = "（聽譯或畫面翻譯中，先等它用完）" if self.hold() else ""
            now = [f"翻譯中：{self.current.name}{wait}"]
        self.info.setText("\n".join([*self.lines, *now]) or HINT)


def run_documents(config: str | None = None) -> None:
    """`python -m live_translator doc`：單獨開啟翻譯文件。"""
    import sys

    from PySide6.QtWidgets import QApplication

    from ..config import load_config
    from ..documents import make_translator

    cfg = load_config(config)
    app = QApplication.instance() or QApplication(sys.argv)
    w = DocumentWindow(lambda g: make_translator(cfg, g))
    w.show()
    app.exec()
