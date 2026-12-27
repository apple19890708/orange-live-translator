"""直播紀錄檢視器：看以前每一場的雙語字幕，點一句就從那裡播放錄音（參考知了 Cicada 的會議紀錄頁，11-30）。

資料都在 logs/：live-時間.srt（譯文、原文）、同名 .pcm（16kHz 單聲道 16 位元，只留最近幾場）、
同名 .meta.json（聽譯的分頁標題與開始秒數）。字幕時間就是錄音裡的秒數。

開啟：系統匣「直播紀錄…」，或 `run.bat records`。
注意：用「整台電腦的聲音」聽譯時，這裡播放的錄音也會被聽進去；用 Chrome 分頁聽譯不受影響。
"""
from __future__ import annotations

import bisect
import json
import re
import threading
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

from ..events import speaker_color, speaker_mark, speaker_tag
from ..refine import Line, read_live_srt
from ..subtitles.formats import _ts

SR = 16000
BYTES_PER_SEC = SR * 2
# 淺色背景用的說話者顏色（和字幕視窗同一個順序，顏色較深才看得清楚）
SPEAKER_INK = ("#8A6100", "#0B6BA8", "#B3246B", "#2C7A1E", "#6B3FB0", "#A84A00", "#0B7566", "#55585F")
MODES = {"both": "雙語", "source": "原文", "target": "譯文"}

_TITLE_NOISE = re.compile(r"^\(\d+\)\s*|\s*-\s*YouTube\s*$")


def clean_title(title: str) -> str:
    """分頁標題去掉「(4) 」通知數與「 - YouTube」。"""
    return _TITLE_NOISE.sub("", title or "").strip()


@dataclass
class Session:
    srt: Path
    pcm: Path | None
    started: datetime | None
    count: int
    duration: float
    titles: list[tuple[float, str]] = field(default_factory=list)   # (開始秒數, 標題)

    @property
    def label(self) -> str:
        when = f"{self.started:%m-%d %H:%M}" if self.started else self.srt.stem
        mins = max(1, round(self.duration / 60)) if self.count else 0
        head = clean_title(self.titles[0][1]) if self.titles else ""
        second = "・".join(x for x in ("" if self.pcm else "無錄音", head) if x)
        return f"{when}　{mins} 分・{self.count} 句" + (f"\n{second}" if second else "")


def read_titles(path: Path) -> list[tuple[float, str]]:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return sorted((float(d.get("t", 0)), str(d.get("title", ""))) for d in data if d.get("title"))
    except (OSError, ValueError, TypeError, AttributeError):
        return []


def title_at(titles: list[tuple[float, str]], t: float) -> str:
    """t 秒時正在聽譯的分頁標題。"""
    i = bisect.bisect_right([x for x, _ in titles], t) - 1
    return clean_title(titles[i][1]) if i >= 0 else ""


def list_sessions(logdir: Path) -> list[Session]:
    """logs/ 裡每一場聽譯（新的在前）。精聽產生的 .refined.srt 不算一場。"""
    out = []
    for srt in sorted(Path(logdir).glob("live-*.srt"), reverse=True):
        if srt.stem.endswith(".refined"):
            continue
        try:
            lines = read_live_srt(srt)
        except (OSError, UnicodeDecodeError):
            continue
        try:
            started = datetime.strptime(srt.stem[5:], "%Y%m%d-%H%M%S")
        except ValueError:
            started = None
        pcm = srt.with_suffix(".pcm")
        out.append(Session(srt, pcm if pcm.exists() else None, started, len(lines),
                           max((ln.end for ln in lines), default=0.0),
                           read_titles(srt.with_suffix(".meta.json"))))
    return out


def export_text(lines: list[Line], mode: str = "both", fmt: str = "srt") -> str:
    """匯出：fmt＝srt（字幕檔）或 txt（逐句文字，附時間）；mode＝both／source／target。"""
    def body(ln: Line) -> str:
        if mode == "source":
            return ln.source
        if mode == "target":
            return ln.target or ln.source
        return f"{ln.target}\n{ln.source}" if ln.target and ln.target != ln.source else (ln.target or ln.source)

    if fmt == "srt":
        return "\n".join(f"{i}\n{_ts(ln.start)} --> {_ts(ln.end)}\n{speaker_tag(ln.speaker)}{body(ln)}\n"
                         for i, ln in enumerate(lines, 1))
    return "\n\n".join(f"[{fmt_clock(ln.start)}] {speaker_tag(ln.speaker)}{body(ln)}" for ln in lines) + "\n"


def fmt_clock(t: float) -> str:
    t = int(t)
    return f"{t // 3600:d}:{t // 60 % 60:02d}:{t % 60:02d}" if t >= 3600 else f"{t // 60:02d}:{t % 60:02d}"


def line_at(lines: list[Line], t: float) -> int:
    """t 秒時正在播放的句子（在兩句之間時算前一句）；還沒到第一句回傳 -1。"""
    return bisect.bisect_right([ln.start for ln in lines], t) - 1


class Player:
    """播放 .pcm 錄音（16kHz 單聲道 16 位元）；position 是目前播到錄音的第幾秒。"""

    def __init__(self):
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self.position = 0.0
        self.playing = False

    def play(self, pcm: Path, start: float) -> None:
        self.stop()
        self._stop.clear()
        self.position = max(0.0, start)
        self.playing = True
        self._thread = threading.Thread(target=self._run, args=(Path(pcm), self.position), daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2)
        self._thread = None
        self.playing = False

    def _run(self, pcm: Path, start: float) -> None:
        import pyaudiowpatch as pyaudio

        pa = pyaudio.PyAudio()
        stream = None
        try:
            stream = pa.open(format=pyaudio.paInt16, channels=1, rate=SR, output=True)
            with pcm.open("rb") as f:
                f.seek(int(start * SR) * 2)
                while not self._stop.is_set():
                    chunk = f.read(BYTES_PER_SEC // 10)
                    if not chunk:
                        break
                    stream.write(chunk)
                    self.position += len(chunk) / BYTES_PER_SEC
        except Exception as e:  # 沒有喇叭、裝置被占用：不要讓整個程式掛掉
            print(f"[紀錄] 無法播放錄音：{e}")
        finally:
            if stream is not None:
                stream.stop_stream()
                stream.close()
            pa.terminate()
            self.playing = False


# ---------------------------------------------------------------- 介面
_CSS = """
QWidget#root { background:#F3F4F6; }
QListWidget { background:#FFFFFF; border:none; color:#15171C; font-family:'Microsoft JhengHei UI'; }
QListWidget#sessions { background:#F3F4F6; font-size:13px; }
QListWidget#sessions::item { padding:8px 10px; border-radius:6px; }
QListWidget#sessions::item:selected { background:#FFFFFF; color:#15171C; }
QListWidget#lines::item:selected { background:#FDEDE7; }
QPushButton { background:transparent; border:none; color:#5A5F6B; padding:5px 12px;
              font-family:'Microsoft JhengHei UI'; font-size:13px; border-radius:6px; }
QPushButton:checked { background:#FFFFFF; color:#15171C; font-weight:bold; }
QPushButton:hover { color:#15171C; }
QLabel#title { color:#15171C; font-size:20px; font-weight:bold; font-family:'Microsoft JhengHei UI'; }
QLabel#hint { color:#6B7080; font-size:12px; font-family:'Microsoft JhengHei UI'; }
"""


def _build_window_class():
    from PySide6.QtCore import QSettings, QSize, Qt, QTimer
    from PySide6.QtGui import QColor, QFont, QTextDocument
    from PySide6.QtWidgets import (QButtonGroup, QFileDialog, QHBoxLayout, QLabel, QListView, QListWidget,
                                   QListWidgetItem, QMenu, QPushButton, QSplitter, QStyle,
                                   QStyledItemDelegate, QVBoxLayout, QWidget)

    HTML = Qt.UserRole + 1

    class LineDelegate(QStyledItemDelegate):
        """每一列是一小段 HTML（時間、原文、譯文），依清單寬度換行；目前播放的句子用淡橘底。"""

        def __init__(self, view):
            super().__init__(view)
            self.view = view
            self._cache: dict[tuple[int, int], QTextDocument] = {}

        def clear(self):
            self._cache.clear()

        def _doc(self, index) -> QTextDocument:
            width = max(200, self.view.viewport().width() - 16)
            key = (index.row(), width)
            doc = self._cache.get(key)
            if doc is None:
                doc = QTextDocument()
                doc.setDocumentMargin(6)
                doc.setDefaultFont(QFont("Microsoft JhengHei UI"))
                doc.setHtml(index.data(HTML) or "")
                doc.setTextWidth(width)
                if len(self._cache) > 5000:
                    self._cache.clear()
                self._cache[key] = doc
            return doc

        def sizeHint(self, option, index):
            doc = self._doc(index)
            return QSize(int(doc.textWidth()), int(doc.size().height()) + 4)

        def paint(self, painter, option, index):
            painter.save()
            if option.state & QStyle.State_Selected:
                painter.fillRect(option.rect, QColor("#FDEDE7"))
                painter.fillRect(option.rect.adjusted(0, 0, 3 - option.rect.width(), 0), QColor("#E8552B"))
            painter.translate(option.rect.topLeft())
            self._doc(index).drawContents(painter)
            painter.restore()

    class RecordsWindow(QWidget):
        def __init__(self, logdir: Path | None = None):
            super().__init__(None, Qt.Window)
            from ..config import ROOT

            self.logdir = Path(logdir) if logdir else ROOT / "logs"
            self.setObjectName("root")
            self.setWindowTitle("直播紀錄 - Orange Live Translate")
            self.setStyleSheet(_CSS)
            self.resize(1000, 720)
            self.settings = QSettings("live-translator", "records")
            self.mode = str(self.settings.value("mode", "both"))
            if self.mode not in MODES:
                self.mode = "both"
            self.player = Player()
            self.sessions: list[Session] = []
            self.lines: list[Line] = []
            self.rows: list[int] = []      # 每一句在清單裡的列號（中間夾著影片標題列）
            self.current: Session | None = None
            self._playing_idx = -1

            self.session_list = QListWidget(objectName="sessions")
            self.session_list.currentRowChanged.connect(self._open_session)
            self.line_list = QListWidget(objectName="lines")
            self.line_list.setResizeMode(QListView.Adjust)      # 視窗變寬變窄時重新排版
            self.line_list.setVerticalScrollMode(QListView.ScrollPerPixel)
            self.delegate = LineDelegate(self.line_list)
            self.line_list.setItemDelegate(self.delegate)
            self.line_list.itemClicked.connect(self._play_item)

            self.title = QLabel("", objectName="title")
            self.hint = QLabel("", objectName="hint")
            self.mode_group = QButtonGroup(self)
            bar = QHBoxLayout()
            bar.setSpacing(2)
            for key, label in MODES.items():
                b = QPushButton(label, checkable=True)
                b.setChecked(key == self.mode)
                b.clicked.connect(lambda _=False, k=key: self._set_mode(k))
                self.mode_group.addButton(b)
                bar.addWidget(b)
            bar.addStretch(1)
            self.btn_stop = QPushButton("■ 停止播放")
            self.btn_stop.clicked.connect(self._stop)
            self.btn_stop.setVisible(False)
            btn_export = QPushButton("匯出")
            menu = QMenu(self)
            for text, mode, fmt in (("雙語字幕（.srt）", "both", "srt"), ("中文字幕（.srt）", "target", "srt"),
                                    ("原文字幕（.srt）", "source", "srt"), ("目前顯示的文字（.txt）", None, "txt")):
                menu.addAction(text, lambda m=mode, f=fmt: self._export(m or self.mode, f))
            btn_export.setMenu(menu)
            # 精聽：直播看完後用錄音整段重聽一次，字更準（取代「直播中背景重聽」：不和即時辨識搶顯示卡，E60／E103）
            self.btn_refined = QPushButton("精聽版", checkable=True)
            self.btn_refined.toggled.connect(lambda _on: self._load_lines())
            self.btn_refine = QPushButton("精聽這一場")
            self.btn_refine.clicked.connect(self._run_refine)
            self._proc = None
            btn_refresh = QPushButton("重新整理")
            btn_refresh.clicked.connect(self.refresh)
            for b in (self.btn_stop, self.btn_refined, self.btn_refine, btn_export, btn_refresh):
                bar.addWidget(b)

            right = QWidget()
            rl = QVBoxLayout(right)
            rl.setContentsMargins(24, 18, 24, 12)
            rl.addWidget(self.title)
            rl.addWidget(self.hint)
            rl.addLayout(bar)
            rl.addWidget(self.line_list, 1)
            split = QSplitter()
            split.addWidget(self.session_list)
            split.addWidget(right)
            self.session_list.setMinimumWidth(230)
            self.session_list.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
            self.session_list.setTextElideMode(Qt.ElideRight)
            split.setStretchFactor(0, 0)
            split.setStretchFactor(1, 1)
            split.setSizes([260, 740])
            lay = QVBoxLayout(self)
            lay.setContentsMargins(0, 0, 0, 0)
            lay.addWidget(split)

            self._timer = QTimer(self)
            self._timer.timeout.connect(self._follow)
            self._timer.start(200)
            geo = self.settings.value("geometry")
            if geo is not None:
                self.restoreGeometry(geo)
            self.refresh()

        # ---- 資料 ----
        def refresh(self) -> None:
            keep = self.current.srt if self.current else None
            self.sessions = list_sessions(self.logdir)
            self.session_list.blockSignals(True)
            self.session_list.clear()
            for s in self.sessions:
                self.session_list.addItem(s.label)
            self.session_list.blockSignals(False)
            idx = next((i for i, s in enumerate(self.sessions) if s.srt == keep), 0)
            if self.sessions:
                self.session_list.setCurrentRow(idx)
                self._open_session(idx)
            else:
                self.title.setText("還沒有紀錄")
                self.hint.setText("開始聽譯後，每一場的字幕會存在 logs 資料夾")

        def _open_session(self, row: int) -> None:
            if not 0 <= row < len(self.sessions):
                return
            self._stop()
            self.current = s = self.sessions[row]
            refined = s.srt.with_suffix(".refined.srt")
            self.btn_refined.blockSignals(True)
            self.btn_refined.setVisible(refined.exists())
            self.btn_refined.setChecked(refined.exists())     # 有精聽版就先看精聽版
            self.btn_refined.blockSignals(False)
            self.btn_refine.setVisible(s.pcm is not None and not refined.exists() and self._proc is None)
            self._load_lines(render=False)
            when = f"{s.started:%Y年%m月%d日 %H:%M}" if s.started else s.srt.stem
            self.title.setText(title_at(s.titles, 0) or (clean_title(s.titles[0][1]) if s.titles else when))
            audio = "點一句從那裡播放錄音" if s.pcm else "這場沒有錄音（只保留最近幾場），可以看字幕、匯出"
            self.hint.setText(f"{when}・{fmt_clock(s.duration)}・{s.count} 句　{audio}")
            self._render()

        def _load_lines(self, render: bool = True) -> None:
            s = self.current
            if s is None:
                return
            refined = s.srt.with_suffix(".refined.srt")
            use = self.btn_refined.isChecked() and refined.exists()
            self.lines = read_live_srt(refined if use else s.srt)
            if render:
                self._render()

        def _run_refine(self) -> None:
            """另開一個程序跑 `refine`（會載入另一份 Whisper，約需錄音長度的幾分之一時間）。"""
            import os
            import sys

            from PySide6.QtCore import QProcess, QProcessEnvironment

            from ..config import ROOT

            s = self.current
            if s is None or s.pcm is None or self._proc is not None:
                return
            proc = QProcess(self)
            env = QProcessEnvironment.systemEnvironment()
            env.insert("PYTHONPATH", str(ROOT / "src"))
            env.insert("PYTHONIOENCODING", "utf-8")
            proc.setProcessEnvironment(env)
            proc.setWorkingDirectory(str(ROOT))
            exe = sys.executable.replace("pythonw.exe", "python.exe") if os.name == "nt" else sys.executable
            proc.setProgram(exe)
            proc.setArguments(["-m", "live_translator", "refine", str(s.pcm)])
            proc.finished.connect(lambda code, _st, srt=s.srt: self._refine_done(code, srt))
            self._proc = proc
            self.btn_refine.setEnabled(False)
            self.btn_refine.setText("精聽中…")
            self.hint.setText("精聽中：用錄音整段重聽一次，需要幾分鐘、會用到顯示卡（正在聽譯時會互相拖慢，建議看完再做）")
            proc.start()

        def _refine_done(self, code: int, srt: Path) -> None:
            self._proc = None
            self.btn_refine.setEnabled(True)
            self.btn_refine.setText("精聽這一場")
            ok = code == 0 and srt.with_suffix(".refined.srt").exists()
            self.refresh()
            self.hint.setText("精聽完成，已切換到精聽版（按「精聽版」可切回即時字幕）" if ok
                              else "精聽失敗，可以在終端機執行 run.bat refine 查看原因")

        def _set_mode(self, mode: str) -> None:
            self.mode = mode
            self.settings.setValue("mode", mode)
            self._render()

        def _render(self) -> None:
            from html import escape

            self.line_list.clear()
            self.delegate.clear()
            self.rows = []
            titles = self.current.titles if self.current else []
            last_title = None
            for ln in self.lines:
                t = title_at(titles, ln.start)
                if len(titles) > 1 and t and t != last_title:
                    head = QListWidgetItem()
                    head.setFlags(Qt.NoItemFlags)
                    head.setData(HTML, f"<div style='color:#E8552B;font-size:13px;font-weight:bold;"
                                       f"padding-top:8px'>▍{escape(t)}</div>")
                    self.line_list.addItem(head)
                last_title = t
                src = f"<span style='color:#6B7080;font-size:13px'>{escape(ln.source)}</span>"
                tgt = f"<span style='color:#15171C;font-size:16px;font-weight:bold'>{escape(ln.target)}</span>"
                body = {"source": f"<span style='color:#15171C;font-size:15px'>{escape(ln.source)}</span>",
                        "target": tgt or src}.get(self.mode, f"{src}<br>{tgt}" if ln.target else src)
                if ln.speaker:
                    body = (f"<span style='color:{speaker_color(ln.speaker, SPEAKER_INK)};font-size:15px;font-weight:bold'>"
                            f"{speaker_mark(ln.speaker)}</span>{body}")
                item = QListWidgetItem()
                item.setData(Qt.UserRole, len(self.rows))
                item.setData(HTML, f"<table cellspacing='0'><tr><td style='color:#6B7080;font-size:12px;"
                                   f"padding-right:14px'>{fmt_clock(ln.start)}</td><td>{body}</td></tr></table>")
                self.line_list.addItem(item)
                self.rows.append(self.line_list.row(item))
            self._playing_idx = -1

        # ---- 播放 ----
        def _play_item(self, item) -> None:
            idx = item.data(Qt.UserRole)
            if idx is None or self.current is None:
                return
            if self.current.pcm is None:
                self.hint.setText("這場沒有錄音（只保留最近幾場的錄音）")
                return
            self.player.play(self.current.pcm, max(0.0, self.lines[idx].start - 0.3))
            self.btn_stop.setVisible(True)

        def _stop(self) -> None:
            self.player.stop()
            self.btn_stop.setVisible(False)

        def _follow(self) -> None:
            """播放中：反白正在播的那一句，並捲到看得見的地方。"""
            if not self.player.playing:
                if self.btn_stop.isVisible():
                    self.btn_stop.setVisible(False)
                return
            idx = line_at(self.lines, self.player.position)
            if idx != self._playing_idx and 0 <= idx < len(self.rows):
                self._playing_idx = idx
                item = self.line_list.item(self.rows[idx])
                self.line_list.setCurrentItem(item)
                self.line_list.scrollToItem(item)

        # ---- 匯出 ----
        def _export(self, mode: str, fmt: str) -> None:
            if not self.lines or self.current is None:
                return
            default = str(Path.home() / "Documents" / f"{self.current.srt.stem}.{'zh' if mode == 'target' else mode}.{fmt}")
            path, _ = QFileDialog.getSaveFileName(self, "匯出", default,
                                                  "字幕檔 (*.srt)" if fmt == "srt" else "文字檔 (*.txt)")
            if path:
                Path(path).write_text(export_text(self.lines, mode, fmt), encoding="utf-8")
                self.hint.setText(f"已匯出：{path}")

        def closeEvent(self, e):
            self._stop()   # 精聽在另一個程序跑，關掉視窗也會繼續做完
            self.settings.setValue("geometry", self.saveGeometry())
            super().closeEvent(e)

    return RecordsWindow


_cls = None


def RecordsWindow(logdir: Path | None = None):  # noqa: N802 - 對外看起來像類別
    """延後載入 PySide6（命令列工具 import 這個模組時不需要 Qt）。"""
    global _cls
    if _cls is None:
        _cls = _build_window_class()
    return _cls(logdir)


def run_records() -> None:
    """`python -m live_translator records`：單獨開啟直播紀錄。"""
    import sys

    from PySide6.QtWidgets import QApplication

    app = QApplication.instance() or QApplication(sys.argv)
    w = RecordsWindow()
    w.show()
    app.exec()
