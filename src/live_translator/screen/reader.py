"""畫面文字翻譯的主迴圈：定時截圖 → 等字停下來 → 讀字 → 判斷是不是新的一句 → 交給翻譯。

截圖用 Windows GDI（BitBlt），座標是實體像素（不受顯示比例影響）。
字幕視窗要先設成「錄影、截圖時不拍到」，否則可能讀到自己的中文字幕。
"""
from __future__ import annotations

import difflib
import re
import threading
import time
from typing import Callable

import numpy as np

KANA = re.compile(r"[ぁ-んァ-ヺ]")
WORD = re.compile(r"[A-Za-z]{2}")
KEEP = re.compile(r"[ぁ-んァ-ヺ一-鿿々A-Za-z0-9ａ-ｚＡ-Ｚ０-９]")

Rect = tuple[int, int, int, int]   # (左, 上, 寬, 高)，實體像素、整個桌面的座標


# ---------- 截圖 ----------

def grab(rect: Rect) -> np.ndarray:
    """擷取螢幕上一塊區域，回傳 RGB 陣列。"""
    import ctypes
    from ctypes import wintypes

    x, y, w, h = rect
    user32, gdi32 = ctypes.windll.user32, ctypes.windll.gdi32
    try:   # 沒有 Qt 時（命令列）也要用實體像素
        old = user32.SetThreadDpiAwarenessContext(ctypes.c_void_p(-4))
    except (AttributeError, OSError):
        old = None
    sdc = user32.GetDC(0)
    mdc = gdi32.CreateCompatibleDC(sdc)
    bmp = gdi32.CreateCompatibleBitmap(sdc, w, h)
    try:
        gdi32.SelectObject(mdc, bmp)
        gdi32.BitBlt(mdc, 0, 0, w, h, sdc, x, y, 0x00CC0020)   # SRCCOPY

        class BITMAPINFOHEADER(ctypes.Structure):
            _fields_ = [("biSize", wintypes.DWORD), ("biWidth", wintypes.LONG), ("biHeight", wintypes.LONG),
                        ("biPlanes", wintypes.WORD), ("biBitCount", wintypes.WORD),
                        ("biCompression", wintypes.DWORD), ("biSizeImage", wintypes.DWORD),
                        ("biXPelsPerMeter", wintypes.LONG), ("biYPelsPerMeter", wintypes.LONG),
                        ("biClrUsed", wintypes.DWORD), ("biClrImportant", wintypes.DWORD)]

        bi = BITMAPINFOHEADER()
        bi.biSize = ctypes.sizeof(BITMAPINFOHEADER)
        bi.biWidth, bi.biHeight, bi.biPlanes, bi.biBitCount = w, -h, 1, 32
        buf = (ctypes.c_char * (w * h * 4))()
        gdi32.GetDIBits(mdc, bmp, 0, h, buf, ctypes.byref(bi), 0)
        img = np.frombuffer(buf, dtype=np.uint8).reshape(h, w, 4)
        return img[..., 2::-1].copy()   # BGRA → RGB
    finally:
        gdi32.DeleteObject(bmp)
        gdi32.DeleteDC(mdc)
        user32.ReleaseDC(0, sdc)
        if old is not None:
            user32.SetThreadDpiAwarenessContext(ctypes.c_void_p(old))


def window_title_at(x: int, y: int) -> str:
    """畫面上這一點是哪個視窗（記錄是哪款遊戲用）。"""
    import ctypes

    user32 = ctypes.windll.user32

    class POINT(ctypes.Structure):
        _fields_ = [("x", ctypes.c_long), ("y", ctypes.c_long)]

    try:
        hwnd = user32.WindowFromPoint(POINT(x, y))
        hwnd = user32.GetAncestor(hwnd, 2) or hwnd   # GA_ROOT
        buf = ctypes.create_unicode_buffer(256)
        user32.GetWindowTextW(hwnd, buf, 256)
        return buf.value
    except (AttributeError, OSError):
        return ""


def thumb(img: np.ndarray, width: int = 320) -> np.ndarray:
    """縮小成灰階小圖（區塊平均，細的筆畫也不會漏掉），只用來判斷畫面有沒有變。"""
    h, w = img.shape[:2]
    s = max(1, w // width)
    h2, w2 = h // s, w // s
    g = img[:h2 * s, :w2 * s].astype(np.float32)
    g = g.reshape(h2, s, w2, s, -1) if g.ndim == 3 else g.reshape(h2, s, w2, s, 1)
    return g.mean(axis=(1, 3, 4))


# ---------- 等字停下來 ----------

class ChangeGate:
    """判斷「畫面變了，而且停下來了」才讀字。

    - 遊戲的字多半是一個字一個字打出來：還在變就等，連續 settle 秒沒變才讀。
    - 背景一直在動（動畫、影片）永遠停不下來：最多等 max_wait 秒就硬讀一次。
      只有一小塊在變（字在打）時等比較久（typing_wait），長句才不會先翻半句（11-30 實測：
      每秒 30 字的長句要打 2.6 秒，只等 1.5 秒會先翻半句再換）。
    - 停下來的畫面和上次讀過的一樣（例：閃一下又回來）就不讀。
    """

    def __init__(self, settle: float = 0.35, max_wait: float = 1.5, typing_wait: float = 6.0,
                 level: float = 12.0, frac: float = 0.001, big: float = 0.15):
        self.settle, self.max_wait, self.typing_wait = settle, max_wait, typing_wait
        self.level, self.frac, self.big = level, frac, big
        self.prev: np.ndarray | None = None
        self.last_read: np.ndarray | None = None
        self.changed_at = 0.0
        self.first_change = 0.0
        self.pending = False
        self.big_change = False

    def changed(self, a: np.ndarray | None, b: np.ndarray) -> float:
        """變了多少（明顯變了的格子佔幾成）。用平均差會漏掉：對話框很大、只多打了幾個字時平均幾乎不變（11-30 實測）。"""
        if a is None or a.shape != b.shape:
            return 1.0
        n = int(np.count_nonzero(np.abs(a - b) > self.level))
        return n / b.size if n >= max(3, self.frac * b.size) else 0.0

    def differs(self, a: np.ndarray | None, b: np.ndarray) -> bool:
        return self.changed(a, b) > 0

    def feed(self, small: np.ndarray, now: float) -> bool:
        first = self.prev is None
        amount = self.changed(self.prev, small)
        self.prev = small
        moving = amount > 0
        if moving:
            if not self.pending:
                self.first_change = now
                self.big_change = False
            self.pending = True
            self.changed_at = now
            # 第一張圖不算「大範圍在動」（只是剛開始）
            self.big_change = self.big_change or (amount >= self.big and not first)
            limit = self.max_wait if self.big_change else self.typing_wait
            if now - self.first_change < limit:
                return False
        elif not self.pending or now - self.changed_at < self.settle:
            return False
        self.pending = moving   # 硬讀之後如果還在動，繼續等下一次
        if moving:
            self.first_change = now
        if not moving and not self.differs(self.last_read, small):
            return False
        self.last_read = small
        return True

    def reset(self) -> None:
        self.prev = self.last_read = None
        self.pending = False


# ---------- 是不是新的一句 ----------

def text_key(text: str) -> str:
    return "".join(KEEP.findall(text))


def load_error_message(e: Exception) -> str:
    """讀字模型載入失敗時給使用者看的話。安裝時沒選「畫面翻譯」最常見，要說清楚怎麼補裝。"""
    if isinstance(e, ImportError):
        return "畫面翻譯還沒安裝：請再執行一次「安裝.bat」，問到「畫面翻譯」時輸入 Y"
    return f"畫面翻譯無法啟動：{e}"


class TextTracker:
    """讀出來的字和上一句比：
    - 幾乎一樣（OCR 偶爾差一兩個字）→ 不重翻
    - 上一句是這一句的開頭（字還沒打完就先讀到了）→ 換成完整的這一句
    - 日文沒有假名、英文沒有兩個連續字母（多半是讀到圖案、數字，或自己的中文字幕）→ 不翻
    """

    def __init__(self, same: float = 0.85, min_chars: int = 2, extend_s: float = 6.0):
        self.same, self.min_chars, self.extend_s = same, min_chars, extend_s
        self.last = ""
        self.last_t = -1e9

    def update(self, text: str, now: float, lang: str = "ja") -> str | None:
        """回傳 "new"（新的一句）、"extend"（上一句的完整版）或 None（不用翻）。"""
        key = text_key(text)
        if len(key) < self.min_chars or not (WORD if lang == "en" else KANA).search(key):
            return None
        if self.last and difflib.SequenceMatcher(None, key, self.last).ratio() >= self.same:
            return None
        kind = "new"
        if self.last and len(key) > len(self.last) and now - self.last_t < self.extend_s:
            head = key[:len(self.last)]
            if difflib.SequenceMatcher(None, head, self.last).ratio() >= self.same:
                kind = "extend"
        self.last, self.last_t = key, now
        return kind

    def reset(self) -> None:
        self.last = ""
        self.last_t = -1e9


# ---------- 主迴圈 ----------

class ScreenReader:
    """在背景執行緒定時截圖、讀字。on_text(text, kind, lang) 在讀到新的一句時呼叫。"""

    def __init__(self, rect: Rect, on_text: Callable[[str, str, str], None], cfg: dict | None = None,
                 on_status: Callable[[str], None] = lambda s: None,
                 grab_fn: Callable[[Rect], np.ndarray] = grab, ocr_factory=None):
        cfg = cfg or {}
        self.rect = rect
        self.on_text, self.on_status, self.grab_fn = on_text, on_status, grab_fn
        self.interval = float(cfg.get("interval", 0.25))
        self.min_conf = float(cfg.get("min_conf", 0.6))
        self.ratio = float(cfg.get("split_ratio", 4.0))
        self.threads = int(cfg.get("ocr_threads", 4))
        self.lang = str(cfg.get("language", "ja"))
        self._want_lang: str | None = None   # 系統匣換了語言：在讀字的執行緒裡套用（不和正在讀的字搶）
        self.gate = ChangeGate(float(cfg.get("settle", 0.35)), float(cfg.get("max_wait", 1.5)),
                               float(cfg.get("typing_wait", 6.0)))
        self.tracker = TextTracker()
        self._ocr_factory = ocr_factory
        self.ocr = None
        self._stop = threading.Event()
        self.paused = threading.Event()   # 系統匣「暫停」
        self._thread: threading.Thread | None = None
        self.last_read_s = 0.0   # 最近一次讀字花的時間（顯示在狀態、量測用）

    def set_lang(self, lang: str) -> None:
        self._want_lang = lang

    def set_rect(self, rect: Rect) -> None:
        self.rect = rect
        self.gate.reset()
        self.tracker.reset()

    def start(self) -> None:
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, name="screen-ocr", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread and self._thread is not threading.current_thread():
            self._thread.join(timeout=5)

    @property
    def running(self) -> bool:
        return bool(self._thread and self._thread.is_alive() and not self._stop.is_set())

    def load(self) -> None:
        if self.ocr is None:
            if self._ocr_factory is None:
                from functools import partial

                from .ocr import ScreenOcr

                self._ocr_factory = partial(ScreenOcr, threads=self.threads, lang=self.lang,
                                            notify=self.on_status)
            self.ocr = self._ocr_factory()

    def step(self, now: float) -> None:
        """截一次圖；畫面停下來了就讀字。"""
        lang, self._want_lang = self._want_lang, None
        if lang and lang != self.lang:
            self.lang = lang
            if hasattr(self.ocr, "set_lang"):
                self.ocr.set_lang(lang)
            self.gate.reset()      # 畫面上現在這句用新的語言重讀一次
            self.tracker.reset()
        img = self.grab_fn(self.rect)
        if not self.gate.feed(thumb(img), now):
            return
        t0 = time.monotonic()
        text, conf, _, lang = self.ocr.read(img, self.ratio)
        self.last_read_s = time.monotonic() - t0
        if not text or conf < self.min_conf:
            return
        kind = self.tracker.update(text, now, lang)
        if kind:
            self.on_text(text, kind, lang)

    def _run(self) -> None:
        try:
            self.on_status("載入畫面文字辨識…")
            t0 = time.monotonic()
            self.load()
            print(f"[screen] 讀字模型載入 {time.monotonic() - t0:.1f}s")
            self.on_status("")
        except Exception as e:  # noqa: BLE001  套件沒裝、下載失敗：告訴使用者，不要當掉
            import traceback

            traceback.print_exc()
            self.on_status(load_error_message(e))
            return
        while not self._stop.is_set():
            t = time.monotonic()
            if self.paused.is_set():
                self.gate.reset()
                self._stop.wait(self.interval)
                continue
            try:
                self.step(t)
            except Exception as e:  # noqa: BLE001  一次截圖失敗（例：螢幕鎖定）不中斷
                print(f"[screen] {e!r}")
                self._stop.wait(1.0)
            self._stop.wait(max(0.0, self.interval - (time.monotonic() - t)))
        if self.ocr is not None and hasattr(self.ocr, "close"):
            self.ocr.close()
            self.ocr = None
