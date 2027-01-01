"""畫面文字翻譯的主迴圈：定時截圖 → 等字停下來 → 讀字 → 判斷是不是新的一句 → 交給翻譯。

截圖用 Windows GDI（BitBlt），座標是實體像素（不受顯示比例影響）。
字幕視窗要先設成「錄影、截圖時不拍到」，否則可能讀到自己的中文字幕。
"""
from __future__ import annotations

import difflib
import re
import threading
import time
from dataclasses import dataclass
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


# ---------- 從整個遊戲視窗裡找出台詞 ----------

Box = tuple[int, int, int, int]   # (x0, y0, x1, y1)，擷取到的畫面裡的像素


def patch_changed(a: np.ndarray, b: np.ndarray, level: int = 40) -> float:
    """同一個位置的兩張小圖，明顯不同的像素佔幾成（大小不同＝1）。"""
    if a.shape != b.shape or not a.size:
        return 1.0
    d = np.abs(a.astype(np.int16) - b.astype(np.int16))
    return float(((d.max(axis=2) if d.ndim == 3 else d) > level).mean())


def crop_box(img: np.ndarray, b: Box) -> np.ndarray:
    return img[b[1]:b[3], b[0]:b[2]]


def near(a: Box, b: Box) -> bool:
    """是不是同一個位置的同一行（找文字的位置每次可能差幾個像素）。"""
    tol = 0.3 * max(a[3] - a[1], b[3] - b[1])
    return all(abs(x - y) <= tol for x, y in zip(a, b))


def dialog_lines(lines: list[Box], height: int, prefer_low: bool = True) -> list[Box]:
    """從畫面上所有的字裡挑出台詞：台詞的字最大；選單、按鈕的字小很多，標題圖案的字又大得多。
    遊戲的對話框幾乎都在下半部，下半部有字就不看上半部（背景裡的招牌）。"""
    cand = [b for b in lines if b[3] - b[1] <= 0.16 * height or not prefer_low]
    if prefer_low:
        cand = [b for b in cand if (b[1] + b[3]) / 2 > 0.5 * height] or cand
    if not cand:
        return []
    big = max(b[3] - b[1] for b in cand)
    # 只留一段：離得遠的按鈕（12-28 取名字的畫面：說明和右下角的按鈕被當成同一段，蓋住一大塊）不算
    groups = paragraphs([b for b in cand if b[3] - b[1] >= 0.62 * big])
    return max(groups, key=lambda g: sum(b[2] - b[0] for b in g))


def paragraphs(lines: list[Box]) -> list[list[Box]]:
    """上下相鄰（空隙不到 1.2 行）、左右有重疊，或同一行上靠得近的，算同一段。"""
    def close(a: Box, b: Box) -> bool:
        h = max(a[3] - a[1], b[3] - b[1])
        gap_x, gap_y = max(a[0], b[0]) - min(a[2], b[2]), max(a[1], b[1]) - min(a[3], b[3])
        return gap_y <= 1.2 * h and gap_x <= (1.5 * h if gap_y < 0 else 0)

    groups: list[list[Box]] = []
    for b in lines:
        hit = [g for g in groups if any(close(b, o) for o in g)]
        groups = [g for g in groups if g not in hit] + [[o for g in hit for o in g] + [b]]
    return [sorted(g, key=lines.index) for g in groups]


def page_groups(lines: list[Box], height: int) -> list[list[Box]]:
    """畫面上每一段和台詞差不多大的字（12-28 使用者：畫面上各個段落的日文都要翻）。
    標題圖案（大很多）、小按鈕（小很多）、只有兩三個字寬的按鈕（例：「戻る」）不算。"""
    body = dialog_lines(lines, height)
    if not body:
        return []
    size = float(np.median([b[3] - b[1] for b in body]))
    same = [b for b in lines if 0.7 * size <= b[3] - b[1] <= 1.5 * size]
    return [g for g in paragraphs(same) if max(b[2] - b[0] for b in g) >= 4 * size]


def overlaps(a: Box, b: Box) -> bool:
    return a[0] < b[2] and b[0] < a[2] and a[1] < b[3] and b[1] < a[3]


class LineMemory:
    """記住讀過的行：沒變的行不用重讀（讀字很慢）；台詞一直換、它卻不動的行就是按鈕或標題。"""

    def __init__(self, keep: int = 60, static_after: int = 2):
        self.keep, self.static_after = keep, static_after
        self.reads: list[tuple[Box, np.ndarray, tuple[str, float]]] = []
        self.prev: list[tuple[Box, np.ndarray]] = []
        self.seen: list[list] = []   # [位置, 小圖, 連續幾句台詞都沒變]

    @staticmethod
    def _same(img: np.ndarray, box: Box, old_box: Box, patch: np.ndarray) -> bool:
        return near(box, old_box) and patch_changed(crop_box(img, old_box), patch) < 0.003

    def lookup(self, img: np.ndarray, box: Box) -> tuple[str, float] | None:
        return next((r for b, p, r in reversed(self.reads) if self._same(img, box, b, p)), None)

    def store(self, img: np.ndarray, box: Box, read: tuple[str, float]) -> None:
        self.reads.append((box, crop_box(img, box).copy(), read))
        del self.reads[:-self.keep]

    def is_static(self, img: np.ndarray, box: Box) -> bool:
        return any(n >= self.static_after and self._same(img, box, b, p) for b, p, n in self.seen)

    def new_sentence(self, img: np.ndarray, lines: list[Box]) -> None:
        """換了一句台詞：哪些行和上一句時一模一樣。"""
        still = [any(self._same(img, b, pb, pp) for pb, pp in self.prev) for b in lines]
        if self.prev and not all(still):   # 全部一樣＝畫面沒變，只是讀字結果跳動，不算
            for b, same in zip(lines, still):
                hit = next((s for s in self.seen if self._same(img, b, s[0], s[1])), None)
                if hit is not None and same:
                    hit[2] += 1
                elif same:
                    self.seen.append([b, crop_box(img, b).copy(), 1])
            del self.seen[:-40]
        self.prev = [(b, crop_box(img, b).copy()) for b in lines]

    def reset(self) -> None:
        self.reads.clear()
        self.prev.clear()
        self.seen.clear()


@dataclass
class Layout:
    """這一句台詞在遊戲畫面上的位置，用來把中文蓋上去。"""
    box: Box                       # 全部台詞行的範圍（擷取到的畫面裡的像素）
    line_h: int                    # 一行字的高度
    color: tuple[int, int, int]    # 台詞周圍背景的代表色
    size: tuple[int, int]          # 擷取到的畫面（寬, 高）
    many: bool = False             # 畫面上有好幾段（對話紀錄、選項、框選的範圍），每一段各自蓋
    image: np.ndarray | None = None   # 讀到這一句時的畫面（蓋中文時拿那一條的背景來模糊）


def layout_of(img: np.ndarray, lines: list[Box]) -> Layout:
    h, w = img.shape[:2]
    box = (min(b[0] for b in lines), min(b[1] for b in lines), max(b[2] for b in lines), max(b[3] for b in lines))
    color = np.median(crop_box(img, box).reshape(-1, 3), axis=0)
    return Layout(box, int(np.median([b[3] - b[1] for b in lines])), tuple(int(c) for c in color), (w, h), image=img)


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
                 grab_fn: Callable[[Rect], np.ndarray] = grab, ocr_factory=None, source=None,
                 on_cover: Callable[[str, Layout | None], None] = lambda what, layout: None):
        """source：遊戲視窗（target.WindowSource），有給就讀整個視窗、自動找台詞；沒給就讀螢幕上的 rect。
        on_cover("gone"／"again", 位置)：台詞換掉或消失了（把蓋上去的中文收起來）／同一句又出現了。"""
        cfg = cfg or {}
        self.rect = rect
        self.source = source
        self.on_cover = on_cover
        self.scan_every = float(cfg.get("scan_every", 1.5))
        self.memory = LineMemory()
        self._forget_window()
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
        self.rect, self._want_source = rect, (None,)

    def set_source(self, source) -> None:
        """換一個遊戲視窗（在讀字的執行緒裡套用）。"""
        self._want_source = (source,)

    def _forget_window(self) -> None:
        self.layout: Layout | None = None
        self._want_source: tuple | None = None
        self._zone: Box | None = None                 # 台詞出現的範圍：只盯這裡，角色眨眼不用重讀
        self._shown: list[tuple[Box, np.ndarray]] = []  # 目前這句台詞的每一行（看它有沒有被換掉）
        self._blocks: list[tuple[str, Layout, list[tuple[Box, np.ndarray]]]] = []   # 畫面上有好幾段時的每一段
        self._size: tuple[int, int] | None = None
        self._scan_t = -1e9
        self._scan_img: np.ndarray | None = None
        self._lost = False
        self.memory.reset()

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

    @property
    def waiting(self) -> bool:
        """遊戲沒開，正在等它開啟。"""
        return self._lost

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
            self.memory.reset()
        want, self._want_source = self._want_source, None
        if want is not None:
            self.source = want[0]
            self._forget_window()
            if hasattr(self.ocr, "forget_colors"):
                self.ocr.forget_colors()
            self.gate.reset()
            self.tracker.reset()
        if self.source is not None:
            self._step_window(now)
            return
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

    def _gone(self) -> None:
        if self._shown or self._blocks:
            self._shown, self._blocks = [], []
            self.on_cover("gone", None)

    def _step_window(self, now: float) -> None:
        """讀整個遊戲視窗：找出台詞那幾行、只重讀有變的行。"""
        img = self.source.grab()
        if img is None:            # 遊戲關了、縮到最小、被擋住又不能直接擷取
            self._gone()
            if not self._lost and not self.source.is_open():
                self._lost = True
                self.on_status("等遊戲開啟…")
            return
        if self._lost:
            self._lost = False
            self.on_status("")
        h, w = img.shape[:2]
        if self._size != (w, h):   # 視窗大小變了：位置全部重找
            self._gone()
            self._size, self._zone, self._scan_img = (w, h), None, None
            self.memory.reset()
            self.gate.reset()
        if self.source.cropped:
            self._step_blocks(img, now)
            return
        self._drop_changed(img)
        # 台詞被換掉、消失了：先把中文收起來，才不會蓋住正在打出來的下一句
        if self._shown and max(patch_changed(crop_box(img, b), p) for b, p in self._shown) > 0.08:
            self._gone()
        z = self._zone or (0, 0, w, h)
        fire = self.gate.feed(thumb(crop_box(img, z)), now)
        if not fire and self._zone is not None and now - self._scan_t >= self.scan_every:
            # 台詞換了地方（例：從下方對話框變成畫面中間）：偶爾看一次整個畫面
            small = thumb(img)
            if self.gate.differs(self._scan_img, small):
                self._scan_t, self._scan_img = now, small
                scan = self.ocr.find_lines(img)
                found = self._dialog(img, scan)
                if found and not any(z[1] <= (b[1] + b[3]) / 2 <= z[3] for b in found) or self._page(img, scan):
                    self._zone, z, fire = None, (0, 0, w, h), True
        if not fire:
            return
        t0 = time.monotonic()
        every = self.ocr.find_lines(img)
        page = self._page(img, every)
        if page and self._step_page(img, page):
            self.last_read_s = time.monotonic() - t0
            return
        if self._blocks:           # 離開紀錄頁、選項選完了
            self._gone()
        if self._zone is not None:
            every = self._find(img, z[1], z[3])
        lines = self._dialog(img, every)
        if lines and self._zone is None:
            # 從整個畫面找到的位置比較粗：在台詞那一條橫幅裡重找一次，之後每次的位置才會一致
            # （12-28：同一句前後兩次範圍不同，被當成兩句，第二次還漏掉句首的「『９」）
            _x0, top, _x1, bottom = self._zone_of(layout_of(img, lines), w, h)
            every = self._find(img, top, bottom)
            lines = self._dialog(img, every)
        reads = [self.memory.lookup(img, b) for b in lines]
        todo = [b for b, r in zip(lines, reads) if r is None]
        lang = self.lang
        if todo:
            fresh, lang = self.ocr.read_lines(img, todo, self.ratio)
            for b, r in zip(todo, fresh):
                self.memory.store(img, b, r)
            it = iter(fresh)
            reads = [r if r is not None else next(it) for r in reads]
        self.last_read_s = time.monotonic() - t0
        good = [(b, t) for b, (t, c) in zip(lines, reads) if t and c >= self.min_conf]
        if not good:
            self._gone()
            self._zone = None      # 這裡沒有台詞了：下次從整個畫面找
            return
        text = (" " if lang == "en" else "").join(t for _b, t in good)
        lines = [b for b, _t in good]
        kind = self.tracker.update(text, now, lang)
        if kind is None and difflib.SequenceMatcher(
                None, text_key(text), self.tracker.last).ratio() < self.tracker.same:
            return                 # 不是要翻的字（沒有假名、太短）
        if kind == "new":
            self.memory.new_sentence(img, every)
        self.layout = layout_of(img, lines)
        self._grow_zone(w, h)
        again = not self._shown
        self._shown = [(b, crop_box(img, b).copy()) for b in lines]
        if kind:
            self.on_text(text, kind, lang)
        elif again:
            self.on_cover("again", self.layout)

    def _drop_changed(self, img: np.ndarray) -> None:
        """哪一段被換掉、捲走了，就只收那一段的中文。"""
        for block in list(self._blocks):
            if max(patch_changed(crop_box(img, b), p) for b, p in block[2]) > 0.08:
                self._blocks.remove(block)
                self.on_cover("gone", block[1])

    def _step_blocks(self, img: np.ndarray, now: float) -> None:
        """使用者框選的範圍：裡面每一段都翻、各自蓋上（12-28：對話紀錄頁有三段，以前只翻一段）。"""
        self._drop_changed(img)
        if not self.gate.feed(thumb(img), now):
            return
        lines = self.ocr.find_lines(img)
        big = max((b[3] - b[1] for b in lines), default=0)
        t0 = time.monotonic()
        for g in paragraphs([b for b in lines if b[3] - b[1] >= 0.4 * big]):
            self._show_block(img, g)
        self.last_read_s = time.monotonic() - t0

    def _covered(self, box: Box) -> bool:
        """這一段已經蓋好中文、而且沒有變長。"""
        area = (box[2] - box[0]) * (box[3] - box[1])
        return any((min(box[2], b[2]) - max(box[0], b[0])) * (min(box[3], b[3]) - max(box[1], b[1])) >= 0.9 * area
                   for b in (x[1].box for x in self._blocks) if overlaps(b, box))

    def _read_group(self, img: np.ndarray, g: list[Box]) -> tuple[str, list[Box], str]:
        """讀一段（沒變的行用記住的結果）。回傳（文字, 讀得到的行, 語言）；不是要翻的字時文字是空的。"""
        reads = {b: self.memory.lookup(img, b) for b in g}
        todo = [b for b in g if reads[b] is None]
        lang = self.lang
        if todo:
            fresh, lang = self.ocr.read_lines(img, todo, self.ratio, talk=False)
            for b, r in zip(todo, fresh):
                self.memory.store(img, b, r)
                reads[b] = r
        g = [b for b in g if reads[b][0] and reads[b][1] >= self.min_conf]
        text = (" " if lang == "en" else "").join(reads[b][0] for b in g)
        key = text_key(text)
        if len(key) < 2 or not (WORD if lang == "en" else KANA).search(key):
            return "", [], lang
        return text, g, lang

    def _show_block(self, img: np.ndarray, g: list[Box]) -> None:
        """讀一段、馬上送去翻（不等其他段讀完）。"""
        text, g, lang = self._read_group(img, g)
        if not text:
            return
        key, layout = text_key(text), layout_of(img, g)
        layout.many = True
        old = [b for b in self._blocks if overlaps(b[1].box, layout.box)]
        if any(difflib.SequenceMatcher(None, key, b[0]).ratio() >= self.tracker.same for b in old):
            return                 # 這一段已經蓋好了
        for b in old:
            self._blocks.remove(b)
            self.on_cover("gone", b[1])
        self._blocks.append((key, layout, [(b, crop_box(img, b).copy()) for b in g]))
        self.layout = layout
        self.on_text(text, "new", lang)

    def _page(self, img: np.ndarray, every: list[Box]) -> list[list[Box]]:
        """整個畫面上有好幾段字（對話紀錄、選項、說明頁）時的每一段；只有一段台詞時是空的。"""
        groups = page_groups([b for b in every if not self.memory.is_static(img, b)], img.shape[0])
        return groups if len(groups) >= 2 else []

    def _step_page(self, img: np.ndarray, groups: list[list[Box]]) -> bool:
        """每一段各自翻、各自蓋。真的有字的不到兩段就回傳 False（照一般台詞處理）。"""
        h = img.shape[0]
        fresh = []
        for g in groups:
            box = layout_of(img, g).box
            if self._covered(box):
                continue
            # 整個畫面找到的位置比較粗，在這一段的橫幅裡重找一次
            lh = int(np.median([b[3] - b[1] for b in g]))
            near_by = (box[0] - 2 * lh, box[1] - lh // 3, box[2] + 2 * lh, box[3] + lh // 3)
            fine = [b for b in self._find(img, max(0, box[1] - lh), min(h, box[3] + lh))
                    if overlaps(b, near_by) and 0.6 * lh <= b[3] - b[1] <= 1.6 * lh]
            fresh.append(fine or g)
        if not self._blocks:
            # 先確定真的有兩段字：背景的招牌、花紋偶爾會被當成字
            n = 0
            for g in fresh:
                n += bool(self._read_group(img, g)[0])
                if n == 2:
                    break
            if n < 2:
                return False
        if self._shown:            # 原本那一句台詞的中文先收起來，回去時再蓋
            self._shown = []
            self.on_cover("gone", None)
        self._zone = None          # 有好幾段：盯著整個畫面
        self.tracker.last_t = -1e9
        for g in fresh:
            self._show_block(img, g)
        return True

    def _dialog(self, img: np.ndarray, lines: list[Box]) -> list[Box]:
        return dialog_lines([b for b in lines if not self.memory.is_static(img, b)], img.shape[0])

    def _find(self, img: np.ndarray, top: int, bottom: int) -> list[Box]:
        """在一條橫幅（左右到底）裡找字的位置。"""
        return [(x0, y0 + top, x1, y1 + top) for x0, y0, x1, y1 in self.ocr.find_lines(img[top:bottom])]

    @staticmethod
    def _zone_of(layout: Layout, w: int, h: int) -> Box:
        """台詞附近留寬一點：下一句可能更長、多幾行。"""
        x0, y0, x1, y1 = layout.box
        lh = layout.line_h
        side = max(0, min(x0, w - x1) - 2 * lh)
        return side, max(0, int(y0 - 1.5 * lh)), w - side, min(h, int(y1 + 2.5 * lh))

    def _grow_zone(self, w: int, h: int) -> None:
        zone = self._zone_of(self.layout, w, h)
        old = self._zone
        if old is not None and old[1] < zone[3] and zone[1] < old[3]:
            zone = (min(old[0], zone[0]), min(old[1], zone[1]), max(old[2], zone[2]), max(old[3], zone[3]))
            zone = zone if zone[3] - zone[1] <= 0.6 * h else old
        if zone != old:
            self._zone = zone
            self.gate.reset()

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
                self._gone()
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
