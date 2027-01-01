"""畫面翻譯「認遊戲程式」：找出遊戲視窗、直接擷取那個視窗的畫面。

和擷取螢幕上一塊位置比：遊戲被別的視窗蓋住時不會讀到別人的字、視窗移動會跟著走、
選單列（檔案、畫面…）不在擷取範圍裡，也不會截到自己蓋上去的中文。
12-28 使用者的遊戲：框到整個視窗，選單和按鈕混進台詞；視窗被蓋住時還讀到別的程式的字。
座標一律是實體像素。
"""
from __future__ import annotations

import struct
import sys
from dataclasses import dataclass

import numpy as np

Rect = tuple[int, int, int, int]   # (左, 上, 寬, 高)

MIN_W, MIN_H = 320, 200
# 自動找遊戲時跳過的程式（瀏覽器、聊天、系統、開發工具）；使用者仍可在選單裡自己選
NOT_GAMES = {
    "chrome.exe", "msedge.exe", "firefox.exe", "brave.exe", "opera.exe", "vivaldi.exe", "explorer.exe",
    "applicationframehost.exe", "textinputhost.exe", "systemsettings.exe", "searchhost.exe", "taskmgr.exe",
    "shellexperiencehost.exe", "startmenuexperiencehost.exe", "lockapp.exe", "nvidia overlay.exe",
    "discord.exe", "line.exe", "telegram.exe", "slack.exe", "teams.exe", "ms-teams.exe", "claude.exe",
    "code.exe", "windowsterminal.exe", "cmd.exe", "powershell.exe", "pwsh.exe", "conhost.exe", "python.exe",
    "pythonw.exe", "notepad.exe", "steam.exe", "steamwebhelper.exe", "epicgameslauncher.exe", "obs64.exe",
    "spotify.exe", "vlc.exe", "winword.exe", "excel.exe", "powerpnt.exe", "outlook.exe", "photos.exe",
}


@dataclass(frozen=True)
class GameWindow:
    hwnd: int
    title: str
    cls: str
    exe: str      # 小寫檔名，例：game.exe

    @property
    def key(self) -> str:
        """存在設定裡、下次開啟時用來認同一個遊戲（視窗編號每次都不同）。"""
        return f"{self.exe}|{self.cls}"


def _api():
    import ctypes
    from ctypes import wintypes

    # 用自己的一份，不能用共用的 ctypes.windll：下面改了回傳型別，會害 reader.grab 出錯（12-28 實測）
    u, g = ctypes.WinDLL("user32"), ctypes.WinDLL("gdi32")
    v = ctypes.c_void_p
    u.GetDC.restype = v
    u.WindowFromPoint.argtypes, u.WindowFromPoint.restype = [wintypes.POINT], v
    u.GetAncestor.argtypes, u.GetAncestor.restype = [v, ctypes.c_uint], v
    for f in (g.CreateCompatibleDC, g.CreateCompatibleBitmap, g.SelectObject):
        f.restype = v
    return ctypes, wintypes, u, g, v


class _Physical:
    """這段期間用實體像素座標（不受 Windows 顯示比例影響）。"""

    def __enter__(self):
        import ctypes

        try:
            f = ctypes.WinDLL("user32").SetThreadDpiAwarenessContext
            f.restype = ctypes.c_void_p
            self.f, self.old = f, f(ctypes.c_void_p(-4))
        except (AttributeError, OSError):
            self.f = self.old = None

    def __exit__(self, *_):
        import ctypes

        if self.f is not None and self.old:
            self.f(ctypes.c_void_p(self.old))


def _exe_name(pid: int) -> str:
    import ctypes
    import os

    k = ctypes.WinDLL("kernel32")
    k.OpenProcess.restype = ctypes.c_void_p
    h = k.OpenProcess(0x1000, False, pid)   # PROCESS_QUERY_LIMITED_INFORMATION：只查名稱
    if not h:
        return ""
    try:
        buf, n = ctypes.create_unicode_buffer(1024), ctypes.c_ulong(1024)
        ok = k.QueryFullProcessImageNameW(ctypes.c_void_p(h), 0, buf, ctypes.byref(n))
        return os.path.basename(buf.value).lower() if ok else ""
    finally:
        k.CloseHandle(ctypes.c_void_p(h))


def list_windows() -> list[GameWindow]:
    """目前開著的視窗（最上面的在前），不含自己、縮到最小的、看不見的、太小的。"""
    if sys.platform != "win32":
        return []
    import os

    ctypes, wintypes, u, _g, v = _api()
    out: list[GameWindow] = []

    def cb(h, _):
        if not u.IsWindowVisible(v(h)) or u.IsIconic(v(h)):
            return True
        pid = wintypes.DWORD()
        u.GetWindowThreadProcessId(v(h), ctypes.byref(pid))
        if pid.value == os.getpid():
            return True
        cloaked = ctypes.c_int(0)   # 其他虛擬桌面、暫停中的市集程式：看不見但 IsWindowVisible 是真
        try:
            ctypes.windll.dwmapi.DwmGetWindowAttribute(v(h), 14, ctypes.byref(cloaked), 4)
        except OSError:
            pass
        title, cls = ctypes.create_unicode_buffer(256), ctypes.create_unicode_buffer(256)
        u.GetWindowTextW(v(h), title, 256)
        r = wintypes.RECT()
        u.GetClientRect(v(h), ctypes.byref(r))
        if cloaked.value or not title.value.strip() or r.right < MIN_W or r.bottom < MIN_H:
            return True
        u.GetClassNameW(v(h), cls, 256)
        out.append(GameWindow(int(h), title.value.strip(), cls.value, _exe_name(pid.value)))
        return True

    with _Physical():
        u.EnumWindows(ctypes.WINFUNCTYPE(wintypes.BOOL, v, v)(cb), None)
    return out


def pick_game(windows: list[GameWindow], key: str = "") -> GameWindow | None:
    """自動認遊戲：上次讀的那個還開著就用它；否則用最上面、不是瀏覽器或聊天軟體的視窗。"""
    if key:
        for w in windows:
            if w.key == key:
                return w
    return next((w for w in windows if w.exe and w.exe not in NOT_GAMES), None)


def is_open(hwnd: int) -> bool:
    _c, _w, u, _g, v = _api()
    return bool(u.IsWindow(v(hwnd)))


def client_rect(hwnd: int) -> Rect | None:
    """遊戲畫面（不含標題列、選單列）在桌面上的位置；縮到最小或已關閉回傳 None。"""
    ctypes, wintypes, u, _g, v = _api()
    if not u.IsWindow(v(hwnd)) or u.IsIconic(v(hwnd)):
        return None
    with _Physical():
        r, p = wintypes.RECT(), wintypes.POINT(0, 0)
        u.GetClientRect(v(hwnd), ctypes.byref(r))
        u.ClientToScreen(v(hwnd), ctypes.byref(p))
    return (p.x, p.y, r.right, r.bottom) if r.right > 0 and r.bottom > 0 else None


def visible_at(hwnd: int, x: int, y: int) -> bool:
    """畫面上這一點看到的是不是這個遊戲（自己的字幕視窗蓋在上面不算擋住）。"""
    import os

    ctypes, wintypes, u, _g, v = _api()
    with _Physical():
        top = u.WindowFromPoint(wintypes.POINT(x, y))
    if not top:
        return False
    root = u.GetAncestor(v(top), 2) or top
    if root == hwnd:
        return True
    pid = wintypes.DWORD()
    u.GetWindowThreadProcessId(v(root), ctypes.byref(pid))
    return pid.value == os.getpid()


def grab_window(hwnd: int) -> np.ndarray | None:
    """擷取遊戲視窗的畫面（RGB），被別的視窗蓋住也拿得到。縮到最小、已關閉、拿到全黑時回傳 None。"""
    ctypes, _wt, u, g, v = _api()
    rect = client_rect(hwnd)
    if rect is None:
        return None
    w, h = rect[2], rect[3]
    with _Physical():
        sdc = v(u.GetDC(v(hwnd)))
        mdc = v(g.CreateCompatibleDC(sdc))
        bmp = v(g.CreateCompatibleBitmap(sdc, w, h))
        old = v(g.SelectObject(mdc, bmp))
        try:
            # 1＝只要視窗內容（不含標題列、選單列）、2＝用顯示卡畫的內容也要
            ok = u.PrintWindow(v(hwnd), mdc, 1 | 2)
            g.SelectObject(mdc, old)
            hdr = ctypes.create_string_buffer(struct.pack("<IiiHHIIiiII", 40, w, -h, 1, 32, 0, 0, 0, 0, 0, 0), 40)
            buf = (ctypes.c_char * (w * h * 4))()
            g.GetDIBits(mdc, bmp, 0, h, buf, hdr, 0)
        finally:
            g.DeleteObject(bmp)
            g.DeleteDC(mdc)
            u.ReleaseDC(v(hwnd), sdc)
    if not ok:
        return None
    img = np.frombuffer(buf, dtype=np.uint8).reshape(h, w, 4)[..., 2::-1].copy()
    return img if img[::8, ::8].any() else None


class WindowSource:
    """正在讀的遊戲視窗。crop＝只讀視窗裡的一塊（左, 上, 寬, 高，都是 0～1 的比例）；None＝整個視窗。
    遊戲關掉再開（視窗編號會變）時，用程式名稱自動接回去。"""

    def __init__(self, game: GameWindow | None, key: str = "", crop: tuple[float, float, float, float] | None = None):
        self.hwnd = game.hwnd if game else 0
        self.title = game.title if game else ""
        self.key = game.key if game else key
        self.crop = crop
        self.fallback = False      # 拿不到視窗內容（全黑），改擷取螢幕
        self._find_t = 0.0

    @property
    def cropped(self) -> bool:
        return self.crop is not None

    def is_open(self) -> bool:
        return bool(self.hwnd) and is_open(self.hwnd)

    def _reopen(self) -> bool:
        import time

        now = time.monotonic()
        if now - self._find_t < 2.0:
            return False
        self._find_t = now
        game = next((g for g in list_windows() if g.key == self.key), None)
        if game is None:
            return False
        self.hwnd, self.title, self.fallback = game.hwnd, game.title, False
        return True

    def _part(self, w: int, h: int) -> Rect:
        if self.crop is None:
            return (0, 0, w, h)
        x, y, cw, ch = self.crop
        return (int(x * w), int(y * h), max(1, int(cw * w)), max(1, int(ch * h)))

    def rect(self) -> Rect | None:
        """讀的範圍現在在桌面上的位置。"""
        r = client_rect(self.hwnd) if self.hwnd else None
        if r is None:
            return None
        x, y, w, h = self._part(r[2], r[3])
        return (r[0] + x, r[1] + y, w, h)

    def grab(self) -> np.ndarray | None:
        if not self.is_open() and not self._reopen():
            return None
        if not self.fallback:
            img = grab_window(self.hwnd)
            if img is not None:
                x, y, w, h = self._part(img.shape[1], img.shape[0])
                return img[y:y + h, x:x + w]
        r = self.rect()
        if r is None or not visible_at(self.hwnd, r[0] + r[2] // 2, r[1] + r[3] // 2):
            return None
        from .reader import grab

        img = grab(r)
        self.fallback = bool(img[::8, ::8].any())   # 螢幕上看得到、視窗拿不到：之後都用螢幕擷取
        return img if self.fallback else None
