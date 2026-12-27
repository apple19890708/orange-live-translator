"""本機 WebSocket 伺服器（只聽 127.0.0.1）。

伺服器 → 用戶端：
  {"type":"subtitle", id, state, source, target, start, end}     即時字幕事件
  {"type":"status", live, asr_model, translate_model}
  {"type":"video_cues", video_id, cues:[...], done, total}       影片字幕（分批送）
  {"type":"video_error", video_id, reason, message}              reason: live / no_subs / error
  {"type":"translate_result", req, text}

用戶端 → 伺服器：
  {"type":"load_video", video_id, t}
  {"type":"translate", req, text}
  {"type":"set_language", lang}                                   auto / ja / en
  {"type":"set_engine", engine}                                   whisper / anime
  {"type":"capture", on, title}                                    開始／停止送分頁聲音；聽譯中換影片會再送一次新標題
  {"type":"media_time", video_id, t, paused, rate, ad, seek}       聽譯中分頁的影片播放時間（依影片時間快取字幕）
  {"type":"hello", version}                                        擴充功能版本（連上就送；舊版不會送）
  {"type":"set_overlay", mode}                                     桌面字幕視窗：auto（只在聽譯時）／always／hidden
  {"type":"subs_pos", video_id, t}                                 影片播放位置（影片字幕從這裡開始翻，跳進度時送）
  {"type":"clear_video", video_id}                                 刪掉這部影片的翻譯快取（回 video_cleared）
  二進位訊息                                                      分頁聲音：16kHz 單聲道 Int16 PCM
"""
from __future__ import annotations

import asyncio
import json
import threading
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Callable

from websockets.asyncio.server import ServerConnection, serve

from ..events import SubtitleEvent
from ..translate.base import clean_title

ALLOWED_ORIGIN_PREFIXES = ("chrome-extension://", "moz-extension://", "http://127.0.0.1", "http://localhost")

# 擴充功能最低版本。Chrome 不會自動重讀改過的擴充功能檔案，舊版會在影片上再疊一份即時字幕（11-25 使用者回報）。
# 這裡是「最低需求版本」：改了 extension/ 的行為才調高（調成當時 VERSION 的版本號）。
# manifest.json 的 version 跟著專案的 VERSION 走（packaging/bump_version.py），一般發版不用動這裡，免得使用者被要求重新載入。
EXTENSION_VERSION = "0.2.3"


def extension_outdated(version: str | None, required: str = EXTENSION_VERSION) -> bool:
    """沒送版本（舊版）或版本比 required 舊就是 True。"""
    def parse(v: str) -> tuple[int, ...]:
        return tuple(int(x) for x in v.split(".") if x.isdigit())
    if not version:
        return True
    try:
        return parse(version) < parse(required)
    except ValueError:
        return True


def capture_version(msg_version: str | None, own: str | None, others) -> str:
    """開始聽譯的擴充功能版本。聲音是 offscreen 頁面另開的連線送的（不會送 hello），
    所以依序看：capture 訊息自己帶的版本 → 這條連線的 hello → 其他連線（背景頁）回報的最新版本。
    11-26 修正：原本只看這條連線的 hello，新版也被誤判成舊版。"""
    if msg_version:
        return str(msg_version)[:20]
    if own:
        return own

    def key(v: str) -> tuple[int, ...]:
        return tuple(int(x) for x in v.split(".") if x.isdigit())
    return max((v for v in others if v), key=key, default="")


class VideoSwitched(Exception):
    """使用者換了影片（或關了分頁），前一部的字幕翻譯中途停止。"""


class WSServer:
    def __init__(self, host: str, port: int, status: Callable[[], dict],
                 translator=None, model_name: str = "",
                 audio_sink: Callable[[bytes], None] | None = None,
                 on_capture: Callable[[bool, str], None] | None = None,
                 on_language: Callable[[str], None] | None = None,
                 on_shutdown: Callable[[], None] | None = None,
                 on_engine: Callable[[str], None] | None = None,
                 on_media_time: Callable[[dict], None] | None = None,
                 on_outdated: Callable[[str], None] | None = None,
                 on_overlay: Callable[[str], None] | None = None,
                 on_subs_idle: Callable[[bool], None] | None = None):
        self.host, self.port = host, port
        self.status = status
        self.translator = translator
        self.model_name = model_name
        self.audio_sink = audio_sink      # 分頁聲音（二進位 PCM16）
        self.on_capture = on_capture      # 擴充功能開始／停止聽譯分頁
        self.on_language = on_language    # 切換辨識語言 auto / ja / en
        self.on_shutdown = on_shutdown    # OrangeLiveTranslate.exe 要求正常關閉
        self.on_engine = on_engine        # 切換辨識模型 whisper / anime
        self.on_media_time = on_media_time  # 聽譯中分頁的影片播放時間
        self.on_subs_idle = on_subs_idle  # 沒有影片字幕要翻了（True＝剛翻完；False＝沒有字幕、換走或失敗）
        self.subs_active = 0              # 正在翻和排隊中的影片字幕
        self.on_overlay = on_overlay      # 桌面字幕視窗顯示時機 auto / always / hidden
        self.on_outdated = on_outdated    # 開始聽譯的擴充功能是舊版（參數：它回報的版本，舊版是空字串）
        self.ext_versions: dict[ServerConnection, str] = {}
        self.clients: set[ServerConnection] = set()
        self.audio_clients: set[ServerConnection] = set()
        self._capture_title: dict[ServerConnection, str] = {}   # 聽譯中的連線 → 目前的標題（清理過）
        self.loop: asyncio.AbstractEventLoop | None = None
        self._thread: threading.Thread | None = None
        self._ready = threading.Event()
        # 影片字幕翻譯一次一部，避免同時佔用 GPU
        self._pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="subs")
        self._video_jobs: dict[str, asyncio.Future] = {}
        # 每條連線最後要求的影片。換影片後，前一部還沒翻完的字幕就停掉，讓新影片先翻
        # （11-26：3 小時直播 3130 句還在翻，換到別部影片一直等不到字幕）
        self._want_video: dict[ServerConnection, str] = {}
        # 影片字幕從播放位置開始翻：每條連線目前的 (影片, 秒數)，使用者跳進度時更新
        self._video_pos: dict[ServerConnection, tuple[str, float]] = {}

    # ---- 對外 API（任何執行緒都可呼叫） ----
    def start(self) -> None:
        self._thread = threading.Thread(target=self._run, name="ws", daemon=True)
        self._thread.start()
        self._ready.wait(5)

    def publish(self, ev: SubtitleEvent) -> None:
        if ev.state in ("drop", "speaker"):   # speaker：只給字幕視窗和紀錄補標是誰說的
            return
        self.broadcast(ev.to_dict())

    def broadcast(self, msg: dict) -> None:
        if self.loop and self.clients:
            asyncio.run_coroutine_threadsafe(self._broadcast(msg), self.loop)

    # ---- 內部 ----
    def _run(self) -> None:
        self.loop = asyncio.new_event_loop()
        asyncio.set_event_loop(self.loop)
        self.loop.run_until_complete(self._main())

    async def _main(self) -> None:
        async with serve(self._handler, self.host, self.port, max_size=2**22,
                         process_request=self._check_origin):
            print(f"[ws] ws://{self.host}:{self.port}")
            self._ready.set()
            await asyncio.Future()

    def _check_origin(self, connection, request):
        origin = request.headers.get("Origin")
        if request.path == "/shutdown":
            # 只接受本機程式（沒有 Origin 標頭）；網頁不能叫我們關閉
            if origin or not self.on_shutdown:
                return connection.respond(403, "forbidden\n")
            threading.Thread(target=self.on_shutdown, daemon=True).start()
            return connection.respond(200, "bye\n")
        # 沒有 Origin（本機程式）或擴充功能才允許，擋掉一般網頁偷連本機服務
        if origin and not origin.startswith(ALLOWED_ORIGIN_PREFIXES):
            return connection.respond(403, "forbidden origin\n")
        return None

    async def _broadcast(self, msg: dict) -> None:
        data = json.dumps(msg, ensure_ascii=False)

        async def send_one(ws):
            try:
                # 一個卡住的用戶端不能拖住其他人
                await asyncio.wait_for(ws.send(data), 2)
            except Exception:
                self.clients.discard(ws)

        # 送聲音的連線（擴充功能的 offscreen 頁）不需要字幕
        targets = [ws for ws in self.clients if ws not in self.audio_clients]
        if targets:
            await asyncio.gather(*(send_one(ws) for ws in targets))

    async def _send(self, ws: ServerConnection, msg: dict) -> None:
        try:
            await ws.send(json.dumps(msg, ensure_ascii=False))
        except Exception:
            self.clients.discard(ws)

    async def _handler(self, ws: ServerConnection) -> None:
        self.clients.add(ws)
        await self._send(ws, {"type": "status", **self.status()})
        try:
            async for raw in ws:
                if isinstance(raw, bytes):
                    self.audio_clients.add(ws)
                    if self.audio_sink:
                        self.audio_sink(raw)
                    continue
                try:
                    msg = json.loads(raw)
                except json.JSONDecodeError:
                    continue
                t = msg.get("type")
                if t == "load_video":
                    vid = str(msg.get("video_id", ""))
                    self._want_video[ws] = vid
                    self._set_pos(ws, vid, msg.get("t"))
                    asyncio.create_task(self._load_video(ws, vid))
                elif t == "set_overlay":
                    mode = str(msg.get("mode", ""))
                    if self.on_overlay and mode in ("auto", "always", "hidden"):
                        self.on_overlay(mode)
                elif t == "subs_pos":
                    self._set_pos(ws, str(msg.get("video_id", "")), msg.get("t"))
                elif t == "clear_video":
                    asyncio.create_task(self._clear_video(ws, str(msg.get("video_id", ""))))
                elif t == "translate":
                    asyncio.create_task(self._translate(ws, msg))
                elif t == "capture":
                    self.audio_clients.add(ws)
                    on, title = bool(msg.get("on")), str(msg.get("title", ""))
                    if on and self._capture_title.get(ws) == clean_title(title):
                        continue   # 聽譯中只有通知數「(1)」變了，不是換影片
                    self._capture_title.pop(ws, None)
                    if on:
                        self._capture_title[ws] = clean_title(title)
                    if self.on_capture:
                        self.on_capture(on, title[:100])
                    ver = capture_version(msg.get("version"), self.ext_versions.get(ws), self.ext_versions.values())
                    if msg.get("on") and self.on_outdated and extension_outdated(ver):
                        self.on_outdated(ver)
                    await self._broadcast({"type": "status", **self.status()})
                elif t == "hello":
                    self.ext_versions[ws] = str(msg.get("version", ""))[:20]
                elif t == "set_language":
                    lang = str(msg.get("lang", "auto"))
                    if self.on_language and lang in ("auto", "ja", "en"):
                        self.on_language(lang)
                    await self._broadcast({"type": "status", **self.status()})
                elif t == "set_engine":
                    eng = str(msg.get("engine", ""))
                    if self.on_engine and eng in ("whisper", "anime"):
                        self.on_engine(eng)
                elif t == "media_time":
                    if self.on_media_time:
                        self.on_media_time(msg)
                elif t == "ping":
                    await self._send(ws, {"type": "pong"})
        finally:
            self.clients.discard(ws)
            self.ext_versions.pop(ws, None)
            self._capture_title.pop(ws, None)
            self._want_video.pop(ws, None)   # 連線斷了：還在翻的影片字幕也停掉（翻好的部分已存快取）
            self._video_pos.pop(ws, None)
            if ws in self.audio_clients:
                self.audio_clients.discard(ws)
                # 擴充功能的連線斷了（分頁關閉、Chrome 關掉）也算停止聽譯
                if self.on_capture:
                    self.on_capture(False, "")

    async def _translate(self, ws, msg: dict) -> None:
        if not self.translator:
            return
        text = str(msg.get("text", ""))[:500]
        lang = str(msg.get("lang", "ja"))
        out = await self.loop.run_in_executor(None, self.translator.translate, text, (), lang)
        await self._send(ws, {"type": "translate_result", "req": msg.get("req"), "text": out})

    def _set_pos(self, ws, video_id: str, t) -> None:
        try:
            self._video_pos[ws] = (video_id, float(t))
        except (TypeError, ValueError):
            pass

    async def _clear_video(self, ws, video_id: str) -> None:
        """刪掉這部影片的翻譯快取。排在字幕工作的同一條佇列：等還在翻的那批停下來才刪，不會被它又寫回去。"""
        from ..subtitles.youtube import clear_cache

        if len(video_id) != 11:
            return
        if self._want_video.get(ws) == video_id:
            self._want_video[ws] = ""   # 先讓正在翻的停下來
        removed = await self.loop.run_in_executor(self._pool, clear_cache, video_id, self.model_name)
        print(f"[subs] {video_id}：清除翻譯快取（{'已刪除' if removed else '本來就沒有'}）")
        await self._send(ws, {"type": "video_cleared", "video_id": video_id})

    async def _load_video(self, ws, video_id: str) -> None:
        from ..subtitles.limits import Blocked
        from ..subtitles.youtube import IsLive, NoSubtitles, translate_video

        if not self.translator or len(video_id) != 11:
            return
        loop = self.loop

        def stale() -> bool:
            return self._want_video.get(ws) != video_id

        def progress(done: int, total: int, chunk: list[Any]) -> None:
            if stale():
                raise VideoSwitched(video_id)
            asyncio.run_coroutine_threadsafe(self._send(ws, {
                "type": "video_cues", "video_id": video_id, "total": total, "translated": done,
                "done": done >= total, "cues": [c.to_dict() for c in chunk],
            }), loop)

        def position() -> float | None:
            vid, t = self._video_pos.get(ws, ("", 0.0))
            return t if vid == video_id else None

        def check() -> None:   # 等著抓字幕時使用者換了影片：不抓
            if stale():
                raise VideoSwitched(video_id)

        def job():
            if stale():   # 排隊時已經換到別部影片
                return None
            return translate_video(video_id, self.translator, self.model_name, on_progress=progress,
                                   position=position, check=check)

        finished = False
        self.subs_active += 1
        try:
            cues = await loop.run_in_executor(self._pool, job)
            if cues is not None:
                finished = True
                # 全部批次都跑完（少數句子翻失敗也算結束，下次載入會補翻）
                await self._send(ws, {"type": "video_cues", "video_id": video_id, "total": len(cues),
                                      "translated": sum(1 for c in cues if c.done), "done": True, "cues": []})
        except VideoSwitched:
            print(f"[subs] {video_id}：已換到別部影片，停止翻譯字幕")
        except IsLive:
            await self._send(ws, {"type": "video_error", "video_id": video_id, "reason": "live",
                                  "message": "直播中，改用即時聽譯"})
        except NoSubtitles:
            await self._send(ws, {"type": "video_error", "video_id": video_id, "reason": "no_subs",
                                  "message": "沒有日文字幕，改用即時聽譯"})
        except Blocked as e:
            print(f"[subs] {video_id}：{e}")
            await self._send(ws, {"type": "video_error", "video_id": video_id, "reason": "blocked", "message": str(e)})
        except Exception as e:
            print(f"[subs] {video_id} 失敗：{e!r}")
            await self._send(ws, {"type": "video_error", "video_id": video_id, "reason": "error",
                                  "message": str(e)[:200]})
        finally:
            self.subs_active -= 1
            if self.subs_active == 0 and self.on_subs_idle:
                self.on_subs_idle(finished)
