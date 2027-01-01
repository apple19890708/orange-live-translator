"""即時聽譯主程式：擷取聲音 → 辨識 → 翻譯 → 浮動視窗／WebSocket／SRT。"""
from __future__ import annotations

import signal
import threading
import time

from .config import apply_corrections, glossary_hotwords, load_config, load_corrections, load_glossary
from .events import EventBus, SubtitleEvent
from .idle import LoadingEngine as _LoadingEngine
from .idle import ModelSleeper


def apply_listen_lang(translator, lang: str, load: bool = True) -> None:
    """使用者手動選聽譯語言時才換翻譯模型（不自動判斷，12-07 使用者要求）：
    英文＝只留英文模型（Sakura 立刻移出，省約 4.3GB）；日文＝只留日文模型並先載入；
    自動＝和以前一樣以日文為主，英文模型用到才載入、用完 5 分鐘退出（E131）。
    load=False＝模型目前是關閉的（沒在用），只記住選擇、先不載入。"""
    try:
        if lang == "en":
            translator.keep_only("en")
            return
        if lang == "ja":
            translator.keep_only("ja")
        else:
            translator.set_main("ja")
        if load:
            translator.warmup()
    except Exception as e:  # noqa: BLE001  換模型失敗不影響字幕，下一句會自動載入
        print(f"[translate] 切換翻譯模型失敗：{e!r}")


def open_recording(keep: int, same_name_as=None, keep_flagged: int = 200):
    """把這次聽到的聲音存成 logs/live-時間.pcm（16kHz 單聲道 16 位元），只留最近 keep 個。
    檔名和字幕紀錄 .srt 相同，字幕時間就是音檔裡的秒數，方便回放比對聽錯的地方。
    舊錄音刪掉前，使用者標記「這句怪怪的」的段落先剪到 logs/flagged/（最多 keep_flagged 段）。"""
    from datetime import datetime

    from .config import ROOT
    from .flags import save_flagged_clips

    d = ROOT / "logs"
    d.mkdir(exist_ok=True)
    old = sorted(d.glob("live-*.pcm"))
    for p in old[: max(0, len(old) - keep + 1)]:
        try:
            save_flagged_clips(p, d / "flagged", keep_flagged)
        except (OSError, ValueError, KeyError) as e:
            print(f"[log] 剪下標記段落失敗：{e}")
        for f in (p, p.with_suffix(".meta.json")):
            try:
                f.unlink()
            except OSError:
                pass
    path = (same_name_as.with_suffix(".pcm") if same_name_as
            else d / f"live-{datetime.now():%Y%m%d-%H%M%S}.pcm")
    print(f"[log] 錄音：{path}")
    return open(path, "ab", buffering=0)


def append_meta(recorder, title: str) -> None:
    """把聽譯的分頁標題寫進錄音旁的 live-*.meta.json（只存本機），夜間分析用來分辨是哪位主播。
    t 是開始聽譯時錄音的秒數，和 .srt 的時間軸一致。"""
    import json
    from datetime import datetime
    from pathlib import Path

    if recorder is None or not title:
        return
    try:
        path = Path(recorder.name).with_suffix(".meta.json")
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            data = []
        data.append({"t": round(recorder.tell() / 32000, 1),
                     "time": datetime.now().isoformat(timespec="seconds"), "title": title})
        path.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
    except (OSError, ValueError, AttributeError):
        pass


def run_live(config_path: str | None = None, file: str | None = None, no_overlay: bool = False,
             speed: float = 1.0, source_kind: str | None = None) -> None:
    cfg = load_config(config_path)
    from .user_state import load_state

    if load_state().get("asr_engine"):
        cfg["asr"]["engine"] = load_state()["asr_engine"]
    no_overlay = no_overlay or not cfg.overlay.get("enabled", True)
    glossary = load_glossary(cfg.translate.get("glossary"), cfg.translate.get("auto_glossary"))
    corrections = load_corrections(cfg.translate.get("glossary"), cfg.translate.get("auto_glossary"))
    bus = EventBus()

    # 會一直變大的檔案（字幕紀錄、影片字幕快取、Ollama 紀錄檔）超過上限就清，見 housekeeping.py
    from .housekeeping import startup_cleanup

    try:
        startup_cleanup(cfg)
    except Exception as e:  # noqa: BLE001  清理失敗不影響啟動
        print(f"[清理] 失敗：{e!r}")

    # ---- 翻譯 ----
    from .translate import build_partial_translator, build_translator
    from .translate.worker import TranslationWorker

    translator = build_translator(cfg.translate, glossary)
    models = dict(cfg.translate.get("models") or {})
    short = lambda m: m.split("/")[-1].split(":")[0] if "/" in m else m  # noqa: E731
    model_label = " / ".join([f"{k}:{short(v)}" for k, v in models.items()] + [f"其他:{short(cfg.translate['model'])}"])         if models else cfg.translate["model"]
    worker = TranslationWorker(translator, bus.publish, int(cfg.translate.get("context_sentences", 4)),
                               memory_size=int(cfg.translate.get("memory_size", 0)),
                               partial_translate_s=float(cfg.translate.get("partial_translate_s", 0) or 0),
                               partial_min_chars=int(cfg.translate.get("partial_min_chars", 8)),
                               partial_translator=build_partial_translator(cfg.translate, glossary))

    # 記下用到的 Ollama 模型：OrangeLiveTranslate.exe 強制結束程式後，靠這份清單把模型移出顯示記憶體
    import json

    from .config import ROOT

    models_file = ROOT / "logs" / "models.json"
    models_file.parent.mkdir(exist_ok=True)
    models_file.write_text(json.dumps({
        "base_url": cfg.translate.get("base_url") or "http://127.0.0.1:11434",
        "models": (translator.all_models() + ([worker.partial_translator.model] if worker.partial_translator else []))
        if (cfg.translate.get("provider") or "ollama") == "ollama" else [],
    }), encoding="utf-8")

    def deliver(ev: SubtitleEvent) -> None:
        bus.publish(ev)
        if ev.state == "final":
            worker.submit(ev)
        elif ev.state == "partial":
            worker.submit_partial(ev)   # 長句先翻暫定譯文（translate.partial_translate_s）
        elif ev.state == "retract":
            worker.retract(ev)

    # 辨識結果依句號重新斷句（一段多句拆開、結尾碎片接到下一句）
    from .segmenter import Segmenter

    segmenter = Segmenter(deliver, enabled=bool(cfg.asr.get("resegment", True)),
                          split=bool(cfg.asr.get("resegment_split", True)))

    replay = None  # 依影片時間快取字幕（只有分頁聽譯才有影片時間，下面建立聲音來源後才決定）

    def route(ev: SubtitleEvent) -> None:
        if ev.state == "revise":
            # 延遲修正（asr.revise_after_s）只給量測工具用，沒有接到字幕、翻譯、紀錄（E113 未採用）
            return
        if replay is not None and ev.state in ("partial", "final") and not replay.allow(ev):
            # 這段影片已經翻過（往回拉時間軸重看）：不重翻，改由快取字幕顯示
            if ev.state == "final":
                segmenter.feed(SubtitleEvent(ev.id, "drop", ""))
            return
        if corrections and ev.state in ("partial", "final") and ev.source:
            ev.source = apply_corrections(ev.source, corrections)
        segmenter.feed(ev)

    # ---- 聲音來源 ----
    source_kind = "file" if file else (source_kind or cfg.audio.get("source", "tab"))
    tab_source = None
    if file:
        from .audio.file_source import FileSource

        source = FileSource(file, speed=speed)
    elif source_kind == "tab":
        from .audio.tab_source import TabAudioSource

        source = tab_source = TabAudioSource()
    else:
        from .audio.capture import LoopbackCapture

        source = LoopbackCapture(cfg.audio.get("device", ""))

    replay_cfg = cfg.get("replay") or {}
    if tab_source is not None and replay_cfg.get("enabled", True):
        from .replay import MediaReplay

        replay = MediaReplay(min_cover=float(replay_cfg.get("min_cover", 0.5)))
        bus.subscribe(replay.on_event)

    def on_media_time(msg: dict) -> None:
        if replay is None:
            return
        try:
            replay.anchor(tab_source.received_s, str(msg.get("video_id") or "")[:20], float(msg.get("t") or 0),
                          paused=bool(msg.get("paused")), rate=float(msg.get("rate") or 1.0),
                          ad=bool(msg.get("ad")), seek=bool(msg.get("seek")))
        except (TypeError, ValueError):
            pass

    def replay_tick(stream_t: float) -> None:
        """辨識執行緒每處理一段聲音呼叫一次：播到已翻過的句子就送出當時的字幕。"""
        r = recognizer_holder.get("r")
        for cue in replay.due(stream_t):
            eid = r.alloc_id()
            eid = eid * 100 if segmenter.enabled else eid  # 和重新斷句後的 id 同一套順序
            replay.mark_replayed(eid)
            bus.publish(SubtitleEvent(eid, "translated", cue.source, cue.target,
                                      stream_t, stream_t + (cue.mend - cue.mstart), cue.lang))

    state = {"live": False, "capturing": False, "tab_title": "",
             "language": cfg.asr.get("language", "auto"), "save_gpu": False, "speakers": False}
    # 上次打開了「省顯示卡模式」：在開始連線、載入模型之前就換好，平常的大模型才不會先被載入
    if not no_overlay and translator.can_save_gpu():
        from .user_state import load_state as _load_state

        state["save_gpu"] = bool(_load_state().get("save_gpu"))
        if state["save_gpu"]:
            translator.set_save_gpu(True)
    notify_holder: dict = {"fn": lambda s: None}

    def status() -> dict:
        from .asr.streamer import ENGINES

        eng = cfg.asr.get("engine", "whisper")
        return {"live": state["live"], "asr_model": cfg.asr["model"] if eng == "whisper" else ENGINES.get(eng, eng),
                "translate_model": model_label, "source": source_kind,
                "capturing": state["capturing"], "tab_title": state["tab_title"],
                "language": state["language"],
                "overlay": getattr(overlay_holder.get("win"), "visibility", None)}

    def on_capture(on: bool, title: str) -> None:
        state["capturing"], state["tab_title"] = on, (title if on else "")
        print(f"[audio] {'開始聽譯分頁：' + title if on else '停止聽譯分頁'}")
        translator.set_topic(title if on else "")  # 直播標題當翻譯背景（translate.title_context，B2）
        r = recognizer_holder.get("r")
        if title_hw.get("obj") is not None and r is not None:
            title_hw["obj"].apply(r.engine, title if on else "")  # E105：換標題就換成員名字提示詞
        if on:
            append_meta(getattr(recognizer_holder.get("r"), "recorder", None), title)
            if speakers_holder.get("s") is not None and title != speakers_holder.get("title"):
                speakers_holder["s"].reset()   # 換一場：重新認人
            speakers_holder["title"] = title
        if sleeper is not None:
            if not on:
                sleeper.sleep(sleeper.grace)
            elif screen_state["reader"] is not None and sleeper.asleep:   # 畫面翻譯中不需要辨識：停止畫面翻譯時才載入
                screen_state["asr_unloaded"] = True
        if state["live"]:
            notify_holder["fn"]("" if on else "等待在 Chrome 擴充功能按「聽譯這個分頁」")
        if on and sleeper is not None and screen_state["reader"] is None:
            sleeper.wake()   # 模型關著就重新載入（會顯示「重新載入模型…」）
        win = overlay_holder.get("win")
        if win is not None and state["live"]:
            win.set_listening(on or screen_state["reader"] is not None)   # 「只在聽譯時顯示」：沒在聽譯就收起字幕視窗

    def on_outdated(version: str) -> None:
        print(f"[ext] 擴充功能是舊版（{version or '未回報版本'}），影片上會多一份字幕")
        notify_holder["fn"]("Chrome 擴充功能是舊版：到 chrome://extensions 按 Orange Live Translate 的「重新載入」")

    overlay_holder: dict = {}

    title_hw: dict = {}

    def make_engine(kind: str):
        from .asr.streamer import build_engine

        engine = build_engine({**cfg.asr, "engine": kind})
        engine.set_language(state["language"])
        # 詞彙表裡的日文詞也當作辨識提示，人名、專有名詞比較不會聽錯
        engine.add_hotwords("ja", glossary_hotwords(cfg.asr, glossary, cfg.translate.get("auto_glossary")))
        # 分頁標題提到的成員名字也當辨識提示（asr.title_hotwords，E105）；每個引擎各自記錄加了哪些詞
        if cfg.asr.get("title_hotwords", False):
            from .asr.title_names import TitleHotwords, load_members

            title_hw["obj"] = TitleHotwords(load_members(cfg.translate.get("auto_glossary")))
            title_hw["obj"].apply(engine, state["tab_title"])
        return engine

    engine_lock = threading.Lock()

    def on_engine(kind: str) -> None:
        """執行中切換辨識模型：先載入新的，換上去，再釋放舊的。"""
        from .asr.streamer import ENGINES
        from .user_state import save_state

        def work():
            if not engine_lock.acquire(blocking=False):
                return
            try:
                r = recognizer_holder.get("r")
                notify_holder["fn"](f"載入 {ENGINES.get(kind, kind)}…（第一次會先下載）")
                old = r.engine if r else None
                if r:
                    r.engine = _LoadingEngine(state["language"])  # 載入期間先不辨識
                if old is not None and hasattr(old, "close"):
                    old.close()  # 先釋放，避免兩個模型同時佔顯示記憶體
                new = make_engine(kind)
                if r:
                    r.engine = new
                cfg["asr"]["engine"] = kind
                save_state(asr_engine=kind)
                print(f"[asr] 辨識模型：{ENGINES.get(kind, kind)}")
                notify_holder["fn"]("")
                win = overlay_holder.get("win")
                if win:
                    win.set_engine(kind)
                ws.broadcast({"type": "status", **status()})
            except Exception as e:
                import traceback

                traceback.print_exc()
                notify_holder["fn"](f"切換失敗：{e}")
            finally:
                engine_lock.release()

        threading.Thread(target=work, daemon=True).start()

    def switch_translate_models(lang: str) -> None:
        if screen_state["reader"] is not None:
            return   # 畫面翻譯中：翻譯模型由畫面翻譯的語言決定
        apply_listen_lang(translator, lang, load=not (sleeper and sleeper.asleep))

    # ---- 分辨說話者（多人直播）----
    speakers_cfg = cfg.get("speakers") or {}
    speakers_holder: dict = {"s": None, "title": None}
    speakers_lock = threading.Lock()

    def on_speakers(on: bool) -> None:
        """選單「分辨說話者」：記住選擇，在背景載入（第一次會先下載模型），不用重開程式。"""
        from .user_state import save_state

        state["speakers"] = on
        save_state(speakers=on)
        threading.Thread(target=apply_speakers, daemon=True).start()

    def on_audio(t0: float, chunk) -> None:
        s = speakers_holder["s"]
        if s is not None:
            s.feed(t0, chunk)

    def on_turns(t0: float, t1: float):
        s = speakers_holder["s"]
        return s.ask_turns(t0, t1) if s is not None else None

    def on_speaker_event(ev: SubtitleEvent) -> None:
        s = speakers_holder["s"]
        if s is not None:
            s.on_event(ev)

    def apply_speakers(quiet: bool = False) -> None:
        with speakers_lock:   # 連點時排隊，每次都用最後的選擇
            on, cur = state["speakers"], speakers_holder["s"]
            if stop_event.is_set() or on == (cur is not None):
                return
            win = overlay_holder.get("win")
            tell = win.notice if win is not None and not quiet else (lambda s: None)
            if not on:
                speakers_holder["s"] = None
                cur.stop()
                print("[speakers] 分辨說話者：關")
                tell("分辨說話者：已關閉")
                return
            try:
                from .asr.speakers import LiveSpeakers, ensure_model, model_path

                if not model_path().exists():
                    tell("第一次使用要下載分辨說話者的模型（約 65MB），下載好會再通知")
                path = ensure_model(lambda s: print(f"[speakers] {s}"))
                new = LiveSpeakers(path, bus.publish, threads=int(speakers_cfg.get("threads", 2)))
                new.start()
            except Exception as e:  # noqa: BLE001  分辨說話者開不起來不影響聽譯
                print(f"[speakers] 無法啟動：{e!r}")
                state["speakers"] = False
                if win is not None:
                    win.notice("分辨說話者無法啟動（模型下載或載入失敗），聽譯照常。可以稍後再開一次")
                    win.bridge.speakers.emit(False)
                return
            speakers_holder["s"] = new
            print("[speakers] 分辨說話者：開")
            tell("分辨說話者：已開啟。聽到第二個人說話後，字幕前面會出現 ①②")

    save_gpu_lock = threading.Lock()

    def on_save_gpu(on: bool) -> None:
        """選單「省顯示卡模式」：記住選擇，在背景換模型（第一句慢幾秒），不用重開程式。"""
        from .user_state import save_state

        state["save_gpu"] = on
        save_state(save_gpu=on)
        threading.Thread(target=apply_save_gpu, daemon=True).start()

    def apply_save_gpu() -> None:
        with save_gpu_lock:   # 連點時排隊，每次都用最後的選擇
            on = state["save_gpu"]
            try:
                ok = translator.set_save_gpu(on)
                if (screen_state.get("lang") or state["language"]) != "en" and not (sleeper and sleeper.asleep):
                    translator.warmup()
                translator.unload_unused_ja()   # 切換時舊模型可能正在載入，載好後再移出一次
            except Exception as e:  # noqa: BLE001  換模型失敗不影響字幕，下一句會自動載入
                print(f"[translate] 省顯示卡模式切換失敗：{e!r}")
                return
            print(f"[translate] 省顯示卡模式：{'開' if on else '關'}，日文模型 {translator.model_for('ja')}")
            win = overlay_holder.get("win")
            if win is not None and on == state["save_gpu"]:
                win.notice("省顯示卡模式：已關閉，換回平常的翻譯模型" if not on
                           else "省顯示卡模式：已開啟" if ok
                           else "省顯示卡模式：已開啟，但沒有下載省記憶體版的日文模型，只有英文改用處理器")

    def on_language(lang: str) -> None:
        changed = lang != state["language"]
        state["language"] = lang
        if changed:
            threading.Thread(target=switch_translate_models, args=(lang,), daemon=True).start()
        r = recognizer_holder.get("r")
        if r:
            r.engine.set_language(lang)
        print(f"[asr] 辨識語言：{lang}")
        win = overlay_holder.get("win")
        if win:
            win.set_language(lang)
        ws.broadcast({"type": "status", **status()})

    # ---- 沒在用就關閉模型 ----
    # 只有聽分頁時：聽整台電腦的聲音（system）一直在聽譯，沒有「沒在用」的時候
    recognizer_holder: dict = {}
    stop_event = threading.Event()
    screen_state: dict = {"reader": None, "last": None, "next_id": 0, "t0": time.monotonic(),
                          "asr_unloaded": False, "paused": False}
    doc_state = {"on": False}   # 「翻譯文件」正在翻：不要關閉翻譯模型
    idle_cfg = cfg.get("idle") or {}
    sleeper = ModelSleeper(
        translator, lambda: make_engine(cfg.asr.get("engine", "whisper")),
        recognizer=lambda: recognizer_holder.get("r") if state["live"] else None,
        listening=lambda: bool(state["capturing"]) and not stop_event.is_set(),
        busy=lambda: ws.subs_active > 0 or doc_state["on"] or screen_state["reader"] is not None or stop_event.is_set(),
        language=lambda: state["language"], notify=lambda s: notify_holder["fn"](s),
        lock=engine_lock, grace=float(idle_cfg.get("after_listen_sec", 60)),
    ) if tab_source and idle_cfg.get("release", True) else None

    # ---- WebSocket ----
    from .server.ws import WSServer

    ws = WSServer(cfg.server["host"], int(cfg.server["port"]), status, translator, model_label,
                  audio_sink=tab_source.push_pcm16 if tab_source else None,
                  on_capture=on_capture if tab_source else None, on_language=on_language,
                  on_shutdown=lambda: request_shutdown(), on_engine=lambda k: on_engine(k),
                  on_media_time=on_media_time if replay is not None else None,
                  on_outdated=on_outdated,
                  on_subs_idle=(lambda finished: sleeper.sleep(0 if finished else sleeper.grace)) if sleeper else None,
                  on_overlay=lambda m: (overlay_holder["win"].set_visibility(m) if overlay_holder.get("win") else None))
    ws.start()
    bus.subscribe(ws.publish)

    srt_holder: dict = {}
    if cfg.log.get("save_srt", True):
        from .srt_log import SrtLogger

        srt = SrtLogger()
        srt_holder["path"] = srt.path
        srt_holder["logger"] = srt
        bus.subscribe(srt.on_event)
        print(f"[log] 字幕紀錄：{srt.path}")
    bus.subscribe(on_speaker_event)
    from .user_state import load_state as _ls

    # 沒有視窗時（測試）只看設定檔；有視窗就用上次在選單的選擇
    state["speakers"] = bool(speakers_cfg.get("enabled", False) if no_overlay
                             else _ls().get("speakers", speakers_cfg.get("enabled", False)))

    def request_shutdown() -> None:
        """OrangeLiveTranslate.exe 要求關閉：走正常流程（寫完字幕紀錄、釋放模型）。"""
        print("[app] 收到關閉要求")
        win = overlay_holder.get("win")
        if win is not None:
            win.request_quit()
        else:
            stop_event.set()

    def set_paused(on: bool) -> None:
        screen_state["paused"] = on
        reader = screen_state["reader"]
        if reader is not None:
            (reader.paused.set if on else reader.paused.clear)()
        r = recognizer_holder.get("r")
        if r:   # 畫面翻譯時聲音辨識一直暫停
            (r.paused.set if (on or reader is not None) else r.paused.clear)()

    # ---- 畫面翻譯（讀遊戲對話框上的日文，不用聽聲音）----
    screen_cfg = cfg.get("screen") or {}

    def screen_time() -> float:
        r = recognizer_holder.get("r")
        return r.stream_time if r else time.monotonic() - screen_state["t0"]

    def screen_id() -> int:
        """和聲音辨識的句子同一套順序（畫面翻譯時聲音辨識已暫停，不會同時取號）。"""
        r = recognizer_holder.get("r")
        if r is not None:
            eid = r.alloc_id()
        else:
            screen_state["next_id"] += 1
            eid = screen_state["next_id"]
        return eid * 100 if segmenter.enabled else eid

    def on_screen_text(text: str, kind: str, lang: str = "ja") -> None:
        prev = screen_state["last"]
        if kind == "extend" and prev is not None:
            # 字還沒打完就先讀到半句：收回半句，改翻完整的這一句
            deliver(SubtitleEvent(prev.id, "retract", prev.source, "", prev.start, prev.end, prev.lang))
        if lang != screen_state.get("lang"):
            # 遊戲的語言（日文／英文）變了：用不到的翻譯模型移出顯示記憶體，讓給遊戲
            screen_state["lang"] = lang
            threading.Thread(target=translator.keep_only, args=(lang,), daemon=True).start()
        t = screen_time()
        ev = SubtitleEvent(screen_id(), "final", text, "", t, t + 0.5, lang)
        screen_state["last"] = ev
        print(f"[screen] {text}")
        reader, win = screen_state["reader"], overlay_holder.get("win")
        if win is not None and reader is not None and reader.layout is not None:
            win.cover_update("pending", ev.id, reader.layout)   # 中文翻好就蓋在這個位置
        deliver(ev)

    def on_screen_cover(what: str, layout) -> None:
        win = overlay_holder.get("win")
        if win is not None:
            win.cover_update(what, 0, layout)

    def unload_asr() -> None:
        """畫面翻譯不需要語音辨識：釋放模型，省約 2.9GB 顯示記憶體（screen.unload_asr）。"""
        with engine_lock:
            r = recognizer_holder.get("r")
            if r is None or isinstance(r.engine, _LoadingEngine):
                return
            old = r.engine
            r.engine = _LoadingEngine(state["language"])
            if hasattr(old, "close"):
                old.close()
            screen_state["asr_unloaded"] = True
            print("[screen] 已釋放語音辨識模型")

    def screen_lang() -> str:
        """畫面翻譯讀哪個語言：系統匣選的，沒選過就用 config 的 screen.language。"""
        win = overlay_holder.get("win")
        return (win.screen_lang() if win is not None else None) or str(screen_cfg.get("language", "ja"))

    def on_screen_lang(lang: str) -> None:
        """系統匣「遊戲是日文／英文」。"""
        reader = screen_state["reader"]
        print(f"[screen] 遊戲語言：{lang}")
        if reader is None:
            return
        reader.set_lang(lang)
        screen_state["last"] = None
        if lang != screen_state.get("lang"):
            screen_state["lang"] = lang
            threading.Thread(target=translator.keep_only, args=(lang,), daemon=True).start()

    def on_screen(rect) -> None:
        """字幕視窗的系統匣呼叫：rect＝遊戲視窗（WindowSource）或螢幕上的一塊（實體像素）；None＝停止畫面翻譯。"""
        from .user_state import save_state

        reader = screen_state["reader"]
        win = overlay_holder.get("win")
        if rect is None:
            if reader is None:
                return
            screen_state["reader"] = None
            screen_state["last"] = screen_state["lang"] = None
            threading.Thread(target=reader.stop, daemon=True).start()
            save_state(screen_mode=False)
            set_paused(screen_state["paused"])
            if screen_state["asr_unloaded"] and recognizer_holder.get("r") is not None:
                screen_state["asr_unloaded"] = False
                on_engine(cfg.asr.get("engine", "whisper"))   # 重新載入語音辨識
            elif sleeper is not None and sleeper.asleep:
                sleeper.sleep(sleeper.grace)   # 畫面翻譯前就關閉了：翻譯模型也再關掉
            if win is not None and state["live"]:
                win.set_listening(bool(state["capturing"]) or not tab_source)
            print("[screen] 停止畫面翻譯")
            return
        window = rect if hasattr(rect, "grab") else None
        rect = (0, 0, 0, 0) if window is not None else tuple(int(x) for x in rect)
        if reader is not None:
            if window is not None:
                reader.set_source(window)
                print(f"[screen] 改讀：{window.title or window.key}")
            else:
                reader.set_rect(rect)
            screen_state["last"] = None
            return
        from .screen.reader import ScreenReader, window_title_at

        def status(s: str) -> None:
            (win.set_status if win is not None else notify_holder["fn"])(s)
            if s.startswith("畫面翻譯無法啟動"):
                on_screen(None)
                if win is not None:
                    win.set_screen_active(False)

        lang = screen_lang()
        reader = ScreenReader(rect, on_screen_text, {**screen_cfg, "language": lang}, on_status=status,
                              source=window, on_cover=on_screen_cover)
        # 只留這個語言的翻譯模型（例：英文遊戲不留 Sakura 的 6GB）；開程式時 boot 也會看這個
        screen_state["lang"] = lang
        threading.Thread(target=translator.keep_only, args=(lang,), daemon=True).start()
        screen_state["reader"] = reader
        if screen_state["paused"]:
            reader.paused.set()
        set_paused(screen_state["paused"])
        reader.start()
        save_state(screen_mode=True)
        game = (window.title or window.key) if window is not None else window_title_at(
            rect[0] + rect[2] // 2, rect[1] + rect[3] // 2)
        print(f"[screen] 開始畫面翻譯：{'遊戲視窗' if window is not None else rect}（{game or '未知視窗'}）")
        append_meta(getattr(recognizer_holder.get("r"), "recorder", None), f"畫面翻譯：{game}")
        if screen_cfg.get("unload_asr", True):
            threading.Thread(target=unload_asr, daemon=True).start()
        if win is not None:
            win.set_listening(True)

    def boot(notify) -> None:
        """在背景載入模型，避免視窗卡住。"""
        from .asr.streamer import StreamingRecognizer, build_engine

        notify_holder["fn"] = notify
        try:
            notify("載入翻譯模型…")
            if screen_state["reader"] is not None and screen_state.get("lang") not in (None, "ja"):
                translator.keep_only(screen_state["lang"])   # 接著讀英文遊戲：不先載入日文翻譯模型
            elif state["language"] == "en":
                translator.keep_only("en")   # 聽譯語言選英文：不先載入日文翻譯模型（E131）
            else:
                translator.warmup()
            if screen_state["reader"] is not None and screen_cfg.get("unload_asr", True):
                # 上次結束時在畫面翻譯：先不載入語音辨識（停止畫面翻譯時才載入）
                engine = _LoadingEngine(state["language"])
                screen_state["asr_unloaded"] = True
            else:
                notify("載入語音辨識模型…（第一次會下載約 1.6GB）")
                engine = make_engine(cfg.asr.get("engine", "whisper"))
            r = StreamingRecognizer(cfg.asr, source.queue, route, engine)
            if screen_state["reader"] is not None or screen_state["paused"]:
                r.paused.set()
            if cfg.log.get("save_audio", True) and not file:
                r.recorder = open_recording(int(cfg.log.get("keep_audio", 3)), srt_holder.get("path"),
                                            int(cfg.log.get("keep_flagged", 200)))
                if state["capturing"]:   # 模型還在載入時就按了聽譯
                    append_meta(r.recorder, state["tab_title"])
            recognizer_holder["r"] = r
            r.on_audio = on_audio
            if speakers_cfg.get("split", True):
                r.on_turns = on_turns
            if state["speakers"]:
                if no_overlay:
                    apply_speakers(quiet=True)
                else:
                    threading.Thread(target=apply_speakers, args=(True,), daemon=True).start()
            if replay is not None:
                r.on_tick = replay_tick
            worker.start()
            r.start()
            source.start()
            state["live"] = True
            ws.broadcast({"type": "status", **status()})
            screen_on = screen_state["reader"] is not None
            if tab_source and not state["capturing"] and not screen_on:
                notify("等待在 Chrome 擴充功能按「聽譯這個分頁」")
            elif not screen_on:
                notify("")
            win = overlay_holder.get("win")
            if win is not None:
                win.set_listening(bool(state["capturing"]) or not tab_source or screen_on)
            print(f"[app] 模型就緒，聲音來源：{source.device_name}")
            if sleeper is not None:
                sleeper.booted()   # 載入期間影片字幕就翻完了：現在關
        except Exception as e:
            import traceback

            traceback.print_exc()
            notify(f"啟動失敗：{e}")
            if no_overlay:
                stop_event.set()

    def shutdown() -> None:
        stop_event.set()
        try:
            source.stop()
        except Exception:
            pass
        if screen_state["reader"] is not None:
            screen_state["reader"].stop()
        r = recognizer_holder.get("r")
        if r:
            r.stop()
        worker.stop()
        # 翻譯模型由 Ollama 常駐；程式關閉就請它立刻釋放顯示記憶體
        segmenter.flush()
        if speakers_holder["s"] is not None:
            speakers_holder["s"].stop()   # 把最後幾句標完再寫紀錄
        if srt_holder.get("logger"):
            srt_holder["logger"].flush()
        translator.unload()
        if r and r.recorder is not None:
            try:
                r.recorder.close()
            except Exception:
                pass
        try:
            models_file.unlink()
        except OSError:
            pass

    if no_overlay:
        def console(ev: SubtitleEvent) -> None:
            r = recognizer_holder.get("r")
            # 延遲 = 現在已播到的時間 − 這句結束的時間（含停頓判定、辨識、翻譯）
            lag = (r.stream_time - ev.end) if r else 0.0
            if ev.state == "partial" and ev.target:
                print(f"\r\033[K[{ev.start:7.1f}s～{ev.end:7.1f}s] 暫：{ev.target}  (+{lag:.1f}s)")
            elif ev.state == "partial":
                print(f"\r  … {ev.source[-60:]}", end="", flush=True)
            elif ev.state == "final":
                tag = {"ja": "日", "en": "英"}.get(ev.lang, ev.lang or "原")
                print(f"\r\033[K[{ev.start:7.1f}s～{ev.end:7.1f}s] {tag}：{ev.source}  (+{lag:.1f}s)")
            elif ev.state == "translated":
                print(f"\r\033[K           中：{ev.target}  (+{lag:.1f}s)")
            elif ev.state == "speaker":
                print(f"\r\033[K           說話者 {ev.speaker}（第 {ev.id} 句）")

        bus.subscribe(console)
        signal.signal(signal.SIGINT, lambda *_: stop_event.set())
        boot(lambda s: s and print(f"[app] {s}"))
        try:
            while not stop_event.is_set():
                if file and getattr(source, "done", None) and source.done.is_set() \
                        and source.queue.empty() and worker.q.empty():
                    time.sleep(3)  # 等最後一句翻完
                    break
                time.sleep(0.2)
        finally:
            shutdown()
        return

    from PySide6.QtWidgets import QApplication

    app = QApplication.instance() or QApplication([])   # 自動更新的小視窗可能已經建立過
    app.setQuitOnLastWindowClosed(False)
    from .overlay.window import OverlayWindow

    win = OverlayWindow(cfg.overlay, on_pause=set_paused, on_quit=shutdown,
                        on_language=on_language, language=state["language"],
                        on_engine=on_engine, engine=cfg.asr.get("engine", "whisper"),
                        on_visibility=lambda _m: ws.broadcast({"type": "status", **status()}))
    overlay_holder["win"] = win
    bus.subscribe(win.push)
    if win.should_show():   # 「隱藏」模式就不顯示（系統匣照常）
        win.show()
    if not file:   # 檢查新版（每天最多一次；update.repo 空白就不查）
        from .updates import check_in_background

        check_in_background(cfg.get("update") or {}, win.notify_update)

    # 第一次使用的引導（沒看過、也沒有任何直播紀錄才自動出現；系統匣「使用引導…」可以再開）
    from .config import ROOT as _root
    from .overlay.onboarding import OnboardingWindow, should_onboard
    from .user_state import load_state, save_state

    guide: dict = {"win": None}

    def open_onboarding() -> None:
        if guide["win"] is None:
            guide["win"] = OnboardingWindow(status, lambda: bool(ws.clients), overlay=win,
                                            on_done=lambda: save_state(onboarded=True))
            bus.subscribe(guide["win"].push)
        guide["win"].show()
        guide["win"].raise_()
        guide["win"].activateWindow()

    win.on_onboarding = open_onboarding

    def open_documents():
        """系統匣「翻譯文件…」：和即時字幕用同一個翻譯模型；聽譯、畫面翻譯時先等，不搶即時字幕。"""
        from .documents import make_translator
        from .overlay.docs import DocumentWindow

        def make(glossary: dict):
            tr = make_translator(cfg, glossary)
            if state["save_gpu"] and tr.can_save_gpu():
                tr.set_save_gpu(True)
            return tr

        def on_busy(on: bool) -> None:
            doc_state["on"] = on
            if not on and sleeper is not None:
                sleeper.sleep(2.0)   # 翻完又沒在聽譯：和影片字幕一樣把模型移出顯示記憶體

        def hold() -> bool:
            reader = screen_state["reader"]   # 畫面翻譯開著、但遊戲沒開（等遊戲開啟）就不用等
            return bool(tab_source and state["capturing"]) or (reader is not None and not reader.waiting)

        return DocumentWindow(make, on_busy=on_busy, hold=hold)

    win.on_documents = open_documents

    def on_flag(ev: SubtitleEvent) -> bool:
        """右鍵「這句怪怪的」：記到和字幕紀錄同名的 .flags.jsonl（調校時用錄音重現）。"""
        path = srt_holder.get("path")
        if path is None:   # log.save_srt 關掉了：沒有時間軸可以對
            return False
        from .flags import add_flag, flags_path

        add_flag(flags_path(path), ev, state["tab_title"])
        print(f"[flag] 標記：{ev.source} → {ev.target}")
        return True

    win.on_flag = on_flag
    if not file and should_onboard(load_state(), _root / "logs"):
        open_onboarding()
    # 畫面翻譯：上次結束時開著，這次就接著讀同一塊區域（boot 看到就不載入語音辨識）
    if translator.can_save_gpu():
        win.setup_save_gpu(state["save_gpu"], on_save_gpu)
    win.setup_speakers(state["speakers"], on_speakers)
    win.on_screen = on_screen
    win.on_screen_lang = on_screen_lang
    win.show_screen_lang(screen_lang())
    if not file and load_state().get("screen_mode"):
        target = win.screen_target(resume=True)
        if target is not None:
            win._set_screen(True, target)
    threading.Thread(target=boot, args=(win.set_status,), daemon=True).start()
    signal.signal(signal.SIGINT, lambda *_: app.quit())
    # 讓 Ctrl+C 在 Qt 事件迴圈中也能生效
    from PySide6.QtCore import QTimer

    t = QTimer()
    t.start(300)
    t.timeout.connect(lambda: None)
    app.exec()
    shutdown()
