"""沒在用就關閉模型：影片字幕翻完、又沒在聽譯時，語音辨識和翻譯模型都移出顯示記憶體，
直到載入新影片（翻譯模型由 Ollama 自動載入）或開始聽譯才重新載入（12-24 使用者要求）。"""
from __future__ import annotations

import threading
from typing import Callable


class LoadingEngine:
    """切換辨識模型時的佔位：載入完成前不輸出任何字。"""

    def __init__(self, lang: str):
        self.current_lang = "ja" if lang == "auto" else lang
        self.language = lang

    def detect(self, audio):
        return self.current_lang

    def transcribe(self, *a, **k):
        return ""

    def set_language(self, lang):
        pass


class SleepingEngine(LoadingEngine):
    """辨識模型已關閉。開始聽譯後，第一句會在這裡等新的模型載好再辨識：
    期間的聲音留在佇列裡，載好後補上，開頭幾秒不會漏掉。"""

    def __init__(self, lang: str, wanted: Callable[[], bool]):
        super().__init__(lang)
        self.wanted = wanted            # 現在需不需要辨識（聽譯中）
        self.done = threading.Event()   # 載入結束（成功或失敗）
        self.real = None

    def _wait(self):
        while self.wanted() and not self.done.wait(0.2):
            pass
        return self.real

    def detect(self, audio):
        real = self._wait()
        return real.detect(audio) if real else self.current_lang

    def transcribe(self, *a, **k):
        real = self._wait()
        return real.transcribe(*a, **k) if real else ""


class ModelSleeper:
    """決定什麼時候關閉、什麼時候重新載入。所有方法都可以從任何執行緒呼叫，不會卡住呼叫的人。"""

    def __init__(self, translator, make_engine: Callable[[], object], recognizer: Callable[[], object],
                 listening: Callable[[], bool], busy: Callable[[], bool], language: Callable[[], str],
                 notify: Callable[[str], None], lock=None, grace: float = 60.0, recheck: float = 15.0):
        self.translator = translator
        self.make_engine = make_engine
        self.recognizer = recognizer    # 還沒開好機時回傳 None
        self.listening = listening      # 聽譯中
        self.busy = busy                # 還有別的用途（影片字幕在翻、畫面翻譯中）
        self.language = language
        self.notify = notify
        self.lock = lock or threading.Lock()   # 和「切換辨識模型」共用，同時只有一個在換
        self.grace = grace              # 停止聽譯後等幾秒才關（馬上又按聽譯就不用重新載入）
        self.recheck = recheck          # 關閉後幾秒再移出一次翻譯模型（關的當下剛好在載入，那次會沒有作用）
        self.pending = False            # 還在開機就要求關閉：開好機再關
        self.asleep = False
        self._gen = 0
        self.timer: threading.Timer | None = None

    def sleep(self, delay: float = 0.0) -> None:
        """delay 秒後關閉；期間又開始使用就取消。"""
        self._gen += 1
        self.timer = threading.Timer(delay, self._sleep, args=(self._gen,))
        self.timer.daemon = True
        self.timer.start()

    def booted(self) -> None:
        if self.pending:
            self.sleep()

    def _sleep(self, gen: int) -> None:
        with self.lock:
            if gen != self._gen or self.listening() or self.busy():
                return
            self.pending = True
            r = self.recognizer()
            if r is None:
                return
            self.pending = False
            old = r.engine
            if not isinstance(old, LoadingEngine):
                r.engine = SleepingEngine(self.language(), self.listening)
                if hasattr(old, "close"):
                    old.close()
            self.asleep = True
            self._unload_translator()
            print("[idle] 沒在使用，已關閉語音辨識與翻譯模型")
            again = threading.Timer(self.recheck, self._again, args=(gen,))
            again.daemon = True
            again.start()

    def _again(self, gen: int) -> None:
        with self.lock:
            if gen == self._gen and not self.listening() and not self.busy():
                self._unload_translator()

    def _unload_translator(self) -> None:
        try:
            self.translator.unload()
        except Exception as e:  # noqa: BLE001  Ollama 沒回應：模型之後會自己逾時退出
            print(f"[idle] 翻譯模型移出失敗：{e!r}")

    def wake(self) -> None:
        """開始聽譯：取消還沒執行的關閉，需要的話重新載入。"""
        self._gen += 1
        self.pending = False
        threading.Thread(target=self._wake, daemon=True).start()

    def _wake(self) -> None:
        with self.lock:
            if not self.asleep or not self.listening():
                return
            self.asleep = False
            if self.language() != "en":   # 先載入日文翻譯模型；英文模型用到才載入
                threading.Thread(target=self._warmup, daemon=True).start()
            r = self.recognizer()
            slot = r.engine if r is not None else None
            if not isinstance(slot, SleepingEngine):
                return
            if slot.done.is_set():   # 上次載入失敗，這次重試
                slot = r.engine = SleepingEngine(self.language(), self.listening)
            self.notify("重新載入模型…（約 5～10 秒，這段時間的聲音會補翻）")
            try:
                new = self.make_engine()
                new.set_language(self.language())   # 載入期間可能換了語言
                slot.real = r.engine = new
                print("[idle] 開始聽譯，已重新載入模型")
                self.notify("")
            except Exception as e:  # noqa: BLE001  例如顯示記憶體不夠：停止再開始聽譯會重試
                self.asleep = True
                print(f"[idle] 重新載入語音辨識失敗：{e!r}")
                self.notify(f"載入語音辨識失敗：{e}（停止再開始聽譯可重試）")
            finally:
                slot.done.set()

    def _warmup(self) -> None:
        try:
            self.translator.warmup()
        except Exception as e:  # noqa: BLE001  第一句翻譯時會自動載入
            print(f"[idle] 翻譯模型暖機失敗：{e!r}")
