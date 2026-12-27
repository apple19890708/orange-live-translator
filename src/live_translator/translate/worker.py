"""翻譯工作執行緒：收定稿句子，附前文翻譯，發出 translated 事件。

長句還沒講完時（partial_translate_s 秒以上），空檔先翻「辨識中」的文字，發出帶譯文的 partial 事件（暫定譯文），
定稿後照常整句重翻蓋掉。定稿永遠優先：有定稿在排隊就不翻暫定譯文。
"""
from __future__ import annotations

import queue
import re
import threading
import time
from collections import OrderedDict, deque
from difflib import SequenceMatcher
from typing import Callable

from ..events import SubtitleEvent
from .base import Translator
from .fillers import add_tail, live_wording
from .quality import normalize_source, problems, wrong_numbers

SONG_GAP = 40.0   # 唱歌時隔這麼多秒沒有歌詞，就當作換了一首

_MEANINGFUL = re.compile(r"[\w぀-ヿ一-鿿]")


class TranslationWorker:
    def __init__(self, translator: Translator, on_event: Callable[[SubtitleEvent], None],
                 context_sentences: int = 4, memory_size: int = 0,
                 partial_translate_s: float = 0.0, partial_min_chars: int = 8,
                 partial_translator: Translator | None = None):
        self.translator = translator
        # 暫定譯文另用一個（較小、較快的）模型；None＝和定稿同一個（translate.partial_model）
        self.partial_translator = partial_translator
        self.on_event = on_event
        self.context: deque[tuple[str, str]] = deque(maxlen=max(0, context_sentences))
        # 翻譯記憶：原文（正規化後）→ 第一次的譯文。0 = 關閉（預設；實測拉低翻譯分數，E43）
        self.memory_size = max(0, int(memory_size))
        self.memory: "OrderedDict[str, str]" = OrderedDict()
        self.q: "queue.Queue[SubtitleEvent]" = queue.Queue()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self.last_latency = 0.0
        # 同一首歌重複的歌詞（副歌）沿用第一次的譯文。對整場聊天這樣做會變差（E43），所以只限標成唱歌的句子，
        # 隔 SONG_GAP 秒沒有歌詞就當作換歌、清掉
        self._song_lines: list[tuple[str, str]] = []
        self._song_end = 0.0
        self._retracted: set[int] = set()
        self.check_numbers = True   # 數字譯錯時重翻（E198）；量測比較時可以關掉
        # 暫定譯文：句子講超過 partial_translate_s 秒、而且比上次翻的多出 partial_min_chars 個字才翻；0 = 關閉
        self.partial_s = max(0.0, float(partial_translate_s or 0))
        self.partial_min_chars = max(1, int(partial_min_chars))
        self._partial: SubtitleEvent | None = None
        self._partial_lock = threading.Lock()
        self._partial_done: dict[int, int] = {}   # 句子 id → 上次翻暫定譯文時的字數
        self._finalized: deque[int] = deque(maxlen=200)

    def submit(self, ev: SubtitleEvent) -> None:
        self._retracted.discard(ev.id)  # 合併重聽失敗時，同一句會再送一次
        self._finalized.append(ev.id)
        with self._partial_lock:
            if self._partial is not None and self._partial.id == ev.id:
                self._partial = None
        self.q.put(ev)

    def submit_partial(self, ev: SubtitleEvent) -> None:
        """辨識中的長句：記下最新的一份，等翻譯空檔再翻（只留最新，不排隊）。"""
        if self.partial_s <= 0 or ev.end - ev.start < self.partial_s or not ev.source:
            return
        if len(ev.source) - self._partial_done.get(ev.id, 0) < self.partial_min_chars:
            return
        with self._partial_lock:
            self._partial = ev

    def retract(self, ev: SubtitleEvent) -> None:
        self._retracted.add(ev.id)
        self.context = type(self.context)([c for c in self.context if c[0] != ev.source],
                                          maxlen=self.context.maxlen)

    def start(self) -> None:
        self._thread = threading.Thread(target=self._run, name="translate", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=5)

    def _run(self) -> None:
        while not self._stop.is_set():
            try:
                ev = self.q.get(timeout=0.2 if self._partial is None else 0.05)
            except queue.Empty:
                self._translate_partial()
                continue
            if ev.id in self._retracted:
                continue
            # 積壓太多時把連續的句子合併成一次翻譯，追上進度
            batch = [ev]
            while len(batch) < 3 and self.q.qsize() >= 2:
                try:
                    batch.append(self.q.get_nowait())
                except queue.Empty:
                    break
            while batch[-1].more:   # 換人說話切開的幾句要一起翻，等它們到齊（辨識端是連著送的）
                try:
                    batch.append(self.q.get(timeout=0.5))
                except queue.Empty:
                    break
            for item in self._translate(batch):
                self.on_event(item)

    def _translate_partial(self) -> None:
        with self._partial_lock:
            ev, self._partial = self._partial, None
        if ev is None or ev.id in self._finalized or ev.id in self._retracted:
            return
        from .fillers import strip_ja_fillers

        lang = ev.lang or "ja"
        mt = strip_ja_fillers(ev.source) if lang == "ja" else ev.source
        if len(mt) < self.partial_min_chars:
            return
        self._partial_done[ev.id] = len(ev.source)
        while len(self._partial_done) > 50:
            self._partial_done.pop(next(iter(self._partial_done)))
        try:
            tgt = (self.partial_translator or self.translator).translate(mt, list(self.context), lang)
        except Exception:
            return
        # 有問題（殘留假名、吐出提示詞）就不顯示；翻譯途中已定稿也不顯示（定稿會整句重翻）
        # 詞彙表指定保留原文的詞（例：ウタノ）不算殘留假名，和定稿譯文的檢查一致
        keep = [v for k, v in (getattr(self.translator, "glossary", None) or {}).items() if k and v and k in mt]
        if problems(tgt, mt, list(self.context), keep) or not _MEANINGFUL.search(tgt or ""):
            return
        if ev.id in self._finalized or ev.id in self._retracted:
            return
        if lang == "ja":
            tgt = add_tail(ev.source, live_wording(mt, tgt, keep))
        self.on_event(SubtitleEvent(ev.id, "partial", ev.source, tgt, ev.start, ev.end, ev.lang))

    def _translate(self, batch: list[SubtitleEvent]) -> list[SubtitleEvent]:
        from .fillers import strip_ja_fillers

        out_events: list[SubtitleEvent] = []
        keep = []
        for ev in batch:
            mt = strip_ja_fillers(ev.source) if (ev.lang or "ja") == "ja" else ev.source
            if not mt:
                # 整句都是「えー」「んー」這種口頭禪：不翻譯、從畫面收掉
                out_events.append(SubtitleEvent(ev.id, "retract", ev.source, lang=ev.lang))
                continue
            keep.append((ev, mt))
        if keep:
            out_events += self._translate_texts(keep)
        return out_events

    def _translate_texts(self, items: list[tuple[SubtitleEvent, str]]) -> list[SubtitleEvent]:
        batch = [ev for ev, _ in items]
        texts = [mt for _, mt in items]
        t0 = time.perf_counter()
        targets: list[str] = [""] * len(batch)
        clean = [False] * len(batch)
        # 同一句原文（例：往回拉時間軸又聽到一次）沿用第一次的譯文，不要每次翻法不同
        todo = []
        for i, mt in enumerate(texts):
            hit = self.memory.get(normalize_source(mt)) if self.memory_size else None
            if hit is None and batch[i].song:
                hit = self._song_hit(batch[i], mt)
            if hit is not None:
                targets[i], clean[i] = hit, True
            else:
                todo.append(i)
        # 前文裡不放「和這句相同的原文」：Sakura 看到前文已有同一句時，會把前文和提示詞整段吐出來（I15）
        keys = {normalize_source(texts[i]) for i in todo}
        ctx = [c for c in self.context if normalize_source(c[0]) not in keys]
        langs = {batch[i].lang or "ja" for i in todo}
        try:
            if len(todo) == 1:
                i = todo[0]
                targets[i] = self.translator.translate(texts[i], ctx, batch[i].lang or "ja")
            elif todo and len(langs) == 1:
                res = self.translator.translate_batch([texts[i] for i in todo], ctx, langs.pop())
                for i, r in zip(todo, res):
                    targets[i] = r
            else:  # 中英日混在一起就逐句翻
                for i in todo:
                    targets[i] = self.translator.translate(texts[i], ctx, batch[i].lang or "ja")
            for i in todo:
                targets[i], clean[i] = self._repair(texts[i], targets[i], ctx, batch[i].lang or "ja")
                if (batch[i].lang or "ja") == "ja":
                    targets[i] = live_wording(texts[i], targets[i], self._kept(texts[i]))
        except Exception as e:
            print(f"[translate] 失敗：{e!r}")
            for i in todo:
                targets[i], clean[i] = "（翻譯失敗）", False
        self.last_latency = time.perf_counter() - t0
        out = []
        more = 0    # 上一筆放進前文的句子，後面還有幾句是同一句切開的
        for ev, mt, tgt, ok in zip(batch, texts, targets, clean):
            if ev.id in self._retracted:  # 翻譯途中被收回
                continue
            if ok:
                # 有問題的譯文（殘留假名、吐出提示詞、翻譯失敗）不放進前文和記憶，避免傳染給下一句
                if more > ev.more and self.context:
                    # 同一句切開的幾句在前文裡仍算一句，不然前文會變短、譯文變差（E248）
                    a, b = self.context.pop()
                    self.context.append((a + mt, b + tgt))
                else:
                    self.context.append((mt, tgt))
                more = ev.more
                self._remember(mt, tgt)
                if ev.song and not any(s == mt for s, _ in self._song_lines):
                    self._song_lines = (self._song_lines + [(mt, tgt)])[-80:]
            if not _MEANINGFUL.search(tgt or ""):
                # 譯文只剩標點（例：「んんっ!」→「！？」）：沒有內容，從畫面收掉
                out.append(SubtitleEvent(ev.id, "retract", ev.source, lang=ev.lang))
                continue
            if (ev.lang or "ja") == "ja":
                tgt = add_tail(ev.source, tgt)  # 語尾只加在畫面上，不進前文與記憶
            out.append(SubtitleEvent(ev.id, "translated", ev.source, tgt, ev.start, ev.end, ev.lang))
        return out

    def _kept(self, text: str) -> list[str]:
        """這句用到的詞彙表譯文。"""
        g = getattr(self.translator, "glossary", None) or {}
        return [v for k, v in g.items() if k and v and k in text]

    def _song_hit(self, ev: SubtitleEvent, mt: str) -> str | None:
        """這首歌前面唱過幾乎一樣的一句就回傳當時的譯文。"""
        if ev.start - self._song_end > SONG_GAP or ev.start < self._song_end - SONG_GAP:
            self._song_lines = []
        self._song_end = ev.end
        a = normalize_source(mt)
        if len(a) < 6:
            return None
        best = max(((SequenceMatcher(None, a, normalize_source(s), autojunk=False).ratio(), t)
                    for s, t in self._song_lines), default=(0.0, ""))
        return best[1] if best[0] >= 0.9 else None

    def _remember(self, mt: str, tgt: str) -> None:
        if not self.memory_size:
            return
        key = normalize_source(mt)
        self.memory[key] = tgt
        self.memory.move_to_end(key)
        while len(self.memory) > self.memory_size:
            self.memory.popitem(last=False)

    def _fix_numbers(self, text: str, tgt: str, lang: str, keep: list[str]) -> str:
        """數字譯錯（「40%オフ」→「8折」）時不帶前文重翻一次；重翻的數字全對、也沒有其他問題才換掉（E198）。"""
        if lang != "ja" or not self.check_numbers or not wrong_numbers(tgt, text):
            return tgt
        try:
            alt = self.translator.translate(text, [], lang)
        except Exception:
            return tgt
        if not alt or wrong_numbers(alt, text) or problems(alt, text, [], keep) or len(alt) < 0.6 * len(tgt):
            return tgt
        print(f"[translate] 重翻（數字）：{tgt[:40]} → {alt[:40]}")
        return alt

    def _repair(self, text: str, tgt: str, ctx: list[tuple[str, str]], lang: str) -> tuple[str, bool]:
        """譯文明顯壞掉時重翻：先不帶前文，再換另一個模型。回傳（譯文, 是否沒問題）。"""
        # 詞彙表指定保留原文的詞（例：ウタノ→ウタノ）不算殘留假名
        keep = [v for k, v in (getattr(self.translator, "glossary", None) or {}).items() if k and v and k in text]
        issues = problems(tgt, text, ctx, keep)
        if not issues:
            return self._fix_numbers(text, tgt, lang, keep), True
        tries = [(tgt, issues)]
        # 不帶前文重翻就不可能抄到前文，檢查時也不能拿前文來比：連喊同一句（「森の家!森の家!」）時，
        # 前文本來就有一樣的譯文，會一直被誤判成抄前文，最後顯示「（翻譯失敗）」（E178）
        attempts = [(lambda: self.translator.translate(text, [], lang), [])]
        other = getattr(self.translator, "translate_other", None)
        if other:
            attempts.append((lambda: other(text, ctx, lang), ctx))
        for attempt, seen in attempts:
            try:
                alt = attempt()
            except Exception:
                continue
            if alt is None:
                continue
            alt_issues = problems(alt, text, seen, keep)
            if not alt_issues:
                print(f"[translate] 重翻（{'、'.join(issues)}）：{tgt[:40]} → {alt[:40]}")
                return alt, True
            tries.append((alt, alt_issues))
        # 都有問題：吐出提示詞最糟，其次看問題數
        best, best_issues = min(tries, key=lambda x: ("leak" in x[1], len(x[1])))
        if "leak" in best_issues:
            return "（翻譯失敗）", False
        return best, False
