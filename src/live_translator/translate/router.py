"""依原文選翻譯模型：日文用 Sakura；夾著一段英文或純英文用 translate.model（預設 Hy-MT2-1.8B）。

Sakura 是日翻中專用模型，遇到整段英文會原封不動留著（例：「what is this?」不翻），
所以句子裡有連續三個以上英文單字時，改交給通用模型。
只夾一兩個英文單字（VTuber、Amazon、Twitter）的日文句子，Sakura 翻得比較好（E142）。
"""
from __future__ import annotations

import re
from typing import Sequence

from .base import Translator

_LATIN_WORD = re.compile(r"[A-Za-z][A-Za-z']+")


def has_english(text: str) -> bool:
    """有英文單字（不算 CD、MV、VIP 這種全大寫縮寫，也不算 cm、kg 這種單位）。"""
    words = [w for w in _LATIN_WORD.findall(text) if not (w.isupper() and len(w) <= 4)]
    return sum(len(w) for w in words) >= 4


_LATIN_PHRASE = re.compile(r"[A-Za-z][A-Za-z']*(?:[ ,]+[A-Za-z][A-Za-z']*){2,}")


def has_english_phrase(text: str) -> bool:
    """有一段英文（連續三個以上單字），不是只夾一兩個英文單字。"""
    return any(has_english(m) for m in _LATIN_PHRASE.findall(text))


def text_lang(text: str, asr_lang: str) -> str:
    """實際送翻譯時用的語言：Whisper 判斷是日文，但內容其實全是英文時改成 en。"""
    letters = [c for c in text if c.isalpha()]
    if letters:
        latin = sum(1 for c in letters if c.isascii())
        # 一個日文字的資訊量約等於三個英文字母
        weighted = latin + 3 * (len(letters) - latin)
        if latin / weighted >= 0.6:
            return "en"
    return asr_lang


class RoutingTranslator(Translator):
    def __init__(self, cfg, glossary, by_lang: dict[str, Translator], default: Translator):
        super().__init__(cfg, glossary)
        self.by_lang = by_lang
        self.default = default
        self._ready = False      # 建立時模型都還沒載入，不用移出
        self.set_main(str(cfg.get("warmup_lang", "ja")))
        self._ready = True

    def _all(self) -> list[Translator]:
        return list({id(t): t for t in [self.default, *self.by_lang.values()]}.values())

    def set_main(self, lang: str) -> None:
        """主要語言的模型用完留 translate.keep_alive（預設 30 分）；其他模型只留 translate.keep_alive_other（預設 5 分）。
        日文直播偶爾夾一句英文就叫 Hy-MT2，以前它會白佔 2.3GB 半小時（E130）。
        小顯示卡（translate.other_on_cpu）時，其他模型放在處理器翻，不佔顯示記憶體（E146）。"""
        main = self.by_lang.get(lang, self.default)
        long_ = str(self.cfg.get("keep_alive") or "30m")
        short = str(self.cfg.get("keep_alive_other") or "5m")
        for t in self._all():
            if not hasattr(t, "keep_alive"):
                continue
            same = getattr(t, "model", None) == getattr(main, "model", None)
            t.keep_alive = long_ if same else short
            on_cpu = self.cfg.get("other_on_cpu") is True and not same
            if on_cpu != getattr(t, "on_cpu", False):
                t.on_cpu = on_cpu
                if self._ready:
                    t.unload()     # 先移出，下次才會載入到新的位置（否則 Ollama 沿用原本的位置）

    def set_topic(self, title: str) -> None:
        super().set_topic(title)
        for t in [self.default, *self.by_lang.values()]:
            t.set_topic(title)

    def set_title_names(self, title: str) -> None:
        """裡面真正翻譯的模型也要換詞彙表，只換外殼的不會生效（E149 評測曾因此白跑）。"""
        super().set_title_names(title)
        for t in self._all():
            t.set_title_names(title)

    def pick(self, lang: str, text: str = "") -> Translator:
        if text and has_english_phrase(text):
            return self.default
        return self.by_lang.get(lang, self.default)

    def chat(self, system: str, user: str) -> str:
        return self.default.chat(system, user)

    def translate(self, text: str, context: Sequence[tuple[str, str]] = (), lang: str = "ja") -> str:
        lang = text_lang(text, lang)
        first = self.pick(lang, text)
        try:
            return first.translate(text, context, lang)
        except Exception as e:
            # 這個模型逾時或出錯：改用另一個模型翻，字幕不要整個卡住
            backup = self.default if first is not self.default else self.by_lang.get(lang)
            if backup is None or backup is first:
                raise
            print(f"[translate] {getattr(first, 'model', '')} 失敗（{e.__class__.__name__}），改用 {getattr(backup, 'model', '')}")
            return backup.translate(text, context, lang)

    def translate_other(self, text: str, context: Sequence[tuple[str, str]] = (), lang: str = "ja") -> str | None:
        """用「另一個」模型翻（第一個模型的譯文殘留假名等問題時重翻用）；沒有另一個模型時回傳 None。"""
        lang = text_lang(text, lang)
        first = self.pick(lang, text)
        other = self.default if first is not self.default else self.by_lang.get(lang)
        if other is None or other is first:
            return None
        return other.translate(text, context, lang)

    def translate_batch(self, lines: Sequence[str], context: Sequence[tuple[str, str]] = (),
                        lang: str = "ja") -> list[str]:
        # 同一批裡，日文交給 Sakura、夾著一段英文的交給通用模型，最後依原順序合併
        groups: dict[int, list[int]] = {}
        picked: dict[int, Translator] = {}
        for i, ln in enumerate(lines):
            t = self.pick(text_lang(ln, lang), ln)
            groups.setdefault(id(t), []).append(i)
            picked[id(t)] = t
        out: list[str] = [""] * len(lines)
        for key, idxs in groups.items():
            res = picked[key].translate_batch([lines[i] for i in idxs], context, lang)
            for i, r in zip(idxs, res):
                out[i] = r
        return out

    def warmup(self) -> None:
        # 只暖機預設語言的模型；另一個用到時才載入，避免兩個同時佔顯示記憶體
        self.by_lang.get(self.cfg.get("warmup_lang", "ja"), self.default).warmup()

    def keep_only(self, lang: str) -> None:
        """畫面翻譯換了語言：把用不到的模型移出顯示記憶體（例：玩英文遊戲時不留 Sakura 的 6GB）。
        之後又需要時 Ollama 會自動重新載入（第一句慢幾秒）；沒載入的模型送「移出」不會被載入（12-03 實測）。"""
        keep = self.by_lang.get(lang, self.default)
        self.set_main(lang)
        for t in self._all():
            if t is not keep and getattr(t, "model", None) != getattr(keep, "model", None):
                t.unload()

    def unload(self) -> None:
        for t in self._all():
            t.unload()

    def all_models(self) -> list[str]:
        return list(dict.fromkeys(getattr(t, "model", "") for t in [self.default, *self.by_lang.values()]))

    def model_for(self, lang: str) -> str:
        return getattr(self.by_lang.get(lang, self.default), "model", "")
