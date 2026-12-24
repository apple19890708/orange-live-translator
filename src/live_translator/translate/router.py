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
    _main_lang = "ja"
    _save_gpu = False     # 選單「省顯示卡模式」（set_save_gpu）
    _ja_full = ""         # 平常用的日文模型；省顯示卡模式關掉時換回來

    def __init__(self, cfg, glossary, by_lang: dict[str, Translator], default: Translator):
        super().__init__(cfg, glossary)
        self.by_lang = by_lang
        self.default = default
        self._ja_full = getattr(by_lang.get("ja"), "model", "")
        self._ready = False      # 建立時模型都還沒載入，不用移出
        self.set_main(str(cfg.get("warmup_lang", "ja")))
        self._ready = True

    def _all(self) -> list[Translator]:
        return list({id(t): t for t in [self.default, *self.by_lang.values()]}.values())

    def set_main(self, lang: str) -> None:
        """主要語言的模型用完留 translate.keep_alive（預設 30 分）；其他模型只留 translate.keep_alive_other（預設 5 分）。
        日文直播偶爾夾一句英文就叫 Hy-MT2，以前它會白佔 2.3GB 半小時（E130）。
        小顯示卡（translate.other_on_cpu）時，其他模型放在處理器翻，不佔顯示記憶體（E146）。"""
        self._main_lang = lang
        main = self.by_lang.get(lang, self.default)
        long_ = str(self.cfg.get("keep_alive") or "30m")
        short = str(self.cfg.get("keep_alive_other") or "5m")
        for t in self._all():
            if not hasattr(t, "keep_alive"):
                continue
            same = getattr(t, "model", None) == getattr(main, "model", None)
            t.keep_alive = long_ if same else short
            # 省顯示卡模式只把通用（英文）模型放處理器；Sakura-7B 在處理器上太慢
            on_cpu = (self.cfg.get("other_on_cpu") is True or (self._save_gpu and t is self.default)) and not same
            if on_cpu != getattr(t, "on_cpu", False):
                t.on_cpu = on_cpu
                if self._ready:
                    t.unload()     # 先移出，下次才會載入到新的位置（否則 Ollama 沿用原本的位置）

    def _save_model(self) -> str:
        """省顯示卡模式要換成的日文模型；沒得換（已經是它、不是 Sakura-7B、沒設定）就回傳空字串。"""
        from .sakura import SakuraTranslator

        model = str(self.cfg.get("save_gpu_ja") or "")
        return model if type(self.by_lang.get("ja")) is SakuraTranslator and model != self._ja_full else ""

    def can_save_gpu(self) -> bool:
        """省顯示卡模式有沒有作用（8GB 以下的顯示卡本來就是最省的組合，不用顯示選項）。"""
        other = (hasattr(self.default, "on_cpu") and self.cfg.get("other_on_cpu") is not True
                 and self.default.model != self._ja_full)
        return bool(self._save_model()) or other

    def set_save_gpu(self, on: bool) -> bool:
        """省顯示卡模式：日文換成較小的模型（translate.save_gpu_ja），通用（英文）模型改用處理器。
        立刻生效；換掉的模型先移出顯示記憶體。省記憶體版沒有下載時不換日文模型，回傳 False。"""
        self._save_gpu = on
        ok = True
        small = self._save_model()
        if small:
            ja = self.by_lang["ja"]
            if on and not ja.installed(small):
                small, ok = self._ja_full, False
            want = small if on else self._ja_full
            old = ja.model
            if want != old:
                ja.model = want      # 先換名字再移出舊的，之後的句子才不會又把舊模型載入
                ja.unload(old)
        self.set_main(self._main_lang)
        return ok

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
        self.unload_unused_ja()

    def unload_unused_ja(self) -> None:
        """省顯示卡模式換掉的那個日文模型再移出一次。換的當下如果它正在載入，那次「移出」會沒有作用，
        它就白佔 6GB 半小時（12-24 使用者開程式時實際發生）。沒載入時送「移出」沒有影響。"""
        small, ja = self._save_model(), self.by_lang.get("ja")
        if small:
            for m in {small, self._ja_full} - {ja.model}:
                ja.unload(m)

    def all_models(self) -> list[str]:
        """可能載入的模型（強制結束程式後用來移出顯示記憶體），含省顯示卡模式會換到的。"""
        names = [*(getattr(t, "model", "") for t in [self.default, *self.by_lang.values()]),
                 self._ja_full, self._save_model()]
        return [m for m in dict.fromkeys(names) if m]

    def model_for(self, lang: str) -> str:
        return getattr(self.by_lang.get(lang, self.default), "model", "")
