"""騰訊 Hy-MT2（Hunyuan-MT 新一代）翻譯專用模型，透過 Ollama 執行。

依官方模型卡的提示格式（https://huggingface.co/tencent/Hy-MT2-7B-GGUF）：
- 預設翻譯：「将以下文本翻译为{目標語言}，注意只需要输出翻译后的结果，不要额外解释：\n\n{原文}」
- 術語：前面加「参考下面的翻译：\n{原文} 翻译成 {譯文}」
- 前文：用「【背景信息】…【待翻译文本】」格式
輸出簡體，和 Sakura 一樣交給後處理轉台灣正體。
"""
from __future__ import annotations

import re
from typing import Sequence

from .base import glossary_for, relevant_glossary
from .english import EnglishTerms
from .names import keep_names, protect, restore
from .ollama import OllamaTranslator
from .postprocess import _THINK_RE, postprocess, to_traditional

TARGET = "中文"

# Hy-MT2-1.8B 的特殊字元（GGUF 詞表裡的原樣）
RAW_BOS = "<｜hy_begin▁of▁sentence｜>"
RAW_USER = "<｜hy_User｜>"
RAW_ASSISTANT = "<｜hy_Assistant｜>"
RAW_STOPS = ("<｜hy_place▁holder▁no▁2｜>", "<｜hy_EOT｜>", "<｜hy_end▁of▁sentence｜>")


_PUNCT = re.compile(r"[\s，。！？、…～!?,.“”「」]")


def _common_len(a: str, b: str) -> int:
    """兩段文字最長的相同連續片段有幾個字。"""
    best, prev = 0, [0] * (len(b) + 1)
    for x in a:
        cur = [0] * (len(b) + 1)
        for j, y in enumerate(b):
            if x == y:
                cur[j + 1] = prev[j] + 1
                best = max(best, cur[j + 1])
        prev = cur
    return best


def strayed(source: str, target: str, context: Sequence[tuple[str, str]]) -> bool:
    """日文原文：譯文翻到前文去了（E138）。中文譯文通常比日文原文短，比原文長很多、
    或抄了某句前文譯文 9 字以上而兩句原文並不相似，就是把背景區的前幾句也翻進來。"""
    src, tgt = _PUNCT.sub("", source or ""), _PUNCT.sub("", target or "")
    if len(tgt) > 1.4 * len(src) + 4:
        return True
    return any(_common_len(tgt, _PUNCT.sub("", t)) >= 9 and _common_len(src, _PUNCT.sub("", s)) < 5
               for s, t in context if s and t)


class HyMTTranslator(OllamaTranslator):
    _english: EnglishTerms | None = None

    def default_options(self) -> dict:
        # 官方建議 top_k 20、top_p 0.6、repetition_penalty 1.05；溫度調低讓同一句譯法穩定
        return {"temperature": float(self.cfg.get("temperature", 0.1)), "top_p": 0.6, "top_k": 20,
                "repeat_penalty": 1.05, "num_ctx": 4096}

    def _english_terms(self) -> EnglishTerms:
        """自動詞彙表的 english_terms（E265）；第一次翻英文才讀。translate.english_terms: false 可關掉。"""
        if self._english is None:
            from ..config import _auto_section

            on = self.cfg.get("english_terms", True)
            self._english = EnglishTerms(_auto_section(self.cfg.get("auto_glossary"), "english_terms") if on else {})
        return self._english

    def _prompt(self, text: str, context: Sequence[tuple[str, str]], lang: str = "ja") -> str:
        parts = []
        g = relevant_glossary(self.glossary, [text])
        if lang == "en":
            g.update(self._english_terms().find(text))
        if lang == "ja" and self.cfg.get("hymt_ja_names"):
            # 人名佔位也列進參考翻譯，提醒模型原樣保留（和 Sakura 相同做法）
            g.update({ph: ph for _k, ph, _v in keep_names(self.glossary) if ph in text})
        if g:
            parts.append("参考下面的翻译：\n" + "\n".join(f"{k} 翻译成 {to_traditional(v, 't2s')}" for k, v in g.items()))
        src = text.replace("\n", " ")
        # translate.hymt_context：最多帶幾句前文（沒設＝全部）；測「前文外洩」能不能從根本減少（E91）
        # translate.hymt_ja_context：只給日文用的前文句數（沒設＝照 hymt_context）
        n = self.cfg.get("hymt_ja_context") if lang == "ja" else None
        if n is None:
            n = self.cfg.get("hymt_context")
        if n is not None:
            context = list(context)[-int(n):] if int(n) > 0 else []
        # translate.hymt_ja_bg：日文背景放什麼。src＝只放前句原文（預設）；pair＝原文後面接前句譯文
        if lang == "ja" and self.cfg.get("hymt_ja_bg") == "pair":
            bg_lines = [f"{s}（{to_traditional(t, 't2s')}）" if t else s for s, t in context if s]
        else:
            bg_lines = [s for s, _t in context if s]
        if lang == "ja" and self.cfg.get("hymt_ja_title") and self.topic:
            # 直播標題當背景（B2／E95 原本只給 Sakura）
            bg_lines.insert(0, f"（直播标题：{to_traditional(self.topic, 't2s')}）")
        # translate.hymt_ja_target：日文的目標語言寫法（預設「中文」，官方範例的寫法）
        target = str(self.cfg.get("hymt_ja_target") or TARGET) if lang == "ja" else TARGET
        if bg_lines:
            bg = "\n".join(bg_lines)
            parts.append(f"【背景信息】\n{bg}\n\n请结合背景信息将以下文本翻译为{target}，"
                         f"注意只需要输出翻译后的结果，不要额外解释。\n\n【待翻译文本】\n{src}")
        else:
            parts.append(f"将以下文本翻译为{target}，注意只需要输出翻译后的结果，不要额外解释：\n\n{src}")
        return "\n\n".join(parts)

    def chat(self, system: str, user: str, options: dict | None = None) -> str:
        # Hy-MT 的提示全部放在 user 訊息裡（官方範例沒有 system）
        options = dict(options or {})
        options.setdefault("seed", int(self.cfg.get("seed", 42)))
        options.setdefault("num_predict", min(512, 64 + 2 * len(user)))
        body = {
            "model": self.model,
            "messages": [{"role": "user", "content": user}],
            "stream": False,
            "keep_alive": self.keep_alive,
            "options": {**self.default_options(), **options},
        }
        if self._raw():
            # 1.8B 的官方 GGUF 在 Ollama 裡自動產生的對話範本是壞的（只輸出「onse」之類的碎片），
            # 改用 raw 模式自己組官方格式（E66）
            body.pop("messages")
            body["prompt"] = f"{RAW_BOS}{RAW_USER}{user}{RAW_ASSISTANT}"
            body["raw"] = True
            body["options"]["stop"] = list(RAW_STOPS)
            r = self.post(f"{self.base_url}/api/generate", body)
            return r.json()["response"]
        r = self.post(f"{self.base_url}/api/chat", body)
        return r.json()["message"]["content"]

    def _raw(self) -> bool:
        v = self.cfg.get("raw_prompt", "auto")
        if isinstance(v, bool):
            return v
        return "1.8b" in str(self.model).lower()

    def translate(self, text: str, context: Sequence[tuple[str, str]] = (), lang: str = "ja") -> str:
        out = self._translate_once(text, context, lang)
        # translate.hymt_ja_guard：日文譯文翻到前文去了就不帶前文重翻一次（E138）
        if lang == "ja" and context and self.cfg.get("hymt_ja_guard", True) and strayed(text, out, context):
            alt = self._translate_once(text, (), lang)
            if alt and (not strayed(text, alt, context) or len(alt) < len(out)):
                return alt
        return out

    def _translate_once(self, text: str, context: Sequence[tuple[str, str]], lang: str) -> str:
        used = []
        if lang == "ja" and self.cfg.get("hymt_ja_names"):
            # 保留原文的人名先換成羅馬字佔位（names.py，Sakura 的 E76 做法）
            text, used = protect(text, keep_names(self.glossary))
        raw = _THINK_RE.sub("", self.chat("", self._prompt(text, context, lang))).strip()
        raw = " ".join(ln.strip() for ln in raw.splitlines() if ln.strip())
        out = postprocess(raw, self.opencc, glossary_for(self.glossary, text))
        return restore(out, used) if used else out

    def translate_batch(self, lines: Sequence[str], context: Sequence[tuple[str, str]] = (),
                        lang: str = "ja") -> list[str]:
        # 沒有多行格式：逐句翻，前文接著累積
        ctx = list(context)
        out = []
        for ln in lines:
            t = self.translate(ln, ctx[-4:], lang)
            ctx.append((ln, t))
            out.append(t)
        return out
