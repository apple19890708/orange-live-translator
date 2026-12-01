"""SakuraLLM（Sakura-GalTransl）日翻中專用模型，透過 Ollama 執行。

依官方 v3 模板組提示詞：歷史翻譯 + 術語表（src->dst）+ 原文。輸出是簡體，後處理再轉台灣正體。
只支援日文；其他語言請用一般模型（見 router.py）。
"""
from __future__ import annotations

import re
from typing import Sequence

from .base import relevant_glossary
from .names import keep_names, protect, restore
from .ollama import OllamaTranslator
from .postprocess import _THINK_RE, postprocess, to_traditional

SAKURA_SYSTEM = (
    "你是一个视觉小说翻译模型，可以通顺地使用给定的术语表以指定的风格将日文翻译成简体中文，"
    "并联系上下文正确使用人称代词，注意不要混淆使役态和被动态的主语和宾语，"
    "不要擅自添加原文中没有的特殊符号，也不要擅自增加或减少换行。"
)


# 模型偶爾把提示詞接在譯文後面（11-26 使用者看到「…嘛。[笑] 參考以下術語表（可為空，格式為src->dst #備註）： 事故」）
_LEAK = re.compile(r"\s*(?:\[笑\]\s*)?(?:参考以下术语表|參考以下術語表|根据以上术语表|根據以上術語表|历史翻译：|歷史翻譯：|src->dst).*$")


def strip_leak(text: str) -> str:
    """把譯文裡外洩的提示詞（和後面的東西）切掉。"""
    return _LEAK.sub("", text)


class SakuraTranslator(OllamaTranslator):
    def default_options(self) -> dict:
        # 官方建議 0.3；即時字幕更重視穩定（同一個詞不要每次翻法不同），所以調低
        # translate.sakura_temperature 可覆蓋（E89：測 0 能不能降低跑次變動）
        temp = float(self.cfg.get("sakura_temperature", 0.1))
        return {"temperature": temp, "top_p": 0.8, "num_ctx": 4096, "repeat_penalty": 1.05}

    def _glossary_lines(self, lines: Sequence[str]) -> str:
        # 只放這幾句真的出現的詞（全部放進去，Sakura 會把無關的詞亂套進譯文，例如「たくさん」→「笑死」）
        # 譯文給 Sakura 看簡體比較自然；最後輸出還是會轉回台灣用語並強制套用
        g = relevant_glossary(self.glossary, lines)
        # 人名佔位（names.py）也列進術語表，提醒模型原樣保留
        joined = " ".join(lines)
        g.update({ph: ph for _k, ph, _v in keep_names(self.glossary) if ph in joined})
        return "\n".join(f"{k}->{to_traditional(v, 't2s')}" for k, v in g.items())

    def _prompt(self, lines: Sequence[str], context: Sequence[tuple[str, str]]) -> str:
        parts = []
        # B2：直播標題當背景，只放在前文區（E25：給辨識當提示詞會變差）
        topic = self.topic if self.cfg.get("title_context") else ""
        if context or topic:
            history = "\n".join(to_traditional(t, "t2s") for _s, t in context if t)
            if topic:
                history = f"（直播标题：{topic}）" + ("\n" + history if history else "")
            parts.append(f"历史翻译：{history}")
        parts.append("参考以下术语表（可为空，格式为src->dst #备注）：")
        parts.append(self._glossary_lines(lines))
        parts.append("根据以上术语表的对应关系和备注，结合历史剧情和上下文，将下面的文本从日文翻译成简体中文：")
        parts.append("\n".join(ln.replace("\n", " ") for ln in lines))
        return "\n".join(parts)

    def translate(self, text: str, context: Sequence[tuple[str, str]] = (), lang: str = "ja") -> str:
        # 保留原文的人名先換成羅馬字佔位，否則會被音譯（ウタノ→烏塔諾，names.py）
        text, used = protect(text, keep_names(self.glossary))
        raw = self.chat(SAKURA_SYSTEM, self._prompt([text], context))
        raw = _THINK_RE.sub("", raw).strip()
        # 單句：模型偶爾會換行，合併成一行
        raw = " ".join(ln.strip() for ln in raw.splitlines() if ln.strip())
        return restore(postprocess(strip_leak(raw), self.opencc, self.glossary), used)

    def translate_batch(self, lines: Sequence[str], context: Sequence[tuple[str, str]] = (),
                        lang: str = "ja") -> list[str]:
        if not lines:
            return []
        names = keep_names(self.glossary)
        prot = [protect(ln, names) for ln in lines]
        raw = _THINK_RE.sub("", self.chat(SAKURA_SYSTEM, self._prompt([p for p, _u in prot], context))).strip()
        # 外洩的提示詞常自成一行（術語表、說明）：先切掉，避免行數對不上或混進字幕
        out_lines = [strip_leak(ln).strip() for ln in raw.splitlines()]
        out_lines = [ln for ln in out_lines if ln]
        if len(out_lines) != len(lines):
            # 行數對不上就逐句翻，確保字幕時間軸正確
            ctx = list(context)
            result = []
            for ln in lines:
                t = self.translate(ln, ctx[-4:])
                ctx.append((ln, t))
                result.append(t)
            return result
        return [restore(postprocess(t, self.opencc, self.glossary), u) for t, (_p, u) in zip(out_lines, prot)]
