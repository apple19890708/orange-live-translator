"""SakuraLLM（Sakura-GalTransl）日翻中專用模型，透過 Ollama 執行。

依官方 v3 模板組提示詞：歷史翻譯 + 術語表（src->dst）+ 原文。輸出是簡體，後處理再轉台灣正體。
只支援日文；其他語言請用一般模型（見 router.py）。
"""
from __future__ import annotations

import re
from typing import Sequence

from .base import glossary_for, relevant_glossary
from .hymt import _PUNCT, strayed
from .names import _KANA_ONLY, keep_names, protect, restore, romaji
from .ollama import OllamaTranslator
from .postprocess import _THINK_RE, postprocess, to_traditional

SAKURA_SYSTEM = (
    "你是一个视觉小说翻译模型，可以通顺地使用给定的术语表以指定的风格将日文翻译成简体中文，"
    "并联系上下文正确使用人称代词，注意不要混淆使役态和被动态的主语和宾语，"
    "不要擅自添加原文中没有的特殊符号，也不要擅自增加或减少换行。"
)


# 模型偶爾把提示詞接在譯文後面（11-26 使用者看到「…嘛。[笑] 參考以下術語表（可為空，格式為src->dst #備註）： 事故」）
_LEAK = re.compile(r"\s*(?:\[笑\]\s*)?(?:参考以下术语表|參考以下術語表|根据以上术语表|根據以上術語表|历史翻译：|歷史翻譯：|src->dst).*$")


_CLAUSE = re.compile(r"(?<=[!?！？。])")
CLAUSE_RESCUE = True  # E153 的開關（量測時關掉比較用）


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

    def _missed_terms(self, text: str, out: str) -> dict[str, str]:
        """原文有、譯文卻沒照詞彙表翻的詞（1.5B 不太聽術語表，例：アルバム→相簿）。"""
        terms, rest, missed = relevant_glossary(self.glossary, [text]), text, {}
        for k in sorted(terms, key=len, reverse=True):
            # 只出現在較長的詞裡面的不算（「キロメートル→公里」裡的「メートル→公尺」）
            if k in rest and terms[k] and k != terms[k] and terms[k] not in out:
                missed[k] = terms[k]
            rest = rest.replace(k, "\n")
        return missed

    def translate(self, text: str, context: Sequence[tuple[str, str]] = (), lang: str = "ja") -> str:
        terms = [v for k, v in self.glossary.items() if k and v and k in text]
        out = fix_latin_terms(self._translate_once(text, context), terms)
        if context and overlong(text, out):
            # 7B 偶爾也把前一句接在後面（E201）。只看長度：「抄了前句的字」多半是正常的前後呼應，重翻反而變差
            alt = fix_latin_terms(self._translate_once(text, ()), terms)
            if alt and len(alt) < len(out) and not too_short(text, alt):
                out = alt
        missed = self._missed_terms(text, out)
        if not missed or not out:
            return out
        # 7B 偶爾也沒照術語表翻（ホロドリ→「霍羅多利」，約每千句 1～2 句）：先把詞換成中文再翻一次，有變少才採用（E183）
        src = text
        for k in sorted(missed, key=len, reverse=True):
            src = src.replace(k, to_traditional(missed[k], "t2s"))
        alt = fix_latin_terms(self._translate_once(src, context), terms)
        if (alt and len(self._missed_terms(text, alt)) < len(missed)
                and not strayed(text, alt, context) and not too_short(text, alt)):
            return alt
        return self._by_placeholder(text, context, missed) or out

    def _by_placeholder(self, text: str, context: Sequence[tuple[str, str]], missed: dict[str, str]) -> str:
        """換成中文、英文再翻還是漏掉的假名詞（フランフラン→「弗朗(N=18)蘭(N=18)」「弗朗索瓦」）：
        換成全大寫羅馬字佔位再翻，翻完換回詞彙表的譯文（和 names.py 保留人名同一招）。佔位沒原樣出現就放棄，回傳空字串（E230）。"""
        names = [(k, romaji(k), v) for k, v in missed.items() if _KANA_ONLY.match(k) and len(romaji(k)) >= 4]
        src, used = protect(text, sorted(names, key=lambda x: -len(x[0])))
        if not used:
            return ""
        alt = self._translate_once(src, context)
        if any(not re.search(re.escape(ph), alt, re.I) for ph, _v in used):
            return ""
        alt = restore(alt, used)
        return "" if strayed(text, alt, context) or too_short(text, alt) else alt

    def _translate_once(self, text: str, context: Sequence[tuple[str, str]]) -> str:
        # 保留原文的人名先換成羅馬字佔位，否則會被音譯（ウタノ→烏塔諾，names.py）
        text, used = protect(text, keep_names(self.glossary))
        raw = self.chat(SAKURA_SYSTEM, self._prompt([text], context))
        raw = _THINK_RE.sub("", raw).strip()
        # 單句：模型偶爾會換行，合併成一行
        raw = " ".join(ln.strip() for ln in raw.splitlines() if ln.strip())
        return restore(postprocess(strip_leak(raw), self.opencc, glossary_for(self.glossary, text)), used)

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
        return [restore(postprocess(t, self.opencc, glossary_for(self.glossary, p)), u) for t, (p, u) in zip(out_lines, prot)]


SMALL_SYSTEM = (
    "你是一个轻小说翻译模型，可以流畅通顺地以日本轻小说的风格将日文翻译成简体中文，"
    "并联系上下文正确使用人称代词，不擅自添加原文中没有的代词。"
)
SMALL_ASK = "将下面的日文文本翻译成中文："


def overlong(source: str, target: str) -> bool:
    """譯文比原文長很多（中文通常比日文短）：多半是把前文也翻進來（E201）。"""
    return len(_PUNCT.sub("", target or "")) > 1.4 * len(_PUNCT.sub("", source or "")) + 4


def too_short(source: str, target: str) -> bool:
    """只翻出幾個字（「歌のライブイン台北遊びに来てくれる人は…」→「所以呢」）。標點不算；
    不到原文三成才算太短：三成以上的重翻沒有比較好（E140）。"""
    src, tgt = _PUNCT.sub("", source or ""), _PUNCT.sub("", target or "")
    return len(src) >= 8 and len(tgt) < len(src) * 0.3


def fix_latin_terms(text: str, terms: Sequence[str]) -> str:
    """詞彙表指定的英文詞，模型寫成別的大小寫或中間多空格（GeoGuessr→「GEO Guessr」）時改回來。"""
    for v in terms:
        if re.fullmatch(r"[A-Za-z][A-Za-z\- ]{3,}", v or "") and v not in text:
            pat = r"[\s\-]*".join(re.escape(c) for c in v if c.isalpha())
            text = re.sub(rf"(?<![A-Za-z]){pat}(?![A-Za-z])", v, text, flags=re.I)
    return text


class SakuraSmallTranslator(SakuraTranslator):
    """Sakura-1.5B-Qwen2.5-v1.0（8GB 以下的顯示卡用，E139）。提示詞照官方 v1.0 格式，和 GalTransl 不同：
    沿用 GalTransl 的格式會把直播標題翻進譯文。前文用多輪對話給，只給 2 句（4 句沒有比較好）。"""

    CONTEXT = 2

    def default_options(self) -> dict:
        # 官方建議 temperature 0.1、top_p 0.3、不加重複懲罰；直播的叫聲（わああ）會一直重複停不下來，所以加 1.05
        return {"temperature": 0.1, "top_p": 0.3, "repeat_penalty": 1.05, "num_ctx": 4096}

    def _messages(self, text: str, context: Sequence[tuple[str, str]]) -> list[dict]:
        out = [{"role": "system", "content": SMALL_SYSTEM}]
        for s, t in list(context)[-self.CONTEXT:]:
            if s and t:
                out += [{"role": "user", "content": SMALL_ASK + s},
                        {"role": "assistant", "content": to_traditional(t, "t2s")}]
        g = self._glossary_lines([text])
        ask = (f"根据以下术语表（可以为空）：\n{g}\n将下面的日文文本根据对应关系和备注翻译成中文：" if g else SMALL_ASK)
        return out + [{"role": "user", "content": ask + text}]

    def _once(self, text: str, context: Sequence[tuple[str, str]]) -> str:
        # 補救時原文的詞已經換成譯文（英文詞原樣），所以原文、譯文都要比對
        terms = [v for k, v in self.glossary.items() if k and v and (k in text or v in text)]
        text, used = protect(text.replace("\n", " "), keep_names(self.glossary))
        raw = _THINK_RE.sub("", self.chat_messages(self._messages(text, context))).strip()
        raw = " ".join(ln.strip() for ln in raw.splitlines() if ln.strip())
        out = restore(postprocess(strip_leak(raw), self.opencc, glossary_for(self.glossary, text)), used)
        return fix_latin_terms(out, terms)

    def _with_san(self, text: str) -> str:
        names = keep_names(self.glossary)
        src = text
        for k, _ph, _v in names:
            src = re.sub(rf"(?<![ァ-ヺー]){re.escape(k)}(?![ァ-ヺー]|さん|ちゃん|くん|様|先輩)", k + "さん", src)
        if src == text:
            return ""
        out = self._once(src, ())
        for _k, _ph, v in names:
            out = re.sub(rf"({re.escape(v)})(?:小姐|先生|桑)", r"\1", out)
        return out

    def _lost_names(self, text: str, out: str) -> int:
        """「照原文保留」的名字（ウタノ）有幾個沒出現在譯文裡；_missed_terms 不看這種詞。"""
        return sum(v not in out for _ph, v in protect(text, keep_names(self.glossary))[1])

    def translate(self, text: str, context: Sequence[tuple[str, str]] = (), lang: str = "ja") -> str:
        out = self._once(text, context)
        lost = self._lost_names(text, out)
        if lost:
            # 名字被譯成「她」：先不帶前文重翻，再試在名字後面加「さん」讓模型認得是人名（C08，E210）
            tries = [lambda: self._once(text, ())] if context else []
            for attempt in [*tries, lambda: self._with_san(text)]:
                alt = attempt()
                if alt and not too_short(text, alt) and self._lost_names(text, alt) < lost:
                    out = alt
                    break
        # 和 Hy-MT2 一樣偶爾會把前文也翻進來（E138 的檢查），或只吐幾個字漏掉整句：不帶前文重翻一次
        if context and (strayed(text, out, context) or too_short(text, out)):
            alt = self._once(text, ())
            if alt and not too_short(text, alt) and (not strayed(text, alt, context) or len(alt) < len(out)):
                out = alt
        missed = self._missed_terms(text, out)
        if missed and out:
            # 先把詞換成中文再翻，模型就會照抄
            src = text
            for k in sorted(missed, key=len, reverse=True):
                src = src.replace(k, to_traditional(missed[k], "t2s"))
            alt = self._once(src, context)
            if (alt and len(self._missed_terms(text, alt)) < len(missed)
                    and not strayed(text, alt, context) and not too_short(text, alt)):
                return alt
            # 還是漏：長句裡 1.5B 會把詞和前後的字黏在一起理解（C20「人骨パチパチ」→「送人骨」），
            # 把句子在句末標點切開、逐小句翻（E153）
            alt = self._by_clause(text, context) if CLAUSE_RESCUE else ""
            if (alt and len(self._missed_terms(text, alt)) < len(missed)
                    and not strayed(text, alt, context) and not too_short(text, alt)):
                return alt
        return out

    def _by_clause(self, text: str, context: Sequence[tuple[str, str]]) -> str:
        """在 ！？。 後面切成小句，逐句翻再接起來；只有一句就不做（回傳空字串）。"""
        parts = [p for p in _CLAUSE.split(text) if p.strip()]
        if len(parts) < 2:
            return ""
        ctx, out = list(context), []
        for p in parts:
            t = self._once(p, ctx)
            if not t:
                return ""
            out.append(t)
            ctx.append((p, t))
        return "".join(out)

    def translate_batch(self, lines: Sequence[str], context: Sequence[tuple[str, str]] = (),
                        lang: str = "ja") -> list[str]:
        # 一句約 0.1 秒，逐句翻就夠快；一次多行沒有量過，行數也容易對不上
        ctx, out = list(context), []
        for ln in lines:
            out.append(self.translate(ln, ctx, lang))
            ctx.append((ln, out[-1]))
        return out
