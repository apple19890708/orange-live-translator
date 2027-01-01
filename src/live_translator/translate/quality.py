"""譯文品質檢查：抓出明顯壞掉的譯文，讓翻譯工作執行緒重翻。

1. 吐出提示詞（I15）：Sakura 在「前文裡已經有同一句」時，會把整段歷史譯文和提示詞
   （「參考以下術語表…翻譯成簡體中文：」）當成譯文輸出。
2. 殘留日文假名：不認得的片假名（ジューツー）原樣留下。
3. 殘留羅馬拼音：句子被切在詞中間時，碎片（ますー → masu）被拼成羅馬字。
4. 把前文也翻進來（英文，Hy-MT2-1.8B）：譯文出現「【背景資訊】」，或長度遠超過原文應有的長度。
"""
from __future__ import annotations

import re
import unicodedata
from typing import Sequence

# Sakura 官方模板裡的字（簡體與轉換後的繁體都要抓）
_LEAK_MARKERS = ("术语表", "術語表", "历史翻译", "歷史翻譯", "翻译成简体", "翻譯成簡體",
                 "src->dst", "历史剧情", "歷史劇情",
                 # Hy-MT 官方前文格式
                 "背景信息", "背景資訊", "待翻译文本", "待翻譯文字", "待翻譯文本")
_KANA = re.compile(r"[ぁ-ゖァ-ヺ]{2,}")
_LATIN_WORD = re.compile(r"[A-Za-z]{3,}")
_LATIN_ANY = re.compile(r"[A-Za-z]")


def normalize_source(text: str) -> str:
    """比對「同一句原文」用：全形半形統一、去掉空白。"""
    return re.sub(r"\s+", "", unicodedata.normalize("NFKC", text or ""))


def leaked_prompt(target: str, context: Sequence[tuple[str, str]] = ()) -> bool:
    """譯文裡有提示詞，或抄了兩句以上的前文譯文。"""
    t = target or ""
    if any(m in t for m in _LEAK_MARKERS):
        return True
    # 同一句前文譯文重複出現也算兩次：只算不同的前文（12-03 E122）精聽翻譯調校組反而低 0.5，不採用
    copied = sum(1 for _s, ct in context if ct and len(ct) >= 4 and ct in t)
    return copied >= 2


def too_long(target: str, source: str) -> bool:
    """英文原文：中文譯文的字數通常是英文字母數的 3～5 成；超過 1 倍（且至少 20 字）多半是把前文也翻進來了。
    日文原文：譯文 ≥ 40 字且超過原文 2.5 倍，是編造或重複（E128）。"""
    src = source or ""
    t = re.sub(r"\s", "", target or "")
    letters = len(_LATIN_ANY.findall(src))
    if letters < 0.6 * max(1, len(re.sub(r"\s", "", src))):
        # 日文為主：中文譯文通常比原文短；超過 2.5 倍（且至少 40 字）是編造或重複（12-05 E128，I26）
        return len(t) >= 40 and len(t) > 2.5 * len(re.sub(r"\s", "", src))
    # 照原文保留的名字（Elizabeth Rose Bloodflame）不算進長度，不然自我介紹會被當成太長（E265）
    left = [w.lower() for w in _LATIN_WORD.findall(src)]
    for w in _LATIN_WORD.findall(target or ""):
        if w.lower() in left:
            left.remove(w.lower())
            t = t.replace(w, "", 1)
    return len(t) >= 20 and len(t) > 1.0 * letters


def leftover_kana(target: str) -> bool:
    return bool(_KANA.search(target or ""))


# 日文音節組成的小寫字（masu、desu、adio）：句子被切在詞中間時，碎片被拼成羅馬字。
# 英文歌名、專有名詞（Shout、Breaker、Macross）是正確的譯法，不能當成問題（實測一起重翻會讓 chrF 26.5→25.3）。
_ROMAJI = re.compile(r"(?:(?:[kgsztdnhbpmrfj]|sh|ch|ts|ky|gy|ny|hy|my|ry|by|py)?[aiueo]|n)+")


def leftover_romaji(target: str, source: str) -> bool:
    """譯文冒出原文沒有的、日文音節拼成的小寫羅馬字（原文別處有英文也要查：「ますー。Amazon等で…」→ masu，E210）。"""
    src = (source or "").lower()
    return any(len(w) >= 4 and w.islower() and w not in src and _ROMAJI.fullmatch(w)
               for w in _LATIN_WORD.findall(target or ""))


_HANGUL = re.compile(r"[가-힣ᄀ-ᇿㄱ-ㆎ]")


def leftover_hangul(target: str, source: str) -> bool:
    """原文沒有韓文，譯文卻冒出韓文字母（ディテイク → 「디테이크」，E195）。"""
    return bool(_HANGUL.search(target or "")) and not _HANGUL.search(source or "")


_ZH_DIGIT = {c: i for i, c in enumerate("零一二三四五六七八九")} | {"〇": 0, "兩": 2, "倆": 2, "两": 2}
_ZH_UNIT = {"十": 10, "百": 100, "千": 1000}
_ZH_NUM = re.compile("[零〇一二兩两倆三四五六七八九十百千]+")
_NUM = re.compile(r"(?<![A-Za-z\d.])\d+(?:\.\d+)?")


def _zh_number(m: "re.Match[str]") -> str:
    s = m.group()
    if not any(c in _ZH_UNIT for c in s):
        return "".join(str(_ZH_DIGIT[c]) for c in s)
    total = cur = 0
    for c in s:
        if c in _ZH_DIGIT:
            cur = _ZH_DIGIT[c]
        else:
            total, cur = total + (cur or 1) * _ZH_UNIT[c], 0
    return str(total + cur)


def _core(n: str) -> str:
    """比對用：去掉小數點與前後的 0（「2万5000」可以譯成「2.5萬」）。"""
    return n.replace(".", "").strip("0")


def wrong_numbers(target: str, source: str) -> list[str]:
    """原文有、譯文卻找不到的數字（「40%オフ」→「打8折」、「4.0」→「5.0」，E198）。寧可漏抓，不要誤抓：
    1、0、「2、3人」這種概數、英文字後面的數字不檢查；24 小時制、折扣、國字數字都算對。"""
    src = unicodedata.normalize("NFKC", source or "").replace(",", "")
    src = re.sub(r"\d+(?:[、~〜\-]\d+)+", " ", src)
    nums = [m for m in _NUM.finditer(src) if _core(m.group()) not in ("", "1")]
    if not nums:
        return []
    raw = unicodedata.normalize("NFKC", target or "").replace(",", "")
    have = [_core(x) for x in re.findall(r"\d+(?:\.\d+)?", raw)]
    have += [_core(x) for x in re.findall(r"\d+(?:\.\d+)?", _ZH_NUM.sub(_zh_number, raw))]
    missing = []
    for m in nums:
        n, after = m.group(), src[m.end():m.end() + 5]
        ok = {_core(n)}
        if "." not in n:
            v = int(n)
            if after.startswith("時") and 12 < v <= 24:
                ok.add(_core(str(v - 12)))
            if after.startswith("%") and 0 < v < 100:
                ok.add(_core(str(100 - v)))    # 40%オフ → 6 折
            if after.startswith("割") and 0 < v < 10:
                ok.add(_core(str(10 - v)))     # 3割引 → 7 折
            if (v == 30 and after.startswith("分")) or v == 50:
                ok.add("半")
            if v == 2:
                ok |= {"雙", "又", "再"}
        if not any((o in raw) if not o.isdigit() else any(o in h for h in have) for o in ok if o):
            missing.append(n)
    return missing


def problems(target: str, source: str, context: Sequence[tuple[str, str]] = (),
             allowed: Sequence[str] = ()) -> list[str]:
    """回傳這句譯文的問題（空清單 = 沒問題）。allowed：詞彙表指定的譯文（可能刻意保留假名），檢查前先拿掉。"""
    for w in sorted(allowed, key=len, reverse=True):
        target = (target or "").replace(w, "")
    out = []
    if leaked_prompt(target, context) or too_long(target, source):
        out.append("leak")
    if leftover_kana(target):
        out.append("kana")
    if leftover_romaji(target, source):
        out.append("romaji")
    if leftover_hangul(target, source):
        out.append("hangul")
    return out
