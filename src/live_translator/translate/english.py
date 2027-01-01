"""英文原文的常用說法對照（自動詞彙表的 english_terms 段落），只在翻英文時放進提示詞，日文翻譯不受影響（E265）。

比對時不分大小寫、整個單字才算（raid 不會中 raider，複數 raids 會中），較長的說法優先（「yap stream」中了就不再列「stream」）。"""
from __future__ import annotations

import re

# 這些字常是一般意思，前後符合才當成直播用語
_ONLY_WHEN = {
    # 叫觀眾：「Chat, …」「…, chat」「read chat」；「let's chat」「chat with」是聊天
    "chat": r"(?:^|[.!?,]\s*|\b(?:hey|hi|hello|guys|okay|ok|thanks|thank you|sorry|read|reading|ask|see|my|the|in)\s+)chat\b(?!\s+(?:with|about|to|room|gpt|log))|,\s*chat\b",
    # 人才會情緒失控；電腦、遊戲是當機
    "crashed out": r"\b(?:i|he|she|we|they|you|chat)\s+(?:\w+\s+)?crashed out\b(?!\s+of)",
    # 「My aim is off」是瞄準；「my aim in life」是目標
    "my aim": r"\bmy aim\b(?!\s+(?:in|for|with)\b)",
}


class EnglishTerms:
    def __init__(self, terms: dict[str, str] | None):
        self.terms = []
        for k, v in sorted((terms or {}).items(), key=lambda x: -len(str(x[0]))):
            k = str(k).strip()
            body = r"\s+".join(map(re.escape, k.split()))
            pat = _ONLY_WHEN.get(k.lower()) or rf"(?<![A-Za-z]){body}s?(?![A-Za-z])"
            self.terms.append((k, str(v), re.compile(pat, re.I)))

    def find(self, text: str) -> dict[str, str]:
        """這句用到的說法 → 譯文。"""
        text = text.replace("’", "'")
        out: dict[str, str] = {}
        used: list[tuple[int, int]] = []
        for k, v, pat in self.terms:
            for m in pat.finditer(text):
                if not any(a < m.end() and m.start() < b for a, b in used):
                    used.append(m.span())
                    out[k] = v
        return out
