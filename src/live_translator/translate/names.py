"""詞彙表裡「保留原文」的人名（例：ウタノ→ウタノ）在翻譯時的保護。

Sakura 會把假名人名自己音譯（ウタノ→烏塔諾、ユニ→尤妮），術語表寫「ウタノ->ウタノ」也擋不住（11-25 實測）。
改成翻譯前把這些詞換成羅馬字佔位（UTANO），模型會原樣保留；翻譯後再換回詞彙表的譯文。
只處理「譯文含假名」且「原文全是假名」的詞；前後緊接著片假名時不換（ウタノン、ウタノコ 這類別的詞）。
（譯文是英文的假名詞，例 ビーパス→B-PASS，不用這招：術語表就擋得住；直接換成英文反而讓「スパチャありがとう」
變成「SC謝謝！」，11-26 E84 實測後拿掉。）
"""
from __future__ import annotations

import re

_KANA = {
    "ア": "a", "イ": "i", "ウ": "u", "エ": "e", "オ": "o",
    "カ": "ka", "キ": "ki", "ク": "ku", "ケ": "ke", "コ": "ko",
    "ガ": "ga", "ギ": "gi", "グ": "gu", "ゲ": "ge", "ゴ": "go",
    "サ": "sa", "シ": "shi", "ス": "su", "セ": "se", "ソ": "so",
    "ザ": "za", "ジ": "ji", "ズ": "zu", "ゼ": "ze", "ゾ": "zo",
    "タ": "ta", "チ": "chi", "ツ": "tsu", "テ": "te", "ト": "to",
    "ダ": "da", "ヂ": "ji", "ヅ": "zu", "デ": "de", "ド": "do",
    "ナ": "na", "ニ": "ni", "ヌ": "nu", "ネ": "ne", "ノ": "no",
    "ハ": "ha", "ヒ": "hi", "フ": "fu", "ヘ": "he", "ホ": "ho",
    "バ": "ba", "ビ": "bi", "ブ": "bu", "ベ": "be", "ボ": "bo",
    "パ": "pa", "ピ": "pi", "プ": "pu", "ペ": "pe", "ポ": "po",
    "マ": "ma", "ミ": "mi", "ム": "mu", "メ": "me", "モ": "mo",
    "ヤ": "ya", "ユ": "yu", "ヨ": "yo",
    "ラ": "ra", "リ": "ri", "ル": "ru", "レ": "re", "ロ": "ro",
    "ワ": "wa", "ヲ": "o", "ン": "n", "ヴ": "vu",
    "ァ": "a", "ィ": "i", "ゥ": "u", "ェ": "e", "ォ": "o",
}
_SMALL_Y = {"ャ": "ya", "ュ": "yu", "ョ": "yo"}
_KANA_ONLY = re.compile(r"^[ぁ-ゖァ-ヺー]+$")
_HAS_KANA = re.compile(r"[ぁ-ゖァ-ヺ]")
_KATA_NEAR = "ァ-ヺー"


def romaji(term: str) -> str:
    """假名轉大寫羅馬字（只用來當佔位，不求完全正確）。"""
    kata = "".join(chr(ord(c) + 0x60) if "ぁ" <= c <= "ゖ" else c for c in term)
    out, double = "", False
    for c in kata:
        if c == "ッ":
            double = True
            continue
        if c in _SMALL_Y and out:
            out = (out[:-1] if out.endswith("i") else out) + _SMALL_Y[c]
            continue
        if c == "ー":
            out += out[-1:] if out else ""
            continue
        r = _KANA.get(c, "")
        if double and r:
            r = r[0] + r
        double = False
        out += r
    return out.upper()


def keep_names(glossary: dict[str, str]) -> list[tuple[str, str, str]]:
    """(原文, 佔位, 譯文)：譯文含假名、原文全是假名的詞，長的在前。"""
    out = []
    for k, v in (glossary or {}).items():
        if k and v and _KANA_ONLY.match(k) and _HAS_KANA.search(v) and len(romaji(k)) >= 2:
            out.append((k, romaji(k), v))
    return sorted(out, key=lambda x: -len(x[0]))


def protect(text: str, names: list[tuple[str, str, str]]) -> tuple[str, list[tuple[str, str]]]:
    """把人名換成佔位。回傳 (新原文, [(佔位, 譯文)…])。"""
    used = []
    for k, ph, v in names:
        pat = re.compile(rf"(?<![{_KATA_NEAR}]){re.escape(k)}(?![{_KATA_NEAR}])")
        if pat.search(text):
            text = pat.sub(ph, text)
            used.append((ph, v))
    return text, used


def restore(text: str, used: list[tuple[str, str]]) -> str:
    """把佔位換回譯文（模型偶爾改大小寫，例 Utano）。"""
    for ph, v in used:
        text = re.sub(re.escape(ph), v, text, flags=re.IGNORECASE)
    return text
