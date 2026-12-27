"""過濾 Whisper 在靜音、背景音樂時常見的幻聽輸出。"""
from __future__ import annotations

import re

# Whisper 日文常見幻聽（訓練資料裡影片結尾字幕）
HALLUCINATIONS = [
    "ご視聴ありがとうございました",
    "ご視聴ありがとうございます",
    "チャンネル登録",
    "最後までご視聴",
    "おやすみなさい。",
    "字幕",
    "お疲れ様でした。",
    "次回もお楽しみに",
    "次回予告",
    "ご清聴ありがとうございました",
    "Thank you for watching",
    "Thanks for watching",
    "Please subscribe",
    "Subtitles by",
    "Amara.org",
    "字幕作成者",
]

# 只有片尾才會出現的客套話；「字幕、おやすみなさい」這種平常會講的不算
_OUTRO = ("ご視聴ありがとうございました", "ご視聴ありがとうございます", "チャンネル登録", "最後までご視聴", "次回もお楽しみに",
          "ご清聴ありがとうございました")

_REPEAT_RE = re.compile(r"(\D{1,6}?)\1{4,}")  # 不動數字，例如 1000000


def collapse_repeats(text: str) -> str:
    """「あああああああ」「はいはいはいはいはい」這種重複，縮成三次。"""
    return _REPEAT_RE.sub(lambda m: m.group(1) * 3, text)


def is_hallucination(text: str) -> bool:
    t = text.strip()
    if not t:
        return True
    if re.fullmatch(r"[\s\W_]+", t):
        return True
    # 伴奏段落固定冒出「🐯 Sound Hodori … Instagram & Twitter ホドリ」（12-24 使用者標記，一首歌出現 9 次）
    if re.search(r"ホドリ|Hodori|호돌이", t) and re.search(r"Instagram|Twitter|Sound|사운드", t):
        return True
    # 間奏時的「※この動画は、…の字幕を使用しています」（12-25）：主播不會唸出「※」
    if t.startswith("※") and re.search(r"動画|字幕|チャンネル", t):
        return True
    if re.fullmatch(r"(?:(?:Intro|Outro|Background)\s*Music[\s.♪]*)+", t, re.I):
        return True
    for h in HALLUCINATIONS:
        if h in t and len(t) <= len(h) + 6:
            return True
    # 兩句以上的片尾客套話連在一起（「ご視聴ありがとうございました!チャンネル登録よろしくね!」，12-24 配樂段，E236）
    parts = [p for p in re.split(r"[。！!？?\s]+", t) if p]
    return len(parts) >= 2 and all(any(h in p and len(p) <= len(h) + 6 for h in _OUTRO) for p in parts)


# 句子看起來還沒講完的結尾（日文接續助詞、英文連接詞），遇到時多等一下再切句
_JA_CONT = re.compile(r"(て|で|けど|けれど|けども|から|ので|のに|し|たら|ば|って|ながら|とか|けど|が|けれども|んで|ちゃって|だけど|でも|それで|あと)[ぇえーっ…]*$")
_EN_CONT = re.compile(
    r"(,|\b(and|but|so|because|or|the|a|an|to|of|that|with|if|when|which|who|like|is|are|was|i|we|you|my|your|in|on|for))\s*$",
    re.I)


# 助詞後面接語氣詞（「今回のね」「それはさ」「私がね」）通常是講到一半的填充，不是句尾
_JA_MID_FILLER = re.compile(r"(の|は|が|を|に|で|と|も|へ|から|けど|って)[ねさ][ぇえーっ…]*$")


def looks_incomplete(text: str, lang: str) -> bool:
    # Whisper 用「…」表示話被切斷（例：「爆音上映会アルバ…」），一定是沒講完
    if text.strip().endswith(("…", "...")):
        return True
    t = text.strip().rstrip("…").strip()
    if not t or t[-1] in "。！？!?.":
        return False
    if lang == "en":
        return bool(_EN_CONT.search(t))
    return bool(_JA_CONT.search(t) or _JA_MID_FILLER.search(t))


def clean_text(text: str) -> str:
    text = collapse_repeats(text.strip())
    return re.sub(r"\s+", " ", text)
