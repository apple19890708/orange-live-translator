"""翻譯後處理：清理模型輸出、簡轉繁（台灣用語）、詞彙表強制替換。"""
from __future__ import annotations

import re
from functools import lru_cache

_THINK_RE = re.compile(r"<think>.*?</think>", re.S)
_PREFIX_RE = re.compile(r"^\s*(譯文|翻譯|中文|翻译|译文|目前這句|目前这句|當前句子)\s*[:：]\s*")


@lru_cache(maxsize=4)
def _opencc(conf: str):
    import opencc

    return opencc.OpenCC(conf)


def clean_output(text: str) -> str:
    text = _THINK_RE.sub("", text).strip()
    # 只取第一段，避免模型多話附上解釋
    text = text.split("\n\n")[0].strip()
    lines = [ln for ln in text.splitlines() if ln.strip()]
    text = lines[0] if len(lines) == 1 else " ".join(lines)
    text = _PREFIX_RE.sub("", text)
    if len(text) >= 2 and text[0] in "「\"“" and text[-1] in "」\"”":
        text = text[1:-1]
    return text.strip()


def to_traditional(text: str, conf: str | None) -> str:
    if not conf or not text:
        return text
    return _opencc(conf).convert(text)


# OpenCC s2twp 的台灣用語轉換偶爾轉錯，轉完再修正
# 「大乱斗的」會被斷詞成「斗的」而轉成「大亂斗的」（11-27，I23 スマブラ→明星大亂鬥）
# 「質量」是對岸說法，台灣說「品質」（12-03，基準譯文「質量真不錯」「質量很不錯」）
_TW_FIXES = {"釋出會": "發表會", "釋出了新": "發表了新", "大亂斗": "大亂鬥", "質量": "品質",
             # 12-05～12-06 夜間 E127／E129：掃描基準譯文，人工字幕都不用的對岸說法
             "攝像頭": "鏡頭", "略縮圖": "縮圖", "縮略圖": "縮圖", "公交車": "公車",
             "玩意兒": "東西", "熒光": "螢光", "運營": "營運", "點贊": "按讚", "酸奶": "優格",
             # 「互相冲突」被斷成「相冲」而轉成「互相沖突」（12-07，E132）；「沖突」不是台灣用字
             "沖突": "衝突",
             # 12-10 夜間 E135：s2twp 把「类型」轉成資訊用語「型別」（基準譯文「這種型別」「動畫型別的服裝」）；
             # 「看完电影后」被斷成「影后」（最佳女主角）而沒轉成「後」
             "型別": "類型", "電影后": "電影後",
             # 12-13 夜間 E140：1.5B／7B 的基準譯文有、人工字幕從不用的對岸說法
             "報道": "報導", "西紅柿": "番茄", "金槍魚": "鮪魚", "芝士": "起司", "零花錢": "零用錢",
             "早上好": "早安", "粘": "黏",
             # 12-14 E148：基準譯文常見、人工字幕 0 次（賬號 108 句、谷歌 21 句）
             "賬": "帳", "谷歌": "Google"}
# 「想象」台灣寫「想像」（E148）；「理想象徵、夢想象牙塔」這種跨詞的不動
_XIANG_RE = re.compile(r"(?<![夢理思構幻妄聯])想象(?![徵牙棋群])")
# OpenCC 遇到「精華里、推特里」這類沒收錄的詞不會轉「裡」（E148）；「公里、里昂、拿坡里」不能動，所以只列確定的詞
_LI_RE = re.compile(r"(精華|推特|演唱會|畫面|飲料|部落格|東西|hololive)里(?![亞奧昂])", re.IGNORECASE)
# 對岸引號 “…” → 台灣引號 「…」（E148）
_QUOTE_RE = re.compile(r"“([^“”]*)”")
# 「讚」：OpenCC 把「赞」一律轉成「贊」；「贊助、贊成、贊同」才是「贊」（E140）
_ZAN_RE = re.compile(r"贊(?!助|成|同|許|否)")
# 語助詞「咯」台灣寫「囉」；「咯咯笑」是狀聲詞，不動（E140）
_LO_RE = re.compile(r"(?<!咯)咯(?=[，。！？～…、\s]|$)")
# 「10天后」：數字把「天后」和前面隔開，OpenCC 當成「天后（媽祖、歌唱天后）」不轉（12-10，E135）
_DAYS_AFTER_RE = re.compile(r"(?<=[0-9０-９一二兩三四五六七八九十百幾])天后")
# 「日元」→「日圓」：後面接「素、氣、旦」時是「節日元素、假日元氣」，不動（E127）
_RIYUAN_RE = re.compile(r"日元(?![素氣旦宵老首帥])")


# OpenCC 有時把副詞「只」轉成量詞「隻」（只有→隻有）。前面是數字、這、那、每時是真的量詞，不動。
_ZHI_RE = re.compile(r"(?<![一二兩三四五六七八九十百幾每這那半單0-9])隻(?=有|是|要|能|好|會|不過|剩|差|需|想|在|看|說|顧)")
# 「這隻／那隻」後面直接接「能、要、需、剩」幾乎都是「只能、只要」（基準譯文「這隻能用心眼看」「那隻要知道」，12-03）；
# 「這隻是／這隻好可愛」可能真的是指一隻動物，不動
_ZHI_DEMO_RE = re.compile(r"(?<=[這那])隻(?=能|要|需|剩)")


# 輸入已經是繁體時，s2twp 會把「干擾、干預、干涉」轉成「幹…」（參考 jt-live-whisper 的保護清單）
_GAN_RE = re.compile(r"幹(?=擾|預|涉)")


def fix_tw_terms(text: str) -> str:
    for a, b in _TW_FIXES.items():
        text = text.replace(a, b)
    text = _RIYUAN_RE.sub("日圓", text)
    text = _XIANG_RE.sub("想像", text)
    text = _LI_RE.sub(r"\1裡", text)
    text = _QUOTE_RE.sub(r"「\1」", text)
    text = _LO_RE.sub("囉", _ZAN_RE.sub("讚", text))
    text = _DAYS_AFTER_RE.sub("天後", text)
    text = _GAN_RE.sub("干", text)
    # 台灣字幕慣用「台」（台北、台上、台灣），OpenCC 會轉成正式寫法「臺」
    text = text.replace("臺", "台")
    # 語助詞照台灣寫法：「哦」→「喔」、「誒」→「欸」（E106：四組人工字幕「哦」每千字 0～0.1、「喔」1.2～11.9）
    text = text.replace("哦", "喔").replace("誒", "欸")
    return _ZHI_DEMO_RE.sub("只", _ZHI_RE.sub("只", text))


def apply_glossary(text: str, glossary: dict[str, str]) -> str:
    """模型偶爾會把原文詞直接留著，這裡補換掉。"""
    for src, dst in glossary.items():
        if src and src in text:
            text = text.replace(src, dst)
    return text


def postprocess(text: str, opencc_conf: str | None, glossary: dict[str, str]) -> str:
    text = clean_output(text)
    text = fix_tw_terms(to_traditional(text, opencc_conf))
    from .fillers import strip_zh_fillers

    text = strip_zh_fillers(text)
    # 詞彙表譯文本身是繁體，轉換後再套用，避免被 OpenCC 改掉
    return apply_glossary(text, glossary)
