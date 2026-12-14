"""口頭禪（語癖）處理：翻譯前去掉日文語助詞，翻譯後去掉中文的「呃、嗯、那個」與「——」。

使用者回饋：「恩、啊、那個」不需要翻出來，「——」太常出現。
- 只去掉「獨立」的語助詞（前後是標點或句首）；「あの人」「その子」「好難啊」這種有意義的不動。
- 畫面上的日文原文不變，只影響送去翻譯的文字與譯文。
"""
from __future__ import annotations

import re

# 日文：句首或標點後、而且後面接標點／長音的語助詞
_JA_FILLER = re.compile(
    r"(?:(?<=^)|(?<=[、。！？!?\s…]))"
    r"(?:えーっと|えーと|ええと|えっと|えー+|ええ(?=[、…])|あのー+|あの(?=[、，\s…])|そのー+|その(?=[、，\s…])"
    r"|なんか(?=[、，\s…])|まあ(?=[、，\s])|んー+|うーん+|うん(?=[、\s])|ん+っ?(?=[、。…！？!?]|$)|はい(?=[、])|こう(?=[、]))"
    r"[ー〜、，\s…]*"
)
_JA_LONE = {"で", "あ", "え", "お", "じゃあ", "じゃ", "はい", "うん", "あっ", "で、えと", "それで"}
_JA_ONLY_PUNCT = re.compile(r"^[\s、。！？!?…ー〜・,.]*$")

# 中文：獨立的語助詞（句首或標點後，後面接標點、破折號或結尾）
_ZH_FILLER = re.compile(
    r"(?:(?<=^)|(?<=[，。！？、…；\s]))"
    r"(?:呃+|嗯+|欸+|誒+|額+|唔+|哎+|嘛|啊+|那個|這個嘛|就是說|怎麼說呢)"
    r"(?:[——…～~，、\s]+|(?=[。！？])|$)"
)
_DASH = re.compile(r"—+|─+|－{2,}")
_EMPH_DASH = re.compile(r"(?<=[超好很太真最非特巨])(?:—+|─+|－{2,}|～+|~+)(?=[一-鿿])")


def strip_ja_fillers(text: str) -> str:
    """送去翻譯前，去掉日文口頭禪。整句都是口頭禪時回傳空字串。"""
    out = text
    for _ in range(3):  # 「えー、えっと、あの、」連續出現
        new = _JA_FILLER.sub("", out)
        if new == out:
            break
        out = new
    out = out.lstrip("、，。 ")
    if _JA_ONLY_PUNCT.match(out):
        return ""
    # 只剩「で、」「あ、」這種接續詞／感嘆詞，也當成沒有內容
    if re.sub(r"[\s、。！？!?…ー〜]", "", out) in _JA_LONE:
        return ""
    return out


def strip_zh_fillers(text: str) -> str:
    """翻譯後，去掉中文口頭禪，並把「——」換成逗號（句尾則刪掉）。"""
    out = text
    for _ in range(3):
        new = _ZH_FILLER.sub("", out)
        if new == out:
            break
        out = new
    # 拉長音的強調（めーちゃくちゃ → 超——級）：程度副詞後面的破折號直接拿掉，換成逗號會變成「我超，級大獲全勝了」（I23）
    out = _EMPH_DASH.sub("", out)
    out = _DASH.sub("，", out)
    out = re.sub(r"，\s*([，。！？…])", r"\1", out)   # 「，。」→「。」
    out = re.sub(r"[，、]{2,}", "，", out)
    out = re.sub(r"。{2,}", "。", out)   # 句尾的「嗯。」拿掉後剩下「吧。。」（I23）
    # 口頭禪拿掉後殘留的標點（E145）：「拜託了。！」→「拜託了。」、「是嗎？。」→「是嗎？」、句首的「！」
    out = re.sub(r"([。，、])\s*[！？]+", r"\1", out)
    out = re.sub(r"([！？])\s*[。，、]+", r"\1", out)
    out = re.sub(r"，+$", "", out.strip())
    out = out.lstrip("，、。 ").strip()
    return out.lstrip("！？，、。 ") or out


# 直播聽譯專用的用詞（E140）：Sakura 用視覺小說訓練，會把「わし、のじゃ」口吻譯成「老夫、老朽」、先輩譯成「學姐」；
# 五組人工字幕（56 部）從來不這樣寫，一律是「我」「前輩」。遊戲畫面翻譯不套用（角色真的可能是老爺爺、學姐）。
_SENPAI = re.compile(r"學姐|學姊|學長")
# 「咱」「吶」人工字幕也是 0 次（E148）；「吶喊」不動，所以另外處理
_LIVE_TERMS = (("老夫", "我"), ("老朽", "我"), ("咱們", "我們"), ("咱", "我"),
               ("請多多關照", "請多多指教"), ("請多關照", "請多多指教"))


def live_wording(source: str, target: str, keep: tuple[str, ...] | list[str] = ()) -> str:
    """直播譯文的用詞調整。keep：詞彙表指定的譯文，裡面有的詞不改。"""
    def kept(w: str) -> bool:
        return any(w in k for k in keep)

    out = target or ""
    for a, b in _LIVE_TERMS:
        if a in out and not kept(a):
            out = out.replace(a, b)
    out = re.sub(r"吶(?!喊)", "欸", out)
    if "先輩" in (source or ""):
        out = _SENPAI.sub(lambda m: m.group() if kept(m.group()) else "前輩", out)
    return out
