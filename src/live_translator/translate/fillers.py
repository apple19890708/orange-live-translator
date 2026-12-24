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
# 「哎呀，」是日文「いやー」的直譯，人工字幕很少寫（E197）；整句只有「哎呀！」時不動。連續肯定「沒錯沒錯」台灣口語說「對對」
_ZH_AIYA = re.compile(r"(?:(?<=^)|(?<=[，。！？、…；\s]))(?:[哎唉]呀+)+[，、…～~\s]+(?=[^，。！？、…～~\s])")
_ZH_YES = re.compile(r"(?<!沒錯)沒錯沒錯(?!沒錯)")
_DASH = re.compile(r"—+|─+|－{2,}")
_EMPH_DASH = re.compile(r"(?<=[超好很太真最非特巨])(?:—+|─+|－{2,}|～+|~+)(?=[一-鿿])")


# 兔田佩克拉的語尾「ぺこ」：模型會當成人名（「まだ早いぺこ」→「還太早了佩克拉」）。送翻前拿掉，譯完照人工字幕補「佩可」（E203）。
# ぺこら、ぺこちゃん、はらぺこ、ぺこぺこ、ぺこあらぺこ 不是語尾，不動
_PEKO = re.compile(r"(?<=[ぁ-んァ-ヶー一-鿿])(?<!はら)(?<!腹)(?<!なか)(?<!ぺこ)(?<!ペコ)(?<!あら)(?:ぺこ|ペコ)"
                   r"(?:だ(?=けど|から|し|が)|(?=です|だ|か|よ|ね|な|って|けど|から|し|[\s、。！？!?…ー〜～」』]|$)(?!ー[らラ]))")
_PEKO_END = re.compile(_PEKO.pattern + r"(?:です)?[かなねよ]?[ー〜～\s。！？!?…」』]*$")
_SENT = re.compile(r"[^。！？!?…]*[。！？!?…]*")


def add_tail(source: str, target: str) -> str:
    """原文某一句以「ぺこ」結尾時，在譯文對應的那一句句尾補「佩可」；在句子中間的不補。句數對不上就只看最後一句。"""
    if not target or not _PEKO.search(source or ""):
        return target
    src = [s for s in _SENT.findall(source) if s.strip()]
    tgt = [s for s in _SENT.findall(target) if s]
    ends = [bool(_PEKO_END.search(s)) for s in src]
    if len(src) != len(tgt):
        ends = [False] * (len(tgt) - 1) + [ends[-1]]
    return "".join(re.sub(r"([。！？!?…\s]*)$", r"佩可\1", t, count=1) if e and "佩可" not in t else t
                   for t, e in zip(tgt, ends))


# 上一句被切斷、留在這句開頭的語尾（「ますー。Amazon等でね、…」）：已經沒有意思，會被譯成 masu、瑪斯（C07，E210）
_JA_TAIL_FRAG = re.compile(r"^(?:ます|ました|ません|です|でした)[ーぁ～〜]*[。!！]+\s*(?=[^\s。!！?？…])")


def strip_ja_fillers(text: str) -> str:
    """送去翻譯前，去掉日文口頭禪。整句都是口頭禪時回傳空字串。"""
    out = _JA_TAIL_FRAG.sub("", _PEKO.sub("", text).lstrip())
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


_HALF_PUNCT = re.compile(r"(?<=[一-鿿」』，。、…～！？])[?!]+")


_WIDE = re.compile(r"[０-９Ａ-Ｚａ-ｚ]")


def strip_zh_fillers(text: str) -> str:
    """翻譯後，去掉中文口頭禪，並把「——」換成逗號（句尾則刪掉）。"""
    out = text
    for _ in range(3):
        new = _ZH_FILLER.sub("", out)
        if new == out:
            break
        out = new
    out = _ZH_YES.sub("對對", _ZH_AIYA.sub("", out))
    # 拉長音的強調（めーちゃくちゃ → 超——級）：程度副詞後面的破折號直接拿掉，換成逗號會變成「我超，級大獲全勝了」（I23）
    out = _EMPH_DASH.sub("", out)
    out = _DASH.sub("，", out)
    # 中文字後面的半形「?!」換成全形（「下一首歌是?」→「？」；英文、數字後面的不動），「！？？」多出來的問號拿掉（E179）
    out = _HALF_PUNCT.sub(lambda m: m.group().replace("?", "？").replace("!", "！"), out)
    out = re.sub(r"(？！|！？)[！？]*？", r"\1", out)
    out = re.sub(r"，\s*([，。！？…」』])", r"\1", out)   # 「，。」→「。」、「我進去了，」→「我進去了」
    # 全形空格、全形英數字改半形（人工字幕不這樣寫）；「……。」多出來的句號拿掉（E185）
    out = _WIDE.sub(lambda m: chr(ord(m.group()) - 0xFEE0), out.replace("\u3000", " "))
    out = re.sub(r"(…+)。", r"\1", out)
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


# Sakura 7B 常把日文的「!」譯成「！？」（「おもろすぎる!」→「太有趣了吧！？」），約一成的句子；人工字幕幾乎不這樣寫（E182）。
# 原文沒有問號、那一小句也沒有疑問詞時才改成「！」
_BOTH_MARKS = re.compile(r"！？|？！")
_ASKING = re.compile(r"嗎|什麼|啥|怎麼|怎樣|為何|哪|誰|多少|幾[個歲點次天位分年號]|是不是|有沒有|能不能|可不可|會不會|要不要|好不好"
                     r"|對不對|難道|豈|真的假的|還是|(?:對|沒錯)吧$|是.*吧$")


def drop_extra_question(source: str, target: str) -> str:
    """原文沒在問，譯文卻寫「！？」時，改成「！」。"""
    if not source or re.search(r"[?？]", source):
        return target
    out, last = "", 0
    for m in _BOTH_MARKS.finditer(target):
        clause = re.split(r"[。！？…]", target[last:m.start()])[-1]
        out += target[last:m.start()] + (m.group() if _ASKING.search(clause) else "！")
        last = m.end()
    return out + target[last:]


# Sakura 把「〇〇さん、〇〇くん」譯成「〇〇同學」（校園視覺小說的習慣）；直播裡不是同學，人工字幕也不這樣寫（E199）
_CLASSMATE = re.compile(r"(?<=[一-鿿○A-Za-z])同學(?!會|們|校)")
_AT_SCHOOL = re.compile(r"クラスメ|クラスの|同級|同窓|学生|生徒|級友|学校|学園|同学|先生")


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
    if "同學" in out and not kept("同學") and not _AT_SCHOOL.search(source or ""):
        to = "桑" if "さん" in source else "君" if re.search(r"くん|君", source) else ""
        if to:
            out = _CLASSMATE.sub(to, out)
    # 「設置」（裝攝影機、擺東西）會被 OpenCC 轉成「設定」（E190）
    if "設置" in (source or "") and "設定" not in source:
        out = out.replace("設定", "設置")
    # 「そうそう」連續附和時，模型寫成「對了對了」（想起某事才這樣說），人工字幕 0 次（E221）
    if "そうそう" in (source or "") or "そうですそう" in (source or ""):
        out = re.sub(r"(?:對了){2,}", "對對", out)
    return drop_extra_question(source, out)
