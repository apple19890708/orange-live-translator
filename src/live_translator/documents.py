"""翻譯文件：把一份日文或英文的 txt、srt、csv 整份翻成台灣繁體中文（12-29 使用者：希望也能當文件翻譯器用）。

- 原始檔不會改：譯文另存成「檔名.zh-TW.txt／.srt／.csv」，已經有同名的檔案就加上 (2)。
- 每翻好一批就存進 cache/docs，關掉或出錯後再翻同一份會接著翻（上限 log.docs_cache_mb）。
- 不套用直播的詞彙表（「草→笑死」、VTuber 的名字），套在小說、文章上會翻錯。想統一人名、用詞，
  在檔案旁邊放一份「檔名.詞彙.txt」，一行一個「原文=譯文」。
- csv 只換掉有日文（或英文句子）的格子，編號、數字、網址照原樣；中日對照是在右邊多一欄。
  已經有「中文」欄的 csv（遊戲文本匯出的「編號,日文,中文」）：譯文填進中文欄，其他欄一個字都不動，
  存在 zh-TW 資料夾、檔名不變，可以直接拿去匯回遊戲。
- 沿用影片字幕的做法：一次翻幾句、帶前文，壞掉的句子單獨重翻。
"""
from __future__ import annotations

import hashlib
import json
import re
import time
from dataclasses import dataclass, field
from itertools import islice
from pathlib import Path
from typing import Callable

from .config import ROOT
from .subtitles.formats import Cue
from .subtitles.youtube import _translate_chunk

CACHE_DIR = ROOT / "cache" / "docs"
SUFFIXES = (".txt", ".srt", ".csv")
MAX_MB = 20
UNIT_CHARS = 120      # 一段太長就在句尾切開，每塊最多幾個字（翻完再接回同一段）
BATCH_LINES = 8
BATCH_CHARS = 500     # 一批太長，譯文會超過模型的輸出上限而被切掉
CONTEXT = 4
FAILED = "（翻譯失敗）"

_KANA = re.compile(r"[ぁ-ゖァ-ヺ]")
_JA = re.compile(r"[ぁ-ゖァ-ヺ一-鿿々]")
_LATIN = re.compile(r"[A-Za-z]")
_HAN = re.compile(r"[一-鿿]")
_SENTENCE = re.compile(r".+?(?:[。！？!?]+[」』）)]*|$)", re.S)
_EN_SENTENCE = re.compile(r".+?(?:[.!?]+[\"')]*(?:\s+|$)|$)", re.S)
_TIME = re.compile(r"^\s*\d+:\d+:\d+[,.]\d+\s*-->\s*\d+:\d+:\d+[,.]\d+")
_TAG = re.compile(r"</?[a-zA-Z][^>]*>|\{\\[^}]*\}")
# 青空文庫的標記：｜漢字《かんじ》、［＃「…」に傍点］
_RUBY = re.compile(r"《[ぁ-ゖァ-ヺー・]+》|［＃[^］]*］|｜(?=[^｜《》\n]{1,20}《)")

# csv：不翻的格子
_LETTER = re.compile(r"[^\W\d_]")
_CODE = re.compile(r"\w+://\S+|[\w.+-]+@[\w-]+(?:\.[\w-]+)+|[^\s。、！？]+\.[A-Za-z][A-Za-z0-9]{1,4}|[A-Za-z0-9]+_\w+")   # 網址、信箱、檔名、M07_行動選択 這種代號
_EN_CODE = re.compile(r"\S*[\d_#\\]\S*|\S*\w\.\w\S*|[a-z]+[A-Z]\S*|[a-z]{2}-[A-Z]{2}|[A-Z]{1,3}|(?i:true|false|null|none)")
_FIELD = re.compile(r"[a-z][\w.-]*|")
_ZH_HEAD = re.compile(r"(?i)\s*(?:(?:[繁簡简]體?体?)?中文.*|[繁簡简]中|中[国國][语語]|[譯译]文|chinese.*|zh(?:[-_]\w+)*)\s*")   # 本來就是中文的欄位
_SRC_HEAD = re.compile(r"(?i)\s*(?:日文|日[本語语]+|原文|英文|japanese|ja(?:[-_]jp)?|jp|english|en(?:[-_]us)?|source|text)\s*")
_QUOTED = re.compile(r"([「『（])([^「『（」』）]*)([」』）])", re.S)
_CELL_SPLIT = re.compile(r"(\r\n|\r|\n|\\r\\n|\\n|</?[A-Za-z][^<>]*>|＃[Ａ-Ｚ][０-９]+)")   # 格子裡的換行和標籤照抄，只翻中間的字
_HOLDER = re.compile(r"\{[^{}]*\}|%\d*\$?[sd]|#[A-Z](?![A-Za-z])")     # #D：遊戲文本的換行


class DocumentError(Exception):
    """檔案不能翻（給使用者看的原因）。"""


class Cancelled(Exception):
    pass


def with_quotes(source: str, target: str) -> str:
    """整段是一句對話時，譯文外面的引號會被後處理拿掉（即時字幕不需要）；文件要補回來。"""
    s, t = source.strip(), target.strip()
    for a, b in ("「」", "『』"):
        if t and s[0] == a and s[-1] == b and a not in s[1:]:
            return a + t.strip("「」『』").strip() + b
    return target


@dataclass
class Unit:
    """翻譯的一塊。text 是送去翻的字，cue 放譯文。"""
    text: str
    cue: Cue = field(init=False)

    def __post_init__(self):
        self.cue = Cue(0, 0, self.text)


@dataclass
class Block:
    """檔案裡的一段（txt 的一行、srt 的一則）。units 空的＝照原樣輸出。"""
    source: str
    before: str = ""      # 原樣保留在前面的東西（縮排、srt 的編號和時間）
    units: list[Unit] = field(default_factory=list)

    @property
    def failed(self) -> bool:
        return any(not u.cue.done or u.cue.target == FAILED for u in self.units)

    def target(self, sep: str = "") -> str | None:
        """譯文；沒有要翻、或有一塊翻失敗時回傳 None（輸出原文，不要留半段）。"""
        if not self.units or self.failed:
            return None
        return with_quotes(self.source, sep.join(u.cue.target for u in self.units)) or None


@dataclass
class Result:
    path: Path
    total: int
    failed: int
    seconds: float


def read_text(path: Path) -> str:
    """讀文字檔，自動判斷編碼（UTF-8、UTF-16、日文 Shift_JIS／EUC-JP）。"""
    if path.stat().st_size > MAX_MB * 1024 * 1024:
        raise DocumentError(f"檔案超過 {MAX_MB}MB，請先分成幾份")
    raw = path.read_bytes()
    if raw[:2] in (b"\xff\xfe", b"\xfe\xff"):
        return raw.decode("utf-16", errors="replace")
    if b"\0" in raw[:4096]:
        raise DocumentError("這不是文字檔")
    try:
        return raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        pass
    tries = []
    for enc in ("cp932", "euc_jp"):
        try:
            t = raw.decode(enc)
        except UnicodeDecodeError:
            continue
        # 編碼猜錯時會冒出一堆半形片假名；真正的日文以平假名為主
        tries.append((len(re.findall(r"[ぁ-ゖ]", t)) - 3 * len(re.findall(r"[ｦ-ﾟ]", t)), t))
    if not tries:
        raise DocumentError("看不懂這個檔案的文字編碼，請先用記事本另存成 UTF-8")
    return max(tries, key=lambda x: x[0])[1]


def guess_lang(text: str) -> str:
    """整份文件是日文還是英文。"""
    kana, latin, han = (len(p.findall(text)) for p in (_KANA, _LATIN, _HAN))
    if kana >= 0.05 * max(1, kana + han + latin) and kana:
        return "ja"
    if latin > 2 * han and latin >= 2:
        return "en"
    raise DocumentError("找不到日文或英文，沒有東西要翻")


def split_units(text: str, lang: str, limit: int = UNIT_CHARS) -> list[str]:
    """太長的一段在句尾切開；短的整段送（前後文比較完整）。"""
    limit = limit if lang == "ja" else limit * 3
    if len(text) <= limit:
        return [text]
    out: list[str] = []
    for s in (_SENTENCE if lang == "ja" else _EN_SENTENCE).findall(text):
        if out and len(out[-1]) + len(s) <= limit:
            out[-1] += s
        elif s.strip():
            out.append(s)
    return out


def _block(text: str, lang: str, before: str = "") -> Block:
    clean = _TAG.sub("", _RUBY.sub("", text)).strip()
    if not (_JA if lang == "ja" else _LATIN).search(clean):
        return Block(text, before)       # 分隔線、數字、日文文件裡的純英文：照原樣
    return Block(text, before, [Unit(u.strip()) for u in split_units(clean, lang)])


def parse_txt(text: str, lang: str) -> list[Block]:
    blocks = []
    for ln in text.splitlines():
        body = ln.strip()
        blocks.append(_block(body, lang, ln[:len(ln) - len(ln.lstrip())]))
    return blocks


def parse_srt(text: str, lang: str) -> list[Block]:
    """每一則的編號、時間照抄，只翻字。"""
    lines = text.splitlines()
    starts = [i for i, ln in enumerate(lines) if _TIME.match(ln)]
    if not starts:
        raise DocumentError("這個 srt 檔裡找不到字幕時間")
    blocks = []
    for n, i in enumerate(starts):
        end = starts[n + 1] if n + 1 < len(starts) else len(lines)
        body = lines[i + 1:end]
        if n + 1 < len(starts) and body and body[-1].strip().isdigit():
            body = body[:-1]             # 下一則的編號
        joined = ("" if lang == "ja" else " ").join(b.strip() for b in body if b.strip())
        blocks.append(_block(joined, lang, f"{n + 1}\n{lines[i].strip()}\n"))
    return blocks


@dataclass
class Cell:
    """csv 的一格；內容一樣的格子共用同一個，只翻一次、譯文也一定相同。"""
    source: str
    parts: list = field(default_factory=list)    # 換行、標籤是字串（照抄），要翻的是 Block

    @property
    def units(self) -> list[Unit]:
        return [u for p in self.parts if isinstance(p, Block) for u in p.units]

    def _text(self) -> str:
        t = "".join(p if isinstance(p, str) else p.before + (p.target() or p.source) for p in self.parts)
        return re.sub(r"(?<=\})天后|(?<=%d)天后", "天後", t)     # 「{0}天后」：簡轉繁看不出前面是數字

    @property
    def failed(self) -> bool:
        """有一段翻不出來，或 {0}、%s 這種程式要用的代碼在譯文裡不見了。"""
        if any(isinstance(p, Block) and p.failed for p in self.parts):
            return True
        return sorted(_HOLDER.findall(self.source)) != sorted(_HOLDER.findall(self._text()))

    def target(self) -> str | None:
        return None if not self.units or self.failed else self._text()


class Table:
    """csv：只換掉要翻的格子，其他（編號、數字、網址、引號、換行）一個字都不動。"""

    def __init__(self, text: str):
        self.delim = _delimiter(text)
        self.rows: list[list[tuple[str, Cell]]] = []    # 每格：(檔案裡原本的寫法, 內容)
        self.ends: list[str] = []
        self.cells: dict[str, Cell] = {}
        for row, end in _csv_rows(text, self.delim):
            self.rows.append([(raw, self.cells.setdefault(value, Cell(value))) for raw, value in row])
            self.ends.append(end)
        self.blocks: list[Cell] = []
        self.fill: dict[int, Cell] | None = None     # {第幾列: 譯文要填進中文欄的內容}
        # 「編號,日文,中文」：中文那欄照原樣，不要當成日文再翻一次
        self.zh = {i for i, (_raw, c) in enumerate(self.rows[0] if self.rows else []) if _ZH_HEAD.fullmatch(c.source)}

    def _columns(self) -> list[list[Cell]]:
        width = max((len(r) for r in self.rows), default=0)
        return [[] if c in self.zh else [r[c][1] for r in self.rows if c < len(r)] for c in range(width)]

    def guess_lang(self) -> str:
        """有一欄大多是日文就當日文（旁邊常有一堆英文代碼，不能看整份的字數）。"""
        words = [[c.source for c in col if _LETTER.search(c.source) and not _CODE.fullmatch(c.source.strip())]
                 for col in self._columns()]
        if any(w and sum(bool(_KANA.search(x)) for x in w) >= 0.3 * len(w) for w in words):
            return "ja"
        return guess_lang("\n".join(x for w in words for x in w))

    def parse(self, lang: str) -> list[Cell]:
        src = self._fill_source(lang)
        if src is not None:
            self._parse_fill(src, lang)
            return self.blocks
        return self._parse_cells(lang)

    def _split(self, c: Cell, lang: str) -> None:
        """把一格切成要翻的和照抄的（換行、標籤、代碼）。"""
        text, tail = c.source, []
        m = _QUOTED.fullmatch(text)
        if m and _CELL_SPLIT.search(text):     # 「あっ＃Ａ００」：引號會和句子分開，先拿出來才不會少一邊
            c.parts.append(m[1])
            text, tail = m[2], [m[3]]
        for s in _CELL_SPLIT.split(text):
            b = _block(s.strip(), lang, s[:len(s) - len(s.lstrip())])
            c.parts += [b, s[len(s.rstrip()):]] if b.units else [s]
        c.parts += tail
        if c.units:
            self.blocks.append(c)

    def _fill_source(self, lang: str) -> int | None:
        """有一欄中文、也看得出原文是哪一欄：回傳原文那欄。看不出來就照一般的 csv 翻。"""
        if len(self.zh) != 1:
            return None
        pat = _JA if lang == "ja" else _LATIN
        cols = [i for i, col in enumerate(self._columns())
                if any(pat.search(c.source) and not _CODE.fullmatch(c.source.strip()) for c in col[1:])]
        named = [i for i in cols if _SRC_HEAD.fullmatch(self.rows[0][i][1].source)]
        picked = named or cols
        return picked[0] if len(picked) == 1 else None

    def _parse_fill(self, src: int, lang: str) -> None:
        zh = next(iter(self.zh))
        rows = [(n, r[src][1].source, r[zh][1].source) for n, r in enumerate(self.rows) if n and len(r) > max(src, zh)]
        groups: list[list[tuple[int, str, str]]] = []
        for r in rows:
            if groups and r[1] and not r[2].strip():
                groups[-1].append(r)
            else:
                groups.append([r])
        # 遊戲常把一句台詞拆成好幾列，中文只填第一列、後面留空：要接起來一起翻，後面照樣留空。
        # 只是還沒翻完的表格也會有空格，所以第一列要真的常常是半句話（引號沒收、停在逗號）才算。
        many = [g for g in groups if len(g) > 1 and g[0][2].strip()]
        half = sum(g[0][1].rstrip().endswith("、") or sum(map(g[0][1].count, "「『（")) != sum(map(g[0][1].count, "」』）"))
                   for g in many)
        joined = half * 3 >= len(many) > 0
        self.fill = {}
        for g in groups:
            for part in ([g] if joined and g[0][2].strip() else [[r] for r in g]):
                n, first, old = part[0]
                if first == old or _CODE.fullmatch(first.strip()):
                    continue     # 中日文一樣：人名、圖檔名、標籤，改了遊戲會找不到
                text = "".join(r[1] for r in part)
                c = self.cells.setdefault(text, Cell(text))
                if not c.parts:
                    self._split(c, lang)
                if c.units:
                    self.fill[n] = c

    def _parse_cells(self, lang: str) -> list[Cell]:
        """一欄一欄排：同一欄的台詞、品名前後相連，前文才有用。回傳要翻的格子（不重複）。"""
        keep = set()
        # id,name,text 這種欄位名稱是給程式讀的；「編號,日文,中文」本來就是中文，改了會匯不回去
        if self.zh or (lang == "en" and self.rows and all(_FIELD.fullmatch(c.source) for _raw, c in self.rows[0])):
            keep = {id(c) for _raw, c in self.rows[0]}
        if lang == "en":     # 代碼欄（menu_start、quest_01、warn）整欄不翻，不然程式會找不到
            for col in self._columns():
                body = [c for c in col if c.source.strip() and id(c) not in keep]
                code = sum(bool(_CODE.fullmatch(c.source) or _EN_CODE.fullmatch(c.source)) for c in body)
                if code * 2 >= len(body) and all(_FIELD.fullmatch(c.source) or _EN_CODE.fullmatch(c.source) for c in body):
                    keep |= {id(c) for c in body}
        for cell in dict.fromkeys(c.source for col in self._columns() for c in col):
            c = self.cells[cell]
            word = cell.strip()
            if id(c) in keep or _CODE.fullmatch(word) or (lang == "en" and _EN_CODE.fullmatch(word)):
                continue
            self._split(c, lang)
        return self.blocks

    def _write(self, raw: str, value: str) -> str:
        if raw.startswith('"') or any(x in value for x in (self.delim, '"', "\n", "\r")):
            return '"' + value.replace('"', '""') + '"'
        return value

    def render(self, bilingual: bool = False) -> str:
        """填中文欄時日文本來就在旁邊，不分對照。中日對照：有翻譯的那一欄右邊多一欄中文，原本的欄位不動。"""
        if self.fill is not None:
            return self._render_fill()
        # 只有欄位名稱要翻的（價格、網址）不多一欄
        added = {i for i, col in enumerate(self._columns()) if any(c.units for c in col[1:] or col)} if bilingual else set()
        out = []
        for n, (row, end) in enumerate(zip(self.rows, self.ends)):
            fields = []
            for i, (raw, c) in enumerate(row):
                t = None if i in self.zh else c.target()
                new = raw if t is None else self._write(raw, t)
                if not bilingual:
                    fields.append(new)
                    continue
                fields.append(raw)
                if i in added:
                    if n == 0 and (t or c.source) == c.source and _LETTER.search(c.source):
                        new = self._write(raw, c.source + "（中文）")     # 欄位名稱沒翻、或中日文一樣：兩欄不要同名
                    fields.append(new)
            out.append(self.delim.join(fields) + end)
        return "".join(out)

    def _render_fill(self) -> str:
        zh = next(iter(self.zh))
        out = []
        for n, (row, end) in enumerate(zip(self.rows, self.ends)):
            fields = [raw for raw, _c in row]
            c = self.fill.get(n)
            t = c.target() if c else None
            if t and all(u.cue.target for u in c.units):     # 翻不出來就留著原本的中文
                fields[zh] = self._write(fields[zh], t)
            out.append(self.delim.join(fields) + end)
        return "".join(out)


def _csv_rows(text: str, delim: str):
    """逐列回傳 ([(原本的寫法, 內容)…], 換行)。不用 csv 模組：它讀完就不知道原本有沒有加引號。"""
    d = re.escape(delim)
    pat = re.compile(rf'(?:"([^"]*(?:""[^"]*)*)"(?={d}|\r|\n|\Z)|([^{d}\r\n]*))({d}|\r\n|\r|\n|\Z)')
    row, pos = [], 0
    while pos < len(text) or row:
        m = pat.match(text, pos)
        quoted, plain, end = m.groups()
        row.append((text[pos:m.start(3)], plain if quoted is None else quoted.replace('""', '"')))
        pos = m.end()
        if end != delim:
            yield row, end
            row = []


def _delimiter(text: str) -> str:
    """逗號、分號或 Tab：看前 50 列用哪一個切，欄數最一致。"""
    def score(d: str) -> int:
        widths = [len(r) for r, _end in islice(_csv_rows(text, d), 50)]
        return max((widths.count(w) for w in set(widths) if w > 1), default=0)
    return max(",;\t", key=score)     # 一樣多時用逗號


def render(blocks: list[Block], kind: str, lang: str, bilingual: bool = False) -> str:
    out = []
    for b in blocks:
        t = b.target()
        if kind == ".srt":
            text = b.source if t is None else (f"{t}\n{b.source}" if bilingual else t)
            out.append(f"{b.before}{text}\n")
        elif t is None:
            out.append(b.before + b.source)
        else:
            out.append(f"{b.before}{b.source}\n{b.before}{t}" if bilingual else b.before + t)
    return "\n".join(out) + ("" if kind == ".srt" else "\n")


def output_path(src: Path, bilingual: bool = False) -> Path:
    tag = "zh-TW.中日對照" if bilingual else "zh-TW"
    p = src.with_name(f"{src.stem}.{tag}{src.suffix}")
    n = 2
    while p.exists():
        p = src.with_name(f"{src.stem}.{tag} ({n}){src.suffix}")
        n += 1
    return p


def fill_path(src: Path) -> Path:
    """填中文欄的 csv：匯回遊戲要靠檔名對應，所以檔名不變、放在 zh-TW 資料夾，已經有了就放 zh-TW (2)。"""
    p, n = src.parent / "zh-TW" / src.name, 2
    while p.exists():
        p, n = src.parent / f"zh-TW ({n})" / src.name, n + 1
    return p


def batches(units: list[Unit]) -> list[tuple[int, int]]:
    """[(開始, 結束)…]：每批最多幾塊、總共不超過多少字。"""
    out, start, size = [], 0, 0
    for i, u in enumerate(units):
        if i > start and (i - start >= BATCH_LINES or size + len(u.text) > BATCH_CHARS):
            out.append((start, i))
            start, size = i, 0
        size += len(u.text)
    if units:
        out.append((start, len(units)))
    return out


def _cache_file(text: str, model: str, glossary: dict[str, str]) -> Path:
    """內容、模型、詞彙表都一樣才接著用；改了詞彙表就整份重翻。"""
    key = json.dumps([text, model, sorted(glossary.items())], ensure_ascii=False)
    return CACHE_DIR / (hashlib.sha1(key.encode("utf-8")).hexdigest() + ".json")


def _load_cache(path: Path, units: list[Unit]) -> None:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return
    if len(data) != len(units):
        return
    for u, t in zip(units, data):
        if isinstance(t, str) and t != FAILED:
            u.cue.target, u.cue.skip = t, not t


def _save_cache(path: Path, units: list[Unit]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps([u.cue.target if u.cue.done else None for u in units], ensure_ascii=False),
                   encoding="utf-8")
    tmp.replace(path)


def model_name(translator, lang: str) -> str:
    return translator.model_for(lang) if hasattr(translator, "model_for") else str(getattr(translator, "model", ""))


def translate_document(path: str | Path, make: Callable[[dict[str, str]], object], bilingual: bool = False, output: str | Path | None = None,
                       on_progress: Callable[[int, int], None] = lambda done, total: None,
                       cancelled: Callable[[], bool] = lambda: False,
                       hold: Callable[[], bool] = lambda: False) -> Result:
    """翻一份文件，回傳輸出的位置。make(詞彙表)：建立翻譯器。hold：即時字幕正在用翻譯模型時回傳 True，先等它用完。"""
    src = Path(path)
    kind = src.suffix.lower()
    if kind not in SUFFIXES:
        raise DocumentError(f"目前只支援 {'、'.join(SUFFIXES)}")
    t0 = time.monotonic()
    text = read_text(src)
    table = Table(text) if kind == ".csv" else None
    if table:
        lang = table.guess_lang()
        blocks = table.parse(lang)
    else:
        lang = guess_lang(_TIME.sub("", text))
        blocks = (parse_srt if kind == ".srt" else parse_txt)(text, lang)
    units = [u for b in blocks for u in b.units]
    translator = make(read_glossary(src))
    cache = _cache_file("csv 2\n" + text if table else text, model_name(translator, lang), translator.glossary)
    _load_cache(cache, units)
    total = len(units)
    on_progress(sum(u.cue.done for u in units), total)
    fails = 0
    for a, z in batches(units):
        todo = [u.cue for u in units[a:z] if not u.cue.done]
        if not todo:
            continue
        while hold() and not cancelled():
            time.sleep(0.5)
        if cancelled():
            raise Cancelled()
        ctx = [(u.cue.source, u.cue.target) for u in units[max(0, a - CONTEXT):a]
               if u.cue.target and u.cue.target != FAILED]
        fails = 0 if _translate_chunk(translator, todo, ctx, lang) else fails + 1
        if fails >= 3:
            raise DocumentError("翻譯模型一直沒有回應，請確認 Ollama 有開著（翻好的部分已保留，再按一次會接著翻）")
        _save_cache(cache, units)
        on_progress(sum(u.cue.done for u in units), total)
    fill = table is not None and table.fill is not None
    out = Path(output) if output else fill_path(src) if fill else output_path(src, bilingual)
    if out.resolve() == src.resolve():
        raise DocumentError("輸出不能和原始檔同一個檔案")
    out.parent.mkdir(parents=True, exist_ok=True)
    # utf-8-sig：記事本、Excel、舊的影片播放器都認得；csv 的換行照原檔，不要再轉一次
    out.write_text(table.render(bilingual) if table else render(blocks, kind, lang, bilingual),
                   encoding="utf-8-sig", newline="" if table else None)
    failed = sum(1 for b in blocks if b.units and b.failed)
    return Result(out, len([b for b in blocks if b.units]), failed, time.monotonic() - t0)


def glossary_file(src: Path) -> Path:
    return src.with_name(f"{src.stem}.詞彙.txt")


def read_glossary(src: Path) -> dict[str, str]:
    """檔案旁邊的「檔名.詞彙.txt」：一行一個「原文=譯文」，# 開頭是註解；沒有這個檔案就是空的。"""
    p = glossary_file(src)
    if not p.exists():
        return {}
    out = {}
    for ln in read_text(p).splitlines():
        k, eq, v = ln.replace("＝", "=").partition("=")
        if eq and k.strip() and v.strip() and not k.lstrip().startswith("#"):
            out[k.strip()] = v.strip()
    return out


def make_translator(cfg, glossary: dict[str, str] | None = None):
    """文件用的翻譯器：和即時字幕同一個模型，不會多佔顯示記憶體。"""
    from .translate import build_translator

    return build_translator(cfg.translate, dict(glossary or {}))
