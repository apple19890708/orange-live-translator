"""讀出畫面截圖裡的日文或英文。

做法（11-30 用合成的遊戲對話框量過）：
1. 用 RapidOCR 的「找文字位置」模型（已安裝，處理器上跑）找出每一行字的位置。
   整個對話框直接丟給 manga-ocr 幾乎全錯，一行一行讀才對。
2. 日文（12-28 E254）：PaddlePaddle 官方的 PP-OCRv6 medium（Apache-2.0，約 77MB）一整行直接讀，不用切段。
3. PP-OCRv6 下載或載入失敗時才用 manga-ocr（kha-white/manga-ocr-base，約 450MB）：它會把圖縮成 224×224，
   太長的行要在字與字的空隙切成幾段，切到字中間就會多出怪字（「お3前の母ちやん」）。
4. 英文（12-03 E126）：RapidOCR 自己的讀字模型（安裝時已附，處理器上跑）讀英文幾乎全對、每次約 0.07 秒，
   不需要 manga-ocr。它讀日文時只讀得出漢字、假名幾乎都掉，所以也拿來判斷這一框是不是英文。
"""
from __future__ import annotations

import math
import re
import unicodedata

import numpy as np

MODEL = "kha-white/manga-ocr-base"
LINE_MODEL = "PaddlePaddle/PP-OCRv6_medium_rec_onnx"
LINE_REVISION = "50c7eacafc52fa7bcf4194e8cd08e46f8558504b"   # 固定版本：作者改檔不會影響讀字
JA = re.compile(r"[ぁ-んァ-ヺ一-鿿々]")
LATIN = re.compile(r"[A-Za-z]")
LANGS = ("auto", "ja", "en")
# manga-ocr 固定會讀錯的說法：「呪われしメイド」的「し」後面接片假名時讀成「レ」（12-28 實測，每種讀法都錯）
ARCHAIC = re.compile(r"((?:呪わ|選ば|生ま|失わ|囚わ|奪わ|追わ|嫌わ|愛さ|忘れら|隠さ|封じら)れ)レ(?=[ァ-ヶ一-鿿])")


def post(text: str) -> str:
    """manga-ocr 官方的後處理：去空白、… 統一、半形轉全形。"""
    text = "".join(text.split())
    text = text.replace("…", "...")
    text = re.sub("[・.]{2,}", lambda m: (m.end() - m.start()) * ".", text)
    return ARCHAIC.sub(r"\1し", unicodedata.normalize("NFKC", text).replace("...", "…"))


def ink_profile(gray: np.ndarray) -> np.ndarray:
    """每一欄有多少「字的筆畫」：用大津法分成兩群，少的那一群當成字（白字黑底、黑字白底都適用）。"""
    g = gray.astype(np.float32)
    hist = np.bincount(gray.ravel(), minlength=256).astype(np.float64)
    total = hist.sum()
    if total == 0:
        return np.zeros(gray.shape[1])
    cum = np.cumsum(hist)
    mean = np.cumsum(hist * np.arange(256))
    w0 = cum / total
    w1 = 1 - w0
    m0 = mean / np.maximum(cum, 1)
    m1 = (mean[-1] - mean) / np.maximum(total - cum, 1)
    thr = int(np.argmax(w0 * w1 * (m0 - m1) ** 2))
    ink = g > thr
    if ink.mean() > 0.5:
        ink = ~ink
    return ink.sum(axis=0)


def split_long(crop: np.ndarray, ratio: float = 4.0) -> list[np.ndarray]:
    """寬度超過 ratio 倍高度的行，在字與字的空隙（筆畫最少的欄）切成幾段。"""
    h, w = crop.shape[:2]
    parts = math.ceil(w / (h * ratio))
    if parts <= 1:
        return [crop]
    gray = crop if crop.ndim == 2 else crop.mean(axis=2).astype(np.uint8)
    col = ink_profile(gray)
    cuts = [0]
    for k in range(1, parts):
        ideal = int(w * k / parts)
        lo, hi = max(cuts[-1] + h // 2, ideal - h // 2), min(w - h // 2, ideal + h // 2)
        if lo >= hi:
            continue
        cuts.append(lo + int(np.argmin(col[lo:hi])))
    cuts.append(w)
    return [crop[:, a:b] for a, b in zip(cuts, cuts[1:]) if b - a > 4]


def vivid(img: np.ndarray) -> np.ndarray:
    """每個像素有多「鮮豔」（最大色減最小色）：彩色字加白邊、直接疊在圖上時，字和背景分得比較開。"""
    f = img.astype(np.int16)
    return np.repeat((f.max(axis=2) - f.min(axis=2)).astype(np.uint8)[..., None], 3, axis=2)


def keep_color(img: np.ndarray, color: tuple[float, float, float], gain: float = 2.4) -> np.ndarray:
    """只留下某個顏色：越接近越黑、差越多越白，變成白底黑字。"""
    d = np.sqrt(((img.astype(np.float32) - np.asarray(color, np.float32)) ** 2).sum(axis=2))
    return np.repeat(np.clip(d * gain, 0, 255).astype(np.uint8)[..., None], 3, axis=2)


class TextColor:
    """學會這款遊戲台詞的顏色：背景一直換，每一句都有的顏色就是字（或字的描邊、對話框底色）。

    12-28 實測（粉紅字白邊、直接疊在風景圖上）：讀原圖錯字率 23.6%，只留字的顏色再讀 1.2%（E251）。
    候選顏色最多兩個，哪個讀起來比較有把握就用哪個。
    """

    def __init__(self, keep: int = 6, min_share: float = 0.015):
        self.keep, self.min_share = keep, min_share
        self.hists: list[np.ndarray] = []
        self.sums: list[np.ndarray] = []
        self.score: dict[tuple, list[float]] = {}

    def learn(self, img: np.ndarray, lines: list[tuple[int, int, int, int]]) -> None:
        px = np.concatenate([img[y0:y1, x0:x1].reshape(-1, 3) for x0, y0, x1, y1 in lines])
        if not len(px):
            return
        q = (px // 32).astype(np.int64)
        cell = q[:, 0] * 64 + q[:, 1] * 8 + q[:, 2]
        self.hists.append(np.bincount(cell, minlength=512) / len(px))
        self.sums.append(np.stack([np.bincount(cell, px[:, k], 512) for k in range(3)], 1) / len(px))
        del self.hists[:-self.keep], self.sums[:-self.keep]

    def candidates(self) -> list[tuple[float, float, float]]:
        n = len(self.hists)
        if n < 2:
            return []
        share = np.sort(np.array(self.hists), axis=0)[int(0.34 * n)]   # 大約三分之二的句子都有
        out: list[tuple[float, float, float]] = []
        for c in np.argsort(-share)[:12]:
            if share[c] < self.min_share or len(out) == 2:
                break
            col = np.sum([s[c] for s in self.sums], 0) / max(1e-9, sum(h[c] for h in self.hists))
            if all(np.linalg.norm(col - np.array(o)) > 60 for o in out):
                out.append(tuple(float(v) for v in col))
        return out


def guess_lang(reads: list[tuple[str, float]]) -> str:
    """用 RapidOCR 讀出的（文字, 行的寬高比）判斷這一框是英文還是日文。

    RapidOCR 讀日文時假名幾乎都讀不出來（「Bossをたおした！」→「Boss！」），所以英文的條件是：
    沒有漢字假名、至少兩個英文字母，而且讀出的字數夠多（英文每個字母窄，字數約是寬高比的 1.8～2.8 倍；
    日文被吃掉假名後最多 1 倍，12-03 量測）。太短的框（翻頁游標「▼」、圖示）不算。
    """
    en = 0
    for text, aspect in reads:
        if aspect < 1.5:
            continue
        if JA.search(text) or len(LATIN.findall(text)) < 2 or len(text) < 1.3 * aspect:
            return "ja"
        en += 1
    return "en" if en else "ja"


def order_lines(boxes: list[tuple[int, int, int, int]]) -> list[tuple[int, int, int, int]]:
    """(x0, y0, x1, y1) 依閱讀順序排：先上到下；中心高度差不到半行的算同一行，同一行左到右。"""
    rows: list[list[tuple[int, int, int, int]]] = []
    for b in sorted(boxes, key=lambda b: (b[1] + b[3]) / 2):
        cy, h = (b[1] + b[3]) / 2, b[3] - b[1]
        if rows:
            r = rows[-1][0]
            if abs(cy - (r[1] + r[3]) / 2) < 0.5 * max(h, r[3] - r[1]):
                rows[-1].append(b)
                continue
        rows.append([b])
    return [b for row in rows for b in sorted(row, key=lambda b: b[0])]


class LineReader:
    """PP-OCRv6 讀一整行日文（onnxruntime、處理器）。"""

    HEIGHT = 48

    def __init__(self, threads: int = 4):
        import onnxruntime as ort
        import yaml
        from huggingface_hub import hf_hub_download

        get = lambda name: hf_hub_download(LINE_MODEL, name, revision=LINE_REVISION)   # noqa: E731
        with open(get("inference.yml"), encoding="utf-8") as f:
            self.chars = ["", *yaml.safe_load(f)["PostProcess"]["character_dict"], " "]
        so = ort.SessionOptions()
        if threads > 0:
            so.intra_op_num_threads, so.inter_op_num_threads = threads, 1
        self.net = ort.InferenceSession(get("inference.onnx"), so, providers=["CPUExecutionProvider"])
        self.input = self.net.get_inputs()[0].name

    def read(self, crop: np.ndarray) -> tuple[str, float]:
        """回傳（文字, 每個字信心的平均）。"""
        import cv2

        h, w = crop.shape[:2]
        if h < 4 or w < 4:
            return "", 0.0
        x = cv2.resize(crop, (max(self.HEIGHT, math.ceil(w * self.HEIGHT / h)), self.HEIGHT),
                       interpolation=cv2.INTER_CUBIC)[..., ::-1].astype(np.float32)
        x = ((x / 255 - 0.5) / 0.5).transpose(2, 0, 1)[None]
        return ctc_text(self.net.run(None, {self.input: x})[0][0], self.chars)


def ctc_text(probs: np.ndarray, chars: list[str]) -> tuple[str, float]:
    """每一格最可能的字：連續重複的算一個，第 0 類是空白。"""
    best = probs.argmax(axis=1)
    keep = (best != 0) & np.concatenate([[True], best[1:] != best[:-1]])
    if not keep.any():
        return "", 0.0
    return post("".join(chars[i] for i in best[keep])), float(probs.max(axis=1)[keep].mean())


class ScreenOcr:
    """找文字位置（RapidOCR）＋讀字（日文 PP-OCRv6、英文 RapidOCR）。

    lang：ja／en（系統匣「遊戲是日文／英文」，只跑那個語言）／auto（每一框兩種都試，命令列試讀用）。
    日文讀字模型只在讀日文時才載入：玩英文遊戲不會載入。
    """

    def __init__(self, device: str | None = None, min_height: int = 10, threads: int = 4,
                 lang: str = "ja", notify=None):
        from rapidocr_onnxruntime import RapidOCR

        self.lang = lang if lang in LANGS else "auto"
        self.threads = threads
        self.notify = notify or (lambda s: None)
        self.device = device
        self.model = None                      # manga-ocr（備援）
        self.line: LineReader | None = None    # PP-OCRv6
        self.ja_error: Exception | None = None
        # 讀字在處理器上跑時預設會用滿所有核心（24 核時讀字那一下約 97%），遊戲會卡；
        # 限制成 threads 個（screen.ocr_threads，12-03 E125）。0＝不限制。
        opts = {"intra_op_num_threads": threads, "inter_op_num_threads": 1} if threads > 0 else {}
        self.det = RapidOCR(**opts)
        # 預設會把截圖放大到短邊 736 像素才找（對話框只有兩三百像素高，要 0.37 秒）；
        # 改成只在長邊超過 960 時縮小：0.04 秒，找到的行一樣（11-30 量測）
        self.det.text_det.limit_type, self.det.text_det.limit_side_len = "max", 960
        self.min_height = min_height
        self.colors = TextColor()
        if self.lang == "ja":
            self.load_ja()

    def set_lang(self, lang: str) -> None:
        """換遊戲語言。換成英文時釋放日文讀字模型（省約 0.8GB 記憶體）；換回日文時下一次讀字才重新載入。"""
        self.lang = lang if lang in LANGS else "ja"
        self.ja_error = None
        if self.lang == "en":
            self.close()

    def load_ja(self) -> None:
        """載入日文讀字模型（第一次會從 Hugging Face 下載約 77MB）；失敗才改用 manga-ocr。"""
        if self.model is not None or self.line is not None:
            return
        self.notify("載入日文讀字模型…（第一次會下載約 77MB）")
        try:
            self.line = LineReader(self.threads)
            self.notify("")
            return
        except Exception as e:  # noqa: BLE001  沒有網路、下載失敗：用備援
            print(f"[screen] PP-OCRv6 無法載入，改用 manga-ocr：{e!r}")
        import torch
        from transformers import AutoTokenizer, VisionEncoderDecoderModel, ViTImageProcessor

        self.notify("載入日文讀字模型…（第一次會下載約 450MB）")
        self.torch = torch
        self.device = self.device or ("cuda" if torch.cuda.is_available() else "cpu")
        # torch 的設定是整個程式共用的，所以只在讀字用處理器時才設（語音辨識在顯示卡上，不受影響）
        if self.threads > 0 and self.device == "cpu":
            torch.set_num_threads(self.threads)
        self.proc = ViTImageProcessor.from_pretrained(MODEL)
        # 只用來解碼，不需要 MeCab 斷詞（避免另外安裝 fugashi）
        self.tok = AutoTokenizer.from_pretrained(MODEL, word_tokenizer_type="basic")
        self.model = VisionEncoderDecoderModel.from_pretrained(MODEL).to(self.device).eval()
        self.notify("")

    def read_latin(self, crop: np.ndarray) -> tuple[str, float]:
        """RapidOCR 讀一行（英文用）。"""
        res, _ = self.det(crop, use_det=False, use_cls=False, use_rec=True)
        if not res:
            return "", 0.0
        return str(res[0][0]).strip(), float(res[0][1])

    def find_lines(self, img: np.ndarray) -> list[tuple[int, int, int, int]]:
        res, _ = self.det(img, use_det=True, use_cls=False, use_rec=False)
        boxes = []
        h, w = img.shape[:2]
        for b in res or []:
            p = np.asarray(b, dtype=np.float32)
            x0, y0 = p.min(axis=0)
            x1, y1 = p.max(axis=0)
            if y1 - y0 < self.min_height:
                continue
            pad = max(2, int((y1 - y0) * 0.12))
            boxes.append((max(0, int(x0) - pad), max(0, int(y0) - pad), min(w, int(x1) + pad), min(h, int(y1) + pad)))
        return order_lines(boxes)

    def read_many(self, imgs: list[np.ndarray]) -> list[tuple[str, float]]:
        """一批圖：逐字取最可能的字，信心＝每個字機率的平均。"""
        from PIL import Image

        if not imgs:
            return []
        ims = [Image.fromarray(i).convert("L").convert("RGB") for i in imgs]
        x = self.proc(ims, return_tensors="pt").pixel_values.to(self.device)
        with self.torch.no_grad():
            out = self.model.generate(x, max_length=64, num_beams=1, do_sample=False,
                                      output_scores=True, return_dict_in_generate=True)
        probs = self.torch.stack([self.torch.softmax(sc.float(), -1).max(-1).values for sc in out.scores], 1)
        pad = self.tok.pad_token_id
        res = []
        for k, seq in enumerate(out.sequences):
            text = self.tok.decode(seq, skip_special_tokens=True)
            toks = seq[1:1 + probs.shape[1]]
            valid = (toks != pad).cpu().numpy()
            p = probs[k].cpu().numpy()[valid[:probs.shape[1]]]
            res.append((post(text), float(p.mean()) if p.size else 0.0))
        return res

    def read(self, img: np.ndarray, ratio: float = 4.0) -> tuple[str, float, int, str]:
        """讀整塊區域，回傳（文字, 最低信心, 行數, 語言 ja／en）。"""
        lines = self.find_lines(img)
        reads, lang = self.read_lines(img, lines, ratio)
        kept = [(t, c) for t, c in reads if t]
        # 日文：每一行的信心都要算（有一行讀不準，整句就不可靠）；英文只算留下來的行
        conf = min((c for _t, c in (kept if lang == "en" else reads)), default=0.0)
        return (" " if lang == "en" else "").join(t for t, _c in kept), conf, len(lines), lang

    def read_lines(self, img: np.ndarray, lines: list[tuple[int, int, int, int]],
                   ratio: float = 4.0, talk: bool = True) -> tuple[list[tuple[str, float]], str]:
        """讀這幾行，回傳（每一行的（文字, 信心）, 語言）；不是要翻的字，文字是空的。
        talk=False：不是劇情台詞（對話紀錄、選項），字的顏色不同，不套用也不學台詞的顏色。"""
        lang = self.lang
        if lang != "ja" and lines:
            quick = [self.read_latin(img[y0:y1, x0:x1]) for x0, y0, x1, y1 in lines]
            if lang == "auto":
                lang = guess_lang([(t, (x1 - x0) / max(1, y1 - y0))
                                   for (t, _c), (x0, y0, x1, y1) in zip(quick, lines)])
            if lang == "en":
                return [(t if len(LATIN.findall(t)) >= 2 and not JA.search(t) else "", c) for t, c in quick], "en"
        if self.ja_error is not None:
            return [("", 0.0)] * len(lines), "ja"
        try:
            self.load_ja()
        except Exception as e:  # noqa: BLE001  套件沒裝、下載失敗：英文照常讀，日文告訴使用者一次就好
            self.ja_error = e
            self.notify(f"日文讀字模型無法載入：{e}")
            return [("", 0.0)] * len(lines), "ja"
        if talk and self.colors is not None and lines and img.ndim == 3:
            self.colors.learn(img, lines)
            best = self._read_colors(img, lines)
            if best and min(avg for _t, _low, avg in best) >= self.color_conf:
                return [(t if JA.search(t) else "", low) for t, low, _avg in best], "ja"
        else:
            best = []
        first = self._read_ja(img, lines, ratio)
        out = [(t, low) for t, low, _avg in first]
        # 沒把握的行再用「鮮豔程度」讀一次，留比較有把握的（12-28 E251：24 句錯字率 4.1% → 0.8%）
        weak = [i for i, (_t, low, _avg) in enumerate(first) if low < self.retry_conf]
        if weak and img.ndim == 3:
            for i, (t, low, avg) in zip(weak, self._read_ja(vivid(img), [lines[i] for i in weak], 6.0)):
                if avg > first[i][2]:
                    first[i], out[i] = (t, low, avg), (t, low)
        for i, (t, low, avg) in enumerate(best):
            if avg > first[i][2]:
                out[i] = (t, low)
        return [(t if JA.search(t) else "", c) for t, c in out], "ja"

    retry_conf = 0.95
    color_conf = 0.93
    colors: TextColor | None = None

    def forget_colors(self) -> None:
        """換遊戲：台詞的顏色重學。"""
        self.colors = TextColor()

    def _read_colors(self, img: np.ndarray, lines: list[tuple[int, int, int, int]]) -> list[tuple[str, float, float]]:
        """只留台詞的顏色再讀；還沒學會就回傳空的。兩個候選顏色先都讀，之後只讀比較準的那個。"""
        cols = self.colors.candidates()
        score = self.colors.score
        name = lambda c: tuple(round(v / 48) for v in c)   # noqa: E731  平均色每句略有不同，差一點當同一個
        if len(cols) == 2 and all(len(score.get(name(c), [])) >= 3 for c in cols):
            cols = [max(cols, key=lambda c: sum(score[name(c)][-6:]) / len(score[name(c)][-6:]))]
        best: list[tuple[str, float, float]] = []
        for c in cols:
            got = self._read_ja(keep_color(img, c), lines, 5.0)
            score.setdefault(name(c), []).append(sum(a for _t, _l, a in got) / len(got))
            best = got if not best else [max(p, q, key=lambda r: r[2]) for p, q in zip(best, got)]
        return best

    def _read_ja(self, img: np.ndarray, lines: list[tuple[int, int, int, int]],
                 ratio: float) -> list[tuple[str, float, float]]:
        """讀這幾行，回傳（文字, 最低信心, 平均信心）。"""
        if self.line is not None:
            return [(t, c, c) for t, c in (self.line.read(img[y0:y1, x0:x1]) for x0, y0, x1, y1 in lines)]
        pieces: list[np.ndarray] = []
        owner: list[int] = []
        for i, (x0, y0, x1, y1) in enumerate(lines):
            for c in split_long(img[y0:y1, x0:x1], ratio):
                pieces.append(c)
                owner.append(i)
        reads = self.read_many(pieces)
        texts, confs = [""] * len(lines), [[] for _ in lines]
        for i, (t, c) in zip(owner, reads):
            texts[i] += t
            confs[i].append(c)
        texts = [ARCHAIC.sub(r"\1し", t) for t in texts]   # 剛好切在「呪われ｜し」中間時，接起來才修得到
        return [(t, min(c, default=0.0), sum(c) / len(c) if c else 0.0) for t, c in zip(texts, confs)]

    def close(self) -> None:
        self.line = None
        if self.model is None:
            return
        self.model = None
        if self.device == "cuda":
            self.torch.cuda.empty_cache()


def run_ocr(paths: list[str], config_path: str | None = None, translate: bool = False) -> None:
    """命令列：讀圖片裡的日文（可選擇一起翻譯），用來檢查某款遊戲的字讀不讀得出來。"""
    import time

    from PIL import Image

    t0 = time.monotonic()
    ocr = ScreenOcr(lang="auto")
    print(f"[ocr] 載入 {time.monotonic() - t0:.1f}s")
    tr = None
    if translate:
        from ..config import load_config, load_glossary
        from ..translate import build_translator

        cfg = load_config(config_path)
        tr = build_translator(cfg.translate, load_glossary(cfg.translate.get("glossary"),
                                                            cfg.translate.get("auto_glossary")))
    for p in paths:
        img = np.array(Image.open(p).convert("RGB"))
        ocr.read(img)   # 第一次比較慢，先暖機
        t = time.monotonic()
        text, conf, n, lang = ocr.read(img)
        print(f"{p}：{n} 行，{lang}，信心 {conf:.2f}，{time.monotonic() - t:.2f}s")
        print(f"  原文：{text}")
        if tr is not None and text:
            t = time.monotonic()
            print(f"  中：{tr.translate(text, lang=lang)}（{time.monotonic() - t:.2f}s）")
