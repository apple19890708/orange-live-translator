"""讀出畫面截圖裡的日文或英文。

做法（11-30 用合成的遊戲對話框量過）：
1. 用 RapidOCR 的「找文字位置」模型（已安裝，處理器上跑）找出每一行字的位置。
   整個對話框直接丟給 manga-ocr 幾乎全錯，一行一行讀才對。
2. 太長的一行在字與字的空隙切成幾段（manga-ocr 會把圖縮成 224×224，太長的行會被擠壞）。
3. 每一段用 manga-ocr（Hugging Face kha-white/manga-ocr-base，專門讀漫畫、遊戲的日文）讀出文字，
   同一行接起來，各行再接成一句。
4. 英文（12-03 E126）：RapidOCR 自己的讀字模型（安裝時已附，處理器上跑）讀英文幾乎全對、每次約 0.07 秒，
   不需要 manga-ocr。它讀日文時只讀得出漢字、假名幾乎都掉，所以也拿來判斷這一框是不是英文。
"""
from __future__ import annotations

import math
import re
import unicodedata

import numpy as np

MODEL = "kha-white/manga-ocr-base"
JA = re.compile(r"[ぁ-んァ-ヺ一-鿿々]")
LATIN = re.compile(r"[A-Za-z]")
LANGS = ("auto", "ja", "en")


def post(text: str) -> str:
    """manga-ocr 官方的後處理：去空白、… 統一、半形轉全形。"""
    text = "".join(text.split())
    text = text.replace("…", "...")
    text = re.sub("[・.]{2,}", lambda m: (m.end() - m.start()) * ".", text)
    return unicodedata.normalize("NFKC", text).replace("...", "…")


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


class ScreenOcr:
    """找文字位置（RapidOCR）＋讀字（日文 manga-ocr、英文 RapidOCR）。

    lang：ja／en（系統匣「遊戲是日文／英文」，只跑那個語言）／auto（每一框兩種都試，命令列試讀用）。
    manga-ocr（約 450MB、載入 5～10 秒、佔約 0.8GB 記憶體）只在讀日文時才載入：玩英文遊戲不會載入。
    """

    def __init__(self, device: str | None = None, min_height: int = 10, threads: int = 4,
                 lang: str = "ja", notify=None):
        from rapidocr_onnxruntime import RapidOCR

        self.lang = lang if lang in LANGS else "auto"
        self.threads = threads
        self.notify = notify or (lambda s: None)
        self.device = device
        self.model = None
        self.ja_error: Exception | None = None
        # 讀字在處理器上跑時預設會用滿所有核心（24 核時讀字那一下約 97%），遊戲會卡；
        # 限制成 threads 個（screen.ocr_threads，12-03 E125）。0＝不限制。
        opts = {"intra_op_num_threads": threads, "inter_op_num_threads": 1} if threads > 0 else {}
        self.det = RapidOCR(**opts)
        # 預設會把截圖放大到短邊 736 像素才找（對話框只有兩三百像素高，要 0.37 秒）；
        # 改成只在長邊超過 960 時縮小：0.04 秒，找到的行一樣（11-30 量測）
        self.det.text_det.limit_type, self.det.text_det.limit_side_len = "max", 960
        self.min_height = min_height
        if self.lang == "ja":
            self.load_ja()

    def set_lang(self, lang: str) -> None:
        """換遊戲語言。換成英文時釋放日文讀字模型（省約 0.8GB 記憶體）；換回日文時下一次讀字才重新載入。"""
        self.lang = lang if lang in LANGS else "ja"
        self.ja_error = None
        if self.lang == "en":
            self.close()

    def load_ja(self) -> None:
        """載入日文讀字模型 manga-ocr（第一次會從 Hugging Face 下載約 450MB）。"""
        if self.model is not None:
            return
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
        lang = self.lang
        if lang != "ja" and lines:
            quick = [self.read_latin(img[y0:y1, x0:x1]) for x0, y0, x1, y1 in lines]
            if lang == "auto":
                lang = guess_lang([(t, (x1 - x0) / max(1, y1 - y0))
                                   for (t, _c), (x0, y0, x1, y1) in zip(quick, lines)])
            if lang == "en":
                kept = [(t, c) for t, c in quick if len(LATIN.findall(t)) >= 2 and not JA.search(t)]
                text = " ".join(t for t, _c in kept)
                return text, (min(c for _t, c in kept) if kept else 0.0), len(lines), "en"
        if self.ja_error is not None:
            return "", 0.0, len(lines), "ja"
        try:
            self.load_ja()
        except Exception as e:  # noqa: BLE001  套件沒裝、下載失敗：英文照常讀，日文告訴使用者一次就好
            self.ja_error = e
            self.notify(f"日文讀字模型無法載入：{e}")
            return "", 0.0, len(lines), "ja"
        pieces: list[np.ndarray] = []
        owner: list[int] = []
        for i, (x0, y0, x1, y1) in enumerate(lines):
            for c in split_long(img[y0:y1, x0:x1], ratio):
                pieces.append(c)
                owner.append(i)
        reads = self.read_many(pieces)
        texts = [""] * len(lines)
        conf = 1.0
        for i, (t, c) in zip(owner, reads):
            texts[i] += t
            conf = min(conf, c)
        text = "".join(t for t in texts if JA.search(t))
        return text, (conf if reads else 0.0), len(lines), "ja"

    def close(self) -> None:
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
