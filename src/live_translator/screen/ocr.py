"""讀出畫面截圖裡的日文。

做法（11-30 用合成的遊戲對話框量過）：
1. 用 RapidOCR 的「找文字位置」模型（已安裝，處理器上跑）找出每一行字的位置。
   整個對話框直接丟給 manga-ocr 幾乎全錯，一行一行讀才對。
2. 太長的一行在字與字的空隙切成幾段（manga-ocr 會把圖縮成 224×224，太長的行會被擠壞）。
3. 每一段用 manga-ocr（Hugging Face kha-white/manga-ocr-base，專門讀漫畫、遊戲的日文）讀出文字，
   同一行接起來，各行再接成一句。
"""
from __future__ import annotations

import math
import re
import unicodedata

import numpy as np

MODEL = "kha-white/manga-ocr-base"
JA = re.compile(r"[ぁ-んァ-ヺ一-鿿々]")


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
    """找文字位置（RapidOCR）＋讀字（manga-ocr）。第一次載入約 5～10 秒。"""

    def __init__(self, device: str | None = None, min_height: int = 10):
        import torch
        from rapidocr_onnxruntime import RapidOCR
        from transformers import AutoTokenizer, VisionEncoderDecoderModel, ViTImageProcessor

        self.torch = torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.det = RapidOCR()
        # 預設會把截圖放大到短邊 736 像素才找（對話框只有兩三百像素高，要 0.37 秒）；
        # 改成只在長邊超過 960 時縮小：0.04 秒，找到的行一樣（11-30 量測）
        self.det.text_det.limit_type, self.det.text_det.limit_side_len = "max", 960
        self.proc = ViTImageProcessor.from_pretrained(MODEL)
        # 只用來解碼，不需要 MeCab 斷詞（避免另外安裝 fugashi）
        self.tok = AutoTokenizer.from_pretrained(MODEL, word_tokenizer_type="basic")
        self.model = VisionEncoderDecoderModel.from_pretrained(MODEL).to(self.device).eval()
        self.min_height = min_height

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

    def read(self, img: np.ndarray, ratio: float = 4.0) -> tuple[str, float, int]:
        """讀整塊區域，回傳（文字, 最低信心, 行數）。"""
        lines = self.find_lines(img)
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
        return text, (conf if reads else 0.0), len(lines)

    def close(self) -> None:
        del self.model
        if self.device == "cuda":
            self.torch.cuda.empty_cache()


def run_ocr(paths: list[str], config_path: str | None = None, translate: bool = False) -> None:
    """命令列：讀圖片裡的日文（可選擇一起翻譯），用來檢查某款遊戲的字讀不讀得出來。"""
    import time

    from PIL import Image

    t0 = time.monotonic()
    ocr = ScreenOcr()
    print(f"[ocr] 載入 {time.monotonic() - t0:.1f}s（{ocr.device}）")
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
        text, conf, n = ocr.read(img)
        print(f"{p}：{n} 行，信心 {conf:.2f}，{time.monotonic() - t:.2f}s")
        print(f"  日：{text}")
        if tr is not None and text:
            t = time.monotonic()
            print(f"  中：{tr.translate(text)}（{time.monotonic() - t:.2f}s）")
