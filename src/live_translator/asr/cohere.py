"""Cohere Transcribe（CohereLabs/cohere-transcribe-03-2026）：2026-03 公開的辨識模型，約 2B 參數、Apache 2.0、支援日文。

用 transformers 內建的 cohere_asr 執行（不需要 trust_remote_code）。需要 CUDA 版 PyTorch，否則在 CPU 上會很慢。
- 模型的解碼提示只有「語言＋要不要標點」，**不支援前文提示詞與詞彙表提示**，所以 prompt / hotwords 不使用。
- Hugging Face 上需要登入並同意條款才能下載（`hf auth login`）。
介面和 WhisperEngine 相同，可以直接替換。目前只用來辨識日文（E96 量測中，預設不用）。
"""
from __future__ import annotations

import time

import numpy as np

from .filters import clean_text, is_hallucination

DEFAULT_REPO = "CohereLabs/cohere-transcribe-03-2026"


class CohereEngine:
    def __init__(self, cfg):
        import torch
        from transformers import AutoProcessor, CohereAsrForConditionalGeneration

        self.cfg = cfg
        self.language = "ja"
        self.current_lang = "ja"
        self.torch = torch
        repo = cfg.get("cohere_model") or DEFAULT_REPO
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.dtype = torch.float16 if self.device == "cuda" else torch.float32
        t0 = time.perf_counter()
        print(f"[asr] 載入 Cohere Transcribe {repo}（{self.device}）…")
        from transformers.utils import logging as hf_logging

        hf_logging.set_verbosity_error()
        hf_logging.disable_progress_bar()
        self.processor = AutoProcessor.from_pretrained(repo)
        self.model = CohereAsrForConditionalGeneration.from_pretrained(repo, dtype=self.dtype)
        self.model.to(self.device).eval()
        print(f"[asr] 載入完成 {time.perf_counter() - t0:.1f}s")

    def set_language(self, lang: str) -> None:
        pass  # 目前只用日文

    def add_hotwords(self, lang: str, words) -> None:
        pass  # 模型不支援提示詞

    def detect(self, audio: np.ndarray) -> str:
        return "ja"

    def transcribe(self, audio: np.ndarray, final: bool, prompt: str | None = None,
                   lang: str | None = None) -> str:
        torch = self.torch
        inputs = self.processor(audio.astype(np.float32, copy=False), sampling_rate=16000,
                                language="ja", punctuation=True, return_tensors="pt")
        inputs = {k: (v.to(self.device, self.dtype) if v.is_floating_point() else v.to(self.device))
                  for k, v in inputs.items() if hasattr(v, "to")}
        with torch.inference_mode():
            ids = self.model.generate(
                **inputs,
                num_beams=int(self.cfg.get("beam_size", 5)) if final else 1,
                max_new_tokens=220,
            )
        text = clean_text(self.processor.batch_decode(ids, skip_special_tokens=True)[0])
        return "" if is_hallucination(text) else text

    def close(self) -> None:
        """切換到別的辨識模型時釋放顯示記憶體。"""
        self.model = None
        if self.device == "cuda":
            self.torch.cuda.empty_cache()
