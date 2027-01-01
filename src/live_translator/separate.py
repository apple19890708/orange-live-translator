"""去伴奏：把歌曲裡的人聲分離出來（直播後精聽用，E250／E256）。

模型是 Kimberley Jensen 的 Mel-Band RoFormer（Hugging Face KimberleyJSN/melbandroformer，MIT），轉成 ONNX 後用
onnxruntime 在處理器上跑：不佔顯示記憶體，也不需要 PyTorch。很慢（4 個執行緒約要聲音長度的 1.2 倍時間），
所以只拿來重聽「聽不出字的空白處」。模型檔的輸入輸出是頻譜，頻譜轉換在這裡用 numpy 做。
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

SR, SR_IN = 44100, 16000
N_FFT, HOP = 2048, 441
CHUNK = 352800             # 模型固定一次看 8 秒（801 格）
OVERLAP = 44100            # 相鄰兩段重疊 1 秒，淡入淡出接起來
MODEL_NAME = "mel-roformer.int8.onnx"   # 約 248MB；用 tuning/sep_export.py 從原版權重轉出來


def model_path() -> Path:
    from .config import ROOT

    return ROOT / "models" / "separate" / MODEL_NAME


def _window() -> np.ndarray:
    return np.hanning(N_FFT + 1)[:-1].astype(np.float32)


def stft(x: np.ndarray) -> np.ndarray:
    """單聲道 → (頻率 1025, 格數)；和 torch.stft(center=True) 相同。"""
    p = np.pad(x, N_FFT // 2, mode="reflect")
    f = np.lib.stride_tricks.sliding_window_view(p, N_FFT)[::HOP] * _window()
    return np.fft.rfft(f).T.astype(np.complex64)


def istft(s: np.ndarray, length: int) -> np.ndarray:
    w = _window()
    f = np.fft.irfft(s.T, N_FFT).astype(np.float32) * w
    out = np.zeros(N_FFT + HOP * (len(f) - 1), np.float32)
    norm = np.zeros_like(out)
    for i, row in enumerate(f):
        out[i * HOP:i * HOP + N_FFT] += row
        norm[i * HOP:i * HOP + N_FFT] += w * w
    half = N_FFT // 2
    return (out / np.maximum(norm, 1e-8))[half:half + length]


class Separator:
    def __init__(self, model: str | Path | None = None, threads: int = 4, run=None):
        """run：頻譜 (1, 4, 1025, 801) → 同樣大小的人聲頻譜；測試時可以換成假的。"""
        if run is None:
            import onnxruntime as ort

            o = ort.SessionOptions()
            o.intra_op_num_threads, o.inter_op_num_threads, o.log_severity_level = threads, 1, 3
            sess = ort.InferenceSession(str(model or model_path()), o, providers=["CPUExecutionProvider"])
            run = lambda z: sess.run(None, {sess.get_inputs()[0].name: z})[0]   # noqa: E731
        self.run = run

    def _chunk(self, x: np.ndarray) -> np.ndarray:
        s = stft(x)
        z = np.stack([s.real, s.imag])
        y = np.asarray(self.run(np.concatenate([z, z])[None].astype(np.float32)))[0]   # 左右聲道放一樣的聲音
        return istft(((y[0] + y[2]) + 1j * (y[1] + y[3])) / 2, x.size)

    def vocals(self, audio: np.ndarray) -> np.ndarray:
        """16kHz 單聲道 → 同長度的人聲。"""
        import soxr

        if not audio.size:
            return audio
        x = soxr.resample(audio.astype(np.float32), SR_IN, SR)
        step = CHUNK - OVERLAP
        n = 1 + max(0, int(np.ceil((x.size - CHUNK) / step)))
        padded = np.pad(x, (0, (n - 1) * step + CHUNK - x.size))
        fade = np.ones(CHUNK, np.float32)
        ramp = (np.arange(OVERLAP, dtype=np.float32) + 1) / (OVERLAP + 1)
        out, weight = np.zeros_like(padded), np.zeros_like(padded)
        for i in range(n):
            a, w = i * step, fade.copy()
            if i:
                w[:OVERLAP] = ramp
            if i < n - 1:
                w[-OVERLAP:] = ramp[::-1]
            out[a:a + CHUNK] += self._chunk(padded[a:a + CHUNK]) * w
            weight[a:a + CHUNK] += w
        y = soxr.resample((out / weight)[:x.size], SR, SR_IN).astype(np.float32)
        return np.pad(y, (0, max(0, audio.size - y.size)))[:audio.size]
