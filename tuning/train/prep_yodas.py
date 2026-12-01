"""YODAS（`espnet/yodas` 的 `ja000`＝YouTube 上傳者人工打的日文字幕）→ Whisper 訓練片段。在 App 環境執行：

  .venv\\Scripts\\python.exe -X utf8 tuning\\train\\prep_yodas.py 0 1        處理第 0、1 包（要先下載到 cache/yodas/）

來源：Hugging Face `espnet/yodas`（CC-BY-3.0，不用登入；11-27 使用者同意先下載 2 包約 2GB 做測試）。
每包約 10 小時、9000 句，每句一個 wav（已切好、附字幕）。

為什麼要過濾：上傳者的字幕有的是精簡、改寫、翻譯，不是逐字稿。
1. 每句用 Whisper（large-v3，和 App 同一個模型）聽一次，和字幕算錯字率（CER，和 eval_asr 同一套正規化）。
2. 錯字率 ≤ MAX_CER 才收：字幕大致照著講。0 < CER 的句子是 Whisper 能學到東西的地方（人工字幕很少打錯字，
   和 E92 的 OCR 不同）；CER = 0 的也收一些，讓模型不要忘記本來就會的。
3. 沒有日文字（表情符號、英文）、太短（< 3 字）、太長（> 30 秒）的不要。
輸出：`tuning/train_data/yodas/yodas-<包>.pcm`（收下的句子接起來，16kHz）＋`.train.json`（start、end、text、cer）。
處理完刪掉 `cache/yodas/` 裡那一包的壓縮檔（不留大檔）。
"""
from __future__ import annotations

import argparse
import io
import json
import re
import sys
import tarfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from eval_asr import cer, normalize  # noqa: E402

SRC = ROOT / "cache" / "yodas" / "data" / "ja000"
OUT = ROOT / "tuning" / "train_data" / "yodas"
MAX_CER = 0.30
SR = 16000
_JA = re.compile(r"[ぁ-んァ-ヶ一-龯]")


def read_wav(data: bytes) -> np.ndarray:
    import wave

    with wave.open(io.BytesIO(data)) as w:
        sr, ch, width = w.getframerate(), w.getnchannels(), w.getsampwidth()
        raw = w.readframes(w.getnframes())
    if width != 2:
        raise ValueError(f"只支援 16 位元 wav（這個是 {width * 8} 位元）")
    a = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768
    if ch > 1:
        a = a.reshape(-1, ch).mean(axis=1)
    if sr != SR:
        n = int(round(a.size * SR / sr))
        a = np.interp(np.linspace(0, a.size - 1, n), np.arange(a.size), a).astype(np.float32)
    return a


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("shards", nargs="+", type=int)
    ap.add_argument("--keep-archive", action="store_true")
    args = ap.parse_args()
    from live_translator.gpu import setup_cuda_dlls

    setup_cuda_dlls()   # 讓 CTranslate2 找得到 cuBLAS（要在 import faster_whisper 之前）
    from faster_whisper import WhisperModel

    model = WhisperModel("large-v3", device="cuda", compute_type="int8_float16")
    OUT.mkdir(parents=True, exist_ok=True)
    for sh in args.shards:
        name = f"{sh:08d}"
        texts = {}
        for line in (SRC / "text" / f"{name}.txt").read_text(encoding="utf-8").splitlines():
            if " " in line:
                k, t = line.split(" ", 1)
                texts[k] = t.strip()
        kept, pcm, pos = [], [], 0.0
        stats = {"total": 0, "skip": 0, "cer0": 0, "kept": 0, "reject": 0}
        with tarfile.open(SRC / "audio" / f"{name}.tar.gz", "r:gz") as tar:
            for m in tar:
                if not m.name.endswith(".wav"):
                    continue
                utt = Path(m.name).stem
                text = texts.get(utt, "")
                stats["total"] += 1
                if not _JA.search(text) or len(normalize(text)) < 3:
                    stats["skip"] += 1
                    continue
                a = read_wav(tar.extractfile(m).read())
                dur = a.size / SR
                if not 1.0 <= dur <= 30:
                    stats["skip"] += 1
                    continue
                segs, _ = model.transcribe(a, language="ja", beam_size=5, condition_on_previous_text=False,
                                           without_timestamps=True, vad_filter=False)
                hyp = "".join(s.text for s in segs)
                c = cer(hyp, text)
                if c > MAX_CER:
                    stats["reject"] += 1
                    continue
                stats["kept"] += 1
                stats["cer0"] += c == 0
                kept.append({"start": round(pos, 3), "end": round(pos + dur, 3), "text": text, "cer": round(c, 3),
                             "utt": utt, "whisper": hyp})
                pcm.append(a)
                pos += dur
                if stats["total"] % 500 == 0:
                    print(f"[yodas {name}] {stats}", flush=True)
        audio = np.concatenate(pcm) if pcm else np.zeros(0, np.float32)
        (np.clip(audio, -1, 1) * 32767).astype("<i2").tofile(OUT / f"yodas-{name}.pcm")
        (OUT / f"yodas-{name}.train.json").write_text(json.dumps(kept, ensure_ascii=False, indent=0), encoding="utf-8")
        hours = audio.size / SR / 3600
        print(f"[yodas {name}] 完成：{stats}；收下 {hours:.2f} 小時", flush=True)
        if not args.keep_archive:
            (SRC / "audio" / f"{name}.tar.gz").unlink(missing_ok=True)


if __name__ == "__main__":
    main()
