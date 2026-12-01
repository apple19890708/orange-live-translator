"""Whisper large-v3 LoRA 微調（日文直播閒聊）。在訓練環境 `.venv-train`（GPU 版 PyTorch）執行：

  .venv-train\\Scripts\\python.exe -X utf8 tuning\\train\\train_whisper_lora.py --name ja-ft1
  .venv-train\\Scripts\\python.exe -X utf8 tuning\\train\\train_whisper_lora.py --name ja-ft1 --epochs 2 --lr 1e-4

資料：`--data` 指定的資料夾裡的 `*.train.json`＋同名 `.pcm`。預設 `tuning/train_data/yodas/`（`tuning/train/prep_yodas.py` 產生）。
`tuning/train_data/ja/`（剪輯字幕 OCR）經 E92 確認錯字太多，不拿來訓練。
評分組（`tuning/benchmark/`）的影片絕對不拿來訓練（程式會檢查）。
基底模型：Hugging Face `openai/whisper-large-v3`（官方原始權重，11-27 使用者同意下載）。

輸出：
- `models/whisper-<name>/`：合併 LoRA 後轉成 faster-whisper（CTranslate2，float16）格式，
  App 的 `asr.model` 填這個資料夾路徑就能用；只在量測確定變好時才保留（不採用就刪掉）。
- 訓練紀錄印在畫面上；中間產物（合併後的 HF 權重）轉完就刪，不留大檔。
判斷要不要用：在 App 環境跑 `tuning/eval_asr_multi.py --set asr.model=models/whisper-<name>` 等，規則同 CLAUDE.md 第 2 節。
"""
from __future__ import annotations

import argparse
import json
import random
import re
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
TRAIN_DATA = ROOT / "tuning" / "train_data"
BASE = "openai/whisper-large-v3"
SR = 16000
_ODD = re.compile(r"[★☆♪♡❤◆◇■□●○▲△▼▽※]")


def load_segments(dirs: list[Path]) -> list[dict]:
    bench = {p.name.split(".")[0] for p in (ROOT / "tuning" / "benchmark").rglob("*.pcm")}
    segs = []
    for tp in sorted(p for d in dirs for p in d.glob("*.train.json")):
        vid = tp.name.split(".")[0]
        if vid in bench:
            raise SystemExit(f"{vid} 在評分組裡，不能拿來訓練")
        audio = np.fromfile(tp.parent / f"{vid}.pcm", dtype="<i2").astype(np.float32) / 32768
        for s in json.loads(tp.read_text(encoding="utf-8")):
            text = _ODD.sub("", s["text"]).strip()
            a = audio[int(s["start"] * SR):int(s["end"] * SR)]
            if text and 0.5 <= a.size / SR <= 30:
                segs.append({"vid": vid, "audio": a, "text": text})
    return segs


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True, help="輸出 models/whisper-<name>")
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--rank", type=int, default=32)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--accum", type=int, default=4)
    ap.add_argument("--data", nargs="+", default=["yodas"], help="tuning/train_data/ 底下的資料夾")
    ap.add_argument("--val-frac", type=float, default=0.08, help="留一部分片段看驗證損失（防止過度擬合）")
    args = ap.parse_args()

    from peft import LoraConfig, get_peft_model
    from transformers import WhisperForConditionalGeneration, WhisperProcessor

    torch.manual_seed(0)
    random.seed(0)
    segs = load_segments([TRAIN_DATA / d for d in args.data])
    random.shuffle(segs)
    n_val = max(1, int(len(segs) * args.val_frac))
    val, train = segs[:n_val], segs[n_val:]
    hours = sum(s["audio"].size for s in train) / SR / 3600
    print(f"[train] 訓練 {len(train)} 段（{hours:.2f} 小時，{len({s['vid'] for s in train})} 部）、驗證 {len(val)} 段", flush=True)

    proc = WhisperProcessor.from_pretrained(BASE, language="japanese", task="transcribe")
    model = WhisperForConditionalGeneration.from_pretrained(BASE, torch_dtype=torch.bfloat16).cuda()
    model.config.forced_decoder_ids = None
    model.gradient_checkpointing_enable()
    model.enable_input_require_grads()
    model.config.use_cache = False
    lora = LoraConfig(r=args.rank, lora_alpha=args.rank * 2, lora_dropout=0.05,
                      target_modules=["q_proj", "k_proj", "v_proj", "out_proj", "fc1", "fc2"])
    model = get_peft_model(model, lora)
    model.print_trainable_parameters()

    prefix = proc.tokenizer.prefix_tokens   # <|startoftranscript|><|ja|><|transcribe|><|notimestamps|>
    eot = proc.tokenizer.eos_token_id

    def batch_of(items):
        feats = proc.feature_extractor([s["audio"] for s in items], sampling_rate=SR, return_tensors="pt").input_features
        ids = [prefix + proc.tokenizer.encode(s["text"], add_special_tokens=False) + [eot] for s in items]
        L = max(len(x) for x in ids)
        dec = torch.full((len(ids), L - 1), eot, dtype=torch.long)
        lab = torch.full((len(ids), L - 1), -100, dtype=torch.long)
        for i, x in enumerate(ids):
            dec[i, :len(x) - 1] = torch.tensor(x[:-1])
            lab[i, :len(x) - 1] = torch.tensor(x[1:])
            lab[i, :len(prefix) - 1] = -100      # 前綴（語言、任務）不算損失
        return feats.cuda().to(torch.bfloat16), dec.cuda(), lab.cuda()

    def val_loss() -> float:
        model.eval()
        tot = 0.0
        with torch.no_grad():
            for i in range(0, len(val), args.batch):
                f, d, l = batch_of(val[i:i + args.batch])
                tot += model(input_features=f, decoder_input_ids=d, labels=l).loss.item() * len(d)
        model.train()
        return tot / len(val)

    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr, weight_decay=0.01)
    steps = args.epochs * ((len(train) + args.batch * args.accum - 1) // (args.batch * args.accum))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / max(1, steps // 10)) * max(0.0, 1 - s / max(1, steps)))
    print(f"[train] 驗證損失（訓練前）{val_loss():.4f}；共 {steps} 步", flush=True)
    model.train()
    t0, step = time.time(), 0
    for ep in range(args.epochs):
        random.shuffle(train)
        for i in range(0, len(train), args.batch):
            f, d, l = batch_of(train[i:i + args.batch])
            loss = model(input_features=f, decoder_input_ids=d, labels=l).loss / args.accum
            loss.backward()
            if (i // args.batch + 1) % args.accum == 0 or i + args.batch >= len(train):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step(); sched.step(); opt.zero_grad()
                step += 1
                if step % 10 == 0:
                    print(f"[train] 第 {ep + 1} 輪 第 {step}/{steps} 步 損失 {loss.item() * args.accum:.4f}"
                          f"（{time.time() - t0:.0f} 秒）", flush=True)
        print(f"[train] 第 {ep + 1} 輪結束 驗證損失 {val_loss():.4f}", flush=True)

    # 合併 LoRA → 存 HF 格式 → 轉成 faster-whisper 格式 → 刪掉中間檔
    merged = model.merge_and_unload()
    tmp = ROOT / "cache" / f"whisper-{args.name}-hf"
    out = ROOT / "models" / f"whisper-{args.name}"
    merged.config.use_cache = True
    merged.to(torch.float16).save_pretrained(tmp)
    proc.save_pretrained(tmp)
    # transformers 5 只存 processor_config.json；faster-whisper／轉檔器要的是 preprocessor_config.json
    # （large-v3 是 128 個梅爾頻帶，少了這個檔會用預設 80 而辨識錯亂），從官方基底模型複製一份。
    from huggingface_hub import hf_hub_download

    shutil.copy(hf_hub_download(BASE, "preprocessor_config.json"), tmp / "preprocessor_config.json")
    del model, merged
    torch.cuda.empty_cache()
    from ctranslate2.converters import TransformersConverter

    if out.exists():
        shutil.rmtree(out)
    TransformersConverter(str(tmp), copy_files=["tokenizer.json", "preprocessor_config.json"]).convert(
        str(out), quantization="float16")
    shutil.rmtree(tmp, ignore_errors=True)
    (out / "train_info.json").write_text(json.dumps({
        "base": BASE, "segments": len(train), "hours": round(hours, 2), "epochs": args.epochs, "lr": args.lr,
        "rank": args.rank, "data": args.data, "videos": sorted({s["vid"] for s in train}),
        "time": time.strftime("%Y-%m-%d %H:%M")}, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"[train] 完成 → {out}（{time.time() - t0:.0f} 秒）", flush=True)


if __name__ == "__main__":
    main()
