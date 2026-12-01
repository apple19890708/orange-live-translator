"""即時辨識比精聽差的原因：逐項拆解（queue「即時辨識比精聽差的原因」）。

照即時模式跑案例（可加暖身，E98），把每次「定稿辨識」交給 Whisper 的聲音和提示詞記下來；
挑出含目標詞位置的那幾次，逐項換成精聽的做法重聽，看哪一項讓目標詞出現：

  base      即時原本的呼叫（重現）
  ts        改成帶時間戳解碼（精聽是這樣，即時是 without_timestamps）
  nohot     不給辨識提示詞（hotwords）
  noprompt  不給任何提示詞（範例句＋前文都拿掉）
  noseed    只拿掉範例句，保留前文
  ctx10     前面多給 10 秒聲音（像精聽的長視窗），帶時間戳、只取和本句重疊的段落
  ctx10+5   前 10 秒＋後 5 秒
  refine    用精聽的設定聽「本句前 10 秒～後 5 秒」（VAD、沿用前文、無提示詞）

  .venv\\Scripts\\python.exe -X utf8 tuning\\nightly\\live_vs_refine.py --warmup 30
"""
from __future__ import annotations

import argparse
import queue
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
TUNING = HERE.parent
sys.path.insert(0, str(TUNING))
sys.path.insert(0, str(TUNING.parent / "src"))

import yaml  # noqa: E402
from run_cases import with_warmup, warmup_audio  # noqa: E402

from live_translator.asr.filters import clean_text  # noqa: E402
from live_translator.asr.streamer import StreamingRecognizer, build_engine, normalize_loudness  # noqa: E402
from live_translator.audio.file_source import load_audio  # noqa: E402
from live_translator.config import glossary_hotwords, load_config, load_glossary  # noqa: E402

SR = 16000
# 案例 → （要出現的詞, 即時聽錯的寫法）
TARGETS = {"C09": ("身バレ", "ミバ"), "C10": ("ぎっくり", "ぎっこり"), "C11": ("通訳", "つおやく"), "C12": ("フット", "沸騰")}


def run_live(audio: np.ndarray, cfg, engine) -> list[dict]:
    """照即時模式跑一次，記下每次定稿辨識的輸入與輸出。"""
    calls: list[dict] = []
    orig = engine.transcribe
    holder: dict = {}

    def spy(a, final, prompt=None, lang=None):
        out = orig(a, final, prompt=prompt, lang=lang)
        if final:
            end = holder["r"].stream_time
            calls.append({"audio": a.copy(), "prompt": prompt, "lang": lang, "end": end,
                          "start": end - a.size / SR, "text": out})
        return out

    engine.transcribe = spy
    q: "queue.Queue[np.ndarray]" = queue.Queue()
    r = StreamingRecognizer(cfg.asr, q, lambda ev: None, engine)
    holder["r"] = r
    r.always_sentence_check = True
    r.start()
    for i in range(0, audio.size, SR // 10):
        q.put(audio[i:i + SR // 10])
        while q.qsize() > 20:
            time.sleep(0.01)
    q.put(np.zeros(SR * 2, np.float32))
    while not q.empty():
        time.sleep(0.1)
    time.sleep(3)
    r.stop()
    engine.transcribe = orig
    return calls


def decode(engine, audio, prompt, lang, *, ts=False, hot=True, clip=None) -> str:
    cfg = engine.cfg
    audio = normalize_loudness(audio, cfg.get("normalize_dbfs"))
    segs, _ = engine.model.transcribe(
        audio, language=lang or "ja", beam_size=int(cfg.get("beam_size", 5)), best_of=1,
        temperature=list(cfg.get("temperatures", [0.0, 0.2, 0.4])),
        compression_ratio_threshold=float(cfg.get("compression_ratio_threshold", 2.4)),
        log_prob_threshold=float(cfg.get("log_prob_threshold", -1.0)),
        repetition_penalty=float(cfg.get("repetition_penalty", 1.0)),
        hotwords=(engine.hotwords.get(lang or "ja") or None) if hot else None,
        condition_on_previous_text=False, initial_prompt=prompt or None, vad_filter=False,
        without_timestamps=not ts, no_speech_threshold=0.6)
    out = []
    for s in segs:
        if clip and (s.end < clip[0] or s.start > clip[1]):
            continue
        out.append(s.text)
    return clean_text("".join(out))


def refine_like(engine, audio, lang) -> str:
    segs, _ = engine.model.transcribe(
        audio, language=lang or "ja", beam_size=5, temperature=[0.0, 0.2, 0.4],
        condition_on_previous_text=True, vad_filter=True, vad_parameters={"min_silence_duration_ms": 500},
        compression_ratio_threshold=2.4, log_prob_threshold=-1.0, no_speech_threshold=0.6)
    return clean_text("".join(s.text for s in segs))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cases", nargs="*", default=list(TARGETS))
    ap.add_argument("--warmup", type=float, default=0.0)
    ap.add_argument("--config", default=str(TUNING / "test_config.yaml"))
    ap.add_argument("--set", action="append", default=[], help="臨時覆蓋設定，例：asr.prompt_seed=…")
    args = ap.parse_args()
    cfg = load_config(args.config)
    from eval_translation import set_value
    for kv in args.set:
        k, v = kv.split("=", 1)
        set_value(cfg, k, v)
    auto = cfg.translate.get("auto_glossary")
    glossary = load_glossary(cfg.translate.get("glossary"), auto)
    engine = build_engine(cfg.asr)
    engine.add_hotwords("ja", glossary_hotwords(cfg.asr, glossary, auto))
    seed = str(cfg.asr.get("prompt_seed", "") or "")
    warm = warmup_audio(args.warmup) if args.warmup else np.zeros(0, np.float32)
    cases = {c["id"]: c for c in yaml.safe_load((TUNING / "cases" / "cases.yaml").read_text(encoding="utf-8"))}
    score: dict[str, list[int]] = {}
    for cid in args.cases:
        good, bad = TARGETS[cid]
        audio, offset = with_warmup(load_audio(TUNING / "cases" / cases[cid]["audio"]), warm)
        calls = [c for c in run_live(audio, cfg, engine) if c["end"] > offset]
        # 含目標詞或聽錯寫法的那幾次；都沒有就取全部（案例很短）
        hit = [c for c in calls if good in c["text"] or bad in c["text"]] or calls
        print(f"\n## {cid}（要「{good}」，錯成「{bad}」）暖身 {args.warmup:.0f} 秒")
        for c in hit:
            a, p, lang = c["audio"], c["prompt"], c["lang"]
            s0, s1 = int(c["start"] * SR), int(c["end"] * SR)
            pre = audio[max(0, s0 - 10 * SR):s1]
            both = audio[max(0, s0 - 10 * SR):min(audio.size, s1 + 5 * SR)]
            lead = (s0 - max(0, s0 - 10 * SR)) / SR
            span = (lead - 0.3, lead + a.size / SR + 0.3)
            body = p[len(seed):] if p and seed and p.startswith(seed) else p
            variants = {
                "base": decode(engine, a, p, lang),
                "ts": decode(engine, a, p, lang, ts=True),
                "nohot": decode(engine, a, p, lang, hot=False),
                "noprompt": decode(engine, a, None, lang),
                "noseed": decode(engine, a, body, lang),
                "ctx10": decode(engine, pre, p, lang, ts=True, clip=span),
                "ctx10+5": decode(engine, both, p, lang, ts=True, clip=span),
                "refine": refine_like(engine, both, lang),
            }
            print(f"- {c['start'] - offset:5.1f}～{c['end'] - offset:5.1f}s 即時：{c['text']}")
            for k, v in variants.items():
                ok = good in v
                score.setdefault(k, []).append(int(ok))
                print(f"  {'✅' if ok else '❌'} {k:9s} {v[:90]}")
    print("\n## 目標詞出現次數")
    for k, v in score.items():
        print(f"- {k:9s} {sum(v)}/{len(v)}")


if __name__ == "__main__":
    main()
