"""執行回歸測試案例（tuning/cases/cases.yaml）：每段錄音跑完整流程（辨識→修正清單→重新斷句→去口頭禪→翻譯），
檢查必須／不能出現的字，並把每句原文與譯文寫成報告（tuning/reports/）。

  .venv\\Scripts\\python.exe tuning\\run_cases.py            全部案例
  .venv\\Scripts\\python.exe tuning\\run_cases.py C03 C04    只跑指定案例
  .venv\\Scripts\\python.exe tuning\\run_cases.py --note "改了XX"   報告裡記下這次改了什麼
  .venv\\Scripts\\python.exe tuning\\run_cases.py C12 C13 --warmup 300
      長時間串流模式：每個案例前面先接 300 秒同一位主播（白玖ウタノ）的真實錄音，一路連續辨識、翻譯，
      只檢查案例那一段。用來重現「案例單獨跑都對、長時間直播才錯」的問題（C12、C13）。

結束代碼：有「退步」（不在 known_fail 的檢查失敗）時為 1。
"""
from __future__ import annotations

import argparse
import os
import queue
import sys
import time
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "src"))
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

import numpy as np  # noqa: E402
import yaml  # noqa: E402

from live_translator.asr.streamer import StreamingRecognizer, build_engine  # noqa: E402
from live_translator.audio.file_source import load_audio  # noqa: E402
from live_translator.config import apply_corrections, glossary_hotwords, load_config, load_corrections, load_glossary  # noqa: E402
from live_translator.events import SubtitleEvent  # noqa: E402
from live_translator.segmenter import Segmenter  # noqa: E402
from live_translator.translate import build_translator  # noqa: E402
from live_translator.translate.worker import TranslationWorker  # noqa: E402

SR = 16000
# --warmup 用的暖身錄音：白玖ウタノ的基準錄音（C08～C13 都是她的直播），依序接起來取最後 N 秒
WARMUP_FILES = [HERE / "benchmark" / "utano_announce.pcm"] + sorted((HERE / "benchmark" / "mae").glob("*.pcm"))


def warmup_audio(seconds: float) -> np.ndarray:
    """回傳 seconds 秒的暖身錄音（不夠長就全部）。"""
    if seconds <= 0:
        return np.zeros(0, np.float32)
    parts = [load_audio(str(f)) for f in WARMUP_FILES if f.exists()]
    audio = np.concatenate(parts) if parts else np.zeros(0, np.float32)
    return audio[-int(seconds * SR):]


def with_warmup(audio: np.ndarray, warm: np.ndarray) -> tuple[np.ndarray, float]:
    """暖身錄音＋1 秒靜音＋案例錄音；回傳接好的錄音和案例開始的秒數。"""
    if warm.size == 0:
        return audio, 0.0
    gap = np.zeros(SR, np.float32)
    return np.concatenate([warm, gap, audio]), (warm.size + gap.size) / SR


# 延遲修正的統計（累計）：重聽幾句、換掉幾句
REVISE_STATS = {"checked": 0, "changed": 0}


def fix_seed() -> None:
    """定稿聽不清楚時 Whisper 會抽樣重猜；固定種子後，同一設定、同樣順序重跑的結果完全相同（12-25，E229）。"""
    import ctranslate2

    ctranslate2.set_random_seed(1234)


def recognize(audio: np.ndarray, cfg, engine, corrections) -> list[SubtitleEvent]:
    """跑辨識＋修正清單＋重新斷句，回傳依時間排序的定稿句子。"""
    finals: dict[int, SubtitleEvent] = {}

    def deliver(ev: SubtitleEvent) -> None:
        if ev.state == "final":
            finals[ev.id] = ev
        elif ev.state == "revise" and ev.id in finals:   # 延遲修正（asr.revise_after_s）：換成重聽的原文
            finals[ev.id] = SubtitleEvent(ev.id, "final", ev.source, start=ev.start, end=ev.end, lang=ev.lang)
            REVISE_STATS["changed"] += 1
        elif ev.state in ("retract", "drop"):
            finals.pop(ev.id, None)

    seg = Segmenter(deliver, enabled=bool(cfg.asr.get("resegment", True)),
                    split=bool(cfg.asr.get("resegment_split", True)))

    def route(ev: SubtitleEvent) -> None:
        if corrections and ev.state in ("partial", "final", "revise") and ev.source:
            ev.source = apply_corrections(ev.source, corrections)
        seg.feed(ev)

    q: "queue.Queue[np.ndarray]" = queue.Queue()
    r = StreamingRecognizer(cfg.asr, q, route, engine)
    r.always_sentence_check = True   # 模擬即時播放，結果不受電腦負載影響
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
    seg.flush()
    REVISE_STATS["checked"] += r.revise_checks
    return sorted(finals.values(), key=lambda e: (e.start, e.id))


# B1 評測的統計（累計）：重翻幾次、改了幾句、重翻結果有問題沒採用幾句
LOOKAHEAD_STATS = {"tried": 0, "changed": 0, "bad": 0}


def trim_log(cfg) -> None:
    """評測每翻完一段就檢查 Ollama 自己的紀錄檔，超過 log.trim_ollama_log_mb 就清空。
    程式本身只在啟動時清，連續跑評測幾天沒開程式時長到 55GB（12-13）。"""
    from live_translator.translate.ollama import trim_ollama_log

    freed = trim_ollama_log(float((cfg.get("log", {}) or {}).get("trim_ollama_log_mb", 500) or 0))
    if freed:
        print(f"[清理] 清掉 Ollama 紀錄檔 {freed / 1024 / 1024:.0f}MB", flush=True)


def translate(finals: list[SubtitleEvent], translator, cfg) -> list[tuple[SubtitleEvent, str]]:
    w = TranslationWorker(translator, lambda e: None, int(cfg.translate.get("context_sentences", 4)),
                         memory_size=int(cfg.translate.get("memory_size", 0)))
    out = []
    # B1 實驗（只在評測模擬）：下一句定稿後，把上一句連同下一句原文一起重翻，取第一行當上一句的新譯文
    look = float(cfg.translate.get("lookahead_gap_s", 0) or 0)
    from live_translator.translate.fillers import strip_ja_fillers

    prev = None  # (out 的索引, 原文, 翻上一句時的前文)
    stats = LOOKAHEAD_STATS  # cfg.translate 每次讀取都是新的複本，統計要放模組變數
    for ev in finals:
        ctx_before = list(w.context)
        res = w._translate([ev])
        mt = strip_ja_fillers(ev.source) if (ev.lang or "ja") == "ja" else ev.source
        if look and prev is not None and mt and ev.start - out[prev[0]][0].end <= look:
            k, pmt, pctx = prev
            try:
                new = translator.translate_batch([pmt, mt], pctx, out[k][0].lang or "ja")[0]
            except Exception:
                new = ""
            stats["tried"] += 1
            # 重翻的譯文有問題（殘留假名、吐出提示詞…）就沿用原本的，和即時程式的品質檢查一致
            from live_translator.translate.quality import problems

            keep = [v for g, v in (getattr(translator, "glossary", None) or {}).items() if g and v and g in pmt]
            if new and problems(new, pmt, pctx, keep):
                stats["bad"] += 1
                new = ""
            if new and new != out[k][1]:
                stats["changed"] += 1
                out[k] = (out[k][0], new)
        if res and res[0].state == "translated":
            out.append((ev, res[0].target))
            prev = (len(out) - 1, mt, ctx_before) if mt else None
        else:
            out.append((ev, ""))  # 整句都是口頭禪，不翻
            prev = None
    trim_log(cfg)
    return out


def check(case: dict, asr: str, tgt: str) -> list[tuple[str, bool]]:
    results = []
    for w in case.get("asr_contains", []) or []:
        results.append((f"asr_contains:{w}", any(x in asr for x in str(w).split("|"))))
    for w in case.get("asr_not_contains", []) or []:
        results.append((f"asr_not_contains:{w}", w not in asr))
    for w in case.get("tgt_contains", []) or []:
        results.append((f"tgt_contains:{w}", any(x in tgt for x in str(w).split("|"))))
    for w in case.get("tgt_not_contains", []) or []:
        results.append((f"tgt_not_contains:{w}", w not in tgt))
    for k in case.get("known_fail", []) or []:
        kind, _, w = k.partition(":")
        ok = (w in asr) if kind == "asr_contains" else (w in tgt) if kind == "tgt_contains" else False
        results.append((k, ok))
    return results


def set_value(cfg: dict, dotted: str, value: str) -> None:
    """臨時改設定（--set a.b=值）；值能當 JSON 解析就用解析結果（數字、true/false）。"""
    import json

    keys = dotted.split(".")
    d = cfg
    for k in keys[:-1]:
        d = d.setdefault(k, {})
    try:
        value = json.loads(value)
    except ValueError:
        pass
    d[keys[-1]] = value


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("ids", nargs="*")
    ap.add_argument("--note", default="", help="這次改了什麼（寫進報告）")
    ap.add_argument("--set", action="append", default=[], help="臨時改設定，例：translate.model=qwen3:8b")
    ap.add_argument("--warmup", type=float, default=0, help="長時間串流模式：案例前先接幾秒暖身錄音（只檢查案例那段）")
    args = ap.parse_args()
    fix_seed()

    cases = yaml.safe_load((HERE / "cases" / "cases.yaml").read_text(encoding="utf-8"))
    if args.ids:
        cases = [c for c in cases if c["id"] in args.ids]
    cfg = load_config()
    for kv in args.set:
        k, _, v = kv.partition("=")
        set_value(cfg, k, v)
    gpath, auto = cfg.translate.get("glossary"), cfg.translate.get("auto_glossary")
    glossary, corrections = load_glossary(gpath, auto), load_corrections(gpath, auto)
    engine = build_engine(cfg.asr)
    engine.add_hotwords("ja", glossary_hotwords(cfg.asr, glossary, cfg.translate.get("auto_glossary")))
    translator = build_translator(cfg.translate, glossary)

    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    lines = [f"# 回歸測試報告 {stamp}", "",
             f"- 辨識：{cfg.asr.get('engine', 'whisper')} / {cfg.asr['model']}",
             f"- 翻譯：{cfg.translate['model']}，依語言：{dict(cfg.translate.get('models') or {})}"]
    if args.note:
        lines.append(f"- 這次的修改：{args.note}")
    warm = warmup_audio(args.warmup)
    if warm.size:
        lines.append(f"- 長時間串流模式：每個案例前先接 {warm.size / SR:.0f} 秒暖身錄音（只檢查案例那段）")
    lines.append("")
    summary, regressions, improved = [], 0, []
    for case in cases:
        t0 = time.perf_counter()
        audio, offset = with_warmup(load_audio(str(HERE / "cases" / case["audio"])), warm)
        finals = recognize(audio, cfg, engine, corrections)
        pairs = translate(finals, translator, cfg)
        if offset:
            # 只看案例那段（句子中點落在案例裡）；時間改回從案例開頭算
            pairs = [(e, t) for e, t in pairs if (e.start + e.end) / 2 >= offset]
            for e, _t in pairs:
                e.start, e.end = e.start - offset, e.end - offset
        asr = "".join(e.source for e, _ in pairs)
        tgt = "".join(t for _, t in pairs)
        known = set(case.get("known_fail", []) or [])
        results = check(case, asr, tgt)
        fails = [k for k, ok in results if not ok and k not in known]
        newly_ok = [k for k, ok in results if ok and k in known]
        regressions += len(fails)
        improved += [f"{case['id']} {k}" for k in newly_ok]
        status = "✅ 通過" if not fails else f"❌ 退步 {len(fails)} 項"
        summary.append(f"| {case['id']} | {case['title']} | {status} | {time.perf_counter() - t0:.0f}s |")
        print(f"{case['id']} {status}  {', '.join(fails)}", flush=True)
        lines += [f"## {case['id']} {case['title']}", "", f"結果：{status}", ""]
        for k, ok in results:
            mark = "✅" if ok else ("⚪ 已知做不到" if k in known else "❌")
            lines.append(f"- {mark} `{k}`")
        lines += ["", "| 時間 | 原文 | 譯文 |", "|---|---|---|"]
        for e, t in pairs:
            lines.append(f"| {e.start:5.1f}s | {e.source.replace('|', '｜')} | {t.replace('|', '｜') or '（口頭禪，不翻）'} |")
        lines.append("")
    head = ["| 案例 | 內容 | 結果 | 耗時 |", "|---|---|---|---|"] + summary
    if improved:
        head += ["", "已知做不到的項目這次通過了（可以考慮把它改成正式檢查）：" + "、".join(improved)]
    lines[6:6] = head + [""]
    out = HERE / "reports" / f"{stamp}.md"
    out.parent.mkdir(exist_ok=True)
    out.write_text("\n".join(lines), encoding="utf-8")
    # 報告只留最新 60 份（數字已記在 experiments.md；不讓 reports 無限變大）
    from live_translator.housekeeping import prune
    prune(HERE / "reports", "20??????-*.md", keep=60)
    print(f"\n退步 {regressions} 項；報告：{out}")
    translator.unload()
    sys.exit(1 if regressions else 0)


if __name__ == "__main__":
    main()
