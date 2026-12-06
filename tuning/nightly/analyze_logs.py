"""夜間分析使用者的直播錄音：沒有標準答案，也能找出「可能漏聽」和「詞彙候選」。

  .venv\\Scripts\\python.exe -X utf8 tuning\\nightly\\analyze_logs.py            # 最近一份還沒分析的錄音
  .venv\\Scripts\\python.exe -X utf8 tuning\\nightly\\analyze_logs.py --all      # 全部還沒分析的錄音
  .venv\\Scripts\\python.exe -X utf8 tuning\\nightly\\analyze_logs.py logs\\live-20261124-184811.pcm

做法：
1. 同一份錄音（`logs/live-*.pcm`）用離線精聽（`refine.transcribe_file`，整段、前後文完整）再辨識一次。
2. 和當場的即時字幕（同名 `.srt`，時間軸一致）整份逐字對齊。
3. 精聽有、即時幾乎沒有對到的句子 → 「可能漏聽」，附時間，之後可以剪成回歸案例。
4. 同一位置聽成不同字、而且含片假名的片段 → 「詞彙候選」，跨場次累計出現次數。

精聽也可能聽錯（例：整理券→生理券），所以這裡只是「候選」，要經過量測才會進修正清單或詞彙表。
精聽結果存在 `cache/nightly/analysis/`（使用者的私人資料，不提交），重跑時直接讀取。

輸出：`tuning/reports/logs-analysis-YYYYMMDD-HHMMSS.md`（同一天跑多次不會互相覆蓋）
"""
from __future__ import annotations

import argparse
import difflib
import json
import re
import sys
import time
from collections import Counter
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from live_translator.config import apply_corrections, load_config, load_corrections  # noqa: E402
from live_translator.refine import _NORM, Line, _flatten, read_live_srt  # noqa: E402
from live_translator.subtitles.formats import _ts  # noqa: E402

LOGS = ROOT / "logs"
CACHE = ROOT / "cache" / "nightly" / "analysis"
REPORTS = ROOT / "tuning" / "reports"
DONE = CACHE / "done.json"
KATA = re.compile(r"[ァ-ヺー]{2,}")


def refine_cached(pcm: Path, cfg, engine_box: list) -> list[Line]:
    """離線精聽（結果快取）。engine_box 讓多份錄音共用同一個模型。"""
    out = CACHE / (pcm.stem + ".refined.json")
    if out.exists():
        return [Line(**d) for d in json.loads(out.read_text(encoding="utf-8"))]
    from live_translator.asr.streamer import WhisperEngine
    from live_translator.audio.file_source import load_audio
    from live_translator.refine import transcribe_file

    if not engine_box:
        engine_box.append(WhisperEngine(dict(cfg.asr)))
    audio = load_audio(str(pcm))
    t0 = time.perf_counter()
    lines = transcribe_file(audio, cfg, engine_box[0])
    corr = load_corrections(cfg.translate.get("glossary"), cfg.translate.get("auto_glossary"))
    for ln in lines:
        ln.source = apply_corrections(ln.source, corr)
    print(f"[analyze] {pcm.name}：{audio.size / 16000 / 60:.1f} 分鐘，精聽 {time.perf_counter() - t0:.0f} 秒")
    CACHE.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps([ln.__dict__ for ln in lines], ensure_ascii=False, indent=0), encoding="utf-8")
    return lines


def align(live: list[Line], refined: list[Line]):
    """整份逐字對齊。回傳：每句精聽有幾個字在即時版對到、以及「同位置不同字」的片段。"""
    a, a_owner = _flatten(live)
    b, b_owner = _flatten(refined)
    matched = [0] * len(refined)
    total = [0] * len(refined)
    for k in b_owner:
        total[k] += 1
    diffs, terms = [], []
    for op, i1, i2, j1, j2 in difflib.SequenceMatcher(None, a, b, autojunk=False).get_opcodes():
        if op == "equal":
            for k in range(j1, j2):
                matched[b_owner[k]] += 1
        elif max(i2 - i1, j2 - j1) <= 12 and b:
            # 往兩邊延伸到整個片假名詞，連「アオ→アオイ」這種差一個字的也抓得到
            (ki1, ki2), (kj1, kj2) = _kata_span(a, i1, i2), _kata_span(b, j1, j2)
            xs, ys = a[ki1:ki2], b[kj1:kj2]
            r = refined[b_owner[min(j1, len(b) - 1)]]
            if op == "replace" and max(i2 - i1, j2 - j1) >= 2:
                diffs.append((r, a[max(0, i1 - 3):i2 + 3], b[max(0, j1 - 3):j2 + 3], a[i1:i2], b[j1:j2]))
            changed = a[i1:i2] + b[j1:j2]
            if xs != ys and changed and all(_kata(c) for c in changed) and                     (KATA.fullmatch(xs or "-") or KATA.fullmatch(ys or "-")):
                terms.append((r, a[max(0, ki1 - 3):ki2 + 3], b[max(0, kj1 - 3):kj2 + 3], xs, ys))
    return matched, total, diffs, terms, len(a), len(b)


def _kata(ch: str) -> bool:
    return "ァ" <= ch <= "ヺ" or ch == "ー"


def _kata_span(s: str, i: int, j: int) -> tuple[int, int]:
    while i > 0 and _kata(s[i - 1]):
        i -= 1
    while j < len(s) and _kata(s[j]):
        j += 1
    return i, j


def _norm(text: str) -> str:
    return _NORM.sub("", text)


def looks_hallucinated(text: str) -> bool:
    """精聽自己的幻聽（例：「8080…」重複上百次）：字種太少。"""
    t = _norm(text)
    return len(t) >= 12 and len(set(t)) / len(t) < 0.2


def local_coverage(ln: Line, live: list[Line], pad: float = 2.5) -> float:
    """只和同一時間附近（前後 pad 秒）的即時字幕比：精聽這句有多少字在即時版出現。
    整份對齊遇到重複的句子（同一句講好幾次）會對錯位置，所以漏聽用時間就近比對。"""
    import difflib

    ref = _norm(ln.source)
    hyp = "".join(_norm(x.source) for x in live if x.start < ln.end + pad and x.end > ln.start - pad)
    if not ref:
        return 1.0
    sm = difflib.SequenceMatcher(None, hyp, ref, autojunk=False)
    return sum(b.size for b in sm.get_matching_blocks()) / len(ref)


def overlaps(ln: Line, live: list[Line], pad: float = 1.0) -> bool:
    return any(x.start < ln.end + pad and x.end > ln.start - pad for x in live)


def analyze(pcm: Path, cfg, engine_box: list) -> dict | None:
    srt = pcm.with_suffix(".srt")
    if not srt.exists() or pcm.stat().st_size < 16000 * 2 * 30:   # 不到 30 秒不分析
        return None
    live = read_live_srt(srt)
    refined = refine_cached(pcm, cfg, engine_box)
    matched, total, diffs, terms, n_live, n_ref = align(live, refined)
    hallu = [ln for ln in refined if looks_hallucinated(ln.source)]
    missed = []
    for ln in refined:
        if ln in hallu or len(_norm(ln.source)) < 5:
            continue
        cov = local_coverage(ln, live)
        if cov < 0.3:
            missed.append((ln, cov, overlaps(ln, live)))
    return {"pcm": pcm, "minutes": pcm.stat().st_size / 32000 / 60, "live": live, "refined": refined,
            "n_live": n_live, "n_ref": n_ref, "missed": missed, "hallu": hallu, "diffs": diffs, "terms": terms}


def pending(args) -> list[Path]:
    if args.files:
        return [Path(f) for f in args.files]
    done = set(json.loads(DONE.read_text(encoding="utf-8"))) if DONE.exists() else set()
    pcms = sorted(LOGS.glob("live-*.pcm"), key=lambda p: p.stat().st_mtime)
    todo = [p for p in pcms if p.name not in done and p.with_suffix(".srt").exists() and p.stat().st_size > 0]
    return todo if args.all else todo[-1:]


def write_report(results: list[dict], path: Path) -> None:
    L = [f"# 直播錄音分析（{datetime.now():%Y-%m-%d %H:%M}）", "",
         "沒有標準答案：拿離線精聽和當場的即時字幕比對。精聽也會聽錯，所以下面都是「候選」，要量測才採用。", ""]
    term_count: Counter = Counter()
    for res in results:
        missed = res["missed"]
        lost = sum(len(ln.source) for ln, _, _ in missed)
        L += [f"## {res['pcm'].name}（{res['minutes']:.0f} 分鐘）", "",
              f"- 即時字幕 {len(res['live'])} 句、{res['n_live']} 字；精聽 {len(res['refined'])} 句、{res['n_ref']} 字",
              f"- 可能漏聽：{len(missed)} 句、約 {lost} 字（精聽有，前後 2.5 秒內的即時字幕對到不到 30%）",
              f"- 精聽自己幻聽、已排除：{len(res['hallu'])} 句",
              f"- 同位置聽成不同字：{len(res['diffs'])} 處，片假名詞不一致 {len(res['terms'])} 處", ""]
        if missed:
            L += ["### 可能漏聽", "",
                  "「即時有字幕」＝那段時間即時版有輸出別的內容（可能是聽錯而不是漏聽）；「無」＝即時版完全沒輸出。", "",
                  "| 時間 | 精聽內容 | 對到比例 | 即時有字幕 |", "|---|---|---|---|"]
            for ln, ratio, ov in missed:
                L.append(f"| {_ts(ln.start)[:8]}～{_ts(ln.end)[:8]} | {ln.source} | {ratio:.0%} | {'有' if ov else '無'} |")
            L.append("")
        if res["terms"]:
            L += ["### 片假名不一致", "", "| 時間 | 即時 | 精聽 | 精聽整句 |", "|---|---|---|---|"]
            for r, x, y, xs, ys in res["terms"]:
                L.append(f"| {_ts(r.start)[:8]} | {x} | {y} | {r.source} |")
                if KATA.fullmatch(ys or "-"):
                    term_count[ys] += 1
            L.append("")
    if term_count:
        L += ["## 詞彙候選（精聽寫法，本次出現次數）", "",
              "出現 2 次以上、而且跨場次重複的，才值得加進自動詞彙表後量測。", ""]
        L += [f"- {w}：{c}" for w, c in term_count.most_common(40)]
    path.write_text("\n".join(L) + "\n", encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser(description="分析直播錄音：可能漏聽、詞彙候選")
    ap.add_argument("files", nargs="*", help="指定錄音（預設：最近一份還沒分析的）")
    ap.add_argument("--all", action="store_true", help="全部還沒分析的錄音")
    ap.add_argument("-c", "--config", default=str(ROOT / "tuning" / "test_config.yaml"))
    args = ap.parse_args()
    cfg = load_config(args.config)
    todo = pending(args)
    if not todo:
        print("[analyze] 沒有需要分析的錄音")
        return
    engine_box: list = []
    results = []
    for pcm in todo:
        res = analyze(pcm, cfg, engine_box)
        if res:
            results.append(res)
    if engine_box:
        engine_box[0].close()
    if not results:
        print("[analyze] 錄音太短或沒有同名 .srt，略過")
        return
    REPORTS.mkdir(parents=True, exist_ok=True)
    out = REPORTS / f"logs-analysis-{datetime.now():%Y%m%d-%H%M%S}.md"
    write_report(results, out)
    # 不能無限變大（CLAUDE.md §4-9）：報告留 20 份、精聽快取留 30 份（錄音本身只留 3 場，快取多留一些給跨場次統計）
    from live_translator.housekeeping import prune

    prune(REPORTS, "logs-analysis-*.md", keep=20)
    prune(CACHE, "*.refined.json", keep=30)
    done = set(json.loads(DONE.read_text(encoding="utf-8"))) if DONE.exists() else set()
    done |= {r["pcm"].name for r in results}
    DONE.write_text(json.dumps(sorted(done), ensure_ascii=False), encoding="utf-8")
    print(f"[analyze] 報告：{out}")


if __name__ == "__main__":
    main()
