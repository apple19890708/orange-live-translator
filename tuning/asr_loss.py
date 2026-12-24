"""聽錯造成多少翻譯損失：把「正確的日文原文」直接送翻譯，和「我們聽到的原文」的譯文一起對人工中文字幕算 chrF。

  .venv\\Scripts\\python.exe -X utf8 tuning\\asr_loss.py                    新人組 11 部＋對照組 2MQ7yk14EaI
  .venv\\Scripts\\python.exe -X utf8 tuning\\asr_loss.py 2Le67NO705Q        只跑一部
  .venv\\Scripts\\python.exe -X utf8 tuning\\asr_loss.py --set translate.models.ja=sakura-1.5b-qwen2.5-v1.0:q8

只用「日文人工字幕一行一行有時間軸」的影片（`*.ja_lines.json`，和中文字幕同一套時間）：
新人組（ホロライブ速報的人工 CC）與對照組的 2MQ7yk14EaI。鈐 Mae 調校組的日文答案是整段合併的，對不準句子，不用。

三種送翻譯的原文（同一個翻譯器、同樣的前文設定）：
- A「我們聽到的」：即時模式的辨識結果（和 eval_translation.py 相同，用辨識快取）。
- B「正確原文、我們的切句」：保留我們每一句的起訖時間，文字換成時間重疊最多的日文人工字幕。
  A 和 B 的差＝**只因為聽錯**造成的損失（切句一樣）。
- C「正確原文、字幕的切句」：直接用日文人工字幕一行一行翻。B 和 C 的差＝切句方式的影響（參考用）。

限制：
- 日文人工字幕是剪輯者整理過的（會刪口頭禪、改寫），不完全等於「說出來的話」，所以 B 也不是滿分的上限。
- 新人組的中文字幕疑似由日文字幕機器翻譯，和 B、C 的翻譯來源相同，會讓 B、C 偏高；只看相對大小。
- 一句我們的辨識可能跨好幾行字幕：逐句比較以「我們的一句」為單位，配上時間重疊的人工中文。
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "src"))

from eval_translation import (HELDOUT, NEWTALENT, TITLES, asr_cache_key, bench_title, chrf,  # noqa: E402
                              load_cached_finals, save_cached_finals, set_value, title_hw_for)
from run_cases import recognize, translate  # noqa: E402

from live_translator.asr.streamer import build_engine  # noqa: E402
from live_translator.audio.file_source import load_audio  # noqa: E402
from live_translator.config import glossary_hotwords, load_config, load_corrections, load_glossary  # noqa: E402
from live_translator.events import SubtitleEvent  # noqa: E402
from live_translator.translate import build_translator  # noqa: E402


_ZW = dict.fromkeys(map(ord, "\u200b\u200c\u200d\ufeff"))


def clean_ja(t: str) -> str:
    """字幕裡的零寬字元（新人組的 CC 很多）會被翻譯照抄，先拿掉。"""
    return t.translate(_ZW).strip()


def overlap(a0, a1, b0, b1) -> float:
    return max(0.0, min(a1, b1) - max(a0, b0))


def cer(hyp: str, ref: str) -> float:
    """字元錯誤率（編輯距離／答案長度），去掉標點空白後比。"""
    import re

    drop = re.compile(r"[\s、。！？!?,.…～~「」『』（）()・ー〜]")
    h, r = drop.sub("", hyp), drop.sub("", ref)
    if not r:
        return 0.0 if not h else 1.0
    prev = list(range(len(h) + 1))
    for i, rc in enumerate(r, 1):
        cur = [i] + [0] * len(h)
        for j, hc in enumerate(h, 1):
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (rc != hc))
        prev = cur
    return prev[-1] / len(r)


def oracle_same_cut(finals, ja_lines):
    """B：每行日文字幕分給時間重疊最多的那一句；沒分到字幕的句子保留空字串（不翻）。"""
    texts = [[] for _ in finals]
    for ln in ja_lines:
        best, bo = None, 0.0
        for i, e in enumerate(finals):
            o = overlap(e.start, e.end, ln["start"], ln["end"])
            if o > bo:
                best, bo = i, o
        if best is not None:
            texts[best].append(clean_ja(ln["text"]))
    out = []
    for e, t in zip(finals, texts):
        out.append(SubtitleEvent(id=e.id, state="final", source="".join(t), start=e.start, end=e.end, lang="ja"))
    return out


def oracle_lines(ja_lines):
    """C：日文字幕一行一句。"""
    return [SubtitleEvent(id=i, state="final", source=clean_ja(ln["text"]), start=ln["start"], end=ln["end"], lang="ja")
            for i, ln in enumerate(ja_lines) if clean_ja(ln["text"])]


def run_translate(events, translator, cfg):
    keep = [e for e in events if e.source]
    pairs = translate(keep, translator, cfg) if keep else []
    tr = {id(e): t for e, t in pairs}
    return [(e, tr.get(id(e), "")) for e in events]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("ids", nargs="*")
    ap.add_argument("--set", action="append", default=[])
    args = ap.parse_args()

    cfg = load_config()
    for kv in args.set:
        k, _, v = kv.partition("=")
        set_value(cfg, k, v)
    gpath, auto = cfg.translate.get("glossary"), cfg.translate.get("auto_glossary")
    glossary, corrections = load_glossary(gpath, auto), load_corrections(gpath, auto)
    engine = build_engine(cfg.asr)
    engine.add_hotwords("ja", glossary_hotwords(cfg.asr, glossary, auto))
    translator = build_translator(cfg.translate, glossary)
    thw = title_hw_for(cfg)

    items = sorted(NEWTALENT.glob("*.ja_lines.json")) + [HELDOUT / "2MQ7yk14EaI.ja_lines.json"]
    if args.ids:
        items = [p for p in items if p.name.split(".")[0] in args.ids]
    stamp = datetime.now().strftime("%Y%m%d-%H%M")
    rows, sents, dump = [], [], {}
    for p in items:
        vid = p.name.split(".")[0]
        pcm = p.with_name(f"{vid}.pcm")
        ja = json.loads(p.read_text(encoding="utf-8"))
        refs = json.loads(p.with_name(f"{vid}.ref.json").read_text(encoding="utf-8"))
        added = thw.apply(engine, bench_title(pcm)) if thw is not None else []
        ckey = asr_cache_key(cfg, vid, pcm, engine, corrections, added)
        finals = load_cached_finals(ckey)
        if finals is None:
            print(f"{vid} 沒有辨識快取，重新辨識", flush=True)
            finals = recognize(load_audio(str(pcm)), cfg, engine, corrections)
            save_cached_finals(ckey, finals)
        finals = [e for e in finals if any(e.start < r["end"] + 1.5 and e.end > r["start"] - 1.5 for r in refs)]
        refall = "".join(r["text"] for r in refs)
        res = {}
        for name, evs in (("A", finals), ("B", oracle_same_cut(finals, ja)), ("C", oracle_lines(ja))):
            # 每種都用同樣的標題設定（前文由 translate() 每次新建的 TranslationWorker 管理）
            translator.set_topic(TITLES.get(vid, ""))
            translator.set_title_names(bench_title(pcm))
            res[name] = run_translate(evs, translator, cfg)
        sc = {k: chrf("".join(t for _, t in v), refall) for k, v in res.items()}
        rows.append((vid, sc["A"], sc["B"], sc["C"], len(finals)))
        print(f"{vid} 聽到的 {sc['A']:.1f}　正確原文（同切句）{sc['B']:.1f}　正確原文（字幕切句）{sc['C']:.1f}", flush=True)
        dump[vid] = {k: [{"start": e.start, "end": e.end, "src": e.source, "zh": t} for e, t in v] for k, v in res.items()}
        for (ea, ta), (eb, tb) in zip(res["A"], res["B"]):
            zh = "".join(r["text"] for r in refs if overlap(ea.start, ea.end, r["start"], r["end"]) > 0.3 * (r["end"] - r["start"]))
            if not zh or not eb.source:
                continue
            ca, cb = chrf(ta, zh), chrf(tb, zh)
            sents.append({"vid": vid, "start": ea.start, "heard": ea.source, "truth": eb.source, "cer": cer(ea.source, eb.source),
                          "zh_ref": zh, "zh_A": ta, "zh_B": tb, "chrf_A": ca, "chrf_B": cb})
    translator.unload()

    def avg(i):
        return sum(r[i] for r in rows) / len(rows)

    # 逐句分類（以我們的一句為單位）
    def cls(s):
        if s["chrf_B"] - s["chrf_A"] >= 10 and s["cer"] >= 0.15:
            return "聽錯"            # 聽對就會翻得比較好
        if s["chrf_B"] < 20 and s["chrf_A"] < 20:
            return "兩者" if s["cer"] >= 0.15 else "翻錯"
        if s["chrf_A"] - s["chrf_B"] >= 10:
            return "聽錯反而較好"    # 多半是人工字幕刪了內容、或剛好碰對
        return "差不多"
    from collections import Counter

    for s in sents:
        s["class"] = cls(s)
    cnt = Counter(s["class"] for s in sents)
    lines = [f"# 聽錯造成的翻譯損失 {stamp}", "", f"- 設定變更：{args.set or '（目前設定）'}", "",
             f"**平均 chrF：聽到的 {avg(1):.2f}　正確原文（同切句）{avg(2):.2f}　正確原文（字幕切句）{avg(3):.2f}**",
             f"（聽錯造成 {avg(2) - avg(1):+.2f}；切句方式 {avg(3) - avg(2):+.2f}）", "",
             "| 影片 | 聽到的 | 正確原文・同切句 | 正確原文・字幕切句 | 句數 |", "|---|---|---|---|---|"]
    lines += [f"| {v} | {a:.1f} | {b:.1f} | {c:.1f} | {n} |" for v, a, b, c, n in rows]
    lines += ["", "## 逐句分類（我們的一句為單位）", "",
              "- 聽錯：辨識錯字率 ≥ 15%，換成正確原文後 chrF 高 10 以上",
              "- 翻錯：辨識大致正確（錯字率 < 15%），兩種都 < 20",
              "- 兩者：辨識錯、換成正確原文也翻不好", ""]
    lines += [f"- {k}：{n} 句（{n / len(sents):.0%}）" for k, n in cnt.most_common()]
    for k in ("聽錯", "翻錯", "兩者"):
        sub = sorted([s for s in sents if s["class"] == k], key=lambda s: s["chrf_A"] - s["chrf_B"])[:40]
        lines += ["", f"## {k}（前 {len(sub)} 句）", "", "| 影片 | 秒 | 聽到的 | 正確原文 | 人工中文 | 我們（聽到的） | 我們（正確原文） | A | B |",
                  "|---|---|---|---|---|---|---|---|---|"]
        for s in sub:
            lines.append(f"| {s['vid']} | {s['start']:.0f} | {s['heard']} | {s['truth']} | {s['zh_ref']} | {s['zh_A']} | {s['zh_B']} | "
                         f"{s['chrf_A']:.0f} | {s['chrf_B']:.0f} |".replace("\n", " "))
    out = HERE / "reports" / f"asr-loss-{stamp}.md"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    out.with_suffix(".json").write_text(json.dumps({"rows": rows, "sents": sents, "dump": dump}, ensure_ascii=False), encoding="utf-8")
    from live_translator.housekeeping import prune

    prune(HERE / "reports", "asr-loss-*.md", keep=10)
    prune(HERE / "reports", "asr-loss-*.json", keep=10)
    print(f"\n聽到的 {avg(1):.2f}　正確原文（同切句）{avg(2):.2f}　正確原文（字幕切句）{avg(3):.2f}；報告：{out}")


if __name__ == "__main__":
    main()
