"""翻譯基準：用有人工中文字幕的影片（tuning/benchmark/mae/），跑完整流程（辨識→翻譯），和人工字幕比較。

  .venv\\Scripts\\python.exe tuning\\eval_translation.py                 全部影片，目前設定
  .venv\\Scripts\\python.exe tuning\\eval_translation.py --set translate.models.ja=qwen3:8b --note "日文改用 qwen"

指標：chrF（字元 n-gram 的 F 分數，0～100，越高越好）。人工字幕是精簡、意譯的字幕組風格，
所以分數本身偏低；用途是「同一批影片、不同設定」之間的比較。
報告：tuning/reports/translation-時間.md（每句依時間對照人工字幕與我們的譯文）。
"""
from __future__ import annotations

import argparse
import inspect
import json
import re
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "src"))

from run_cases import LOOKAHEAD_STATS, fix_seed, recognize, translate  # noqa: E402

from live_translator.asr.streamer import build_engine  # noqa: E402
from live_translator.audio.file_source import load_audio  # noqa: E402
from live_translator.config import glossary_hotwords, load_config, load_corrections, load_glossary  # noqa: E402
from live_translator.translate import build_translator  # noqa: E402
from live_translator.translate.postprocess import to_traditional  # noqa: E402

BENCH = HERE / "benchmark" / "mae"
HELDOUT = HERE / "benchmark" / "heldout"   # 對照組：沒調校過的主播，只驗證不調校
ZH_OCR = HERE / "benchmark" / "zh_ocr"     # 中文剪輯燒錄字幕 OCR（錯字多，只做相對比較；ocr_ref/make_zh_ref.py）
# 中文剪輯的訓練資料（微調已停，11-29 起當「名字多的檢查組」；和 zh_ocr 分開報告，不能合併）
TRAIN_ZH = HERE / "train_data" / "zh"
NEWTALENT_EN = HERE / "benchmark" / "newtalent_en"   # 英文新人組：中英雙語剪輯燒錄字幕 OCR 的中文行（ocr_ref/make_en_ref.py；12-07）
NEWTALENT = HERE / "benchmark" / "newtalent"   # 新人組：ホロライブ速報的人工 CC（日文＋繁中；繁中疑似由日文機器翻譯，只做相對比較；12-07）
_TP = HERE / "benchmark" / "stream_titles.json"
TITLES = json.loads(_TP.read_text(encoding="utf-8")) if _TP.exists() else {}
# 零寬字元（U+200B～200F、2060、FEFF）也拿掉：新人組的中文答案每句都夾 U+200B，看不見卻會被算成字（12-18 E155）
_DROP = re.compile(r"[\s​-‏⁠﻿，。！？、…～~「」『』《》（）()!?,.\-—:：;；\"'“”‘’]")


# 中文剪輯 OCR 從日文字型讀到的日本字形（眞 426 次、説、産、畵）換成台灣字形，不然譯文的「真」永遠對不上（12-18 E165）
# 答案夾簡體字時，OpenCC s2t 會轉成我們不用的異體字（这里→這裏 140 次、拉面→拉麪 32 次、因爲 21 次），也換成台灣寫法（12-22 E192）
_JP_GLYPH = str.maketrans({"眞": "真", "説": "說", "産": "產", "畵": "畫",
                           "裏": "裡", "爲": "為", "麪": "麵", "衆": "眾", "凈": "淨", "鎚": "錘"})


# 中文剪輯 OCR 的固定錯字與漏字（12-22 E180）：這些寫法不是中文詞，所有譯文報告都是 0 次，還原不會影響我們的譯文
_OCR_FIX = [(re.compile(a), b) for a, b in (
    ("屬害", "厲害"), ("波雨卡", "波爾卡"), ("[像傢]夥", "傢伙"), ("懷唸", "懷念"), ("攻擎", "攻擊"), ("匾吐", "嘔吐"), ("靜罔", "靜岡"), ("宣傅", "宣傳"),
    ("特種部除", "特種部隊"), ("除伍", "隊伍"), ("麼[磨座]", "麼"), ("因寫", "因為"), ("會會", "會不會"),
    ("不樣", "不一樣"), ("第次", "第一次"), ("(?<=[混拌黏都直])在起(?![來床點身])", "在一起"), ("這想(?!法|像|起)", "這麼想"),
    ("怎(?=辦|回事|了)", "怎麼"), ("順帶提", "順帶一提"))]


def norm(t: str) -> str:
    t = to_traditional(t, "s2t").replace("臺", "台").translate(_JP_GLYPH)
    for rx, to in _OCR_FIX:
        t = rx.sub(to, t)
    return _DROP.sub("", t).lower()


# 新人組的中文 CC 是上傳者用「暱稱→全名」自動取代做的，誤傷了一般字（E188，和日文 CC 逐行比對過）：
# かっこよく→博衣小夜璃、すいません→星街彗星、わし→儒烏風亭螺鈿、フブさん→白上吹雪（這個是真的在叫人，不動）
_NEWTALENT_FIX = (("博衣小夜璃", ""), ("星街彗星", ""), ("儒烏風亭螺鈿", "我"))


def fix_ref(text: str, group: str) -> str:
    if group == "newtalent":
        for bad, to in _NEWTALENT_FIX:
            text = text.replace(bad, to)
    return text


# 中文剪輯 OCR 的字典沒有、讀到就整個漏掉的字（12-23 E196）：我們的譯文常用（說 888 次、讓 206 次），OCR 答案幾乎 0 次，
# 但人工 CC（調校組、對照組、新人組）用得一樣多，所以不是用詞不同。OCR 組評分時兩邊都拿掉，才不會變成「少用這些字分數就高」
_OCR_GROUPS = ("zh", "zh_ocr")
_OCR_MISSING = str.maketrans("", "", "說邊讓欸戲聽從畢衝誰絕敵幾戰認嚇夠論囉並壞稱厭棄臉討獎讚鬆砰鬥奧閒積曾採謂驚練駛彎蜜嘰擇擺擬亂咩滅淺議揮襪桿盡罵潔羽爛羞"
                              "菈俁嚐蟲獵騙昴擾傑嶺蘋奮臘襲")
# 只修 OCR 答案那一邊的錯字、漏字（E196；譯文偶爾真的會寫「寫什麼」，所以不放進 norm）
_OCR_REF_FIX = [(re.compile(a), b) for a, b in (
    ("(?<=[好很])害(?![怕羞臊])", "厲害"), ("(?<![引誘爆])發成", "變成"), ("雨(?=[個位人]|百萬人)", "兩"), ("怎呢", "怎麼呢"),
    ("(?<!預)告我(?!們一起)", "告訴我"), ("第名", "第一名"), ("寫什麼", "為什麼"), ("寫止", "為止"))]


def norm_pair(hyp: str, ref: str, group: str = "") -> tuple[str, str]:
    """評分前的整理；OCR 組另外處理讀不出來的字。"""
    hyp, ref = norm(hyp), norm(ref)
    if group in _OCR_GROUPS:
        for rx, to in _OCR_REF_FIX:
            ref = rx.sub(to, ref)
        hyp, ref = hyp.translate(_OCR_MISSING), ref.translate(_OCR_MISSING)
    return hyp, ref


def chrf(hyp: str, ref: str, n: int = 4, beta: float = 2.0, group: str = "") -> float:
    """字元 n-gram（1～n）的平均精確率與召回率，再取 F-beta。group：答案所屬的組別（資料夾名稱）。"""
    hyp, ref = norm_pair(hyp, ref, group)
    ps, rs = [], []
    for k in range(1, n + 1):
        h = Counter(hyp[i:i + k] for i in range(len(hyp) - k + 1))
        r = Counter(ref[i:i + k] for i in range(len(ref) - k + 1))
        if not h or not r:
            continue
        overlap = sum((h & r).values())
        ps.append(overlap / sum(h.values()))
        rs.append(overlap / sum(r.values()))
    if not ps:
        return 0.0
    p, r = sum(ps) / len(ps), sum(rs) / len(rs)
    if p + r == 0:
        return 0.0
    return 100 * (1 + beta ** 2) * p * r / (beta ** 2 * p + r)


def bench_title(audio_path) -> str:
    """基準影片的「分頁標題」：先用原始直播標題（stream_titles.json），沒有就用影片本身的標題（meta.json）。"""
    p = Path(audio_path)
    vid = p.name.split(".")[0]
    if TITLES.get(vid):
        return TITLES[vid]
    m = p.with_name(f"{vid}.meta.json")
    if m.exists():
        return json.loads(m.read_text(encoding="utf-8")).get("title", "")
    return ""


def title_hw_for(cfg):
    """asr.title_hotwords 開啟時，回傳依標題換成員名字提示詞的物件（E105）；關閉時 None。"""
    if not cfg.asr.get("title_hotwords", False):
        return None
    from live_translator.asr.title_names import TitleHotwords, load_members

    return TitleHotwords(load_members(cfg.translate.get("auto_glossary")))


ASR_CACHE = HERE.parent / "cache" / "asr_finals"


def asr_cache_key(cfg, vid: str, pcm: Path, engine, corrections, added) -> str:
    """辨識結果快取的鍵：影片、辨識設定、提示詞、修正清單、辨識相關程式碼，任何一項變了就重算。"""
    import hashlib

    h = hashlib.sha256()
    st = pcm.stat()
    code = sorted((HERE.parent / "src" / "live_translator" / "asr").glob("*.py"))
    for part in (vid, st.st_size, st.st_mtime_ns, json.dumps(dict(cfg.asr), sort_keys=True, default=str),
                 repr(sorted(getattr(engine, "hotwords", {}).items()) if isinstance(getattr(engine, "hotwords", None), dict)
                      else getattr(engine, "hotwords", None)),
                 repr(corrections), repr(list(added))):
        h.update(str(part).encode("utf-8"))
    for f in code:
        h.update(f.read_bytes())
    # run_cases.py 只算 recognize() 這段：改到清紀錄、翻譯等其他部分時不用重新辨識（12-14：曾因此白白失效，重算要約 3 小時）
    h.update(inspect.getsource(recognize).encode("utf-8"))
    return f"{vid}-{h.hexdigest()[:16]}"


def load_cached_finals(key: str):
    import pickle

    f = ASR_CACHE / f"{key}.pkl"
    if not f.exists():
        return None
    try:
        f.touch()  # 用過的算最新，清理時先刪很久沒用的（12-24：還在用的曾被當成最舊的刪掉）
        return pickle.loads(f.read_bytes())
    except Exception:  # noqa: BLE001 — 壞掉的快取就重算
        return None


def save_cached_finals(key: str, finals) -> None:
    import pickle

    from live_translator.housekeeping import prune

    ASR_CACHE.mkdir(parents=True, exist_ok=True)
    (ASR_CACHE / f"{key}.pkl").write_bytes(pickle.dumps(finals))
    prune(ASR_CACHE, "*.pkl", keep=300)  # 每部約數十 KB；只留最新 300 份


def set_value(cfg: dict, dotted: str, value: str) -> None:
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
    ap.add_argument("--group", choices=["all", "mae", "heldout", "zh_ocr", "train_zh", "newtalent", "newtalent_en"], default="all",
                    help="mae＝調校組（鈐 Mae 4 部）、heldout＝對照組（沒調校過的主播）、zh_ocr＝中文剪輯 OCR 組、train_zh＝中文剪輯訓練資料（成員名字多）、newtalent＝新人組（2024～2026 出道的成員，人工 CC）、newtalent_en＝英文新人組（中英雙語剪輯 OCR）；all 不含後四組")
    ap.add_argument("--set", action="append", default=[], help="例：translate.models.ja=qwen3:8b")
    ap.add_argument("--note", default="")
    ap.add_argument("--zh-ocr", action="store_true", help="另外加跑中文剪輯 OCR 組（zh_ocr）")
    ap.add_argument("--asr-cache", action="store_true",
                    help="辨識結果存進 cache/asr_finals/ 重複使用（只改翻譯的實驗用；辨識設定、詞彙表、辨識程式一變就重算）")
    args = ap.parse_args()
    fix_seed()

    cfg = load_config()
    for kv in args.set:
        k, _, v = kv.partition("=")
        set_value(cfg, k, v)
    gpath, auto = cfg.translate.get("glossary"), cfg.translate.get("auto_glossary")
    glossary, corrections = load_glossary(gpath, auto), load_corrections(gpath, auto)
    engine = build_engine(cfg.asr)
    engine.add_hotwords("ja", glossary_hotwords(cfg.asr, glossary, cfg.translate.get("auto_glossary")))
    translator = build_translator(cfg.translate, glossary)
    thw = title_hw_for(cfg)

    items = []
    if args.group in ("all", "mae"):
        items += sorted(BENCH.glob("*.ref.json"))
    if args.group in ("all", "heldout"):
        items += sorted(HELDOUT.glob("*.ref.json"))
    if args.group == "zh_ocr" or args.zh_ocr:
        items += sorted(ZH_OCR.glob("*.ref.json"))
    if args.group == "train_zh":
        items += sorted(TRAIN_ZH.glob("*.ref.json"))
    if args.group == "newtalent":
        items += sorted(NEWTALENT.glob("*.ref.json"))
    if args.group == "newtalent_en":
        items += sorted(NEWTALENT_EN.glob("*.ref.json"))
    if args.ids:
        items = [p for p in items if p.name.split(".")[0] in args.ids]
    stamp = datetime.now().strftime("%Y%m%d-%H%M")
    lines = [f"# 翻譯基準報告 {stamp}", "", f"- 設定變更：{args.set or '（目前設定）'}"]
    if args.note:
        lines.append(f"- 這次的修改：{args.note}")
    rows, details, dump = [], [], {}
    for p in items:
        vid = p.name.split(".")[0]
        refs = json.loads(p.read_text(encoding="utf-8"))
        refs = [{**r, "text": fix_ref(r["text"], p.parent.name)} for r in refs]
        audio = load_audio(str(p.with_name(f"{vid}.pcm")))
        added = []
        if thw is not None:
            added = thw.apply(engine, bench_title(p.with_name(f"{vid}.pcm")))
            print(f"{vid} 標題提示詞：{' '.join(added) or '（無）'}", flush=True)
        ckey = asr_cache_key(cfg, vid, p.with_name(f"{vid}.pcm"), engine, corrections, added) if args.asr_cache else None
        finals = load_cached_finals(ckey) if ckey else None
        if finals is None:
            finals = recognize(audio, cfg, engine, corrections)
            if ckey:
                save_cached_finals(ckey, finals)
        else:
            print(f"{vid} 使用辨識快取", flush=True)
        # 原始直播標題（模擬分頁標題；只有 translate.title_context 開啟時才會用到，B2）
        translator.set_topic(TITLES.get(vid, ""))
        # 標題提到的成員暱稱（translate.title_names，E149）：和辨識提示詞一樣，沒有原始標題就用影片標題
        translator.set_title_names(bench_title(p.with_name(f"{vid}.pcm")))
        inner = getattr(translator, "by_lang", {}).get("ja", translator)
        nick = {k: v for k, v in inner.glossary.items() if k not in glossary}
        print(f"{vid} 標題暱稱：{nick or '（無）'}", flush=True)
        # 只比較人工字幕有涵蓋的時段（影片裡唱歌、沒上字幕的段落不算）
        finals = [e for e in finals if any(e.start < r["end"] + 1.5 and e.end > r["start"] - 1.5 for r in refs)]
        pairs = translate(finals, translator, cfg)
        ours = "".join(t for _, t in pairs)
        score = chrf(ours, "".join(r["text"] for r in refs), group=p.parent.name)
        rows.append((vid, score, len(refs), len(pairs), p.parent.name))
        dump[vid] = {"group": p.parent.name, "ours": [t for _, t in pairs], "src": [e.source for e, _ in pairs], "refs": [r["text"] for r in refs]}
        print(f"{vid} chrF {score:.1f}" + (f"　重翻上一句 {LOOKAHEAD_STATS}" if cfg.translate.get("lookahead_gap_s") else ""), flush=True)
        details += [f"## {vid}　chrF {score:.1f}", "", "| 時間 | 人工字幕 | 我們的譯文 | 我們聽到的原文 |", "|---|---|---|---|"]
        for r in refs:  # 依時間把我們的句子對到人工字幕
            mine = [(e, t) for e, t in pairs if e.start < r["end"] and e.end > r["start"]]
            details.append(f"| {r['start']:6.1f} | {r['text']} | {' '.join(t for _, t in mine)} | "
                           f"{' '.join(e.source for e, _ in mine)} |".replace("\n", " "))
        details.append("")
    def mean(g):
        xs = [s for _, s, _, _, grp in rows if grp == g]
        return sum(xs) / len(xs) if xs else None
    avg, held, zh, tz, nt = mean("mae"), mean("heldout"), mean("zh_ocr"), mean("zh"), mean("newtalent")
    nte = mean("newtalent_en")
    summary = "　".join(x for x in [f"調校組（mae）{avg:.1f}" if avg is not None else "",
                                    f"對照組（heldout）{held:.1f}" if held is not None else "",
                                    f"中文OCR組（zh_ocr）{zh:.1f}" if zh is not None else "",
                                    f"訓練資料組（train_zh）{tz:.1f}" if tz is not None else "",
                                    f"新人組（newtalent）{nt:.1f}" if nt is not None else "",
                                    f"英文新人組（newtalent_en）{nte:.1f}" if nte is not None else ""] if x)
    lines += ["", f"**平均 chrF：{summary}**", "", "| 影片 | 組別 | chrF | 人工字幕句數 | 我們的句數 |", "|---|---|---|---|---|"]
    lines += [f"| {v} | {g} | {s:.1f} | {n} | {m} |" for v, s, n, m, g in rows]
    out = HERE / "reports" / f"translation-{stamp}.md"
    out.write_text("\n".join(lines + [""] + details), encoding="utf-8")
    # 報告只留最新 40 份（數字已記在 experiments.md；不讓 reports 無限變大）
    from live_translator.housekeeping import prune
    prune(HERE / "reports", "translation-*.md", keep=40)
    # 譯文原樣存一份：改後處理（例：哦→喔）時可以用同一份譯文重算分數，不受跑次變動影響（tuning/rescore.py）
    out.with_suffix(".json").write_text(json.dumps(dump, ensure_ascii=False), encoding="utf-8")
    prune(HERE / "reports", "translation-*.json", keep=40)
    print(f"\n平均 chrF {summary}；報告：{out}")
    translator.unload()


if __name__ == "__main__":
    main()
