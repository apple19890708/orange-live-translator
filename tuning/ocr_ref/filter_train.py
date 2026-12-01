"""把 OCR 做的日文逐字資料整理成 Whisper 訓練用的片段（只留可信的句子）。

  .venv\\Scripts\\python.exe -X utf8 tuning\\ocr_ref\\filter_train.py            處理 tuning/train_data/ja/ 還沒處理的影片
  .venv\\Scripts\\python.exe -X utf8 tuning\\ocr_ref\\filter_train.py --force    全部重新過濾（精聽結果有存，不會重聽）

為什麼要過濾（11-27）：OCR 約 4% 讀錯，剪輯字幕也會省略、改寫主播的話。直接拿來訓練會教 Whisper 學錯。
做法：
1. Whisper 離線精聽整部（`refine.transcribe_file`，結果存 `<id>.whisper.json`，改規則重跑不用再聽）。
2. OCR 字幕和精聽結果整部對齊。以精聽的句子為單位（時間準）：句子裡 ≥ 80% 的字和 OCR 一致才收
   （兩邊獨立得到一樣的文字＝這句沒聽錯、字幕也有照念）。
3. 不一致的小地方（≤ 6 字）改成 OCR 的寫法（剪輯者人工打的字：漢字、人名、專有名詞）；這是 Whisper 能學到東西的地方。
   精聽多出來、字幕沒收的字（語助詞）保留精聽的。
4. 連續收下的句子接成 ≤ 20 秒的片段，前後多留 0.2 秒聲音。
第一版（OCR 字幕當單位、碰到不可信就整段丟）85 分鐘只留 0.06 小時，已改掉。
輸出：`<id>.train.json`（start、end、text）；全部的統計寫在 `tuning/train_data/ja/summary.md`（每次覆蓋，不會變多）。
訓練資料和評分組（benchmark/）一定要分開：這裡的影片不能出現在 benchmark/ 裡。
"""
from __future__ import annotations

import argparse
import difflib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from eval_asr import _DROP, normalize  # noqa: E402

DATA = ROOT / "tuning" / "train_data" / "ja"
MIN_AGREE = 0.80   # 精聽句子裡和 OCR 一致的字至少這麼多
MAX_FIX = 6        # 不一致的地方 ≤ 6 個字才用 OCR 的寫法改（太長的差異代表兩邊講的不是同一件事）
MAX_SEG = 20.0
MAX_GAP = 1.0
PAD = 0.2


def _keep(t: str) -> list[int]:
    """t 裡要拿來對齊的字的位置（去掉標點、空白、長音，和評分的 normalize 一致）。"""
    return [i for i, c in enumerate(t) if not _DROP.match(c)]


def build_segments(lines: list[dict], whisper: list[dict]) -> list[dict]:
    """以精聽的句子為單位：句子裡 ≥ MIN_AGREE 的字和 OCR 一致才收，小差異改成 OCR 的寫法。

    11-27 第一版用 OCR 字幕當單位，85 分鐘只留下 0.06 小時：剪輯字幕只收約一半的話、每句很短，
    一句對不上就整段丟掉。改成精聽句子（時間準）＋OCR 驗證與修正。
    """
    ocr = "".join("".join(c for c in ln["text"] if not _DROP.match(c)) for ln in lines)
    pos, hyp, owner = [], [], []          # 每個精聽字：在原句的位置、字、屬於哪一句
    for k, w in enumerate(whisper):
        for i in _keep(w["source"]):
            pos.append(i); hyp.append(w["source"][i]); owner.append(k)
    hyp_s = "".join(hyp)
    ops = difflib.SequenceMatcher(None, ocr, hyp_s, autojunk=False).get_opcodes()
    equal = [False] * len(hyp_s)
    edits: dict[int, list[tuple[int, int, str]]] = {}   # 句子 → [(原句起, 原句迄, 換成)]
    for tag, i1, i2, j1, j2 in ops:
        if tag == "equal":
            for j in range(j1, j2):
                equal[j] = True
        elif tag == "replace" and i2 - i1 <= MAX_FIX and j2 - j1 <= MAX_FIX and owner[j1] == owner[j2 - 1]:
            edits.setdefault(owner[j1], []).append((pos[j1], pos[j2 - 1] + 1, ocr[i1:i2]))
        elif tag == "delete" and i2 - i1 <= MAX_FIX and 0 < j1 < len(hyp_s) and owner[j1 - 1] == owner[j1]:
            edits.setdefault(owner[j1], []).append((pos[j1], pos[j1], ocr[i1:i2]))   # 精聽漏掉的字補上
    n_by = [0] * len(whisper)
    eq_by = [0] * len(whisper)
    for j, k in enumerate(owner):
        n_by[k] += 1
        eq_by[k] += equal[j]
    accepted = []
    for k, w in enumerate(whisper):
        if n_by[k] < 4 or eq_by[k] / n_by[k] < MIN_AGREE:
            continue
        text = w["source"]
        for a, b, rep in sorted(edits.get(k, []), reverse=True):
            text = text[:a] + rep + text[b:]
        accepted.append((k, w, text, len(edits.get(k, []))))
    # 連續收下的句子接成 ≤ MAX_SEG 秒的片段（中間沒有被丟掉的句子、間隔 ≤ MAX_GAP 秒）
    segs, cur = [], []

    def flush():
        if cur:
            segs.append({"start": round(max(0.0, cur[0][1]["start"] - PAD), 2), "end": round(cur[-1][1]["end"] + PAD, 2),
                         "text": "".join(t for _, _, t, _ in cur), "fixes": sum(f for *_, f in cur)})
            cur.clear()

    for item in accepted:
        k, w = item[0], item[1]
        if cur and (k != cur[-1][0] + 1 or w["start"] - cur[-1][1]["end"] > MAX_GAP
                    or w["end"] - cur[0][1]["start"] > MAX_SEG):
            flush()
        cur.append(item)
    flush()
    return segs


def whisper_lines(vid: str) -> list[dict]:
    cache = DATA / f"{vid}.whisper.json"
    if not cache.exists():
        from live_translator.asr.streamer import WhisperEngine
        from live_translator.audio.file_source import load_audio
        from live_translator.config import load_config
        from live_translator.refine import transcribe_file

        cfg = load_config(ROOT / "tuning" / "test_config.yaml")
        eng = WhisperEngine(dict(cfg.asr))
        hyp = transcribe_file(load_audio(str(DATA / f"{vid}.pcm")), cfg, eng)
        eng.close()
        cache.write_text(json.dumps([{"start": x.start, "end": x.end, "source": x.source} for x in hyp],
                                    ensure_ascii=False), encoding="utf-8")
    return json.loads(cache.read_text(encoding="utf-8"))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    bench = {p.name.split(".")[0] for p in (ROOT / "tuning" / "benchmark").rglob("*.pcm")}
    rows = []
    for lp in sorted(DATA.glob("*.ja_lines.json")):
        vid = lp.name.split(".")[0]
        if vid in bench:
            print(f"{vid}：也在評分組裡，不能拿來訓練，略過", flush=True)
            continue
        out = DATA / f"{vid}.train.json"
        if args.force or not out.exists():
            lines = json.loads(lp.read_text(encoding="utf-8"))
            segs = build_segments(lines, whisper_lines(vid))
            out.write_text(json.dumps(segs, ensure_ascii=False, indent=0), encoding="utf-8")
        segs = json.loads(out.read_text(encoding="utf-8"))
        meta = json.loads((DATA / f"{vid}.meta.json").read_text(encoding="utf-8"))
        sec = sum(s["end"] - s["start"] for s in segs)
        fixes = sum(x.get("fixes", 0) for x in segs)
        rows.append((vid, meta.get("vtuber", ""), meta.get("minutes", 0), len(segs), sec, fixes))
        print(f"{vid} {meta.get('vtuber', '')}：{meta.get('minutes', 0)} 分 → 可信片段 {len(segs)} 段、{sec / 60:.1f} 分、"
              f"用 OCR 修正 {fixes} 處", flush=True)
    total = sum(r[4] for r in rows)
    L = ["# Whisper 訓練資料（日文逐字，OCR＋精聽交叉驗證）", "",
         f"- 合計可信片段 **{total / 3600:.2f} 小時**（目標 5 小時才開始訓練）；影片 {len(rows)} 部、"
         f"主播 {len({r[1] for r in rows})} 位。",
         "- 由 `tuning/ocr_ref/filter_train.py` 產生，每次覆蓋。", "",
         "| 影片 | 主播 | 影片長度（分） | 片段數 | 可信長度（分） | OCR 修正 |", "|---|---|---|---|---|---|"]
    L += [f"| {v} | {n} | {m} | {c} | {s / 60:.1f} | {f} |" for v, n, m, c, s, f in rows]
    (DATA / "summary.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print(f"\n合計 {total / 3600:.2f} 小時 → {DATA / 'summary.md'}")


if __name__ == "__main__":
    main()
