"""數翻譯基準報告裡「成員名字」的對錯次數（E104、E105 用）。

  .venv\\Scripts\\python.exe -X utf8 tuning\\nightly\\count_names.py <報告.md> [<報告.md> ...] [--ids id1 id2 ...]

讀 eval_translation.py 報告的逐句表（人工字幕｜我們的譯文｜我們聽到的原文），依自動詞彙表的 members 段落數：
- 原文（辨識）：日文正確寫法（全名＋暱稱）出現幾次、常見聽錯寫法出現幾次。
- 譯文：中文正確寫法出現幾次（人工字幕出現幾次當參考）。
chrF 對名字不敏感，所以另外數。
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "src"))

from live_translator.asr.title_names import load_members  # noqa: E402
from live_translator.config import load_glossary  # noqa: E402

# 實際觀察到的聽錯寫法（E104 報告）。「ボタン」可能是真的「按鈕」，只當參考。
WRONG_JA = {
    "獅白ぼたん": ["ボタン", "ぽたん", "おたん", "シシロボタン", "シシロぽたん"],
    "猫又おかゆ": ["岡井", "おかやん"],
    "雪花ラミィ": ["ラミー"],
}
# 中文寫法（正確）：members 的 match＋translate_terms 的譯名
EXTRA_ZH = {"獅白ぼたん": ["牡丹", "獅白", "大獅"], "猫又おかゆ": ["小粥"], "雪花ラミィ": ["菈米"],
            "尾丸ポルカ": ["波爾卡"], "桃鈴ねね": ["音音"], "兎田ぺこら": ["佩克拉"], "大空スバル": ["昴"],
            "さくらみこ": ["巫女"], "鷹嶺ルイ": ["琉依"], "戌神ころね": ["沁音"], "水宮枢": ["水宮樞", "小樞"]}


def rows(path: Path, ids: set[str] | None):
    vid = None
    for line in path.read_text(encoding="utf-8").splitlines():
        m = re.match(r"## (\S+)　chrF", line)
        if m:
            vid = m.group(1)
            continue
        if vid and line.startswith("| ") and not line.startswith("| 時間") and (not ids or vid in ids):
            cols = [c.strip() for c in line.strip().strip("|").split("|")]
            if len(cols) >= 4 and re.match(r"^[\d.]+$", cols[0]):
                yield vid, cols[1], cols[2], cols[3]


def count(path: Path, ids: set[str] | None) -> dict:
    members = load_members("data/auto_glossary.yaml")
    gl = load_glossary(None, "data/auto_glossary.yaml")
    res = {}
    data = list(rows(path, ids))
    for name, v in members.items():
        ja = sorted({name, *v["hotwords"]}, key=len, reverse=True)
        zh = sorted({*v["match"], gl.get(name, ""), *EXTRA_ZH.get(name, [])} - {""}, key=len, reverse=True)
        wrong = WRONG_JA.get(name, [])

        def n(text: str, words: list[str]) -> int:
            c = 0
            for w in words:   # 長的先數，數過的換掉，避免「獅白ぼたん」又被「ぼたん」重複算
                c += text.count(w)
                text = text.replace(w, "\0")
            return c

        r = {"ref_zh": sum(n(a, zh) for _, a, _, _ in data), "our_zh": sum(n(b, zh) for _, _, b, _ in data),
             "src_ja": sum(n(s, ja) for _, _, _, s in data), "src_wrong": sum(n(s, wrong) for _, _, _, s in data)}
        if any(r.values()):
            res[name] = r
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("reports", nargs="+")
    ap.add_argument("--ids", nargs="*")
    a = ap.parse_args()
    ids = set(a.ids) if a.ids else None
    for rp in a.reports:
        res = count(Path(rp), ids)
        print(f"== {rp}")
        print("成員　　　　　人工字幕(中) 我們譯文(中) 原文日文正確 原文聽錯")
        tot = [0, 0, 0, 0]
        for name, r in res.items():
            vals = [r["ref_zh"], r["our_zh"], r["src_ja"], r["src_wrong"]]
            tot = [x + y for x, y in zip(tot, vals)]
            print(f"{name:8s}" + "".join(f"{x:12d}" for x in vals))
        print(f"{'合計':8s}" + "".join(f"{x:12d}" for x in tot))


if __name__ == "__main__":
    main()
