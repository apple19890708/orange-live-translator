r"""比較「我們的譯文」和「人工字幕」的用詞，找出可以修的寫法（12-22 E174～E177 用的方法）。

  .venv\Scripts\python.exe -X utf8 tuning\term_scan.py ratio  報告.json [報告.json ...]
      兩邊用詞次數差很多的中文詞（我們常用、人工少用；和反方向）
  .venv\Scripts\python.exe -X utf8 tuning\term_scan.py assoc  報告.md [報告.md ...]
      原文某個詞出現時，人工字幕固定用、我們幾乎不用的譯法（最適合找 translate_terms）
  .venv\Scripts\python.exe -X utf8 tuning\term_scan.py show   報告.json -w 剛才 開啟
      列出某些詞的次數和上下文

報告是 eval_translation.py 存的 reports/translation-*.json／.md。只印在畫面上，不存檔。
找到的詞仍要照手冊第 2 節量測；人工字幕含 OCR 錯字，先看上下文再決定。
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "src"))

from eval_translation import norm  # noqa: E402

_ZERO = re.compile("[\u200b-\u200f\u2060\ufeff]")
_SRC_WORD = re.compile(r"[ァ-ヺー]{2,}|[一-鿿々]{2,5}|[A-Za-z]{2,}|[一-鿿][ぁ-ん]{1,3}")


def load(files) -> dict:
    data: dict = {}
    for f in files:
        data.update(json.loads(Path(f).read_text(encoding="utf-8")))
    return data


def grams(text: str, lo: int, hi: int):
    for seg in re.split(r"[^一-鿿]+", text):
        for n in range(lo, hi + 1):
            for i in range(len(seg) - n + 1):
                yield seg[i:i + n]


def ratio(files, min_count: int = 8, min_vids: int = 4, times: float = 6, top: int = 200) -> None:
    cnt = {"ours": Counter(), "refs": Counter()}
    vids = {"ours": defaultdict(set), "refs": defaultdict(set)}
    size = Counter()
    for vid, d in load(files).items():
        for key in cnt:
            for s in d[key]:
                s = norm(_ZERO.sub("", s))
                size[key] += len(s)
                for g in grams(s, 2, 4):
                    cnt[key][g] += 1
                    vids[key][g].add(vid)
    for a, b, name in (("ours", "refs", "我們常用、人工少用"), ("refs", "ours", "人工常用、我們少用")):
        scale = size[a] / max(size[b], 1)
        rows = [(c / (cnt[b][g] * scale + .5), g, c, cnt[b][g], len(vids[a][g])) for g, c in cnt[a].items()
                if c >= min_count and len(vids[a][g]) >= min_vids and c > times * (cnt[b][g] * scale + .5)]
        print(f"## {name}（詞:次數/另一邊次數(影片數)）")
        print(" ".join(f"{g}:{x}/{y}({v})" for _, g, x, y, v in sorted(rows, reverse=True)[:top]))


def assoc(files, top: int = 80) -> None:
    rows = []
    for f in files:
        vid = ""
        for line in Path(f).read_text(encoding="utf-8").splitlines():
            if line.startswith("## "):
                vid = line[3:].split()[0]
                continue
            p = line.strip().strip("|").split(" | ")
            if vid and len(p) == 4 and re.fullmatch(r"\s*[\d.]+\s*", p[0]):
                rows.append((vid, p[1], p[2], p[3]))

    def bag(s: str) -> set[str]:
        s = norm(_ZERO.sub("", s))
        return {s[i:i + n] for n in range(2, 6) for i in range(len(s) - n + 1)}

    human, ours, where = [], [], defaultdict(list)
    for i, (_, h, o, src) in enumerate(rows):
        human.append(bag(h))
        ours.append(bag(o))
        for w in set(_SRC_WORD.findall(src)):
            where[w].append(i)
    base = Counter(g for b in human for g in b)
    out = []
    for w, ix in where.items():
        if len(ix) < 5 or len({rows[i][0] for i in ix}) < 2:
            continue
        ch, co = Counter(g for i in ix for g in human[i]), Counter(g for i in ix for g in ours[i])
        best = [(c - co[g], len(g), g, c, co[g]) for g, c in ch.items()
                if c >= 4 and c >= .25 * len(ix) and co[g] <= .3 * c and c / len(ix) > 8 * base[g] / len(rows)
                and len({rows[i][0] for i in ix if g in human[i]}) >= 2]
        if best:
            best.sort(reverse=True)
            alt = [g for g, c in co.most_common(400) if c >= .25 * len(ix) and ch[g] < .3 * c][:3]
            out.append((best[0][0], w, len(ix), [f"{b[2]} {b[3]}/{b[4]}" for b in best[:3]], alt))
    print("## 差距　原文詞　句數　人工譯法（人工/我們）　我們的譯法")
    for r in sorted(out, reverse=True)[:top]:
        print(*r)


def show(files, words, n: int = 12) -> None:
    data = load(files)
    for w in words:
        for key, name in (("ours", "我們"), ("refs", "人工")):
            hit = [(v, s) for v, d in data.items() for s in (_ZERO.sub("", x) for x in d[key]) if w in s]
            print(f"## {w} {name} {len(hit)} 句／{len({v for v, _ in hit})} 部：",
                  " | ".join(s[max(0, s.find(w) - 10):s.find(w) + len(w) + 10] for _, s in hit[:n]))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["ratio", "assoc", "show"])
    ap.add_argument("files", nargs="+")
    ap.add_argument("-w", "--words", nargs="*", default=[])
    a = ap.parse_args()
    if a.mode == "ratio":
        ratio(a.files)
    elif a.mode == "assoc":
        assoc(a.files)
    else:
        show(a.files, a.words)


if __name__ == "__main__":
    main()
