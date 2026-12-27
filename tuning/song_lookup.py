"""唱歌優化第 2 階段的離線測試：只靠「聽到的歌詞」能不能在 LRCLIB 找到是哪首歌、會不會認錯。

  .venv\\Scripts\\python.exe tuning\\song_lookup.py finals_song.json

LRCLIB 只能用歌名、歌手查，不能用歌詞內容查，所以做法是：把聽到的歌詞依空白、標點切成小段，
當成歌名去查（副歌常常就是歌名），再拿查到的歌詞和聽到的句子比對，對得上才算認出來。
只送一小段聽到的字（使用者 12-24 同意的範圍），每首最多查 MAX_QUERIES 次；不印歌詞。
"""
from __future__ import annotations

import collections
import json
import re
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "src"))
sys.path.insert(0, str(HERE.parent / "scripts"))

from song_exam import SONG, fetch, norm  # noqa: E402

MAX_QUERIES = 12


def queries(lines: list[str]) -> list[str]:
    """可能是歌名的小段：重複出現的優先，其次是含片假名、英文的，再來依長度。"""
    cnt: collections.Counter = collections.Counter()
    for ln in lines:
        for p in {x for x in re.split(r"[\s、。！？!?,.・「」]+", ln) if 2 <= len(x) <= 14}:
            cnt[p] += 1
    return sorted(cnt, key=lambda p: (-cnt[p], not re.search(r"[ァ-ヶA-Za-z]{3,}", p), abs(len(p) - 6)))[:MAX_QUERIES]


def match(lines: list[str], lyric: str) -> float:
    """聽到的字有多少比例在這份歌詞裡（連續 4 字以上才算）。"""
    ref, hit, tot = norm(lyric), 0, 0
    for ln in lines:
        a = norm(ln)
        tot += len(a)
        i = 0
        while i <= len(a) - 4:
            j = i + 4
            if a[i:j] in ref:
                while j < len(a) and a[i:j + 1] in ref:
                    j += 1
                hit += j - i
                i = j
            else:
                i += 1
    return hit / max(1, tot)


def main() -> None:
    fin = json.loads((SONG / sys.argv[1]).read_text(encoding="utf-8"))
    truth = {s["id"]: s for s in json.loads((SONG / "exam.json").read_text(encoding="utf-8"))}
    for sid, rows in fin.items():
        s = truth[sid]
        lines = [r["text"] for r in rows if s["lines"][0]["start"] - 1 <= r["start"] <= s["lines"][-1]["end"]]
        true_m = match(lines, "".join(x["text"] for x in s["lines"]))
        best, n = (0.0, "", ""), 0
        for q in queries(lines):
            n += 1
            try:
                cands = fetch(q, "")
            except Exception as e:  # noqa: BLE001
                print("   查詢失敗", repr(e)[:80])
                continue
            for d in cands:
                m = match(lines, d["plainLyrics"] or "")
                if m > best[0]:
                    best = (m, d["trackName"], d["artistName"])
            time.sleep(0.4)
            if best[0] >= 0.4:
                break
        print(f"{sid:11s} 正確歌詞吻合 {true_m:.2f}｜查 {n} 次，最像：{best[0]:.2f} {best[1]}／{best[2]}（正解 {s['title']}）", flush=True)


if __name__ == "__main__":
    main()
