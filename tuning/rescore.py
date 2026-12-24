r"""用 eval_translation.py 存下的譯文（reports/translation-*.json）重算 chrF，比較「後處理改動」前後。

譯文本身不重翻，所以差異完全來自這次的後處理，沒有跑次變動（11-30：哦→喔）。

  .venv\Scripts\python.exe -X utf8 tuning\rescore.py tuning\reports\translation-20261130-1200.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "src"))

from eval_translation import chrf  # noqa: E402

from live_translator.translate.postprocess import fix_tw_terms  # noqa: E402


def main() -> None:
    groups: dict[str, list[tuple[float, float]]] = {}
    for f in sys.argv[1:]:
        for vid, d in json.loads(Path(f).read_text(encoding="utf-8")).items():
            ref = "".join(d["refs"])
            before = chrf("".join(d["ours"]), ref, group=d["group"])
            after = chrf("".join(fix_tw_terms(t) for t in d["ours"]), ref, group=d["group"])
            groups.setdefault(d["group"], []).append((before, after))
            print(f"{vid} {d['group']:8s} {before:5.1f} → {after:5.1f}")
    for g, xs in groups.items():
        b = sum(x for x, _ in xs) / len(xs)
        a = sum(y for _, y in xs) / len(xs)
        print(f"## {g}：{b:.2f} → {a:.2f}（{a - b:+.2f}）")


if __name__ == "__main__":
    main()
