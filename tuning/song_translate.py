"""唱歌的翻譯分數：沒有人工中文歌詞，所以拿「正確日文歌詞」送同一個模型翻出來的譯文當參考（只看聽錯造成多少損失）。

  .venv\\Scripts\\python.exe tuning\\song_translate.py finals_base.json finals_song.json

不同設定都對同一份參考譯文算 chrF；另外列出「重複的歌詞有幾句譯文前後不同」。不印整段歌詞。
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
for p in (HERE, HERE.parent / "src", HERE.parent / "scripts"):
    sys.path.insert(0, str(p))

from eval_translation import chrf  # noqa: E402
from song_exam import SONG, norm  # noqa: E402

from live_translator.config import load_config, load_glossary  # noqa: E402
from live_translator.events import SubtitleEvent  # noqa: E402
from live_translator.translate import build_translator  # noqa: E402
from live_translator.translate.worker import TranslationWorker  # noqa: E402


def run(tr, cfg, rows, song: bool) -> list[str]:
    w = TranslationWorker(tr, lambda e: None, int(cfg.translate.get("context_sentences", 4)))
    out = []
    for i, r in enumerate(rows):
        for e in w._translate([SubtitleEvent(i, "final", r["text"], start=r["start"], end=r["end"], lang="ja", song=song)]):
            if e.state == "translated":
                out.append(e.target)
    return out


def main() -> None:
    cfg = load_config()
    tr = build_translator(cfg.translate, load_glossary(cfg.translate.get("glossary"), cfg.translate.get("auto_glossary")))
    tr.set_topic("【歌枠】クリスマスに歌う")
    songs = json.loads((SONG / "exam.json").read_text(encoding="utf-8"))
    files = {f: json.loads((SONG / f).read_text(encoding="utf-8")) for f in sys.argv[1:]}
    tot: dict[str, list[float]] = {f: [] for f in files}
    for s in songs:
        # 參考：兩行歌詞一起翻，和歌曲模式一句的長度差不多
        ls = s["lines"]
        pairs = [{"start": a["start"], "end": b["end"], "text": a["text"] + " " + (b["text"] if b is not a else "")}
                 for a, b in ((ls[i], ls[min(i + 1, len(ls) - 1)]) for i in range(0, len(ls), 2))]
        ref = "".join(run(tr, cfg, pairs, True))
        row = [f"{s['id']:11s}{s['group']:5s}"]
        for f, d in files.items():
            rows = [r for r in d.get(s["id"], []) if ls[0]["start"] - 1 <= (r["start"] + r["end"]) / 2 <= ls[-1]["end"] + 1]
            c = chrf("".join(run(tr, cfg, rows, "song" in f)), ref)
            tot[f].append(c)
            row.append(f"{f[7:-5]} {c:5.1f}")
        print("  ".join(row), flush=True)
    print("平均  " + "  ".join(f"{f[7:-5]} {sum(v) / len(v):.1f}" for f, v in tot.items()))


if __name__ == "__main__":
    main()
