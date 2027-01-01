r"""考「遊戲、動漫名稱有沒有用台灣譯名」：每個名稱放進常見句子，走和程式相同的翻譯流程。

  .venv\Scripts\python.exe -X utf8 tuning\title_test\run.py [--set translate.models.ja=…] [--bare]
--bare：不用 auto_glossary 裡「這份清單的詞」，看模型自己會不會。題目在 titles.yaml。約 1 分鐘。
"""
import argparse
import re
import sys
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE.parent.parent / "src")]

SENT = {"games": ["昨日{}やってたんだけど、めっちゃ面白かった。", "次は{}の配信やりたいな。"],
        "stream": ["{}ありがとう！", "今日は{}の話をしようと思います。"],
        "food": ["昨日{}食べた。", "{}めっちゃ好きなんだよね。"],
        "things": ["昨日{}買ったんだけどさ。", "{}がどこにあるか分かんない。"],
        "members": ["次は{}とコラボしたいな。", "さっき{}が面白いこと言ってた。"],
        "sentences": ["{}"],
        "ingame": ["うわ、{}来た!", "{}どこにある?"],
        "artists": ["昨日{}のライブ行ってきた。", "カラオケだと{}よく歌うかも。"],
        "songs": ["次は{}歌おうかな。", "{}っていい曲だよね。"],
        "places": ["昨日{}行ってきたんだけど。", "今度{}に行きたいな。"],
        "works": ["昨日{}見てたんだけど、めっちゃ面白かった。", "子供の頃から{}が好きなんだよね。"]}


def main() -> None:
    from eval_translation import build_translator, load_config, load_glossary, set_value
    from live_translator.translate.worker import TranslationWorker
    from live_translator.events import SubtitleEvent

    ap = argparse.ArgumentParser()
    ap.add_argument("--set", action="append", default=[])
    ap.add_argument("--file", default="titles.yaml", help="titles.yaml（作品名）或 daily.yaml（日常用語）、members.yaml（成員名字）、slang.yaml（遊戲術語、網路用語）")
    ap.add_argument("--bare", action="store_true")
    ap.add_argument("--lang", default="ja", help="題目的語言：ja、en（en 用英文翻譯模型）")
    a = ap.parse_args()
    data = yaml.safe_load((HERE / a.file).read_text(encoding="utf-8"))
    cfg = load_config()
    for kv in a.set:
        k, _, v = kv.partition("=")
        set_value(cfg, k, v)
    glossary = load_glossary(cfg.translate.get("glossary"), cfg.translate.get("auto_glossary"))
    if a.bare:
        for k in [w for d in data.values() for w in d]:
            glossary.pop(k, None)
    tr = build_translator(cfg.translate, glossary)
    ok = n = 0
    bad = []
    for kind, d in data.items():
        for name, want in d.items():
            for s in SENT[kind]:
                src = s.format(name)
                w = TranslationWorker(tr, lambda e: None, 0)
                res = w._translate([SubtitleEvent(n, "final", src, start=0, end=1, lang=a.lang)])
                tgt = res[0].target if res else ""
                n += 1
                if re.search("|".join(map(re.escape, want.split("|"))), tgt or "", re.I):
                    ok += 1
                else:
                    bad.append((name, want.split("|")[0], tgt))
    print(f"譯對 {ok}/{n}")
    for b in bad:
        print("  ", *b, sep=" | ")


if __name__ == "__main__":
    main()
