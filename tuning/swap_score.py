r"""補詞的直接效果：只把「原文含新詞」的句子換成新譯文，其他句子用舊的，再算 chrF。

前一句譯文一變，後面的措辭會連鎖跟著變，整部分數會上下 0.5～1；這個數字沒有那種雜訊（E214）。
兩份報告的影片要用同一份辨識快取（句數相同）。只看直接效果，整體仍要看完整基準有沒有退步。

  .venv\\Scripts\\python.exe -X utf8 tuning\\swap_score.py 新報告.json 舊報告.json[,舊報告2.json…] --mark E212 [-v]
--mark：auto_glossary.yaml 的 translate_terms 裡，從「# E212」這行註解到結尾的詞算新詞。
"""
import argparse
import json
import sys
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "src")]


def main() -> None:
    from eval_translation import chrf
    from live_translator.translate.base import relevant_glossary

    ap = argparse.ArgumentParser()
    ap.add_argument("new")
    ap.add_argument("old")
    ap.add_argument("--mark", required=True)
    ap.add_argument("-v", action="store_true", help="列出每一句新舊譯文")
    a = ap.parse_args()
    text = (HERE.parent / "data" / "auto_glossary.yaml").read_text(encoding="utf-8")
    part = text[text.index(f"# {a.mark} "):text.index("\nmembers:")]
    terms = yaml.safe_load("x:\n" + part.split("\n", 1)[1])["x"]
    old: dict = {}
    for f in a.old.split(","):
        old |= json.loads(Path(f).read_text(encoding="utf-8"))
    tot = []
    for vid, n in json.loads(Path(a.new).read_text(encoding="utf-8")).items():
        o = old.get(vid)
        if not o or o["src"] != n["src"]:
            print(f"{vid} 沒有舊報告或辨識結果不同，略過")
            continue
        ref = "".join(o["refs"])
        base = chrf("".join(o["ours"]), ref, group=o["group"])
        hit = {i for i, s in enumerate(o["src"]) if relevant_glossary(terms, [s])}
        mix = [n["ours"][i] if i in hit else t for i, t in enumerate(o["ours"])]
        d_all = chrf("".join(n["ours"]), ref, group=o["group"]) - base
        d_hit = chrf("".join(mix), ref, group=o["group"]) - base
        tot.append(d_hit)
        print(f"{vid} 含新詞 {len(hit)} 句：直接 {d_hit:+.2f}；整部（含連鎖）{d_all:+.2f}")
        if a.v:
            for i in sorted(hit):
                print(f"   {o['src'][i]}\n      舊 {o['ours'][i]}\n      新 {n['ours'][i]}")
    if tot:
        print(f"直接效果：{sum(x > .005 for x in tot)} 升 {sum(x < -.005 for x in tot)} 降，平均 {sum(tot) / len(tot):+.2f}")


if __name__ == "__main__":
    main()
