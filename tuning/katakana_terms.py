"""從使用者的即時字幕紀錄收集片假名詞，列出還沒在詞彙表的，讓使用者勾選「保留英文」的詞（E99 的後續）。

Sakura 不理會「英文專有名詞保留英文」這類通用指示（E99），只照具體的詞彙條目；
所以改成把直播中出現的片假名詞列出來，使用者確認後逐詞加進詞彙表（例：ビーパス: B-PASS）。

  .venv\\Scripts\\python.exe -X utf8 tuning\\katakana_terms.py            # 掃 logs\\live-*.srt
  .venv\\Scripts\\python.exe -X utf8 tuning\\katakana_terms.py --top 80 檔案.srt

輸出 tuning/reports/katakana-YYYYMMDD.md（只留最新 10 份）。
"""
from __future__ import annotations

import argparse
import re
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "src"))

from live_translator.config import load_config, load_glossary  # noqa: E402
from live_translator.housekeeping import prune  # noqa: E402

KATA = re.compile(r"[ァ-ヺー・]{3,}")
LATIN = re.compile(r"[A-Za-z]{2,}")
# 常見外來語：已經有固定中文說法，不用問使用者
COMMON = {
    "ライブ", "ゲーム", "コメント", "チャンネル", "メンバー", "メンバーシップ", "スパチャ", "スーパーチャット",
    "コラボ", "アーカイブ", "サムネ", "マイク", "カメラ", "パソコン", "スマホ", "テレビ", "ニュース", "ホテル",
    "レストラン", "タクシー", "コンビニ", "ジュース", "コーヒー", "ケーキ", "アイス", "トイレ", "ダンス",
    "グッズ", "イベント", "チケット", "プレゼント", "メッセージ", "スタッフ", "ファン", "リスナー", "ボイス",
    "アルバム", "シングル", "ステージ", "リハーサル", "メイク", "ネイル", "ゲスト", "サイン", "ポスター",
}


def parse_srt(path: Path) -> list[tuple[str, str]]:
    """回傳 (原文, 譯文)。即時字幕的 .srt 每段是「譯文一行＋原文一行」。"""
    pairs = []
    for block in re.split(r"\r?\n\r?\n", path.read_text(encoding="utf-8", errors="replace")):
        rows = [r.strip() for r in block.splitlines() if r.strip()]
        if len(rows) >= 4 and "-->" in rows[1]:
            pairs.append((rows[3], rows[2]))
    return pairs


def is_noise(word: str) -> bool:
    core = word.replace("ー", "").replace("・", "")
    return len(core) < 2 or len(set(core)) == 1 or core in {"フフ", "ハハ", "ヘヘ", "ウフフ", "エヘヘ"}


def collect(files: list[Path], known: set[str]) -> tuple[Counter, dict[str, tuple[str, str]]]:
    counts: Counter = Counter()
    example: dict[str, tuple[str, str]] = {}
    for f in files:
        for ja, zh in parse_srt(f):
            for w in KATA.findall(ja):
                w = w.strip("・")
                if is_noise(w) or w in COMMON or any(w in k or k in w for k in known if len(k) >= 3):
                    continue
                counts[w] += 1
                example.setdefault(w, (ja, zh))
    return counts, example


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="*", type=Path)
    ap.add_argument("--top", type=int, default=60)
    args = ap.parse_args()
    files = args.files or sorted((ROOT / "logs").glob("live-*.srt"))
    cfg = load_config(ROOT / "config.yaml" if (ROOT / "config.yaml").exists() else ROOT / "config.example.yaml")
    known = set(load_glossary(cfg.translate.get("glossary", "glossary.yaml"), cfg.translate.get("auto_glossary")))
    counts, example = collect(files, known)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    lines = [f"# 片假名詞候選 {stamp}", "",
             f"來源：{len(files)} 個字幕紀錄；已排除詞彙表裡的詞和常見外來語。"
             "要保留英文的詞，請告訴我（或自己加進 `glossary.yaml` 的 terms，例：`ビーパス: B-PASS`）。", "",
             "| 片假名 | 次數 | 譯文有英文 | 例句（原文） | 例句（譯文） |", "|---|---|---|---|---|"]
    for w, n in counts.most_common(args.top):
        ja, zh = example[w]
        lines.append(f"| {w} | {n} | {'是' if LATIN.search(zh) else ''} | {ja.replace('|', '／')} | {zh.replace('|', '／')} |")
    out = HERE / "reports" / f"katakana-{stamp}.md"
    out.parent.mkdir(exist_ok=True)
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    prune(out.parent, "katakana-*.md", keep=10)
    print(f"{len(counts)} 個候選，前 {min(args.top, len(counts))} 個寫進 {out}")


if __name__ == "__main__":
    main()
