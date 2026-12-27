"""唱歌考卷：手上的歌回錄音＋正確歌詞（LRCLIB），量唱歌時聽得對不對（I37、唱歌優化計畫第 0 階段）。

  .venv\\Scripts\\python.exe tuning\\song_exam.py build            # 依 benchmark/song/spec.json 查歌詞、對時間，存成 exam.json
  .venv\\Scripts\\python.exe tuning\\song_exam.py score --group tune --set asr.loud_rms=0

歌詞有著作權：spec.json 只寫歌名、歌手、時間；exam.json（含歌詞）只留本機（.gitignore 已排除），報告不印整段歌詞。
查詢只送歌名、歌手（使用者 12-24 同意的範圍）。歌手可能漏唱或唱錯，所以絕對數字偏高，主要看兩種設定的差。
"""
from __future__ import annotations

import argparse
import difflib
import json
import re
import statistics
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
for p in (HERE, HERE.parent / "src", HERE.parent / "scripts"):
    sys.path.insert(0, str(p))

from eval_asr import cer_ops, normalize  # noqa: E402

SONG = HERE / "benchmark" / "song"
SR = 16000
_LRC = re.compile(r"\[(\d+):(\d+(?:\.\d+)?)\](.*)")


def norm(t: str) -> str:
    """比對用：去標點空白、全形英數轉半形、小寫、片假名轉平假名。"""
    import unicodedata

    t = unicodedata.normalize("NFKC", normalize(t)).lower()
    t = "".join(chr(ord(c) - 0x60) if "ァ" <= c <= "ヶ" else c for c in t)
    return re.sub(r"[\W_]+", "", t)


def parse_lrc(text: str) -> list[tuple[float, str]]:
    out = []
    for ln in text.splitlines():
        m = _LRC.match(ln.strip())
        if m:
            out.append((int(m[1]) * 60 + float(m[2]), m[3].strip()))
    return out


def fetch(title: str, artist: str) -> list[dict]:
    q = {"track_name": title, **({"artist_name": artist} if artist else {})}
    req = urllib.request.Request("https://lrclib.net/api/search?" + urllib.parse.urlencode(q),
                                 headers={"User-Agent": "lyrics-client/1.0"})
    with urllib.request.urlopen(req, timeout=20) as r:
        return [d for d in json.load(r) if d.get("syncedLyrics")]


def offset(segs, lrc) -> tuple[float, int]:
    """聽到的句子和歌詞行配對，取最多配對同意的時間差（錄音秒 − 歌曲秒）。"""
    votes = []
    for s in segs:
        a = norm(s["text"])
        for t, text in lrc:
            b = norm(text)
            if len(a) >= 5 and len(b) >= 5:
                m = difflib.SequenceMatcher(None, a, b, autojunk=False)
                blk = m.find_longest_match(0, len(a), 0, len(b))
                if blk.size >= max(5, 0.5 * len(b)):
                    # 句子裡第 blk.a 個字對到這行第 blk.b 個字：按字數比例估時間
                    at = s["start"] + (s["end"] - s["start"]) * blk.a / len(a)
                    votes.append(at - t - 0.15 * blk.b)
    if not votes:
        return 0.0, 0
    best = max(votes, key=lambda v: sum(abs(v - w) < 3 for w in votes))
    near = [w for w in votes if abs(w - best) < 3]
    return statistics.median(near), len(near)


def load(pcm: str, a: float, b: float):
    import numpy as np

    with open(SONG / pcm, "rb") as f:
        f.seek(int(a * SR) * 2)
        return np.frombuffer(f.read(int((b - a) * SR) * 2), "<i2").astype(np.float32) / 32768


def build(ids: list[str]) -> None:
    from live_translator.asr.streamer import WhisperEngine
    from live_translator.config import load_config

    spec = json.loads((SONG / "spec.json").read_text(encoding="utf-8"))
    model = WhisperEngine(load_config().asr).model
    old = SONG / "exam.json"
    out = [s for s in json.loads(old.read_text(encoding="utf-8")) if s["id"] not in ids] if ids and old.exists() else []
    for s in spec:
        if ids and s["id"] not in ids:
            continue
        audio = load(s["pcm"], s["start"], s["end"])
        segs = [{"start": x.start, "end": x.end, "text": x.text} for x in model.transcribe(
            audio, language=s.get("lang", "ja"), beam_size=5, vad_filter=False, condition_on_previous_text=False)[0]]
        cands = []
        for d in fetch(s["title"], s["artist"])[:8]:
            lrc = parse_lrc(d["syncedLyrics"])
            off, n = offset(segs, lrc)
            cands.append((n, -d["id"], off, lrc, d))
        time.sleep(0.5)
        if not cands or max(c[0] for c in cands) < 2:
            print(f"{s['id']}: 對不上（候選 {len(cands)}）")
            continue
        n, _, off, lrc, d = max(cands, key=lambda c: c[:2])
        lines = []
        for (t, text), nxt in zip(lrc, lrc[1:] + [(lrc[-1][0] + 8, "")]):
            t0, t1 = t + off, min(nxt[0], t + 15) + off
            if text and t0 >= -1 and t1 <= len(audio) / SR + 1:
                lines.append({"start": round(t0 + s["start"], 2), "end": round(t1 + s["start"], 2), "text": text})
        out.append({**s, "lrclib": d["id"], "offset": round(off, 2), "votes": n, "lines": lines})
        dur = lines[-1]["end"] - lines[0]["start"]
        chars = sum(len(norm(x["text"])) for x in lines)
        print(f"{s['id']}: 配對 {n} 句、{len(lines)} 行、{chars} 字、{chars / dur:.1f} 字／秒、"
              f"{lines[0]['start']:.0f}～{lines[-1]['end']:.0f}s、版本 {d['id']}（{d['duration']:.0f}s）")
    (SONG / "exam.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")


def score_song(song: dict, finals) -> tuple[int, int, int, int]:
    """整首一起對齊：錯字、漏字、多字、答案字數。"""
    a, b = song["lines"][0]["start"] - 1, song["lines"][-1]["end"] + 1
    hyp = "".join(norm(f.source) for f in finals if a <= (f.start + f.end) / 2 + song["start"] <= b)
    return cer_ops(hyp, "".join(norm(x["text"]) for x in song["lines"]))


def score(args) -> None:
    from eval_translation import set_value, title_hw_for
    from run_cases import recognize

    from live_translator.asr.streamer import build_engine
    from live_translator.config import glossary_hotwords, load_config, load_corrections, load_glossary

    cfg = load_config()
    gpath, auto = cfg.translate.get("glossary"), cfg.translate.get("auto_glossary")
    glossary, corr = load_glossary(gpath, auto), load_corrections(gpath, auto)
    songs = [s for s in json.loads((SONG / "exam.json").read_text(encoding="utf-8"))
             if args.group in ("all", s["group"]) and (not args.ids or s["id"] in args.ids)]
    engine = build_engine(cfg.asr)
    hot = glossary_hotwords(cfg.asr, glossary, auto)
    for conf in args.set or [""]:
        import copy

        c = copy.deepcopy(cfg)
        for kv in filter(None, conf.split(",")):
            set_value(c, *kv.split("=", 1))
        engine.cfg = c.asr
        engine.hotwords = {}
        if c.asr.get("song_no_hotwords"):   # 只給這支工具用：完全不給提示詞
            pass
        else:
            engine.add_hotwords("ja", hot)
        engine.set_language(c.asr.get("language", "auto"))
        engine.title = "【歌枠】"   # 考卷都是歌回；asr.song_mode: auto 會看標題
        rows, t0 = [], time.time()
        if args.clip:   # 沒有答案的片段（搖滾、聊天）：只看輸出多少字，抓亂編
            for clip in args.clip:
                pcm, a, b = clip.split(":")
                fin = recognize(load(pcm, float(a), float(b)), c, engine, corr)
                print(f"[{conf or '目前設定'}] {clip}：{len(fin)} 句、{sum(len(norm(f.source)) for f in fin)} 字")
                for f in fin if args.show else []:
                    print(f"      {f.start + float(a):7.1f}-{f.end + float(a):7.1f} {f.source}")
            continue
        for s in songs:
            fin = recognize(load(s["pcm"], s["start"], s["end"]), c, engine, corr)
            ops = score_song(s, fin)
            rows.append((s, ops))
            if args.dump:   # 給 song_lookup.py、翻譯評分用（只留本機）
                f = SONG / f"finals_{args.dump}.json"
                d = json.loads(f.read_text(encoding="utf-8")) if f.exists() else {}
                d[s["id"]] = [{"start": round(x.start + s["start"], 2), "end": round(x.end + s["start"], 2),
                               "text": x.source} for x in fin]
                f.write_text(json.dumps(d, ensure_ascii=False, indent=1), encoding="utf-8")
            if args.show:
                for f in fin:
                    print(f"      {f.start + s['start']:7.1f}-{f.end + s['start']:7.1f} {f.source}")
        print(f"[{conf or '目前設定'}] {time.time() - t0:.0f}s")
        for s, (x, d, i, n) in rows:
            print(f"   {s['id']:12s} 漏聽＋聽錯 {(x + d) / n * 100:5.1f}%  錯 {x} 漏 {d} 多 {i}／{n} 字")
        x, d, i, n = (sum(r[1][k] for r in rows) for k in range(4))
        print(f"   {'合計':10s} 漏聽＋聽錯 {(x + d) / n * 100:5.1f}%  錯 {x / n * 100:.1f} 漏 {d / n * 100:.1f} 多 {i / n * 100:.1f}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["build", "score"])
    ap.add_argument("ids", nargs="*")
    ap.add_argument("--group", default="tune", choices=["tune", "test", "all"])
    ap.add_argument("--set", action="append", default=[], help="一組設定，逗號分隔；可以給多組")
    ap.add_argument("--show", action="store_true")
    ap.add_argument("--dump", default="", help="把聽到的句子存成 benchmark/song/finals_<名稱>.json")
    ap.add_argument("--clip", action="append", default=[], help="檔名:起:迄，沒有答案的片段，只列輸出")
    a = ap.parse_args()
    build(a.ids) if a.cmd == "build" else score(a)
