"""「這句怪怪的」標記：看直播時覺得哪一句中文怪，右鍵字幕按一下就記下來，之後用錄音做成調校案例。

- 記在 logs/live-時間.flags.jsonl（和 .srt、.pcm 同名；時間就是錄音裡的秒數）。
- 錄音只留最近幾場（log.keep_audio）。舊錄音被刪之前，標記過的段落（前後各 PAD 秒）
  先剪到 logs/flagged/，那裡也有數量上限（log.keep_flagged），不會越來越大。
- 使用者不懂日文也能標：只要覺得中文不通順、不合理就標，是聽錯還是翻錯由調校時判斷。
"""
from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

PAD = 15.0            # 剪下標記段落時，前後各多留幾秒（上下文、讓 Whisper 有前文）
BYTES_PER_S = 32000   # 錄音格式：16kHz、16 位元、單聲道


def flags_path(log_path: str | Path) -> Path:
    """和字幕紀錄、錄音同名的標記檔。"""
    return Path(log_path).with_suffix(".flags.jsonl")


def add_flag(path: str | Path, ev, title: str = "") -> dict:
    """記一筆標記；同一句標兩次只記一次。"""
    path = Path(path)
    if any(f.get("id") == ev.id for f in load_flags(path)):
        return {}
    rec = {"time": datetime.now().isoformat(timespec="seconds"), "id": ev.id,
           "start": round(float(ev.start), 2), "end": round(float(ev.end), 2),
           "source": ev.source, "target": ev.target, "lang": ev.lang, "title": title}
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    return rec


def load_flags(path: str | Path) -> list[dict]:
    try:
        lines = Path(path).read_text(encoding="utf-8").splitlines()
    except OSError:
        return []
    out = []
    for line in lines:
        try:
            out.append(json.loads(line))
        except ValueError:
            continue
    return out


def save_flagged_clips(pcm: str | Path, out_dir: str | Path, keep: int = 200) -> list[Path]:
    """把這場錄音裡標記過的段落剪出來（錄音要被刪之前呼叫）。回傳新存的音檔。"""
    from .housekeeping import prune

    pcm, out_dir = Path(pcm), Path(out_dir)
    flags = load_flags(flags_path(pcm))
    if not flags or not pcm.is_file():
        return []
    out_dir.mkdir(parents=True, exist_ok=True)
    saved: list[Path] = []
    size = pcm.stat().st_size
    with pcm.open("rb") as f:
        for fl in flags:
            a = max(0.0, float(fl["start"]) - PAD)
            b = float(fl["end"]) + PAD
            lo = int(a * BYTES_PER_S) // 2 * 2
            hi = min(size, int(b * BYTES_PER_S) // 2 * 2)
            if hi <= lo:
                continue
            f.seek(lo)
            data = f.read(hi - lo)
            dst = out_dir / f"{pcm.stem}-{int(float(fl['start'])):05d}.pcm"
            dst.write_bytes(data)
            # 剪下來的音檔從 clip_start 秒開始；標記那句在音檔裡是 start - clip_start 秒
            meta = dict(fl, recording=pcm.name, clip_start=round(lo / BYTES_PER_S, 2))
            dst.with_suffix(".json").write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
            saved.append(dst)
    if keep > 0:
        prune(out_dir, "*.pcm", keep=keep)
        live = {p.stem for p in out_dir.glob("*.pcm")}
        for j in out_dir.glob("*.json"):
            if j.stem not in live:
                try:
                    j.unlink()
                except OSError:
                    pass
    return saved


def list_flags(logs: str | Path) -> list[dict]:
    """所有還找得到的標記（錄音還在的場次＋已經剪下來的段落），新的在前。"""
    logs = Path(logs)
    out: list[dict] = []
    seen: set[tuple[str, int]] = set()
    for p in sorted(logs.glob("live-*.flags.jsonl"), reverse=True):
        pcm = p.with_name(p.name.replace(".flags.jsonl", ".pcm"))
        for fl in load_flags(p):
            seen.add((pcm.name, int(float(fl["start"]))))
            out.append(dict(fl, recording=pcm.name, audio=str(pcm) if pcm.is_file() else "",
                            clip_start=0.0))
    for j in sorted((logs / "flagged").glob("*.json"), reverse=True):
        try:
            fl = json.loads(j.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        key = (fl.get("recording", ""), int(float(fl.get("start", 0))))
        audio = j.with_suffix(".pcm")
        hit = next((o for o in out if (o["recording"], int(float(o["start"]))) == key), None)
        if hit is not None:
            if not hit["audio"] and audio.is_file():
                hit.update(audio=str(audio), clip_start=fl.get("clip_start", 0.0))
            continue
        out.append(dict(fl, audio=str(audio) if audio.is_file() else ""))
    return out


def print_flags(logs: str | Path) -> None:
    """命令列：列出使用者標記過的句子（調校時用）。"""
    flags = list_flags(logs)
    if not flags:
        print("還沒有標記過的句子（直播時在字幕上按右鍵 →「這句怪怪的」）")
        return
    for fl in flags:
        t = float(fl["start"]) - float(fl.get("clip_start", 0.0))
        where = f"{fl['audio']} 的 {t:.1f} 秒" if fl.get("audio") else "錄音已刪除"
        print(f"[{fl.get('time', '')}] {fl.get('title', '')}")
        print(f"  日：{fl.get('source', '')}")
        print(f"  中：{fl.get('target', '')}")
        print(f"  錄音：{where}")
