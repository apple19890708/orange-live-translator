"""IdolSongsJp 聽歌考卷（終極目標 1；使用者 12-27 同意下載）：下載需要的檔案，轉成 16kHz 單聲道。

  .venv/Scripts/python.exe -X utf8 tuning/idol_prep.py download   # 約 3GB → cache/exp/idol/
  .venv/Scripts/python.exe -X utf8 tuning/idol_prep.py convert    # → tuning/benchmark/song/idol/<歌>.{mix,vocal}.pcm、idol.json

授權（LICENSE.md）：非商業研究可用；混音、伴奏、分軌不可以拿來訓練模型，只有人聲可以；不可以散布音樂；發表時要引用論文。
歌詞與聲音只留本機（.gitignore 已排除），紀錄只寫數字。"""
import json
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC, OUT = ROOT / "cache" / "exp" / "idol", ROOT / "tuning" / "benchmark" / "song" / "idol"
REPO, MIX, STEM = "imprt/idol-songs-jp", "master_48k32b_-9LUFS", "stem4_48k32b_-9LUFS"


def ids() -> list[str]:
    return sorted(p.stem for p in (SRC / "lyrics").glob("*.txt") if not p.stem.endswith("-with_call"))


def download() -> None:
    from huggingface_hub import snapshot_download

    text = ["LICENSE.md", "README.md", "notes.txt", "lyrics/*", "lyrics_kana/*"]
    snapshot_download(REPO, repo_type="dataset", local_dir=SRC, allow_patterns=text)
    snapshot_download(REPO, repo_type="dataset", local_dir=SRC, max_workers=6,
                      allow_patterns=[f"{MIX}/{i}.wav" for i in ids()] + [f"{STEM}/*/vocals.wav"])


def one(i: str) -> dict:
    import numpy as np
    sys.path.insert(0, str(ROOT / "src"))
    from live_translator.audio.file_source import load_audio

    row = {"id": i}
    for kind, f in (("mix", SRC / MIX / f"{i}.wav"), ("vocal", SRC / STEM / i / "vocals.wav")):
        y = load_audio(str(f))
        (OUT / f"{i}.{kind}.pcm").write_bytes((np.clip(y, -1, 1) * 32767).astype("<i2").tobytes())
        row[kind] = {"秒": round(y.size / 16000, 1), "dBFS": round(20 * float(np.log10(np.sqrt((y ** 2).mean()) + 1e-9)), 1)}
    for k in ("lyrics", "lyrics_kana"):
        t = (SRC / k / f"{i}.txt").read_text(encoding="utf-8-sig")
        row[k] = [ln.strip() for ln in re.split(r"\r?\n", t) if ln.strip()]
    return row


if __name__ == "__main__":
    if sys.argv[1] == "download":
        download()
    else:
        OUT.mkdir(parents=True, exist_ok=True)
        with ThreadPoolExecutor(4) as ex:
            rows = list(ex.map(one, ids()))
        (OUT / "idol.json").write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")
        for r in rows:
            print(r["id"], r["mix"], r["vocal"], len(r["lyrics"]), "行", sum(map(len, r["lyrics"])), "字")
