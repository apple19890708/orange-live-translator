"""準備小顯示卡（8GB 以下）用的日文翻譯模型 Sakura-1.5B（E139）。

官方只提供 fp16 檔（3.56GB，載入佔約 3.3GB 顯示記憶體），所以在使用者電腦上用 Ollama 附的 llama-quantize
壓成 Q8（1.9GB，佔約 1.9GB；量測分數和 fp16 差不多）再登記到 Ollama。下載的大檔做完就刪掉。

  python -m live_translator.small_model          需要時下載、壓縮、登記（安裝程式呼叫）
  python -m live_translator.small_model --list   印出這台電腦預設需要的翻譯模型（一行一個）
"""
from __future__ import annotations

import hashlib
import shutil
import subprocess
import sys
from pathlib import Path

from .config import ROOT, load_config

NAME = "sakura-1.5b-qwen2.5-v1.0:q8"
REPO = "SakuraLLM/Sakura-1.5B-Qwen2.5-v1.0-GGUF"
FILE = "sakura-1.5b-qwen2.5-v1.0-fp16.gguf"
SHA256 = "eb0f76c7d52710329c4071d8fbbef5c51f9a4f047c066472e6c7063a53e45764"
WORK = ROOT / "cache" / "small_model"
MODELFILE = '''FROM ./q8.gguf
TEMPLATE """{{- range .Messages }}<|im_start|>{{ .Role }}
{{ .Content }}<|im_end|>
{{ end }}<|im_start|>assistant
"""
PARAMETER stop "<|im_end|>"
PARAMETER stop "<|im_start|>"
'''


def find_ollama() -> Path | None:
    p = shutil.which("ollama") or str(Path.home() / "AppData/Local/Programs/Ollama/ollama.exe")
    return Path(p) if Path(p).exists() else None


def find_quantizer(ollama: Path) -> Path | None:
    """Ollama 附的壓縮工具（0.40 有；太舊的版本可能沒有）。"""
    p = ollama.resolve().parent / "lib" / "ollama" / "llama-quantize.exe"
    return p if p.exists() else None


def default_models() -> list[str]:
    """這台電腦照預設設定需要的翻譯模型（不看使用者的 config.yaml：自己指定的模型由使用者自己準備）。"""
    t = load_config(ROOT / "config.example.yaml").translate
    return list(dict.fromkeys(m for m in [t["model"], *t["models"].values()] if m))


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(1 << 22):
            h.update(chunk)
    return h.hexdigest()


def prepare(work: Path = WORK) -> bool:
    """下載 → 核對 → 壓成 Q8 → 登記到 Ollama。成功回傳 True；不管成不成功都清掉壓縮後的暫存檔。"""
    ollama = find_ollama()
    quant = find_quantizer(ollama) if ollama else None
    if quant is None:
        print("找不到 Ollama 附的模型壓縮工具。請把 Ollama 更新到最新版，再執行一次「安裝.bat」。")
        return False
    work.mkdir(parents=True, exist_ok=True)
    if shutil.disk_usage(work).free < 9 * 1024**3:
        print("硬碟空間不足：準備日文模型時暫時需要約 9GB（做完只佔約 1.9GB）。")
        return False
    from huggingface_hub import hf_hub_download

    print(f"下載 {REPO}（約 3.6GB，來源：Hugging Face）…", flush=True)
    src = Path(hf_hub_download(REPO, FILE, local_dir=work))   # 中斷的話下次會接著下載
    if sha256_of(src) != SHA256:
        shutil.rmtree(work, ignore_errors=True)
        print("下載的檔案核對不符，已刪除。請再執行一次「安裝.bat」。")
        return False
    out = work / "q8.gguf"
    try:
        print("壓縮成 Q8（約 10 秒）…", flush=True)
        r = subprocess.run([str(quant), str(src), str(out), "Q8_0"], capture_output=True)
        if r.returncode != 0 or not out.exists():
            print("壓縮失敗：", r.stderr.decode("utf-8", "replace")[-300:])
            return False
        (work / "Modelfile").write_text(MODELFILE, encoding="utf-8", newline="\n")
        r = subprocess.run([str(ollama), "create", NAME, "-f", "Modelfile"], cwd=work, capture_output=True)
        if r.returncode != 0:
            print("登記到 Ollama 失敗：", r.stderr.decode("utf-8", "replace")[-300:])
            return False
    finally:
        out.unlink(missing_ok=True)
    shutil.rmtree(work, ignore_errors=True)
    return True


def main(argv: list[str]) -> int:
    for s in (sys.stdout, sys.stderr):
        s.reconfigure(encoding="utf-8", errors="replace")
    if "--list" in argv:
        print("\n".join(default_models()))
        return 0
    try:
        return 0 if prepare() else 1
    except Exception as e:
        print(f"準備日文模型失敗：{e!r}")
        return 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
