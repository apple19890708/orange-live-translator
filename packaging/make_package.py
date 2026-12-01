"""打包給其他人用：產生 dist/OrangeLiveTranslate-版本.zip 和核對檔 .sha256.txt。
版本號只寫在 VERSION；改版本用 packaging/bump_version.py，打包前會檢查擴充功能的版本和 VERSION 一致。

只放執行需要的檔案（白名單），不會帶到使用者自己的 config.yaml、glossary.yaml、
user_state.json、logs/、cache/，也不會帶到 tuning/ 的評分資料。
調校成果都在包裡：程式碼（src/）、預設值（config.example.yaml）、
詞彙表（glossary.example.yaml、data/auto_glossary.yaml）。

用法：.venv\\Scripts\\python.exe packaging\\make_package.py
"""
from __future__ import annotations

import hashlib
import json
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
HERE = ROOT / "packaging"
NAME = "OrangeLiveTranslate"
KEEP = 3  # dist/ 只留最近幾份壓縮檔（CLAUDE.md §4-9）

# 專案裡要帶的檔案（相對路徑；資料夾會整個帶，略過 __pycache__）
INCLUDE = [
    "src/live_translator",
    "extension",
    "launcher",
    "OrangeLiveTranslate.exe",
    "VERSION",
    "CHANGELOG.md",
    "config.example.yaml",
    "glossary.example.yaml",
    "data/auto_glossary.yaml",
    "pyproject.toml",
    "README.md",
    "run.bat",
]
# packaging/ 裡放到包最上層的檔案
TOP = ["安裝.bat", "install.ps1", "安裝說明.txt"]
# 絕對不能進包的檔名（保險）
PRIVATE = {"config.yaml", "glossary.yaml", "user_state.json"}


def iter_files():
    for rel in INCLUDE:
        p = ROOT / rel
        if not p.exists():
            sys.exit(f"找不到 {rel}")
        if p.is_file():
            yield p, rel
            continue
        for f in sorted(p.rglob("*")):
            if f.is_file() and "__pycache__" not in f.parts and f.suffix != ".pyc":
                yield f, f.relative_to(ROOT).as_posix()


def text_for_windows(path: Path, bom: bool) -> bytes:
    """.bat／.ps1 用 CRLF；.ps1 加 BOM，Windows PowerShell 5.1 才會用 UTF-8 讀中文。"""
    t = path.read_text(encoding="utf-8-sig").replace("\r\n", "\n").replace("\n", "\r\n")
    return (b"\xef\xbb\xbf" if bom else b"") + t.encode("utf-8")


def read_version() -> str:
    """VERSION 和擴充功能 manifest.json 的版本要一致，否則不打包。"""
    version = (ROOT / "VERSION").read_text(encoding="utf-8").strip()
    ext = json.loads((ROOT / "extension" / "manifest.json").read_text(encoding="utf-8"))["version"]
    if ext != version:
        sys.exit(f"版本不一致：VERSION={version}、extension/manifest.json={ext}（用 packaging/bump_version.py 一起改）")
    return version


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def main() -> Path:
    version = read_version()
    out_dir = ROOT / "dist"
    out_dir.mkdir(exist_ok=True)
    out = out_dir / f"{NAME}-{version}.zip"
    n = 0
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        for f, rel in iter_files():
            if Path(rel).name in PRIVATE or rel.startswith(("logs/", "cache/")):
                sys.exit(f"白名單帶到私人檔案：{rel}")
            z.write(f, f"{NAME}/{rel}")
            n += 1
        for name in TOP:
            f = HERE / name
            data = text_for_windows(f, bom=f.suffix == ".ps1") if f.suffix in (".bat", ".ps1", ".txt") else f.read_bytes()
            z.writestr(f"{NAME}/{name}", data)
            n += 1
    sys.path.insert(0, str(ROOT / "src"))
    from live_translator.housekeeping import prune

    # 核對檔：拿到的人可以用 PowerShell 的 Get-FileHash 比對，確認檔案沒有損壞或被改過
    check = out.with_suffix(".sha256.txt")
    check.write_text(f"{sha256(out)}  {out.name}" + chr(10), encoding="utf-8")
    prune(out_dir, f"{NAME}-*.zip", keep=KEEP)
    prune(out_dir, f"{NAME}-*.sha256.txt", keep=KEEP)
    print(f"完成：{out}（版本 {version}，{n} 個檔案，{out.stat().st_size / 1024 / 1024:.1f}MB）")
    print(f"核對檔：{check}")
    return out


if __name__ == "__main__":
    main()
