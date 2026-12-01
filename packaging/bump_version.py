"""改版本號：同時改 VERSION 和 extension/manifest.json。

用法：.venv\\Scripts\\python.exe packaging\\bump_version.py 0.3.1
規則（參考知了 Cicada）：只修錯 → 第三位 +1；有新功能 → 第二位 +1。
改完記得在 CHANGELOG.md 最上面寫這一版給使用者看的更新說明。
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def bump(version: str) -> None:
    if not re.fullmatch(r"\d+\.\d+\.\d+", version):
        sys.exit("版本號格式：數字.數字.數字，例如 0.3.1")
    (ROOT / "VERSION").write_text(version + "\n", encoding="utf-8")
    m = ROOT / "extension" / "manifest.json"
    text = m.read_text(encoding="utf-8")
    m.write_text(re.sub(r'("version":\s*")[^"]+(")', rf"\g<1>{version}\g<2>", text, count=1), encoding="utf-8")
    print(f"版本改成 {version}（VERSION、extension/manifest.json）。請在 CHANGELOG.md 寫更新說明。")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    bump(sys.argv[1])
