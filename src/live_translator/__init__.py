"""Orange Live Translate。版本號只寫在專案根目錄的 VERSION 檔（程式、擴充功能、安裝檔共用）。"""
from pathlib import Path

try:
    __version__ = (Path(__file__).resolve().parents[2] / "VERSION").read_text(encoding="utf-8").strip()
except OSError:
    __version__ = "0.0.0"
