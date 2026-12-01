"""設定檔載入：config.yaml 覆蓋 config.example.yaml 的預設值。"""
from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[2]


def _merge(base: dict, override: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in (override or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _merge(out[k], v)
        else:
            out[k] = v
    return out


class Config(dict):
    """dict，但可以用 cfg.asr.model 這種寫法讀取。"""

    def __getattr__(self, name: str) -> Any:
        try:
            v = self[name]
        except KeyError as e:
            raise AttributeError(name) from e
        return Config(v) if isinstance(v, dict) else v


def load_config(path: str | Path | None = None) -> Config:
    defaults = yaml.safe_load((ROOT / "config.example.yaml").read_text(encoding="utf-8"))
    user_path = Path(path) if path else ROOT / "config.yaml"
    user = {}
    if user_path.exists():
        user = yaml.safe_load(user_path.read_text(encoding="utf-8")) or {}
    return Config(_merge(defaults, user))


def _glossary_file(path: str | Path | None) -> Path | None:
    if not path:
        return None
    p = Path(path)
    if not p.is_absolute():
        p = ROOT / p
    if not p.exists():
        p = ROOT / "glossary.example.yaml"
    return p if p.exists() else None


def _auto_section(auto: str | Path | None, key: str) -> dict[str, str]:
    """自動詞彙表（夜間任務量測過才加入，`translate.auto_glossary`）。不存在或設成 false 就是空的。"""
    if not auto:
        return {}
    p = Path(auto)
    if not p.is_absolute():
        p = ROOT / p
    if not p.exists():
        return {}
    data = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
    return {str(k): str(v) for k, v in (data.get(key) or {}).items() if k}


def load_corrections(path: str | Path | None, auto: str | Path | None = None) -> list[tuple[str, str]]:
    """詞彙表裡的 corrections：「常聽錯的寫法: 正確原文」，辨識完立刻替換（在顯示和翻譯之前）。
    長的先換，避免短的規則先吃掉長的。auto＝自動詞彙表，同一個詞以使用者的詞彙表為準。"""
    merged = _auto_section(auto, "corrections")
    p = _glossary_file(path)
    if p is not None:
        data = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
        merged.update({str(k): str(v) for k, v in (data.get("corrections") or {}).items() if k})
    return sorted(merged.items(), key=lambda kv: -len(kv[0]))


def apply_corrections(text: str, corrections: list[tuple[str, str]]) -> str:
    for wrong, right in corrections:
        if wrong in text:
            text = text.replace(wrong, right)
    return text


def load_glossary(path: str | Path | None, auto: str | Path | None = None) -> dict[str, str]:
    """詞彙表的 terms。auto＝自動詞彙表，先放自動的詞，再用使用者的詞覆蓋（使用者優先）。
    自動詞彙表的 translate_terms 也算進來（只給翻譯用，不當辨識提示詞，見 glossary_hotwords）。"""
    merged = _auto_section(auto, "translate_terms")
    merged.update(_auto_section(auto, "terms"))
    if not path:
        return merged
    p = Path(path)
    if not p.is_absolute():
        p = ROOT / p
    if not p.exists():
        p = ROOT / "glossary.example.yaml"
        if not p.exists():
            return merged
    data = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
    merged.update({str(k): str(v) for k, v in (data.get("terms") or {}).items()})
    return merged


def glossary_hotwords(asr_cfg, glossary: dict[str, str], auto: str | Path | None = None) -> list[str]:
    """詞彙表裡的日文詞當作辨識提示詞。asr.glossary_hotwords: false 時不加（P3：其他主播的詞會干擾辨識）。
    自動詞彙表的 translate_terms 只給翻譯用、不當提示詞：一般詞彙當提示詞會讓其他段落聽錯（E77）。"""
    if not bool((asr_cfg or {}).get("glossary_hotwords", True)):
        return []
    only = _auto_section(auto, "translate_terms")
    terms = _auto_section(auto, "terms")
    # 使用者詞彙表改了譯文的詞，以使用者為準（照常當提示詞）
    skip = {k for k, v in only.items() if k not in terms and glossary.get(k) == v}
    return [k for k in glossary if k not in skip and any(ord(c) > 0x3000 for c in k)]
