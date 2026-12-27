"""依分頁標題，把標題提到的成員日文名字加進辨識提示詞（E105）。

成員名字不能一律當提示詞：「ぼたん（按鈕）」「マリン」這類也是一般詞，全部加進去會讓其他段落聽錯（E77）。
所以只在分頁標題（日文直播標題或中文剪輯標題，例如【獅白牡丹/雪花菈米】）提到該成員時才加，
換標題時拿掉上一位的名字。

成員表放在自動詞彙表 `data/auto_glossary.yaml` 的 `members` 段落：

    members:
      獅白ぼたん:                     # 日文全名（一定會當提示詞）
        match: [獅白牡丹, ししろん]    # 標題裡出現這些字也算（中文名、暱稱）
        hotwords: [ぼたん, ししろん]   # 另外加的提示詞（暱稱）
      桃鈴ねね:
        zh: {ねね: 音音}              # 只在標題提到她時才加進「翻譯」詞彙表的暱稱（和一般詞重疊，不能一律加，E149）

設定 `asr.title_hotwords: false` 可以關掉。
"""
from __future__ import annotations

from pathlib import Path


def load_members(auto: str | Path | bool | None) -> dict[str, dict]:
    """讀自動詞彙表的 members 段落；沒有檔案或關閉時回傳空的。"""
    if not auto or auto is True:
        return {}
    p = Path(auto)
    if not p.is_absolute():
        from ..config import ROOT

        p = ROOT / p
    if not p.exists():
        return {}
    import yaml

    data = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
    out: dict[str, dict] = {}
    for name, v in (data.get("members") or {}).items():
        v = v or {}
        out[str(name)] = {"match": [str(x) for x in v.get("match") or []],
                          "hotwords": [str(x) for x in v.get("hotwords") or []],
                          "zh": {str(k): str(z) for k, z in (v.get("zh") or {}).items()}}
    return out


def title_members(title: str, members: dict[str, dict]) -> list[str]:
    """標題提到哪些成員（日文全名）。"""
    if not title:
        return []
    return [n for n, v in members.items() if any(k and k in title for k in [n, *v.get("match", [])])]


def title_glossary(title: str, members: dict[str, dict]) -> dict[str, str]:
    """標題提到的成員 → 要加進翻譯詞彙表的暱稱（E149，`translate.title_names`）。"""
    out: dict[str, str] = {}
    for name in title_members(title, members):
        out.update(members[name].get("zh") or {})
    return out


def title_hotwords(title: str, members: dict[str, dict]) -> list[str]:
    """標題提到的成員 → 要加的日文提示詞（全名＋暱稱，不重複）。"""
    words: list[str] = []
    for name in title_members(title, members):
        words += [name, *members[name].get("hotwords", [])]
    return list(dict.fromkeys(words))


class TitleHotwords:
    """記住上一個標題加了哪些詞，換標題時先拿掉再加新的。

    只動辨識引擎的 `hotwords[lang]`（Whisper 引擎有）；沒有這個屬性的引擎直接略過，不影響介面。
    原本就在提示詞裡的詞（例如使用者詞彙表）不會被拿掉。
    """

    def __init__(self, members: dict[str, dict], lang: str = "ja"):
        self.members = members
        self.lang = lang
        self.added: list[str] = []

    def apply(self, engine, title: str) -> list[str]:
        try:
            engine.title = title   # 歌曲模式要看標題是不是歌回（asr/song.py）
        except AttributeError:
            pass
        hw = getattr(engine, "hotwords", None)
        if not isinstance(hw, dict):
            return []
        cur = [w for w in (hw.get(self.lang) or "").split() if w not in self.added]
        new = [w for w in title_hotwords(title, self.members) if w not in cur]
        self.added = new
        merged = " ".join(cur + new)
        if merged:
            hw[self.lang] = merged
        else:
            hw.pop(self.lang, None)
        return new
