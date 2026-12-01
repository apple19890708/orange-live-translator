"""路線 A：用 yt-dlp 取得 YouTube 日文字幕，批次翻譯並快取。"""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Callable, Iterator

from ..config import ROOT
from ..translate.base import Translator
from .formats import _DIGITS, Cue, join_text, merge_short, parse_json3

CACHE_DIR = ROOT / "cache" / "subs"
_ID_RE = re.compile(r"(?:v=|youtu\.be/|/shorts/|/live/|/embed/)([A-Za-z0-9_-]{11})")


# YouTube 自動字幕的聲音標記：[音楽]、[拍手]、[笑い]、[叫び声]、[Music]、[Applause]…（11-26 使用者：一部影片 275 個，
# 翻成「大家在[音樂]上」）。翻譯前拿掉；拿掉後沒剩字的句子整句不要。只認方括號裡 1～8 個字、沒有標點的。
_SOUND_TAG = re.compile(r"\s*[\[［](?![0-9０-９]+[\]］])[^\[\]［］、。,.!?！？]{1,8}[\]］]\s*")
_HAS_WORD = re.compile(r"[0-9A-Za-z぀-ヿ㐀-鿿가-힯]")


def _tag_gap(m: re.Match) -> str:
    """標記拿掉後：前後都是英文字母才留一個空格（日文不用空格）；數字夾著標記（「10[鼻息]13万」）留「、」，免得接成 1013。"""
    s, i, j = m.string, m.start(), m.end()
    if 0 < i and j < len(s) and s[i - 1] in _DIGITS and s[j] in _DIGITS:
        return ", " if s.isascii() else "、"
    return " " if 0 < i and j < len(s) and s[i - 1].isascii() and s[i - 1].isalnum() and s[j].isascii() and s[j].isalnum() else ""


def strip_sound_tags(cues: list[Cue]) -> list[Cue]:
    """去掉字幕裡的聲音標記；整句只剩標記或標點的就刪掉。改到的句子譯文清空（要重翻）。"""
    out = []
    for c in cues:
        if not _SOUND_TAG.search(c.source):
            out.append(c)
            continue
        src = _SOUND_TAG.sub(_tag_gap, c.source).strip(" 、，,")
        if not _HAS_WORD.search(src):
            continue
        out.append(Cue(c.start, c.end, src))
    return out


class NoSubtitles(Exception):
    pass


class IsLive(Exception):
    pass


def video_id_of(url_or_id: str) -> str:
    if re.fullmatch(r"[A-Za-z0-9_-]{11}", url_or_id):
        return url_or_id
    m = _ID_RE.search(url_or_id)
    if not m:
        raise ValueError(f"看不出影片 ID：{url_or_id}")
    return m.group(1)


def _pick(tracks: dict, keys: list[str]) -> tuple[str, dict] | None:
    for key in keys:
        for name, fmts in tracks.items():
            if name == key or (key.endswith("*") and name.startswith(key[:-1])):
                for f in fmts:
                    if f.get("ext") == "json3":
                        return name, f
    return None


def fetch_subtitles(video_id: str, langs: tuple[str, ...] = ("ja", "en")
                    ) -> tuple[list[Cue], str, bool, str]:
    """回傳 (字幕, 軌道名稱, 是否已是繁中, 原文語言)。
    優先順序：繁中官方 > 影片原本語言的官方字幕 > 其他支援語言的官方字幕 > 原本語言的自動字幕。"""
    import yt_dlp

    opts = {"skip_download": True, "quiet": True, "no_warnings": True}
    with yt_dlp.YoutubeDL(opts) as ydl:
        info = ydl.extract_info(f"https://www.youtube.com/watch?v={video_id}", download=False)
        if info.get("is_live"):
            raise IsLive(video_id)
        subs = info.get("subtitles") or {}
        auto = info.get("automatic_captions") or {}
        orig = (info.get("language") or "").split("-")[0]
        order = [orig] + [lg for lg in langs if lg != orig] if orig in langs else list(langs)

        picked, lang = _pick(subs, ["zh-TW", "zh-Hant"]), "zh"
        already_zh = picked is not None
        if not picked:
            for lg in order:
                picked = _pick(subs, [lg, f"{lg}-*"])
                if picked:
                    lang = lg
                    break
        if not picked:
            # 自動字幕：只用影片原本語言的（YouTube 自動翻譯成別的語言的軌道品質差）
            for lg in order:
                picked = _pick(auto, [f"{lg}-orig"]) or (_pick(auto, [lg]) if lg == orig or not orig else None)
                if picked:
                    lang = lg
                    break
        if not picked:
            raise NoSubtitles(video_id)
        name, fmt = picked
        raw = ydl.urlopen(fmt["url"]).read()

    return prepare_cues(raw, lang, auto=name not in subs, already_zh=already_zh), name, already_zh, lang


# 把 YouTube 自動字幕的碎片重新接成句子再翻：False＝不處理、True＝只移句號後的碎片（E87，沒差，不採用）、
# "sentence"＝還沒講完的句子接到下一句（E88，中文 OCR 組 chrF 29.04 → 30.18，五次平均，11-26 採用）
RESEGMENT: bool | str = "sentence"


def prepare_cues(raw, lang: str, auto: bool, already_zh: bool = False, resegment: bool | None = None) -> list[Cue]:
    """json3 原始字幕 → 要翻譯的句子（App 和 tuning/eval_subs.py 共用同一套處理）。"""
    cues = parse_json3(raw)
    if already_zh:
        for c in cues:
            c.target = c.source
        return cues
    cues = strip_sound_tags(cues)
    if auto:  # 自動字幕比較碎，合併一下
        cues = merge_short(cues, max_chars=90 if lang == "en" else 40, sep=" " if lang == "en" else "")
        mode = RESEGMENT if resegment is None else resegment
        if mode:
            cues = resegment_cues(cues)
        if mode == "sentence":
            cues = merge_sentences(cues)
    return cues


def merge_sentences(cues: list[Cue], max_chars: int = 60, max_gap: float = 0.8) -> list[Cue]:
    """E88：還沒講完的句子（結尾不是「。？！」）和下一句接起來，一句講完再翻（例：「請務必在」＋「演唱會之前記住哦」）。
    停頓超過 max_gap 秒或合起來超過 max_chars 字就不接。"""
    out: list[Cue] = []
    for c in cues:
        if out:
            p = out[-1]
            src = p.source.rstrip()
            if src and src[-1] not in _END and c.start - p.end <= max_gap and len(src) + len(c.source) <= max_chars:
                p.source = join_text(src, c.source)
                p.end = c.end
                continue
        out.append(Cue(c.start, c.end, c.source, c.target))
    return out


_END = "。？！?!"


def resegment_cues(cues: list[Cue], max_tail: int = 8, max_gap: float = 1.0) -> list[Cue]:
    """自動字幕常在句號後面多帶下一句的開頭（「…嬉しいな、それ。だっ」「て給食の…」），翻譯時「畢竟」被拆成兩半。
    句號後面剩的短碎片（≤ max_tail 字）移到下一句開頭；下一句緊接著才移。"""
    out = [Cue(c.start, c.end, c.source, c.target) for c in cues]
    for i in range(len(out) - 1):   # 下一句開頭的「。」屬於這一句（「…いっぱいあるのよ」「。公開されました」）
        c, n = out[i], out[i + 1]
        lead = len(n.source) - len(n.source.lstrip(_END + "、"))
        if lead and n.start - c.end <= max_gap:
            c.source, n.source = c.source + n.source[:lead], n.source[lead:]
    for i in range(len(out) - 1):
        c, n = out[i], out[i + 1]
        cut = max(c.source.rfind(ch) for ch in _END)
        if cut < 0 or cut == len(c.source) - 1:
            continue
        tail = c.source[cut + 1:]
        if len(tail.strip()) > max_tail or n.start - c.end > max_gap or len(c.source[:cut + 1].strip()) < 2:
            continue
        c.source = c.source[:cut + 1]
        n.source = join_text(tail.strip(), n.source)
    return [c for c in out if c.source.strip()]


def _cache_path(video_id: str, model: str) -> Path:
    safe = re.sub(r"[^A-Za-z0-9_.-]", "_", model)
    return CACHE_DIR / f"{video_id}.{safe}.json"


def load_cache(video_id: str, model: str) -> list[Cue] | None:
    """翻完的快取（相容舊格式）。沒翻完的（partial）回傳 None，用 load_partial 讀。"""
    data = _read_cache(video_id, model)
    if data is None or not data.get("complete", True):
        return None
    return [Cue(**c) for c in data["cues"]]


def _read_cache(video_id: str, model: str) -> dict | None:
    p = _cache_path(video_id, model)
    if not p.exists():
        return None
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def save_cache(video_id: str, model: str, cues: list[Cue], track: str, lang: str = "ja",
               complete: bool = True) -> None:
    """complete=False＝翻到一半（重新整理、換影片、出錯時保留，下次接著翻）。"""
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    p = _cache_path(video_id, model)
    tmp = p.with_suffix(".tmp")
    tmp.write_text(
        json.dumps({"video_id": video_id, "track": track, "lang": lang, "complete": complete,
                    "cues": [c.to_dict() for c in cues]}, ensure_ascii=False),
        encoding="utf-8",
    )
    tmp.replace(p)


def clear_cache(video_id: str, model: str) -> bool:
    """刪掉這部影片的翻譯（選單的「清除這部影片的翻譯」）。"""
    p = _cache_path(video_id, model)
    if p.exists():
        p.unlink()
        return True
    return False


def batch_order(cues: list[Cue], batch_size: int, pos: float | None) -> list[int]:
    """還沒翻的批次（起始索引）要先翻哪個：從播放位置所在的批次往後，翻到最後再回頭補前面沒翻的。"""
    todo = [i for i in range(0, len(cues), batch_size)
            if any(not c.done for c in cues[i:i + batch_size])]
    if pos is None or not todo:
        return todo
    here = 0
    for i in range(0, len(cues), batch_size):
        if cues[i].start <= pos:
            here = i
    return [i for i in todo if i >= here] + [i for i in todo if i < here]


def translate_cues(cues: list[Cue], translator: Translator, batch_size: int = 12,
                   context_size: int = 4, lang: str = "ja",
                   position: Callable[[], float | None] | None = None,
                   max_fail: int = 3) -> Iterator[tuple[int, int, list[Cue]]]:
    """逐批翻譯，每完成一批 yield (起始索引, 結束索引, 該批字幕)。
    position：目前播放到幾秒（每翻完一批重新看一次，使用者跳進度就從新位置開始翻）。
    一批出錯（例：Ollama 回 500）先重試、再逐句翻；逐句也失敗的句子先跳過，連續 max_fail 批都失敗才放棄。"""
    tried: set[int] = set()
    fails = 0
    while True:
        order = [i for i in batch_order(cues, batch_size, position() if position else None) if i not in tried]
        if not order:
            return
        i = order[0]
        tried.add(i)
        chunk = cues[i:i + batch_size]
        todo = [c for c in chunk if not c.done]
        ctx = [(c.source, c.target) for c in cues[max(0, i - context_size):i] if c.target]
        ok = _translate_chunk(translator, todo, ctx, lang)
        fails = 0 if ok else fails + 1
        if fails >= max_fail:
            raise RuntimeError(f"翻譯模型連續 {fails} 批出錯，先停止（翻好的部分已保留）")
        yield i, i + len(chunk), chunk


def _translate_chunk(translator: Translator, todo: list[Cue], ctx: list[tuple[str, str]], lang: str) -> bool:
    """回傳這批是否至少有翻出東西。"""
    if not todo:
        return True
    for _attempt in range(2):
        try:
            targets = translator.translate_batch([c.source for c in todo], ctx, lang)
            for c, t in zip(todo, targets):
                c.target = t
                c.skip = not t   # 翻出來是空的（標點、語助詞）也算翻好了
            return True
        except Exception as e:  # noqa: BLE001  模型偶爾回 500：重試一次，再逐句
            print(f"[subs] 一批翻譯失敗（{e!r}），重試")
    any_ok = False
    for c in todo:
        try:
            c.target = translator.translate(c.source, ctx[-4:], lang)
            c.skip = not c.target
            ctx.append((c.source, c.target))
            any_ok = True
        except Exception as e:  # noqa: BLE001
            print(f"[subs] 跳過一句（{e!r}）：{c.source[:30]}")
    return any_ok


def translate_video(url_or_id: str, translator: Translator, model_name: str,
                    on_progress: Callable[[int, int, list[Cue]], None] | None = None,
                    use_cache: bool = True,
                    position: Callable[[], float | None] | None = None, batch_size: int = 12) -> list[Cue]:
    """on_progress(已翻好句數, 總句數, 這次的字幕)。翻到一半的進度每批都存進快取，
    重新整理或換影片回來時接著翻（11-26 使用者要求）。"""
    vid = video_id_of(url_or_id)
    data = _read_cache(vid, model_name) if use_cache else None
    if data is not None:
        cues = [Cue(**c) for c in data["cues"]]
        track, lang = data.get("track", ""), data.get("lang", "ja")
        if lang != "zh":
            from ..translate.fillers import strip_zh_fillers

            for c in cues:   # 舊快取的譯文也套用最新的標點修正（例：「吧。。」→「吧。」，I23）
                if c.target:
                    c.target = strip_zh_fillers(c.target) or c.target
            cleaned = strip_sound_tags(cues)   # 舊快取裡還有 [音楽] 的句子：拿掉標記、重翻那幾句
            if len(cleaned) != len(cues) or any(a is not b for a, b in zip(cleaned, cues)):
                cues = cleaned
                data["complete"] = False
        done = sum(1 for c in cues if c.done)
        if on_progress:
            on_progress(done, len(cues), [c for c in cues if c.target])
        if data.get("complete", True) and done == len(cues):
            return cues
        print(f"[subs] {vid}：接著翻（已翻 {done}/{len(cues)} 句）")
    else:
        cues, track, _, lang = fetch_subtitles(vid)
        print(f"[subs] {vid}：使用字幕軌 {track}，共 {len(cues)} 句")
    done = sum(1 for c in cues if c.done)
    try:
        for _start, _end, chunk in translate_cues(cues, translator, batch_size, lang=lang, position=position):
            done = sum(1 for c in cues if c.done)
            save_cache(vid, model_name, cues, track, lang, complete=False)
            if on_progress:
                on_progress(done, len(cues), chunk)
    except BaseException:
        if any(c.target for c in cues):
            save_cache(vid, model_name, cues, track, lang, complete=False)
        raise
    save_cache(vid, model_name, cues, track, lang, complete=all(c.done for c in cues))
    return cues
