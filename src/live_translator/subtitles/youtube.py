"""路線 A：用 yt-dlp 取得 YouTube 日文字幕，批次翻譯並快取。"""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Callable, Iterator

from ..config import ROOT
from ..translate.base import Translator
from . import limits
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


# 唸抖內名單時，YouTube 自動字幕常把「ダイヤモンド」寫成「大門、大物、大ヤモンド、ダヤモ…」（12-25 E233，一支影片 163 句），
# 譯成「謝謝大門」。只在「〇〇さん」後面、緊接「ありがとう」時才換
_DIAMOND = re.compile(r"(?<=さん)(?:大(?:門ド?|物|問|ヤモンド|モンド|ヤ|ド)?|ダ(?:イ?ヤモ(?:ンド)?|モ(?:ンド)?|ヤ|門|ン)|台ド)(?=ありがとう)")


def fix_auto_words(cues: list[Cue]) -> list[Cue]:
    for c in cues:
        c.source = _DIAMOND.sub("ダイヤモンド", c.source)
    return cues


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
        if lang == "ja":
            cues = fix_auto_words(cues)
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


def _other_model_cache(video_id: str, model: str) -> dict | None:
    """換過翻譯模型（例：省顯示卡模式）時，沿用另一個模型抓過的原文，不用再向 YouTube 抓一次。譯文要重翻。"""
    mine = _cache_path(video_id, model)
    for p in sorted(CACHE_DIR.glob(f"{video_id}.*.json"), key=lambda q: q.stat().st_mtime, reverse=True):
        if p == mine:
            continue
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
            if data["cues"] and data.get("track"):
                zh = data.get("lang") == "zh"
                cues = [Cue(c["start"], c["end"], c["source"], c.get("target", "") if zh else "") for c in data["cues"]]
                return {"cues": cues, "track": data["track"], "lang": data.get("lang", "ja")}
        except (OSError, ValueError, KeyError, TypeError):
            continue
    return None


def _fetch_limited(video_id: str, check: Callable[[], None] | None) -> tuple[list[Cue], str, bool, str]:
    """抓字幕，但控制次數（limits.py）：抓太多次會被 YouTube 當成機器人擋掉（12-24）。"""
    lim = limits.shared()
    kind = lim.remembered(video_id)
    if kind:
        raise (IsLive if kind == "live" else NoSubtitles)(video_id)
    lim.before_fetch(check)
    try:
        out = fetch_subtitles(video_id)
    except (IsLive, NoSubtitles) as e:
        lim.remember(video_id, "live" if isinstance(e, IsLive) else "no_subs")
        raise
    except Exception as e:
        if limits.is_block_error(e):
            lim.blocked()
            lim.check_blocked()
        raise
    lim.ok()
    return out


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


_LOOP = re.compile(r"(.{4,}?)\1{3,}")
_LOOP_SRC = re.compile(r"(.{2,}?)[、。！？!?\s]*\1")   # 原文本來就在重複（「やだやだ」「開けたい。開けたい。」），譯文跟著重複是正常的


def looks_broken(target: str, source: str) -> bool:
    """譯文陷入重複、長得離譜或吐出提示詞（E233：影片字幕曾有一句譯文重複到 572 字，塞滿畫面）。"""
    from ..translate.quality import problems

    m = _LOOP.search(target or "")   # 「哈哈哈哈…」只有一種字，是笑聲不是壞掉
    return "leak" in problems(target, source) or bool(m and len(set(m[1])) > 1 and not _LOOP_SRC.search(source or ""))


def _repair(translator: Translator, source: str, target: str, ctx: list[tuple[str, str]], lang: str) -> str:
    """和即時字幕一樣檢查每一句（E233）：吐出提示詞、抄前文、重複、殘留假名就不帶前文單獨重翻。
    還是壞掉：重複、太長的顯示「（翻譯失敗）」，不讓它留在畫面上、也不讓它變成後面句子的前文；殘留假名（多半是人名）照用。"""
    from ..translate.quality import problems

    keep = [v for k, v in (getattr(translator, "glossary", None) or {}).items() if k and v and k in source]
    if not problems(target, source, ctx, keep) and not looks_broken(target, source):
        return target
    try:
        alt = translator.translate(source, [], lang)
    except Exception:  # noqa: BLE001  重翻失敗就看原本的能不能用
        alt = ""
    if alt and not looks_broken(alt, source) and (not problems(alt, source, [], keep) or looks_broken(target, source)
                                                  or len(problems(alt, source, [], keep)) < len(problems(target, source, ctx, keep))):
        return alt
    return "（翻譯失敗）" if looks_broken(target, source) else target


def _translate_chunk(translator: Translator, todo: list[Cue], ctx: list[tuple[str, str]], lang: str) -> bool:
    """回傳這批是否至少有翻出東西。"""
    if not todo:
        return True
    for _attempt in range(2):
        try:
            targets = translator.translate_batch([c.source for c in todo], ctx, lang)
            seen = list(ctx)
            for c, t in zip(todo, targets):
                c.target = _repair(translator, c.source, t, seen[-4:], lang) if t else t
                c.skip = not c.target   # 翻出來是空的（標點、語助詞）也算翻好了
                seen.append((c.source, c.target))
            return True
        except Exception as e:  # noqa: BLE001  模型偶爾回 500：重試一次，再逐句
            print(f"[subs] 一批翻譯失敗（{e!r}），重試")
    any_ok = False
    for c in todo:
        try:
            t = translator.translate(c.source, ctx[-4:], lang)
            c.target = _repair(translator, c.source, t, ctx[-4:], lang) if t else t
            c.skip = not c.target
            ctx.append((c.source, c.target))
            any_ok = True
        except Exception as e:  # noqa: BLE001
            print(f"[subs] 跳過一句（{e!r}）：{c.source[:30]}")
    return any_ok


def translate_video(url_or_id: str, translator: Translator, model_name: str,
                    on_progress: Callable[[int, int, list[Cue]], None] | None = None,
                    use_cache: bool = True,
                    position: Callable[[], float | None] | None = None, batch_size: int = 12,
                    check: Callable[[], None] | None = None) -> list[Cue]:
    """on_progress(已翻好句數, 總句數, 這次的字幕)。翻到一半的進度每批都存進快取，
    重新整理或換影片回來時接著翻（11-26 使用者要求）。
    check：等著向 YouTube 抓字幕時會一直呼叫，影片已經換掉就丟例外。"""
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
            for c in cues:   # 舊快取裡重複到停不下來的譯文：清掉重翻（E233）
                if c.target and c.target != "（翻譯失敗）" and looks_broken(c.target, c.source):
                    c.target, data["complete"] = "", False
        done = sum(1 for c in cues if c.done)
        if on_progress:
            on_progress(done, len(cues), [c for c in cues if c.target])
        if data.get("complete", True) and done == len(cues):
            return cues
        print(f"[subs] {vid}：接著翻（已翻 {done}/{len(cues)} 句）")
    else:
        other = _other_model_cache(vid, model_name) if use_cache else None
        if other:
            cues, track, lang = other["cues"], other["track"], other["lang"]
            print(f"[subs] {vid}：沿用之前抓過的字幕軌 {track}，共 {len(cues)} 句")
        else:
            cues, track, _, lang = _fetch_limited(vid, check)
            print(f"[subs] {vid}：使用字幕軌 {track}，共 {len(cues)} 句")
        if cues:   # 還沒翻就先存原文：翻譯模型出錯或中途換影片，下次不用重抓
            save_cache(vid, model_name, cues, track, lang, complete=False)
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
