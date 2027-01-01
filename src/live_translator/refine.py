"""直播後精聽：用錄音離線重新辨識（30 秒視窗、前後文完整、最仔細的設定），產出比即時字幕更準的雙語字幕，
並和當場的即時字幕比對，列出不一樣的句子（自動校準的素材）。

  run.bat refine logs\\live-20261123-180716.pcm
  run.bat refine 音檔.m4a --no-translate

輸出（和輸入同一個資料夾、同檔名）：
  *.refined.srt          精聽版雙語字幕
  *.refined.md           和即時字幕（同名 .srt）的比對報告
"""
from __future__ import annotations

import re
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .asr.filters import clean_text, is_hallucination
from .config import apply_corrections, load_config, load_corrections, load_glossary
from .events import SubtitleEvent, speaker_tag
from .segmenter import split_sentences
from .subtitles.formats import _ts


@dataclass
class Line:
    start: float
    end: float
    source: str
    target: str = ""
    speaker: int = 0   # 第幾個說話者（寫法同 SubtitleEvent.speaker）；0＝不知道或只有一個人


def transcribe_file(audio: np.ndarray, cfg, engine=None, progress=None, live: list[Line] | None = None,
                    titles: list[tuple[float, str]] | None = None, separator=None) -> list[Line]:
    """離線辨識整段音訊，回傳依句號切好的句子。live＝同一場的即時字幕（refine.fill_from_live 用來補漏聽）。
    titles＝錄音旁 .meta.json 的（秒數, 分頁標題），refine.song_whole: auto 用來判斷是不是歌回。
    separator＝去伴奏工具（separate.Separator）；沒給就看 refine.song_separate 要不要自己載入。"""
    from .asr.streamer import WhisperEngine

    rcfg = dict(cfg.get("refine") or {})
    acfg = dict(cfg.asr)
    if engine is None:
        engine = WhisperEngine(acfg)
    lang = rcfg.get("language") or (acfg.get("language") if acfg.get("language") not in (None, "auto") else "ja")
    cond = bool(rcfg.get("condition_on_previous_text", True))
    lines = _transcribe(audio, engine, rcfg, lang, cond, progress)
    if cond and rcfg.get("retry_stuck", True):
        lines = _retry_stuck(audio, engine, rcfg, lang, lines)
    if live and rcfg.get("fill_from_live", True):
        lines = _fill_live_gaps(audio, engine, rcfg, lang, lines, live)
    if rcfg.get("fill_loud", False):
        lines = _fill_loud_gaps(audio, engine, rcfg, lang, lines)
    if rcfg.get("collapse_repeats", True):
        lines = collapse_repeats(lines)
    mode = str(rcfg.get("song_whole", "off"))
    if mode in ("auto", "on", "True"):
        lines = _relisten_songs(audio, engine, rcfg, lang, lines, None if mode != "auto" else titles or [],
                                separator)
    return lines


def song_spans(audio: np.ndarray, lead: float = 8.0, tail: float = 5.0, join: float = 15.0,
               shortest: float = 40.0) -> list[tuple[float, float]]:
    """在唱歌的時段（秒）。偵測和即時模式相同（asr/song.py），看的是「最近 10 秒」，
    所以開始往前推 lead 秒、結束往前收 tail 秒；間隔不到 join 秒的合併，不到 shortest 秒的不算一首歌。"""
    from .asr.song import SongDetector

    step, det, start = 512, SongDetector(), None
    spans: list[list[float]] = []

    def add(a: float, b: float) -> None:
        if spans and a - spans[-1][1] < join:
            spans[-1][1] = max(spans[-1][1], b)
        else:
            spans.append([a, b])

    for i in range(0, audio.size - step + 1, step):
        on, t = det.feed(audio[i:i + step], step / 16000), (i + step) / 16000
        if on and start is None:
            start = max(0.0, t - lead)
        elif not on and start is not None:
            add(start, max(start, t - tail))
            start = None
    if start is not None:
        add(start, audio.size / 16000)
    return [(a, b) for a, b in spans if b - a >= shortest]


def _relisten_songs(audio: np.ndarray, engine, rcfg: dict, lang: str, lines: list[Line],
                    titles: list[tuple[float, str]] | None, separator=None) -> list[Line]:
    """歌曲時段整段重聽：不用 VAD、不沿用前文、先調大聲（E244）。VAD 常把輕柔的歌聲整首判成沒人說話，
    精聽整首漏掉。聊天時段的句子完全不動。titles=None：不看標題。"""
    from .asr.song import is_song_title, looks_babble

    if titles is not None and not any(is_song_title(t) for _, t in titles):
        return lines
    dbfs = float(rcfg.get("song_dbfs", -22))
    budget = float(rcfg.get("song_separate_max_min", 30)) * 60   # 去伴奏很慢，整場最多處理幾秒
    for a, b in song_spans(audio):
        if titles is not None:
            from .overlay.records import title_at

            if not is_song_title(title_at(titles, (a + b) / 2) or ""):
                continue
        seg = _louder(audio[int(a * 16000):int(b * 16000)], dbfs)
        new: list[Line] = []
        for ln in _transcribe(seg, engine, rcfg, lang, False, offset=a, vad=False, min_logprob=-0.8):
            if a <= (ln.start + ln.end) / 2 <= b and not looks_babble(ln.source, [n.source for n in new[-3:]]):
                new.append(ln)
        if separator is None and rcfg.get("song_separate", False):
            separator = _load_separator(rcfg)
        if separator:
            new, used = _fill_song_gaps(audio, engine, rcfg, lang, new, a, b, separator, dbfs, budget)
            budget -= used
        old = [ln for ln in lines if a <= (ln.start + ln.end) / 2 <= b]
        # 重聽反而少很多字，或平均每秒不到 0.8 個字：聽不懂的歌（搖滾實測每秒約 0.4 字，而且一半是亂編；
        # 聽得懂的歌約 1.3 字以上），保留原本的
        n_new = sum(_norm_len(n.source) for n in new)
        if n_new < 0.8 * (b - a) or n_new < 0.7 * sum(_norm_len(o.source) for o in old):
            continue
        drop = {id(o) for o in old}
        lines = sorted([ln for ln in lines if id(ln) not in drop] + new, key=lambda ln: ln.start)
    return lines


def _louder(x: np.ndarray, dbfs: float) -> np.ndarray:
    rms = float(np.sqrt(np.mean(x * x))) if x.size else 0.0
    return (x * min(8.0, 10 ** (dbfs / 20) / max(1e-4, rms))).astype(np.float32)


def _load_separator(rcfg: dict):
    """去伴奏模型沒下載或載入失敗就不用（回傳 False，這一場不再試），精聽照常。"""
    from .separate import Separator, model_path

    if not model_path().exists():
        print(f"[refine] 找不到去伴奏模型 {model_path()}，歌曲照原本的方式聽")
        return False
    try:
        return Separator(threads=int(rcfg.get("song_separate_threads", 4)))
    except Exception as e:  # noqa: BLE001
        print(f"[refine] 去伴奏模型載入失敗：{e!r}")
        return False


# 唱歌的空白處偶爾只吐這些（平常聊天真的會講，所以只在這裡擋；E256 搖滾錄音 5 句都是編的）
_SONG_OUTRO = re.compile(r"(?:お疲れ(?:様|さま)(?:でした|です)|この動画.*|.*字幕.*作成.*|ご了承ください|また次の動画で.*)[。！!\s]*")


def _fill_song_gaps(audio: np.ndarray, engine, rcfg: dict, lang: str, new: list[Line], a: float, b: float,
                    separator, dbfs: float, budget: float) -> tuple[list[Line], float]:
    """歌裡空了 song_separate_gap_s 秒以上、一個字都沒聽到的地方：去掉伴奏再聽一次補上（E256）。
    伴奏大聲時 Whisper 整個 30 秒只會吐片尾客套話，被幻覺規則丟掉就整段漏掉。回傳（句子, 處理了幾秒）。"""
    from .asr.song import looks_babble

    need = float(rcfg.get("song_separate_gap_s", 12))

    def gaps(lines: list[Line], lo: float, hi: float) -> list[tuple[float, float]]:
        out, prev = [], lo
        for ln in sorted(lines, key=lambda x: x.start) + [Line(hi, hi, "")]:
            if ln.start - prev >= need:
                out.append((prev, min(ln.start, hi)))
            prev = max(prev, ln.end)
        return out

    added: list[Line] = []
    used = 0.0
    for g0, g1 in gaps(new, a, b):
        a0, b0 = max(a, g0 - 1), min(b, g1 + 1)
        if used + b0 - a0 > budget:
            continue
        used += b0 - a0
        voice = separator.vocals(audio[int(a0 * 16000):int(b0 * 16000)])
        got: list[Line] = []
        # Whisper 一次看 30 秒，起點差一點就可能整個窗口又漏掉：還空著的地方換個起點再聽一次（聲音已經分離好，很快）
        for _ in range(2):
            for x0, x1 in gaps(got, g0, g1):
                c0, c1 = max(a0, x0 - 1), min(b0, x1 + 1)
                seg = _louder(voice[int((c0 - a0) * 16000):int((c1 - a0) * 16000)], dbfs)
                fresh: list[Line] = []
                for ln in _transcribe(seg, engine, rcfg, lang, False, offset=c0, vad=False, min_logprob=-0.8):
                    if (x0 <= (ln.start + ln.end) / 2 <= x1 and not _SONG_OUTRO.fullmatch(ln.source)
                            and not looks_babble(ln.source, [n.source for n in fresh[-3:]])):
                        fresh.append(ln)
                got += fresh
        added += got
    return sorted(new + added, key=lambda x: x.start), used


def _norm_len(text: str) -> int:
    return len(_NORM.sub("", text))


def live_gaps(lines: list[Line], live: list[Line], min_chars: int = 4, cover: float = 0.3,
              pad: float = 0.5, join: float = 1.0) -> list[tuple[float, float]]:
    """即時字幕有內容、精聽同一段幾乎沒有字的時段（相鄰的合併）。
    精聽沿用前文時偶爾整句跳過（閒聊最明顯，E60），即時模式每句分開聽反而有聽到。"""
    content = [ln for ln, f in zip(lines, _filler(lines)) if not f]
    spans: list[list[float]] = []
    for lv in live:
        n = _norm_len(lv.source)
        if n < min_chars:
            continue
        a, b = lv.start - pad, lv.end + pad
        got = sum(_norm_len(r.source) for r in content if r.start < b and r.end > a)
        if got >= cover * n:
            continue
        if spans and lv.start - spans[-1][1] < join:
            spans[-1][1] = max(spans[-1][1], lv.end)
        else:
            spans.append([lv.start, lv.end])
    return [(a, b) for a, b in spans]


def _fill_live_gaps(audio: np.ndarray, engine, rcfg: dict, lang: str, lines: list[Line],
                    live: list[Line]) -> list[Line]:
    """即時有、精聽沒有的時段：那一小段不沿用前文重聽；重聽結果要和即時字幕有幾分像（避免把音樂聽成話）才補進去。"""
    from difflib import SequenceMatcher

    total = audio.size / 16000
    agree = float(rcfg.get("fill_min_agree", 0.3))
    margin = float(rcfg.get("fill_margin_s", 1.0))
    skip_shout = bool(rcfg.get("fill_skip_shouts", True))
    added: list[Line] = []
    for a, b in live_gaps(lines, live, int(rcfg.get("fill_min_chars", 4))):
        a0, b0 = max(0.0, a - margin), min(total, b + margin)
        new = _transcribe(audio[int(a0 * 16000):int(b0 * 16000)], engine, rcfg, lang, False, offset=a0)
        new = [n for n, f in zip(new, _filler(new)) if not f and not (skip_shout and _shout(n.source))
               and not any(r.start <= (n.start + n.end) / 2 <= r.end for r in lines)]
        if not new:
            continue
        got = _NORM.sub("", "".join(n.source for n in new))
        ref = _NORM.sub("", "".join(lv.source for lv in live if lv.start < b and lv.end > a))
        if SequenceMatcher(None, got, ref).ratio() >= agree:
            added.extend(new)
    return sorted(lines + added, key=lambda ln: ln.start) if added else lines


def loud_gaps(audio: np.ndarray, lines: list[Line], rms: float = 0.05, shortest: float = 2.0,
              quiet: float = 0.3, pad: float = 0.3) -> list[tuple[float, float]]:
    """持續大聲（中間安靜不超過 quiet 秒）shortest 秒以上、精聽卻一個字都沒有的時段。
    激動大喊、尖叫時人聲偵測會整段判成沒人說話（I28），那段聲音根本沒交給 Whisper。"""
    hop = 1600
    n = audio.size // hop
    if not n:
        return []
    loud = np.sqrt(np.mean(audio[: n * hop].reshape(n, hop) ** 2, axis=1)) >= rms
    for ln in lines:
        loud[max(0, int((ln.start - pad) * 10)):max(0, int(np.ceil((ln.end + pad) * 10)))] = False
    out: list[list[int]] = []
    for i in np.flatnonzero(loud):
        if out and i - out[-1][1] <= quiet * 10:
            out[-1][1] = int(i) + 1
        else:
            out.append([int(i), int(i) + 1])
    return [(a / 10, b / 10) for a, b in out if b - a >= shortest * 10]


def _fill_loud_gaps(audio: np.ndarray, engine, rcfg: dict, lang: str, lines: list[Line]) -> list[Line]:
    """大聲但沒有字的時段：不先判斷有沒有人聲，直接聽一次補上。沒把握的、叫聲、重複的字不補。"""
    from .asr.song import looks_babble

    added: list[Line] = []
    for a, b in loud_gaps(audio, lines, float(rcfg.get("fill_loud_rms", 0.05)), float(rcfg.get("fill_loud_s", 2.0))):
        a0, b0 = max(0.0, a - 0.5), min(audio.size / 16000, b + 0.5)
        for ln in _transcribe(audio[int(a0 * 16000):int(b0 * 16000)], engine, rcfg, lang, False, offset=a0,
                              vad=False, min_logprob=float(rcfg.get("fill_loud_logprob", -0.8))):
            if (a <= (ln.start + ln.end) / 2 <= b and not _shout(ln.source) and not _SONG_OUTRO.fullmatch(ln.source)
                    and not looks_babble(ln.source, [n.source for n in added[-3:]])):
                added.append(ln)
    return sorted(lines + added, key=lambda ln: ln.start) if added else lines


def _shout(text: str) -> bool:
    """叫聲、狀聲詞（わー、ウォーウォー、イテテテテ）：字太少或幾乎同一個字重複。人工字幕通常不寫，補進去只會多字。"""
    t = _NORM.sub("", text).replace("ー", "")
    return len(t) < 3 or len(set(t)) / len(t) <= 0.5


def collapse_repeats(lines: list[Line], min_run: int = 4, min_chars: int = 6) -> list[Line]:
    """同一句（6 字以上）連續出現 4 次以上只留第一句：Whisper 偶爾把同一句吐十幾次
    （實例：11-29 直播「寝て起きたら直ってるかな?」每秒一次、連續 14 次，即時字幕那段什麼都沒有）。
    短句不動，避免把真的連喊的口號（「がんばれ！」）合掉；連續 3 次不動（同一場真的說了 3 次「大丈夫ですか?」）。"""
    key = [re.sub(r"[\s、。！？!?…ー〜~]", "", ln.source) for ln in lines]
    out: list[Line] = []
    i = 0
    while i < len(lines):
        j = i
        while j + 1 < len(lines) and key[j + 1] == key[i]:
            j += 1
        if j - i + 1 >= min_run and len(key[i]) >= min_chars:
            out.append(lines[i])
        else:
            out.extend(lines[i:j + 1])
        i = j + 1
    return out


def _transcribe(audio: np.ndarray, engine, rcfg: dict, lang: str, cond: bool, progress=None,
                offset: float = 0.0, vad: bool = True, min_logprob: float | None = None) -> list[Line]:
    # 實測（tuning/experiments.md E50）：整段離線辨識時，提示詞與範例句都會引發幻聽迴圈（CER 51～361%），預設關閉
    hotwords = engine.hotwords.get(lang) if rcfg.get("hotwords", False) else None
    seed = rcfg.get("seed", 1234)
    if seed is not None:
        # 聽不清楚時 Whisper 會改用溫度 0.2／0.4 抽樣重猜，沒固定種子的話同一段每次結果都不同（E114 發現），量測也不準
        import ctranslate2

        ctranslate2.set_random_seed(int(seed))
    segments, info = engine.model.transcribe(
        audio,
        language=lang,
        beam_size=int(rcfg.get("beam_size", 5)),
        temperature=[0.0, 0.2, 0.4],
        condition_on_previous_text=cond,
        initial_prompt=rcfg.get("initial_prompt") or None,
        hotwords=hotwords or None,
        vad_filter=vad,
        vad_parameters={"min_silence_duration_ms": int(rcfg.get("vad_min_silence_ms", 500)),
                        "threshold": float(rcfg.get("vad_threshold", 0.5)),
                        "speech_pad_ms": int(rcfg.get("vad_speech_pad_ms", 400))},
        compression_ratio_threshold=2.4,
        log_prob_threshold=-1.0,
        no_speech_threshold=0.6,
        # 字級時間會改變解碼結果，實測 CER 4.5%→5.0%（E52），預設關閉；改用下方的長度上限修正時間
        word_timestamps=bool(rcfg.get("word_timestamps", False)),
        hallucination_silence_threshold=rcfg.get("hallucination_silence_threshold")
        if rcfg.get("word_timestamps", False) else None,
    )
    lines: list[Line] = []
    total = audio.size / 16000
    for s in segments:
        if min_logprob is not None and s.avg_logprob < min_logprob:
            continue
        if progress:
            progress(min(s.end, total), total)   # Whisper 的時間戳偶爾超過錄音長度，進度不要超過 100%
        words = list(s.words or [])
        if not words:
            text = clean_text(s.text)
            if not text or is_hallucination(text):
                continue
            # 片段的開始時間準，但結尾常把後面的靜音也算進去（例：一句話跨 60 秒）。
            # 用「每字約 0.2 秒＋1 秒」當上限，再依字數分給各句。
            parts = split_sentences(text, lang) or [text]
            n = sum(len(p) for p in parts) or 1
            dur = min(s.end - s.start, n * 0.2 + 1.0 * len(parts))
            t = s.start
            for p in parts:
                e = t + dur * len(p) / n
                lines.append(Line(t + offset, e + offset, p))
                t = e
            continue
        # 依字的時間組句：遇到「。！？」就斷句
        cur, start = "", None
        for w in words:
            if start is None:
                start = w.start
            cur += w.word
            if w.word.strip()[-1:] in "。！？!?":
                text = clean_text(cur)
                if text and not is_hallucination(text):
                    lines.append(Line(start + offset, w.end + offset, text))
                cur, start = "", None
        if cur.strip():
            text = clean_text(cur)
            if text and not is_hallucination(text):
                lines.append(Line(start + offset, words[-1].end + offset, text))
    return lines


def _filler(lines: list[Line]) -> list[bool]:
    """不算內容的句子：同一句短句（4 字以內）出現 3 次以上（實例：每 30 秒只輸出「んんん」），
    或同一句連續重複 3 次以上（實例：「なんかね外側もあるし」每秒一次、連續 1 分鐘）。"""
    key = [re.sub(r"[\s、。！？!?…ー〜~]", "", ln.source) for ln in lines]
    out = [not k or (len(k) <= 4 and key.count(k) >= 3) for k in key]
    i = 0
    while i < len(key):
        j = i
        while j + 1 < len(key) and key[j + 1] == key[i]:
            j += 1
        if j - i + 1 >= 3:
            for k in range(i, j + 1):
                out[k] = True
        i = j + 1
    return out


def stuck_spans(lines: list[Line], total: float, min_gap: float = 20.0) -> list[tuple[float, float]]:
    """精聽可能卡住的時段：兩句「有內容的句子」之間空了 min_gap 秒以上（沿用前文時，Whisper 偶爾會卡在
    同一句上，後面整段都漏掉）。"""
    content = [ln for ln, f in zip(lines, _filler(lines)) if not f]
    spans, prev = [], 0.0
    for ln in content + [Line(total, total, "")]:
        if ln.start - prev >= min_gap:
            spans.append((prev, ln.start))
        prev = max(prev, ln.end)
    return spans


def _retry_stuck(audio: np.ndarray, engine, rcfg: dict, lang: str, lines: list[Line]) -> list[Line]:
    """卡住的時段改成「不沿用前文」重聽；重聽的字明顯比原本有內容的字多才替換。"""
    total = audio.size / 16000
    for a, b in stuck_spans(lines, total, float(rcfg.get("stuck_gap", 20.0))):
        seg = audio[int(a * 16000):int(b * 16000)]
        new = _transcribe(seg, engine, rcfg, lang, False, offset=a)
        old = [ln for ln in lines if a <= (ln.start + ln.end) / 2 < b]
        n_new = sum(len(ln.source) for ln, f in zip(new, _filler(new)) if not f)
        n_old = sum(len(ln.source) for ln, f in zip(old, _filler(old)) if not f)
        if n_new >= 2 * n_old + 10:
            drop = {id(ln) for ln in old}
            lines = sorted([ln for ln in lines if id(ln) not in drop] + new, key=lambda ln: ln.start)
    return lines


def translate_lines(lines: list[Line], translator, cfg, titles: list[tuple[float, str]] | None = None) -> None:
    """titles：錄音旁 .meta.json 的（秒數, 分頁標題）。和即時模式一樣把當時的直播標題給翻譯當背景（E95）。"""
    from .translate.worker import TranslationWorker

    w = TranslationWorker(translator, lambda e: None, int(cfg.translate.get("context_sentences", 4)))
    # 精聽不趕時間：可以把下一句原文一起給翻譯（「着くじゃん」這類要看後面才懂的句子）。
    # 即時模式試過（E97）翻譯量多 7 成才不採用，精聽沒有這個顧慮
    look = float((cfg.get("refine") or {}).get("translate_lookahead_s", 3) or 0)
    topic = None
    for i, ln in enumerate(lines):
        if titles:
            from .overlay.records import title_at

            t = title_at(titles, ln.start)
            if t != topic:
                translator.set_topic(t)
                topic = t
        ctx_before = list(w.context)
        res = w._translate([SubtitleEvent(i, "final", ln.source, start=ln.start, end=ln.end, lang="ja")])
        ln.target = res[0].target if res and res[0].state == "translated" else ""
        if look and ln.target and i + 1 < len(lines) and lines[i + 1].start - ln.end <= look:
            new = _translate_with_next(translator, ln.source, lines[i + 1].source, ctx_before)
            if new:
                ln.target = new
                if w.context and w.context[-1][1] == res[0].target:
                    w.context[-1] = (w.context[-1][0], new)


def _translate_with_next(translator, src: str, nxt: str, context) -> str:
    """把這句和下一句一起翻，取第一行；譯文有問題（殘留假名、吐出提示詞…）就回傳空字串（沿用原本的）。"""
    from .translate.fillers import strip_ja_fillers
    from .translate.quality import problems

    mt, nmt = strip_ja_fillers(src), strip_ja_fillers(nxt)
    if not mt or not nmt:
        return ""
    try:
        new = translator.translate_batch([mt, nmt], context, "ja")[0]
    except Exception:
        return ""
    keep = [v for g, v in (getattr(translator, "glossary", None) or {}).items() if g and v and g in mt]
    return "" if not new or problems(new, mt, context, keep) else new


def write_srt(lines: list[Line], path: Path) -> None:
    blocks = []
    for i, ln in enumerate(lines, 1):
        text = speaker_tag(ln.speaker) + (f"{ln.target}\n{ln.source}" if ln.target else ln.source)
        blocks.append(f"{i}\n{_ts(ln.start)} --> {_ts(ln.end)}\n{text}\n")
    path.write_text("\n".join(blocks), encoding="utf-8")


_SPEAKER = re.compile("^說話者([1-8](?:、[1-8])?)：")
_SRT_TIME = re.compile(r"(\d+):(\d+):(\d+),(\d+)\s*-->\s*(\d+):(\d+):(\d+),(\d+)")


def read_live_srt(path: Path) -> list[Line]:
    """讀即時字幕紀錄（第三行起：譯文、原文）。"""
    out = []
    for block in re.split(r"\n\s*\n", path.read_text(encoding="utf-8")):
        rows = [r for r in block.strip().splitlines() if r.strip()]
        if len(rows) < 3:
            continue
        m = _SRT_TIME.search(rows[1])
        if not m:
            continue
        g = [int(x) for x in m.groups()]
        start = g[0] * 3600 + g[1] * 60 + g[2] + g[3] / 1000
        end = g[4] * 3600 + g[5] * 60 + g[6] + g[7] / 1000
        target, source = (rows[2], rows[3]) if len(rows) >= 4 else ("", rows[2])
        who = _SPEAKER.match(target or source)
        if who and target:
            target = target[who.end():]
        elif who:
            source = source[who.end():]
        out.append(Line(start, end, source, target, int(who.group(1).replace("、", "")) if who else 0))
    return out


_NORM = re.compile(r"[\s、。！？!?,.・「」…ー〜]")


def word_diffs(live_text: str, refined_text: str, min_len: int = 2) -> list[tuple[str, str]]:
    """逐字比對，回傳「即時寫法 → 精聽寫法」不一樣的片段（忽略標點、長音、1 個字的小差異）。"""
    import difflib

    a, b = _NORM.sub("", live_text), _NORM.sub("", refined_text)
    out = []
    for op, i1, i2, j1, j2 in difflib.SequenceMatcher(None, a, b, autojunk=False).get_opcodes():
        if op == "equal":
            continue
        x, y = a[i1:i2], b[j1:j2]
        if max(len(x), len(y)) < min_len:
            continue
        # 前後各補 2 個字，看得出是哪個詞
        out.append((a[max(0, i1 - 2):i2 + 2], b[max(0, j1 - 2):j2 + 2]))
    return out


def _flatten(lines: list[Line]) -> tuple[str, list[int]]:
    """全部句子接成一串（去標點），並記下每個字屬於第幾句。"""
    chars, owner = [], []
    for i, ln in enumerate(lines):
        for ch in ln.source:
            if not _NORM.match(ch):
                chars.append(ch)
                owner.append(i)
    return "".join(chars), owner


def compare(live: list[Line], refined: list[Line], max_len: int = 12) -> list[tuple[Line, str, str, list[Line]]]:
    """整份逐字對齊（不受兩邊斷句不同影響），只回傳「同一個位置聽成不同字」的片段。
    太長的差異（多半是某一邊漏聽或多聽一整段）不列，避免雜訊。"""
    import difflib

    a, a_owner = _flatten(live)
    b, b_owner = _flatten(refined)
    out = []
    for op, i1, i2, j1, j2 in difflib.SequenceMatcher(None, a, b, autojunk=False).get_opcodes():
        if op != "replace":
            continue
        if not (2 <= max(i2 - i1, j2 - j1) <= max_len):
            continue
        r = refined[b_owner[j1]]
        mine = sorted({a_owner[k] for k in range(i1, i2)})
        out.append((r, a[max(0, i1 - 3):i2 + 3], b[max(0, j1 - 3):j2 + 3], [live[k] for k in mine]))
    return out


def write_report(path: Path, src: Path, refined: list[Line], live: list[Line] | None, secs: float) -> None:
    lines = [f"# 直播後精聽報告：{src.name}", "",
             f"- 精聽句數：{len(refined)}；處理時間：{secs / 60:.1f} 分鐘"]
    if live is None:
        lines.append("- 找不到同名的即時字幕紀錄（.srt），只輸出精聽字幕。")
    else:
        diffs = compare(live, refined)
        lines += [f"- 即時字幕句數：{len(live)}；聽成不同字的地方：{len(diffs)}", "",
                  "兩邊在同一個位置聽成不同的字。精聽不一定對（例如曾把整理券聽成生理券），",
                  "這是「可能聽錯」的候選，要累積多場、重複出現才適合加進修正清單。", "",
                  "| 時間 | 即時 | 精聽 | 精聽整句 | 精聽譯文 | 即時譯文 |", "|---|---|---|---|---|---|"]
        for r, x, y, mine in diffs:
            lines.append(f"| {_ts(r.start)[:8]} | {x} | {y} | {r.source} | {r.target} | "
                         f"{' '.join(m.target for m in mine)} |".replace("\n", " "))
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def label_speakers(audio: np.ndarray, lines: list[Line], cfg) -> None:
    """標出每句是第幾個人說的（只有一個人就不標）。要先在字幕視窗的選單開過「分辨說話者」（那時才下載模型）。"""
    from .asr.speakers import label_lines, model_path

    if not lines or not (cfg.get("speakers") or {}).get("refine", True) or not model_path().exists():
        return
    try:
        nums = label_lines(audio, [(ln.start, ln.end) for ln in lines], model_path())
    except Exception as e:  # noqa: BLE001  分辨失敗就不標，字幕照常輸出
        print(f"[refine] 分辨說話者失敗：{e!r}")
        return
    for ln, n in zip(lines, nums):
        ln.speaker = n
    print(f"[refine] 說話者：{len(set(''.join(str(n) for n in nums)) - {'0'}) or 1} 人")


def run_refine(src: str, config_path: str | None = None, translate: bool = True) -> Path:
    from .asr.streamer import WhisperEngine
    from .audio.file_source import load_audio

    cfg = load_config(config_path)
    gpath, auto = cfg.translate.get("glossary"), cfg.translate.get("auto_glossary")
    glossary, corrections = load_glossary(gpath, auto), load_corrections(gpath, auto)
    path = Path(src)
    t0 = time.perf_counter()
    audio = load_audio(str(path))
    print(f"[refine] {path.name}：{audio.size / 16000 / 60:.1f} 分鐘")
    engine = WhisperEngine(dict(cfg.asr))
    engine.add_hotwords("ja", [k for k in glossary if any(ord(c) > 0x3000 for c in k)])

    def progress(done, total):
        print(f"\r[refine] 辨識 {done / total * 100:5.1f}%", end="", flush=True)

    live_srt = path.with_suffix(".srt")
    live = read_live_srt(live_srt) if live_srt.exists() else None
    from .overlay.records import read_titles

    titles = read_titles(path.with_suffix(".meta.json"))
    lines = transcribe_file(audio, cfg, engine, progress, live, titles)
    print()
    for ln in lines:
        ln.source = apply_corrections(ln.source, corrections)
    engine.close()
    label_speakers(audio, lines, cfg)
    if translate:
        from .translate import build_translator

        translator = build_translator(cfg.translate, glossary)
        print(f"[refine] 翻譯 {len(lines)} 句…")
        translate_lines(lines, translator, cfg, titles)
        translator.unload()
    out_srt = path.with_suffix(".refined.srt")
    write_srt(lines, out_srt)
    report = path.with_suffix(".refined.md")
    write_report(report, path, lines, live, time.perf_counter() - t0)
    print(f"[refine] 完成 {(time.perf_counter() - t0) / 60:.1f} 分鐘 → {out_srt}、{report}")
    return out_srt
