"""分辨說話者（E246）：用假的模型測認人規則、時間換算、補標與各個顯示的地方。"""
import os
import time

import numpy as np
import pytest

from live_translator.asr import speakers as sp
from live_translator.events import SubtitleEvent, speaker_tag

STEP = sp.SUB * sp.HOP   # 80 毫秒的取樣數


class FakeDiarizer:
    """聲音的數值就是「第幾個人在講」（0.1＝聲道 0、0.2＝聲道 1；0＝沒人）。每 25 格算一次，和真的一樣會晚一點。"""

    def __init__(self):
        self.reset()

    def reset(self):
        self.buf, self.parts, self.frames = np.zeros(0, np.float32), [], 0

    def feed(self, x, end=False):
        self.buf = np.concatenate([self.buf, x])
        while self.buf.size >= 25 * STEP or (end and self.buf.size >= STEP):
            n = min(25, self.buf.size // STEP)
            a = np.zeros((n, 8), np.float32)
            for i in range(n):
                who = int(round(float(self.buf[i * STEP]) * 10))
                if who:
                    a[i, who - 1] = 0.9
            self.buf = self.buf[n * STEP:]
            self.parts.append(a)
            self.frames += n

    activity = sp.Diarizer.activity


def run(turns, sentences, pause=None):
    """turns＝[(秒數, 誰)]；直接在這個執行緒跑。回傳（送出的標示, LiveSpeakers）。"""
    got = {}
    live = sp.LiveSpeakers("", lambda ev: got.__setitem__(ev.id, ev.speaker), diarizer=FakeDiarizer())
    audio = np.concatenate([np.full(int(s * 16000), w / 10, np.float32) for s, w in turns])
    for i, (a, b) in enumerate(sentences, 1):
        live.on_event(SubtitleEvent(i, "final", "あ", start=a, end=b))
    for i in range(0, audio.size, 512):
        t = i / 16000
        if pause and t >= pause[0]:
            t += pause[1]
        live._audio(t, audio[i:i + 512])
    live.d.feed(np.zeros(0, np.float32), end=True)
    live._label(final=True)
    return got, live


def test_two_speakers_are_numbered_in_order():
    got, _ = run([(4, 2), (4, 1), (4, 2)], [(0, 3.9), (4.1, 7.9), (8.1, 11.9)])
    assert got == {1: 1, 2: 2, 3: 1}   # 先開口的是 1 號，之前的句子會補標


def test_mixed_sentence_shows_both():
    """一句裡換人說話：兩個人都標，講得多的在前；只插一下嘴不算。"""
    got, _ = run([(4, 1), (4, 2), (3, 2), (2, 1), (3, 1), (0.8, 2)], [(0, 3.9), (4.1, 7.9), (8, 13), (13, 16.8)])
    assert got == {1: 1, 2: 2, 3: 21, 4: 1}


def test_single_speaker_gets_no_mark():
    assert run([(12, 1)], [(0, 3), (3, 6), (6, 12)])[0] == {}


def test_short_noise_is_not_a_person():
    """只出現過一次、很短的聲音不算另一個人：單人直播不會突然出現標示。"""
    assert run([(6, 1), (1, 2), (6, 1)], [(0, 6), (6, 7), (7, 13)])[0] == {}


def test_time_jump_after_pause():
    """暫停過之後，字幕時間和餵進去的聲音差了一段，還是要對到正確的人。"""
    got, _ = run([(4, 1), (4, 2), (4, 1)], [(0, 3.9), (104.1, 107.9), (108.1, 111.9)], pause=(4, 100))
    assert got == {1: 1, 2: 2, 3: 1}


def test_old_activity_is_dropped(monkeypatch):
    monkeypatch.setattr(sp.LiveSpeakers, "KEEP_S", 8.0)
    got, live = run([(20, 1), (4, 2), (20, 1), (4, 2)], [(40.0, 43.9), (44.1, 47.9)])
    assert len(live.d.activity) < 150 and live.base > 0
    assert got == {1: 1, 2: 2}


def test_retract_and_limit():
    live = sp.LiveSpeakers("", lambda ev: None, diarizer=FakeDiarizer())
    live.MAX_LINES = 5
    for i in range(20):
        live.on_event(SubtitleEvent(i, "final", "あ", start=i, end=i + 1))
    assert list(live.lines) == [15, 16, 17, 18, 19]
    live.on_event(SubtitleEvent(16, "retract", "あ"))
    assert 16 not in live.lines


def test_thread_marks_last_sentences_on_stop():
    got = {}
    live = sp.LiveSpeakers("", lambda ev: got.__setitem__(ev.id, ev.speaker), diarizer=FakeDiarizer())
    live.start()
    for i, (a, b) in enumerate([(0, 3.5), (3.5, 7)], 1):
        live.on_event(SubtitleEvent(i, "final", "あ", start=a, end=b))
    x = np.concatenate([np.full(56000, 0.1, np.float32), np.full(56000, 0.2, np.float32)])
    for i in range(0, x.size, 512):
        live.feed(i / 16000, x[i:i + 512])
    live.stop()
    assert got == {1: 1, 2: 2} and not live._thread.is_alive()


def test_memory_stays_bounded():
    r = np.random.default_rng(1)
    m = sp.SpeakerMemory(fifo=264, update=222)
    for _ in range(40):
        n = len(m.context()) + 31
        p = np.zeros((n, 8), np.float32)
        p[np.arange(n), r.integers(0, 3, n)] = 0.95
        m.push(r.normal(size=(25, sp.DIM)).astype(np.float32), p, np.zeros(sp.DIM, np.float32))
        assert len(m.cache) <= 264 and len(m.fifo) <= 264 and len(m.probs) == len(m.cache)
    assert m.compressed and m.cache.dtype == np.float32


def test_srt_round_trip(tmp_path):
    from live_translator.overlay.records import export_text
    from live_translator.refine import Line, read_live_srt, write_srt
    from live_translator.srt_log import SrtLogger

    log = SrtLogger(tmp_path)
    log.on_event(SubtitleEvent(1, "speaker", "", speaker=2))    # 標示比譯文早到也要對得上
    log.on_event(SubtitleEvent(1, "translated", "はい", "好", 0, 1, "ja"))
    log.on_event(SubtitleEvent(2, "translated", "うん", "嗯嗯", 1, 2, "ja"))
    log.on_event(SubtitleEvent(3, "translated", "そう", "對", 2, 3, "ja"))
    log.on_event(SubtitleEvent(3, "speaker", "", speaker=1))
    log.flush()
    lines = read_live_srt(log.path)
    assert [(x.speaker, x.target, x.source) for x in lines] == [(2, "好", "はい"), (0, "嗯嗯", "うん"), (1, "對", "そう")]
    assert speaker_tag(2) + "好" in export_text(lines, "target", "txt")
    p = tmp_path / "x.srt"
    write_srt([Line(0, 1, "はい", "好", 3), Line(1, 2, "うん", "", 21)], p)
    assert [(x.speaker, x.target, x.source) for x in read_live_srt(p)] == [(3, "好", "はい"), (21, "", "うん")]


def test_overlay_shows_mark_and_menu():
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    pytest.importorskip("PySide6")
    from PySide6.QtWidgets import QApplication

    from live_translator.overlay.window import OverlayWindow

    app = QApplication.instance() or QApplication([])
    w = OverlayWindow({"lines": 2}, on_pause=lambda p: None, on_quit=lambda: None)
    calls = []
    assert not w.act_speakers.isVisible()
    w.setup_speakers(True, calls.append)
    assert w.act_speakers.isChecked() and calls == [] and w.act_speakers in w.settings_menu.actions()
    w.act_speakers.trigger()
    assert calls == [False]
    w._sync_speakers(True)
    assert w.act_speakers.isChecked() and calls == [False]
    w._on_event(SubtitleEvent(1, "translated", "はい", "好", 0, 1, "ja"))
    assert w.labels[0][1].text() == "好" and "#ffffff" in w.labels[0][1].styleSheet()
    w._on_event(SubtitleEvent(1, "speaker", "", speaker=2))
    assert w.labels[0][1].text() == "② 好" and "#7FD1FF" in w.labels[0][1].styleSheet()
    w._on_event(SubtitleEvent(1, "speaker", "", speaker=21))
    assert w.labels[0][1].text() == "②① 好" and "#7FD1FF" in w.labels[0][1].styleSheet()
    assert w.labels[0][0].text() == "はい" and len(w.history) == 1   # 標示不會變成一句新字幕
    w.deleteLater()
    app.processEvents()


def test_download_checks_hash(tmp_path, monkeypatch):
    """下載到的檔案不對就不能用，也不留下半成品。"""
    import io
    import tarfile

    import httpx

    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:bz2") as t:
        info = tarfile.TarInfo("m/" + sp.MODEL_NAME)
        info.size = 5
        t.addfile(info, io.BytesIO(b"wrong"))
    real = httpx.stream
    tr = httpx.MockTransport(lambda req: httpx.Response(200, content=buf.getvalue()))
    monkeypatch.setattr(httpx, "stream", lambda *a, **k: httpx.Client(transport=tr, follow_redirects=k.pop("follow_redirects")).stream(*a, **k))
    path = tmp_path / "speakers" / sp.MODEL_NAME
    monkeypatch.setattr(sp, "model_path", lambda: path)
    with pytest.raises(ValueError):
        sp.ensure_model()
    assert list(path.parent.iterdir()) == []
    import hashlib

    monkeypatch.setattr(sp, "MODEL_SHA256", hashlib.sha256(b"wrong").hexdigest())
    assert sp.ensure_model().read_bytes() == b"wrong" and [p.name for p in path.parent.iterdir()] == [sp.MODEL_NAME]
    assert real is not httpx.stream


# ---- 換人說話就切成兩句（E248）----
def act_of(*spans, n=100):
    a = np.zeros((n, 8), np.float32)
    for ch, i, j in spans:
        a[i:j, ch] = 0.9
    return a


def test_turns_ignore_short_interjection():
    assert [(c, round(a, 2), round(b, 2)) for c, a, b in sp.turns(act_of((0, 0, 40), (1, 45, 90)))] == [(0, 0, 3.2), (1, 3.6, 7.2)]
    assert len(sp.turns(act_of((0, 0, 40), (1, 40, 45), (0, 45, 90)))) == 1      # 0.4 秒的「うん」不算換人
    assert len(sp.turns(act_of((0, 0, 90), (1, 30, 60)))) == 1                    # 同時講：算原本在講的人
    assert sp.turns(act_of()) == []


def words(text, step=0.2):
    return [(c, i * step, (i + 1) * step) for i, c in enumerate(text)]


def test_split_words_only_at_sentence_end():
    who = [(0, 0.0, 1.0), (1, 1.0, 2.4)]
    got = sp.split_words(words("これはね。はいどうぞ。"), who)
    assert [t for t, _, _ in got] == ["これはね。", "はいどうぞ。"]
    assert got[0][1] == 0 and got[1][1] == pytest.approx(1.0)
    assert len(sp.split_words(words("これはねはいどうぞ。"), who)) == 1        # 沒有句號：不切在一句話中間
    assert len(sp.split_words(words("これはねはいどうぞすごいよ。は"), who)) == 1  # 句號離換人太遠
    assert "".join(t for t, _, _ in sp.split_words(words("え!?はい。!"), [(0, 0, 0.6), (1, 0.6, 1.4)])) == "え!?はい。!"  # 字不會少


def test_peek_does_not_change_state():
    d = object.__new__(sp.Diarizer)
    d.step, d.look, d.fifo, d.update = 25, 6, 264, 222

    class Net:
        def run(self, _, x):
            n = (int(x["context_length"]) + int(x["chunk_mel_length"]) // sp.SUB)
            return np.full((1, n * sp.SUB, 8), -5, np.float32), np.zeros((1, n, sp.DIM), np.float32), np.zeros(sp.DIM, np.float32)

    d.net = Net()
    d.reset()
    d.feed(np.zeros(16000, np.float32))
    before = d.buf.copy()
    assert d.frames == 0 and len(d.peek()) == 12
    assert d.frames == 0 and np.array_equal(before, d.buf) and not d.parts


def test_ask_turns_from_other_thread():
    d = FakeDiarizer()
    d.peek = lambda: np.zeros((0, 8), np.float32)
    live = sp.LiveSpeakers("", lambda ev: None, diarizer=d)
    assert live.ask_turns(0, 1)() == []       # 還沒開始：不切，也不會卡住
    live.start()
    x = np.concatenate([np.full(32000, 0.1, np.float32), np.full(32000, 0.2, np.float32)])
    for i in range(0, x.size, 512):
        live.feed(i / 16000, x[i:i + 512])
    assert [c for c, _, _ in live.ask_turns(0, 4)()] == [0, 1]
    live.stop()


def test_recognizer_splits_by_speaker():
    """換人說話：同一段聽寫分成兩個字幕（兩個 id），字不變、時間接得起來；沒換人或出錯就照原樣。"""
    import queue

    from live_translator.asr.streamer import StreamingRecognizer
    from live_translator.config import load_config

    class Engine:
        current_lang = "ja"
        fail = False

        def word_times(self, audio, text, lang):
            if self.fail:
                raise RuntimeError("x")
            return words(text)

    r = StreamingRecognizer(load_config().asr, queue.Queue(), lambda e: None, Engine())
    audio, text = np.zeros(int(2.4 * 16000), np.float32), "これはね。はいどうぞ。"
    who = [(0, 0.0, 1.0), (1, 1.0, 2.4)]
    got = r._by_speaker(audio, text, "ja", lambda: who)
    assert [t for t, _, _ in got] == ["これはね。", "はいどうぞ。"] and got[0][1] == 0 and got[-1][2] == pytest.approx(2.4)
    whole = [(text, 0.0, 2.4)]
    assert r._by_speaker(audio, text, "ja", lambda: who[:1]) == whole
    r.engine.fail = True
    assert r._by_speaker(audio, text, "ja", lambda: who) == whole


def test_split_parts_translated_together():
    """同一句切開的幾句：一次一起翻，前文仍算一句；分開講的句子照原本一句一句翻（E248）。"""
    from live_translator.translate.worker import TranslationWorker

    class Fake:
        glossary: dict = {}

        def __init__(self):
            self.calls = []

        def translate(self, text, ctx=(), lang="ja"):
            self.calls.append([text])
            return "譯" + str(len(self.calls)) + "。"

        def translate_batch(self, lines, ctx=(), lang="ja"):
            self.calls.append(list(lines))
            return [f"第{i}段。" for i, _ in enumerate(lines)]

    got, tr = [], Fake()
    w = TranslationWorker(tr, got.append)
    for i, (t, more) in enumerate([("これは最高ですね。", 2), ("いただきます。", 1), ("どうぞ食べて。", 0), ("美味しいです。", 0)]):
        w.submit(SubtitleEvent(i, "final", t, start=i, end=i + 1, lang="ja", more=more))
    w.start()
    for _ in range(100):
        if len(got) >= 4:
            break
        time.sleep(0.05)
    w.stop()
    assert tr.calls == [["これは最高ですね。", "いただきます。", "どうぞ食べて。"], ["美味しいです。"]]
    assert [e.id for e in got] == [0, 1, 2, 3] and got[1].target == "第1段。"
    assert list(w.context) == [("これは最高ですね。いただきます。どうぞ食べて。", "第0段。第1段。第2段。"), ("美味しいです。", "譯2。")]
