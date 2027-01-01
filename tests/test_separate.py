"""去伴奏（separate.py）與精聽的歌曲空白處重聽（refine._fill_song_gaps）。不用真的模型。"""
import numpy as np

from live_translator import refine
from live_translator.refine import Line
from live_translator.separate import CHUNK, Separator, istft, stft


def _tone(seconds: float) -> np.ndarray:
    t = np.arange(int(seconds * 16000)) / 16000
    return (0.2 * np.sin(2 * np.pi * 440 * t) * (1 + 0.5 * np.sin(2 * np.pi * 0.7 * t))).astype(np.float32)


def test_stft_roundtrip():
    x = np.random.default_rng(1).normal(0, 0.1, CHUNK).astype(np.float32)
    s = stft(x)
    assert s.shape == (1025, 801)
    assert np.abs(istft(s, CHUNK) - x).max() < 1e-4


def test_separator_keeps_length_and_sound():
    """模型原樣輸出時，切段、重疊、接回來不能改變聲音（短於一段、剛好跨段都要對）。"""
    sep = Separator(run=lambda z: z)
    for sec in (0.5, 3, 8, 15.3, 21):
        x = _tone(sec)
        y = sep.vocals(x)
        assert y.shape == x.shape and y.dtype == np.float32
        m = min(800, x.size // 4)
        assert np.abs(y - x)[m:-m].max() < 0.01
    assert sep.vocals(np.zeros(0, np.float32)).size == 0


class _Sep:
    def __init__(self):
        self.calls = []

    def vocals(self, x):
        self.calls.append(x.size / 16000)
        return x


def _fake(monkeypatch, *rounds):
    """rounds：每次重聽依序聽到的句子（用完就什麼都沒聽到）。"""
    left = list(rounds)

    def tr(audio, engine, rcfg, lang, cond, progress=None, offset=0.0, vad=True, min_logprob=None):
        assert not vad and not cond
        return [Line(offset + 2 + 3 * i, offset + 4 + 3 * i, t) for i, t in enumerate(left.pop(0) if left else [])]
    monkeypatch.setattr(refine, "_transcribe", tr)


def test_fill_song_gaps_only_long_gaps(monkeypatch):
    _fake(monkeypatch, ["君の声が", "聞こえるよ"])
    lines = [Line(0, 5, "あ"), Line(10, 15, "い"), Line(45, 50, "う")]   # 空 5 秒、30 秒、10 秒
    sep = _Sep()
    out, used = refine._fill_song_gaps(_tone(60), None, {}, "ja", lines, 0, 60, sep, -22, 1e9)
    assert len(sep.calls) == 1 and abs(used - 32) < 0.1
    assert [x.source for x in out] == ["あ", "い", "君の声が", "聞こえるよ", "う"]


def test_fill_song_gaps_budget(monkeypatch):
    _fake(monkeypatch, ["君の声が"])
    lines = [Line(30, 32, "あ")]
    sep = _Sep()
    out, used = refine._fill_song_gaps(_tone(50), None, {}, "ja", lines, 0, 50, sep, -22, 25)
    assert sep.calls == [19.0] and used == 19.0 and len(out) == 2   # 第一段 31 秒超過上限跳過，第二段做得下


def test_fill_song_gaps_second_try(monkeypatch):
    """第一次整段沒聽到，換起點再聽一次；聲音只分離一次。"""
    _fake(monkeypatch, [], ["君の声が"])
    sep = _Sep()
    out, used = refine._fill_song_gaps(_tone(40), None, {}, "ja", [Line(38, 40, "う")], 0, 40, sep, -22, 1e9)
    assert len(sep.calls) == 1 and [x.source for x in out] == ["君の声が", "う"]


def test_fill_song_gaps_drops_outro(monkeypatch):
    _fake(monkeypatch, ["お疲れ様でした", "この動画の字幕は視聴者によって作成されました。", "ご了承ください。", "お疲れ様、君の声が"])
    out, _ = refine._fill_song_gaps(_tone(40), None, {}, "ja", [], 0, 40, _Sep(), -22, 1e9)
    assert [x.source for x in out] == ["お疲れ様、君の声が"]


def test_missing_model_falls_back(monkeypatch, tmp_path):
    import live_translator.separate as s

    monkeypatch.setattr(s, "model_path", lambda: tmp_path / "no.onnx")
    assert refine._load_separator({}) is False
