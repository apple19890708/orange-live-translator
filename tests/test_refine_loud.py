"""精聽：大聲但一個字都沒有的時段再聽一次（refine.fill_loud，I28）。不用真的模型。"""
import numpy as np

from live_translator import refine
from live_translator.refine import Line, loud_gaps


def _audio(*parts) -> np.ndarray:
    """parts：(秒數, 音量)。"""
    return np.concatenate([np.full(int(s * 16000), v, np.float32) for s, v in parts])


def test_loud_gaps_only_long_loud_and_empty():
    x = _audio((5, 0.1), (5, 0.01), (1, 0.1), (5, 0.01), (1.5, 0.1), (0.2, 0.0), (1.5, 0.1), (5, 0.01))
    lines = [Line(0, 5, "話しています")]
    # 有字的、小聲的、只大聲 1 秒的都不算；中間停 0.2 秒算同一段
    got = loud_gaps(x, lines)
    assert len(got) == 1 and abs(got[0][0] - 16) < 0.15 and abs(got[0][1] - 19.2) < 0.15
    assert loud_gaps(x[:0], lines) == []


def test_fill_loud_keeps_lines_and_drops_shouts(monkeypatch):
    def tr(audio, engine, rcfg, lang, cond, progress=None, offset=0.0, vad=True, min_logprob=None):
        assert not vad and not cond and min_logprob == -0.8
        return [Line(offset + 1 + i, offset + 2 + i, t)
                for i, t in enumerate(["わーーー!", "アイスキューブ来た!", "お疲れ様でした"])]
    monkeypatch.setattr(refine, "_transcribe", tr)
    old = [Line(0, 4, "ノーベル賞の発表です")]
    out = refine._fill_loud_gaps(_audio((4, 0.1), (2, 0.01), (8, 0.1)), None, {}, "ja", old)
    assert out[0] is old[0]                                         # 原本的句子不動
    assert [x.source for x in out[1:]] == ["アイスキューブ来た!"]   # 叫聲、片尾客套話不補
