import pytest


@pytest.fixture(autouse=True)
def _youtube_limits_in_tmp(tmp_path, monkeypatch):
    """測試不能動到使用者的 cache/youtube_limits.json，也不能互相等 15 秒。"""
    import live_translator.subtitles.limits as limits

    monkeypatch.setattr(limits, "_shared", limits.FetchLimits(tmp_path / "youtube_limits.json"))
