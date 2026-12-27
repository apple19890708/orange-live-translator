"""控制向 YouTube 抓字幕的次數（12-24 被擋之後加的）。全部用假時鐘、假抓取，不連網路。"""
import json

import pytest

import live_translator.subtitles.limits as limits
import live_translator.subtitles.youtube as yt
from live_translator.subtitles.formats import Cue

BOT = "ERROR: [youtube] x: Sign in to confirm you’re not a bot. Use --cookies"


class Clock:
    def __init__(self):
        self.t = 1_800_000_000.0

    def __call__(self):
        return self.t

    def sleep(self, s):
        self.t += s


class Tr:
    def translate_batch(self, texts, ctx=(), lang="ja"):
        return ["譯" + t for t in texts]


class Switched(Exception):
    pass


@pytest.fixture
def env(tmp_path, monkeypatch):
    clock = Clock()
    lim = limits.FetchLimits(tmp_path / "limits.json", clock, clock.sleep)
    monkeypatch.setattr(limits, "_shared", lim)
    monkeypatch.setattr(yt, "CACHE_DIR", tmp_path / "subs")
    calls = []

    def fetch(vid):
        calls.append(vid)
        if vid.startswith("N"):
            raise yt.NoSubtitles(vid)
        if vid.startswith("L"):
            raise yt.IsLive(vid)
        if vid.startswith("X"):
            raise RuntimeError(BOT)
        return [Cue(0, 1, "あ"), Cue(1, 2, "い")], "ja-orig", False, "ja"

    monkeypatch.setattr(yt, "fetch_subtitles", fetch)
    return clock, lim, calls


def vid(ch, n=0):
    return f"{ch}{n:010d}"


def test_switch_before_wait_sends_nothing(env):
    """Shorts 一直滑：開不到 3 秒就換掉的影片完全不送請求。"""
    clock, _, calls = env
    start = clock.t

    def check():
        if clock.t - start >= 1.5:
            raise Switched

    with pytest.raises(Switched):
        yt.translate_video(vid("A"), Tr(), "m", check=check)
    assert calls == []


def test_gap_between_fetches(env):
    clock, _, calls = env
    t0 = clock.t
    yt.translate_video(vid("A", 1), Tr(), "m", check=lambda: None)
    assert limits.OPEN_WAIT <= clock.t - t0 < limits.OPEN_WAIT + 1
    t1 = clock.t
    yt.translate_video(vid("A", 2), Tr(), "m", check=lambda: None)
    assert clock.t - t1 >= limits.GAP and len(calls) == 2


def test_hour_cap(env):
    clock, _, calls = env
    for i in range(limits.PER_HOUR):
        yt.translate_video(vid("A", i), Tr(), "m")
    with pytest.raises(limits.Blocked, match="一小時"):
        yt.translate_video(vid("B"), Tr(), "m")
    assert len(calls) == limits.PER_HOUR
    clock.t += 3601
    yt.translate_video(vid("B"), Tr(), "m")


def test_no_subs_and_live_remembered(env):
    clock, _, calls = env
    for _ in range(3):   # 重新整理三次只問一次
        with pytest.raises(yt.NoSubtitles):
            yt.translate_video(vid("N"), Tr(), "m")
        with pytest.raises(yt.IsLive):
            yt.translate_video(vid("L"), Tr(), "m")
    assert calls == [vid("N"), vid("L")]
    clock.t += 601   # 直播只記 10 分鐘
    with pytest.raises(yt.IsLive):
        yt.translate_video(vid("L"), Tr(), "m")
    with pytest.raises(yt.NoSubtitles):
        yt.translate_video(vid("N"), Tr(), "m")
    assert calls == [vid("N"), vid("L"), vid("L")]


def test_blocked_cooldown_doubles_and_survives_restart(env, tmp_path):
    clock, lim, calls = env
    with pytest.raises(limits.Blocked, match="即時聽譯"):
        yt.translate_video(vid("X"), Tr(), "m")
    for i in range(5):   # 停止期間換哪部影片都不送
        with pytest.raises(limits.Blocked):
            yt.translate_video(vid("A", i), Tr(), "m")
    assert calls == [vid("X")]
    again = limits.FetchLimits(tmp_path / "limits.json", clock, clock.sleep)
    assert again.blocked_until == lim.blocked_until and again.strikes == 1
    clock.t += limits.COOLDOWN + 1
    with pytest.raises(limits.Blocked):
        yt.translate_video(vid("X"), Tr(), "m")
    assert lim.blocked_until - clock.t == pytest.approx(2 * limits.COOLDOWN)
    clock.t += 2 * limits.COOLDOWN + 1
    yt.translate_video(vid("A"), Tr(), "m")   # 成功一次就歸零
    assert lim.strikes == 0 and lim.blocked_until == 0


def test_other_errors_do_not_cool_down(env, monkeypatch):
    _, lim, _ = env

    def boom(_vid):
        raise RuntimeError("沒有網路")

    monkeypatch.setattr(yt, "fetch_subtitles", boom)
    with pytest.raises(RuntimeError, match="沒有網路"):
        yt.translate_video(vid("A"), Tr(), "m")
    assert lim.blocked_until == 0


def test_model_change_and_failure_reuse_source(env):
    """換翻譯模型、或翻譯模型出錯後重試，都不用重新抓字幕；看過的影片被擋時也能用。"""
    _, lim, calls = env

    class Bad:
        def translate_batch(self, *a, **k):
            raise RuntimeError("500")

        translate = translate_batch

    yt.translate_video(vid("A"), Bad(), "m1")
    lim.blocked()
    out = yt.translate_video(vid("A"), Tr(), "m1")
    out2 = yt.translate_video(vid("A"), Tr(), "m2")
    assert calls == [vid("A")]
    assert [c.target for c in out] == [c.target for c in out2] == ["譯あ", "譯い"]


def test_state_is_bounded(env, tmp_path):
    _, lim, _ = env
    for i in range(limits.MAX_REMEMBER + 50):
        lim.remember(vid("N", i), "no_subs")
    d = json.loads((tmp_path / "limits.json").read_text(encoding="utf-8"))
    assert len(d["known"]) == limits.MAX_REMEMBER


def test_ws_reports_blocked(env):
    import asyncio

    from live_translator.server.ws import WSServer

    sent = []

    class FakeWS:
        async def send(self, data):
            sent.append(json.loads(data))

    env[1].blocked()
    srv = WSServer("127.0.0.1", 0, lambda: {}, translator=Tr(), model_name="m")
    ws = FakeWS()

    async def run():
        srv.loop = asyncio.get_running_loop()
        srv._want_video[ws] = vid("A")
        await srv._load_video(ws, vid("A"))

    asyncio.run(run())
    assert sent[-1]["reason"] == "blocked" and "即時聽譯" in sent[-1]["message"] and env[2] == []


def test_tuning_gate(tmp_path, monkeypatch):
    import importlib.util
    import time
    from pathlib import Path

    p = Path(__file__).resolve().parents[1] / "tuning" / "yt_gate.py"
    spec = importlib.util.spec_from_file_location("yt_gate", p)
    gate = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(gate)
    st, app = tmp_path / "t.json", tmp_path / "a.json"
    app.write_text(json.dumps({"blocked_until": time.time() + 60}), encoding="utf-8")
    with pytest.raises(SystemExit, match="正在擋"):
        gate.before_download(st, app)
    app.unlink()
    now = [time.mktime((2026, 12, 28, 8, 0, 0, 0, 0, -1))]
    monkeypatch.setattr(gate.time, "time", lambda: now[0])
    real = time.strftime
    monkeypatch.setattr(gate.time, "strftime", lambda f, t=None: real(f, t or time.localtime(now[0])))
    gate.before_download(st, app)
    with pytest.raises(SystemExit, match="不到 2 小時"):
        gate.before_download(st, app)
    for _ in range(2):
        now[0] += 2 * 3600 + 1
        gate.before_download(st, app)
    now[0] += 2 * 3600 + 1
    with pytest.raises(SystemExit, match="上限 3"):
        gate.before_download(st, app)
    now[0] += 24 * 3600   # 隔天歸零；被拒絕就等 4 小時
    gate.before_download(st, app)
    gate.refused(st)
    now[0] += 2 * 3600 + 1
    with pytest.raises(SystemExit, match="拒絕過"):
        gate.before_download(st, app)
    now[0] += 2 * 3600
    gate.before_download(st, app)
