from live_translator.asr.filters import clean_text, is_hallucination
from live_translator.subtitles.formats import Cue, merge_short, parse_json3, to_srt
from live_translator.subtitles.youtube import video_id_of
from live_translator.translate.base import Translator, parse_batch
from live_translator.translate.postprocess import clean_output, postprocess


def test_clean_output_strips_think_and_prefix():
    assert clean_output("<think>\n</think>\n\n譯文：大家晚安！") == "大家晚安！"
    assert clean_output("「好可怕」") == "好可怕"


def test_postprocess_converts_to_taiwan_terms():
    out = postprocess("这个软件的视频质量很好", "s2twp", {})
    assert "軟體" in out and "影片" in out


def test_glossary_applied_after_opencc():
    assert postprocess("谢谢スパチャ", "s2twp", {"スパチャ": "SC"}) == "謝謝SC"


def test_parse_batch():
    raw = "1|大家好\n2|今天要玩恐怖遊戲\n垃圾行\n5|超出範圍"
    assert parse_batch(raw, 3) == {1: "大家好", 2: "今天要玩恐怖遊戲"}


class FakeTranslator(Translator):
    def __init__(self, reply):
        super().__init__({"opencc": "s2twp"}, {})
        self.reply = reply

    def chat(self, system, user):
        return self.reply


def test_translate_batch_falls_back_per_line():
    tr = FakeTranslator("1|第一句")
    # 第 2 行解析不到 → 退回逐句翻譯（這裡 fake 一律回 "1|第一句"，clean 後保留原樣）
    out = tr.translate_batch(["一", "二"])
    assert out[0] == "第一句" and len(out) == 2


def test_hallucination_filter():
    assert is_hallucination("ご視聴ありがとうございました")
    assert is_hallucination("...")
    assert not is_hallucination("今日はホラーゲームをやります")
    assert clean_text("あああああああああ") == "あああ"
    assert clean_text("I have 1000000 dollars") == "I have 1000000 dollars"
    assert is_hallucination("Thanks for watching!")


def test_looks_incomplete():
    from live_translator.asr.filters import looks_incomplete

    assert looks_incomplete("今日はホラーゲームをやろうと思ってて", "ja")
    assert looks_incomplete("めっちゃ怖いんだけど", "ja")
    assert looks_incomplete("配信始めるから", "ja")
    assert not looks_incomplete("配信始めるから、", "ja")  # 「、」結尾不再等待：實測延遲較大且錯誤率較高
    assert not looks_incomplete("ありがとうございます！", "ja")
    assert not looks_incomplete("今日は晴れです。", "ja")
    assert looks_incomplete("So today we're going to play and", "en")
    assert looks_incomplete("I think that,", "en")
    assert not looks_incomplete("That was insane!", "en")


def test_sakura_prompt_and_batch_fallback():
    from live_translator.translate.sakura import SakuraTranslator

    class Fake(SakuraTranslator):
        def __init__(self, reply):
            super().__init__({"model": "sakura", "opencc": "s2twp"}, {"スパチャ": "超級留言"})
            self.reply = reply
            self.prompts = []

        def chat(self, system, user, options=None):
            self.prompts.append(user)
            return self.reply

    tr = Fake("谢谢大家的软件")
    assert tr.translate("みんなスパチャありがとう", [("前", "前文譯文")]) == "謝謝大家的軟體"
    assert "历史翻译：前文译文" in tr.prompts[0] and "スパチャ->超级留言" in tr.prompts[0]
    # 行數不符 → 逐句翻
    assert tr.translate_batch(["一", "二"]) == ["謝謝大家的軟體", "謝謝大家的軟體"]


def test_only_relevant_glossary_in_prompt():
    from live_translator.translate.sakura import SakuraTranslator

    class Fake(SakuraTranslator):
        def __init__(self):
            super().__init__({"model": "sakura", "opencc": "s2twp"}, {"スパチャ": "超級留言", "草": "笑死"})
            self.prompts = []

        def chat(self, system, user, options=None):
            self.prompts.append(user)
            return "好"

    tr = Fake()
    tr.translate("たくさんありがとう")
    assert "草->" not in tr.prompts[-1] and "スパチャ->" not in tr.prompts[-1]
    tr.translate("スパチャありがとう")
    assert "スパチャ->超级留言" in tr.prompts[1] and "草->" not in tr.prompts[1]


def test_leaked_prompt_prefix_removed():
    assert clean_output("目前這句： 現在第一張專輯") == "現在第一張專輯"


def test_routing_by_language():
    from live_translator.translate.base import build_translator
    from live_translator.translate.sakura import SakuraTranslator

    tr = build_translator({"provider": "ollama", "model": "qwen3:8b",
                           "models": {"ja": "hf.co/SakuraLLM/Sakura-GalTransl-7B-v3.7:IQ4_XS"}}, {})
    assert isinstance(tr.pick("ja"), SakuraTranslator)
    assert tr.pick("en").model == "qwen3:8b"


def test_prompts_follow_language():
    from live_translator.translate.base import batch_system_prompt, system_prompt

    assert "英文翻中" in system_prompt("en") and "um" in system_prompt("en")
    assert "日文翻中" in system_prompt("ja")
    assert "英文字幕行" in batch_system_prompt("en")


def test_video_id():
    assert video_id_of("https://www.youtube.com/watch?v=dQw4w9WgXcQ&t=1") == "dQw4w9WgXcQ"
    assert video_id_of("https://youtu.be/dQw4w9WgXcQ") == "dQw4w9WgXcQ"
    assert video_id_of("https://www.youtube.com/live/dQw4w9WgXcQ") == "dQw4w9WgXcQ"


def test_json3_and_srt():
    data = {"events": [
        {"tStartMs": 0, "dDurationMs": 3000, "segs": [{"utf8": "こんにちは"}]},
        {"tStartMs": 2000, "dDurationMs": 2000, "aAppend": 1, "segs": [{"utf8": "\n"}]},
        {"tStartMs": 2500, "dDurationMs": 2000, "segs": [{"utf8": "今日は"}, {"utf8": "晴れ"}]},
    ]}
    cues = parse_json3(data)
    assert [c.source for c in cues] == ["こんにちは", "今日は晴れ"]
    assert cues[0].end == 2.5
    cues[0].target = "你好"
    srt = to_srt(cues)
    assert "00:00:00,000 --> 00:00:02,500\n你好\nこんにちは" in srt


def test_merge_short():
    cues = [Cue(0, 0.5, "あ"), Cue(0.5, 1.0, "い"), Cue(3, 5, "う")]
    out = merge_short(cues)
    assert [c.source for c in out] == ["あい", "う"]


def test_quietest_point_cuts_at_pause():
    import numpy as np

    from live_translator.asr.streamer import quietest_point

    sr = 16000
    loud = np.random.default_rng(0).normal(0, 0.3, sr * 12).astype(np.float32)
    loud[int(sr * 8.0):int(sr * 8.5)] = 0.0   # 8 秒處有半秒換氣
    cut = quietest_point(loud)
    assert int(sr * 8.0) <= cut <= int(sr * 8.5)


def test_mixed_english_routes_to_general_model():
    from live_translator.translate.base import build_translator
    from live_translator.translate.router import has_english, text_lang
    from live_translator.translate.sakura import SakuraTranslator

    assert has_english("ちょっと待って、what is this?")
    assert has_english("これ、so cuteじゃない？")
    assert not has_english("身長152cmのCDとMVとVIP席")
    assert not has_english("今日はありがとう")
    assert text_lang("I'm gonna have it now!", "ja") == "en"
    assert text_lang("今日はね、really happy", "ja") == "ja"

    tr = build_translator({"provider": "ollama", "model": "qwen3:8b",
                           "models": {"ja": "hf.co/SakuraLLM/Sakura-GalTransl-7B-v3.7:IQ4_XS"}}, {})
    assert isinstance(tr.pick("ja", "今日はありがとう"), SakuraTranslator)
    assert tr.pick("ja", "ちょっと待って、what is this?").model == "qwen3:8b"
    # 只夾一兩個英文單字：Sakura 翻得比較好（E142）
    assert isinstance(tr.pick("ja", "Vtuberさんを知ったきっかけは?"), SakuraTranslator)
    assert isinstance(tr.pick("ja", "The Worldって書いてんのかな?"), SakuraTranslator)


def test_mid_sentence_fillers_and_tw_fixes():
    from live_translator.asr.filters import is_hallucination, looks_incomplete
    from live_translator.translate.postprocess import postprocess

    assert looks_incomplete("という人はね今回のね", "ja")
    assert looks_incomplete("それはさ", "ja")
    assert not looks_incomplete("よろしくお願いしまーす", "ja")
    assert is_hallucination("次回予告")
    assert postprocess("爆音发布会", "s2twp", {}) == "爆音發表會"


def test_prompt_uses_recent_context():
    import queue

    from live_translator.asr.streamer import StreamingRecognizer

    class Eng:
        current_lang = "ja"

    r = StreamingRecognizer.__new__(StreamingRecognizer)
    from collections import deque
    r._recent = deque(["前回ファンミで発売させていただいたハッピの", "海外に来てね", "って声がたくさんあったんですけど"], maxlen=8)
    r.prompt_chars = 150
    r.prompt_seed = ""
    p = r._prompt()
    assert p.startswith("前回ファンミ") and p.endswith("あったんですけど")
    r.prompt_chars = 20
    assert r._prompt() == "海外に来てねって声がたくさんあったんですけど"[-len(r._prompt()):]


def test_streaming_loop_emits_finals():
    """辨識主迴圈跑得起來：兩段「說話」中間有停頓 → 產生兩句定稿。"""
    import queue
    import time

    import numpy as np

    from live_translator.asr.streamer import StreamingRecognizer

    class FakeEngine:
        current_lang = "ja"

        def detect(self, audio):
            return "ja"

        def transcribe(self, audio, final, prompt=None, lang=None):
            return "テストです。"

    class FakeVad:
        threshold = 0.5

        def feed(self, chunk):
            return 1.0 if float(np.sqrt(np.mean(chunk ** 2))) > 0.05 else 0.0

        def reset(self):
            pass

    q: "queue.Queue[np.ndarray]" = queue.Queue()
    events = []
    r = StreamingRecognizer({}, q, events.append, FakeEngine())
    r.vad = FakeVad()
    sr = 16000
    loud = (np.random.default_rng(1).normal(0, 0.3, sr // 10)).astype(np.float32)
    quiet = np.zeros(sr // 10, np.float32)
    for block in [loud] * 15 + [quiet] * 15 + [loud] * 15 + [quiet] * 15:
        q.put(block)
    r.start()
    deadline = time.time() + 10
    while time.time() < deadline and sum(e.state == "final" for e in events) < 2:
        time.sleep(0.05)
    r.stop()
    finals = [e for e in events if e.state == "final"]
    assert len(finals) == 2 and finals[0].start < finals[1].start


def test_streaming_rescue_when_vad_silent():
    """偵測器沒反應的補救（asr.rescue_s，E134）：VAD 一直給 0 但聲音很大 → 仍然交給 Whisper 出字幕；關閉時不出。"""
    import queue
    import time

    import numpy as np

    from live_translator.asr.streamer import StreamingRecognizer

    class FakeEngine:
        current_lang = "ja"

        def detect(self, audio):
            return "ja"

        def transcribe(self, audio, final, prompt=None, lang=None):
            return "南極にあるアイスキューブだ!"

    class DeafVad:
        threshold = 0.5

        def feed(self, chunk):
            return 0.0

        def reset(self):
            pass

    sr = 16000
    loud = (np.random.default_rng(2).normal(0, 0.2, sr // 10)).astype(np.float32)
    quiet = np.zeros(sr // 10, np.float32)
    for cfg, want in (({"rescue_s": 2.0}, 1), ({}, 0)):
        q: "queue.Queue[np.ndarray]" = queue.Queue()
        events = []
        r = StreamingRecognizer(cfg, q, events.append, FakeEngine())
        r.vad = DeafVad()
        for block in [loud] * 40 + [quiet] * 20:
            q.put(block)
        r.start()
        deadline = time.time() + (10 if want else 2)
        while time.time() < deadline and sum(e.state == "final" for e in events) < max(want, 1):
            time.sleep(0.05)
        r.stop()
        finals = [e for e in events if e.state == "final"]
        assert len(finals) == want
        if want:
            assert abs(finals[0].start) < 1e-6 and finals[0].end >= 3.5   # 從大聲的開頭收到變小聲為止，不是 2 秒一段


def test_corrections_applied_longest_first(tmp_path):
    from live_translator.config import apply_corrections, load_corrections

    p = tmp_path / "g.yaml"
    p.write_text("terms: {}\ncorrections:\n  イン タイ: イン台北\n  ライブ イン タイ: ライブイン台北\n", encoding="utf-8")
    c = load_corrections(p)
    assert c[0][0] == "ライブ イン タイ"
    assert apply_corrections("ウタノライブ イン タイ", c) == "ウタノライブイン台北"


def test_srt_logger_drops_retracted(tmp_path):
    from live_translator.events import SubtitleEvent as E
    from live_translator.srt_log import SrtLogger

    log = SrtLogger(tmp_path)
    log.on_event(E(1, "translated", "イン タイ", "泰國", 1, 2))
    log.on_event(E(1, "retract", "イン タイ"))
    log.on_event(E(2, "translated", "イン台北遊びに", "歡迎來台北", 1, 4))
    log.flush()
    text = log.path.read_text(encoding="utf-8")
    assert "泰國" not in text and "歡迎來台北" in text


def test_merge_short_lines_when_enabled():
    import queue
    import time

    import numpy as np

    from live_translator.asr.streamer import StreamingRecognizer

    class Eng:
        current_lang = "ja"
        calls = []

        def detect(self, a):
            return "ja"

        def transcribe(self, audio, final, prompt=None, lang=None):
            if final:
                self.calls.append(audio.size)
            return f"句{audio.size // 1600}"

    class Vad:
        threshold = 0.5

        def feed(self, c):
            return 1.0 if float(np.abs(c).mean()) > 0.05 else 0.0

        def reset(self):
            pass

    q: "queue.Queue[np.ndarray]" = queue.Queue()
    ev = []
    r = StreamingRecognizer({"merge_gap_s": 0.8, "merge_short_s": 3.5, "min_silence_ms": 300,
                             "incomplete_hold_ms": 0}, q, ev.append, Eng())
    r.vad = Vad()
    loud, quiet = np.full(1600, 0.3, np.float32), np.zeros(1600, np.float32)
    for b in [loud] * 10 + [quiet] * 4 + [loud] * 10 + [quiet] * 20:
        q.put(b)
    r.start()
    t = time.time() + 10
    while time.time() < t and not any(e.state == "retract" for e in ev):
        time.sleep(0.05)
    time.sleep(0.3)
    r.stop()
    states = [e.state for e in ev if e.state in ("final", "retract")]
    assert states == ["final", "retract", "final"]


def test_zhi_conversion_fix():
    from live_translator.translate.postprocess import fix_tw_terms

    assert fix_tw_terms("感覺就像是隻有神才知道") == "感覺就像是只有神才知道"
    assert fix_tw_terms("我隻是說說") == "我只是說說"
    assert fix_tw_terms("一隻有翅膀的鳥") == "一隻有翅膀的鳥"
    assert fix_tw_terms("那隻貓") == "那隻貓"
    assert fix_tw_terms("這隻能用心眼看吧") == "這只能用心眼看吧"
    assert fix_tw_terms("那隻要知道名字就好") == "那只要知道名字就好"
    assert fix_tw_terms("這隻是我的貓") == "這隻是我的貓"
    assert fix_tw_terms("質量真不錯") == "品質真不錯"


def test_tw_fix_type_and_after():
    """E135：s2twp 的「型別」「10天后」「電影后」；「歌唱天后」不動。"""
    from live_translator.translate.postprocess import postprocess

    assert postprocess("这种类型的服装", "s2twp", {}) == "這種類型的服裝"
    assert postprocess("10天后考试", "s2twp", {}) == "10天後考試"
    assert postprocess("看完电影后再说", "s2twp", {}) == "看完電影後再說"
    assert "天后" in postprocess("她是歌唱天后", "s2twp", {})


def test_tw_fix_dalouandou():
    from live_translator.translate.postprocess import postprocess

    # OpenCC 把「大乱斗的」斷成「斗的」→「大亂斗的」（I23）
    assert postprocess("要是我戴上明星大乱斗的手柄", "s2twp", {}) == "要是我戴上明星大亂鬥的手把"
    assert postprocess("北斗七星", "s2twp", {}) == "北斗七星"


def test_tw_particles():
    """台灣字幕寫「喔」「欸」，不寫「哦」「誒」（11-30：四組人工字幕「哦」每千字 0～0.1、「喔」1.2～11.9，我們的譯文全是「哦」）。"""
    from live_translator.translate.postprocess import postprocess

    assert postprocess("好的哦。哦哦，在睡觉呢", "s2twp", {}) == "好的喔。喔喔，在睡覺呢"
    from live_translator.translate.postprocess import fix_tw_terms

    assert fix_tw_terms("誒？是這樣嗎") == "欸？是這樣嗎"   # 句首的「欸」之後可能被口頭禪處理拿掉，這裡只測轉換


def test_sakura_temperature_option():
    from live_translator.translate.sakura import SakuraTranslator

    assert SakuraTranslator({"model": "sakura"}, {}).default_options()["temperature"] == 0.1
    assert SakuraTranslator({"model": "sakura", "sakura_temperature": 0}, {}).default_options()["temperature"] == 0.0


def test_segmenter_splits_and_carries_fragment():
    import time

    from live_translator.events import SubtitleEvent as E
    from live_translator.segmenter import Segmenter

    out = []
    seg = Segmenter(out.append, hold_s=0.3)
    seg.feed(E(1, "final", "それはそう、誰にも分からなくて。今", start=0, end=4, lang="ja"))
    finals = [e for e in out if e.state == "final"]
    assert [e.source for e in finals] == ["それはそう、誰にも分からなくて。"]
    held = [e for e in out if e.state == "partial"]
    assert held and held[-1].source == "今"
    # 下一句來了 → 碎片接在前面
    seg.feed(E(2, "final", "神のみぞ知るみたいな感じなんですよね。", start=4.2, end=7, lang="ja"))
    finals = [e for e in out if e.state == "final"]
    assert finals[-1].source == "今神のみぞ知るみたいな感じなんですよね。"
    assert finals[-1].id == 200 and finals[0].id == 100
    # 碎片等太久 → 自己成一句
    out.clear()
    seg.feed(E(3, "final", "わかった。じゃあ", start=8, end=9, lang="ja"))
    time.sleep(0.5)
    assert [e.source for e in out if e.state == "final"] == ["わかった。", "じゃあ"]


def test_segmenter_multi_sentence_timing():
    from live_translator.events import SubtitleEvent as E
    from live_translator.segmenter import Segmenter

    out = []
    Segmenter(out.append).feed(E(5, "final", "ありがとう。よろしくお願いします！", start=10, end=13, lang="ja"))
    f = [e for e in out if e.state == "final"]
    assert len(f) == 2 and f[0].start == 10 and abs(f[1].end - 13) < 1e-6 and f[0].end == f[1].start


def test_opencc_traditional_input_protected():
    from live_translator.translate.postprocess import postprocess

    assert postprocess("請不要干擾別人", "s2twp", {}) == "請不要干擾別人"
    assert postprocess("政府干预市场", "s2twp", {}) == "政府干預市場"
    assert postprocess("台北公演", "s2twp", {}) == "台北公演"
    assert postprocess("这是台湾的软件", "s2twp", {}) == "這是台灣的軟體"


def test_fillers_removed_but_meaning_kept():
    from live_translator.translate.fillers import strip_ja_fillers, strip_zh_fillers

    assert strip_ja_fillers("で、えっと、日本に来る皆さんは、") == "で、日本に来る皆さんは、"
    assert strip_ja_fillers("あの人が来た") == "あの人が来た"
    assert strip_ja_fillers("その子に特別感を") == "その子に特別感を"
    assert strip_ja_fillers("で、えーと") == ""
    assert strip_ja_fillers("んー") == ""
    assert strip_zh_fillers("呃——周邊販售就是這種感覺，呃——事後郵購也安排好了，") == "周邊販售就是這種感覺，事後郵購也安排好了"
    assert strip_zh_fillers("好難啊。") == "好難啊。"
    assert strip_zh_fillers("那個人很好") == "那個人很好"
    assert strip_zh_fillers("我說——你們聽好") == "我說，你們聽好"
    assert strip_zh_fillers("嗯——") == ""


def test_ellipsis_means_unfinished():
    from live_translator.asr.filters import looks_incomplete

    assert looks_incomplete("爆音上映会アルバ…", "ja")
    assert looks_incomplete("and then we...", "en")


def test_worker_drops_filler_only_lines():
    from live_translator.events import SubtitleEvent as E
    from live_translator.translate.worker import TranslationWorker

    class T:
        def translate(self, text, ctx=(), lang="ja"):
            return "譯:" + text

    out = []
    w = TranslationWorker(T(), out.append)
    res = w._translate([E(1, "final", "えーと、", lang="ja")])
    assert [e.state for e in res] == ["retract"]
    res = w._translate([E(2, "final", "えー、物販はこんな感じ", lang="ja")])
    assert res[0].state == "translated" and res[0].target == "譯:物販はこんな感じ"


def test_refine_compare_finds_misheard_words(tmp_path):
    from live_translator.refine import Line, compare, read_live_srt

    live = [Line(0, 3, "あれは無等はないですが。"), Line(3, 6, "よろしくお願いします。")]
    refined = [Line(0, 2.5, "アルバム等はないですが"), Line(2.5, 6, "よろしくお願いします")]
    d = compare(live, refined)
    assert len(d) == 1 and "無等" in d[0][1] and "アルバム等" in d[0][2]
    # 兩邊斷句不同但內容相同 → 不算差異
    assert compare([Line(0, 6, "ありがとう。よろしく")], [Line(0, 3, "ありがとう"), Line(3, 6, "よろしく")]) == []
    srt = tmp_path / "a.srt"
    srt.write_text("1\n00:00:01,500 --> 00:00:03,000\n謝謝\nありがとう\n\n", encoding="utf-8")
    ln = read_live_srt(srt)[0]
    assert ln.start == 1.5 and ln.target == "謝謝" and ln.source == "ありがとう"


def test_punctuation_only_translation_dropped():
    from live_translator.events import SubtitleEvent as E
    from live_translator.translate.fillers import strip_ja_fillers
    from live_translator.translate.worker import TranslationWorker

    assert strip_ja_fillers("んんっ!") == ""

    class T:
        def translate(self, text, ctx=(), lang="ja"):
            return "！？"

    res = TranslationWorker(T(), lambda e: None)._translate([E(1, "final", "ふぅ", lang="ja")])
    assert [e.state for e in res] == ["retract"]


def test_worker_reuses_translation_for_same_source():
    """同一句原文（往回拉時間軸又聽到）沿用第一次的譯文；前文不放同一句（I15 吐出提示詞的成因）。"""
    from live_translator.events import SubtitleEvent as E
    from live_translator.translate.worker import TranslationWorker

    seen = []

    class T:
        n = 0

        def translate(self, text, ctx=(), lang="ja"):
            seen.append((text, [s for s, _ in ctx]))
            T.n += 1
            return f"譯文{T.n}"

    w = TranslationWorker(T(), lambda e: None, memory_size=3000)
    a = w._translate([E(1, "final", "いっぱい聴いてくれてありがとう!", lang="ja")])[0].target
    w._translate([E(2, "final", "アルバムの方の", lang="ja")])
    b = w._translate([E(3, "final", "いっぱい聴いてくれて ありがとう！", lang="ja")])[0].target
    assert a == b == "譯文1" and len(seen) == 2
    # 關掉翻譯記憶時會重翻，但前文不能有同一句原文
    w2 = TranslationWorker(T(), lambda e: None, memory_size=0)
    w2._translate([E(1, "final", "同じ文です", lang="ja")])
    w2._translate([E(2, "final", "同じ文です", lang="ja")])
    assert seen[-1] == ("同じ文です", [])


def test_worker_repairs_leaked_or_kana_output():
    """譯文吐出提示詞或殘留假名 → 不帶前文重翻；壞掉的譯文不放進前文。"""
    from live_translator.events import SubtitleEvent as E
    from live_translator.translate.quality import problems
    from live_translator.translate.worker import TranslationWorker

    assert problems("謝謝！ 參考以下術語表（可為空，格式為src->dst #備註）：", "x") == ["leak"]
    assert problems("接下來也請多多關照。ジューツー老師", "じゅーじゅーさん") == ["kana"]
    assert problems("masu～。在亞馬遜買得到", "ますー。アマゾンで") == ["romaji"]
    assert problems("拿到VIP門票的人", "ビップ席") == []
    assert problems("好辣", "spicy") == []
    assert problems("ウタノ要來啦！", "ウタノが来る", allowed=["ウタノ"]) == []   # 詞彙表刻意保留的假名
    ctx2 = [("拡大できない", "不能放大啊"), ("写真一枚", "就是給我一張照片")]
    assert problems("不能放大啊 就是給我一張照片 電線杆", "電柱", ctx2) == ["leak"]   # 抄了兩句不同的前文

    class T:
        def translate(self, text, ctx=(), lang="ja"):
            if ctx:
                return "專輯這邊的 參考以下術語表：根據以上術語表的對應關係，翻譯成簡體中文："
            return "謝謝大家聽我唱了這麼多歌！"

    w = TranslationWorker(T(), lambda e: None)
    w.context.append(("前の文", "前一句"))
    r = w._translate([E(1, "final", "いっぱい聴いてくれてありがとう!", lang="ja")])[0]
    assert r.target == "謝謝大家聽我唱了這麼多歌！"

    class K:
        def translate(self, text, ctx=(), lang="ja"):
            return "ジューツー老師"

        def translate_other(self, text, ctx=(), lang="ja"):
            return "啾啾老師" if text == "好" else "フフ"

    w = TranslationWorker(K(), lambda e: None)
    assert w._translate([E(1, "final", "好", lang="ja")])[0].target == "啾啾老師"
    r = w._translate([E(2, "final", "じゅーじゅーさん", lang="ja")])[0]
    assert r.state == "translated"            # 都重翻失敗：還是顯示，但不放進前文與記憶
    assert [s for s, _ in w.context] == ["好"] and "じゅーじゅーさん" not in w.memory


def test_replay_reuses_subtitles_after_seek_back():
    """往回拉時間軸重看：已翻過的段落不重翻，播到時送出當時的字幕（I15）。"""
    from live_translator.events import SubtitleEvent as E
    from live_translator.replay import MediaReplay

    r = MediaReplay()
    # 第一次看：stream 0 秒 = 影片 100 秒
    for s in range(0, 30):
        r.anchor(s, "vid", 100 + s)
    assert r.allow(E(1, "final", "いっぱい聴いてくれてありがとう!", start=10, end=13))
    r.on_event(E(1, "translated", "いっぱい聴いてくれてありがとう!", "謝謝大家這麼捧場！", 10, 13, "ja"))
    assert r.due(11) == []                      # 第一輪已經顯示過，不重送
    # stream 30 秒時拉回影片 105 秒
    r.anchor(30, "vid", 105, seek=True)
    for s in range(31, 50):
        r.anchor(s, "vid", 105 + s - 30)
    assert r.due(33) == []                       # 影片 108 秒，還沒播到 110
    cues = r.due(35.2)                           # 影片 110.2 秒
    assert [c.target for c in cues] == ["謝謝大家這麼捧場！"]
    assert r.due(36) == []                       # 同一輪只送一次
    # 重新辨識出來、落在已翻過範圍的句子不再翻；辨識中的字也不顯示
    assert not r.allow(E(2, "final", "いっぱい聴いてくれて", start=35.1, end=37.5))
    assert not r.allow(E(3, "partial", "いっぱい", start=35.1, end=36))
    # 講完後等停頓時送的辨識中文字（時間已超過快取那句的結尾）也不顯示
    assert not r.allow(E(3, "partial", "いっぱい聴いてくれてありがとう", start=35.1, end=39.0))
    # 沒翻過的範圍照常
    assert r.allow(E(4, "final", "新しい話", start=40, end=43))
    # 句子中間拉過時間軸：時間不可靠，不存
    r.anchor(50, "vid", 300, seek=True)
    r.on_event(E(5, "translated", "x", "跨過拉動", 49, 52, "ja"))
    assert all(c.target != "跨過拉動" for c in r._cues["vid"])
    # 被收回的句子移除；廣告中不推算影片時間
    r.on_event(E(1, "retract", ""))
    assert r._cues["vid"] == []
    r.anchor(60, "vid", 5, ad=True)
    assert r.media_at(61) is None


def test_recognizer_tick_hook_and_alloc_id():
    import queue

    import numpy as np

    from live_translator.asr.streamer import StreamingRecognizer

    class FakeEngine:
        current_lang = "ja"

        def detect(self, audio):
            return "ja"

        def transcribe(self, audio, final, prompt=None, lang=None):
            return ""

    q: "queue.Queue[np.ndarray]" = queue.Queue()
    r = StreamingRecognizer({}, q, lambda e: None, FakeEngine())
    ticks = []
    r.on_tick = lambda t: ticks.append((t, r.alloc_id()))
    r.start()
    for _ in range(3):
        q.put(np.zeros(1600, np.float32))
    import time

    for _ in range(50):
        if len(ticks) >= 3:
            break
        time.sleep(0.05)
    r.stop()
    assert [round(t, 1) for t, _ in ticks[:3]] == [0.1, 0.2, 0.3]
    assert [i for _, i in ticks[:3]] == [1, 2, 3]


def test_hymt_prompt_follows_official_format():
    """Hy-MT2：依官方模型卡的提示格式；名稱含 hy-mt 自動選用。"""
    from live_translator.translate import build_translator
    from live_translator.translate.hymt import HyMTTranslator

    t = build_translator({"provider": "ollama", "model": "hf.co/tencent/Hy-MT2-7B-GGUF:Q4_K_M",
                          "opencc": "s2twp"}, {"アルバム": "專輯", "たくさん": "笑死"})
    assert isinstance(t, HyMTTranslator)
    p = t._prompt("アルバムの方も", [])
    assert p.startswith("参考下面的翻译：\nアルバム 翻译成 专辑")
    assert "たくさん" not in p
    assert p.endswith("将以下文本翻译为中文，注意只需要输出翻译后的结果，不要额外解释：\n\nアルバムの方も")
    p = t._prompt("ありがとう", [("前の文", "前一句")])
    assert "【背景信息】\n前の文" in p and p.endswith("【待翻译文本】\nありがとう")


def test_hymt_ja_options_only_affect_japanese():
    """Hy-MT2 日文專用選項（給 8GB 顯示卡的設定）：標題背景、前文句數、人名佔位；英文不受影響。"""
    from live_translator.translate import build_translator

    cfg = {"provider": "ollama", "model": "hf.co/tencent/Hy-MT2-1.8B-GGUF:Q8_0", "opencc": "s2twp",
           "hymt_ja_title": True, "hymt_ja_context": 1, "hymt_ja_names": True}
    t = build_translator(cfg, {"ウタノ": "ウタノ"})
    t.set_topic("【雑談】台湾旅行の話")
    ctx = [("一つ目", "一"), ("二つ目", "二")]
    p = t._prompt("こんにちは", ctx, "ja")
    assert "（直播标题：" in p and "台湾旅行" in p
    assert "二つ目" in p and "一つ目" not in p
    pe = t._prompt("hello", ctx, "en")
    assert "直播标题" not in pe and "一つ目" in pe
    from live_translator.translate.names import keep_names

    ph = keep_names(t.glossary)[0][1]
    sent = []
    t.chat = lambda system, user: sent.append(user) or f"我是{ph}"
    out = t.translate("ウタノはね", [], "ja")
    assert "ウタノは" not in sent[-1] and ph in sent[-1]  # 送出去的已換成佔位
    assert "ウタノ" in out and ph not in out  # 譯文換回原名


def test_hymt_ja_guard_retries_without_context():
    """E138：Hy-MT2 翻日文時把前文也翻進來，就不帶前文重翻；英文、正常譯文、關閉時不動。"""
    from live_translator.translate.hymt import HyMTTranslator, strayed

    ctx = [("バスも1時間に1本だから、自転車で行くのがしんどくて。", "公車每小時只有一班，騎腳踏車去車站真是很麻煩。")]
    src = "近所にお地蔵さんがいっぱいいるし、神社もあるぐらいの田舎。"
    bad = "公車每小時只有一班，騎腳踏車去車站真是很麻煩。是鄉下。"
    good = "附近有很多地藏菩薩，也有神社，就是這樣的鄉下。"
    assert strayed(src, bad, ctx) and not strayed(src, good, ctx)
    assert strayed("いってよし!", "開始吧！還剩200了！可以開始了！現在就出發吧！", ctx)

    cfg = {"provider": "ollama", "model": "hf.co/tencent/Hy-MT2-1.8B-GGUF:Q8_0", "opencc": "s2twp"}

    def run(first, lang="ja", **extra):
        t = HyMTTranslator({**cfg, **extra}, {})
        calls = []

        def chat(system, user, options=None):
            calls.append(user)
            return first if len(calls) == 1 else good

        t.chat = chat
        return t.translate(src, ctx, lang), calls

    out, calls = run(bad)
    assert out == good and len(calls) == 2
    assert "背景信息" in calls[0] and "背景信息" not in calls[1]
    assert len(run(good)[1]) == 1
    assert len(run(bad, lang="en")[1]) == 1
    assert len(run(bad, hymt_ja_guard=False)[1]) == 1


def test_ja_model_auto_picks_by_vram(monkeypatch):
    """models.ja: auto：8GB（含）以下用 Sakura-1.5B，其他（和查不到顯示卡）用 7B；自己指定的不動（E139）。"""
    from live_translator import gpu
    from live_translator.config import resolve_ja_model

    auto = {"small_gpu_gb": 8, "small": "S", "large": "L"}
    for mb, want in [(8188, "S"), (6144, "S"), (10240, "L"), (16303, "L"), (0, "L")]:
        monkeypatch.setattr(gpu, "total_vram_mb", lambda mb=mb: mb)
        t = {"models": {"ja": "auto"}, "ja_auto": auto}
        resolve_ja_model(t)
        assert t["models"]["ja"] == want, mb
    t = {"models": {"ja": "my-model"}, "ja_auto": auto}
    resolve_ja_model(t)
    assert t["models"]["ja"] == "my-model"


def test_sakura_small_uses_official_prompt_and_guard(monkeypatch):
    """Sakura-1.5B：官方 v1.0 提示詞、前文用多輪對話（最多 2 句）；翻到前文就不帶前文重翻。"""
    from live_translator.translate.base import build_translator
    from live_translator.translate.sakura import SakuraSmallTranslator

    tr = build_translator({"provider": "ollama", "model": "sakura-1.5b-qwen2.5-v1.0:q8", "opencc": "s2twp"},
                          {"アルバム": "專輯"})
    assert isinstance(tr, SakuraSmallTranslator)
    ctx = [("一", "壹"), ("二", "贰"), ("今日は新しいゲームをやります", "今天要玩新的游戏喔大家一起来看")]
    m = tr._messages("アルバム出ます", ctx)
    assert [x["role"] for x in m] == ["system", "user", "assistant", "user", "assistant", "user"]
    assert "アルバム->专辑" in m[-1]["content"] and m[-1]["content"].endswith("アルバム出ます")
    assert "术语表" not in tr._messages("はい", ())[-1]["content"]
    calls = []

    def fake(messages, options=None):
        calls.append(len(messages))
        return "今天要玩新的游戏喔大家一起来看，对啊" if len(messages) > 2 else "对啊"

    monkeypatch.setattr(tr, "chat_messages", fake)
    assert tr.translate("そうだね", ctx) == "對啊"
    assert calls == [6, 2]
    assert tr.translate_batch(["そうだね", "うん"]) == ["對啊", "對啊"]

    # 長句只翻出幾個字 → 不帶前文重翻；沒照詞彙表翻 → 先把詞換成中文再翻
    long_src = "歌のライブに遊びに来てくれる人は、よろしくお願いします"
    monkeypatch.setattr(tr, "chat_messages", lambda m, options=None: "所以呢" if len(m) > 2 else "来看演唱会的人请多关照")
    assert tr.translate(long_src, ctx) == "來看演唱會的人請多關照"
    monkeypatch.setattr(tr, "chat_messages", lambda m, options=None: "没有专辑" if "专辑は" in m[-1]["content"] else "没有相簿")
    assert tr.translate("アルバムはない") == "沒有專輯"

    # 換成中文還是漏（長句黏在一起理解，C20）→ 在句末標點切開逐小句翻（E153）
    tr.glossary = {"パチパチ": "拍手"}

    def clause(m, options=None):
        src = m[-1]["content"]
        if "ありがとう" in src and "贈呈" in src:
            return "谢谢你送我人骨！要送人骨吗？"
        return "谢谢你拍手了！" if "ありがとう" in src else "要送人骨吗？"

    monkeypatch.setattr(tr, "chat_messages", clause)
    assert tr.translate("本日も人骨パチパチありがとう!人骨の贈呈ね!") == "謝謝你拍手了！要送人骨嗎？"
    monkeypatch.setattr(tr, "chat_messages", lambda m, options=None: "没有啪啪")
    assert tr.translate("パチパチない") == "沒有啪啪"  # 只有一小句：不切


def test_small_model_prepare_cleans_up(tmp_path, monkeypatch):
    """準備 1.5B：檔案核對不符就刪掉並回報失敗；沒有壓縮工具時不下載。"""
    import huggingface_hub

    from live_translator import small_model as sm

    work = tmp_path / "w"
    monkeypatch.setattr(sm, "find_ollama", lambda: None)
    assert sm.prepare(work) is False and not work.exists()

    def download(_repo, name, local_dir):
        f = local_dir / name
        f.write_bytes(b"bad")
        return str(f)

    monkeypatch.setattr(sm, "find_ollama", lambda: tmp_path / "ollama.exe")
    monkeypatch.setattr(sm, "find_quantizer", lambda _o: tmp_path / "q.exe")
    monkeypatch.setattr(sm.shutil, "disk_usage", lambda _p: type("D", (), {"free": 10**12})())
    monkeypatch.setattr(huggingface_hub, "hf_hub_download", download)
    assert sm.prepare(work) is False and not work.exists()


def test_hymt_small_uses_raw_prompt():
    """Hy-MT2-1.8B 在 Ollama 的對話範本是壞的：改用 raw 模式自己組官方格式（E66）。"""
    from live_translator.translate import build_translator

    sent = []

    class Resp:
        def __init__(self, data):
            self.data = data

        def raise_for_status(self):
            pass

        def json(self):
            return self.data

    class Client:
        def post(self, url, json=None, **kw):
            sent.append((url, json))
            return Resp({"response": "就在那一刻。"} if url.endswith("/api/generate")
                        else {"message": {"content": "就在那一刻。"}})

    small = build_translator({"provider": "ollama", "model": "hf.co/tencent/Hy-MT2-1.8B-GGUF:Q8_0",
                              "opencc": "s2twp"}, {})
    small.client = Client()
    assert small.translate("And that was the moment", lang="en") == "就在那一刻。"
    url, body = sent[-1]
    assert url.endswith("/api/generate") and body["raw"] is True
    assert body["prompt"].startswith("<｜hy_begin▁of▁sentence｜><｜hy_User｜>")
    assert body["prompt"].endswith("And that was the moment<｜hy_Assistant｜>")
    assert "<｜hy_EOT｜>" in body["options"]["stop"]

    big = build_translator({"provider": "ollama", "model": "hf.co/tencent/Hy-MT2-7B-GGUF:Q4_K_M",
                            "opencc": "s2twp"}, {})
    big.client = Client()
    big.translate("And that was the moment", lang="en")
    assert sent[-1][0].endswith("/api/chat")


def _run_recognizer(cfg, engine, blocks, want_finals=1, vad=None):
    import queue
    import time

    import numpy as np

    from live_translator.asr.streamer import StreamingRecognizer

    class FakeVad:
        threshold = 0.5

        def feed(self, chunk):
            return 1.0 if float(np.sqrt(np.mean(chunk ** 2))) > 0.05 else 0.0

        def reset(self):
            pass

    q: "queue.Queue[np.ndarray]" = queue.Queue()
    events = []
    r = StreamingRecognizer(cfg, q, events.append, engine)
    r.vad = vad or FakeVad()
    for b in blocks:
        q.put(b)
    r.start()
    deadline = time.time() + 10
    while time.time() < deadline and sum(e.state == "final" for e in events) < want_finals:
        time.sleep(0.05)
    r.stop()
    return [e for e in events if e.state == "final"]


def test_sparse_final_retried_without_prompt():
    """前文提示讓 Whisper 只寫出句尾時（I16），不給前文重聽、取比較完整的結果。"""
    import numpy as np

    class Eng:
        current_lang = "ja"
        calls = []

        def detect(self, audio):
            return "ja"

        def transcribe(self, audio, final, prompt=None, lang=None):
            if final:
                Eng.calls.append(prompt)
            return "最後だけ。" if prompt else "最初から最後まで全部ちゃんと聞き取れた長い文です。"

    sr = 16000
    loud = (np.random.default_rng(2).normal(0, 0.3, sr // 10)).astype(np.float32)
    quiet = np.zeros(sr // 10, np.float32)
    blocks = [loud] * 60 + [quiet] * 15
    cfg = {"prompt_seed": "例文。", "retry_sparse": True, "sparse_min_s": 5.0, "max_utterance_s": 30, "soft_max_s": 30,
           "sentence_cut": False}
    finals = _run_recognizer(cfg, Eng(), blocks)
    assert finals and finals[0].source.startswith("最初から")
    assert Eng.calls[:2] == ["例文。", None]
    Eng.calls.clear()
    finals = _run_recognizer({**cfg, "retry_sparse": False}, Eng(), blocks)
    assert finals[0].source == "最後だけ。" and Eng.calls == ["例文。"]


def test_end_threshold_splits_on_soft_pause():
    """連續偵測：句間停頓時「開始說話」機率仍偏高，另用 end_threshold／keep 判斷說完（E63）。"""
    import numpy as np

    class Eng:
        current_lang = "ja"

        def detect(self, audio):
            return "ja"

        def transcribe(self, audio, final, prompt=None, lang=None):
            return "テストです。"

    class SoftVad:
        """說話時機率 1；停頓時最高機率 0.6（超過 0.5），但最後一個視窗只有 0.3。"""
        threshold = 0.5

        def __init__(self, end_threshold):
            self.end_threshold = end_threshold
            self.keep = 0.0

        def feed(self, chunk):
            loud = float(np.sqrt(np.mean(chunk ** 2))) > 0.05
            self.keep = 1.0 if loud else 0.3
            return 1.0 if loud else 0.6

        def reset(self):
            pass

    sr = 16000
    loud = (np.random.default_rng(3).normal(0, 0.3, sr // 10)).astype(np.float32)
    quiet = np.zeros(sr // 10, np.float32)
    blocks = [loud] * 15 + [quiet] * 9 + [loud] * 15 + [quiet] * 12
    cfg = {"max_utterance_s": 30, "soft_max_s": 30, "sentence_cut": False}
    assert len(_run_recognizer(cfg, Eng(), blocks, want_finals=2, vad=SoftVad(0.8))) == 2
    assert len(_run_recognizer(cfg, Eng(), blocks, want_finals=2, vad=SoftVad(0.25))) == 1


def test_streaming_vad_keep_modes():
    import importlib.util

    import numpy as np
    import pytest

    if importlib.util.find_spec("silero_vad") is None:
        pytest.skip("沒有安裝 silero-vad")
    from live_translator.asr.vad import StreamingSpeechDetector

    d = StreamingSpeechDetector(end_threshold=0.8, keep="last")
    assert d.end_threshold == 0.8 and d.threshold == 0.5
    x = (np.random.default_rng(0).normal(0, 0.01, 1600)).astype(np.float32)
    p = d.feed(x)
    assert 0.0 <= d.keep <= p <= 1.0
    assert StreamingSpeechDetector().end_threshold == 0.5


def test_glossary_hotwords_switch():
    from live_translator.config import glossary_hotwords

    g = {"白玖ウタノ": "白玖ウタノ", "Universe": "宇宙", "公演": "公演"}
    assert glossary_hotwords({}, g) == ["白玖ウタノ", "公演"]
    assert glossary_hotwords({"glossary_hotwords": False}, g) == []


def test_auto_glossary_translate_terms(tmp_path):
    """自動詞彙表的 translate_terms：給翻譯用，但不當辨識提示詞（E77）。"""
    from live_translator.config import glossary_hotwords, load_glossary

    auto = tmp_path / "auto.yaml"
    auto.write_text("terms:\n  白玖ウタノ: 白玖ウタノ\ntranslate_terms:\n  通訳: 口譯\n  身バレ: 身分曝光\n",
                    encoding="utf-8")
    g = load_glossary(None, auto)
    assert g == {"通訳": "口譯", "身バレ": "身分曝光", "白玖ウタノ": "白玖ウタノ"}
    assert glossary_hotwords({}, g, auto) == ["白玖ウタノ"]
    # 使用者詞彙表把同一個詞改了譯文：以使用者為準，照常當提示詞
    g["通訳"] = "翻譯"
    assert glossary_hotwords({}, g, auto) == ["通訳", "白玖ウタノ"]


def test_cer_ops_splits_error_types():
    """評分：拆成錯字／漏字／多字；剪輯字幕當答案時看「漏聽＋聽錯」(S+D)/N。"""
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    from eval_asr import cer, cer_ops

    assert cer_ops("あいうえおかき", "あいXえおく") == (2, 0, 1, 6)
    assert cer_ops("あいう", "あいうえお") == (0, 2, 0, 5)
    s, d, i, n = cer_ops("今日は大阪弁でしゃべってないじゃん雨", "今日は雨")
    assert (s, d) == (0, 0) and i > 0 and abs(cer("今日は大阪弁でしゃべってないじゃん雨", "今日は雨") - i / n) < 1e-9


def test_append_meta_records_tab_title(tmp_path):
    """錄音旁的 .meta.json 記下聽譯的分頁標題與當時的錄音秒數（夜間分析分辨主播用）。"""
    import json

    from live_translator.app import append_meta

    pcm = tmp_path / "live-20261125-010000.pcm"
    with open(pcm, "ab", buffering=0) as rec:
        append_meta(rec, "【歌枠】テスト配信")
        rec.write(b"\0" * 32000 * 2)          # 2 秒
        append_meta(rec, "別の配信")
        append_meta(rec, "")                   # 沒有標題不記
    data = json.loads(pcm.with_suffix(".meta.json").read_text(encoding="utf-8"))
    assert [d["title"] for d in data] == ["【歌枠】テスト配信", "別の配信"]
    assert data[0]["t"] == 0 and data[1]["t"] == 2.0
    append_meta(None, "x")                     # 沒有錄音時不出錯


def test_analyze_logs_finds_missed_and_katakana():
    """夜間錄音分析：精聽有、即時沒有的句子算可能漏聽；片假名詞差一個字也要抓到。"""
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tuning" / "nightly"))
    from analyze_logs import align

    from live_translator.refine import Line

    live = [Line(0, 2, "今日はゲームをします。"), Line(10, 12, "ありがとう。"), Line(13, 14, "アオちゃん来た。")]
    ref = [Line(0, 2, "今日はゲームをします。"), Line(4, 7, "スーパーチャットありがとうございます。"),
           Line(10, 12, "ありがとう。"), Line(13, 14, "アオイちゃん来た。")]
    matched, total, diffs, terms, _, _ = align(live, ref)
    assert matched[1] == 0 and total[1] > 5          # 整句漏聽
    assert [(t[3], t[4]) for t in terms] == [("アオ", "アオイ")]


def test_auto_glossary_merged_user_wins(tmp_path):
    """自動詞彙表和使用者詞彙表合併：同一個詞以使用者的為準；auto 設 false 就不讀。"""
    from live_translator.config import load_corrections, load_glossary

    user = tmp_path / "g.yaml"
    user.write_text("terms:\n  ウタノ: 白玖歌乃\ncorrections:\n  生理券: 整理券\n", encoding="utf-8")
    auto = tmp_path / "auto.yaml"
    auto.write_text("terms:\n  ウタノ: 歌乃\n  スパチャ: SC\ncorrections:\n  当社費: 当社比\n  生理券: 生理劵\n",
                    encoding="utf-8")
    assert load_glossary(user, auto) == {"ウタノ": "白玖歌乃", "スパチャ": "SC"}
    assert dict(load_corrections(user, auto)) == {"生理券": "整理券", "当社費": "当社比"}
    assert load_glossary(user, False) == {"ウタノ": "白玖歌乃"}
    assert load_glossary(None, auto) == {"ウタノ": "歌乃", "スパチャ": "SC"}


def test_ocr_ref_line_rules():
    """OCR 答案工具：句尾裝飾雜字去掉、被打斷的同一句合併、逐字跳出的字幕算同一句、看板（出現很多次）排除。"""
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tuning" / "ocr_ref"))
    from make_ref import _same_line, clean, drop_overlays, merge_repeats

    assert clean("そのバイキングで…へく") == "そのバイキングで…"
    assert clean("一連の流れが!!へ") == "一連の流れが!!"
    assert clean("・古参の正社員") == "古参の正社員"
    assert clean("行く") == "行く"          # 一般的「く」結尾不能去掉
    assert _same_line("課長に", "課長に告げ口すんだわ")
    assert not _same_line("課長の勝ちよ", "単体で強い")
    lines = [{"start": 0.0, "end": 2.0, "text": "その人ん家遊びに", "conf": 0.9},
             {"start": 2.5, "end": 4.0, "text": "その人ん家遊びに行った時に", "conf": 0.95},
             {"start": 9.0, "end": 10.0, "text": "単体で強い", "conf": 0.99}]
    merged = merge_repeats(lines)
    assert [(m["start"], m["end"], m["text"]) for m in merged] == [
        (0.0, 4.0, "その人ん家遊びに行った時に"), (9.0, 10.0, "単体で強い")]
    board = [{"start": float(k * 10), "end": k * 10 + 1.0, "text": t, "conf": 0.9}
             for k, t in enumerate(["パラレルストーリー", "ハラレルストーリー", "パラレルスト", "パラレルストーリ",
                                    "パフレルストーリー", "課長の勝ちよ"])]
    assert [b["text"] for b in drop_overlays(board)] == ["課長の勝ちよ"]


def test_ocr_ref_fill_mask_and_line():
    """綜藝字幕「淺色字＋深色描邊」：取被描邊圍住的填色；字幕那一行旁邊的小雜點、會動的區塊不收。"""
    import sys
    from pathlib import Path

    import numpy as np

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tuning" / "ocr_ref"))
    from make_ref import fill_mask, text_line

    img = np.full((60, 300, 3), 90, np.uint8)            # 中等亮度背景
    for k in range(4):                                     # 4 個「字」：深色描邊圍住白色填色
        x = 20 + k * 50
        img[10:50, x:x + 40] = 20
        img[14:46, x + 4:x + 36] = 250
    img[20:30, 260:290] = 20                               # 右邊一個會動的區塊（例：Live2D 衣服）
    img[22:28, 262:288] = 250
    m = fill_mask(img, "dark", 130)
    assert m[30, 40] and not m[5, 5] and not m[12, 22]     # 填色是、背景和描邊不是
    still = np.ones(m.shape, bool)
    still[:, 250:] = False
    box = text_line(m, 12, still)
    assert box is not None
    y0, y1, x0, x1, sel = box
    assert 20 <= x0 <= 26 and 200 <= x1 <= 210                 # 只到第 4 個字，會動的區塊不收
    assert not sel[:, 250:].any()


def test_ocr_ref_fill_mask_blue_box():
    """藍底白字（沒有描邊）：HSV 的亮度分不出來，要用灰階。"""
    import sys
    from pathlib import Path

    import numpy as np

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tuning" / "ocr_ref"))
    from make_ref import fill_mask

    img = np.full((60, 200, 3), 200, np.uint8)     # 明亮的背景
    img[5:55, 10:190] = (20, 40, 230)          # 藍色底框
    img[15:45, 30:60] = 255                     # 白字
    assert not fill_mask(img, "dark", 130)[30, 45]
    assert fill_mask(img, "dark", 110, gray=True)[30, 45]


def test_refine_stuck_spans():
    """精聽卡住：同一句短句每 30 秒出現一次不算內容，有內容的句子之間空太久就要重聽。"""
    from live_translator.refine import Line, stuck_spans

    lines = [Line(0, 2, "今日はね"), Line(3, 5, "言ってないだっけ"), Line(6, 7, "んんん"),
             Line(36, 37, "んんん"), Line(66, 67, "んんん"), Line(96, 100, "ねえ、もうなんか大きくなって")]
    assert stuck_spans(lines, 110) == [(5, 96)]
    assert stuck_spans(lines[:2] + lines[-1:], 110) == [(5, 96)]
    assert stuck_spans([Line(0, 10, "あいうえおかきくけこ")], 25) == []


def test_refine_stuck_spans_repeat_loop():
    """精聽卡住的另一種樣子：同一句長句每秒重複一次。"""
    from live_translator.refine import Line, stuck_spans

    lines = [Line(0, 2, "今地下室見たらさ")] + [Line(5 + k, 6 + k, "なんかね外側もあるし") for k in range(40)] + \
        [Line(50, 52, "反射式とか対流式とかあるんだ")]
    assert stuck_spans(lines, 60) == [(2, 50)]


def test_refine_live_gaps():
    """即時有內容、精聽同一段沒有字的時段才算漏聽；精聽有聽到、即時太短（語助詞）都不算；相鄰的合併。"""
    from live_translator.refine import Line, live_gaps

    refined = [Line(0, 3, "今日はよろしくお願いします"), Line(20, 23, "ありがとうございました")]
    live = [Line(0.2, 3.0, "今日はよろしくお願いします"),     # 精聽有
            Line(8.0, 10.0, "一応ねちょこちょこやってる"),    # 精聽沒有
            Line(10.5, 12.0, "切りに行くんだけど"),           # 緊接著，合併
            Line(15.0, 15.5, "うん"),                         # 太短
            Line(20.1, 22.9, "ありがとうございました")]
    assert live_gaps(refined, live) == [(8.0, 12.0)]
    assert live_gaps(refined + [Line(8, 12, "一応ねちょこちょこやってる切りに行く")], live) == []


def test_refine_fill_skips_shouts():
    """補漏聽時不補叫聲（人工字幕不寫，補了只會多字）。"""
    from live_translator.refine import _shout

    assert all(_shout(t) for t in ["わー", "ウォーウォー", "イテテテテ", "ウホホホ"])
    assert not any(_shout(t) for t in ["全然違う", "違うよー", "こっちだ", "エヴィバーディー"])


def test_refine_collapse_repeats():
    """精聽同一句長句連續吐好幾次只留第一句；短句（口號）和不連續的重複不動。"""
    from live_translator.refine import Line, collapse_repeats

    loop = [Line(1188.7 + k, 1189.7 + k, "寝て起きたら直ってるかな?") for k in range(14)]
    lines = [Line(1187.7, 1188.7, "嬉しい")] + loop + [Line(1205, 1206, "よし"), Line(1210, 1212, "寝て起きたら直ってるかな?")]
    out = collapse_repeats(lines)
    assert [ln.source for ln in out] == ["嬉しい", "寝て起きたら直ってるかな?", "よし", "寝て起きたら直ってるかな?"]
    assert out[1].start == 1188.7
    chant = [Line(k, k + 1, "がんばれ！") for k in range(5)]
    assert collapse_repeats(chant) == chant
    # 11-29 直播真的連說 3 次（即時字幕也聽到 3 句），不能合掉
    three = [Line(1078.1, 1080.2, "大丈夫ですか?"), Line(1080.2, 1082.6, "大丈夫ですか?"), Line(1083.8, 1086.2, "大丈夫ですか?")]
    assert collapse_repeats(three) == three


def test_quality_hymt_context_leak():
    """英文（Hy-MT2）把前文一起翻進來：「【背景資訊】」字樣、或譯文長度遠超過原文，都要重翻；正常長度、日文原文不算。"""
    from live_translator.translate.quality import problems

    assert problems("【背景資訊】 “心理恐怖警報！”", "that there is nothing scarier in this world") == ["leak"]
    long_out = "他的嬰兒照片，他嬰兒照片的畫作。我觀看影片，學習如何為哈利製作自制的愛情圖騰，比如一個燈罩"
    assert problems(long_out, "or a key ring that states the exact time of his birth.") == ["leak"]
    assert problems("或者是一個刻有他出生確切時間的鑰匙扣。", "or a key ring that states the exact time of his birth.") == []
    assert problems("謝謝大家今天來看直播，明天也請多多指教，晚安了各位觀眾", "ありがとう") == []


def test_extension_outdated():
    """舊版擴充功能（沒送版本或版本較舊）要提醒使用者重新載入（11-25：Chrome 沒重讀檔案，影片上又出現即時字幕）。"""
    import json
    from pathlib import Path

    from live_translator.server.ws import EXTENSION_VERSION, extension_outdated

    assert extension_outdated("") and extension_outdated(None)
    assert extension_outdated("0.1.0", "0.2.0")
    assert not extension_outdated("0.2.0", "0.2.0") and not extension_outdated("0.10.0", "0.2.0")
    manifest = json.loads((Path(__file__).resolve().parent.parent / "extension" / "manifest.json").read_text(encoding="utf-8"))
    assert not extension_outdated(manifest["version"]), "manifest.json 的版本要和 EXTENSION_VERSION 一致或更新"
    # 11-30 起 manifest 版本跟著 VERSION（每次發版都變）；EXTENSION_VERSION 是「最低需求」（上一行：不能比 manifest 新），
    # 只在擴充功能行為改變時調高
    assert EXTENSION_VERSION


def test_capture_version():
    """聲音連線（offscreen）不送 hello：要用訊息自帶或背景頁回報的版本，不能誤判成舊版（11-26 使用者回報）。"""
    from live_translator.server.ws import capture_version, extension_outdated

    assert capture_version("0.2.0", None, []) == "0.2.0"
    assert capture_version(None, "0.2.0", []) == "0.2.0"
    assert capture_version(None, None, ["", "0.1.0", "0.2.0"]) == "0.2.0"
    assert not extension_outdated(capture_version(None, None, ["0.2.0"]), "0.2.0")
    assert extension_outdated(capture_version(None, None, []))   # 真的舊版：哪裡都沒有版本


def test_names_keep_placeholder():
    """詞彙表「保留原文」的假名人名：翻譯前換成羅馬字佔位，翻完換回（Sakura 會把 ウタノ 音譯成 烏塔諾，I17）。"""
    from live_translator.translate.names import keep_names, protect, restore, romaji

    assert romaji("ウタノ") == "UTANO" and romaji("ゆに") == "YUNI" and romaji("キャッチ") == "KYACCHI"
    g = {"ウタノ": "ウタノ", "ウタノコ": "ウタノコ（粉絲）", "白玖ウタノ": "白玖ウタノ", "配信": "直播", "スパチャ": "SC"}
    names = keep_names(g)
    assert [k for k, _p, _v in names] == ["ウタノコ", "ウタノ"]   # 長的在前；有漢字、譯文沒有假名的不處理
    text, used = protect("ハロー ウタノ、ウタノコのみんな、ウタノンです", names)
    assert text == "ハロー UTANO、UTANOKOのみんな、ウタノンです"   # 前後緊接片假名（ウタノン）不換
    assert restore("哈囉，Utano，UTANOKO的大家", used) == "哈囉，ウタノ，ウタノコ（粉絲）的大家"


def test_worker_partial_translation():
    """長句還沒講完先翻暫定譯文；短句不翻；定稿後不再發暫定譯文（I17 速度）。"""
    from live_translator.events import SubtitleEvent
    from live_translator.translate.worker import TranslationWorker

    class Fake:
        glossary = {}

        def translate(self, text, context=(), lang="ja"):
            return "譯文" + str(len(text))

    out = []
    w = TranslationWorker(Fake(), out.append, partial_translate_s=3.0, partial_min_chars=4)
    w.submit_partial(SubtitleEvent(1, "partial", "みじかいです", start=0.0, end=1.0, lang="ja"))
    w._translate_partial()
    assert out == []                                         # 不到 3 秒不翻
    w.submit_partial(SubtitleEvent(1, "partial", "今日はね台湾のお話をします", start=0.0, end=3.5, lang="ja"))
    w._translate_partial()
    assert len(out) == 1 and out[0].state == "partial" and out[0].target.startswith("譯文")
    w.submit_partial(SubtitleEvent(1, "partial", "今日はね台湾のお話をしますね", start=0.0, end=3.9, lang="ja"))
    w._translate_partial()
    assert len(out) == 1                                     # 只多 1 個字，不重翻
    w.submit(SubtitleEvent(1, "final", "今日はね台湾のお話をしますよ。いっぱい", start=0.0, end=5.0, lang="ja"))
    w.submit_partial(SubtitleEvent(1, "partial", "今日はね台湾のお話をしますよ。いっぱいいっぱい", start=0.0, end=6.0, lang="ja"))
    w._translate_partial()
    assert len(out) == 1                                     # 已定稿：不再發暫定譯文
    off = TranslationWorker(Fake(), out.append)              # 預設關閉
    off.submit_partial(SubtitleEvent(2, "partial", "今日はね台湾のお話をします", start=0.0, end=9.0, lang="ja"))
    assert off._partial is None

    # 暫定譯文另用一個模型（translate.partial_model）：暫定用小模型，定稿仍用原本的
    class Small(Fake):
        def translate(self, text, context=(), lang="ja"):
            return "快譯" + str(len(text))

    out2 = []
    w2 = TranslationWorker(Fake(), out2.append, partial_translate_s=3.0, partial_min_chars=4, partial_translator=Small())
    w2.submit_partial(SubtitleEvent(3, "partial", "今日はね台湾のお話をします", start=0.0, end=3.5, lang="ja"))
    w2._translate_partial()
    assert out2[-1].target.startswith("快譯")
    assert w2._translate([SubtitleEvent(3, "final", "今日はね台湾のお話をします。", start=0, end=4, lang="ja")])[-1].target.startswith("譯文")

    from live_translator.translate import build_partial_translator

    assert build_partial_translator({"model": "x", "partial_model": ""}, {}) is None
    t = build_partial_translator({"model": "x", "models": {"ja": "sakura"}, "partial_model": "hf.co/tencent/Hy-MT2-1.8B-GGUF:Q8_0"}, {})
    assert type(t).__name__ == "HyMTTranslator"


def test_overlay_partial_translation():
    """浮動視窗：暫定譯文灰色顯示、辨識中的字更新時保留；晚到的暫定譯文不能蓋掉定稿（E75）。"""
    import os

    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication

    from live_translator.config import load_config
    from live_translator.events import SubtitleEvent as E
    from live_translator.overlay.window import OverlayWindow

    app = QApplication.instance() or QApplication([])  # noqa: F841
    w = OverlayWindow(load_config().overlay)

    def rows():
        return [(s.text(), t.text() if not t.isHidden() else "") for s, t in w.labels if not s.isHidden()]

    w._on_event(E(1, "partial", "今日はね台湾のお話を", "今天要聊台灣的事", 0, 3.5))
    w._on_event(E(1, "partial", "今日はね台湾のお話をします", start=0, end=4.0))
    assert rows() == [("今日はね台湾のお話をします", "今天要聊台灣的事")]
    w._on_event(E(1, "final", "今日はね台湾のお話をします。", start=0, end=4.2))
    w._on_event(E(1, "partial", "今日はね台湾のお話", "晚到的暫定", 0, 3.9))
    assert rows() == [("今日はね台湾のお話をします。", "…")]
    w._on_event(E(1, "translated", "今日はね台湾のお話をします。", "今天來聊台灣的事。", 0, 4.2))
    assert rows() == [("今日はね台湾のお話をします。", "今天來聊台灣的事。")]


def test_video_subs_stop_when_switched(monkeypatch):
    """換影片後，前一部還在翻的影片字幕要停掉，新影片才不用排隊等（11-26 使用者回報：3130 句的直播翻到一半，換影片一直沒字幕）。"""
    import asyncio
    import json

    import live_translator.subtitles.youtube as yt
    from live_translator.server.ws import WSServer

    calls = []

    def fake_translate_video(vid, translator, model_name, on_progress=None, use_cache=True, position=None, check=None):
        calls.append(vid)
        for i in range(1, 101):
            if vid == "AAAAAAAAAAA" and i == 3:
                srv._want_video[ws] = "BBBBBBBBBBB"   # 使用者換影片
            on_progress(i, 100, [])
        return []

    monkeypatch.setattr(yt, "translate_video", fake_translate_video)

    class FakeWS:
        def __init__(self):
            self.sent = []

        async def send(self, data):
            self.sent.append(json.loads(data))

    srv = WSServer("127.0.0.1", 0, lambda: {}, translator=object(), model_name="m")
    ws = FakeWS()

    async def run():
        srv.loop = asyncio.get_running_loop()
        srv._want_video[ws] = "AAAAAAAAAAA"
        await srv._load_video(ws, "AAAAAAAAAAA")
        await srv._load_video(ws, "BBBBBBBBBBB")
        await asyncio.sleep(0.05)

    asyncio.run(run())
    done = [m for m in ws.sent if m.get("type") == "video_cues"]
    assert calls == ["AAAAAAAAAAA", "BBBBBBBBBBB"]
    assert max(m["done"] for m in done if m["video_id"] == "BBBBBBBBBBB")   # 新影片翻完
    assert not any(m["done"] for m in done if m["video_id"] == "AAAAAAAAAAA")   # 舊的中途停了
    assert len([m for m in done if m["video_id"] == "AAAAAAAAAAA"]) == 2


def test_video_subs_resume_and_seek(tmp_path, monkeypatch):
    """影片字幕：從播放位置開始翻、翻到一半的進度存起來下次接著翻、模型出錯不整部放棄（11-26 使用者要求）。"""
    import live_translator.subtitles.youtube as yt
    from live_translator.subtitles.formats import Cue

    monkeypatch.setattr(yt, "CACHE_DIR", tmp_path)
    cues = [Cue(float(i), float(i) + 1, f"句{i}") for i in range(10)]
    monkeypatch.setattr(yt, "fetch_subtitles", lambda vid: ([Cue(c.start, c.end, c.source) for c in cues], "ja-orig", False, "ja"))

    # 從第 6 秒開始翻，翻到最後再回頭補前面
    assert yt.batch_order(cues, 2, 6.5) == [6, 8, 0, 2, 4]
    assert yt.batch_order(cues, 2, None) == [0, 2, 4, 6, 8]

    order = []

    class Tr:
        def translate_batch(self, lines, ctx, lang):
            order.append(lines[0])
            if lines[0] == "句4":
                raise RuntimeError("Ollama 500")
            return [ln + "譯" for ln in lines]

        def translate(self, line, ctx, lang):
            if line == "句4":
                raise RuntimeError("Ollama 500")
            return line + "單"

    class Stop(Exception):
        pass

    def stop_after_two(done, total, chunk):
        if done >= 4:
            raise Stop

    try:
        yt.translate_video("AAAAAAAAAAA", Tr(), "m", on_progress=stop_after_two, position=lambda: 6.5, batch_size=2)
    except Stop:
        pass
    assert order == ["句6", "句8"]   # 從播放位置開始
    data = yt._read_cache("AAAAAAAAAAA", "m")
    assert data["complete"] is False and sum(1 for c in data["cues"] if c["target"]) == 4   # 中途停下也有存

    got = []
    out = yt.translate_video("AAAAAAAAAAA", Tr(), "m", on_progress=lambda d, t, ch: got.append(d), batch_size=2)
    assert got[0] == 4   # 一開始先送已翻好的
    assert [c.target for c in out][:6] == ["句0譯", "句1譯", "句2譯", "句3譯", "", "句5單"]   # 句4 失敗跳過，其他照翻
    assert yt._read_cache("AAAAAAAAAAA", "m")["complete"] is False   # 有沒翻成功的，下次再補
    assert yt.load_cache("AAAAAAAAAAA", "m") is None
    assert yt.clear_cache("AAAAAAAAAAA", "m") and yt._read_cache("AAAAAAAAAAA", "m") is None


def test_sakura_strip_prompt_leak():
    """Sakura 偶爾把提示詞接在譯文後面，要切掉（11-26 使用者回報）。"""
    from live_translator.translate.sakura import strip_leak

    assert strip_leak("毕竟有可能会变成这样嘛。[笑] 参考以下术语表（可为空，格式为src->dst #备注）： 事故") == "毕竟有可能会变成这样嘛。"
    assert strip_leak("参考以下术语表（可为空，格式为src->dst #备注）：") == ""
    assert strip_leak("[笑]真好笑") == "[笑]真好笑" and strip_leak("谢谢大家") == "谢谢大家"



def test_video_subs_empty_translation_is_done(tmp_path, monkeypatch):
    """只有「。」「あの」的句子翻出來是空的：算翻好，不要每次「繼續翻譯」都重翻、一直顯示沒翻成功（11-26 使用者回報）。"""
    import live_translator.subtitles.youtube as yt
    from live_translator.subtitles.formats import Cue

    monkeypatch.setattr(yt, "CACHE_DIR", tmp_path)
    monkeypatch.setattr(yt, "fetch_subtitles", lambda vid: ([Cue(0, 1, "こんにちは"), Cue(1, 2, "。"), Cue(2, 3, "あの")], "ja-orig", False, "ja"))
    calls = []

    class Tr:
        def translate_batch(self, lines, ctx, lang):
            calls.append(list(lines))
            return ["你好" if ln == "こんにちは" else "" for ln in lines]

    got = []
    yt.translate_video("AAAAAAAAAAA", Tr(), "m", on_progress=lambda d, t, ch: got.append((d, t)))
    assert got[-1] == (3, 3) and yt._read_cache("AAAAAAAAAAA", "m")["complete"] is True
    yt.translate_video("AAAAAAAAAAA", Tr(), "m")
    assert len(calls) == 1   # 第二次直接用快取，不重翻


def test_overlay_visibility_modes():
    """桌面字幕視窗：預設只在聽譯時顯示（只看影片字幕翻譯時不擋畫面，11-26 使用者要求）。"""
    from live_translator.overlay.window import VISIBILITY, should_show

    assert set(VISIBILITY) == {"auto", "always", "hidden"}
    assert should_show("auto", None) and should_show("auto", True) and not should_show("auto", False)
    assert should_show("always", False) and not should_show("hidden", True)
    # 沒人說話（idle）：auto 先藏、always 照常顯示（11-30，參考知了 Cicada）
    assert not should_show("auto", True, idle=True) and should_show("always", True, idle=True)


def test_overlay_idle_hide_and_hover():
    """浮動視窗：聽譯中一段時間沒有字幕就藏起來，新字幕進來再出現；看舊字幕時不藏。滑鼠移上去預設不變淡。"""
    import os

    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication

    from live_translator.config import load_config
    from live_translator.events import SubtitleEvent as E
    from live_translator.overlay.window import OverlayWindow, set_capture_hidden

    app = QApplication.instance() or QApplication([])  # noqa: F841
    cfg = load_config().overlay
    w = OverlayWindow(cfg)
    w.visibility, w.idle_hide_sec = "auto", 8   # 不經過選單切換，避免寫進使用者的設定
    w._on_listening(True)
    assert w.should_show() and w._idle_timer.isActive()
    w._on_idle()
    assert w.idle and not w.should_show()
    w._on_event(E(1, "partial", "こんにちは", start=0, end=1))
    assert not w.idle and w.should_show()
    w.scroll = 1   # 正在看舊字幕：時間到也不藏
    w._on_idle()
    assert not w.idle
    assert w.hover_opacity == float(cfg.get("hover_opacity", 1.0)) == 1   # 12-09 預設不變淡
    assert set_capture_hidden(0, True) is False   # 沒有視窗代號時不會出錯


def test_records_viewer(tmp_path):
    """直播紀錄：列出每一場（.refined 不算）、依時間找分頁標題、匯出、點句子找播放位置；介面能建立、切換顯示（11-30）。"""
    import json
    import os

    from live_translator.overlay.records import (clean_title, export_text, line_at, list_sessions,
                                                 title_at)
    from live_translator.refine import read_live_srt

    srt = tmp_path / "live-20261130-120000.srt"
    srt.write_text("1\n00:00:01,000 --> 00:00:03,000\n大家好\nこんにちは\n\n"
                   "2\n00:01:05,000 --> 00:01:08,500\n謝謝\nありがとう\n\n", encoding="utf-8")
    (tmp_path / "live-20261130-120000.refined.srt").write_text("1\n00:00:01,000 --> 00:00:02,000\n精聽\n\n", encoding="utf-8")
    (tmp_path / "live-20261130-120000.pcm").write_bytes(b"\0" * 32000)
    (tmp_path / "live-20261130-120000.meta.json").write_text(json.dumps(
        [{"t": 0, "title": "(4) 【歌枠】歌回 - YouTube"}, {"t": 60, "title": "雜談"}], ensure_ascii=False), encoding="utf-8")
    (tmp_path / "live-20261129-090000.srt").write_text("1\n00:00:00,000 --> 00:00:01,000\n舊的\n古い\n\n", encoding="utf-8")

    ss = list_sessions(tmp_path)
    assert [s.srt.name for s in ss] == ["live-20261130-120000.srt", "live-20261129-090000.srt"]
    assert ss[0].pcm is not None and ss[1].pcm is None and ss[0].count == 2 and ss[0].duration == 68.5
    assert clean_title("(4) 【歌枠】歌回 - YouTube") == "【歌枠】歌回"
    assert title_at(ss[0].titles, 10) == "【歌枠】歌回" and title_at(ss[0].titles, 70) == "雜談"
    lines = read_live_srt(srt)
    assert line_at(lines, 0.5) == -1 and line_at(lines, 2) == 0 and line_at(lines, 30) == 0 and line_at(lines, 66) == 1
    assert "大家好\nこんにちは" in export_text(lines, "both", "srt")
    assert "こんにちは" not in export_text(lines, "target", "srt")
    assert export_text(lines, "source", "txt").startswith("[00:01] こんにちは")

    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication

    from live_translator.overlay.records import RecordsWindow

    app = QApplication.instance() or QApplication([])  # noqa: F841
    w = RecordsWindow(tmp_path)
    assert w.session_list.count() == 2
    assert w.btn_refined.isChecked() and len(w.rows) == 1   # 有精聽版：先顯示精聽版
    assert w.btn_refine.isHidden()                          # 已經精聽過，不再顯示「精聽這一場」
    w.btn_refined.setChecked(False)                         # 切回即時字幕
    assert len(w.rows) == 2
    assert w.line_list.count() == 4          # 兩句＋兩個影片標題列
    w.session_list.setCurrentRow(1)          # 沒有錄音的場次：不能精聽
    assert w.btn_refine.isHidden() and w.btn_refined.isHidden()
    w.mode = "target"                        # 不經過按鈕，避免寫進使用者的設定
    w._render()
    assert len(w.rows) == 1                  # 第二場只有一句
    w.player.stop()


def test_onboarding(tmp_path):
    """第一次使用的引導：沒看過、沒有紀錄才出現；連線、聽譯、第一句字幕依序打勾；可以前後切換頁面（11-30）。"""
    import os

    from live_translator.overlay.onboarding import STEPS, should_onboard, step_checks

    assert should_onboard({}, tmp_path)
    assert not should_onboard({"onboarded": True}, tmp_path)
    (tmp_path / "live-20261130-120000.srt").write_text("", encoding="utf-8")
    assert not should_onboard({}, tmp_path)                 # 舊使用者（已有紀錄）不打擾
    assert step_checks({}, False, False) == {"loaded": False, "extension": False, "capturing": False, "subtitle": False}
    assert all(step_checks({"live": True, "capturing": True}, True, True).values())

    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication

    from live_translator.events import SubtitleEvent as E
    from live_translator.overlay.onboarding import OnboardingWindow

    app = QApplication.instance() or QApplication([])
    st, done = {"live": True}, []
    w = OnboardingWindow(lambda: st, lambda: False, overlay=None, on_done=lambda: done.append(1))
    assert w.pages.count() == len(STEPS) and not w.btn_back.isVisible()
    assert w.checks["loaded"].text().startswith("√") and w.checks["extension"].text().startswith("○")
    w.push(E(1, "translated", "こんにちは", "你好", 0, 1))
    app.processEvents()
    assert w.got_subtitle and w.prev_tgt.text() == "你好" and w.checks["subtitle"].text().startswith("√")
    for _ in range(len(STEPS)):
        w._next()
    assert done == [1]                                       # 最後一頁按「完成」


def test_version_and_update_check(tmp_path, monkeypatch):
    """版本號只有一個（VERSION＝擴充功能＝程式）；檢查新版：repo 空白不查、一天只查一次、比較版本（11-30）。"""
    import json

    import live_translator
    import live_translator.user_state as us
    from live_translator.config import ROOT
    from live_translator.updates import check_in_background, due_today, is_newer, parse_version

    version = (ROOT / "VERSION").read_text(encoding="utf-8").strip()
    assert live_translator.__version__ == version
    assert json.loads((ROOT / "extension" / "manifest.json").read_text(encoding="utf-8"))["version"] == version
    import yaml
    default_repo = yaml.safe_load((ROOT / "config.example.yaml").read_text(encoding="utf-8"))["update"]["repo"]
    assert "/" in default_repo   # 發給朋友的安裝包要填好專案，才收得到新版通知（12-07）

    assert parse_version("v0.3.10") == (0, 3, 10) and parse_version("0.3.0-beta") == (0, 3, 0)
    assert is_newer("v0.4.0", "0.3.9") and is_newer("0.3.10", "0.3.9")
    assert not is_newer("0.3.0", "0.3.0") and not is_newer("", "0.3.0") and not is_newer("latest", "0.3.0")
    assert due_today({}, "2026-11-30") and not due_today({"update_checked": "2026-11-30"}, "2026-11-30")

    monkeypatch.setattr(us, "PATH", tmp_path / "user_state.json")   # 不動使用者的 user_state.json
    calls, got = [], []

    def fake(repo):
        calls.append(repo)
        return "v99.0.0", "https://example.invalid/release"

    assert check_in_background({"check": True, "repo": ""}, got.append, fake) is None
    assert check_in_background({"check": False, "repo": "a/b"}, got.append, fake) is None
    t = check_in_background({"check": True, "repo": "a/b"}, lambda v, u: got.append((v, u)), fake)
    t.join(5)
    assert calls == ["a/b"] and got == [("99.0.0", "https://example.invalid/release")]
    assert check_in_background({"check": True, "repo": "a/b"}, got.append, fake) is None   # 今天查過了


def test_trim_ollama_log(tmp_path, monkeypatch):
    """Ollama 的紀錄檔超過上限就清空（server.log 清成 0、舊的刪掉），沒超過不動（11-26：長到 3.6GB）。"""
    import live_translator.translate.ollama as ol

    (tmp_path / "server.log").write_bytes(b"x" * 3000)
    (tmp_path / "server-1.log").write_bytes(b"x" * 3000)
    (tmp_path / "small.log").write_bytes(b"x" * 10)
    monkeypatch.setattr(ol, "ollama_log_files", lambda: sorted(tmp_path.glob("server*.log")))
    assert ol.trim_ollama_log(0) == 0 and (tmp_path / "server.log").stat().st_size == 3000   # 0＝不清
    assert ol.trim_ollama_log(1) == 0   # 1MB 上限：還沒超過
    assert ol.trim_ollama_log(0.001) == 6000
    assert (tmp_path / "server.log").stat().st_size == 0 and not (tmp_path / "server-1.log").exists()
    assert (tmp_path / "small.log").exists()


def test_housekeeping_prune(tmp_path):
    """會一直產生的檔案要有上限：只留最新幾個、總大小不超過上限（11-26 使用者要求）。"""
    import os
    import time

    from live_translator.housekeeping import prune

    for i in range(5):
        p = tmp_path / f"live-{i}.srt"
        p.write_bytes(b"x" * 1024 * 400)
        os.utime(p, (time.time() + i, time.time() + i))   # 編號越大越新
    (tmp_path / "keep.txt").write_text("別的檔案不動")
    removed = prune(tmp_path, "live-*.srt", keep=3)
    assert sorted(p.name for p in removed) == ["live-0.srt", "live-1.srt"]
    removed = prune(tmp_path, "live-*.srt", max_mb=0.9)   # 每個 0.39MB：只留得下 2 個
    assert [p.name for p in removed] == ["live-2.srt"] and (tmp_path / "keep.txt").exists()
    assert prune(tmp_path / "沒有這個資料夾", "*") == []


def test_strip_sound_tags(tmp_path, monkeypatch):
    """YouTube 自動字幕的 [音楽]、[笑い] 這類聲音標記翻譯前拿掉；舊快取裡有標記的句子自動重翻（11-26 使用者回報「大家在[音樂]上」）。"""
    import live_translator.subtitles.youtube as yt
    from live_translator.subtitles.formats import Cue

    out = yt.strip_sound_tags([Cue(0, 1, "[音楽]"), Cue(1, 2, "みんな[音楽]も、ま、失礼の", "舊譯"), Cue(2, 3, "say [Music] hi"),
                               Cue(3, 4, "[1]番目", "第一"), Cue(4, 5, "ありがとう", "謝謝")])
    assert [c.source for c in out] == ["みんなも、ま、失礼の", "say hi", "[1]番目", "ありがとう"]
    assert [c.target for c in out] == ["", "", "第一", "謝謝"]   # 改到的句子要重翻，其他保留

    monkeypatch.setattr(yt, "CACHE_DIR", tmp_path)
    yt.save_cache("AAAAAAAAAAA", "m", [Cue(0, 1, "[音楽]", "[音樂]"), Cue(1, 2, "ライブ[笑い]です", "是Live[笑]"),
                                       Cue(2, 3, "どうも", "你好")], "ja-orig", "ja", complete=True)

    class Tr:
        def translate_batch(self, lines, ctx, lang):
            return ["譯" + ln for ln in lines]

    cues = yt.translate_video("AAAAAAAAAAA", Tr(), "m")
    assert [(c.source, c.target) for c in cues] == [("ライブです", "譯ライブです"), ("どうも", "你好")]


def test_digits_not_glued():
    """數字和數字之間的聲音標記拿掉、碎片合併後不能黏成一個數（11-29 使用者：「10[鼻息]」＋「13万」→「1013萬次」）。"""
    import live_translator.subtitles.youtube as yt
    from live_translator.subtitles.formats import Cue, join_text

    out = yt.strip_sound_tags([Cue(0, 1, "10[鼻息]13万"), Cue(1, 2, "10 [sniff] 13"), Cue(2, 3, "10[鼻息]")])
    assert [c.source for c in out] == ["10、13万", "10, 13", "10"]
    assert merge_short([Cue(0, 0.5, "10"), Cue(0.5, 2, "13万、いっぱい聞いてくれて")])[0].source == "10、13万、いっぱい聞いてくれて"
    assert join_text("第2", "回") == "第2回" and join_text("１", "２") == "１、２" and join_text("1", "2", " ") == "1 2"


def test_zh_fillers_punctuation():
    """句尾的「嗯。」拿掉後不能剩「。。」；拉長音的強調（超——級）不能變成「超，級」（I23）。"""
    from live_translator.translate.fillers import strip_zh_fillers

    assert strip_zh_fillers("按照劇本輸掉吧。嗯。") == "按照劇本輸掉吧。"
    assert strip_zh_fillers("我超——級大獲全勝了。") == "我超級大獲全勝了。"
    assert strip_zh_fillers("好——厲害！") == "好厲害！"
    assert strip_zh_fillers("我想——算了。") == "我想，算了。"   # 一般的停頓照舊換成逗號


def test_cached_subs_get_punctuation_fix(tmp_path, monkeypatch):
    """舊的影片字幕快取裡已經翻好的「吧。。」，載入時就修好，不用重翻（I23）。"""
    import live_translator.subtitles.youtube as yt
    from live_translator.subtitles.formats import Cue

    monkeypatch.setattr(yt, "CACHE_DIR", tmp_path)
    yt.save_cache("AAAAAAAAAAA", "m", [Cue(0, 1, "スマブラをつけて。うん。", "我開啟了明星大亂鬥。。")], "ja-orig", "ja")
    cues = yt.translate_video("AAAAAAAAAAA", object(), "m")
    assert cues[0].target == "我開啟了明星大亂鬥。"


def test_resegment_cues():
    """E87：自動字幕句號後面帶的下一句開頭（「それ。だっ」「て給食の…」）移到下一句，避免「畢竟」被拆成兩半。"""
    from live_translator.subtitles.formats import Cue
    from live_translator.subtitles.youtube import resegment_cues

    out = resegment_cues([Cue(0, 2, "いや、嬉しいな、それ。だっ"), Cue(2, 4, "て給食のミルメイク。"),
                          Cue(9, 10, "はい。おわり"), Cue(12, 13, "長い。これは移さないくらい長い尻尾です"), Cue(13, 14, "次")])   # 下一句隔太久、尾巴太長都不移)
    assert [c.source for c in out] == ["いや、嬉しいな、それ。", "だって給食のミルメイク。", "はい。おわり",
                                       "長い。これは移さないくらい長い尻尾です", "次"]


def test_ollama_repeat_limit_retry():
    """模型一直重複同一個字時，Ollama 回 500「token repeat limit reached」：提高重複懲罰、換種子重試一次（11-26 查到的影片字幕中斷原因）。"""
    import httpx

    from live_translator.translate.ollama import OllamaTranslator

    sent = []

    def handler(request):
        body = __import__("json").loads(request.content)
        sent.append(body["options"])
        if len(sent) == 1:
            return httpx.Response(500, json={"error": "prediction aborted, token repeat limit reached"})
        return httpx.Response(200, json={"message": {"content": "沒有沒有沒有"}})

    tr = OllamaTranslator({"model": "m", "opencc": "s2twp"}, {})
    tr.client = httpx.Client(transport=httpx.MockTransport(handler))
    tr._supports_think = False
    assert tr.chat("系統", "ないないないない") == "沒有沒有沒有"
    assert len(sent) == 2 and sent[1]["repeat_penalty"] > sent[0].get("repeat_penalty", 1.0) and sent[1]["seed"] != sent[0]["seed"]

    def bad(request):
        return httpx.Response(500, json={"error": "model crashed"})
    tr.client = httpx.Client(transport=httpx.MockTransport(bad))
    try:
        tr.chat("系統", "x")
        raise AssertionError("其他錯誤要照樣丟出")
    except httpx.HTTPStatusError as e:
        assert "model crashed" in str(e)


def test_merge_sentences_default():
    """E88（11-26 採用）：自動字幕還沒講完的句子接到下一句再翻；停頓太久或太長就不接。"""
    from live_translator.subtitles.formats import Cue
    from live_translator.subtitles import youtube as yt

    out = yt.merge_sentences([Cue(0, 1, "ぜひライブ前に"), Cue(1.2, 2, "覚えてね。"), Cue(5, 6, "次は"), Cue(6.1, 7, "これ")])
    assert [c.source for c in out] == ["ぜひライブ前に覚えてね。", "次はこれ"] and out[0].end == 2
    assert [c.source for c in yt.merge_sentences([Cue(0, 1, "あ"), Cue(3, 4, "い")])] == ["あ", "い"]   # 停頓太久
    assert yt.RESEGMENT == "sentence"


def test_filter_train_keeps_only_verified_lines():
    """訓練資料過濾：精聽句子和 OCR 大致一致才收，小差異改成 OCR 的寫法；講的不一樣的句子不收（11-27）。"""
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tuning" / "ocr_ref"))
    import filter_train as ft

    ocr = [{"start": 0.0, "end": 2.0, "text": "今日はいい天気ですね"},
           {"start": 2.5, "end": 4.0, "text": "白上フブキですよろしくお願いします"},
           {"start": 20.0, "end": 22.0, "text": "ラーメン食べました"}]
    whisper = [{"start": 0.1, "end": 2.0, "source": "今日はいい天気ですね。"},
               {"start": 2.4, "end": 4.0, "source": "白神吹雪です。よろしくお願いします。"},   # 人名聽錯 → 用 OCR 改
               {"start": 8.0, "end": 9.0, "source": "全然関係ない話をしてる"},   # 字幕沒收 → 不要
               {"start": 20.0, "end": 22.0, "source": "ラーメン食べました!"}]
    segs = ft.build_segments(ocr, whisper)
    assert [s["text"] for s in segs] == ["今日はいい天気ですね。白上フブキです。よろしくお願いします。", "ラーメン食べました!"]
    assert segs[0]["fixes"] == 1 and segs[0]["start"] == 0.0 and segs[0]["end"] == 4.2


def test_sakura_title_context():
    """直播標題當翻譯背景（B2）：開啟時放進 Sakura 的前文區；關閉時提示詞和原本完全相同。"""
    from live_translator.translate.base import clean_title
    from live_translator.translate.sakura import SakuraTranslator

    assert clean_title("(3) 【雑談】チルくおはなし！ #ホロライブ #アソビまわり隊 - YouTube") == "【雑談】チルくおはなし！"
    off = SakuraTranslator({"model": "sakura", "base_url": "http://127.0.0.1:1"}, {})
    on = SakuraTranslator({"model": "sakura", "base_url": "http://127.0.0.1:1", "title_context": True}, {})
    for t in (off, on):
        t.set_topic("【雑談】チルくおはなし！ - YouTube")
    ctx = [("こんにちは", "你好")]
    assert "直播标题" not in off._prompt(["テスト"], ctx)
    assert off._prompt(["テスト"], ()).startswith("参考以下术语表")
    p = on._prompt(["テスト"], ctx)
    assert p.startswith("历史翻译：（直播标题：【雑談】チルくおはなし！）\n你好")
    assert on._prompt(["テスト"], ()).startswith("历史翻译：（直播标题：")
    on.set_topic("")
    assert on._prompt(["テスト"], ()).startswith("参考以下术语表")



def test_build_engine_cohere(monkeypatch):
    """asr.engine: cohere 會建立 Cohere Transcribe 引擎，並出現在選單清單（11-28 A2）。"""
    import live_translator.asr.cohere as co
    from live_translator.asr import streamer

    class Fake:
        def __init__(self, cfg):
            self.cfg = cfg

    monkeypatch.setattr(co, "CohereEngine", Fake)
    eng = streamer.build_engine({"engine": "cohere"})
    assert isinstance(eng, Fake)
    assert "cohere" in streamer.ENGINES

    import importlib
    real = importlib.reload(co).CohereEngine
    for name in ("transcribe", "detect", "set_language", "add_hotwords", "close"):
        assert callable(getattr(real, name))


def test_run_cases_warmup_offset():
    """長時間串流模式（run_cases --warmup）：暖身錄音＋1 秒靜音接在案例前，回傳案例開始的秒數（11-28）。"""
    import sys
    from pathlib import Path

    import numpy as np

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tuning"))
    import run_cases as rc

    case = np.ones(16000 * 2, np.float32)
    same, off0 = rc.with_warmup(case, np.zeros(0, np.float32))
    assert off0 == 0.0 and same is case
    joined, off = rc.with_warmup(case, np.full(16000 * 3, 0.5, np.float32))
    assert off == 4.0 and joined.size == 16000 * 6
    assert joined[16000 * 3:16000 * 4].max() == 0.0 and joined[-1] == 1.0


def test_katakana_terms(tmp_path):
    """片假名詞候選（E99 後續）：讀即時字幕 .srt，排除詞彙表的詞、常見外來語、笑聲，計算次數。"""
    import sys as _sys
    from pathlib import Path
    _sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tuning"))
    import katakana_terms as kt

    srt = tmp_path / "live.srt"
    rows = ["1", "00:00:00,000 --> 00:00:02,000", "吉歐蓋沙", "ジオゲッサーで遊ぶ、フフフ", "",
            "2", "00:00:02,000 --> 00:00:04,000", "嗶啪斯", "ビーパスとジオゲッサーとライブ", ""]
    srt.write_text(chr(10).join(rows), encoding="utf-8")
    assert kt.parse_srt(srt)[0] == ("ジオゲッサーで遊ぶ、フフフ", "吉歐蓋沙")
    counts, example = kt.collect([srt], {"ビーパス"})
    assert counts == {"ジオゲッサー": 2}
    assert example["ジオゲッサー"][1] == "吉歐蓋沙"


def test_title_hotwords_swap_on_title_change(tmp_path):
    """E105：標題提到的成員名字加進辨識提示詞，換標題時拿掉上一位的，原本的提示詞保留。"""
    from live_translator.asr.title_names import TitleHotwords, load_members, title_hotwords

    f = tmp_path / "auto.yaml"
    f.write_text(chr(10).join(["members:", "  獅白ぼたん: {match: [獅白牡丹], hotwords: [ぼたん]}",
                                "  雪花ラミィ: {match: [雪花菈米], hotwords: [ラミィ]}"]), encoding="utf-8")
    m = load_members(str(f))
    assert title_hotwords("大獅…【獅白牡丹】【hololive精華】", m) == ["獅白ぼたん", "ぼたん"]
    assert title_hotwords("【歌枠】#ウタノライブ", m) == []

    class Eng:
        hotwords = {"ja": "白玖ウタノ"}

    e, thw = Eng(), TitleHotwords(m)
    thw.apply(e, "【雑談】【獅白ぼたん/ホロライブ】")
    assert e.hotwords["ja"] == "白玖ウタノ 獅白ぼたん ぼたん"
    thw.apply(e, "【雪花菈米】")
    assert e.hotwords["ja"] == "白玖ウタノ 雪花ラミィ ラミィ"
    thw.apply(e, "")
    assert e.hotwords["ja"] == "白玖ウタノ"
    assert TitleHotwords(m).apply(object(), "【獅白牡丹】") == []   # 沒有 hotwords 的引擎直接略過


def test_screen_change_gate_and_tracker():
    """畫面翻譯：字還在打就等、停下來才讀；同一句不重翻；半句接成整句時改翻整句；沒有假名不翻。"""
    import numpy as np

    from live_translator.screen.reader import ChangeGate, TextTracker

    g = ChangeGate(settle=0.3, max_wait=1.5)
    a, b = np.zeros((10, 10), np.float32), np.full((10, 10), 50, np.float32)
    assert not g.feed(a, 0.0)            # 第一張：先等
    assert not g.feed(a, 0.2)            # 還沒停夠久
    assert g.feed(a, 0.35)               # 停 0.35 秒：讀
    assert not g.feed(a, 0.6)            # 沒變：不再讀
    assert not g.feed(b, 0.8) and not g.feed(b, 1.0)
    assert g.feed(b, 1.2)                # 換了一句、停下來：讀
    g.feed(a, 1.4)
    assert not g.feed(b, 1.5) and not g.feed(b, 1.9)   # 閃一下又回到剛讀過的畫面：不讀
    # 背景一直在動：最多等 max_wait 就硬讀
    g2, t, hits = ChangeGate(settle=0.3, max_wait=1.5), 0.0, []
    for k in range(20):
        if g2.feed(np.full((10, 10), k * 20 % 200, np.float32), t):
            hits.append(t)
        t += 0.25
    assert hits and hits[0] == 1.5 and len(hits) >= 2
    # 大對話框裡只多打了幾個字也要算「變了」；字在打（小範圍變化）時等到打完才讀，不會先讀半句
    g3, box, hits = ChangeGate(settle=0.3, max_wait=1.5, typing_wait=6.0), np.zeros((60, 320), np.float32), []
    for k in range(12):   # 3 秒內一直在打字
        box = box.copy()
        box[10:20, k * 20:k * 20 + 16] = 255
        if g3.feed(box, k * 0.25):
            hits.append(k * 0.25)
    for k in range(12, 16):
        if g3.feed(box, k * 0.25):
            hits.append(k * 0.25)
    assert hits == [3.25]

    tr = TextTracker()
    assert tr.update("今日はどこに行こうか", 0) == "new"
    assert tr.update("今日はどこに行こうか?", 0.5) is None         # 只差標點
    assert tr.update("今日はどこに行こラか", 0.7) is None          # OCR 差一個字
    assert tr.update("今日はどこに行こうか?駅前に新しいカフェが", 1.0) == "extend"
    assert tr.update("お前だけは絶対に守ってみせる", 2.0) == "new"
    assert tr.update("我已經決定了", 3.0) is None                  # 沒有假名（例：讀到自己的中文字幕）
    assert tr.update("3", 3.0) is None
    assert tr.update("駅前に新しいカフェができた", 20.0) == "new"
    # 英文遊戲：要有英文單字才翻；只差標點不重翻；讀到中文不翻
    en = TextTracker()
    assert en.update("Where should we go today?", 0, "en") == "new"
    assert en.update("Where should we go today", 0.5, "en") is None
    assert en.update("Where should we go today? I heard a new café", 1.0, "en") == "extend"
    assert en.update("我已經決定了", 2.0, "en") is None
    assert en.update("120", 2.0, "en") is None


def test_screen_ocr_helpers():
    """畫面翻譯：行的閱讀順序、太長的行在字的空隙切段、邏輯座標和實體像素互換。"""
    import numpy as np

    from live_translator.screen.ocr import ink_profile, order_lines, post, split_long

    boxes = [(300, 52, 500, 90), (60, 50, 280, 88), (60, 110, 800, 150)]
    assert order_lines(boxes) == [(60, 50, 280, 88), (300, 52, 500, 90), (60, 110, 800, 150)]
    # 白字黑底：每 30 像素一個「字」（寬 18），中間 12 像素空隙
    img = np.zeros((30, 600), np.uint8)
    for x in range(0, 600, 30):
        img[8:22, x + 6:x + 24] = 255
    prof = ink_profile(img)
    assert prof[0] == 0 and prof[10] > 0
    parts = split_long(img, ratio=4.0)
    assert len(parts) == 5 and sum(p.shape[1] for p in parts) == 600
    cut = 0
    for p in parts[:-1]:
        cut += p.shape[1]
        assert ink_profile(img)[cut] == 0          # 切在空隙，不會切到字
    assert len(split_long(img[:, :100])) == 1
    assert post("今日 は . . . ？") == "今日は…?"


def test_screen_region_coordinates():
    from PySide6.QtCore import QPoint, QRect

    from live_translator.overlay.region import to_logical, to_physical

    # 第二個螢幕在右邊、顯示比例 150%：邏輯 (100,50,200,40) → 實體
    origin = (2560, 0, 3840, 2160)
    phys = to_physical(QRect(100, 50, 200, 40), origin, 1.5)
    assert phys == (2710, 75, 300, 60)
    back = to_logical(phys, origin, 1.5, QPoint(2560, 0))
    assert (back.x(), back.y(), back.width(), back.height()) == (2660, 50, 200, 40)


def test_screen_reader_step():
    """畫面翻譯主迴圈（假的截圖、假的讀字）：一句只送一次；信心太低不送；暫停時不讀。"""
    import numpy as np

    from live_translator.screen.reader import ScreenReader

    frames = {"img": np.zeros((40, 200, 3), np.uint8)}
    texts = {"t": ("今日はどこに行こうか", 0.95)}
    reads = []

    class FakeOcr:
        def read(self, img, ratio=4.0):
            reads.append(1)
            lang = "ja" if any(ord(c) > 0x3000 for c in texts["t"][0]) else "en"
            return texts["t"][0], texts["t"][1], 1, lang

    got = []
    r = ScreenReader((0, 0, 200, 40), lambda t, k, lang: got.append((t, k)), {"settle": 0.3},
                     grab_fn=lambda rect: frames["img"], ocr_factory=FakeOcr)
    r.load()
    for i in range(6):
        r.step(i * 0.25)
    assert got == [("今日はどこに行こうか", "new")] and len(reads) == 1
    frames["img"] = np.full((40, 200, 3), 200, np.uint8)
    texts["t"] = ("ぼやけた", 0.3)
    for i in range(6, 12):
        r.step(i * 0.25)
    assert len(got) == 1 and len(reads) == 2      # 讀了，但信心太低不送
    r.set_rect((10, 10, 200, 40))
    frames["img"] = np.full((40, 200, 3), 90, np.uint8)
    texts["t"] = ("駅前に新しいカフェができた", 0.9)
    for i in range(12, 18):
        r.step(i * 0.25)
    assert got[-1] == ("駅前に新しいカフェができた", "new")
    frames["img"] = np.full((40, 200, 3), 30, np.uint8)
    texts["t"] = ("Press [E] to open the chest.", 0.95)
    for i in range(18, 24):
        r.step(i * 0.25)
    assert got[-1] == ("Press [E] to open the chest.", "new")

def test_screen_reader_ocr_threads(monkeypatch):
    """讀字的處理器執行緒上限（screen.ocr_threads，預設 4）會傳給讀字模型。"""
    import live_translator.screen.ocr as ocr_mod
    from live_translator.screen.reader import ScreenReader

    seen = []

    class FakeOcr:
        def __init__(self, threads=None, lang=None, notify=None):
            seen.append((threads, lang))

    monkeypatch.setattr(ocr_mod, "ScreenOcr", FakeOcr)
    ScreenReader((0, 0, 10, 10), lambda t, k, lang: None).load()
    ScreenReader((0, 0, 10, 10), lambda t, k, lang: None, {"ocr_threads": 0, "language": "en"}).load()
    assert seen == [(4, "ja"), (0, "en")]


def test_screen_switch_language():
    """系統匣換遊戲語言：在讀字的執行緒套用、換成英文時釋放日文讀字模型、畫面上這句用新語言重讀。"""
    import numpy as np

    from live_translator.screen.ocr import ScreenOcr
    from live_translator.screen.reader import ScreenReader

    calls = []

    class FakeOcr:
        lang = "ja"

        def set_lang(self, lang):
            calls.append(lang)
            self.lang = lang

        def read(self, img, ratio=4.0):
            return ("今日はいい天気だね", 0.9, 1, "ja") if self.lang == "ja" else ("What a nice day", 0.9, 1, "en")

    got = []
    r = ScreenReader((0, 0, 10, 10), lambda t, k, lang: got.append((t, lang)), {"settle": 0.3},
                     grab_fn=lambda rect: np.zeros((10, 10, 3), np.uint8), ocr_factory=FakeOcr)
    r.load()
    for i in range(4):
        r.step(i * 0.25)
    r.set_lang("en")
    assert calls == []                     # 還沒輪到讀字的執行緒
    for i in range(4, 8):
        r.step(i * 0.25)
    assert calls == ["en"] and got == [("今日はいい天気だね", "ja"), ("What a nice day", "en")]

    o = object.__new__(ScreenOcr)
    o.lang, o.model, o.ja_error, o.device = "ja", object(), OSError(), "cpu"
    o.set_lang("en")
    assert o.lang == "en" and o.model is None and o.ja_error is None


def test_screen_ocr_english(monkeypatch):
    """畫面翻譯英文遊戲：RapidOCR 讀出的字判斷語言；英文不載入日文讀字模型；日文模型載入失敗只通知一次。"""
    import numpy as np

    from live_translator.screen.ocr import ScreenOcr, guess_lang

    # （RapidOCR 讀出的文字, 行的寬高比），數字取自 12-03 合成對話框量測
    assert guess_lang([("Where should we go today? I heard a new café", 19.0)]) == "en"
    assert guess_lang([("HP restored by 120! You obtained a Silver Key x2.", 27.0), ("▼", 1.0)]) == "en"
    assert guess_lang([("Boss！", 8.2), ("OK、", 7.1)]) == "ja"          # 假名被吃掉，剩下的字太少
    assert guess_lang([("、！", 10.0), ("", 12.0)]) == "ja"
    assert guess_lang([("HP120回復L！", 9.1)]) == "ja"
    assert guess_lang([("▼", 1.0)]) == "ja"

    o = object.__new__(ScreenOcr)
    o.lang, o.model, o.ja_error, o.ratio = "auto", None, None, 4.0
    notes, loads = [], []
    o.notify = notes.append
    lines = {"v": [(0, 0, 140, 20), (0, 25, 130, 45)]}
    quick = {"v": [("I'll protect you", 0.97), ("no matter what.", 0.9)]}
    o.find_lines = lambda img: lines["v"]
    o.read_latin = lambda crop: quick["v"].pop(0)

    def fail():
        loads.append(1)
        raise OSError("沒有網路")

    o.load_ja = fail
    img = np.zeros((50, 400, 3), np.uint8)
    assert o.read(img) == ("I'll protect you no matter what.", 0.9, 2, "en")
    assert loads == []
    quick["v"] = [("俺決。", 0.9), ("前絶对守。", 0.9)]
    assert o.read(img) == ("", 0.0, 2, "ja")
    quick["v"] = [("俺決。", 0.9), ("前絶对守。", 0.9)]
    assert o.read(img) == ("", 0.0, 2, "ja")
    assert loads == [1] and len(notes) == 1 and "無法載入" in notes[0]


def test_router_keep_only():
    """畫面翻譯換語言：只留這個語言用的翻譯模型，其他的移出顯示記憶體。"""
    from live_translator.translate.base import Translator
    from live_translator.translate.router import RoutingTranslator

    unloaded = []

    class Fake(Translator):
        def __init__(self, model):
            self.model = model

        def chat(self, system, user):
            return ""

        def unload(self):
            unloaded.append(self.model)

    sakura, hymt = Fake("sakura"), Fake("hymt")
    r = object.__new__(RoutingTranslator)
    r.cfg, r.by_lang, r.default = {}, {"ja": sakura}, hymt
    r.keep_only("en")
    assert unloaded == ["sakura"]
    r.keep_only("ja")
    assert unloaded == ["sakura", "hymt"]


def test_screen_load_error_message():
    """沒裝畫面翻譯套件時，告訴使用者重新執行安裝.bat 補裝，而不是丟出看不懂的模組名稱。"""
    from live_translator.screen.reader import load_error_message

    assert "安裝.bat" in load_error_message(ModuleNotFoundError("No module named 'rapidocr_onnxruntime'"))
    assert load_error_message(RuntimeError("壞了")) == "畫面翻譯無法啟動：壞了"


def test_apply_listen_lang():
    """手動選聽譯語言才換翻譯模型（E131）：英文只留英文模型、不載入 Sakura；日文只留日文並先載入；自動以日文為主。"""
    from live_translator.app import apply_listen_lang

    class T:
        def __init__(self):
            self.calls = []

        def keep_only(self, lang):
            self.calls.append(("keep_only", lang))

        def set_main(self, lang):
            self.calls.append(("set_main", lang))

        def warmup(self):
            self.calls.append(("warmup",))

    for lang, want in [("en", [("keep_only", "en")]),
                       ("ja", [("keep_only", "ja"), ("warmup",)]),
                       ("auto", [("set_main", "ja"), ("warmup",)])]:
        t = T()
        apply_listen_lang(t, lang)
        assert t.calls == want, lang

    class Broken(T):
        def keep_only(self, lang):
            raise RuntimeError("Ollama 沒開")

    apply_listen_lang(Broken(), "en")   # 換模型失敗不能讓程式當掉


def test_router_keep_alive_other():
    """主要語言的模型用完留 30 分；偶爾才用的另一個模型只留 5 分（E130），送給 Ollama 的請求要帶這個值。"""
    from live_translator.translate.base import build_translator

    cfg = {"model": "hf.co/tencent/Hy-MT2-1.8B-GGUF:Q8_0",
           "models": {"ja": "hf.co/SakuraLLM/Sakura-GalTransl-7B-v3.7:IQ4_XS"}}
    r = build_translator(cfg, {})
    sakura, hymt = r.by_lang["ja"], r.default
    assert (sakura.keep_alive, hymt.keep_alive) == ("30m", "5m")

    sent = []

    class Resp:
        status_code = 200
        text = ""

        def json(self):
            return {"message": {"content": "好"}, "response": "好"}

    class Client:
        def post(self, url, json=None, timeout=None):
            sent.append(json)
            return Resp()

    sakura.client = hymt.client = Client()
    sakura.chat("s", "u")
    hymt.chat("s", "u")
    assert [b["keep_alive"] for b in sent] == ["30m", "5m"]

    r.keep_only("en")          # 畫面翻譯換成英文遊戲：Hy-MT2 變主要（送出的移出請求由假連線接走）
    assert (sakura.keep_alive, hymt.keep_alive) == ("5m", "30m")
    r2 = build_translator({**cfg, "keep_alive": "1h", "keep_alive_other": "2m"}, {})
    assert (r2.by_lang["ja"].keep_alive, r2.default.keep_alive) == ("1h", "2m")


def test_other_model_on_cpu_for_small_gpu(monkeypatch):
    """8GB（含）以下：次要的翻譯模型放處理器（num_gpu 0），主要的放顯示卡；手動選英文時對調並先移出（E146）。"""
    from live_translator import gpu
    from live_translator.config import resolve_other_on_cpu
    from live_translator.translate.base import build_translator

    auto = {"small_gpu_gb": 8}
    for mb, want in [(8188, True), (6144, True), (10240, False), (16303, False), (0, False)]:
        monkeypatch.setattr(gpu, "total_vram_mb", lambda mb=mb: mb)
        t = {"other_on_cpu": "auto", "ja_auto": auto}
        resolve_other_on_cpu(t)
        assert t["other_on_cpu"] is want, mb
    t = {"other_on_cpu": False, "ja_auto": auto}
    resolve_other_on_cpu(t)
    assert t["other_on_cpu"] is False

    sent = []

    class Resp:
        status_code = 200
        text = ""

        def json(self):
            return {"message": {"content": "好"}, "response": "好"}

    class Client:
        def post(self, url, json=None, timeout=None):
            sent.append(json)
            return Resp()

    def make(flag):
        r = build_translator({"model": "hf.co/tencent/Hy-MT2-1.8B-GGUF:Q8_0", "other_on_cpu": flag,
                              "models": {"ja": "sakura-1.5b-qwen2.5-v1.0:q8"}}, {})
        r.by_lang["ja"].client = r.default.client = Client()
        return r

    def gpu_layers(r):
        sent.clear()
        r.by_lang["ja"].chat("s", "u")
        r.default.chat("s", "u")
        return [b["options"].get("num_gpu") for b in sent]

    r = make(True)
    assert gpu_layers(r) == [None, 0]
    sent.clear()
    r.set_main("en")
    assert len(sent) == 2 and all(b["keep_alive"] == 0 for b in sent)   # 兩個都先移出
    assert gpu_layers(r) == [0, None]
    r.set_main("ja")
    assert gpu_layers(r) == [None, 0]
    r = make(False)
    assert gpu_layers(r) == [None, None]
    sent.clear()
    r.set_main("en")
    assert sent == []

    # 日文和英文用同一個模型（舊的 8GB 設定檔）：只有一個模型，留在顯示卡
    hy = "hf.co/tencent/Hy-MT2-1.8B-GGUF:Q8_0"
    r = build_translator({"model": hy, "other_on_cpu": True, "models": {"ja": hy}}, {})
    assert not r.default.on_cpu and not r.by_lang["ja"].on_cpu


def test_save_gpu_mode():
    """省顯示卡模式：日文換成省記憶體版、舊的先移出，英文模型改用處理器；關掉就換回來。沒下載省記憶體版時不換日文。"""
    from live_translator.translate.base import build_translator

    q6, iq4 = "sakura-galtransl-7b-v3.7:q6", "hf.co/SakuraLLM/Sakura-GalTransl-7B-v3.7:IQ4_XS"
    hy = "hf.co/tencent/Hy-MT2-1.8B-GGUF:Q8_0"
    sent, tags = [], [q6, iq4, hy]

    class Resp:
        status_code = 200
        text = ""

        def __init__(self, data):
            self.data = data

        def json(self):
            return self.data

    class Client:
        def post(self, url, json=None, timeout=None):
            sent.append(json)
            return Resp({"message": {"content": "好"}, "response": "好"})

        def get(self, url, timeout=None):
            assert url.endswith("/api/tags")
            return Resp({"models": [{"name": n} for n in tags]})

    def make(ja=q6, **kw):
        r = build_translator({"model": hy, "models": {"ja": ja}, "save_gpu_ja": iq4, **kw}, {})
        r.by_lang["ja"].client = r.default.client = Client()
        return r

    def used(r):
        """翻一句日文、一句英文實際送出的（模型, 是不是用處理器）。"""
        sent.clear()
        r.by_lang["ja"].chat("s", "u")
        r.default.chat("s", "u")
        return [(b["model"], b["options"].get("num_gpu") == 0) for b in sent]

    r = make()
    assert r.can_save_gpu() and set(r.all_models()) == {q6, iq4, hy}
    assert used(r) == [(q6, False), (hy, False)]
    sent.clear()
    assert r.set_save_gpu(True) is True
    assert {b["model"] for b in sent if b["keep_alive"] == 0} == {q6, hy}   # 換掉的都先移出
    assert used(r) == [(iq4, False), (hy, True)]
    assert set(r.all_models()) == {q6, iq4, hy}
    # 聽譯語言手動選英文：英文模型變主要，回到顯示卡；日文 7B 不放處理器（太慢）
    r.set_main("en")
    assert used(r) == [(iq4, False), (hy, False)]
    r.set_main("ja")
    sent.clear()
    r.set_save_gpu(True)          # 重複打開：不用再移出
    assert sent == []
    r.set_save_gpu(False)
    assert {b["model"] for b in sent if b["keep_alive"] == 0} == {iq4, hy}
    assert used(r) == [(q6, False), (hy, False)]

    # 關閉模型時，換掉的那個日文模型也要移出（12-24：換的當下它正在載入，漏掉後白佔 6GB 半小時）
    r.set_save_gpu(True)
    sent.clear()
    r.unload()
    assert {b["model"] for b in sent} == {q6, iq4, hy}
    sent.clear()
    r.unload_unused_ja()
    assert [b["model"] for b in sent] == [q6]
    r.set_save_gpu(False)

    tags.remove(iq4)              # 沒下載省記憶體版：日文不換，英文照樣改用處理器
    assert r.set_save_gpu(True) is False
    assert used(r) == [(q6, False), (hy, True)]

    assert make(iq4).can_save_gpu()                       # 平常就是省記憶體版：只剩英文模型有差
    small = make("sakura-1.5b-qwen2.5-v1.0:q8", other_on_cpu=True)
    assert not small.can_save_gpu()                       # 8GB 以下本來就是最省的組合，不顯示選項
    small.set_save_gpu(True)
    small.by_lang["ja"].client = small.default.client = Client()
    sent.clear()
    small.unload_unused_ja()
    assert sent == []
    assert small.model_for("ja") == "sakura-1.5b-qwen2.5-v1.0:q8"


def test_save_gpu_menu():
    """「省顯示卡模式」選項：有作用的電腦才顯示；載入上次的選擇時只打勾、不觸發切換，點了才呼叫。"""
    import os

    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication

    from live_translator.config import load_config
    from live_translator.overlay.window import OverlayWindow

    app = QApplication.instance() or QApplication([])
    w = OverlayWindow(load_config().overlay)
    assert not w.act_save_gpu.isVisible()
    calls = []
    w.setup_save_gpu(True, calls.append)
    assert w.act_save_gpu.isVisible() and w.act_save_gpu.isChecked() and calls == []
    assert w.act_save_gpu in w.menu.actions()
    w._fill_settings_menu()
    assert w.act_save_gpu in w.settings_menu.actions()
    w.act_save_gpu.trigger()
    w.act_save_gpu.trigger()
    assert calls == [False, True]
    shown = []
    w.tray.showMessage = lambda *a: shown.append(a[1])
    w.notice("省顯示卡模式：已開啟")
    app.processEvents()
    assert shown == ["省顯示卡模式：已開啟"]


def _make_sleeper(**kw):
    """測試用：假的翻譯器、辨識模型；st 可以改「聽譯中／忙碌中」。"""
    from types import SimpleNamespace

    from live_translator.idle import ModelSleeper

    st = SimpleNamespace(listening=False, busy=False, lang="ja", log=[], notes=[], fail=False, gate=None)

    class Eng:
        language = current_lang = "ja"
        closed = False

        def close(self):
            self.closed = True
            st.log.append("關閉辨識")

        def detect(self, audio):
            return "ja"

        def transcribe(self, *a, **k):
            return "聽到了"

        def set_language(self, lang):
            self.language = lang

    def make_engine():
        st.log.append("載入辨識")
        if st.gate:
            st.gate.wait(5)
        if st.fail:
            raise RuntimeError("顯示記憶體不足")
        return Eng()

    st.r = SimpleNamespace(engine=Eng())
    st.booted = True
    tr = SimpleNamespace(unload=lambda: st.log.append("移出翻譯"), warmup=lambda: st.log.append("暖機翻譯"))
    s = ModelSleeper(tr, make_engine, recognizer=lambda: st.r if st.booted else None,
                     listening=lambda: st.listening, busy=lambda: st.busy, language=lambda: st.lang,
                     notify=st.notes.append, **{"grace": 0.15, "recheck": 30, **kw})
    return s, st


def _until(cond, sec=3.0):
    import time

    end = time.monotonic() + sec
    while not cond() and time.monotonic() < end:
        time.sleep(0.01)
    assert cond()


def test_models_sleep_when_idle():
    """影片字幕翻完就關閉辨識和翻譯；聽譯中、還有影片在翻、畫面翻譯中都不能關；停止聽譯後又馬上開始也不關。"""
    import time

    from live_translator.idle import SleepingEngine

    s, st = _make_sleeper()
    st.busy = True                   # 還有別的影片在翻
    s.sleep()
    s.timer.join(2)
    st.busy, st.listening = False, True   # 聽譯中
    s.sleep()
    s.timer.join(2)
    assert st.log == [] and not s.asleep
    st.listening = False             # 停止聽譯 → 馬上又開始 → 又停止：重新算時間
    s.sleep(s.grace)
    first = s.timer
    s.wake()
    first.join(2)
    time.sleep(0.05)
    assert st.log == []
    s.sleep()                        # 影片字幕翻完
    s.timer.join(2)
    assert st.log == ["關閉辨識", "移出翻譯"] and s.asleep
    assert isinstance(st.r.engine, SleepingEngine)
    assert st.r.engine.transcribe(None) == ""   # 沒在聽譯：不等，直接沒有字
    s.sleep()                        # 關著的時候又翻完一部影片：只要再移出翻譯模型
    s.timer.join(2)
    assert st.log[2:] == ["移出翻譯"]


def test_models_sleep_unloads_again():
    """關閉的當下翻譯模型剛好在載入，那次移出會沒有作用：過一會再移出一次；期間又開始聽譯就不動它。"""
    import time

    s, st = _make_sleeper(recheck=0.1)
    s.sleep()
    _until(lambda: st.log.count("移出翻譯") == 2)
    s, st = _make_sleeper(recheck=0.3)
    s.sleep()
    _until(lambda: s.asleep and st.log.count("移出翻譯") == 1)
    st.listening = True
    s.wake()
    time.sleep(0.5)
    assert not s.asleep and st.log.count("移出翻譯") == 1


def test_models_sleep_waits_for_boot():
    """程式還在載入模型時影片字幕就翻完：開好機再關。"""
    s, st = _make_sleeper()
    st.booted = False
    s.sleep()
    s.timer.join(2)
    assert st.log == [] and s.pending
    st.booted = True
    s.booted()
    s.timer.join(2)
    assert s.asleep and not s.pending


def test_models_wake_on_listen():
    """開始聽譯就重新載入；載入期間的第一句會等模型載好才辨識，不會漏掉。載入失敗時不卡住，再按一次會重試。"""
    import threading

    s, st = _make_sleeper()
    s.sleep()
    s.timer.join(2)
    st.log.clear()

    st.gate = threading.Event()
    st.listening, st.lang = True, "ja"
    s.wake()
    out = []
    slot = st.r.engine
    t = threading.Thread(target=lambda: out.append(slot.transcribe(None, final=True)), daemon=True)
    t.start()
    _until(lambda: "載入辨識" in st.log)
    assert out == [] and t.is_alive()
    st.lang = "en"                   # 載入期間換了語言
    st.gate.set()
    t.join(3)
    assert out == ["聽到了"] and not s.asleep
    assert st.r.engine is slot.real and st.r.engine.language == "en"
    _until(lambda: "暖機翻譯" in st.log)
    _until(lambda: st.notes and st.notes[-1] == "")
    s.wake()                         # 已經醒著：不重複載入
    assert st.log.count("載入辨識") == 1

    st.listening = False
    s.sleep()
    s.timer.join(2)
    st.fail = st.listening = True    # 例如遊戲把顯示記憶體用完
    s.wake()
    _until(lambda: st.notes[-1].startswith("載入語音辨識失敗"))
    assert st.r.engine.transcribe(None) == "" and s.asleep
    st.fail = False
    s.wake()
    _until(lambda: not s.asleep and st.r.engine.transcribe(None) == "聽到了")


def test_video_subs_idle_notice(monkeypatch):
    """影片字幕全部結束才通知（中間換影片、還有排隊的不算）；沒有字幕的影片回報 False。"""
    import asyncio

    import live_translator.subtitles.youtube as yt
    from live_translator.server.ws import WSServer

    def fake(vid, translator, model_name, on_progress=None, use_cache=True, position=None, check=None):
        if vid == "NNNNNNNNNNN":
            raise yt.NoSubtitles(vid)
        on_progress(1, 2, [])
        return []

    monkeypatch.setattr(yt, "translate_video", fake)

    class FakeWS:
        async def send(self, data):
            pass

    got = []
    srv = WSServer("127.0.0.1", 0, lambda: {}, translator=object(), model_name="m",
                   on_subs_idle=lambda finished: got.append((finished, srv.subs_active)))
    ws = FakeWS()

    async def run():
        srv.loop = asyncio.get_running_loop()
        srv._want_video[ws] = "BBBBBBBBBBB"   # 已經從 A 換到 B
        await asyncio.gather(srv._load_video(ws, "AAAAAAAAAAA"), srv._load_video(ws, "BBBBBBBBBBB"))
        assert got == [(True, 0)]
        srv._want_video[ws] = "NNNNNNNNNNN"
        await srv._load_video(ws, "NNNNNNNNNNN")

    asyncio.run(run())
    assert got == [(True, 0), (False, 0)] and srv.subs_active == 0


def test_flags_record_and_clip(tmp_path):
    """「這句怪怪的」：同一句只記一次；舊錄音刪掉前把標記段落（前後 15 秒）剪下來，數量有上限。"""
    import json

    from live_translator.events import SubtitleEvent as E
    from live_translator.flags import add_flag, flags_path, list_flags, load_flags, save_flagged_clips

    pcm = tmp_path / "live-20261201-100000.pcm"
    pcm.write_bytes(bytes(32000 * 60))   # 60 秒
    fp = flags_path(pcm)
    assert fp.name == "live-20261201-100000.flags.jsonl"
    add_flag(fp, E(7, "translated", "足のフット", "腳在沸騰", 30.0, 32.0, "ja"), "歌枠")
    add_flag(fp, E(7, "translated", "足のフット", "腳在沸騰", 30.0, 32.0, "ja"), "歌枠")
    add_flag(fp, E(9, "translated", "ワンマンね", "只有一個場啊", 50.0, 51.0, "ja"))
    assert [f["id"] for f in load_flags(fp)] == [7, 9]
    saved = save_flagged_clips(pcm, tmp_path / "flagged", keep=200)
    assert len(saved) == 2
    assert saved[0].stat().st_size == 32000 * 32   # 15 秒前～32＋15 秒
    meta = json.loads(saved[0].with_suffix(".json").read_text(encoding="utf-8"))
    assert meta["clip_start"] == 15.0 and meta["recording"] == pcm.name and meta["title"] == "歌枠"
    assert saved[1].stat().st_size == 32000 * (60 - 35)   # 超過錄音結尾就切到結尾
    # 錄音刪掉後，list_flags 改指向剪下來的段落
    pcm.unlink()
    got = {f["id"]: f for f in list_flags(tmp_path)}
    assert got[7]["audio"].endswith("live-20261201-100000-00030.pcm") and got[7]["clip_start"] == 15.0
    # 上限：只留最新 1 段，對應的 .json 也一起刪
    pcm.write_bytes(bytes(32000 * 60))
    save_flagged_clips(pcm, tmp_path / "flagged", keep=1)
    assert len(list((tmp_path / "flagged").glob("*.pcm"))) == 1
    assert len(list((tmp_path / "flagged").glob("*.json"))) == 1


def test_overlay_flag_sentence():
    """右鍵字幕「這句怪怪的」：只能標畫面上已翻好的句子，同一句不重複標；往回捲時標捲到的句子。"""
    import os

    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication

    from live_translator.config import load_config
    from live_translator.events import SubtitleEvent as E
    from live_translator.overlay.window import OverlayWindow

    app = QApplication.instance() or QApplication([])  # noqa: F841
    w = OverlayWindow(load_config().overlay)
    got = []
    w.on_flag = lambda ev: got.append(ev.id) or True
    for i in range(1, 6):
        w._on_event(E(i, "translated", f"文{i}", f"譯{i}", i, i + 1))
    w._on_event(E(6, "final", "文6", "", 6, 7))
    assert [e.id for e in w.flag_candidates()] == [4, 5]
    w._flag_latest()
    w._flag_latest()
    assert got == [5]
    w.scroll = 2
    assert [e.id for e in w.flag_candidates()] == [3, 4]
    w._flag_by_id(3)
    assert got == [5, 3]
    w.on_flag = lambda ev: False   # 沒存字幕紀錄
    assert w.flag(w.history[1]) is False and 1 not in w.flagged


def test_streaming_revise_after():
    """延遲修正（asr.revise_after_s）：定稿照常先出；這句後面再聽 1 秒後，用含前後聲音的重聽結果換掉原文。
    重聽只取這句時間內的字；結果一樣就不送。"""
    import queue
    import time

    import numpy as np

    from live_translator.asr.streamer import StreamingRecognizer

    spans = []

    class FakeEngine:
        current_lang = "ja"

        def detect(self, audio):
            return "ja"

        def transcribe(self, audio, final, prompt=None, lang=None):
            return "足の沸騰。"

        def transcribe_span(self, audio, span, prompt=None, lang=None):
            spans.append((audio.size / 16000, span, prompt))
            return "足のフット。" if len(spans) == 1 else "足の沸騰。"

    class FakeVad:
        threshold = 0.5

        def feed(self, chunk):
            return 1.0 if float(np.sqrt(np.mean(chunk ** 2))) > 0.05 else 0.0

        def reset(self):
            pass

    q: "queue.Queue[np.ndarray]" = queue.Queue()
    events = []
    r = StreamingRecognizer({"revise_after_s": 1.0, "revise_before_s": 0.5}, q, events.append, FakeEngine())
    r.vad = FakeVad()
    sr = 16000
    loud = (np.random.default_rng(1).normal(0, 0.3, sr // 10)).astype(np.float32)
    quiet = np.zeros(sr // 10, np.float32)
    for block in [quiet] * 10 + [loud] * 15 + [quiet] * 20 + [loud] * 15 + [quiet] * 25:
        q.put(block)
    r.start()
    deadline = time.time() + 10
    while time.time() < deadline and len(spans) < 2:
        time.sleep(0.05)
    r.stop()
    states = [(e.state, e.id, e.source) for e in events if e.state in ("final", "revise")]
    f1, f2 = [s for s in states if s[0] == "final"]
    assert ("revise", f1[1], "足のフット。") in states
    assert not any(s[0] == "revise" and s[1] == f2[1] for s in states)   # 結果一樣就不送
    assert states.index(f1) < states.index(("revise", f1[1], "足のフット。"))
    dur, (a, b), _ = spans[0]
    # 聽的範圍：這句前 0.5 秒～後 1 秒；span 是這句在那段聲音裡的位置
    assert abs(a - 0.5) < 0.15 and abs(dur - (b + 1.0)) < 0.15
    assert r.revised_count == 1 and r.revise_checks == 2


def test_merge_revision_keeps_edges():
    """延遲修正：開頭、結尾照原本的（重聽常在邊界少字或多抓到前後句的字），只換中間；差太多就不換。"""
    from live_translator.asr.streamer import merge_revision as m

    assert m("というわけで、こちら。", "けで、こちら") == "というわけで、こちら。"
    assert m("ぜひ、買ってください。", "ってください。") == "ぜひ、買ってください。"
    assert m("で、えっと、日本力の皆さんは、", "えっと、日本人の皆さんは、") == "で、えっと、日本力の皆さんは、".replace("日本力", "日本人")
    assert m("たくさんあったんですけど、", "たくさんあったんですけど、台") == "たくさんあったんですけど、"
    assert m("アマゾン等で買えますので、", "アマゾン等でね、買えますので、") == "アマゾン等でね、買えますので、"
    assert m("えー、また。", "えっと、一") == "えー、また。"   # 對錯位置


def test_short_utterance_cannot_switch_language():
    """短句被判成英文時不切換語言（I25：「どういうこと」聽成「Do it, do it」），夠長的句子才切。"""
    import numpy as np

    from live_translator.asr.streamer import WhisperEngine

    class FakeModel:
        def detect_language(self, audio):
            return "en", 0.9, [("en", 0.9), ("ja", 0.1)]

    eng = object.__new__(WhisperEngine)
    eng.language, eng.allowed, eng.current_lang, eng.model = "auto", ["ja", "en"], "ja", FakeModel()
    eng.switch_min_s = 2.5
    assert eng.detect(np.zeros(16000 * 2, np.float32)) == "ja"
    assert eng.detect(np.zeros(16000 * 3, np.float32)) == "en"
    eng.current_lang, eng.switch_min_s = "ja", 0.0
    assert eng.detect(np.zeros(16000 * 2, np.float32)) == "en"   # 0 = 舊行為


def test_language_switch_needs_consecutive_utterances():
    """lang_switch_confirm=2：連續兩句判成英文才切；中間夾一句日文就重新計算（I25）。"""
    import numpy as np

    from live_translator.asr.streamer import WhisperEngine

    answers = []

    class FakeModel:
        def detect_language(self, audio):
            lang = answers.pop(0)
            other = "ja" if lang == "en" else "en"
            return lang, 0.9, [(lang, 0.9), (other, 0.1)]

    eng = object.__new__(WhisperEngine)
    eng.language, eng.allowed, eng.current_lang, eng.model = "auto", ["ja", "en"], "ja", FakeModel()
    eng.switch_min_s, eng.switch_confirm = 0.0, 2
    a = np.zeros(16000 * 3, np.float32)
    answers[:] = ["en", "ja", "en", "en", "en"]
    assert [eng.detect(a) for _ in range(5)] == ["ja", "ja", "ja", "en", "en"]
    eng.switch_confirm = 1
    answers[:] = ["ja"]
    assert eng.detect(a) == "ja"   # 1 = 舊行為，一句就切


def test_refine_translate_lookahead():
    """精聽翻譯：下一句緊接著（間隔 ≤ translate_lookahead_s）時，和下一句一起翻、取第一行；隔太久或最後一句照常翻。"""
    from live_translator.config import Config
    from live_translator.refine import Line, translate_lines

    class Tr(FakeTranslator):
        def chat(self, system, user):
            return "1|看了下一句才懂\n2|下一句" if "1|" in user else "普通譯文"

    lines = [Line(0, 1, "着くじゃん"), Line(2, 3, "駅に"), Line(10, 11, "おわり")]
    translate_lines(lines, Tr(None), Config({"translate": {}, "refine": {"translate_lookahead_s": 3}}))
    assert [ln.target for ln in lines] == ["看了下一句才懂", "普通譯文", "普通譯文"]
    lines = [Line(0, 1, "着くじゃん"), Line(2, 3, "駅に")]
    translate_lines(lines, Tr(None), Config({"translate": {}, "refine": {"translate_lookahead_s": 0}}))
    assert [ln.target for ln in lines] == ["普通譯文", "普通譯文"]   # 0 = 關閉


def test_refine_translate_uses_stream_titles():
    """精聽翻譯：依每句的時間，把錄音旁 .meta.json 記的直播標題給翻譯當背景（和即時模式一樣，E95）。"""
    from live_translator.config import Config
    from live_translator.refine import Line, translate_lines

    seen = []

    class Tr(FakeTranslator):
        def chat(self, system, user):
            seen.append(self.topic)
            return "譯文"

    lines = [Line(1, 2, "今日は歌います"), Line(50, 51, "次の曲です"), Line(120, 121, "台湾の話をします")]
    titles = [(0.0, "(4) 【歌枠】うたう #ウタノライブ - YouTube"), (100.0, "雑談 - YouTube")]
    translate_lines(lines, Tr(None), Config({"translate": {}, "refine": {"translate_lookahead_s": 0}}), titles)
    assert seen == ["【歌枠】うたう", "【歌枠】うたう", "雑談"]

def test_tw_fixes_e127():
    from live_translator.translate.postprocess import fix_tw_terms
    assert fix_tw_terms("這玩意兒還真能切換攝像頭啊") == "這東西還真能切換鏡頭啊"
    assert fix_tw_terms("請她幫忙製作略縮圖") == "請她幫忙製作縮圖"
    assert fix_tw_terms("公交車一小時一班") == "公車一小時一班"
    assert fix_tw_terms("揮著熒光棒，花了三千日元") == "揮著螢光棒，花了三千日圓"
    assert fix_tw_terms("運營有在看嗎？記得點贊，我買了酸奶") == "營運有在看嗎？記得按讚，我買了優格"
    # 「節日元素」「假日元氣」不是貨幣
    assert fix_tw_terms("很有節日元素，假日元氣滿滿") == "很有節日元素，假日元氣滿滿"
    assert fix_tw_terms("畢竟互相沖突可不是好事") == "畢竟互相衝突可不是好事"   # E132


def test_too_long_ja_e128():
    from live_translator.translate.quality import too_long
    src = "のぼこさんのマネージャーさん、もっと緩和させてください、仕事の量を。"
    assert not too_long("のぼこ先生的經紀人，請再稍微減輕一下工作量吧。", src)
    assert too_long("羅博子小姐，這個畫面真糟糕！充電只有76%！太厲害了！前所未有的具有機器人特性！這應該就是吧？對了！這不是谷歌日曆嗎？羅博子小姐，你的安排太多了！今天一天就有兩件事，時間都安排得亂七八糟！", src)


def test_make_cc_ref_json3_lines(tmp_path):
    """新人組基準：YouTube CC（json3）轉成答案行，去掉剪輯者註解、片頭片尾的標題行（12-07）。"""
    import sys
    from live_translator.config import ROOT
    sys.path.insert(0, str(ROOT / "tuning" / "tools"))
    sys.path.insert(0, str(ROOT / "tuning" / "ocr_ref"))
    from make_cc_ref import json3_lines, pick

    ev = lambda t0, dur, text: {"tStartMs": t0, "dDurationMs": dur, "segs": [{"utf8": text}]}
    data = {"events": [ev(0, 20000, "宙科そぴあ"), ev(1000, 3000, "​今日は物理演算ゲーム（※補足）​"),
                       {"tStartMs": 4000, "dDurationMs": 10}, ev(4000, 2000, "※ここは解説"), ev(6000, 2000, "やっていきます【笑】"),
                       ev(8000, 30000, "チャンネル登録よろしく")]}
    f = tmp_path / "x.ja.json3"
    f.write_text(__import__("json").dumps(data, ensure_ascii=False), encoding="utf-8")
    lines = json3_lines(f)
    assert [l["text"].replace("​", "") for l in lines] == ["今日は物理演算ゲーム", "やっていきます"]
    assert lines[0]["start"] == 1.0 and lines[0]["end"] == 4.0
    # 有位置資訊時只收台詞位置（出現最多次的位置），別的位置是註解、名牌
    pe = lambda t0, text, pos: {"tStartMs": t0, "dDurationMs": 1000, "wpWinPosId": pos, "segs": [{"utf8": text}]}
    data2 = {"events": [pe(0, "台詞一", 2), pe(1000, "ポンコツ ポイント1", 6), pe(1000, "台詞二", 2), pe(2000, "鈴鳴つづり", 4), pe(3000, "台詞三", 2)]}
    f2 = tmp_path / "y.ja.json3"
    f2.write_text(__import__("json").dumps(data2, ensure_ascii=False), encoding="utf-8")
    assert [l["text"] for l in json3_lines(f2)] == ["台詞一", "台詞二", "台詞三"]
    names = [tmp_path / n for n in ["a.zh-Hans-x.json3", "a.zh-Hant-ZY7.json3", "a.ja-8yz.json3"]]
    assert pick(names, "ja").name == "a.ja-8yz.json3" and pick(names, "zh-Hant").name == "a.zh-Hant-ZY7.json3"

def test_make_en_ref_split_lines():
    """英文新人組：中英雙語燒錄字幕，上面中文、下面英文（英文常被切成好幾個框），遊戲選單不算（12-07）。"""
    import sys
    from live_translator.config import ROOT
    sys.path.insert(0, str(ROOT / "tuning" / "ocr_ref"))
    from make_en_ref import medoid, split_lines

    box = lambda x0, y0, x1, y1: [[x0, y0], [x1, y0], [x1, y1], [x0, y1]]
    res = [(box(330, 10, 950, 110), "因為我懶得走去廚房", 0.92), (box(250, 106, 400, 141), "because", 1.0),
           (box(383, 103, 1033, 144), "I was too lazy", 0.96), (box(20, 50, 120, 80), "PAUSE", 0.99)]
    zh, en, rows = split_lines(res, 1280)
    assert zh == "因為我懶得走去廚房" and en == "because I was too lazy" and rows == (10, 110, 103, 144)
    assert split_lines([(box(20, 50, 300, 80), "RESUME GAME", 0.99)], 1280) == ("", "", None)
    assert medoid(["so what was I", "so what wasI", "so what was I", "s0 wh"]) == "so what was I"


def test_eval_asr_en_norm():
    """英文組評分只比小寫字母和數字（OCR 會吃掉空格）。"""
    import sys
    from live_translator.config import ROOT
    sys.path.insert(0, str(ROOT / "tuning"))
    sys.path.insert(0, str(ROOT / "scripts"))
    from eval_asr_multi import en_norm

    assert en_norm("andIneededto confirm, it's 20!") == en_norm("And I needed to confirm it's 20")


def test_install_script_installs_silero_vad():
    """預設 asr.vad_mode: stateful 要 silero-vad 套件；它不在 pyproject 的 dependencies（要 --no-deps），
    安裝程式必須另外裝，否則朋友裝好後一開就「啟動失敗」（0.4.1，12-07）。"""
    from pathlib import Path

    import yaml
    root = Path(__file__).resolve().parents[1]
    cfg = yaml.safe_load((root / "config.example.yaml").read_text(encoding="utf-8"))
    if cfg["asr"].get("vad_mode") != "stateful":
        return
    ps = (root / "packaging" / "install.ps1").read_text(encoding="utf-8-sig")
    line = next((x for x in ps.splitlines() if "pip install" in x and "silero-vad" in x), "")
    assert line and "--no-deps" in line


def test_tray_left_click_opens_menu_and_hint_balloon():
    """系統匣「譯」圖示左鍵也開選單（12-08）；提醒通知被點不會開下載頁，只有「有新版」才會。"""
    import os

    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication, QSystemTrayIcon

    from live_translator.config import load_config
    from live_translator.overlay.window import OverlayWindow

    app = QApplication.instance() or QApplication([])  # noqa: F841
    w = OverlayWindow(load_config().overlay)
    shown, opened = [], []
    w.menu.popup = lambda pos: shown.append(pos)
    w._open_update = lambda: opened.append(1)
    w._tray_clicked(QSystemTrayIcon.Context)
    assert shown == []
    w._tray_clicked(QSystemTrayIcon.Trigger)
    assert len(shown) == 1
    w._balloon = "hint"
    w._message_clicked()
    assert opened == []
    w._balloon = "update"
    w._message_clicked()
    assert opened == [1]


def test_launcher_asks_before_closing(monkeypatch):
    """exe 在程式執行中再點：先問要不要關閉，回答「否」不能關（12-08）。"""
    import importlib.util
    from pathlib import Path

    path = Path(__file__).resolve().parents[1] / "launcher" / "launcher.py"
    spec = importlib.util.spec_from_file_location("launcher_under_test", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    stopped, started = [], []
    monkeypatch.setattr(mod.kernel32, "CreateMutexW", lambda *a: None, raising=False)
    monkeypatch.setattr(mod.kernel32, "GetLastError", lambda: 0, raising=False)
    monkeypatch.setattr(mod, "running_pid", lambda: 1234)
    monkeypatch.setattr(mod, "stop", lambda pid: stopped.append(pid))
    monkeypatch.setattr(mod, "start", lambda: started.append(1))
    monkeypatch.setattr(mod, "ask_close", lambda: False)
    mod.main()
    assert stopped == [] and started == []
    monkeypatch.setattr(mod, "ask_close", lambda: True)
    mod.main()
    assert stopped == [1234]


def _fake_release(version, tmp_path):
    """做一個假的新版安裝包（zip＋核對檔），回傳 (release json, 檔名→路徑)。"""
    import hashlib
    import zipfile

    z = tmp_path / f"OrangeLiveTranslate-{version}.zip"
    with zipfile.ZipFile(z, "w") as f:
        f.writestr("OrangeLiveTranslate/VERSION", version + "\n")
        f.writestr("OrangeLiveTranslate/src/live_translator/new_module.py", "X = 1\n")
        f.writestr("OrangeLiveTranslate/config.yaml", "不能覆蓋使用者的設定\n")
        f.writestr("OrangeLiveTranslate/install.ps1", "exit 0\n")
    sha = tmp_path / f"OrangeLiveTranslate-{version}.sha256.txt"
    sha.write_text(hashlib.sha256(z.read_bytes()).hexdigest() + f"  {z.name}\n", encoding="utf-8")
    rel = {"tag_name": f"v{version}", "assets": [
        {"name": z.name, "browser_download_url": f"https://example.invalid/{z.name}"},
        {"name": sha.name, "browser_download_url": f"https://example.invalid/{sha.name}"}]}
    return rel, {z.name: z, sha.name: sha}


def test_autoupdate_enabled_and_assets(tmp_path):
    """自動更新（12-08）：開發資料夾（有 .git）、auto: false、沒填 repo 都不更新；Release 要附 zip 和核對檔。"""
    from live_translator.autoupdate import enabled, pick_assets

    cfg = {"auto": True, "repo": "a/b"}
    assert enabled(cfg, tmp_path)
    assert not enabled({**cfg, "auto": False}, tmp_path)
    assert not enabled({**cfg, "repo": ""}, tmp_path)
    (tmp_path / ".git").mkdir()
    assert not enabled(cfg, tmp_path)
    rel, _ = _fake_release("9.9.9", tmp_path)
    assert pick_assets(rel)[0] == "9.9.9"
    assert pick_assets({"tag_name": "v9.9.9", "assets": []}) is None


def test_autoupdate_update_to_copies_files_and_keeps_private(tmp_path, monkeypatch):
    """下載→核對→解壓→覆蓋：新檔案寫進去、使用者的 config.yaml 不被覆蓋、暫存下載刪掉；核對不符就不動檔案。"""
    import shutil

    import live_translator.autoupdate as au

    root = tmp_path / "app"
    root.mkdir()
    (root / "config.yaml").write_text("我的設定\n", encoding="utf-8")
    rel, files = _fake_release("9.9.9", tmp_path)
    monkeypatch.setattr(au, "download",
                        lambda url, dst, progress=None: shutil.copy(files[url.rsplit("/", 1)[1]], dst))
    monkeypatch.setattr(au, "run_installer", lambda r, log: 0)
    msgs = []
    assert au.update_to(root, *au.pick_assets(rel), msgs.append) == "ok"
    assert (root / "src" / "live_translator" / "new_module.py").exists()
    assert (root / "VERSION").read_text(encoding="utf-8").strip() == "9.9.9"
    assert (root / "config.yaml").read_text(encoding="utf-8") == "我的設定\n"
    assert not (root / "cache" / "update").exists()
    # 核對檔對不上：不更新、不動檔案
    root2 = tmp_path / "app2"
    root2.mkdir()
    files["OrangeLiveTranslate-9.9.9.sha256.txt"].write_text("0" * 64, encoding="utf-8")
    assert au.update_to(root2, *au.pick_assets(rel), msgs.append) == "skipped"
    assert not (root2 / "VERSION").exists()


def test_autoupdate_zip_path_traversal_rejected(tmp_path):
    import zipfile

    import pytest

    from live_translator.autoupdate import extract

    z = tmp_path / "bad.zip"
    with zipfile.ZipFile(z, "w") as f:
        f.writestr("../evil.txt", "x")
    with pytest.raises(ValueError):
        extract(z, tmp_path / "out")


def test_autoupdate_flow_restart_and_no_retry_same_day(tmp_path, monkeypatch):
    """有新版：更新成功就重新啟動並回傳 True；失敗（還沒動檔案）就照常啟動，當天同一版不再試。"""
    import live_translator.autoupdate as au
    import live_translator.user_state as us

    monkeypatch.setattr(us, "PATH", tmp_path / "user_state.json")
    rel, _ = _fake_release("99.0.0", tmp_path)

    class UI:
        def say(self, t):
            pass

        def run_bg(self, fn):
            return fn()

        def done(self, t, ms=0):
            pass

    relaunched = []
    cfg = {"auto": True, "repo": "a/b"}
    ok = au.maybe_update(cfg, tmp_path, ["x"], fetch=lambda r: rel, run=lambda *a: "ok",
                         relaunch=lambda root, argv: relaunched.append(argv), ui_factory=UI)
    assert ok and relaunched == [["x"]]
    ok = au.maybe_update(cfg, tmp_path, [], fetch=lambda r: rel, run=lambda *a: "skipped",
                         relaunch=lambda root, argv: relaunched.append(argv), ui_factory=UI)
    assert not ok and len(relaunched) == 1
    tried = []
    au.maybe_update(cfg, tmp_path, [], fetch=lambda r: rel, run=lambda *a: tried.append(1) or "ok",
                    relaunch=lambda root, argv: None, ui_factory=UI)
    assert tried == []   # 今天已經失敗過
    old, _ = _fake_release("0.0.1", tmp_path)
    assert au.find_update(cfg, tmp_path, fetch=lambda r: old) is None   # 不比目前新


def test_install_script_update_mode_never_prompts():
    """自動更新在背景執行 install.ps1 -Update：不能停下來等輸入。"""
    from pathlib import Path

    ps = (Path(__file__).resolve().parents[1] / "packaging" / "install.ps1").read_text(encoding="utf-8-sig")
    assert "[switch]$Update" in ps
    for line in ps.splitlines():
        if "Read-Host" in line:
            assert "$Update" in line or "$Check" in line or "$q" in line, line


def test_overlay_toolbar_and_width(monkeypatch, tmp_path):
    """字幕視窗上方工具列和拉寬度（12-09）：按鈕和系統匣同步、寬度有上下限、高度跟著換行。"""
    import os

    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtCore import QPoint, QSettings
    from PySide6.QtWidgets import QApplication

    import live_translator.overlay.window as W
    from live_translator.config import load_config
    from live_translator.events import SubtitleEvent as E

    app = QApplication.instance() or QApplication([])  # noqa: F841
    ini = str(tmp_path / "overlay.ini")   # 不碰使用者真正的設定
    monkeypatch.setattr(W, "QSettings", lambda org, name: QSettings(ini, QSettings.IniFormat))
    paused = []
    w = W.OverlayWindow(load_config().overlay, on_pause=paused.append, language="ja")
    assert not w.bar.shown                      # 平常收起來
    assert w.bar.btn_lang.text().startswith("日文")
    w.bar.btn_rec.click()                       # 工具列的暫停鈕＝系統匣的「暫停」
    assert paused == [True] and w.act_pause.isChecked() and w.bar.btn_rec.paused
    w.act_pause.setChecked(False)
    assert paused == [True, False] and not w.bar.btn_rec.paused
    w._sync_language("en")
    assert w.bar.btn_lang.text().startswith("英文")
    assert "辨識模型" not in [a.text() for a in w.menu.actions()]   # 12-09 拿掉動畫腔後不再有選單

    w._on_event(E(1, "translated", "長い" * 30, "這是一句很長很長的翻譯" * 5, 0, 3))
    w.set_width(1400)
    w._fit_height()
    h_wide = w.height()
    w.set_width(100)                            # 太窄：停在最小寬度
    w._fit_height()
    assert w.width() == W.MIN_WIDTH and w.height() > h_wide
    w.set_width(10 ** 6)
    assert w.width() <= w._max_width()

    w.set_width(900)
    w._show_bar(False)
    assert w._edge_at(QPoint(3, 100)) == "left" and w._edge_at(QPoint(897, 100)) == "right"
    assert w._edge_at(QPoint(450, 100)) is None and w._edge_at(QPoint(3, 5)) is None   # 收起來的工具列那條不算
    w.set_opacity(0.45)
    assert QSettings(ini, QSettings.IniFormat).value("opacity") is not None
    w._fill_settings_menu()
    names = [a.text() for a in w.settings_menu.actions()]
    assert "字的大小" in names and "顯示原文" in names


def test_history_window_font_size(monkeypatch, tmp_path):
    """字幕紀錄視窗可以調字的大小（12-09）：按鈕、Ctrl＋滾輪，有上下限，會記住，重畫後內容還在。"""
    import os

    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtCore import QPoint, QPointF, QSettings, Qt
    from PySide6.QtGui import QWheelEvent
    from PySide6.QtWidgets import QApplication

    import live_translator.overlay.window as W
    from live_translator.events import SubtitleEvent as E

    app = QApplication.instance() or QApplication([])  # noqa: F841
    ini = str(tmp_path / "history.ini")   # 不碰使用者真正的設定
    monkeypatch.setattr(W, "QSettings", lambda org, name: QSettings(ini, QSettings.IniFormat))
    h = W.HistoryWindow()
    assert h.font_size == W.HISTORY_FONT[1]
    h.set_items([E(1, "translated", "こんにちは", "你好", 0, 1)])
    h.btn_bigger.click()
    assert h.font_size == W.HISTORY_FONT[1] + 1 and "你好" in h.view.toPlainText()
    wheel = QWheelEvent(QPointF(5, 5), QPointF(5, 5), QPoint(0, 0), QPoint(0, -120), Qt.NoButton,
                        Qt.ControlModifier, Qt.NoScrollPhase, False)
    h.eventFilter(h.view.viewport(), wheel)
    assert h.font_size == W.HISTORY_FONT[1]
    h.set_font_size(999)
    assert h.font_size == W.HISTORY_FONT[2] and not h.btn_bigger.isEnabled()
    assert W.HistoryWindow().font_size == W.HISTORY_FONT[2]   # 重開還記得


def test_overlay_narrow_and_hidden_by_history(monkeypatch, tmp_path):
    """字幕視窗可以拉很窄（工具列藏起圖示和語言膠囊）；開著字幕紀錄時先藏起字幕視窗，關掉再出現（12-09）。"""
    import os

    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtCore import QSettings
    from PySide6.QtWidgets import QApplication

    import live_translator.overlay.window as W
    from live_translator.config import load_config

    app = QApplication.instance() or QApplication([])  # noqa: F841
    ini = str(tmp_path / "s.ini")   # 不碰使用者真正的設定
    monkeypatch.setattr(W, "QSettings", lambda org, name: QSettings(ini, QSettings.IniFormat))
    w = W.OverlayWindow(load_config().overlay)
    w.set_width(300)
    assert w.width() == 300 and w.bar.logo.isHidden() and w.bar.pill.isHidden()
    w.set_width(900)
    assert not w.bar.logo.isHidden() and not w.bar.pill.isHidden()

    w.visibility, w.listening = "always", True
    assert w.should_show()
    w.open_history()
    assert not w.should_show() and not w.isVisible()
    w.history_win.chk_hide.setChecked(False)          # 不想藏：取消勾選
    assert w.should_show() and w.isVisible()
    w.history_win.chk_hide.setChecked(True)
    assert not w.isVisible()
    w.history_win.close()                              # 關掉紀錄：字幕視窗回來
    assert w.should_show() and w.isVisible()
    w.hide()


def test_history_window_follows_latest(monkeypatch, tmp_path):
    """字幕紀錄自動捲到最新；使用者往上捲就停在那裡，捲回最底下再跟著（12-09）。"""
    import os

    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtCore import QSettings
    from PySide6.QtWidgets import QAbstractSlider, QApplication

    import live_translator.overlay.window as W
    from live_translator.events import SubtitleEvent as E

    app = QApplication.instance() or QApplication([])
    ini = str(tmp_path / "h.ini")   # 不碰使用者真正的設定
    monkeypatch.setattr(W, "QSettings", lambda org, name: QSettings(ini, QSettings.IniFormat))
    h = W.HistoryWindow()
    h.resize(500, 300)
    h.show()
    bar = h.view.verticalScrollBar()
    items = [E(i, "translated", f"文{i}" * 5, f"譯文{i}" * 5, i, i + 1) for i in range(1, 60)]

    def add(n):
        items.extend(E(i, "translated", f"文{i}", f"譯{i}", i, i + 1) for i in range(len(items) + 1, len(items) + 1 + n))
        h.set_items(items)
        for _ in range(5):
            app.processEvents()

    add(0)
    assert bar.maximum() > 0 and bar.value() == bar.maximum()   # 一打開就在最新
    add(10)
    assert bar.value() == bar.maximum()                          # 新字幕進來：跟著到最新
    bar.triggerAction(QAbstractSlider.SliderPageStepSub)         # 使用者往上捲
    stay = bar.value()
    assert 0 < stay < bar.maximum()
    add(10)
    assert bar.value() == stay                                   # 停在原處
    bar.triggerAction(QAbstractSlider.SliderToMaximum)           # 捲回最底下
    add(10)
    assert bar.value() == bar.maximum()
    h.hide()


def test_overlay_minimize_to_bubble(monkeypatch, tmp_path):
    """工具列「—」縮小成小圓鈕，按一下展開回原位；縮小時新字幕不會讓字幕視窗跳出來（12-09）。"""
    import os

    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtCore import QSettings
    from PySide6.QtWidgets import QApplication

    import live_translator.overlay.window as W
    from live_translator.config import load_config
    from live_translator.events import SubtitleEvent as E

    app = QApplication.instance() or QApplication([])  # noqa: F841
    ini = str(tmp_path / "m.ini")   # 不碰使用者真正的設定
    monkeypatch.setattr(W, "QSettings", lambda org, name: QSettings(ini, QSettings.IniFormat))
    w = W.OverlayWindow(load_config().overlay)
    w.visibility, w.listening = "always", True
    w.move(100, 200)
    w._update_visible()
    assert w.isVisible()
    w.bar.btn_min.click()
    assert w.minimized and not w.isVisible() and w.bubble.isVisible()
    w._on_event(E(1, "translated", "こんにちは", "你好", 0, 1))
    assert not w.isVisible()                    # 縮小時不會被新字幕叫出來
    w.act_pause.setChecked(True)
    assert w.bubble.paused
    w.bubble.on_restore()
    assert not w.minimized and w.isVisible() and not w.bubble.isVisible()
    assert (w.x(), w.y()) == (100, 200)         # 回到原本的位置
    w.minimize()
    w._apply_visibility_mode("auto")            # 系統匣改顯示方式：取消縮小
    assert not w.minimized and not w.bubble.isVisible()
    w.hide()


def test_live_wording_and_tw_terms():
    """E140：直播譯文不用「老夫、學姐」；對岸用語修正；英文詞寫法不同時改回詞彙表的寫法。"""
    from live_translator.translate.fillers import live_wording
    from live_translator.translate.postprocess import fix_tw_terms
    from live_translator.translate.sakura import fix_latin_terms, too_short

    assert live_wording("わしもじゃ", "老夫也是") == "我也是"
    assert live_wording("先輩だ", "是學姐") == "是前輩"
    assert live_wording("お姉さんだ", "是學姐") == "是學姐"            # 原文沒有「先輩」就不動
    assert live_wording("先輩だ", "是學姐", ["學姐"]) == "是學姐"      # 詞彙表指定的譯文不動
    assert fix_tw_terms("贊喔，這篇報道由贊助商提供咯。") == "讚喔，這篇報導由贊助商提供囉。"
    assert fix_tw_terms("咯咯笑，贊成") == "咯咯笑，贊成"
    assert fix_latin_terms("玩GEO Guessr吧", ["GeoGuessr"]) == "玩GeoGuessr吧"
    assert fix_latin_terms("是菈米", ["菈米"]) == "是菈米"
    assert too_short("そうに決まってるじゃん!", "對！") and not too_short("はい!", "好")


def test_eval_tools_trim_ollama_log(monkeypatch):
    """評測工具翻完一段也要套用 Ollama 紀錄檔上限（12-13：程式沒開、只跑評測時長到 55GB）。"""
    import sys
    from pathlib import Path

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "tuning"))
    import live_translator.translate.ollama as ol
    import run_cases

    got = []
    monkeypatch.setattr(ol, "trim_ollama_log", lambda mb: got.append(mb) or 0)
    run_cases.trim_log({"log": {"trim_ollama_log_mb": 123}})
    run_cases.trim_log({})
    assert got == [123.0, 500.0]


def test_zh_fillers_leave_no_stray_punctuation():
    from live_translator.translate.fillers import strip_zh_fillers

    assert strip_zh_fillers("喂，拜託了。！") == "喂，拜託了。"
    assert strip_zh_fillers("有嗎？是嗎？。") == "有嗎？是嗎？"
    assert strip_zh_fillers("！討厭！！等一下！") == "討厭！！等一下！"
    assert strip_zh_fillers("城堡！？") == "城堡！？"
    assert strip_zh_fillers("！") == "！"


def test_watch_ollama_log_keeps_checking(monkeypatch):
    """程式開著時會重複檢查 Ollama 紀錄檔；某次失敗不會停掉；0＝不做。"""
    import threading

    import live_translator.translate.ollama as ol
    from live_translator.housekeeping import watch_ollama_log

    got, stop = [], threading.Event()

    def fake(mb):
        got.append(mb)
        if len(got) == 1:
            raise OSError("檔案被鎖住")
        if len(got) >= 3:
            stop.set()
        return 0

    monkeypatch.setattr(ol, "trim_ollama_log", fake)
    assert watch_ollama_log(0, 0.01, stop) is None
    t = watch_ollama_log(500, 0.01, stop)
    t.join(5)
    assert not t.is_alive() and got == [500, 500, 500]


def test_preflight_recognizes_our_process():
    """開工檢查：app.pid 的編號被別的程式拿去用時，不能當成本程式在執行（12-13 誤判）。"""
    import importlib.util
    from pathlib import Path

    p = Path(__file__).resolve().parents[1] / "tuning" / "nightly" / "preflight.py"
    spec = importlib.util.spec_from_file_location("preflight_under_test", p)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    assert m.looks_like_app("pythonw.exe|D:\\x\\pythonw.exe -m live_translator live")
    assert not m.looks_like_app("chrome.exe|chrome.exe --type=renderer")
    assert not m.looks_like_app("python.exe|python.exe other.py")
    assert m.looks_like_app("python.exe|") and m.looks_like_app("")   # 讀不到就保守當成是


def test_preflight_weekday_schedule(tmp_path, monkeypatch):
    """12-20：平日沒有 END_AT 就做到當天 19:00；今天已有早報或 18:00 後才觸發就不跑；END_AT 優先。"""
    import importlib.util
    from datetime import datetime
    from pathlib import Path

    p = Path(__file__).resolve().parents[1] / "tuning" / "nightly" / "preflight.py"
    spec = importlib.util.spec_from_file_location("preflight_under_test2", p)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    (tmp_path / "tuning" / "nightly").mkdir(parents=True)
    (tmp_path / "tuning" / "reports").mkdir(parents=True)
    monkeypatch.setattr(m, "ROOT", tmp_path)

    mon = datetime(2026, 12, 21, 9, 20)    # 週一
    sat = datetime(2026, 12, 19, 9, 20)    # 週六
    assert m.end_time(mon) == datetime(2026, 12, 21, 19, 0)
    assert m.end_time(sat) == datetime(2026, 12, 19, 17, 20)    # 週末：開始後 8 小時
    assert not m.done_today(mon)
    (tmp_path / "tuning" / "reports" / "nightly-20261221.md").write_text("x", encoding="utf-8")
    assert m.done_today(mon)
    (tmp_path / "tuning" / "nightly" / "END_AT").write_text("2026-12-21 21:00", encoding="utf-8")
    assert not m.done_today(mon)                                 # 使用者指定時間：照跑
    assert m.end_time(mon) == datetime(2026, 12, 21, 21, 0)
    assert not m.weekday_auto(datetime(2026, 12, 21, 18, 5))

def test_tw_wording_e148():
    """E148：想象→想像、賬→帳、谷歌→Google、精華里→精華裡、“”→「」；跨詞、地名、單位不動。"""
    from live_translator.translate.fillers import live_wording
    from live_translator.translate.postprocess import fix_tw_terms

    assert fix_tw_terms("比我想象中還快") == "比我想像中還快"
    assert fix_tw_terms("這是理想象徵") == "這是理想象徵"
    assert fix_tw_terms("你的賬號在谷歌上") == "你的帳號在Google上"
    assert fix_tw_terms("精華里剛好有") == "精華裡剛好有"
    assert fix_tw_terms("跑了十公里，吃拿坡里披薩") == "跑了十公里，吃拿坡里披薩"
    assert fix_tw_terms("說“不錯喔”") == "說「不錯喔」"
    assert live_wording("", "吶，咱們走吧，咱餓了") == "欸，我們走吧，我餓了"
    assert live_wording("", "大聲吶喊") == "大聲吶喊"


def test_title_names_add_nicknames_to_translation_glossary(tmp_path):
    """標題提到的成員才加暱稱（E149）；換標題拿掉；使用者的詞彙表優先；共用的詞彙表不會被改到。"""
    from live_translator.translate.base import build_translator

    f = tmp_path / "auto.yaml"
    f.write_text(chr(10).join(["members:", "  桃鈴ねね: {match: [桃鈴音音], hotwords: [ねね], zh: {ねね: 音音}}",
                               "  熱千めら: {match: [], zh: {めら: 梅拉}}", "  水宮枢: {match: [水宮樞]}"]), encoding="utf-8")
    g = {"めら": "使用者寫法"}
    cfg = {"provider": "ollama", "model": "hy-mt", "models": {"ja": "sakura"}, "auto_glossary": str(f)}
    t = build_translator(cfg, g)
    inner = t.by_lang["ja"]
    t.set_topic("音音擔憂分數差距【獅白牡丹/桃鈴音音/水宮樞】 - YouTube")
    assert t.glossary["ねね"] == inner.glossary["ねね"] == "音音" and "ねね->音音" in inner._glossary_lines(["ねねの番"])
    t.set_topic("雑談【ホロライブ/熱千めら】")
    assert inner.glossary == {"めら": "使用者寫法"}
    t.set_topic("")
    assert inner.glossary == g == {"めら": "使用者寫法"}
    t.set_title_names("【桃鈴ねね】")          # 評測工具直接呼叫這個，也要傳到裡面的模型
    assert inner.glossary["ねね"] == t.default.glossary["ねね"] == "音音"
    t.set_title_names("")
    assert inner.glossary == g
    off = build_translator({**cfg, "title_names": False}, g)
    off.set_topic("【桃鈴ねね】")
    assert "ねね" not in off.by_lang["ja"].glossary


def test_builtin_title_names_not_in_always_on_glossary():
    """成員表的 zh 只放「不能一律加」的暱稱：一律加的詞彙表裡已經有的就不用重複。"""
    from live_translator.asr.title_names import load_members
    from live_translator.config import load_glossary

    g = load_glossary(None, "data/auto_glossary.yaml")
    zh = {k: v for m in load_members("data/auto_glossary.yaml").values() for k, v in m["zh"].items()}
    assert zh["ねね"] == "音音" and not set(zh) & set(g)
    assert not {"こより", "はじめ", "ルイ"} & set(zh)


def test_make_zh_ref_drops_screen_counter():
    """中文參考稿：畫面上的訂閱數、倒數計時讀進字幕行尾時自動去掉；句子自己的數字、一般影片不動（12-15）。"""
    import sys
    from live_translator.config import ROOT
    sys.path.insert(0, str(ROOT / "tuning" / "ocr_ref"))
    from make_zh_ref import drop_counter

    mk = lambda texts: [{"start": float(i), "end": i + 1.0, "text": t} for i, t in enumerate(texts)]
    run = lambda texts: [x["text"] for x in drop_counter(mk(texts))]
    assert run(["恭喜兩百萬訂閱！2,002,021", "最棒了！2,002,023", "超爽的！2,024", "但如果是486", "因為我們吵架了",
                "新的東西啊6%", "現在的心情，022", "一步一步來2,002,067", "一步一步來2,002,069", "不過2,002,07!", "恭喜喔2,002,088"]) == [
        "恭喜兩百萬訂閱！", "最棒了！", "超爽的！", "但如果是486", "因為我們吵架了",
        "新的東西啊", "現在的心情", "一步一步來", "不過", "恭喜喔"]
    merged = drop_counter(mk(["好1:20:33", "好1:20:32", "快點1:20:31", "來了1:20:30", "結束1:20:29"]))
    assert [x["text"] for x in merged] == ["好", "快點", "來了", "結束"] and merged[0]["end"] == 2.0
    plain = ["我花了2,000,000圓", "今年是2026", "需要9小時", "對啊", "好喔", "真的", "然後", "我也是", "哈哈", "再見"]
    assert run(plain) == plain


def test_glossary_slang_only_when_slang():
    """「草→笑死」只用在口頭用語；天草、真的草不能被換掉。「ハッピ→法被」不能誤中ハッピー（E151）。"""
    from live_translator.translate.base import glossary_for, relevant_glossary
    from live_translator.translate.sakura import SakuraTranslator

    g = {"草": "笑死", "ハッピ": "法被", "配信": "直播"}
    for t in ["家建てんの大変で草", "言われてて草! え、でも", "草、なんでそこで死ぬの？", "めっちゃ草w", "草生える"]:
        assert relevant_glossary(g, [t]).get("草") == "笑死", t
    for t in ["天草市。", "煙草でも、", "浅草にある", "大量の草が生え始めた", "草って食えるんだよ", "草です。", "庭の草。"]:
        assert "草" not in relevant_glossary(g, [t]) and glossary_for(g, t)["配信"] == "直播", t
    for t in ["ハッピーターンは米", "ハッピーバースデー", "ハッピーエンドの先まで"]:
        assert "ハッピ" not in relevant_glossary(g, [t]), t
    for t in ["ハッピ欲しい", "発売したハッピの", "ハッピーの再販", "ハッピー欲しい"]:
        assert relevant_glossary(g, [t]) == {"ハッピ": "法被"}, t

    class Fake(SakuraTranslator):
        def __init__(self, out):
            super().__init__({"model": "sakura", "base_url": "http://127.0.0.1:1", "opencc": "s2twp"}, g)
            self.out = out

        def chat(self, system, user):
            return self.out

    assert Fake("从天草开始").translate("天草から") == "從天草開始"      # 以前會變成「從天笑死開始」
    assert Fake("盖房子真辛苦草").translate("家建てんの大変で草") == "蓋房子真辛苦笑死"
    assert Fake("天草\n真好笑草").translate_batch(["天草", "大変で草"]) == ["天草", "真好笑笑死"]


def test_make_zh_ref_zero_height_box():
    """中文參考稿：OCR 偶爾回傳高度 0 的字框，不能除以零（12-15 H0b0PC7m9yg）。"""
    import sys
    import numpy as np
    from live_translator.config import ROOT
    sys.path.insert(0, str(ROOT / "tuning" / "ocr_ref"))
    from make_zh_ref import read_line

    flat = lambda img: ([([[0, 5], [10, 5], [10, 5], [0, 5]], "字", 0.9)], None)
    assert read_line(flat, np.zeros((4, 4))) == ""


def test_chrf_ignores_zero_width():
    """評分：答案裡看不見的零寬字元（新人組每句都有 U+200B）不能算成字（12-18 E155）。"""
    import sys as _sys
    from pathlib import Path
    _sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tuning"))
    from eval_translation import chrf

    assert chrf("今天也謝謝大家", "​今天也​謝謝大家﻿") == chrf("今天也謝謝大家", "今天也謝謝大家")


def test_tw_fix_marine_name():
    """OpenCC 把「宝钟」轉成姓氏的「鍾」；寶鐘瑪琳的「鐘」要修回來（12-18 E160）。"""
    from live_translator.translate.postprocess import fix_tw_terms

    assert fix_tw_terms("寶鍾瑪琳～！寶鍾海盜團的船長") == "寶鐘瑪琳～！寶鐘海盜團的船長"
    assert fix_tw_terms("時鐘、鍾先生") == "時鐘、鍾先生"
    # 「欧拉」被當成數學家轉成「尤拉」、「阿夸」轉成「阿誇」
    assert fix_tw_terms("要是對拉尤拉前輩，尤拉尤拉！和阿誇一起") == "要是對拉歐拉前輩，歐拉歐拉！和阿夸一起"
    assert fix_tw_terms("尤拉公式也太誇張，謝謝誇獎") == "尤拉公式也太誇張，謝謝誇獎"
    assert fix_tw_terms("看電線杆就知道，在水俁開面店的老闆") == "看電線桿就知道，在水俁開麵店的老闆"
    assert fix_tw_terms("吃烏冬麵，玩彈珠檯") == "吃烏龍麵，玩彈珠台"
    assert fix_tw_terms("大姐頭擠了蛋黃醬給姐姐，小姐") == "大姊頭擠了美乃滋給姊姊，小姐"
    assert fix_tw_terms("業餘水平？這種高水平的對決") == "業餘水準？這種高水準的對決"
    assert fix_tw_terms("以新人的身份出席") == "以新人的身分出席"
    assert fix_tw_terms("我非常喜歡錶情包，看手錶") == "我非常喜歡表情包，看手錶"
    assert fix_tw_terms("學姐在網上說去桑拿，球掛在球網上") == "學姊在網路上說去三溫暖，球掛在球網上"
    assert fix_tw_terms("接龍游戲不氪金，開空調叫外賣") == "接龍遊戲不課金，開冷氣叫外送"
    assert fix_tw_terms("看著水平線，保持水平，的水平移動") == "看著水平線，保持水平，的水平移動"


def test_chrf_jp_glyph():
    """評分：OCR 讀到的日本字形（眞、説）和台灣字形算同一個字（12-18 E165）。"""
    import sys as _sys
    from pathlib import Path
    _sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tuning"))
    from eval_translation import chrf

    assert chrf("真的很好說", "眞的很好説") == chrf("真的很好說", "真的很好說")


def test_twphrases_keep_daily_words():
    """12-22 E174：OpenCC 台灣用詞表的電腦術語不能誤傷日常說法；真正的對岸說法仍要轉。"""
    from live_translator.translate.postprocess import postprocess

    for src, want in {
        "快打开门": "快打開門", "只要能打倒对象就行": "只要能打倒對象就行", "谢谢大家的支持": "謝謝大家的支持",
        "汤溢出来了": "湯溢出來了", "是循环系统呢": "是循環系統呢", "娱乐项目越来越多": "娛樂項目越來越多",
        "我不会放你通过这里": "我不會放你通過這裡", "就让我通过吧": "就讓我通過吧", "通过这个来检测": "透過這個來檢測",
        "居酒屋的菜单上有": "居酒屋的菜單上有", "从开始菜单里选": "從開始選單裡選", "主菜单键": "主選單鍵",
        "被登录为世界文化遗产": "被登錄為世界文化遺產", "登录不了": "登入不了",
        "用鼠标看屏幕上的视频": "用滑鼠看螢幕上的影片", "下载软件的信息": "下載軟體的資訊",
    }.items():
        assert postprocess(src, "s2twp", {}) == want


def test_tw_fix_common_words_e175():
    """12-22 E175：人工字幕慣用的說法（英文、日文、常常、平常、糟了、哇）。"""
    from live_translator.translate.postprocess import postprocess

    for src, want in {
        "英语没问题": "英文沒問題", "英语系的人": "英語系的人", "日语好难": "日文好難",
        "我平时经常这样": "我平常常這樣", "经常性的活动": "經常性的活動",
        "糟糕！糟糕了！": "糟了！糟了！", "真糟糕啊": "真糟糕啊", "呜哇，好厉害": "哇，好厲害",
    }.items():
        assert postprocess(src, "s2twp", {}) == want


def test_tw_fix_one_to_many_chars_e176():
    """12-22 E176：一簡對多繁轉錯的字；正確的用法不能被改到。"""
    from live_translator.translate.postprocess import fix_tw_terms

    for src, want in {
        "好懷唸啊": "好懷念啊", "自制的奶油醬汁": "自製的奶油醬汁", "強棒面的麵條": "強棒麵的麵條", "谷內屋制面廠": "谷內屋製麵廠",
        "都是你乾的": "都是你幹的", "你乾脆拿著": "你乾脆拿著", "幹得好乾得好": "幹得好幹得好", "沒采取措施": "沒採取措施",
        "福岡的細面": "福岡的細麵", "詳細面談": "詳細面談", "吃軟面": "吃軟麵", "醬汁里加了醋": "醬汁裡加了醋",
        "我來喂她吧": "我來餵她吧", "喂，她在": "喂，她在", "千鈞一髮": "千鈞一髮", "沒有自制力": "沒有自制力",
        "畫畫水平": "畫畫水準", "地面水平線": "地面水平線", "興高采烈": "興高采烈",
    }.items():
        assert fix_tw_terms(src) == want, src


def test_worker_repeated_shout_not_failed():
    """12-22 E178：連喊同一句時，前文已有一樣的譯文，不帶前文重翻的結果不能再被當成抄前文。"""
    from live_translator.translate.worker import TranslationWorker

    class Tr(FakeTranslator):
        glossary: dict = {}

        def translate(self, text, context=(), src_lang="ja"):
            return "森林之家！森林之家！森林之家！"

    w = TranslationWorker(Tr(""), lambda e: None, 4)
    ctx = [("森の家!", "森林之家！"), ("森の家!森の家!", "森林之家！森林之家！")]
    out, ok = w._repair("森の家!森の家!森の家!", "森林之家！森林之家！森林之家！", ctx, "ja")
    assert ok and out == "森林之家！森林之家！森林之家！"


def test_zh_half_width_punct_e179():
    """12-22 E179：中文後面的半形問號、驚嘆號換成全形；英文、數字後面不動。"""
    from live_translator.translate.fillers import strip_zh_fillers

    for src, want in {
        "那下一首歌是?": "那下一首歌是？", "碰5公司!": "碰5公司！", "哎呀?咦?": "哎呀？咦？", "Rock Star!": "Rock Star!",
        "怎麼辦啊！？？哎呀": "怎麼辦啊！？哎呀", "真的嗎？！": "真的嗎？！", "真的假的！？": "真的假的！？",
    }.items():
        assert strip_zh_fillers(src) == want, src


def test_glossary_repo_not_report():
    """12-22 E177：「レポ」是 repo；「レポート」（報告）、「レポラボ」（聽錯的 ねぽらぼ）不套用。"""
    from live_translator.translate.base import relevant_glossary

    g = {"レポ": "repo"}
    assert relevant_glossary(g, ["レポとかね。"]) == g
    assert relevant_glossary(g, ["レポート提出した"]) == {} and relevant_glossary(g, ["レポラボだ!"]) == {}
    assert relevant_glossary({"コロネ": "沁音"}, ["コロネスキーの皆さん"]) == {}


def test_chrf_ocr_fixed_typos():
    """12-22 E180：中文字幕 OCR 的固定錯字，評分前還原；正常的字不動。"""
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tuning"))
    from eval_translation import norm

    for bad, good in {"好属害": "好厲害", "因寫是第次": "因為是第一次", "會會不樣": "會不會不一樣", "怎辦": "怎麼辦",
                      "什麼磨意思": "什麼意思", "波雨卡": "波爾卡"}.items():
        assert norm(bad) == norm(good)
    assert norm("這想法不錯") == "這想法不錯" and norm("怎麼辦") == "怎麼辦"


def test_drop_extra_question_e182():
    """原文只有「!」、譯文卻寫「！？」時改成「！」；真的在問的不動。"""
    from live_translator.translate.fillers import live_wording

    assert live_wording("おもろすぎる!", "太有趣了吧！？") == "太有趣了吧！"
    assert live_wording("私の!全ての原点が!", "我的！？一切的原點！？") == "我的！一切的原點！"
    assert live_wording("何それ!やばい!", "那是什麼！？太扯了！？") == "那是什麼！？太扯了！"
    assert live_wording("マジで!?", "真的！？") == "真的！？"          # 原文有問號
    assert live_wording("それだろ!", "就是那個，對吧！？") == "就是那個，對吧！？"
    assert live_wording("", "太有趣了吧！？") == "太有趣了吧！？"      # 不知道原文就不動


def test_sakura_7b_glossary_rescue_e183():
    """7B 沒照詞彙表翻時，把詞換成中文再翻一次；沒有變好就留原來的。"""
    from live_translator.translate.sakura import SakuraTranslator

    def make(replies):
        t = SakuraTranslator({"model": "x", "opencc": "s2twp"}, {"ホロドリ": "Holodori"})
        asked = []

        def chat(_system, prompt):
            asked.append(prompt)
            return replies[len(asked) - 1]
        t.chat = chat
        return t, asked

    t, asked = make(["玩过霍罗多利的人都会知道", "玩过holodori的人都会知道"])
    assert t.translate("ホロドリやった人全員にバレるじゃん") == "玩過Holodori的人都會知道"
    assert len(asked) == 2 and "Holodoriやった人" in asked[1]
    # 第三次是羅馬字佔位（E230）；佔位也沒出現就保留第一次的譯文
    t, asked = make(["玩过霍罗多利的人都会知道", "玩过那个的人都会知道", "玩过这个的人都会知道"])
    assert t.translate("ホロドリやった人全員にバレるじゃん") == "玩過霍羅多利的人都會知道" and len(asked) == 3
    t, asked = make(["玩过Holodori的人都会知道"])
    assert t.translate("ホロドリやった人全員にバレるじゃん") == "玩過Holodori的人都會知道" and len(asked) == 1


def test_zh_punct_cleanup_e185():
    from live_translator.translate.fillers import strip_zh_fillers

    assert strip_zh_fillers("傳來了「我進去了，」的聲音") == "傳來了「我進去了」的聲音"
    assert strip_zh_fillers("看到小不點的話確實會……。") == "看到小不點的話確實會……"
    assert strip_zh_fillers("那場ＬＩＶＥ　太棒了") == "那場LIVE 太棒了"


def test_missed_terms_skip_inner_words_e183():
    """「キロメートル」裡的「メートル」不算漏譯；「マイクロメートル」不是公尺；貓叫聲不是安雅。"""
    from live_translator.translate.base import relevant_glossary
    from live_translator.translate.sakura import SakuraTranslator

    g = {"メートル": "公尺", "キロメートル": "公里", "アニャ": "安雅", "ねねち": "音音", "ねね": "音音"}
    t = SakuraTranslator({"model": "x", "opencc": "s2twp"}, g)
    assert t._missed_terms("3キロメートル走った", "跑了3公里") == {}
    assert t._missed_terms("3メートル走った", "跑了3米") == {"メートル": "公尺"}
    assert t._missed_terms("ねねちに50点", "我得到了50分") == {"ねねち": "音音"}
    assert "メートル" not in relevant_glossary(g, ["数十マイクロメートル"])
    assert "アニャ" not in relevant_glossary(g, ["ニャアニャア"]) and "アニャ" in relevant_glossary(g, ["じゃあ、アニャ!"])


def test_tw_units_and_ref_fix_e188_e189():
    import sys
    from pathlib import Path

    from live_translator.translate.base import relevant_glossary
    from live_translator.translate.postprocess import fix_tw_terms

    assert fix_tw_terms("深度1500米，直徑33釐米") == "深度1500公尺，直徑33公分"
    assert fix_tw_terms("跑了3千米，吃了2米飯，幾十微米") == "跑了3公里，吃了2米飯，幾十微米"
    assert "リリカ" not in relevant_glossary({"リリカ": "莉莉華"}, ["リリカルなのは"])
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tuning"))
    from eval_translation import fix_ref

    assert fix_ref("儒烏風亭螺鈿的電腦很卡", "newtalent") == "我的電腦很卡"
    assert fix_ref("儒烏風亭螺鈿的電腦很卡", "zh") == "儒烏風亭螺鈿的電腦很卡"      # 別組是真的在講她


def test_tw_game_names_e194():
    from live_translator.translate.postprocess import fix_tw_terms

    assert fix_tw_terms("怪物獵人和街頭霸王，還有生化危機") == "魔物獵人和快打旋風，還有惡靈古堡"
    assert fix_tw_terms("便利店買薯片，攀巖，手冢治虫") == "便利商店買洋芋片，攀岩，手塚治虫"
    assert fix_tw_terms("便利商店") == "便利商店"


def test_quality_hangul_e195():
    from live_translator.translate.quality import problems

    assert problems("特戰英豪有「디테이크」這種詞", "ヴァロラントでディテイクとか") == ["hangul"]
    assert problems("他說「안녕」", "안녕って言った") == []


def test_li_after_more_words():
    from live_translator.translate.postprocess import fix_tw_terms

    assert fix_tw_terms("嘴巴里好清爽，團體頻道里，沙拉里也有") == "嘴巴裡好清爽，團體頻道裡，沙拉裡也有"
    assert fix_tw_terms("拿坡里義大利麵") == "拿坡里義大利麵"


def test_sofia_alias_and_ref_glyphs_e192_e193():
    import sys
    from pathlib import Path

    from live_translator.asr.title_names import load_members

    zh = {k: v["zh"] for k, v in load_members("data/auto_glossary.yaml").items()}
    assert all(zh[m]["ソフィア"] == "索比亞" for m in ("宙科そぴあ", "鈴鳴つづり", "熱千めら", "百灯キョーコ"))
    assert "ソフィア" not in zh["獅白ぼたん"]
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tuning"))
    from eval_translation import norm

    assert norm("这里的拉面因爲那家伙好懷念") == norm("這裡的拉麵因為那傢伙好懷念")


def test_terms_only_when_e190():
    from live_translator.translate.base import relevant_glossary
    from live_translator.translate.fillers import live_wording

    g = {"ヤゴ": "YAGOO", "ポン": "PON", "ロケ": "外景"}
    def used(s):
        return sorted(relevant_glossary(g, [s]))
    assert used("おいヤゴ見てるか!") == ["ヤゴ"] and used("ヤゴー、ロケでもいいよ") == ["ヤゴ", "ロケ"]
    assert used("まだポンじゃない") == ["ポン"]
    assert used("ポンした方がいいの?ポンコツ、ピンポン、ロケット、ロケラン") == []
    assert live_wording("カメラを設置した", "設定了攝影機") == "設置了攝影機"
    assert live_wording("設定を変えた", "改了設定") == "改了設定"


def test_wrong_numbers():
    """數字譯錯才抓；折扣、24 小時制、國字、概數都算對（E198）。"""
    from live_translator.translate.quality import wrong_numbers as w

    for src, tgt in (("40%オフ。", "打8折。"), ("4.0止まりです。", "是5.0。"), ("洋菓子の9文字!", "西式點心這四個字！"),
                     ("ガチ2いらない", "不需要5啊")):
        assert w(tgt, src), (src, tgt)
    for src, tgt in (("40%オフ。", "打六折。"), ("3割引", "打七折"), ("21時スタート", "晚上9點開始"), ("0時には就寝", "晚上十二點就寢"),
                     ("2、3人倒れてた", "兩三個人倒了"), ("1万2000円", "一萬兩千日圓"), ("2万5000", "2.5萬"), ("30分", "半小時"),
                     ("50-50", "五五開"), ("2人以外", "除了她們倆"), ("1500円", "一千五百日圓"), ("20周年", "二十週年"), ("GTA6", "俠盜獵車手")):
        assert not w(tgt, src), (src, tgt)


def test_worker_fixes_wrong_number():
    """數字譯錯時不帶前文重翻；重翻還是錯就留原本的（E198）。"""
    from live_translator.events import SubtitleEvent
    from live_translator.translate.worker import TranslationWorker

    class Fake:
        glossary: dict = {}

        def __init__(self, second):
            self.second, self.calls = second, 0

        def translate(self, text, context=(), lang="ja"):
            self.calls += 1
            return "打8折。" if self.calls == 1 else self.second

    for second, want in (("打六折喔。", "打六折喔。"), ("打9折。", "打8折。")):
        w = TranslationWorker(Fake(second), lambda e: None)
        assert w._translate([SubtitleEvent(1, "final", "40%オフ。", "", 0, 1, "ja")])[0].target == want


def test_e197_e199_wording():
    from live_translator.translate.base import glossary_for
    from live_translator.translate.fillers import live_wording, strip_zh_fillers
    from live_translator.translate.postprocess import fix_tw_terms

    assert strip_zh_fillers("哎呀，這還真是難") == "這還真是難"
    assert strip_zh_fillers("哎呀！") == "哎呀！"
    assert strip_zh_fillers("沒錯沒錯，就是那樣") == "對對，就是那樣"
    assert live_wording("赤羽さんと話した", "跟赤羽同學聊過") == "跟赤羽桑聊過"
    assert live_wording("りんくん分かる?", "凜同學知道嗎？") == "凜君知道嗎？"
    assert live_wording("同級生の谷さん", "谷同學") == "谷同學"
    assert fix_tw_terms("數碼暴龍里的井蓋") == "數碼寶貝裡的人孔蓋"
    g = {"ブリーチ": "死神BLEACH", "リーチ": "立直", "メイプル": "楓之谷", "ウルト": "大招"}
    assert set(glossary_for(g, "ブリーチ3番隊の隊長")) >= {"ブリーチ"} and "リーチ" not in glossary_for(g, "ブリーチ3番隊の隊長")
    assert "ブリーチ" not in glossary_for(g, "髪をブリーチした")
    assert "リーチ" in glossary_for(g, "リーチ!") and "リーチ" not in glossary_for(g, "武器のリーチが長い")
    assert "ウルト" not in glossary_for(g, "ウルトラマン") and "メイプル" not in glossary_for(g, "メイプルシロップ")


def test_sakura_overlong_retries_without_context():
    """7B 把前一句接在譯文後面時，不帶前文重翻（E201）；抄到前句但長度正常的不動。"""
    from live_translator.translate.sakura import SakuraTranslator

    tr = SakuraTranslator({"model": "x"}, {})
    calls = []

    def fake(text, context):
        calls.append(bool(context))
        return "因為會發生啊，就只能想辦法擊潰了，之類的，或多或少" if context else "因為會發生啊"

    tr._translate_once = fake
    assert tr.translate("発生しちゃうから、", [("前", "就只能想辦法擊潰了，之類的，或多或少")]) == "因為會發生啊"
    assert calls == [True, False]
    calls.clear()
    tr.translate("もしかしたら発生しちゃうかもしれないから、それは仕方ないよね", [("前", "後")])
    assert calls == [True]


def test_peko_tail():
    """佩克拉的語尾「ぺこ」不當成人名：送翻前拿掉，譯文句尾補「佩可」（E203）。"""
    from live_translator.translate.fillers import add_tail, strip_ja_fillers

    for a, b in [("あきらめるのはまだ早いぺこ", "あきらめるのはまだ早い"),
                 ("諦めるのはまだ早いぺこ!ぺこらと走るぞ!", "諦めるのはまだ早い!ぺこらと走るぞ!"),
                 ("あと一歩及ばないぺこだけどな", "あと一歩及ばないけどな"),
                 ("これは審議ではないぺこですか?", "これは審議ではないですか?")]:
        assert strip_ja_fillers(a) == b
    for s in ("ぺこらだよ", "ぺこーらの走り", "ぺこちゃん", "はらぺこだよ", "お腹ペコペコ!", "ぺこあらぺこ!", "ぺこ", "ぺこりとお辞儀"):
        assert strip_ja_fillers(s) == s and add_tail(s, "你好！") == "你好！"
    assert add_tail("まだ早いぺこ!走るぞ!", "還太早了！要跑囉！") == "還太早了佩可！要跑囉！"
    assert add_tail("まだ早いぺこ", "現在放棄還太早了") == "現在放棄還太早了佩可"
    assert add_tail("走るぞ!", "要跑囉！") == "要跑囉！"
    # 在句子中間（「〜ぺこだけどな」「〜ぺこって書いてある」）只拿掉、不補
    assert add_tail("及ばないぺこだけどなーはっはっは", "還差一步呢，哈哈哈") == "還差一步呢，哈哈哈"
    assert add_tail("いい調子ぺこって書いてある。", "上面寫著「狀況良好」。") == "上面寫著「狀況良好」。"


def test_e204_e205_terms_context():
    """E204、E205：會和一般詞重疊的詞只在對的前後文套用。"""
    from live_translator.translate.base import relevant_glossary

    g = {"コンボ": "combo", "コボ": "kobo", "白神": "白上", "ロゴ": "logo"}
    for s, k in [("114コンボでした", "コンボ"), ("コボちゃんが貼って", "コボ"), ("白神さんの同期", "白神"), ("このロゴかっこいい", "ロゴ")]:
        assert k in relevant_glossary(g, [s])
    for s in ("ボコボコにされた", "開けコンボタン", "コンボイ司令官", "白神山地", "ロゴスの話"):
        assert not relevant_glossary(g, [s])


def test_e206_titles_context():
    """E206：作品名和一般詞同字時，看前後文才套用台灣譯名。"""
    from live_translator.translate.base import relevant_glossary

    g = {"ワンピース": "航海王", "ナルト": "火影忍者", "バイオ": "惡靈古堡", "エヴァ": "福音戰士", "スプラ": "斯普拉遁", "マリカ": "瑪利歐賽車"}
    for s, k in [("ワンピースのアニメ見た", "ワンピース"), ("ナルト好きなんだよね", "ナルト"), ("バイオ4やってた", "バイオ"),
                 ("エヴァ見た?", "エヴァ"), ("スプラやろう", "スプラ"), ("マリカの配信", "マリカ")]:
        assert k in relevant_glossary(g, [s])
    for s in ("白いワンピース着てる", "ラーメンのナルト", "ナルトたい焼き", "バイオマス", "バイオニア", "エヴァラボ", "フォーエヴァー", "スプラッシュ", "マリカちゃん"):
        assert not relevant_glossary(g, [s])


def test_e206_e207_postprocess():
    from live_translator.translate.postprocess import postprocess

    for a, b in [("只狼", "隻狼"), ("赛马娘", "賽馬娘"), ("咒术回战", "咒術迴戰"), ("世界计划", "世界計畫"), ("口袋妖怪", "寶可夢"),
                 ("土豆", "馬鈴薯"), ("卷心菜", "高麗菜"), ("圆珠笔", "原子筆"), ("烧麦", "燒賣")]:
        assert postprocess(a, "s2twp", {}) == b


def test_e207_daily_terms_context():
    from live_translator.translate.base import relevant_glossary

    g = {"セブン": "7-11", "レバー": "肝", "いくら": "鮭魚卵", "イクラ": "鮭魚卵", "もんじゃ": "文字燒", "ユニバ": "環球影城", "パフェ": "聖代"}
    for s, k in [("セブンに行って", "セブン"), ("レバー食べた", "レバー"), ("いくら丼", "いくら"), ("イクラ好き", "イクラ"),
                 ("もんじゃ焼き", "もんじゃ"), ("ユニバ行きたい", "ユニバ"), ("パフェ食べたい", "パフェ")]:
        assert k in relevant_glossary(g, [s])
    for s in ("ラッキーセブン", "レバーを引いて", "いくらですか", "いくら食べても", "マイクラ", "そんなもんじゃない", "ユニバース", "パフェクト"):
        assert not relevant_glossary(g, [s])


def test_e208_member_names_context():
    """E208：和一般詞重疊的成員名字，像人名時才套用。"""
    from live_translator.translate.base import relevant_glossary

    g = {k: "x" for k in ("フレア", "フワモコ", "オリー", "カエラ", "こぼちゃん", "すいちゃん", "かなたん", "ちょこ先", "おまるん")}
    for s, k in [("フレアと遊んだ", "フレア"), ("フワモコちゃん", "フワモコ"), ("オリー先輩", "オリー"), ("カエラさん", "カエラ"),
                 ("こぼちゃんが", "こぼちゃん"), ("すいちゃんは今日も", "すいちゃん"), ("かなたんと", "かなたん"), ("ちょこ先と", "ちょこ先"), ("おまるんが", "おまるん")]:
        assert k in relevant_glossary(g, [s])
    for s in ("フレアスカート", "太陽フレア", "フワモコな生地", "オリーブ", "木村カエラ", "でこぼちゃん", "どこかなたんだ"):
        assert not relevant_glossary(g, [s]), s


def test_e209_game_terms_context():
    from live_translator.translate.base import relevant_glossary

    g = {"天井": "保底", "ラグ": "延遲", "キャリー": "carry", "エイム": "瞄準"}
    for s, k in [("天井まで回した", "天井"), ("ラグがひどい", "ラグ"), ("キャリーしてくれて", "キャリー"), ("エイム悪い", "エイム")]:
        assert k in relevant_glossary(g, [s])
    for s in ("天井が高い部屋", "ラグビー見た", "フラグ立った", "キャリーケース", "クレイム"):
        assert not relevant_glossary(g, [s]), s


def test_e210_cut_tail_and_romaji():
    from live_translator.translate.fillers import strip_ja_fillers
    from live_translator.translate.quality import problems

    assert strip_ja_fillers("ますー。Amazon等でね、買えます") == "Amazon等でね、買えます"
    assert strip_ja_fillers("です。大好きなね") == "大好きなね"
    for s in ("ですから、行きます。", "ますます頑張る。はい", "ですよね。そう", "ますー。"):
        assert strip_ja_fillers(s) == s
    # 原文別處有英文，也要查出殘留拼音；原文本來就有的字、詞彙表指定的字不算
    assert "romaji" in problems("masu，可以在Amazon買到", "ますー、Amazonで買えます")
    assert "romaji" not in problems("今天玩demo", "今日はdemoやる")
    assert "romaji" not in problems("做repo也不錯", "レポもいいね", allowed=["repo"])


def test_e210_small_model_keeps_name():
    from live_translator.translate.sakura import SakuraSmallTranslator

    tr = SakuraSmallTranslator.__new__(SakuraSmallTranslator)
    tr.glossary = {"ウタノ": "ウタノ"}
    calls = []

    def once(text, context):
        calls.append(len(context))
        if context or "さん" not in text:
            return "她是第一次見面嘛，也是台灣人"
        return "ウタノ小姐也是第一次見面嘛"

    tr._once = once
    assert tr.translate("初めて会うわけじゃん、ウタノも", [("前", "前面")]) == "ウタノ也是第一次見面嘛"
    assert calls == [1, 0, 0]


def test_translate_terms_do_not_touch_hotwords():
    """只給翻譯用的詞不能和詞彙表的詞重複：重複時會從聽寫提示詞拿掉，悄悄改變聽寫結果（12-23 的 メン限，E211）。"""
    import yaml

    from live_translator.config import ROOT, glossary_hotwords, load_glossary

    auto = ROOT / "data" / "auto_glossary.yaml"
    only = yaml.safe_load(auto.read_text(encoding="utf-8"))["translate_terms"]
    base = yaml.safe_load((ROOT / "glossary.example.yaml").read_text(encoding="utf-8"))["terms"]
    hot = glossary_hotwords({}, load_glossary(ROOT / "glossary.example.yaml", auto), auto)
    lost = [k for k in base if k in only and k not in hot and any(ord(c) > 0x3000 for c in k)]
    assert not lost, lost


def test_e212_vtuber_terms_context():
    from live_translator.translate.base import relevant_glossary

    g = {"ゲーマーズ": "GAMERS", "中の人": "中之人", "コール": "應援", "歌ってみた": "翻唱", "セトリ": "歌單"}
    for s, k in [("ホロライブゲーマーズの猫又おかゆ", "ゲーマーズ"), ("中の人の話", "中の人"), ("コールの練習しよう", "コール"),
                 ("歌ってみた出しました", "歌ってみた"), ("セトリどうしよう", "セトリ")]:
        assert k in relevant_glossary(g, [s]), s
    for s in ("ゲーマーズの皆さん", "世の中の人", "家の中の人", "イコールして", "アルコールの話", "コールセンター", "一回歌ってみたけど難しい"):
        assert not relevant_glossary(g, [s]), s


def test_e214_terms():
    from live_translator.translate.base import relevant_glossary
    from live_translator.translate.postprocess import postprocess

    g = {"ワンちゃん": "機會"}
    assert relevant_glossary(g, ["ワンちゃんあるか?"]) and relevant_glossary(g, ["ワンちゃん勝てる"])
    assert not relevant_glossary(g, ["ワンちゃん可愛い"]) and not relevant_glossary(g, ["ワンちゃんがいる"])
    for a, b in [("踩刹车", "踩煞車"), ("第一次联动", "第一次連動"), ("看烟花", "看煙火"), ("手柄手教你", "手把手教你"),
                 ("积攒点数", "累積點數"), ("水平线", "水平線")]:
        assert postprocess(a, "s2twp", {}) == b


def test_e215_songs_places():
    from live_translator.translate.base import glossary_for
    from live_translator.translate.postprocess import fix_tw_terms

    g = {k: "x" for k in ("ロキ", "シャルル", "サザン", "ラッド", "すすきの")}
    for s in ("次はロキ歌おうかな。", "シャルルっていい曲だよね。", "昨日サザンのライブ行ってきた。", "昨日すすきのに行ってきた。"):
        assert len(glossary_for(g, s)) == 1, s
    for s in ("ロキが攻撃してきた。", "ブロッキング", "シャルル王の時代", "すすきの穂がきれい"):
        assert not glossary_for(g, s), s
    assert fix_tw_terms("在夜晚賓士的歌") == "在夜晚奔馳的歌"
    assert fix_tw_terms("他開賓士來") == "他開賓士來"


def test_e216_names_level():
    from live_translator.translate.base import glossary_for
    from live_translator.translate.postprocess import postprocess

    g = {"千葉": "千速", "ポラボ": "nePoLABO"}
    assert "千葉" in glossary_for(g, "じゃあ、千葉と私からいこう!")
    assert "千葉" not in glossary_for(g, "千葉県に住んでる")
    assert "ポラボ" not in glossary_for(g, "ネポラボ揃ったね")
    for s, want in (("想法水平好厲害。", "想法水準好厲害。"), ("普通水平對吧", "普通水準對吧"),
                    ("海面水平線", "海面水平線"), ("保持水平", "保持水平"), ("水平的方向", "水平的方向")):
        assert postprocess(s, None, {}) == want, s


def test_e217_brands_whole_word():
    from live_translator.translate.base import glossary_for

    g = {k: "x" for k in ("ドンキ", "ジャイアン", "ニトリ", "レゴ", "ガチャガチャ")}
    for s in ("ドンキで買った", "ジャイアンみたい", "ニトリ行ってきた", "レゴ作る", "ガチャガチャ回した"):
        assert len(glossary_for(g, s)) == 1, s
    for s in ("ドンキーコング", "ジャイアントパンダ", "ニトリル手袋", "アレゴリー", "ガチャガチャうるさい"):
        assert not glossary_for(g, s), s


def test_e218_abbr():
    from live_translator.translate.base import glossary_for
    from live_translator.translate.postprocess import fix_tw_terms

    g = {"インフル": "流感", "オールした": "通宵沒睡"}
    assert "インフル" in glossary_for(g, "インフルかかった")
    assert not glossary_for(g, "インフルエンサーになりたい。コントロールした。")
    assert fix_tw_terms("我貼了創可貼，買了煤氣灶。") == "我貼了OK繃，買了瓦斯爐。"


def test_e220_ingame_and_e221_sousou():
    from live_translator.translate.base import glossary_for
    from live_translator.translate.fillers import live_wording

    g = {k: "x" for k in ("ネザー", "ウパー", "色違い")}
    assert len(glossary_for(g, "ネザー行こう")) == 1
    assert len(glossary_for(g, "ポケモンの色違い出た")) == 1
    assert not glossary_for(g, "ネザーランドドワーフのウサギ、服の色違い買った")
    assert live_wording("そうそうそう。それで", "對了對了。然後") == "對對。然後"
    assert live_wording("あ、そういえば", "對了對了，") == "對了對了，"


def test_e222_characters():
    from live_translator.translate.base import glossary_for

    g = {"ゾロ": "索隆", "サンジ": "香吉士"}
    assert len(glossary_for(g, "ゾロとサンジ")) == 2
    assert not glossary_for(g, "ゾロ目出た！サンジュウ")


def test_e222_glossary_words_survive_opencc():
    from live_translator.translate.postprocess import postprocess

    g = {"リヴァイ": "里維", "デンジ": "淀治"}
    assert postprocess("里维说淀治来了", "s2twp", g) == "里維說淀治來了"
    assert postprocess("家里", "s2twp", g) == "家裡"


def test_e224_fps_terms():
    from live_translator.translate.base import glossary_for

    g = {k: "x" for k in ("グレ", "スモーク", "スナ", "野良", "安置", "チーター", "芋って")}
    for t in ("グレ投げまくって", "グレで困らせよ。", "スモーク焚いて", "スナに抜かれた", "野良の人強い", "安置どこ?", "チーターいるんだけど", "芋ってるやつ"):
        assert len(glossary_for(g, t)) == 1, t
    for t in ("あの子グレてた", "グレーゾーン", "スモークサーモン", "スナック食べる", "野良猫いた", "遺体安置所", "長芋って言う", "芋っておいしい", "動物園にチーターいるんだって", "リスナーさん"):
        assert not glossary_for(g, t), t


def test_capture_title_change():
    """聽譯中換影片：新標題會送到 on_capture；只有通知數變了不算換影片（I38）。"""
    import asyncio
    import json

    from live_translator.server.ws import WSServer

    class FakeWS:
        def __init__(self, msgs):
            self.msgs = [json.dumps({"type": "capture", "version": "99.0", **m}) for m in msgs]

        async def send(self, data):
            pass

        async def __aiter__(self):
            for m in self.msgs:
                yield m

    got = []
    srv = WSServer("127.0.0.1", 0, lambda: {}, on_capture=lambda on, title: got.append((on, title)))
    asyncio.run(srv._handler(FakeWS([
        {"on": True, "title": "雑談 - YouTube"}, {"on": True, "title": "(1) 雑談 - YouTube"},
        {"on": True, "title": "(1) ケーキ - YouTube"}, {"on": False, "title": ""},
        {"on": True, "title": "(2) ケーキ - YouTube"}])))
    assert got == [(True, "雑談 - YouTube"), (True, "(1) ケーキ - YouTube"), (False, ""),
                   (True, "(2) ケーキ - YouTube"), (False, "")]   # 最後一個是連線結束
    assert not srv._capture_title


def test_glossary_no_double_replace():
    """譯文已經是「再販售」時，詞彙表 再販→再販售 不會再換一次（12-24 使用者標記的句子出現「再販售售」）。"""
    from live_translator.translate.postprocess import apply_glossary

    g = {"再販": "再販售", "ポルカ": "波爾卡"}
    assert apply_glossary("對，是再販售。再販！", g) == "對，是再販售。再販售！"
    assert apply_glossary("ポルカ和波爾卡", g) == "波爾卡和波爾卡"


def test_hodori_hallucination():
    """伴奏段落的固定幻聽要擋掉；一般句子提到 Instagram 不受影響（I37）。"""
    from live_translator.asr.filters import is_hallucination

    assert is_hallucination("Instagram & Twitter ホドリ")
    assert is_hallucination("🐯 Sound Hodori 사운드 호돌이 サウンド ホドリ")
    assert not is_hallucination("InstagramとTwitterもフォローしてね")
    assert is_hallucination("※この動画は、私のチャンネルの字幕を使用しています。") and is_hallucination("Outro MusicOutro Music")
    assert not is_hallucination("この動画の字幕、すごいね")


def test_song_detector():
    """唱歌＝標題像歌回＋聲音持續不斷；聊天（句間會安靜）和一般標題都不算（I37）。"""
    import numpy as np

    from live_translator.asr.song import SongDetector, is_song_title

    assert is_song_title("【歌枠】クリスマス") and is_song_title("【KARAOKE/VTuber】") and is_song_title("Singing Stream")
    assert not is_song_title("【雑談】のんびり") and not is_song_title("Using a new PC") and not is_song_title("")
    loud, quiet = np.full(1600, 0.05, np.float32), np.full(1600, 0.001, np.float32)
    d = SongDetector()
    for i in range(300):   # 聊天：講 0.7 秒、停 0.3 秒
        assert not d.feed(loud if i % 10 < 7 else quiet, 0.1)
    got = [d.feed(loud if i % 20 else quiet, 0.1) for i in range(150)]   # 唱歌：幾乎不停
    assert got[-1] and not got[10]
    got = [d.feed(loud if i % 10 < 7 else quiet, 0.1) for i in range(150)]
    assert not got[-1]


def test_streaming_song_mode():
    """歌曲模式：標題是歌回、伴奏持續，人聲偵測沒反應也要出歌詞；一直編同一個詞就改顯示「♪ 歌曲中」。
    標題不是歌回時和以前一樣不出字幕（I37）。"""
    import queue
    import time

    import numpy as np

    from live_translator.asr.streamer import StreamingRecognizer
    from live_translator.events import SONG_NOTE

    class DeafVad:
        threshold = 0.5

        def feed(self, chunk):
            return 0.0

        def reset(self):
            pass

    def run(title, texts):
        class Eng:
            current_lang = "ja"
            n = 0

            def detect(self, audio):
                return "ja"

            def transcribe(self, audio, final, prompt=None, lang=None):
                self.n += final
                return texts[self.n % len(texts)]

        eng = Eng()
        eng.title = title
        q: "queue.Queue[np.ndarray]" = queue.Queue()
        ev = []
        r = StreamingRecognizer({"song_mode": "auto"}, q, ev.append, eng)
        r.vad = DeafVad()
        hum = np.random.default_rng(1).normal(0, 0.05, 1600).astype(np.float32)
        for _ in range(500):
            q.put(hum)
        r.start()
        t0 = time.time()
        while time.time() - t0 < 10 and not q.empty():
            time.sleep(0.05)
        r.stop()
        return ev

    lyrics = ["君の胸の奥まで届くメロディ", "雪の無い道を歩くには", "落ち葉を蹴飛ばすなよ", "今にまた転ぶぞ"]
    ev = run("【歌枠】クリスマス", lyrics)
    assert [e for e in ev if e.state == "final"] and all(e.song for e in ev if e.state == "final")
    assert not [e for e in run("【雑談】", lyrics) if e.state == "final"]
    ev = run("【歌枠】クリスマス", ["早送り早送り早送り"])
    assert not [e for e in ev if e.state == "final"]
    assert [e.target for e in ev if e.state == "translated"][:1] == [SONG_NOTE]


def test_worker_song_repeats_reuse_translation():
    """同一首歌重複的歌詞沿用第一次的譯文；聊天的句子、換歌之後都重新翻。"""
    from live_translator.events import SubtitleEvent
    from live_translator.translate.worker import TranslationWorker

    class Tr(FakeTranslator):
        glossary: dict = {}
        n = 0

        def translate(self, text, context=(), src_lang="ja"):
            Tr.n += 1
            return f"第{'一二三四五六'[Tr.n - 1]}種翻法的歌詞"

    w = TranslationWorker(Tr(""), lambda e: None, 4)
    w.check_numbers = False

    def go(i, text, t, song=True):
        return w._translate([SubtitleEvent(i, "final", text, start=t, end=t + 5, lang="ja", song=song)])[0].target

    a = go(1, "君の胸の奥まで届くようなメロディ", 100)
    assert go(2, "つまらない建前や嫌なこと", 106) != a
    assert go(3, "君の胸の奥まで届くようなメロディ。", 130) == a       # 副歌
    assert go(4, "君の胸の奥まで届くようなメロディ", 136, song=False) != a
    assert go(5, "君の胸の奥まで届くようなメロディ", 300) != a          # 隔很久：換歌了


def test_sakura_placeholder_rescue():
    """詞彙表的詞兩次都漏掉時，改用羅馬字佔位再翻；佔位沒原樣出現就保留原譯（E230）。"""
    from live_translator.translate.sakura import SakuraTranslator

    class Fake(SakuraTranslator):
        def __init__(self, third):
            super().__init__({"model": "sakura", "opencc": "s2twp"}, {"フランフラン": "Francfranc"})
            self.third = third

        def chat(self, system, user, options=None):
            src = user.splitlines()[-1]
            return self.third if "FURANFURAN" in src else "弗朗(N=18)兰(N=18)"

    src = "さっきのフランフランに戻るんだけど"
    assert Fake("回到刚才的Furanfuran吧").translate(src) == "回到剛才的Francfranc吧"
    assert Fake("回到刚才的弗兰弗兰吧").translate(src) == "弗朗(N=18)蘭(N=18)"
    # 較長片假名詞裡的一部分不換
    assert "Francfranc" not in Fake("Furanfuran").translate("フランフランズに行く")


def test_long_vowel_mark_in_chinese():
    from live_translator.translate.postprocess import postprocess

    assert postprocess("白ー", "s2twp", {}) == "白～"
    assert postprocess("不ー是ー吧！", "s2twp", {}) == "不～是～吧！"
    assert postprocess("キョーコ來了", "s2twp", {}) == "キョーコ來了"


def test_fa_zhi_gan_conversion_e231():
    from live_translator.translate.postprocess import postprocess

    for src, want in {
        "一直发呆": "一直發呆", "一直发抖": "一直發抖", "就算一直发射": "就算一直發射", "会随便乱发喔": "會隨便亂發喔",
        "她总是只让我看": "她總是只讓我看", "泡面也是只用一分钟": "泡麵也是只用一分鐘", "这可不是只唱一首歌": "這可不是只唱一首歌",
        "明明是自己干的": "明明是自己幹的",
        # 不能誤改的
        "直发很好看": "直髮很好看", "她的乱发": "她的亂髮", "有只猫": "有隻貓", "他一只手": "他一隻手", "千钧一发": "千鈞一髮",
    }.items():
        assert postprocess(src, "s2twp", {}) == want


def test_marvel_and_game_terms_e232():
    from live_translator.config import load_glossary
    from live_translator.translate.base import relevant_glossary
    from live_translator.translate.postprocess import postprocess

    g = load_glossary(None, "data/auto_glossary.yaml")

    def hit(text):
        return set(relevant_glossary(g, [text]).values())

    assert "靈敏度" in hit("感度つかめてきました") and "靈敏度" not in hit("皆さんからの好感度")
    assert "追逐戰" in hit("チェイス始まった!") and "追逐戰" not in hit("チェイスしろ!")
    assert "浩克" not in hit("シーハルクかわいい") and "女浩克" in hit("シーハルクかわいい")
    assert "萬磁王" in hit("どう考えてもマグニートが")
    assert postprocess("肌肉棒子来碍事", "s2twp", {}) == "肌肉男來礙事"


def test_subs_quality_repair_e233(tmp_path, monkeypatch):
    """影片字幕也逐句檢查：重複停不下來的單獨重翻，還是壞就不顯示；不當後面句子的前文。"""
    from live_translator.subtitles import youtube as yt
    from live_translator.subtitles.formats import Cue

    loop = "也多謝前先生大也謝謝" * 30

    class Tr:
        glossary = {}

        def __init__(self, single):
            self.single, self.ctx = single, []

        def translate_batch(self, lines, ctx, lang):
            self.ctx.append(list(ctx))
            return [loop if "声前" in ln else "好的" for ln in lines]

        def translate(self, line, ctx, lang):
            return self.single

    src = ["はい", "1声前さんダヤもありがとう", "うん", "そう"]
    cues = [Cue(i, i + 1, t) for i, t in enumerate(src)]
    tr = Tr("謝謝前先生的鑽石")
    list(yt.translate_cues(cues, tr, batch_size=2))
    assert [c.target for c in cues] == ["好的", "謝謝前先生的鑽石", "好的", "好的"]
    assert all(loop not in t for c in tr.ctx for _s, t in c)
    cues = [Cue(i, i + 1, t) for i, t in enumerate(src)]
    list(yt.translate_cues(cues, Tr(loop), batch_size=2))
    assert cues[1].target == "（翻譯失敗）"
    # 笑聲、連喊不算壞掉
    assert not yt.looks_broken("哈" * 30, "ははは") and not yt.looks_broken("不要" * 12, "やだ" * 12)
    assert not yt.looks_broken("好想開啊。" * 4, "開けたい。開けたい。開けたい。")
    assert yt.looks_broken("蝦子" * 150, "カニエビエビカニエビカニ")   # 原文有重複，但譯文長得離譜
    # 舊快取裡壞掉的句子會重翻
    monkeypatch.setattr(yt, "CACHE_DIR", tmp_path)
    old = [Cue(0, 1, src[0], "好的"), Cue(1, 2, src[1], loop)]
    yt.save_cache("AAAAAAAAAAA", "m", old, "ja")
    out = yt.translate_video("AAAAAAAAAAA", Tr("謝謝前先生的鑽石"), "m")
    assert [c.target for c in out] == ["好的", "謝謝前先生的鑽石"]


def test_subs_diamond_words_e233():
    from live_translator.subtitles.formats import Cue
    from live_translator.subtitles.youtube import fix_auto_words

    for src, want in {"ロゼさん大門ありがとう。": "ロゼさんダイヤモンドありがとう。", "せさん大ヤモンドありがとう": "せさんダイヤモンドありがとう",
                      "ありくまさんダヤありがとう": "ありくまさんダイヤモンドありがとう", "ウィルソンさんありがとう": "ウィルソンさんありがとう",
                      "大門さん、ありがとう": "大門さん、ありがとう", "ロゼさんダイヤモンドありがとう": "ロゼさんダイヤモンドありがとう"}.items():
        assert fix_auto_words([Cue(0, 1, src)])[0].source == want


def test_hair_vs_send_and_make_e235():
    from live_translator.translate.postprocess import postprocess

    for src, want in {
        "不明白发生了什么": "不明白發生了什麼", "不断发推文": "不斷發推文", "一直发呆": "一直發呆", "正在发消息": "正在發訊息",
        "自家制的芝麻酱": "自家製的芝麻醬", "日本制造": "日本製造", "盐味干拌面": "鹽味乾拌麵", "煎蛋卷": "煎蛋捲",
        # 真的是頭髮的不動
        "白发的吹雪": "白髮的吹雪", "长发很漂亮": "長髮很漂亮", "发型不错": "髮型不錯", "头发": "頭髮", "染发": "染髮",
        "千钧一发": "千鈞一髮", "我的发夹": "我的髮夾", "直发": "直髮", "银色短发": "銀色短髮", "绑头发": "綁頭髮", "控制住了": "控制住了", "限制": "限制",
    }.items():
        assert postprocess(src, "s2twp", {}) == want, src


def test_bie_and_joined_outro_e236():
    from live_translator.asr.filters import is_hallucination
    from live_translator.translate.postprocess import postprocess

    for src, want in {"别着急别着急。": "別著急別著急。", "那就别着急了": "那就別著急了", "别嘴硬了！上啊！": "別嘴硬了！上啊！",
                      "她在闹别扭": "她在鬧彆扭", "别别扭扭的": "彆彆扭扭的", "别的游戏": "別的遊戲"}.items():
        assert postprocess(src, "s2twp", {}) == want
    # 配樂段兩句片尾客套話連在一起
    assert is_hallucination("ご視聴ありがとうございました!チャンネル登録よろしくね!")
    assert not is_hallucination("ご視聴ありがとうございました!じゃあ次は歌枠でお会いしましょう!")
    assert not is_hallucination("今日のゲーム楽しかった!チャンネル登録よろしくね!")


def test_one_to_many_chars_e237():
    from live_translator.translate.postprocess import postprocess

    cases = {
        "是这个吗？托格！": "是這個嗎？托格！", "佩克拉，奇托科！": "佩克拉，奇托科！", "我是托洛斯": "我是托洛斯",
        "拜托你了": "拜託你了", "委托并送出": "委託並送出", "值得托付我": "值得託付我", "托千岁的福。": "託千歲的福。", "托你的福": "託你的福",
        "海斗先生": "海斗先生", "战斗开始": "戰鬥開始", "回归自然吧": "回歸自然吧", "遇到倒霉事": "遇到倒楣事",
        "来签个手机合约吧": "來簽個手機合約吧", "来抽签吧": "來抽籤吧", "中等长度的卷面！": "中等長度的捲麵！", "问卷发过来": "問卷發過來",
        "不是只考一次吗？": "不是只考一次嗎？", "大多只把我当朋友": "大多只把我當朋友", "总是只让我看": "總是只讓我看",
        "真的好小只": "真的好小隻", "有一只猫": "有一隻貓", "太聪明了吧？": "太聰明了吧？", "说明了一切": "說明了一切", "简单明了": "簡單明瞭", "了解了": "瞭解了", "那只玩偶": "那隻玩偶",
    }
    for src, want in cases.items():
        assert postprocess(src, "s2twp", {}) == want, src


def test_taiwan_wording_e238():
    from live_translator.translate.postprocess import postprocess

    for src, want in {"把帖子发到X上": "把貼文發到X上", "在X上发帖": "在X上發文", "发帖子": "發貼文", "写在评论区": "寫在留言區",
                      "大阪的大妈": "大阪的阿姨", "伟大妈妈": "偉大媽媽", "这仨人关系真好": "這三人關係真好"}.items():
        assert postprocess(src, "s2twp", {}) == want, src


def test_refine_song_whole_e244():
    """精聽：歌回的唱歌時段整段重聽，聊天的句子不動；標題不像歌回、或重聽字變少時沿用原本的（E244）。"""
    from types import SimpleNamespace as N

    import numpy as np

    from live_translator.config import Config
    from live_translator.refine import song_spans, transcribe_file

    rng = np.random.default_rng(0)
    talk = np.concatenate([np.r_[rng.normal(0, 0.05, 16000), np.zeros(16000)] for _ in range(20)])   # 說一秒停一秒
    song = rng.normal(0, 0.05, 90 * 16000)                                                            # 持續有聲音
    audio = np.concatenate([talk, song, talk]).astype(np.float32)
    spans = song_spans(audio)
    assert len(spans) == 1 and abs(spans[0][0] - 40) < 6 and abs(spans[0][1] - 130) < 6

    class Model:
        text = "あいうえおかきくけこさしすせそたちつてとなにぬねのはひふへほまみむめもやゆよらりるれろわをん" * 2

        def transcribe(self, a, vad_filter=True, **kw):
            if vad_filter:
                return iter([N(start=5, end=8, text="こんにちは皆さん", words=None, avg_logprob=-0.2),
                             N(start=60, end=62, text="ラララ", words=None, avg_logprob=-0.2)]), None
            return iter([N(start=20, end=26, text=self.text, words=None, avg_logprob=-0.2),
                         N(start=40, end=46, text="聞き取れない部分", words=None, avg_logprob=-1.5)]), None

    eng = N(model=Model(), hotwords={})

    def run(mode, title):
        cfg = Config({"asr": {"language": "ja"}, "refine": {"song_whole": mode, "retry_stuck": False}})
        return [ln.source for ln in transcribe_file(audio, cfg, eng, titles=[(0.0, title)])]

    assert run("auto", "【歌枠】うたうよ") == ["こんにちは皆さん", Model.text]
    assert run("auto", "【雑談】おしゃべり") == ["こんにちは皆さん", "ラララ"]
    assert run("on", "【雑談】おしゃべり") == ["こんにちは皆さん", Model.text]
    assert run("off", "【歌枠】うたうよ") == ["こんにちは皆さん", "ラララ"]
    Model.text = "お疲れ様でした"   # 聽不懂的歌只吐出幾個字：不採用
    assert run("on", "") == ["こんにちは皆さん", "ラララ"]


def test_whisper_token_cap():
    """聽寫字數上限（I42）：依聲音長度限制，寫到上限才停的當作失控、丟掉；提示詞太長放不下時不設，避免報錯。"""
    from types import SimpleNamespace as N

    import numpy as np

    from live_translator.asr.streamer import WhisperEngine

    got = {}

    class Model:
        hf_tokenizer = N(encode=lambda t, add_special_tokens=False: N(ids=list(t.strip())))
        tokens = 20

        def transcribe(self, audio, **k):
            got.update(k)
            return iter([N(text="見せてくれよ!", tokens=[1] * self.tokens, compression_ratio=1.0,
                           no_speech_prob=0.0, avg_logprob=-0.2)]), None

    eng = object.__new__(WhisperEngine)
    eng.cfg, eng.model, eng.hotwords, eng.current_lang = {}, Model(), {"ja": "あ" * 100}, "ja"
    a = np.zeros(16000 * 12, np.float32)
    assert eng.transcribe(a, True) == "見せてくれよ!" and got["max_new_tokens"] == 150
    eng.model.tokens = 150
    assert eng.transcribe(a, True) == ""
    assert eng._token_cap(12, "い" * 223, "ja") is None     # 100＋223＋150 放不下
    assert eng._token_cap(40, None, "ja") is None
    eng.cfg = {"max_tokens_per_s": 0}                       # 0＝關閉，和以前一樣
    assert eng.transcribe(a, True) == "見せてくれよ!" and got["max_new_tokens"] is None


def test_screen_dialog_lines():
    """畫面翻譯讀整個遊戲視窗：只留台詞，選單、按鈕（字小）和背景招牌（上半部）、標題圖案（字很大）不要。"""
    from live_translator.screen.reader import dialog_lines

    menu, sign, logo = (0, 1, 350, 22), (1050, 160, 1200, 200), (300, 380, 900, 520)
    talk = [(317, 596, 1049, 635), (318, 629, 609, 675)]
    button = (530, 705, 1260, 727)
    assert dialog_lines([menu, sign, logo, *talk, button], 731) == talk
    # 取名字的畫面（12-28 實測）：說明在中間、按鈕在右下角，只留說明那一段，才不會蓋住一大塊
    note, ok, cancel = (370, 380, 990, 420), (1050, 660, 1230, 700), (820, 660, 1010, 700)
    assert dialog_lines([note, cancel, ok], 731) == [note]
    assert dialog_lines([menu], 731) == [menu]          # 只有上半部有字：還是讀
    assert dialog_lines([], 731) == []
    assert dialog_lines([(5, 5, 300, 45)], 60, prefer_low=False) == [(5, 5, 300, 45)]   # 只框對話框


def test_screen_window_reader():
    """讀遊戲視窗：沒變的行不重讀、一直不變的行當成按鈕、台詞換掉時通知收起中文、同一句回來時再蓋上去。"""
    import numpy as np

    from live_translator.screen.reader import ScreenReader

    rng = np.random.default_rng(1)
    NAME, TALK = (100, 300, 200, 330), (100, 340, 500, 370)
    looks = {k: rng.integers(0, 255, (30, 400, 3), np.uint8) for k in ("a", "b", "c", "d")}
    label = rng.integers(0, 255, (30, 100, 3), np.uint8)
    words = {"a": "今日はいい天気だね", "b": "明日は雨が降るらしい", "c": "傘を持って行こうかな", "d": "そろそろ帰る時間だよ"}
    state = {"k": "a"}

    class Source:
        cropped, img_none = False, False

        def grab(self):
            if self.img_none:
                return None
            img = np.zeros((400, 640, 3), np.uint8)
            if state["k"]:
                img[300:330, 100:200] = label
                img[340:370, 100:500] = looks[state["k"]]
            return img

        def is_open(self):
            return False

    reads = []
    full = lambda: Source().grab()   # noqa: E731

    class FakeOcr:
        def find_lines(self, img):
            if not state["k"]:
                return []
            top = next((y for y in range(400 - img.shape[0] + 1) if (full()[y:y + img.shape[0]] == img).all()), 0)
            return [(b[0], b[1] - top, b[2], b[3] - top) for b in (NAME, TALK)]

        def read_lines(self, img, lines, ratio=4.0, talk=True):
            reads.append(len(lines))
            return [("セーブ", 0.99) if b[1] < 335 else (words[state["k"]], 0.98) for b in lines], "ja"

    got, cover, notes = [], [], []
    src = Source()
    reader = ScreenReader((0, 0, 0, 0), lambda t, k, lang: got.append(t), {"settle": 0.3}, on_status=notes.append,
                          ocr_factory=FakeOcr, source=src, on_cover=lambda what, layout: cover.append(what))
    reader.load()
    now = 0.0

    def run(n=8):
        nonlocal now
        for _ in range(n):
            reader.step(now)
            now += 0.25

    run()
    assert got == ["セーブ今日はいい天気だね"] and reads == [2]
    assert reader.layout.box == (100, 300, 500, 370) and reader.layout.size == (640, 400)
    state["k"] = "b"
    run()
    assert got[-1] == "セーブ明日は雨が降るらしい" and reads == [2, 1] and cover == ["gone"]   # 只重讀變的那一行
    state["k"] = "c"
    run()
    state["k"] = "d"
    run()
    assert got[-1] == "そろそろ帰る時間だよ"        # 「セーブ」連續幾句都沒變：是按鈕，不翻
    n = len(got)
    state["k"] = None
    run()
    assert cover[-1] == "gone"
    state["k"] = "d"
    run()
    assert cover[-1] == "again" and len(got) == n   # 同一句回來：不重翻，把中文再蓋上去
    src.img_none = True
    run(2)
    assert cover[-1] == "gone" and notes[-1] == "等遊戲開啟…" and reader.waiting


def test_screen_pick_game():
    """自動認遊戲：上次讀的優先；否則最上面、不是瀏覽器或聊天軟體的視窗。"""
    from live_translator.screen.target import GameWindow, WindowSource, pick_game

    chrome = GameWindow(1, "YouTube", "Chrome_WidgetWin_1", "chrome.exe")
    a, b = GameWindow(2, "A", "TVPMainWindow", "a.exe"), GameWindow(3, "B", "UnityWndClass", "b.exe")
    assert pick_game([chrome, a, b]) == a
    assert pick_game([chrome, a, b], b.key) == b
    assert pick_game([chrome, a], "closed.exe|X") == a
    assert pick_game([chrome]) is None
    s = WindowSource(a, crop=(0.25, 0.75, 0.5, 0.2))
    assert s.cropped and s.key == "a.exe|TVPMainWindow" and s._part(1280, 720) == (320, 540, 640, 144)


def test_screen_cover_layout():
    """蓋在台詞上的中文：範圍不超出遊戲畫面、日文很短時加寬、底色亮用深色字、只收目前這一句的譯文。"""
    from PySide6.QtWidgets import QApplication

    from live_translator.overlay.cover import CoverWindow, cover_box, fit_font, text_color
    from live_translator.screen.reader import Layout

    app = QApplication.instance() or QApplication([])
    x, y, w, h = cover_box((10, 690, 60, 718), 28, (1280, 720))
    assert x >= 0 and y >= 0 and y + h <= 720 and w >= 14 * 28
    assert text_color((250, 180, 200)).name() == "#1b1b1f" and text_color((20, 20, 40)).name() == "#ffffff"
    big, _ = fit_font("短句", 400, 60, 30)
    small, need = fit_font("這是一句非常長的中文台詞，" * 6, 400, 60, 30)
    assert small.pixelSize() < big.pixelSize() and need >= 60
    c = CoverWindow()
    c.pending(5, Layout((0, 0, 10, 10), 10, (0, 0, 0), (100, 100)))
    assert not c.translated(4, "上一句") and c.translated(5, "這一句")
    c.leave()
    assert c.gone and not c.isVisible()
    assert app is not None


def test_screen_ocr_retry_vivid():
    """讀字沒把握的行，用「鮮豔程度」再讀一次，留比較有把握的；有把握的行不重讀。"""
    import numpy as np

    from live_translator.screen.ocr import ScreenOcr, vivid

    img = np.zeros((40, 100, 3), np.uint8)
    img[:20] = (250, 140, 180)
    assert vivid(img)[0, 0].tolist() == [110, 110, 110] and vivid(img)[30, 0].tolist() == [0, 0, 0]
    o = object.__new__(ScreenOcr)
    o.lang, o.ja_error = "ja", None
    o.load_ja = lambda: None
    calls = []

    def fake(im, lines, ratio):
        calls.append(len(lines))
        if len(calls) == 1:
            return [("おはよう", 0.99, 0.99), ("ツインテーノ", 0.7, 0.8), ("まちがい", 0.8, 0.9)]
        return [("ツインテール", 0.97, 0.98), ("もっとちがう", 0.5, 0.6)]

    o._read_ja = fake
    reads, lang = o.read_lines(img, [(0, 0, 50, 10)] * 3)
    assert calls == [3, 2] and lang == "ja"
    assert reads == [("おはよう", 0.99), ("ツインテール", 0.97), ("まちがい", 0.8)]


def test_screen_grab_after_window_api():
    """認遊戲視窗用過系統函式之後，擷取螢幕一塊的舊方式還要能用（12-28 曾經互相影響而出錯）。"""
    import ctypes
    import sys

    from live_translator.screen.target import _api, list_windows

    if sys.platform != "win32":
        return

    list_windows()
    _api()
    assert ctypes.windll.gdi32.CreateCompatibleDC.restype is not ctypes.c_void_p
    assert ctypes.windll.user32.GetDC.restype is not ctypes.c_void_p


def test_screen_text_color():
    """學會遊戲台詞的顏色：背景一直換，每一句都有的顏色才是字；只有一句時還不能判斷。"""
    import numpy as np

    from live_translator.screen.ocr import TextColor, keep_color

    rng = np.random.default_rng(3)
    pink, tc = (247, 140, 179), TextColor()
    for i in range(4):
        img = rng.integers(0, 255, (40, 300, 3), np.uint8)
        img[10:20, 20:200] = pink
        tc.learn(img, [(0, 0, 300, 40)])
        if i == 0:
            assert tc.candidates() == []
    cols = tc.candidates()
    assert cols and np.linalg.norm(np.array(cols[0]) - np.array(pink)) < 30
    out = keep_color(img, pink)
    assert out[15, 100, 0] == 0 and out.shape == img.shape   # 字變黑，其他變淡
    assert out[:10].mean() > 150


def test_screen_selected_blocks():
    """使用者自己框選的範圍：每一段都翻、各自蓋；其中一段換掉時只收那一段；沒變的不重翻。"""
    import numpy as np

    from live_translator.screen.ocr import post
    from live_translator.screen.reader import ScreenReader

    assert post("9人の呪われレメイド達") == "9人の呪われしメイド達" and post("それレベル上がった") == "それレベル上がった"

    rng = np.random.default_rng(5)
    spots = [(100, 40, 400, 80), (100, 240, 420, 280), (100, 440, 380, 480)]
    looks = {k: rng.integers(0, 255, (40, 320, 3), np.uint8) for k in "abcd"}
    words = {"a": "呪われしメイド達", "b": "主君を持たぬメイド達", "c": "ただ怠惰に過ごすしかなかった", "d": "そこへ彼が現れた"}
    page = {"v": "abc"}

    class Source:
        cropped, title = True, ""

        def grab(self):
            img = np.zeros((560, 640, 3), np.uint8)
            for k, (x0, y0, x1, y1) in zip(page["v"], spots):
                img[y0:y1, x0:x1] = looks[k][:, :x1 - x0]
            return img

        def is_open(self):
            return True

    class FakeOcr:
        def find_lines(self, img):
            return spots[:len(page["v"])]

        def read_lines(self, img, lines, ratio=4.0, talk=True):
            return [(words[page["v"][spots.index(b)]], 0.98) for b in lines], "ja"

    got, cover = [], []
    r = ScreenReader((0, 0, 0, 0), lambda t, k, lang: got.append((t, r.layout)), {"settle": 0.3}, ocr_factory=FakeOcr,
                     source=Source(), on_cover=lambda what, layout: cover.append((what, layout)))
    r.load()
    for i in range(8):
        r.step(i * 0.25)
    assert [t for t, _l in got] == [words[k] for k in "abc"]
    assert all(la.many for _t, la in got) and [la.box for _t, la in got] == spots
    page["v"] = "adc"
    for i in range(8, 16):
        r.step(i * 0.25)
    assert [t for t, _l in got[3:]] == [words["d"]]
    assert len(cover) == 1 and cover[0][0] == "gone" and cover[0][1] is got[1][1]


def test_screen_covers_many():
    """框選時每一段各一個中文；平常的台詞永遠只有一個。"""
    from PySide6.QtWidgets import QApplication

    from live_translator.overlay.cover import Covers
    from live_translator.screen.reader import Layout

    app = QApplication.instance() or QApplication([])

    class Source:
        hwnd, fallback = 0, False

        def rect(self):
            return None

    c = Covers()
    c.start(Source())
    a, b = (Layout((0, y, 90, y + 10), 10, (0, 0, 0), (100, 100), many=True) for y in (0, 50))
    c.pending(1, a)
    c.pending(2, b)
    assert len(c.items) == 2 and c.translated(1, "第一段") and c.translated(2, "第二段") and not c.translated(9, "別句")
    assert [i.text for i in c.items] == ["第一段", "第二段"]
    c.leave(a)
    assert [i.text for i in c.items] == ["第二段"]
    one = Layout((0, 0, 90, 10), 10, (0, 0, 0), (100, 100))
    c.pending(3, one)
    c.pending(4, one)
    assert c.items == [] and c.translated(4, "台詞") and not c.translated(3, "上一句")
    c.leave()                      # 打開對話紀錄：台詞的中文先收起來
    c.pending(5, a)
    assert c.translated(5, "第一段") and c.main.gone and len(c.items) == 1
    c.leave()                      # 關掉紀錄：蓋回原本那一句，不是紀錄裡的字
    c.again(one)
    assert c.items == [] and c.main.text == "台詞" and not c.main.gone
    c.stop()
    assert c.items == [] and c.main is None and app is not None


def test_screen_page_auto():
    """不用框選：打開對話紀錄時每一段都翻（標題、小按鈕、「戻る」不翻），關掉後蓋回原本那一句。"""
    import numpy as np

    from live_translator.screen.reader import ScreenReader

    rng = np.random.default_rng(9)
    TALK = (100, 600, 700, 640)
    LOG = {(30, 10, 280, 93): "バックログ", (35, 139, 80, 163): "ジャンプ", (380, 154, 740, 194): "呪われしメイド達",
           (365, 364, 993, 402): "主君を持たぬメイド達", (370, 563, 1126, 601): "ただ怠惰に過ごすしかなかった",
           (1181, 667, 1244, 706): "戻る"}
    views = {"talk": {TALK: "今日はいい天気だね"}, "log": LOG}
    pics = {k: np.zeros((725, 1288, 3), np.uint8) for k in views}
    for k, v in views.items():
        for x0, y0, x1, y1 in v:
            pics[k][y0:y1, x0:x1] = rng.integers(0, 255, (y1 - y0, x1 - x0, 3), np.uint8)
    state = {"k": "talk"}

    class Source:
        cropped, title = False, ""

        def grab(self):
            return pics[state["k"]].copy()

        def is_open(self):
            return True

    class FakeOcr:
        def find_lines(self, img):
            full, n = pics[state["k"]], img.shape[0]
            top = next(y for y in range(725 - n + 1) if (full[y:y + n] == img).all())
            return [(b[0], b[1] - top, b[2], b[3] - top) for b in views[state["k"]] if b[1] >= top and b[3] <= top + n]

        def read_lines(self, img, lines, ratio=4.0, talk=True):
            return [(views[state["k"]][b], 0.98) for b in lines], "ja"

    got, cover = [], []
    r = ScreenReader((0, 0, 0, 0), lambda t, k, lang: got.append((t, r.layout.many)), {"settle": 0.3},
                     ocr_factory=FakeOcr, source=Source(), on_cover=lambda what, layout: cover.append(what))
    r.load()
    now = 0.0

    def show(k):
        nonlocal now
        state["k"] = k
        for _ in range(8):
            r.step(now)
            now += 0.25

    show("talk")
    assert got == [("今日はいい天気だね", False)]
    show("log")
    assert got[1:] == [("呪われしメイド達", True), ("主君を持たぬメイド達", True), ("ただ怠惰に過ごすしかなかった", True)]
    assert cover and set(cover) == {"gone"}
    show("talk")
    assert len(got) == 4 and cover[-1] == "again"


def test_screen_line_reader():
    """整行讀字：連續重複的格子算一個字、空白格隔開的才是疊字；有整行模型時不切段；載入失敗改用備援。"""
    import numpy as np

    from live_translator.screen.ocr import ScreenOcr, ctc_text

    chars = ["", "お", "前", "の"]
    def grid(ids):
        p = np.full((len(ids), 4), 0.02, np.float32)
        p[np.arange(len(ids)), ids] = 0.94
        return p
    text, conf = ctc_text(grid([0, 1, 1, 0, 1, 2, 2, 0, 3]), chars)
    assert text == "おお前の" and abs(conf - 0.94) < 1e-5
    assert ctc_text(grid([0, 0]), chars) == ("", 0.0)

    o = ScreenOcr.__new__(ScreenOcr)
    seen = []

    class Line:
        def read(self, crop):
            seen.append(crop.shape)
            return "お前の母ちゃん", 0.97

    o.line = Line()
    img = np.zeros((60, 900, 3), np.uint8)
    assert o._read_ja(img, [(0, 10, 900, 50)], 4.0) == [("お前の母ちゃん", 0.97, 0.97)] and seen == [(40, 900, 3)]


class _DocTranslator:
    """假的翻譯器：譯文＝「中」＋原文；記下送出去的每一批。"""
    model = "fake"

    def __init__(self, glossary=None, bad=()):
        self.glossary, self.sent, self.bad = dict(glossary or {}), [], bad

    def translate_batch(self, lines, context=(), lang="ja"):
        self.sent.append(list(lines))
        return ["文" * (len(x) // 2 + 1) for x in lines]

    def translate(self, text, context=(), lang="ja"):
        return "文"


def test_document_txt(tmp_path, monkeypatch):
    """翻譯文件：原始檔不動、排版保留、分隔線照抄、注音拿掉、對話補引號、讀得懂 Shift_JIS。"""
    from live_translator import documents as D

    monkeypatch.setattr(D, "CACHE_DIR", tmp_path / "cache")
    src = tmp_path / "話.txt"
    raw = "題名のはなし\n\n　二人の紳士《しんし》が歩いていた。\n-----\n「もう戻ろうと思う。」\n".encode("cp932")
    src.write_bytes(raw)
    tr = _DocTranslator()
    r = D.translate_document(src, lambda g: tr)
    assert tr.sent == [["題名のはなし", "二人の紳士が歩いていた。", "「もう戻ろうと思う。」"]]
    lines = r.path.read_text(encoding="utf-8-sig").split("\n")
    assert r.path.name == "話.zh-TW.txt" and src.read_bytes() == raw and (r.total, r.failed) == (3, 0)
    assert lines[1] == "" and lines[2].startswith("　文") and lines[3] == "-----"
    assert lines[4].startswith("「文") and lines[4].endswith("」")
    # 再翻一次：用上次的結果、不蓋掉舊檔；中日對照留原文
    tr2 = _DocTranslator()
    r2 = D.translate_document(src, lambda g: tr2, bilingual=True)
    assert tr2.sent == [] and "題名のはなし\n文" in r2.path.read_text(encoding="utf-8-sig")
    assert D.translate_document(src, lambda g: tr2).path.name == "話.zh-TW (2).txt"
    # 檔案旁邊的詞彙表會交給翻譯器，而且要整份重翻
    (tmp_path / "話.詞彙.txt").write_text("# 人名\n紳士＝紳士先生\n", encoding="utf-8")
    seen = []
    D.translate_document(src, lambda g: seen.append(g) or _DocTranslator(g))
    assert seen == [{"紳士": "紳士先生"}]


def test_document_srt_resume(tmp_path, monkeypatch):
    """srt：編號、時間照抄；中途停止後接著翻；翻壞的保留原文。"""
    import pytest

    from live_translator import documents as D

    monkeypatch.setattr(D, "CACHE_DIR", tmp_path / "cache")
    src = tmp_path / "a.srt"
    src.write_text("".join(f"{i + 1}\n00:00:{i:02d},000 --> 00:00:{i:02d},900\n{i}番目の\n字幕です\n\n" for i in range(20)),
                   encoding="utf-8")
    tr, n = _DocTranslator(), []
    with pytest.raises(D.Cancelled):
        D.translate_document(src, lambda g: tr, on_progress=lambda a, b: n.append((a, b)), cancelled=lambda: len(n) >= 2)
    assert n[-1] == (8, 20) and tr.sent[0][0] == "0番目の字幕です"
    assert not list(tmp_path.glob("*.zh-TW*"))
    tr = _DocTranslator()
    r = D.translate_document(src, lambda g: tr)
    assert sum(len(b) for b in tr.sent) == 12
    out = r.path.read_text(encoding="utf-8-sig")
    assert out.startswith("1\n00:00:00,000 --> 00:00:00,900\n文") and out.count("-->") == 20 and "字幕" not in out
    b = D.parse_txt("壊れた文章です。", "ja")[0]
    b.units[0].cue.target = D.FAILED
    assert D.render([b], ".txt", "ja") == "壊れた文章です。\n"


def test_document_csv(tmp_path, monkeypatch):
    """csv：只換掉要翻的格子，其他一個字都不動；一樣的格子只翻一次；對照是右邊多一欄。"""
    from live_translator import documents as D

    monkeypatch.setattr(D, "CACHE_DIR", tmp_path / "cache")
    src = tmp_path / "表.csv"
    raw = ('id,品名,説明,url\r\n001,"りんごの箱","甘い、""赤い""りんご\r\nおいしい<br>です",https://ja.example/りんご\r\n'
           '002,"りんごの箱",,画像/りんご.png\r\n"003",1.50,OK,\r\n')
    src.write_bytes(raw.encode("cp932"))
    tr = _DocTranslator()
    r = D.translate_document(src, lambda g: tr)
    sent = [x for b in tr.sent for x in b]
    assert sent == ["品名", "りんごの箱", "説明", '甘い、"赤い"りんご', "おいしい", "です"] and r.failed == 0
    out = r.path.read_bytes().decode("utf-8-sig")
    assert out == ('id,文文,文文,url\r\n001,"文文文","文文文文文文\r\n文文文<br>文文",https://ja.example/りんご\r\n'
                   '002,"文文文",,画像/りんご.png\r\n"003",1.50,OK,\r\n')
    two = D.translate_document(src, lambda g: tr, bilingual=True).path.read_bytes().decode("utf-8-sig")
    assert two.startswith("id,品名,文文,説明,文文,url\r\n") and '002,"りんごの箱","文文文",,,画像' in two
    # 沒有要翻的格子時，讀進來再寫出去要一模一樣（分號、Tab、缺引號、最後沒換行）
    for t in ("a;b;c\n1;2,5;3\n", "a\tb\n1\t2", 'x,"y\n1,2"3\n\n4,5\n', "a,b,\n,,\n"):
        assert D.Table(t).render() == t
    assert D.Table("a;b;c\n1;2,5;3\n").delim == ";" and D.Table("a\tb\n1\t2").delim == "\t"
    # 英文：句子才翻，欄位名稱和代碼不翻
    t = D.Table("key,text,ok\nitem_01,Open the door.,TRUE\nitem_02,Apple,en-US\nwarn,Run!,\n")
    assert t.guess_lang() == "en" and [c.source for c in t.parse("en")] == ["Open the door.", "Apple", "Run!"]
    # 一堆英文代碼旁邊只有一欄日文，也要當日文
    t = D.Table("long_identifier_name,asset path here,text\n" + "some_long_code,another long english text,はい\n" * 5)
    assert t.guess_lang() == "ja" and [c.source for c in t.parse("ja")] == ["はい"]
    # 譯文少了 {0}：保留原文、算翻失敗
    c = D.Table("{0}個ある\n").parse("ja")[0]
    c.units[0].cue.target = "有幾個"
    assert c.failed and c.target() is None
    c.units[0].cue.target = "有{0}個"
    assert c.target() == "有{0}個"
    c.units[0].cue.target = "{0}天后"
    assert c.target() == "{0}天後"
    # 對照：只有欄位名稱要翻的欄（價格）不多一欄；中日文一樣的欄位名稱加註
    t = D.Table("分類,価格\nりんご,100\n")
    for c, zh in zip(t.parse("ja"), ("分類", "蘋果", "價格")):
        c.units[0].cue.target = zh
    assert t.render(bilingual=True) == "分類,分類（中文）,価格\nりんご,蘋果,100\n"


def test_document_csv_fill(tmp_path, monkeypatch):
    """遊戲文本「編號,日文,中文」：譯文填進中文欄，其他欄不動，檔名不變，可以匯回遊戲。"""
    from live_translator import documents as D

    monkeypatch.setattr(D, "CACHE_DIR", tmp_path / "cache")
    src = tmp_path / "0100_話.csv"
    raw = ("\ufeff編號,日文,中文\r\n1,ユキ,ユキ\r\n2,「今日は、,「今天天气真好＃Ａ００」\r\n3,いい天気,\r\n4,＃Ａ００,\r\n5,」,\r\n"
           "6,M07_行動選択,改过的\r\n7,設定を開く。,\"打开,设置\"\r\n8,……,……。\r\n")
    src.write_bytes(raw.encode("utf-8"))
    tr = _DocTranslator()
    r = D.translate_document(src, lambda g: tr, bilingual=True)
    assert [x for b in tr.sent for x in b] == ["今日は、いい天気", "設定を開く。"] and r.path == tmp_path / "zh-TW" / src.name
    want = raw.replace("「今天天气真好＃Ａ００」", "「文文文文文＃Ａ００」").replace('"打开,设置"', '"文文文文"')
    assert r.path.read_bytes().decode("utf-8") == want and src.read_bytes() == raw.encode("utf-8")
    assert D.translate_document(src, lambda g: tr).path.parent.name == "zh-TW (2)"
    # 只是還沒翻完的表格：空格各自填，不要接在一起
    t = D.Table("編號,日文,中文\n1,はい,是\n2,いいえ,\n3,戻る,\n")
    t.parse(t.guess_lang())
    for c in t.blocks:
        c.units[0].cue.target = "文"
    assert t.render() == "編號,日文,中文\n1,はい,文\n2,いいえ,文\n3,戻る,文\n"
    # 翻失敗：留著原本的中文
    t.blocks[0].units[0].cue.target = D.FAILED
    assert "1,はい,是\n" in t.render()
    t.blocks[0].source, t.blocks[0].units[0].cue.target = "はい#D", "好"     # 換行代碼不見了也一樣
    assert t.blocks[0].failed and "1,はい,是\n" in t.render()


def test_document_split_and_errors(tmp_path):
    import pytest

    from live_translator import documents as D

    long = "これは長い文章です。" * 30
    parts = D.split_units(long, "ja")
    assert "".join(parts) == long and all(len(p) <= D.UNIT_CHARS for p in parts) and len(parts) > 1
    assert D.guess_lang("Hello there, how are you?") == "en" and D.guess_lang("東京に行く Tokyo") == "ja"
    with pytest.raises(D.DocumentError):
        D.guess_lang("今天天氣很好")
    units = [D.Unit("あ" * 100) for _ in range(20)]
    assert all(z - a <= 5 for a, z in D.batches(units)) and D.batches(units)[-1][1] == 20
    p = tmp_path / "x.pdf"
    p.write_bytes(b"%PDF")
    with pytest.raises(D.DocumentError):
        D.translate_document(p, lambda g: _DocTranslator())


def test_document_window(tmp_path, monkeypatch):
    """視窗：不支援的檔案說明原因、翻完通知、可以打開譯文。"""
    import time

    from PySide6.QtWidgets import QApplication

    from live_translator import documents as D
    from live_translator.overlay.docs import DocumentWindow

    monkeypatch.setattr(D, "CACHE_DIR", tmp_path / "cache")
    app = QApplication.instance() or QApplication([])
    a, b = tmp_path / "a.txt", tmp_path / "b.docx"
    a.write_text("今日はいい天気です。\n", encoding="utf-8")
    b.write_bytes(b"x")
    busy = []
    w = DocumentWindow(lambda g: _DocTranslator(g), on_busy=busy.append)
    w.add([a, b])
    t = time.time()
    while busy != [True, False] and time.time() - t < 5:
        app.processEvents()
        time.sleep(0.01)
    assert busy == [True, False] and w.last == tmp_path / "a.zh-TW.txt" and w.btn_open.isEnabled()
    assert "b.docx" in w.info.text() and "✓" in w.info.text()
    # 選檔視窗的篩選：全形括號 Qt 認不得，會一個檔案都不顯示
    from PySide6.QtWidgets import QFileDialog

    got = []
    monkeypatch.setattr(QFileDialog, "getOpenFileNames", lambda *a: got.append(a[3]) or ([], ""))
    w.pick()
    assert got[0].endswith("(*.txt *.srt *.csv)")
