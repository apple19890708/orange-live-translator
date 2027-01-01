"""E265：英文常用說法只在翻英文時給模型參考。"""
from live_translator.translate.english import EnglishTerms

T = EnglishTerms({"chat": "聊天室", "superchat": "SC", "raid": "帶觀眾", "yap stream": "雜談直播", "stream": "直播",
                  "I'm cooked": "我死定了"})


def test_whole_word_any_case():
    assert T.find("SuperChat time!") == {"superchat": "SC"}
    assert T.find("The raiders are here") == {}
    assert T.find("Thanks for the raids!") == {"raid": "帶觀眾"}
    assert T.find("I\u2019m   cooked") == {"I'm cooked": "我死定了"}


def test_longer_phrase_first():
    assert T.find("this is a yap stream") == {"yap stream": "雜談直播"}
    assert T.find("a yap stream, my first stream") == {"yap stream": "雜談直播", "stream": "直播"}


def test_chat_means_viewers_only_when_addressed():
    for s in ("Chat, what should I do?", "Hi chat!", "Let me read chat.", "What do you think, chat?"):
        assert T.find(s) == {"chat": "聊天室"}, s
    for s in ("Let's chat about it.", "I had a nice chat with her.", "chat with me", "We chat every day"):
        assert T.find(s) == {}, s


def test_prompt_only_for_english():
    from live_translator.translate.hymt import HyMTTranslator

    t = HyMTTranslator({"model": "hy-mt2-1.8b", "opencc": "s2twp"}, {})
    t._english = T
    assert "SC" in t._prompt("a superchat", (), "en")
    assert "翻译成 SC" not in t._prompt("a superchat", (), "ja")
    off = HyMTTranslator({"model": "hy-mt2-1.8b", "opencc": "s2twp", "english_terms": False,
                          "auto_glossary": "data/auto_glossary.yaml"}, {})
    assert "翻译成" not in off._prompt("a superchat", (), "en")


def test_kept_names_are_not_too_long():
    """自我介紹保留英文名字，不能被當成「譯文太長」而顯示翻譯失敗。"""
    from live_translator.translate.quality import problems

    assert problems("嗨！我是Elizabeth Rose Bloodflame！", "Hi! I'm Elizabeth Rose Bloodflame!") == []
    assert "leak" in problems("嗨！我是Gigi，昨天我遭遇了很糟糕的事情，你知道我總是對所有人說好", "Hi! I'm Gigi!")


def test_crash_and_aim_need_context():
    t = EnglishTerms({"crashed out": "情緒失控", "my aim": "我的準度"})
    assert t.find("He crashed out over nothing.") and t.find("My aim is off today.")
    assert t.find("My computer crashed out of nowhere.") == {} and t.find("My aim in life is to be happy.") == {}
