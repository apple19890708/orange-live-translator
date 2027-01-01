"""E263（12-30）：後處理補「頭髮」與對岸說法。"""


def test_postprocess_e263():
    from live_translator.translate.postprocess import postprocess

    def go(t):
        return postprocess(t, "s2twp", {})

    assert go("我去吹个头发。") == "我去吹個頭髮。"
    assert go("剪了头发") == "剪了頭髮"
    assert go("石头发光了") == "石頭發光了"
    assert go("镜头发生什么") == "鏡頭發生什麼"
    assert go("额头发际线") == "額頭髮際線"
    assert go("堵车了。") == "塞車了。"
    assert go("好想组个乐队啊。") == "好想組個樂團啊。"
    assert go("军乐队来了") == "軍樂隊來了"
    assert go("刘海剪太短了。") == "瀏海剪太短了。"
    assert go("买了彩票，俯卧撑十次") == "買了彩券，伏地挺身十次"
    assert go("伙计们，我们开始吧") == "大家，我們開始吧"
    assert go("侄女和侄子") == "姪女和姪子"
    assert go("新手教程、亚克力、私信") == "新手教學、壓克力、私訊"
    assert go("几周前吃了盒饭") == "幾週前吃了便當"
