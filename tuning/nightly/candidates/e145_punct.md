# E145 候選：刪口頭禪後殘留的標點（12-13，案例沒跑，尚未採用）

改 `src/live_translator/translate/fillers.py` 的 `strip_zh_fillers`。在 `out = re.sub(r"，+$", ...)` 那行之前加：

```python
    out = re.sub(r"([。，、])\s*[！？]+", r"\1", out)
    out = re.sub(r"([！？])\s*[。，、]+", r"\1", out)
```

最後一行改成：

```python
    out = out.lstrip("，、。 ").strip()
    return out.lstrip("！？，、。 ") or out
```

測試（加到 `tests/test_basics.py`）：

```python
def test_zh_fillers_leave_no_stray_punctuation():
    from live_translator.translate.fillers import strip_zh_fillers

    assert strip_zh_fillers("喂，拜託了。！") == "喂，拜託了。"
    assert strip_zh_fillers("有嗎？是嗎？。") == "有嗎？是嗎？"
    assert strip_zh_fillers("！討厭！！等一下！") == "討厭！！等一下！"
    assert strip_zh_fillers("城堡！？") == "城堡！？"
    assert strip_zh_fillers("！") == "！"
```

採用前要跑：`run_cases.py`（預設與 1.5B，各加 `--warmup 30`），沒有退步才採用。chrF 已量（1.5B 五組持平，標點不計分）。
