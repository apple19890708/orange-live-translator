# E128 候選：日文原文的「譯文太長」檢查（12-05 夜間，待使用者同意套用）

`src/live_translator/translate/quality.py` 開工時有別的對話留下的未提交改動，依手冊夜間不能動它，
所以只做離線統計、把改法放在這裡。

## 發現（I26）

12-05 夜間跑 `eval_translation.py --group train_zh` 時，`QHgP0HhbxCs` 50 秒這句：

- 原文：のぼこさんのマネージャーさん、もっと緩和させてください、仕事の量を。
- 第一次譯文：のぼこ先生的經紀人，請再稍微減輕一下工作量吧。（只有「のぼこ」殘留假名）
- 因為殘留假名，`worker._repair()` 不帶前文重翻，結果 Sakura 編出一大段原文沒有的話：
  「羅博子小姐，這個畫面真糟糕！充電只有76%！太厲害了！…這不是谷歌日曆嗎？…」，而且**被採用了**
  （重翻結果沒有殘留假名、也沒抄前文，現有檢查都抓不到）。

現在的 `too_long()` 只檢查英文原文；日文原文沒有長度檢查。

## 統計（12-01～12-05 的翻譯報告，不重複的 6897 句）

條件「譯文去空白後 ≥ 40 字，而且超過原文字數 2.5 倍」：只命中 **3 句，3 句都是壞掉的譯文**
（上面這句，和「4!ハテナだ!…」被譯成「？！」重複上百次的 2 句）。門檻 2.0 也只多 0 句，3.0 會漏掉上面這句。
**沒有任何正常譯文被誤判**，所以只會影響原本就壞掉的句子。

## 改法

```python
def too_long(target: str, source: str) -> bool:
    src = source or ""
    t = re.sub(r"\s", "", target or "")
    letters = len(_LATIN_ANY.findall(src))
    if letters < 0.6 * max(1, len(re.sub(r"\s", "", src))):
        # 日文為主：中文譯文通常比原文短；超過 2.5 倍（且至少 40 字）是編造或重複（12-05 E128）
        return len(t) >= 40 and len(t) > 2.5 * len(re.sub(r"\s", "", src))
    return len(t) >= 20 and len(t) > 1.0 * letters
```

效果（依 `_repair()` 現在的規則推算）：上面那句會改回第一次的譯文（只殘留「のぼこ」）；
「？！」重複的句子三次都太長時顯示「（翻譯失敗）」，不會再顯示一整排符號。

測試：

```python
def test_too_long_ja_e128():
    from live_translator.translate.quality import too_long
    src = "のぼこさんのマネージャーさん、もっと緩和させてください、仕事の量を。"
    assert not too_long("のぼこ先生的經紀人，請再稍微減輕一下工作量吧。", src)
    assert too_long("羅博子小姐，這個畫面真糟糕！充電只有76%！太厲害了！前所未有的具有機器人特性！這應該就是吧？對了！這不是谷歌日曆嗎？羅博子小姐，你的安排太多了！", src)
```

## 套用後要跑

`python -m pytest -q`、`tuning/run_cases.py`（含 `--warmup 30`）、`eval_translation.py --zh-ocr` 兩次
（只會改到少數壞掉的句子，分數應該持平）。
