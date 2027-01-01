# 夜間自動優化：執行手冊

排程任務啟動一個全新的 Claude 對話，照這份手冊做事。規劃與背景見 `tuning/夜間優化規劃-20261124.md`。

- **2027-01-01 起不設結束時間**（使用者：「你就繼續做 做到我要你停止」）：`END_AT` 寫成 `2099-12-31 23:59`，**收尾時不要刪它**，也不照 19:00 收工。每天做一次檢查點：pytest、案例、早報、清 `cache/nightly/` 用完的檔案、更新 `tuning/終極目標.md` 的現況與歷程，然後繼續做。使用者喊停時：建立 `PAUSE`、刪掉 `END_AT`、通知正在跑的對話。下面幾行是以前的安排，使用者喊停後才恢復適用。
- **期間**：2026-11-25 ～ 12-08 每晚 01:00 自動跑（試跑＋延長期）。**12-09 起使用者決定改成「使用者呼叫才開始」**：排程不再自動觸發，使用者按「Run now」或請白天的對話觸發。
- **12-20 起使用者決定：週一到週五 07:00～19:00 自動跑。** 排程每小時觸發一次（07:00～17:00），比較晚開電腦就從開機後的第一次觸發開始；已經有一個在跑（LOCK）或今天已經跑完（有今天的早報）的觸發會直接結束。使用者另外指定時間時仍由對話寫 `END_AT`，再用 `run_scheduled_task` 觸發（不要用 `update_scheduled_task` 的 `fireAt`，會清掉每小時的排程）。
- **時段**：什麼時候被觸發就什麼時候開始。結束時間看開工檢查印出的「這次結束時間」：有 `tuning/nightly/END_AT`（例：`2026-12-10 07:00`）就用它；平日 18:00 前自動觸發就是當天 19:00；其他（例：週末按 Run now）是開始後 8 小時。結束時間一定要停。
- **清單做完不提早收工**（12-18 使用者：「這是你的上班時間」）：照 `queue.md` 的「平日常駐待辦」自己找下一件事，一直做到收尾時間。
- **使用者不懂日文**：所有對錯都由 Claude 用資料判斷，不要把日文的對錯丟給使用者確認。
- **回報**：一律用台灣繁體中文、白話。

## 0. 一開始先做

1. **結束時間**：記下開工檢查印出的「這次結束時間」，之後所有時間判斷都以它為準（下面寫的「收尾時間」＝結束時間前 30 分）。
2. **暫停開關**：`tuning/nightly/PAUSE` 檔案存在 → 不做任何事，結束。使用者或其他對話可以用這個檔案叫停。
3. 讀 `CLAUDE.md`、**`tuning/終極目標.md`（使用者 12-25 訂的長期目標，選工作時優先做能讓它前進的）**、`tuning/nightly/RUNBOOK.md`（本檔）、`tuning/nightly/queue.md`、最近一份 `tuning/reports/nightly-*.md`、`tuning/experiments.md` 的最後幾項。
4. 執行開工檢查：
   ```
   .venv\Scripts\python.exe tuning\nightly\preflight.py
   ```
   - 結束碼 0：可以用顯示卡。
   - 結束碼 2：**使用者的程式正在用** → 不跑任何用顯示卡的評測，只做文字分析、寫程式，或什麼都不做。之後每小時重新檢查一次。
   - **結束碼 0、3 也要檢查有沒有在玩遊戲**（2027-01-01 教訓：只看 8765 漏掉遊戲，評測把處理器吃到 87%）：`source tuning/nightly/guard.sh; gaming`。在玩 → 不用顯示卡，處理器評測一次一個、最低優先權、綁在 4 個執行緒以內。每個用顯示卡的評測前跑 `wait_gpu`。
   - 結束碼 3：Ollama 沒開 → 不跑翻譯評測。
   - 結束碼 4：有暫停開關 → 不做任何事。
   - 結束碼 5：另一個對話正在跑夜間工作（`tuning/nightly/LOCK` 3 小時內更新過）→ 什麼都不做直接結束（不要寫早報，早報由正在跑的那個對話寫）。
   - 結束碼 6：平日自動觸發，但今天已經跑完，或 18:00 以後才觸發 → 什麼都不做直接結束（不要寫早報）。
   - **結束碼 0、2、3 都要馬上建立 `tuning/nightly/LOCK`**（12-20：每小時會再觸發一次，沒有 LOCK 就會有第二個對話跟著跑）。等使用者的程式關掉時，每次重新檢查都要更新它的時間；每開始一個評測也要更新；做完收尾後刪除。建立 LOCK 之後自己再跑 `preflight.py` 會得到結束碼 5（那是自己的 LOCK），這時看「程式行程」「8765 有人在聽」「錄音還在變大」三欄判斷使用者在不在用就好。
5. 存一份開工時的變更快照，早報會用到：
   ```
   git diff > tuning/nightly/patches/YYYYMMDD-start.patch
   ```
6. 若有 `mcp__ccd_host__request_keep_awake` 工具，就呼叫它，避免電腦睡眠。

## 1. 每晚的工作順序

1. 依 `queue.md` 由上往下做。每做完一項就打勾並寫結果；做不完的留到隔天。
2. **每開始一個超過 20 分鐘的步驟前，先看時間**：預估做不完、會超過收尾時間 → 不要開始，直接進入收尾。
3. **一次只跑一個用顯示卡的程式。**
   - 評測放背景跑；等它跑完，不要用 sleep 輪詢。
   - 評測進行中不要做其他吃 CPU 的事，例如另一個評測或 pytest。辨識評分會受電腦負載影響。
4. 收尾時間（結束時間前 30 分）起收尾：
   - 跑 `python -m pytest -q`。
   - 若當晚改了預設值，用最後的設定跑一次 `tuning/run_cases.py`。
   - 跑案例時另外加跑一次 `tuning/run_cases.py --warmup 30`（長時間串流狀態，E98）；兩種都不能有退步。
   - 請 Ollama 釋放模型：對每個載入中的模型送 `keep_alive: 0`。
   - **刪掉 `cache/nightly/` 裡今晚下載的影片與暫存**，並在早報寫上「資料總量 X GB／上限 5GB」（`tuning/benchmark/`＋`tuning/train_data/`）。
   - 寫早報。
   - 刪掉 `tuning/nightly/END_AT`（只給這一次用）。
5. 結束時間前結束。

## 2. 判斷規則（改動採用與否）

全部條件都達到才採用；採用就直接改 `config.example.yaml` 的預設值，或保留程式改動。

> **11-30 起量測會讀使用者的 `config.yaml`**（`run_cases.py`、`eval_translation.py`、`eval_asr_multi.py`、`eval_subs.py` 都用 `load_config()`）。使用者在 config.yaml 打開了 `asr.title_hotwords: true`（E105），所以之後的基準都是「打開」的狀態，和 11-30 以前的數字比較時要註明。11-30 下午使用者決定把它改成預設（`config.example.yaml` 也是 true），並把使用者的 `glossary.yaml` 整份併進 `glossary.example.yaml`（打包給其他人用，`packaging/`），所以預設值和量測時的狀態一致。
> **11-30 下午起**：①自動詞彙表搬到 **`data/auto_glossary.yaml`**（原本在 `tuning/`；要加詞改這裡）。②使用者的 config.yaml 把日文翻譯改成高精度版 `sakura-galtransl-7b-v3.7:q6`（E107），之後的翻譯基準都是 Q6，和之前比較要註明；`config.example.yaml` 預設仍是 IQ4_XS（給其他人用，顯示記憶體較省）。不要改使用者的 config.yaml。
> 後處理（`postprocess.py`、`fillers.py`）的改動可以用 `tuning/rescore.py` 對同一份譯文（`reports/translation-*.json`）重算，差異沒有跑次變動。

| 類型 | 必跑 | 採用條件 |
|---|---|---|
| 辨識（VAD、切句、模型、提示詞、過濾、修正清單） | `tuning/eval_asr_multi.py --only live`；`scripts/eval_asr.py`（公告：CER＋定稿延遲）；`tuning/eval_translation.py` 兩次；`tuning/run_cases.py` | ① 「漏聽＋聽錯」調校組、對照組都不變差，且至少一組明顯變好（≥0.3 個百分點）<br>② 對照組 CER 不變差<br>③ 「多字」沒有暴增（> 原本 1.5 倍時，先看是不是幻聽）<br>④ 翻譯 chrF 兩組都不下降（兩次平均）<br>⑤ run_cases 沒有退步 |
| 會改變切句時間點的改動 | 再加：實際播放速度的延遲（見下方） | 90% 原文延遲不能增加超過 0.3 秒 |
| 翻譯（模型、提示詞、後處理、詞彙表） | `eval_translation.py` 兩次；英文有影響時加 `eval_translation_en.py`；`run_cases.py` | chrF 不下降；差距 < 0.5 時要跑兩次以上；run_cases 沒有退步 |

- **實際播放延遲**：用 `tuning/test_config.yaml`（連接埠 8799），另外複製一份並加上要測的設定：
  ```
  .venv\Scripts\python.exe -m live_translator -c <設定檔> live --no-overlay --file tuning\benchmark\utano_announce.pcm
  ```
  從輸出的 `(+X.Xs)` 統計中位數和 90%。
- **數字變差時**，先比對實際差在哪裡：用 `cer_ops` 拆成錯字／漏字／多字，列出差最多的句子。調校組的答案是剪輯者字幕，「多字」很多是答案沒收的真實內容。
- **規則全部依 `CLAUDE.md` 第 2 節**。結果寫進 `tuning/experiments.md`（新編號接在最大號後面）；新發現的問題寫進 `tuning/issues.md`。

## 3. 可以做、不可以做

**可以（使用者 2026-11-24 已同意）**
- 下載日文 OCR 模型 **manga-ocr**（Hugging Face `kha-white/manga-ocr-base`，約 450MB）。
  - 要裝套件時先寫進早報再裝：`manga-ocr` 本身，只裝到專案 `.venv`，盡量 `--no-deps`，缺的相依套件逐一補。
- 下載 YouTube 剪輯影片（360p），存到 `cache/nightly/`。
  - **容量（11-27 使用者同意）**：`cache/nightly/` 暫存＋`tuning/benchmark/`＋`tuning/train_data/` 合計最多 **5GB**。夜間做到一半可以先留著（例如同一部影片要重讀），**收尾時一定全部刪掉 `cache/nightly/`**，不用問。
  - 只限夜間任務自己下載的檔案。
  - **向 YouTube 請求的上限（12-25 使用者：可以每天抓多部，但不要一次請求太多）**：一天抓幾部**不設上限**（2027-01-01 使用者：「我沒要你做這限制」，原本的一天 3 部是 Claude 自己加的），兩部之間至少隔 2 小時（Claude 訂的間隔，為了不要一次請求太多），被拒絕（403、429、要求登入）就等 4 小時再試（12-25 使用者要求），不要馬上換下一部。`make_ref.py`、`make_en_ref.py`、`make_zh_ref.py` 已內建 `tuning/yt_gate.py`；用指令列直接跑 yt-dlp 前也要先跑它，被拒絕就跑 `python tuning/yt_gate.py refused`。不要為了找影片連續查很多部的資料。
  - **下載被拒絕時自己更新 yt-dlp（2027-01-01 使用者：「以後遇到依樣問題記得自己更新」，不用再問）**：
    1. 先看警告和錯誤。「No supported JavaScript runtime」＝沒帶 `--js-runtimes node`（`yt_gate.py` 的 `YDL_SLEEP`、`CLI_SLEEP` 已內建）或缺 `yt-dlp-ejs`。
    2. 查 PyPI 有沒有新版。有的話先裝到另外的資料夾試：`pip install --no-deps --target <暫存資料夾> yt-dlp==新版 yt-dlp-ejs==對應版`（對應版號看 yt-dlp 的 `requires_dist`），抓剛才失敗的那部。
    3. 抓得到才更新 `.venv`（同樣兩個套件、`--no-deps`），再確認 `fetch_subtitles` 抓得到影片字幕（使用者的程式共用這個套件）、跑 pytest，結果寫進 `tuning/issues.md`。使用者的程式開著時先不要換。
    4. 只限 yt-dlp 和 yt-dlp-ejs，只從 PyPI 裝。要求登入（「not a bot」）或 429 是真的被擋，更新沒有用：不要繞過、不要用使用者的 cookie，照等 4 小時。
- 量測全部過關的改動，**直接改成預設**，早報說明。
- ~~Whisper LoRA 微調~~：**11-28 使用者決定停止**（E93 變差）。不要再收 Whisper 訓練資料、不要訓練、不要下載訓練資料集。

**不可以**
- 重開、關閉使用者的程式；用 8765 連接埠。
- 改系統設定（睡眠、驅動、WSL 等）。
- **git commit、push**（使用者要求時才做）。
- 覆蓋使用者的 `config.yaml`、`glossary.yaml`。
- 動到「開工時就有未提交變更、而且不是夜間任務改的」檔案。那可能是使用者或其他對話正在改的東西，例如 `extension/`；需要改時寫進早報。
- 刪除夜間任務以外的檔案或模型：實驗不採用的模型、Hugging Face 快取、Ollama 模型，只能列進早報等使用者同意。
- 下載上面沒列到的模型或套件：寫進早報，等使用者同意。

## 4. 早報 `tuning/reports/nightly-YYYYMMDD.md`

依序寫這些段落：
1. **一句話總結**：今晚有沒有讓字幕變好。
2. **改成預設的東西**：改了什麼、數字前後、為什麼。
3. **試了但不採用的**：數字與原因。
4. **資料**：新增了哪些答案影片、多少分鐘、哪位主播；累積多少小時，離 5 小時還差多少。
5. **需要使用者決定的事**：要下載的東西、要刪除的東西，各附大小。沒有就寫「無」。
6. **明天要做的**：`queue.md` 接下來幾項。
7. **變更快照**：
   - 存 `git diff > tuning/nightly/patches/YYYYMMDD-end.patch`。
   - 快照只留最近 20 份（`python -c "from live_translator.housekeeping import prune; prune('tuning/nightly/patches','*.patch',keep=20)"`，在 src 路徑下執行）；不能讓任何資料夾無限變大（專案 CLAUDE.md §4-9）。
   - 下載的影片、`cache/nightly/` 暫存在收尾時全部刪除（見 §1-4）。
   - 寫上還原方法：`git checkout -- . ; git apply tuning\nightly\patches\YYYYMMDD-start.patch` 可退回開工時的狀態；新建的檔案要另外刪除，所以列出今晚新建了哪些檔案。

最後一晚（12-01）另外寫一份 `tuning/reports/nightly-週報-20261201.md`（已完成）。延長期的最後一晚（12-11）另外寫 `tuning/reports/nightly-週報-20261211.md`：兩週總結、和 12-01 週報比較的數字變化、資料累積量，以及建議要不要繼續。
