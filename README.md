# Orange Live Translate

> 資料夾與程式套件仍叫 `live-translator`／`live_translator`（只改了顯示名稱）。

本機 GPU 即時日文／英文翻中字幕。語音辨識（Whisper）和翻譯（Ollama 本機模型）都在自己的顯示卡上跑，不送資料到外部、不用錢。設計見 [PLAN.md](PLAN.md)。

## 需求

- Windows 10/11、NVIDIA 顯示卡（開發環境：RTX 5070 Ti 16GB）
- Python 3.12（`py -3.12`）
- [Ollama](https://ollama.com)，並下載翻譯模型：
  - `ollama pull hf.co/SakuraLLM/Sakura-GalTransl-7B-v3.7:IQ4_XS`（日翻中專用，顯示記憶體超過 8GB 時用）
  - 顯示記憶體 8GB 以下改用 Sakura-1.5B：裝好套件後執行 `.\.venv\Scripts\python.exe -m live_translator.small_model`（下載官方檔案約 3.6GB，在本機壓成 1.9GB 的 Q8）
  - `ollama pull hf.co/tencent/Hy-MT2-1.8B-GGUF:Q8_0`（英文、日英夾雜及其他，約 1.9GB；騰訊官方 GGUF）

## 安裝

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e .[dev]
```

第一次執行會自動下載 Whisper 模型（large-v3 約 3GB）。

## 使用

### 開啟／關閉

雙擊 **`OrangeLiveTranslate.exe`** 開啟；要關閉時，在右下角系統匣的「譯」圖示按一下（左鍵、右鍵都可以）→「結束」。已經開著時再雙擊 exe，會先問要不要關閉。
執行紀錄在 `logs/app.log`。

### 聽譯網頁影片（預設）

1. 安裝 Chrome 擴充功能（只要做一次）：開 `chrome://extensions` → 打開右上角「開發人員模式」→「載入未封裝項目」→ 選本專案的 `extension` 資料夾。
2. 開啟 `OrangeLiveTranslate.exe`。
3. 在要聽譯的影片分頁，按工具列的擴充功能圖示 →「**聽譯這個分頁**」（或按 `Alt+Shift+L`）。
4. 只會聽這個分頁的聲音，遊戲、Discord 等其他聲音不會被收進來。再按一次就停止。

### 切換語言（日文／英文）

- 擴充功能選單的「聽譯語言」，或桌面字幕視窗右鍵 →「聽譯語言」。
- **自動**：每句自動判斷日文或英文。日文句子裡夾著一段英文（連續三個以上單字）或整句英文時，會改用通用模型翻譯（日翻中專用的 Sakura 會把整段英文原封不動留著）；只夾一兩個英文單字就由 Sakura 直接翻。顯示記憶體 8GB 以下時，通用模型放在處理器翻（不佔顯示記憶體，每句慢約 0.5 秒），手動選「英文」才改用顯示卡。**日文**／**英文**：鎖定只聽該語言，判斷不準或混語時用。
- 兩邊選單會同步，關掉重開也會沿用擴充功能上次的選擇。
- **顯示記憶體跟著選擇走**（只有手動切換時才換，不會自動判斷）：選**英文**會立刻移出日文翻譯模型 Sakura（省約 4.3GB，只留英文模型 2.3GB）；選**日文**或**自動**會先載入 Sakura，英文模型用到才載入、用完 5 分鐘退出。

### 沒在用時自動關閉模型

- **影片字幕翻完、又沒在聽譯**：語音辨識和翻譯模型立刻全部關閉，把顯示記憶體讓出來。翻好的字幕照常顯示。
- **停止聽譯 1 分鐘後**也會關閉；1 分鐘內又按聽譯就不用重新載入。
- 載入新影片或開始聽譯時會自動重新載入，約 10 秒；聽譯開頭那段聲音會先留著，載好後補翻。
- 設定在 `idle.release`（改成 `false` 就一直留著）和 `idle.after_listen_sec`。`audio.source: system`（聽整台電腦的聲音）時一直在聽，不會自動關閉。

### 分辨說話者（多人直播、聯動時）

- 桌面字幕視窗右鍵（或右下角「譯」圖示、工具列齒輪）→「**分辨說話者（多人直播用）**」，打勾就開，會記住選擇。第一次打開會下載模型（約 65MB，來源：sherpa-onnx 官方 GitHub；NVIDIA Nemotron 3 Diarization，OpenMDW 1.1 授權）。
- 字幕前面會出現 ①②③，每個人一種顏色，最多 8 人；編號照開口順序，還不能顯示名字。一句話中間換人說時，會在句尾切成兩句分開顯示；切不開的會標成 ①②（不想切：`speakers.split: false`）。只有一個人說話時不會出現。
- 標示會比字幕晚一點出來（最多約 2.5 秒），聲音很像或同時講話時可能標錯。
- 用處理器跑，不佔顯示卡。字幕紀錄和「精聽這一場」也會標；影片字幕（YouTube 現成字幕）不會。

### 省顯示卡模式（邊看直播邊玩遊戲時）

- 桌面字幕視窗右鍵（或右下角「譯」圖示、工具列齒輪）→「**省顯示卡模式（玩遊戲時用）**」，打勾就開，再按一次關掉。不用重開程式，會記住選擇。
- 打開後日文翻譯改用省記憶體版（比高精度版 q6 少約 1.8GB），英文句子改用處理器翻（不再多佔 2.3GB，每句慢約 0.5 秒，第一句約 1.8 秒）。語音辨識不變。剛切換後的第一句會慢幾秒。
- 日文平常就用省記憶體版的人，只有英文那一項有差別。顯示記憶體 8GB 以下的電腦本來就是最省的組合，不會出現這個選項。
- 換成哪個日文模型由 `translate.save_gpu_ja` 決定；要先用 `ollama pull` 下載，沒有下載就維持原本的日文模型並跳出通知。

### 字幕顯示在哪裡

- **桌面字幕視窗**：任何網站都會顯示。**預設只在聽譯時出現**（只看影片字幕翻譯時自動收起），系統匣右鍵「字幕視窗」或擴充功能選單「桌面字幕視窗」可改成一直顯示／隱藏。**滑鼠滾輪往上捲**可看舊字幕（30 秒沒動或捲回底部就回到即時）；**雙擊字幕框**開「字幕紀錄」視窗，列出全部字幕和時間，可選取複製。左鍵拖曳移動，左右邊緣可拉寬度。**滑鼠移到字幕上會出現工具列**：暫停／繼續、聽譯語言、字幕外觀、字幕紀錄、縮小成小圓鈕、隱藏或結束；右鍵或系統匣圖示也有同樣的功能。灰色斜體是辨識中的暫定文字，白色粗體是譯文。
- **YouTube 影片上**：只顯示「影片原有字幕」的翻譯，`Alt+T` 開關。
  - 有官方繁中字幕的影片 → 直接用。
  - 有日文／英文字幕的影片 → 抓字幕整份翻譯，依播放時間顯示，快取在 `cache/subs`。
  - 即時聽譯的字幕只在桌面字幕視窗。**聽譯進行中**（按了「聽譯這個分頁」，或來源是系統聲音），影片上不顯示任何字幕，畫面上只有一個字幕框。
  - **影片上的狀態提示**：沒有日文字幕、直播中、字幕讀取失敗時，影片下方會出現橘框提示「按 Alt+Shift+L 開始即時聽譯」（10 秒後收起）；開始聽譯時提示「字幕顯示在桌面字幕視窗」；影片字幕翻譯中會顯示進度。換影片時，前一部還沒翻完的影片字幕會停掉，先翻新的。影片字幕**從目前播放位置開始翻**（跳進度就跟著跳，翻到最後再回頭補前面），**翻好的每批都存在 `cache/subs`**，重新整理或換頁回來會接著翻；翻譯中斷時按擴充功能選單的「繼續翻譯影片字幕」，想重翻按「清除這部影片的翻譯」。
- 只想看 YouTube 上的字幕、不要桌面視窗：`config.yaml` 裡設 `overlay.enabled: false`。

### 「這句怪怪的」：回報翻錯

看直播時覺得哪一句中文不通順、不合理，**在字幕上按右鍵**，選單最上面會列出最近幾句，點一下就標記（滑鼠穿透時用系統匣「剛剛那句怪怪的」；「字幕紀錄」視窗每句後面也有「⚑ 這句怪怪的」）。不用懂日文，也不用判斷是聽錯還是翻錯。

- 標記記在 `logs/live-*.flags.jsonl`（和字幕紀錄、錄音同名）；舊錄音被刪掉前，標記過的段落（前後各 15 秒）會先剪到 `logs/flagged/`（最多 200 段，`log.keep_flagged`）。
- `.\run.bat flags` 列出所有標記過的句子和錄音位置，調校時用它做成回歸案例。

### 翻譯文件（txt、srt、csv）

系統匣右鍵「翻譯文件…」，選檔案或直接把檔案拖進視窗（也可以用 `.\run.bat doc 檔案.txt`，加 `--bilingual` 是中日對照）：

- 支援日文、英文的 txt、srt 和 csv。譯文另存成同一個資料夾的「檔名.zh-TW.txt」（srt、csv 也一樣），原始檔不會改。
- csv 只翻有日文（或英文句子）的格子；編號、數字、網址、檔名、`<br>` 這類標籤照原樣，欄位和列數不變。譯文裡少了 `{0}`、`%s` 這種代碼的格子會保留原文。中日對照是在原本那一欄右邊多一欄中文。日文檔案裡純英文的格子不翻。Excel 的 xlsx 請先另存成 csv。
- 已經有「中文」欄的 csv（遊戲文本匯出的「編號,日文,中文」）：譯文填進中文欄，編號、日文和欄位名稱都不動，存在同資料夾的 `zh-TW` 資料夾、檔名不變，可以拿去匯回遊戲。中日文一樣的列（人名、圖檔名、標籤）不翻；一句台詞拆成好幾列、中文只寫在第一列的，會接起來整句翻，後面照樣留空。
- 翻到一半停止或關掉，再翻同一份會接著翻。正在聽譯或畫面翻譯時會先等，不和即時字幕搶。
- 想統一人名、用詞：在檔案旁邊放一份「檔名.詞彙.txt」，一行一個「原文=譯文」。直播用的 `glossary.yaml` 不會套用（「草→笑死」這類用在小說上會翻錯）。

### 畫面翻譯（遊戲字幕）

有字幕的遊戲不用聽聲音，直接讀畫面上的日文或英文來翻譯（系統匣「畫面翻譯（遊戲字幕）」→「遊戲是日文／英文」切換，只載入那個語言要用的模型）：

1. 遊戲改成「無邊框視窗」或視窗模式（獨佔全螢幕時字幕視窗蓋不上去，有些遊戲也截不到）。
2. 先開遊戲，再到系統匣右鍵「畫面翻譯（遊戲字幕）」→「讀畫面上的字來翻譯」。程式會自動認出遊戲視窗；認錯了就在「選擇遊戲視窗」選對的那個，之後會記住。
3. 台詞打完約 2～3 秒，中文就直接蓋在原本的台詞上。滑鼠點擊會穿過去，照樣按得到遊戲。不想蓋住就取消「中文直接蓋在遊戲台詞上」，改用字幕視窗顯示。
4. 對話紀錄、選項這種有好幾段字的畫面，每一段會各自翻。有字沒翻到、或只想翻其中一塊時，用「自己框選要翻的地方…」；翻完用「讀整個遊戲視窗（自動找台詞）」改回來。

- 開頭一兩句可能比較不準：程式要先看過幾句，才知道這款遊戲台詞是什麼顏色。很短的按鈕（例如「戻る」）和標題圖案不會翻。
- 畫面翻譯時聲音辨識會暫停，並釋放語音辨識模型（省約 2.9GB 顯示記憶體）；關掉畫面翻譯就重新載入。結束程式時開著畫面翻譯，下次開啟會直接接著讀。
- 讀字時字幕視窗一定設成「截圖不拍到」，所以就算字幕視窗疊在對話框上，也不會讀到自己的中文。
- 讀字在處理器上跑、最多用 4 個執行緒（`screen.ocr_threads`），不佔顯示卡；需要的套件：`pip install -e .[screen]`。日文用 PP-OCRv6（`PaddlePaddle/PP-OCRv6_medium_rec_onnx`，約 77MB，第一次讀到日文時從 Hugging Face 下載；下載失敗才改用約 450MB 的 `kha-white/manga-ocr-base`）；英文用 RapidOCR 內建的讀字模型，不用下載、每次約 0.07 秒。
- 英文遊戲用 Hy-MT2 翻譯，只佔約 2.3GB 顯示記憶體；切換語言時，用不到的翻譯模型會移出顯示記憶體，換成英文時也會釋放日文讀字模型。
- 只支援橫書。藝術字、很小的字、半透明對話框後面背景一直在動時，可能讀錯或比較慢；可先截一張遊戲畫面用 `.\run.bat ocr 圖片.png --translate` 試讀。
- 調整：`config.yaml` 的 `screen:`（多久截一次、畫面停多久才讀等）。

### 直播後精聽

直播結束後，用自動存下的錄音重新仔細辨識一次，產出比即時字幕更準的雙語字幕：

```powershell
.\run.bat refine logs\live-20261123-180716.pcm
```

- 輸出 `*.refined.srt`（精聽雙語字幕）與 `*.refined.md`（和即時字幕逐字比對，列出兩邊聽成不同字的地方）。
- 辨識錯誤率約為即時模式的 2/3（4.5% vs 6.6%）；7 分鐘錄音約 20 秒處理完。
- 比對報告是「可能聽錯」的候選：精聽也會錯，重複出現的才適合加進 `glossary.yaml` 的修正清單。

### 指令（進階）

| 指令 | 用途 |
|---|---|
| `run.bat` | 和 exe 相同，但開在終端機、看得到訊息 |
| `run.bat --source system` | 改成聽整台電腦的聲音（不用擴充功能） |
| `run.bat --no-overlay` | 只在終端機顯示字幕 |
| `run.bat --file 音檔.mp3` | 用音檔模擬即時聽譯（測試用） |
| `run.bat subs <YouTube網址>` | 抓影片字幕整份翻譯，輸出雙語 SRT |
| `run.bat refine 錄音.pcm` | 直播後精聽（見上） |
| `run.bat check` | 檢查 GPU、Whisper、Ollama 是否正常 |
| `run.bat bench qwen3:8b qwen3:14b` | 比較翻譯模型的速度和譯文 |
| `run.bat devices` | 列出可擷取的音訊裝置 |

重新產生 exe（只有改 `launcher/launcher.py` 才需要）：

```powershell
.\.venv\Scripts\python.exe -m PyInstaller --noconfirm --onefile --noconsole --name OrangeLiveTranslate --icon "$PWD\launcher\icon.ico" --distpath dist --workpath build --specpath build launcher/launcher.py
```

## 設定

複製 `config.example.yaml` 成 `config.yaml` 修改，只要寫想改的項目。常改的：

- `audio.source`：`tab`（預設，只聽擴充功能指定的分頁）／`system`（整台電腦）
- `asr.language`：`auto`／`ja`／`en`
- `asr.model`：`large-v3`（預設，日文最準）／`large-v3-turbo`（快約 3 倍，但日文較常聽錯）
- `asr.hotwords`：辨識提示詞（人名、活動、專有名詞），讓 Whisper 優先聽成這些詞；詞彙表的日文詞會自動加入
- 評分辨識設定（需要參考逐字稿）：`.\.venv\Scripts\python.exe scripts\eval_asr.py 音檔 參考稿.txt --set prompt_chars=60 --set prompt_chars=150`，會印出每組設定的字元錯誤率
- 每場聽譯的聲音存在 `logs/live-*.pcm`（和字幕紀錄同名），可以直接當上面工具的音檔
- 比較辨識模型：`.\.venv\Scripts\python.exe scripts\compare_asr.py 音檔 --start 0 --end 90`，結果在 `docs/asr-compare.md`
- `translate.models`：依語言指定模型，預設日文是 `auto`（顯示記憶體 8GB 以下用 Sakura-1.5B，其他用 Sakura-7B，見 `translate.ja_auto`）、英文用 `translate.model`（Hy-MT2-1.8B）
- `translate.title_names`：分頁標題提到 hololive 成員時，把她容易和一般詞搞混的暱稱（例：ねね→音音）加進翻譯詞彙表，換標題就換掉；預設開
- `asr.incomplete_hold_ms`：句子像沒講完（〜て、〜けど、and…）時多等多久再切句，預設 1000
- 比較翻譯模型：`.\.venv\Scripts\python.exe scripts\compare_models.py logs\live-xxx.srt`，結果在 `docs/translation-compare.md`
- `translate.provider: openai` + `base_url` + `api_key_env`：改用 OpenRouter 等雲端 API
- `overlay.show_source`、`font_size`、`lines`：字幕外觀

詞彙表：複製 `glossary.example.yaml` 成 `glossary.yaml`，加主播名字、梗的固定譯法。

辨識結果會依「。！？」重新斷句（`asr.resegment`），長句會切在句子結束處（`asr.sentence_cut`）。

`glossary.yaml` 有兩個區塊：

- `terms`（原文: 譯文）：固定譯法，日文詞也會提示語音辨識優先聽成這個詞。
- `corrections`（聽錯的寫法: 正確原文）：辨識完立刻替換，再顯示和翻譯。例如字幕出現「ウタノライブ イン タイ」（被翻成泰國），就加 `イン タイ: イン台北`。左邊照字幕上看到的錯字寫。

即時字幕會存成 `logs/live-*.srt`。

## 打包給其他人

```powershell
.\.venv\Scripts\python.exe packaging\make_package.py
```

會產生 `dist\OrangeLiveTranslate-版本.zip`（約 8MB）和核對檔 `.sha256.txt`（`dist\` 各只留最近 3 份）。對方解壓縮後雙擊「安裝.bat」：自動檢查顯示卡、安裝 Python 3.12 與 Ollama（會先詢問）、建立程式環境、下載翻譯與辨識模型（約 9GB）、建立桌面捷徑，最後說明怎麼裝 Chrome 擴充功能。步驟說明在 `packaging\安裝說明.txt`。

- **調校成果都在包裡**：程式碼（`src/`）、量測過的預設值（`config.example.yaml`）、共用詞彙表（`glossary.example.yaml`）、自動詞彙表（`data/auto_glossary.yaml`）。
- **不會帶到**：你的 `config.yaml`、`glossary.yaml`、`user_state.json`、`logs/`、`cache/`、評分資料。所以想讓別人也有的設定，要寫進 `config.example.yaml`／`glossary.example.yaml`。
- 模型不放進包裡，由安裝腳本從官方來源下載（Sakura 授權不可商用）。
- **版本號**只寫在 `VERSION`（程式、擴充功能、安裝包共用）。發新版：`packaging\bump_version.py 0.3.1` → 在 `CHANGELOG.md` 最上面寫白話更新說明 → 打包。版本不一致時打包會停下來。
- **自動更新**（0.4.4 起，`update.auto`，預設開）：使用者每次開啟程式時查一次 `update.repo`（`apple19890708/orange-live-translator`）的 GitHub Releases 最新版；比目前新就下載 Release 附的 `OrangeLiveTranslate-版本.zip`、用 `.sha256.txt` 核對、覆蓋程式檔（不碰 `config.yaml`、`glossary.yaml`、`logs/`）、執行 `install.ps1 -Update` 補裝套件和缺的模型（不問問題，紀錄在 `logs/update.log`），再重新開啟。下載或核對失敗就照常用舊版，同一版當天不再試。開發用的資料夾（有 `.git`）不會自動更新。`update.auto: false` 時改成只在系統匣通知（`update.check`，每天最多一次）。
- **發新版時一定要建立 Release**（標籤 `v版本號`，例 `v0.4.4`），把 zip 和 `.sha256.txt` 一起附上（檔名不能改）；只推 commit 不會更新。新版需要的套件寫進 `pyproject.toml` 或 `install.ps1`（`-Update` 也會跑），使用者才不用自己執行安裝.bat。改了 `extension/` 的行為要調高 `server/ws.py` 的 `EXTENSION_VERSION`，使用者才會被提醒重新載入擴充功能。
- 拿到的人可以這樣核對檔案：`Get-FileHash OrangeLiveTranslate-0.4.0.zip`，和 `.sha256.txt` 裡的值相同就沒有損壞或被改過。

## 結構

```
src/live_translator/
  audio/       WASAPI loopback 擷取、音檔模擬
  asr/         Silero VAD 切句、Whisper 串流辨識、幻聽過濾
  translate/   翻譯介面、Ollama／OpenAI 相容實作、OpenCC 簡轉繁、詞彙表
  subtitles/   YouTube 字幕（yt-dlp）、json3／SRT
  server/      WebSocket（只聽 127.0.0.1、只接受擴充功能來源）
  overlay/     PySide6 浮動字幕視窗、直播紀錄、使用引導、框選畫面區域
  screen/      畫面翻譯：截圖、等字停下來、讀字（RapidOCR 找位置＋日文 PP-OCRv6／英文 RapidOCR 讀字）
extension/     Chrome 擴充功能（MV3）
```

## 測試

```powershell
.\.venv\Scripts\python.exe -m pytest
```
