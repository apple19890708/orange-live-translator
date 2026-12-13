# Orange Live Translate 安裝腳本（由「安裝.bat」呼叫）
# 會依序：檢查顯示卡 → 準備 Python 3.12 → 建立程式環境 → 準備 Ollama → 下載翻譯與辨識模型 → 建立桌面捷徑。
# 已經做過的步驟會自動跳過，中途失敗可以直接再執行一次。
# 參數：-Check 只檢查環境、不下載任何東西；-SkipModels 不下載模型；
#       -Update 程式自動更新時用：不問任何問題（不自動安裝 Python、Ollama、畫面翻譯），補裝新版需要的套件和缺的模型。
param([switch]$Check, [switch]$SkipModels, [switch]$Update)

$ErrorActionPreference = 'Stop'
$Root = $PSScriptRoot
Set-Location $Root
$VenvPy = Join-Path $Root '.venv\Scripts\python.exe'

function Step($m) { Write-Host ''; Write-Host "== $m" -ForegroundColor Cyan }
function Ok($m) { Write-Host "   √ $m" -ForegroundColor Green }
function Warn($m) { Write-Host "   ! $m" -ForegroundColor Yellow }
function Fail($m) { Write-Host "   × $m" -ForegroundColor Red; if (-not $Update) { Read-Host '按 Enter 結束' }; exit 1 }
function AskYes($q) {
    if ($Update) { Write-Host "   （自動更新，不詢問）$q → 否"; return $false }
    $a = Read-Host "   $q（Y/N）"; return $a -match '^[Yy]'
}
function HasWinget { return [bool](Get-Command winget -ErrorAction SilentlyContinue) }

# ---------- 1. 顯示卡 ----------
Step '檢查 NVIDIA 顯示卡'
$smi = Get-Command nvidia-smi -ErrorAction SilentlyContinue
if ($smi) {
    $gpu = (& nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>$null | Select-Object -First 1)
    Ok "找到：$gpu"
    $mem = [int](($gpu -split ',')[1] -replace '[^0-9]', '')
    if ($mem -and $mem -le 8704) { Warn '顯示記憶體 8GB 以下：日文會改用較小的翻譯模型 Sakura-1.5B，翻譯品質比大模型差一些。' }
    elseif ($mem -and $mem -lt 10000) { Warn '顯示記憶體少於 10GB：日英都用時可能不夠，會比較慢。' }
} else {
    Warn '找不到 NVIDIA 顯示卡或驅動程式。本程式需要 NVIDIA 顯示卡（建議 12GB 以上顯示記憶體）。'
    if (-not $Check -and -not $Update -and -not (AskYes '仍要繼續安裝嗎？')) { exit 1 }
}

# ---------- 2. Python 3.12 ----------
Step '檢查 Python 3.12'
function Find-Python312 {
    $py = Get-Command py -ErrorAction SilentlyContinue
    if ($py) {
        $exe = (& py -3.12 -c 'import sys; print(sys.executable)' 2>$null)
        if ($LASTEXITCODE -eq 0 -and $exe) { return $exe.Trim() }
    }
    foreach ($p in @("$env:LOCALAPPDATA\Programs\Python\Python312\python.exe", "$env:ProgramFiles\Python312\python.exe")) {
        if (Test-Path $p) { return $p }
    }
    return $null
}
$Py312 = Find-Python312
if (Test-Path $VenvPy) {
    Ok '程式環境（.venv）已經建好'
} elseif ($Py312) {
    Ok "找到：$Py312"
} elseif ($Check) {
    Warn '沒有 Python 3.12（安裝時會詢問要不要自動安裝）'
} else {
    Warn '沒有 Python 3.12。'
    if ((HasWinget) -and (AskYes '要用 Windows 內建的 winget 自動安裝 Python 3.12 嗎？（約 30MB，來源：python.org）')) {
        winget install -e --id Python.Python.3.12 --scope user --accept-package-agreements --accept-source-agreements
        $Py312 = Find-Python312
    }
    if (-not $Py312) {
        Start-Process 'https://www.python.org/downloads/release/python-31210/'
        Fail '請從開啟的網頁安裝 Python 3.12（Windows installer 64-bit），裝好後再執行一次「安裝.bat」。'
    }
    Ok "已安裝：$Py312"
}

# ---------- 3. 程式環境 ----------
Step '建立程式環境（第一次約下載 2～3GB 套件，含顯示卡加速函式庫）'
if ($Check) {
    if (Test-Path $VenvPy) { Ok '已存在' } else { Warn '尚未建立' }
} else {
    if (-not (Test-Path $VenvPy)) {
        & $Py312 -m venv .venv
        if ($LASTEXITCODE -ne 0) { Fail '建立 .venv 失敗' }
    }
    & $VenvPy -m pip install --upgrade pip --disable-pip-version-check -q
    & $VenvPy -m pip install -e . --disable-pip-version-check
    if ($LASTEXITCODE -ne 0) { Fail '安裝套件失敗。請確認網路後再執行一次。' }
    # 語音偵測（asr.vad_mode: stateful）要用 silero-vad 套件附的模型；--no-deps 才不會多裝整套 PyTorch（約 2.5GB）。
    # 不能寫進 pyproject.toml 的 dependencies（pip 沒辦法在那裡指定 --no-deps），所以在這裡另外裝（0.4.1 漏裝，12-07）
    & $VenvPy -m pip install 'silero-vad==6.3' --no-deps --disable-pip-version-check
    if ($LASTEXITCODE -ne 0) { Fail '安裝語音偵測套件 silero-vad 失敗。請確認網路後再執行一次。' }
    Ok '套件安裝完成'
}

# ---------- 3b. 畫面翻譯（選裝） ----------
Step '畫面翻譯（遊戲對話框的日文／英文，選裝）'
function Test-ScreenDeps {
    if (-not (Test-Path $VenvPy)) { return $false }
    $old = $ErrorActionPreference; $ErrorActionPreference = 'Continue'
    try {
        & $VenvPy -c "import rapidocr_onnxruntime, transformers, torch" 2>$null | Out-Null
        return ($LASTEXITCODE -eq 0)
    } catch { return $false } finally { $ErrorActionPreference = $old }
}
if (Test-ScreenDeps) {
    if ($Update) {
        # 自動更新：已經裝了畫面翻譯，就補裝新版畫面翻譯可能多需要的套件
        & $VenvPy -m pip install -e '.[screen]' --disable-pip-version-check -q
        if ($LASTEXITCODE -ne 0) { Fail '補裝畫面翻譯套件失敗。請確認網路後再執行一次「安裝.bat」。' }
    }
    Ok '已安裝'
} elseif ($Check) {
    Warn '沒有安裝（安裝時會詢問；不裝也能用聽譯和影片字幕翻譯）'
} elseif (AskYes '要安裝「畫面翻譯」嗎？可以翻遊戲對話框的字。需要多約 750MB 硬碟空間，第一次讀日文時再下載約 450MB 讀字模型') {
    & $VenvPy -m pip install -e '.[screen]' --disable-pip-version-check
    if ($LASTEXITCODE -ne 0) { Fail '安裝畫面翻譯套件失敗。請確認網路後再執行一次。' }
    Ok '畫面翻譯套件安裝完成'
} else {
    Ok '略過（之後想用，再執行一次「安裝.bat」就會再問）'
}

# ---------- 4. Ollama ----------
Step '檢查 Ollama（翻譯模型的執行程式）'
function Find-Ollama {
    $c = Get-Command ollama -ErrorAction SilentlyContinue
    if ($c) { return $c.Source }
    $p = "$env:LOCALAPPDATA\Programs\Ollama\ollama.exe"
    if (Test-Path $p) { return $p }
    return $null
}
function Test-OllamaUp {
    try { Invoke-RestMethod -Uri 'http://127.0.0.1:11434/api/version' -TimeoutSec 3 | Out-Null; return $true } catch { return $false }
}
$Ollama = Find-Ollama
if ($Ollama) {
    Ok "找到：$Ollama"
} elseif ($Check) {
    Warn '沒有 Ollama（安裝時會詢問要不要自動安裝）'
} else {
    Warn '沒有 Ollama。'
    if ((HasWinget) -and (AskYes '要用 winget 自動安裝 Ollama 嗎？（約 1GB，來源：ollama.com）')) {
        winget install -e --id Ollama.Ollama --accept-package-agreements --accept-source-agreements
        $Ollama = Find-Ollama
    }
    if (-not $Ollama) {
        Start-Process 'https://ollama.com/download/windows'
        Fail '請從開啟的網頁安裝 Ollama，裝好後再執行一次「安裝.bat」。'
    }
    Ok "已安裝：$Ollama"
}
if ($Ollama -and -not (Test-OllamaUp)) {
    $app = Join-Path (Split-Path $Ollama) 'ollama app.exe'
    if (Test-Path $app) { Start-Process $app } else { Start-Process $Ollama -ArgumentList 'serve' -WindowStyle Hidden }
    for ($i = 0; $i -lt 30 -and -not (Test-OllamaUp); $i++) { Start-Sleep 1 }
}
if ($Ollama) {
    if (Test-OllamaUp) { Ok 'Ollama 正在執行' } else { Warn 'Ollama 沒有回應，請從開始功能表打開 Ollama 後再執行一次。' }
}

# ---------- 5. 模型 ----------
Step '下載模型'
$models = @()
if (Test-Path $VenvPy) {
    # 日文模型依顯示記憶體挑：8GB（含）以下 Sakura-1.5B，其他 Sakura-7B（config.example.yaml 的 translate.ja_auto）
    $models = & $VenvPy -m live_translator.small_model --list
    if ($LASTEXITCODE -ne 0) { if ($Check) { $models = @(); Warn '程式環境不完整，查不到需要的翻譯模型。' } else { Fail '讀取模型清單失敗，請再執行一次。' } }
}
$have = ''
if ($Ollama -and (Test-OllamaUp)) { $have = (& $Ollama list) -join "`n" }
foreach ($m in $models) {
    if (-not $m) { continue }
    if ($have -match [regex]::Escape($m)) { Ok "翻譯模型已存在：$m"; continue }
    if ($Check -or $SkipModels) { Warn "尚未下載翻譯模型：$m"; continue }
    if ($m -like 'sakura-1.5b*') {
        Write-Host '   準備小顯示卡用的日文模型 Sakura-1.5B（下載約 3.6GB，壓縮後佔約 1.9GB）…'
        & $VenvPy -m live_translator.small_model
        # 沒準備好也能用：日文會先改用 Hy-MT2 翻，所以不中斷安裝
        if ($LASTEXITCODE -eq 0) { Ok "完成：$m" } else { Warn '日文模型沒有準備好，日文會先用 Hy-MT2 翻。之後再執行一次「安裝.bat」就會重試。' }
        continue
    }
    Write-Host "   下載翻譯模型 $m（日文 Sakura 約 4.3GB、英文 Hy-MT2 約 1.9GB）…"
    & $Ollama pull $m
    if ($LASTEXITCODE -ne 0) { Fail "下載 $m 失敗，請確認網路後再執行一次。" }
    Ok "完成：$m"
}
if (Test-Path $VenvPy) {
    $asr = & $VenvPy -c "import yaml; print(yaml.safe_load(open('config.example.yaml', encoding='utf-8'))['asr']['model'])"
    if ($Check -or $SkipModels) {
        Warn "語音辨識模型 Whisper $asr 會在第一次執行時自動下載（約 3GB）"
    } else {
        Write-Host "   下載語音辨識模型 Whisper $asr（約 3GB，來源：Hugging Face Systran）…"
        & $VenvPy -c "from faster_whisper.utils import download_model; download_model('$asr')"
        if ($LASTEXITCODE -ne 0) { Fail '下載 Whisper 失敗，請確認網路後再執行一次。' }
        Ok "完成：Whisper $asr"
    }
}

# ---------- 6. 捷徑與擴充功能 ----------
Step '建立桌面捷徑'
$exe = Join-Path $Root 'OrangeLiveTranslate.exe'
if ($Check -or $Update) {
    Ok '（檢查模式或自動更新，略過）'
} else {
    $lnk = Join-Path ([Environment]::GetFolderPath('Desktop')) 'Orange Live Translate.lnk'
    $sc = (New-Object -ComObject WScript.Shell).CreateShortcut($lnk)
    $sc.TargetPath = $exe
    $sc.WorkingDirectory = $Root
    $sc.Save()
    Ok "已建立：$lnk"
}

if ($Update) {
    Write-Host ''
    Write-Host '自動更新完成。' -ForegroundColor Green
    exit 0
}

Step '最後一步：安裝 Chrome 擴充功能（只要做一次）'
$ext = Join-Path $Root 'extension'
Write-Host "   1. 在 Chrome 網址列輸入 chrome://extensions 並開啟"
Write-Host "   2. 打開右上角「開發人員模式」"
Write-Host "   3. 按「載入未封裝項目」，選這個資料夾：$ext"
if (-not $Check) {
    Set-Clipboard -Value $ext
    Write-Host '      （資料夾路徑已複製，可以直接貼上）'
}
Write-Host ''
Write-Host '完成！雙擊桌面的「Orange Live Translate」開啟；要關閉時在右下角「譯」圖示按一下 →「結束」。' -ForegroundColor Green
Write-Host '在 YouTube 等影片分頁按擴充功能的「聽譯這個分頁」就會出現中文字幕。'
if (-not $Check) { Read-Host '按 Enter 結束' }
