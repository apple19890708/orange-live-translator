# 夜間／白天自動量測共用：使用者的程式（8765）在跑時暫停，不和使用者搶顯示卡；等待期間持續更新 LOCK
wait_user() {
  while netstat -ano 2>/dev/null | grep -q ":8765 .*LISTEN"; do
    echo "$(date +%H:%M) 使用者的程式正在執行，暫停量測"; touch tuning/nightly/LOCK; sleep 120
  done
  touch tuning/nightly/LOCK
}

# 使用者在玩遊戲（桌面、瀏覽器以外的程式 3D 用量 10% 以上）嗎？看影片、桌面動畫、自己的評測（python、ollama，Windows 也把運算算進 3D）不算。
# 2027-01-01 教訓：只看 8765 會漏掉遊戲，評測把處理器吃到 87%，使用者跑來問。查不到用量時當作在玩。
gaming() {
  powershell.exe -NoProfile -Command '
    $skip = "dwm|chrome|msedge|msedgewebview2|firefox|discord|claude|code|explorer|steamwebhelper|systemsettings|taskmgr|searchhost|shellhost|nvidia overlay|python|ollama|ollama_llama_server"
    try { $s = (Get-Counter "\GPU Engine(*engtype_3D)\Utilization Percentage" -SampleInterval 2 -MaxSamples 2 -ErrorAction Stop).CounterSamples } catch { exit 0 }
    $use = @{}
    foreach ($x in $s) { if ($x.CookedValue -gt 0 -and $x.InstanceName -match "pid_(\d+)_") { $use[$matches[1]] += $x.CookedValue / 2 } }
    foreach ($id in $use.Keys) {
      $n = (Get-Process -Id $id -ErrorAction SilentlyContinue).ProcessName
      if ($n -and $n -notmatch "^($skip)$" -and $use[$id] -ge 10) { Write-Output "$n 正在用顯示卡"; exit 0 }
    }
    if (Get-Process AzurPromilia -ErrorAction SilentlyContinue) { Write-Output "AzurPromilia 開著"; exit 0 }
    exit 1' </dev/null
}
# 用顯示卡的評測之前：使用者的程式關了、也沒在玩遊戲才往下
wait_gpu() {
  wait_user
  while gaming; do echo "$(date +%H:%M) 使用者在用顯示卡，暫停"; touch tuning/nightly/LOCK; sleep 300; wait_user; done
}

# 看守著跑用顯示卡的評測：run_gpu 腳本.py 參數…　使用者一開遊戲或翻譯程式就停（連子行程），回傳 99；可接續的工具之後再跑一次
run_gpu() {
  wait_gpu
  .venv/Scripts/python.exe -X utf8 "$@" &
  local job=$! win t=0
  win=$(cat /proc/$job/winpid)
  while kill -0 $job 2>/dev/null; do
    sleep 2; t=$((t + 1)); [ $((t % 10)) -eq 0 ] || continue
    touch tuning/nightly/LOCK
    if netstat -ano 2>/dev/null | grep -q ":8765 .*LISTEN" || gaming; then
      echo "$(date +%H:%M) 使用者要用電腦，停掉評測"; taskkill //F //T //PID "$win" >/dev/null 2>&1; wait $job 2>/dev/null; return 99
    fi
  done
  wait $job
}
