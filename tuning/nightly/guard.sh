# 夜間／白天自動量測共用：使用者的程式（8765）在跑時暫停，不和使用者搶顯示卡；等待期間持續更新 LOCK
wait_user() {
  while netstat -ano 2>/dev/null | grep -q ":8765 .*LISTEN"; do
    echo "$(date +%H:%M) 使用者的程式正在執行，暫停量測"; touch tuning/nightly/LOCK; sleep 120
  done
  touch tuning/nightly/LOCK
}
