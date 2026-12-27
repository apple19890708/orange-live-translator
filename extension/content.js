// YouTube 頁面：
// - 有日文字幕的影片 → 本機服務抓字幕整份翻譯，依播放時間疊在影片上（路線 A）
// - 即時聽譯（路線 B）的字幕只顯示在桌面浮動視窗；聽譯進行中，影片上不顯示任何字幕，避免畫面出現兩個字幕框
// - 聽譯這個分頁時，回報影片播放時間（往回拉時間軸時顯示當時翻好的字幕）
// - 影片上顯示狀態提示（11-26 使用者：要更直覺）：沒有字幕、直播中、開始聽譯時告訴使用者現在是哪個模式、下一步按什麼
(() => {
  const S = {
    enabled: true,
    showSource: true,
    fontSize: 26,
    connected: false,
    videoId: null,
    cues: [],
    cueKeys: new Map(),  // 去重：同一句重送（重新連線、接著翻）時只更新譯文，不重複加
    total: 0,
    translated: 0,       // 已翻好的句數（伺服器算的）
    subsState: "idle",   // idle / loading / ready / live / none / blocked / error
    subsMessage: "",
    capturing: false,    // 這個分頁正在被聽譯
    serverLive: false,   // 浮動視窗正在顯示即時聽譯（有分頁在聽譯，或聽的是系統聲音）
    hintKey: "",         // 目前的狀態提示（換了才重新計時）
    hintSince: 0,
  };
  let port = null;
  let box = null;

  // ---------- 連線 ----------
  function connectPort() {
    try {
      port = chrome.runtime.connect({ name: "lt" });
    } catch (_) {
      return; // 擴充功能被重新載入，舊的 content script 失效
    }
    port.onMessage.addListener(onMessage);
    port.onDisconnect.addListener(() => {
      port = null;
      setTimeout(() => { connectPort(); requestVideo(true); }, 1000);
    });
  }

  function post(msg) {
    if (port) try { port.postMessage(msg); } catch (_) {}
  }

  function onMessage(msg) {
    switch (msg.type) {
      case "conn":
        S.connected = msg.connected;
        if (msg.connected) requestVideo(true);
        break;
      case "capture":
        S.capturing = msg.on;
        if (msg.on) reportTime(false, true);
        break;
      case "status":
        // 分頁來源只有按了聽譯才有字幕；系統聲音、音檔來源一開就在聽
        S.serverLive = !!msg.capturing || (!!msg.live && msg.source !== "tab");
        break;
      case "video_cues": {
        if (msg.video_id !== S.videoId) return;
        let added = false;
        for (const c of msg.cues) {
          const key = c.start + "|" + c.source;
          const old = S.cueKeys.get(key);
          if (old) { if (c.target) old.target = c.target; continue; }
          S.cueKeys.set(key, c);
          S.cues.push(c);
          added = true;
        }
        if (added) S.cues.sort((a, b) => a.start - b.start);
        S.total = msg.total;
        S.translated = msg.translated ?? S.cues.filter((c) => c.target).length;
        S.subsState = msg.done ? "ready" : "loading";
        break;
      }
      case "video_cleared":
        if (msg.video_id !== S.videoId) return;
        resetSubs();
        requestVideo(true);
        break;
      case "video_error":
        if (msg.video_id !== S.videoId) return;
        S.subsState = msg.reason === "live" ? "live" : msg.reason === "no_subs" ? "none" : msg.reason === "blocked" ? "blocked" : "error";
        S.subsMessage = msg.message || "";
        break;
    }
    render();
  }

  // ---------- 回報影片播放時間（依影片時間快取字幕：往回拉時間軸時顯示當時翻好的字幕） ----------
  let lastReport = 0;
  let hooked = null;
  function mainVideo() {
    return document.querySelector("#movie_player video") || document.querySelector("video");
  }
  // 影片字幕還在翻時，告訴伺服器播放到哪：跳進度就從新位置開始翻（11-26 使用者要求）
  let lastPos = 0;
  function reportSubsPos(seek = false) {
    if (S.capturing || !S.connected || !S.videoId || S.subsState !== "loading") return;
    const v = mainVideo();
    if (!v) return;
    const now = Date.now();
    if (!seek && now - lastPos < 5000) return;
    lastPos = now;
    post({ type: "subs_pos", video_id: S.videoId, t: v.currentTime });
  }

  function reportTime(seek = false, force = false) {
    reportSubsPos(seek);
    if (!S.capturing || !S.connected || !S.videoId) return;
    const v = mainVideo();
    if (!v) return;
    const now = Date.now();
    if (!seek && !force && now - lastReport < 1000) return;
    lastReport = now;
    const player = document.querySelector("#movie_player");
    post({
      type: "media_time", video_id: S.videoId, t: v.currentTime, paused: v.paused,
      rate: v.playbackRate, ad: !!(player && player.classList.contains("ad-showing")), seek,
    });
  }
  function hookVideo() {
    const v = mainVideo();
    if (!v || v === hooked) return;
    hooked = v;
    v.addEventListener("seeking", () => reportTime(true));
    v.addEventListener("seeked", () => reportTime(true));
    for (const ev of ["play", "pause", "ratechange"]) v.addEventListener(ev, () => reportTime(false, true));
  }

  // ---------- 影片切換 ----------
  function currentVideoId() {
    const u = new URL(location.href);
    if (u.pathname === "/watch") return u.searchParams.get("v");
    const m = u.pathname.match(/^\/(?:live|shorts)\/([A-Za-z0-9_-]{11})/);
    return m ? m[1] : null;
  }

  function requestVideo(force = false) {
    const id = currentVideoId();
    if (!force && id === S.videoId) return;
    if (id !== S.videoId) {
      S.videoId = id;
      resetSubs();
    }
    if (!id || !S.connected) return;
    if (S.subsState === "ready" || S.subsState === "live" || S.subsState === "none") return;
    S.subsState = "loading";
    const v = mainVideo();
    post({ type: "load_video", video_id: id, t: v ? v.currentTime : 0 });
  }

  function resetSubs() {
    S.cues = [];
    S.cueKeys = new Map();
    S.total = 0;
    S.translated = 0;
    S.subsState = "idle";
    S.subsMessage = "";
  }

  // 擴充功能選單的按鈕：「繼續翻譯影片字幕」「清除這部影片的翻譯」
  chrome.runtime.onMessage.addListener((msg, _sender, reply) => {
    if (!msg || !S.videoId) { reply({ ok: false, error: "這個分頁不是 YouTube 影片" }); return; }
    if (!S.connected) { reply({ ok: false, error: "還沒連上本機程式" }); return; }
    if (msg.type === "subs_retry") {
      S.subsState = "idle";
      requestVideo(true);
      reply({ ok: true });
    } else if (msg.type === "subs_clear") {
      post({ type: "clear_video", video_id: S.videoId });
      resetSubs();
      S.subsState = "loading";
      reply({ ok: true });
    }
  });

  // ---------- 畫面 ----------
  function ensureBox() {
    const player = document.querySelector("#movie_player");
    if (!player) return null;
    if (box && box.parentElement === player) return box;
    box = document.createElement("div");
    box.className = "lt-box";
    box.innerHTML = '<div class="lt-lines"></div><div class="lt-status"></div>';
    player.appendChild(box);
    return box;
  }

  function findCue(t) {
    const cues = S.cues;
    let lo = 0, hi = cues.length - 1, ans = -1;
    while (lo <= hi) {
      const mid = (lo + hi) >> 1;
      if (cues[mid].start <= t) { ans = mid; lo = mid + 1; } else hi = mid - 1;
    }
    if (ans >= 0 && t <= cues[ans].end + 0.3) return cues[ans];
    return null;
  }

  // 影片上只顯示「翻譯好的影片字幕」：聽譯進行中（字幕在浮動視窗）、直播、沒有字幕時都不顯示
  function showSubs() {
    if (S.capturing || S.serverLive) return false;
    return S.subsState === "ready" || S.subsState === "loading";
  }

  function line(src, tgt, cls = "") {
    const d = document.createElement("div");
    d.className = "lt-line " + cls;
    if (S.showSource && src) {
      const s = document.createElement("div");
      s.className = "lt-src";
      s.textContent = src;
      d.appendChild(s);
    }
    if (tgt) {
      const t = document.createElement("div");
      t.className = "lt-tgt";
      t.style.fontSize = S.fontSize + "px";
      t.textContent = tgt;
      d.appendChild(t);
    }
    return d;
  }

  // 狀態提示：[文字, 顯示幾毫秒]。換了狀態才重新計時，時間到就收起來，不一直擋畫面
  const CAPTURE_KEY = "Alt+Shift+L";
  function hintFor() {
    if (S.capturing || S.serverLive) return ["即時聽譯中：字幕顯示在桌面字幕視窗", 4000];
    switch (S.subsState) {
      case "none": return [`這部影片沒有日文字幕 → 按 ${CAPTURE_KEY}（或工具列的 Orange 圖示）開始即時聽譯`, 10000];
      case "live": return [`直播中，沒有字幕可以先翻 → 按 ${CAPTURE_KEY}（或工具列的 Orange 圖示）開始即時聽譯`, 10000];
      case "blocked": return [`${S.subsMessage}（按 ${CAPTURE_KEY} 開始）`, 15000];
      case "error": return ["影片字幕翻譯中斷（翻好的已保留）→ 按 Orange 圖示 →「繼續翻譯影片字幕」", 15000];
      case "ready":
        if (S.total && S.translated < S.total) {
          return [`影片字幕有 ${S.total - S.translated} 句沒翻成功 → 按 Orange 圖示 →「繼續翻譯影片字幕」補翻`, 8000];
        }
        return ["影片字幕已翻好（Alt+T 可以關掉）", 3000];
    }
    return null;
  }
  function currentHint() {
    const h = hintFor();
    const key = h ? S.videoId + "|" + h[0] : "";
    if (key !== S.hintKey) { S.hintKey = key; S.hintSince = Date.now(); }
    return h && Date.now() - S.hintSince < h[1] ? h[0] : "";
  }

  let lastKey = "";
  function render() {
    const b = ensureBox();
    if (!b) return;
    const hint = S.connected && S.videoId ? currentHint() : "";
    // 本機程式沒開時完全不顯示（連線狀態可以在擴充功能的選單裡看到）
    const visible = S.enabled && S.videoId && S.connected && (showSubs() || hint);
    b.style.display = visible ? "" : "none";
    if (!visible) return;
    const linesEl = b.querySelector(".lt-lines");
    const statusEl = b.querySelector(".lt-status");
    const rows = [];
    let status = "";

    if (showSubs()) {
      const v = mainVideo();
      const cue = v ? findCue(v.currentTime) : null;
      if (cue) rows.push([cue.source, cue.target || "…", ""]);
      if (S.subsState === "loading") {
        status = S.total ? `影片字幕翻譯中 ${S.translated}/${S.total}（從目前播放位置開始翻，不用按聽譯）` : "讀取影片字幕中…";
      }
    }
    if (hint) status = hint;

    const key = JSON.stringify([rows, status, S.showSource, S.fontSize]);
    if (key === lastKey) return;
    lastKey = key;
    linesEl.replaceChildren(...rows.map(([s, t, c]) => line(s, t, c)));
    statusEl.textContent = status;
    statusEl.style.display = status ? "" : "none";
    statusEl.classList.toggle("lt-hint", !!hint);
  }

  // ---------- 設定 ----------
  async function loadSettings() {
    const st = await chrome.storage.local.get(["enabled", "showSource", "fontSize"]);
    S.enabled = st.enabled ?? true;
    S.showSource = st.showSource ?? true;
    S.fontSize = st.fontSize ?? 26;
  }

  chrome.storage.onChanged.addListener(async (_changes, area) => {
    if (area !== "local") return;
    await loadSettings();
    lastKey = "";
    render();
  });

  // ---------- 啟動 ----------
  (async () => {
    await loadSettings();
    connectPort();
    requestVideo();
    // YouTube 是單頁應用，換影片不會重新載入頁面
    document.addEventListener("yt-navigate-finish", () => requestVideo());
    setInterval(() => { requestVideo(); hookVideo(); reportTime(); render(); }, 250);
  })();
})();
