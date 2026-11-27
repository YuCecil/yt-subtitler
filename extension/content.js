(() => {
  const DEFAULT_PREFS = {
    fontSize: 26, x: 50, y: 88, visible: true, offset: 0,
    correct: true, translate: true, language: "auto", mode: "zh",
  };
  let prefs = { ...DEFAULT_PREFS };
  let videoId = null;
  let subsData = null;   // 伺服器回傳的完整資料（含 rawSegments / translation）
  let showRaw = false;   // 顯示原稿而非 AI 校正版
  let openaiReady = false;
  let pollTimer = null;

  // 兩條字幕軌，各自依時間顯示：main = 主字幕；sub = 雙語模式下的原文（較小字）
  const tracks = { main: { segs: [], last: -2 }, sub: { segs: [], last: -2 } };

  const api = (path, method = "GET", body) =>
    new Promise((resolve) =>
      chrome.runtime.sendMessage({ type: "api", path, method, body }, (res) =>
        resolve(res || { ok: false, error: chrome.runtime.lastError?.message })
      )
    );

  const savePrefs = () => chrome.storage.local.set({ prefs });
  const resetTracks = () => { tracks.main.last = tracks.sub.last = -2; };

  // ---------- DOM ----------
  let overlay, panel, btn, statusEl, promptEl, accurateEl, correctEl, translateEl, barEl, nextEl;
  let job = null;        // 伺服器上這部影片最近一次的工作狀態
  let message = null;    // 一次性的訊息（例如連不到伺服器），蓋過一般狀態文字
  let deleteArmed = null;

  function stopEvents(el) {
    // 避免點擊/按鍵觸發 YouTube 的暫停、快捷鍵
    for (const ev of ["click", "dblclick", "mousedown", "pointerdown", "keydown", "keyup", "keypress", "wheel"]) {
      el.addEventListener(ev, (e) => e.stopPropagation());
    }
  }

  function buildUI(player) {
    if (player.querySelector(".yts-overlay")) return;

    overlay = document.createElement("div");
    overlay.className = "yts-overlay";
    overlay.innerHTML = '<div class="yts-line yts-main"><span class="yts-text"></span></div>'
      + '<div class="yts-line yts-sub"><span class="yts-text"></span></div>';
    tracks.main.el = overlay.querySelector(".yts-main");
    tracks.sub.el = overlay.querySelector(".yts-sub");
    stopEvents(overlay);
    player.appendChild(overlay);
    makeDraggable(overlay, player);
    new ResizeObserver(() => applyFontScale()).observe(player);  // 全螢幕、劇院模式、迷你播放器

    panel = document.createElement("div");
    panel.className = "yts-panel";
    panel.hidden = true;
    panel.innerHTML = `
      <header class="yts-head">
        <h2>字幕助手</h2>
        <button class="yts-close" data-act="close" title="關閉面板，轉錄會在背景繼續" aria-label="關閉">×</button>
      </header>

      <div class="yts-state">
        <ol class="yts-stages">
          <li data-stage="asr"><i></i><span></span></li>
          <li data-stage="ai"><i></i><span></span></li>
        </ol>
        <div class="yts-bar" hidden><i></i></div>
        <p class="yts-status">檢查中…</p>
        <button class="yts-next" data-act="next" hidden></button>
        <button class="yts-cancel" data-act="cancel" hidden>取消</button>
      </div>

      <details class="yts-make">
        <summary>製作設定</summary>
        <div class="yts-make-body">
          <input class="yts-prompt" placeholder="補充術語或人名（選填）" title="影片標題與說明會在 AI 校正／翻譯時自動帶入；這裡補充的術語也會提供給語音辨識">
          <div class="yts-field">
            <span>影片語言</span>
            <div class="yts-seg">
              <button data-lang="auto" title="自動偵測（支援約 100 種語言）">自動</button><button data-lang="zh">中</button><button data-lang="en">英</button><button data-lang="ja">日</button><button data-lang="ko">韓</button>
            </div>
          </div>
          <label class="yts-switch"><input type="checkbox" class="yts-correct"><span>中文影片用 AI 校正錯字</span></label>
          <label class="yts-switch"><input type="checkbox" class="yts-translate"><span>外語影片用 AI 翻成中文</span></label>
          <label class="yts-switch"><input type="checkbox" class="yts-accurate"><span>高準確度模型（Qwen3 雙軌，較慢）</span></label>
          <div class="yts-redo">
            <button data-act="reprocess" class="yts-reprocess" title="用保存的辨識結果套用最新的過濾規則，幾秒鐘完成、不用重轉">重新整理</button>
            <button data-act="regen" title="重新下載並轉錄整部影片">重新轉錄</button>
            <button data-act="correct" class="yts-zh-only">重新校正</button>
            <button data-act="translate" class="yts-foreign-only">重新翻譯</button>
          </div>
        </div>
      </details>

      <section class="yts-view">
        <div class="yts-seg yts-mode-row">
          <button data-mode="zh">中文</button><button data-mode="src">原文</button><button data-mode="both">雙語</button>
        </div>
        <div class="yts-steppers">
          <div class="yts-stepper"><span>字級</span>
            <button data-act="font-" aria-label="縮小字級">−</button><b data-val="font"></b><button data-act="font+" aria-label="放大字級">+</button>
          </div>
          <div class="yts-stepper"><span>時間偏移</span>
            <button data-act="off-" aria-label="字幕提早 0.5 秒">−</button><b data-val="offset"></b><button data-act="off+" aria-label="字幕延後 0.5 秒">+</button>
          </div>
        </div>
        <div class="yts-links">
          <button data-act="toggle" class="yts-togglebtn">隱藏字幕</button>
          <button data-act="raw" class="yts-rawbtn yts-zh-only">看原稿</button>
          <button data-act="resetpos">重設位置</button>
        </div>
        <div class="yts-links yts-files">
          <button data-act="srt">下載 SRT</button>
          <button data-act="txt">下載逐字稿</button>
          <button data-act="delete" class="yts-delete">刪除字幕</button>
        </div>
        <p class="yts-hint">拖曳字幕可以移動位置，Option+S 開關字幕</p>
      </section>`;
    stopEvents(panel);
    player.appendChild(panel);
    statusEl = panel.querySelector(".yts-status");
    promptEl = panel.querySelector(".yts-prompt");
    accurateEl = panel.querySelector(".yts-accurate");
    correctEl = panel.querySelector(".yts-correct");
    translateEl = panel.querySelector(".yts-translate");
    barEl = panel.querySelector(".yts-bar");
    nextEl = panel.querySelector(".yts-next");
    correctEl.addEventListener("change", () => { prefs.correct = correctEl.checked; savePrefs(); });
    translateEl.addEventListener("change", () => { prefs.translate = translateEl.checked; savePrefs(); });
    api("/health").then((res) => {
      openaiReady = !!res.data?.openai;
      const tip = openaiReady ? "" : "尚未設定 OPENAI_API_KEY（~/yt-subtitler/server/.env）";
      for (const el of [correctEl, translateEl]) {
        el.disabled = !openaiReady;
        el.parentElement.title = tip;
      }
      applyPrefs();
      render();
    });
    panel.addEventListener("click", onPanelClick);

    const controls = player.querySelector(".ytp-right-controls");
    btn = document.createElement("button");
    btn.className = "ytp-button yts-btn";
    btn.title = "字幕助手";
    btn.textContent = "字";
    btn.addEventListener("click", (e) => {
      e.stopPropagation();
      panel.hidden = !panel.hidden;
    });
    controls?.prepend(btn);

    document.addEventListener("pointerdown", (e) => {
      if (!panel.hidden && !panel.contains(e.target) && !btn.contains(e.target)) panel.hidden = true;
    }, true);

    applyPrefs();
    updatePanelForData();
  }

  // 字級設定值 = 播放器高 480px（一般觀看）時的大小；全螢幕會放大、迷你播放器會縮小
  const BASE_PLAYER_H = 480;
  function applyFontScale() {
    const h = overlay.parentElement?.clientHeight || BASE_PLAYER_H;
    const scale = Math.min(2.4, Math.max(0.5, h / BASE_PLAYER_H));
    overlay.style.fontSize = Math.round(prefs.fontSize * scale) + "px";
  }

  function applyPrefs() {
    if (!overlay) return;
    overlay.style.left = prefs.x + "%";
    overlay.style.top = prefs.y + "%";
    applyFontScale();
    overlay.style.display = prefs.visible ? "" : "none";
    panel.querySelector('[data-val="font"]').textContent = prefs.fontSize;
    panel.querySelector('[data-val="offset"]').textContent = (prefs.offset > 0 ? "+" : "") + prefs.offset.toFixed(1) + "s";
    correctEl.checked = prefs.correct && openaiReady;
    translateEl.checked = prefs.translate && openaiReady;
    for (const b of panel.querySelectorAll("[data-mode]")) b.classList.toggle("yts-on", b.dataset.mode === prefs.mode);
    for (const b of panel.querySelectorAll("[data-lang]")) b.classList.toggle("yts-on", b.dataset.lang === prefs.language);
    panel.querySelector(".yts-togglebtn").textContent = prefs.visible ? "隱藏字幕" : "顯示字幕";
  }

  function makeDraggable(el, container) {
    let dragging = false, sx, sy, ox, oy;
    el.addEventListener("pointerdown", (e) => {
      dragging = true;
      sx = e.clientX; sy = e.clientY; ox = prefs.x; oy = prefs.y;
      el.setPointerCapture(e.pointerId);
      el.classList.add("yts-dragging");
    });
    el.addEventListener("pointermove", (e) => {
      if (!dragging) return;
      const r = container.getBoundingClientRect();
      prefs.x = Math.min(95, Math.max(5, ox + ((e.clientX - sx) / r.width) * 100));
      prefs.y = Math.min(98, Math.max(8, oy + ((e.clientY - sy) / r.height) * 100));
      applyPrefs();
    });
    el.addEventListener("pointerup", () => {
      if (!dragging) return;
      dragging = false;
      el.classList.remove("yts-dragging");
      savePrefs();
    });
  }

  async function onPanelClick(e) {
    const lang = e.target.dataset?.lang;
    if (lang) {
      prefs.language = lang;
      savePrefs();
      return applyPrefs();
    }
    const mode = e.target.dataset?.mode;
    if (mode) {
      prefs.mode = mode;
      savePrefs();
      applyPrefs();
      return useSegments();
    }
    const act = e.target.dataset?.act;
    if (!act) return;
    switch (act) {
      case "close": panel.hidden = true; return;
      case "next": return runNext();
      case "delete": return deleteSubs(e.target);
      case "regen": return startJob(true);
      case "correct": return startPost("/correct", true);
      case "translate": return startPost("/translate", true);
      case "reprocess": return startPost("/reprocess", false);
      case "cancel": return cancelJob();
      case "txt": return downloadTxt();
      case "raw": showRaw = !showRaw; return useSegments();
      case "toggle": prefs.visible = !prefs.visible; break;
      case "font-": prefs.fontSize = Math.max(12, prefs.fontSize - 2); break;
      case "font+": prefs.fontSize = Math.min(64, prefs.fontSize + 2); break;
      case "off-": prefs.offset = Math.round((prefs.offset - 0.5) * 10) / 10; break;
      case "off+": prefs.offset = Math.round((prefs.offset + 0.5) * 10) / 10; break;
      case "resetpos": prefs.x = DEFAULT_PREFS.x; prefs.y = DEFAULT_PREFS.y; break;
      case "srt": return downloadSrt();
    }
    applyPrefs();
    savePrefs();
    resetTracks();
  }

  function showMsg(text, kind = "error") {
    message = { text, kind };
    render();
  }

  // 這份字幕目前的兩個步驟：轉錄 → 校正（中文）或翻譯（外語）
  function stageInfo() {
    const d = subsData;
    const running = job?.state === "running";
    const failed = job?.state === "error";
    const lang = d ? d.language || "zh" : job?.language || null;  // 舊快取沒有 language 欄位，都是中文
    const ai = lang === "zh" ? "校正" : lang ? "翻譯" : "校正／翻譯";
    const aiRunning = running && /AI/.test(job.stage || "");
    const aiFailed = failed && /校正|翻譯/.test(job.error || "");
    const aiDone = !!d && (lang === "zh" ? !!d.rawSegments : !!d.translation);

    // 正在跑 AI 處理就代表轉錄一定已完成（頁面剛打開時字幕可能還沒載入）
    const asr = aiRunning || d ? "done" : running ? "now" : failed ? "fail" : "todo";
    const aiState = aiRunning ? "now" : aiDone ? "done" : aiFailed ? "fail" : "todo";
    const words = { asr: "轉錄", ai };
    const label = (k, st) => ({ now: `${words[k]}中`, done: `已${words[k]}`, fail: `${words[k]}失敗`, todo: `未${words[k]}` })[st];
    return { d, lang, ai, running, asr, aiState, labels: { asr: label("asr", asr), ai: label("ai", aiState) } };
  }

  function render() {
    if (!panel) return;
    const st = stageInfo();
    const pct = st.running ? Math.round((job.progress || 0) * 100) : 0;

    for (const li of panel.querySelectorAll(".yts-stages li")) {
      const k = li.dataset.stage;
      li.dataset.state = k === "asr" ? st.asr : st.aiState;
      li.querySelector("span").textContent = st.labels[k];
    }
    barEl.hidden = !st.running;
    barEl.firstChild.style.width = pct + "%";

    // 狀態文字
    let text, kind = "";
    if (message) ({ text, kind } = message);
    else if (st.running) text = `${job.stage} ${pct}%`;
    else if (job?.state === "error") { text = job.error; kind = "error"; }
    else if (job?.state === "cancelled" && !st.d) text = "已取消";
    else if (st.d) text = summaryText(st.d);
    else if (job) text = "這部影片還沒有字幕";
    else text = "檢查中…";
    statusEl.textContent = text;
    statusEl.dataset.kind = kind;

    // 下一步按鈕：沒字幕 → 產生；有字幕但第二步沒做 → 開始校正/翻譯
    let next = null;
    if (!st.running && job) {
      if (!st.d) next = { text: st.asr === "fail" ? "重新產生字幕" : "產生字幕", primary: true };
      else if (st.aiState !== "done" && openaiReady && st.d.segments.length) {
        next = { text: (st.aiState === "fail" ? "重試" : "開始") + st.ai, primary: false };
      }
    }
    nextEl.hidden = !next;
    if (next) {
      nextEl.textContent = next.text;
      nextEl.classList.toggle("yts-primary", next.primary);
    }

    panel.querySelector(".yts-cancel").hidden = !st.running || job.stage === "取消中";
    panel.querySelector(".yts-reprocess").hidden = !st.d?.hasRaw;
    if (st.running) panel.querySelector(".yts-make").open = false;  // 製作中：收起設定，專心看進度
    panel.querySelectorAll(".yts-redo button").forEach((b) => { b.disabled = st.running; });

    btn.style.setProperty("--pct", pct);
    btn.classList.toggle("yts-busy", st.running);
    btn.classList.toggle("yts-ready", tracks.main.segs.length > 0 && !st.running);
    btn.title = "字幕助手：" + text;
  }

  const langNames = (() => {
    try { return new Intl.DisplayNames(["zh-TW"], { type: "language" }); } catch { return null; }
  })();
  function langName(code) {
    if (code === "zh") return "中文";
    try { return langNames?.of(code) || code; } catch { return code; }
  }

  function summaryText(d) {
    if (!d.segments.length) return "沒有偵測到可以辨識的講話（可能整段都是音樂或靜音）";
    let text = `${langName(d.language || "zh")}，${d.segments.length} 句`;
    if (d.rawSegments) text += showRaw ? "，正在看校正前的原稿" : `，AI 改了 ${d.corrected?.changed ?? 0} 句`;
    if (d.translation) text += `，翻成 ${d.translation.cues.length} 句中文`;
    if (d.quality === "accurate") text += "，高準確度模型";
    return text;
  }

  function runNext() {
    const st = stageInfo();
    if (!st.d) return startJob(st.asr === "fail");
    return startPost(st.lang === "zh" ? "/correct" : "/translate", true);
  }

  async function deleteSubs(el) {
    // 按兩次才刪：第一次變成「確定刪除？」，3 秒內再按一次
    if (!deleteArmed) {
      el.textContent = "確定刪除？";
      el.classList.add("yts-armed");
      deleteArmed = setTimeout(() => {
        deleteArmed = null;
        el.textContent = "刪除字幕";
        el.classList.remove("yts-armed");
      }, 3000);
      return;
    }
    clearTimeout(deleteArmed);
    deleteArmed = null;
    el.textContent = "刪除字幕";
    el.classList.remove("yts-armed");
    const res = await api("/subs/" + videoId, "DELETE");
    if (!res.ok) return showMsg(res.data?.error || serverDownMsg(res));
    subsData = null;
    tracks.main.segs = [];
    tracks.sub.segs = [];
    resetTracks();
    job = { state: "none" };
    message = null;
    updatePanelForData();
    render();
  }

  // 依影片語言/是否有翻譯，只顯示用得到的按鈕
  function updatePanelForData() {
    if (!panel) return;
    const d = subsData;
    const lang = d ? d.language || "zh" : null;  // 舊快取沒有 language 欄位，都是中文
    panel.querySelectorAll(".yts-zh-only").forEach((el) => { el.hidden = lang !== "zh"; });
    panel.querySelectorAll(".yts-foreign-only").forEach((el) => { el.hidden = !lang || lang === "zh"; });
    panel.querySelector(".yts-mode-row").hidden = !d?.translation;
    panel.querySelector(".yts-make").open = !d;
    panel.querySelector(".yts-make summary").textContent = d ? "重新製作字幕" : "製作設定";
    panel.querySelector(".yts-redo").hidden = !d;
    panel.querySelector(".yts-view").hidden = !d;
  }

  // ---------- 伺服器互動 ----------
  async function startJob(force) {
    if (!videoId) return;
    const res = await api("/jobs", "POST", {
      videoId, force,
      prompt: promptEl.value,
      quality: accurateEl.checked ? "accurate" : "fast",
      language: prefs.language,
      correct: correctEl.checked,
      translate: translateEl.checked,
    });
    if (!res.ok) return showMsg(serverDownMsg(res));
    handleJobState(res.data);
  }

  async function startPost(path, needsAI) {
    if (!videoId) return;
    if (needsAI && !openaiReady) return showMsg("還沒設定 OpenAI API key，請填在 ~/yt-subtitler/server/.env");
    const res = await api(path, "POST", { videoId });
    if (!res.ok) return showMsg(res.data?.error || serverDownMsg(res));
    handleJobState(res.data);
  }

  async function cancelJob() {
    const res = await api(`/jobs/${videoId}/cancel`, "POST", {});
    if (!res.ok) return showMsg(serverDownMsg(res));
    if (job) job.stage = "取消中";
    render();
  }

  function serverDownMsg(res) {
    return res.status === 0
      ? "連不到本機伺服器。請在終端機執行 ~/yt-subtitler/ytsub start"
      : res.data?.error || res.error || "發生錯誤";
  }

  function handleJobState(j) {
    clearTimeout(pollTimer);
    job = j;
    message = null;
    if (j.state === "done") return loadSubs();
    if (j.state === "error" || j.state === "cancelled") return loadSubs();  // 失敗或取消時，已存好的字幕照樣載入
    render();
    if (j.state === "running") {
      const vid = videoId;
      pollTimer = setTimeout(async () => {
        if (vid !== videoId) return;
        const res = await api("/jobs/" + vid);
        if (res.ok) handleJobState(res.data);
        else showMsg(serverDownMsg(res));
      }, 2000);
    }
  }

  async function loadSubs() {
    const vid = videoId;
    const res = await api("/subs/" + vid);
    if (vid !== videoId) return;
    if (res.status === 404) {  // 轉錄本身失敗，沒有字幕檔
      subsData = null;
      updatePanelForData();
      return render();
    }
    if (!res.ok) return showMsg(serverDownMsg(res));
    subsData = res.data;
    showRaw = false;
    if (res.data.prompt && !promptEl.value) promptEl.value = res.data.prompt;
    accurateEl.checked = res.data.quality === "accurate";
    useSegments();
  }

  function useSegments() {
    updatePanelForData();
    if (!subsData) return;
    const d = subsData;
    const hasRaw = !!d.rawSegments;
    const src = (showRaw && hasRaw ? d.rawSegments : d.segments) || [];
    const zh = d.translation?.lines;
    if (zh && prefs.mode !== "src") {
      tracks.main.segs = zh;
      tracks.sub.segs = prefs.mode === "both" ? src : [];
    } else {
      tracks.main.segs = src;
      tracks.sub.segs = [];
    }
    resetTracks();

    const rawBtn = panel.querySelector(".yts-rawbtn");
    rawBtn.hidden = !hasRaw;
    rawBtn.textContent = showRaw ? "看校正版" : "看原稿";
    render();
  }

  async function checkVideo() {
    const vid = new URLSearchParams(location.search).get("v");
    if (location.pathname !== "/watch" || !vid) return;
    const player = document.querySelector("#movie_player");
    if (!player || !player.querySelector(".ytp-right-controls")) return setTimeout(checkVideo, 500);
    buildUI(player);
    if (vid === videoId) return;
    videoId = vid;
    subsData = null;
    tracks.main.segs = [];
    tracks.sub.segs = [];
    resetTracks();
    promptEl.value = "";
    accurateEl.checked = false;
    job = null;
    message = null;
    updatePanelForData();
    render();
    const res = await api("/jobs/" + vid);
    if (!res.ok) return showMsg(serverDownMsg(res));
    handleJobState(res.data);
  }

  function downloadSrt() {
    // 雙語模式下載「整句中文 + 原文」；其他模式下載目前的主字幕
    const both = prefs.mode === "both" && subsData?.translation;
    const items = both
      ? subsData.translation.cues.map((c) => ({ ...c, text: `${c.text}\n${c.src}` }))
      : tracks.main.segs;
    if (!items.length) return showMsg("還沒有字幕可以下載");
    const t = (s) => {
      const ms = Math.round(s * 1000);
      const p = (n, w = 2) => String(n).padStart(w, "0");
      return `${p(Math.floor(ms / 3600000))}:${p(Math.floor(ms / 60000) % 60)}:${p(Math.floor(ms / 1000) % 60)},${p(ms % 1000, 3)}`;
    };
    const srt = items.map((s, i) => `${i + 1}\n${t(s.start)} --> ${t(s.end)}\n${s.text}\n`).join("\n");
    saveFile(srt, `${document.title.replace(/ - YouTube$/, "") || videoId}.srt`);
  }

  function downloadTxt() {
    // 逐字稿：每分鐘一段、段首標時間，方便做筆記或丟給 AI 摘要
    const segs = subsData?.translation && prefs.mode !== "src" ? subsData.translation.cues : subsData?.segments;
    if (!segs?.length) return showMsg("還沒有字幕可以下載");
    const spaced = !["zh", "ja", "th"].includes(subsData.language || "zh") || segs === subsData.translation?.cues;
    const hms = (t) => [Math.floor(t / 3600), Math.floor(t / 60) % 60, Math.floor(t % 60)]
      .map((n, i) => (i ? String(n).padStart(2, "0") : n)).join(":");
    const paras = [];
    for (const s of segs) {
      const last = paras[paras.length - 1];
      if (!last || s.start - last.start >= 60) paras.push({ start: s.start, texts: [s.text] });
      else last.texts.push(s.text);
    }
    const sep = segs === subsData.translation?.cues ? "，" : spaced ? " " : "";
    const body = paras.map((p) => `[${hms(p.start)}] ${p.texts.join(sep)}`).join("\n\n");
    const title = document.title.replace(/ - YouTube$/, "");
    saveFile(`${title}\nhttps://www.youtube.com/watch?v=${videoId}\n\n${body}\n`, `${title || videoId}.txt`);
  }

  function saveFile(text, name) {
    const a = document.createElement("a");
    a.href = URL.createObjectURL(new Blob([text], { type: "text/plain;charset=utf-8" }));
    a.download = name.replace(/[\\/:*?"<>|]/g, "_");
    a.click();
    setTimeout(() => URL.revokeObjectURL(a.href), 1000);
  }

  // ---------- 字幕同步：直接讀 video.currentTime，所以倍速/拖曳都自動對齊 ----------
  function findSegment(segs, t) {
    let lo = 0, hi = segs.length - 1;
    while (lo <= hi) {
      const mid = (lo + hi) >> 1;
      if (segs[mid].end < t) lo = mid + 1;
      else if (segs[mid].start > t) hi = mid - 1;
      else return mid;
    }
    return -1;
  }

  function tick() {
    requestAnimationFrame(tick);
    if (!overlay) return;
    const player = overlay.parentElement;
    if (player?.classList.contains("ad-showing")) {
      overlay.classList.remove("yts-show");
      resetTracks();
      return;
    }
    const video = player?.querySelector("video");
    const t = video ? video.currentTime + prefs.offset : -1;
    let any = false;
    for (const tr of [tracks.main, tracks.sub]) {
      const idx = video && tr.segs.length ? findSegment(tr.segs, t) : -1;
      if (idx >= 0) any = true;
      if (idx === tr.last) continue;
      tr.last = idx;
      tr.el.firstChild.textContent = idx >= 0 ? tr.segs[idx].text : "";
      tr.el.classList.toggle("yts-empty", idx < 0);
    }
    overlay.classList.toggle("yts-show", any);
    if (any) avoidObstacles(player);
  }

  // 控制列出現時、或 YouTube 自己的字幕開著時，字幕被擋到就往上移（跟 YouTube 原生字幕的做法一樣）
  let lift = 0;
  function avoidObstacles(player) {
    // 用 offset* 算「沒有上移時」的位置：它不受 transform 影響。
    // 若用 getBoundingClientRect，上移動畫進行中讀到的是半路的位置，會越算越歪。
    const p = player.getBoundingClientRect();
    const w = overlay.offsetWidth, h = overlay.offsetHeight;
    const base = {  // 字幕以 (left, top) 為底部中點：translate(-50%, -100%)
      left: p.left + overlay.offsetLeft - w / 2, right: p.left + overlay.offsetLeft + w / 2,
      bottom: p.top + overlay.offsetTop, top: p.top + overlay.offsetTop - h,
    };
    const obstacles = [];
    if (!player.classList.contains("ytp-autohide")) {
      const bar = player.querySelector(".ytp-chrome-bottom");
      if (bar) obstacles.push(bar.getBoundingClientRect());
    }
    for (const c of player.querySelectorAll(".caption-window")) {
      if (c.textContent.trim()) obstacles.push(c.getBoundingClientRect());
    }
    // 由下往上處理：先避開控制列，上移後若撞到 YouTube 字幕再繼續往上
    obstacles.sort((a, b) => b.top - a.top);
    let need = 0;
    for (const r of obstacles) {
      const hOverlap = base.left < r.right && base.right > r.left;
      const vOverlap = base.bottom - need > r.top - 6 && base.top - need < r.bottom;
      if (hOverlap && vOverlap) need = base.bottom - (r.top - 6);
    }
    need = Math.max(0, Math.round(need));
    if (need !== lift) {
      lift = need;
      overlay.style.setProperty("--yts-lift", lift + "px");
    }
  }

  // ---------- 啟動 ----------
  chrome.storage.local.get("prefs", (r) => {
    prefs = { ...DEFAULT_PREFS, ...(r.prefs || {}) };
    applyPrefs();
  });
  document.addEventListener("keydown", (e) => {
    // Option+S（Windows 為 Alt+S）開關字幕；在輸入框打字時不觸發
    if (!e.altKey || e.code !== "KeyS" || e.metaKey || e.ctrlKey) return;
    const el = e.target;
    if (el.isContentEditable || /^(INPUT|TEXTAREA|SELECT)$/.test(el.tagName)) return;
    if (!overlay) return;
    e.preventDefault();
    prefs.visible = !prefs.visible;
    applyPrefs();
    savePrefs();
  }, true);
  document.addEventListener("yt-navigate-finish", checkVideo);
  checkVideo();
  requestAnimationFrame(tick);
})();
