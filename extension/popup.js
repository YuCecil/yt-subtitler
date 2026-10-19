// 擴充功能的彈出視窗：伺服器狀態、進行中的工作、已轉好的影片清單
const BASE = "http://127.0.0.1:8765";
const $ = (id) => document.getElementById(id);

const langNames = (() => {
  try { return new Intl.DisplayNames(["zh-TW"], { type: "language" }); } catch { return null; }
})();
const langName = (c) => (c === "zh" ? "中文" : langNames?.of(c) || c);
const hm = (sec) => {
  const m = Math.round(sec / 60);
  return m >= 60 ? `${Math.floor(m / 60)} 小時 ${m % 60} 分` : `${m} 分鐘`;
};
const ago = (ts) => {
  const d = Math.floor((Date.now() / 1000 - ts) / 86400);
  return d <= 0 ? "今天" : d === 1 ? "昨天" : `${d} 天前`;
};

function el(tag, cls, text) {
  const e = document.createElement(tag);
  if (cls) e.className = cls;
  if (text != null) e.textContent = text;
  return e;
}

async function get(path) {
  const r = await fetch(BASE + path);
  if (!r.ok) throw new Error(r.status);
  return r.json();
}

async function refresh() {
  let health, lib;
  try {
    [health, lib] = await Promise.all([get("/health"), get("/library")]);
  } catch {
    $("dot").className = "dot off";
    const s = $("server");
    s.className = "server off";
    s.replaceChildren("伺服器沒有在執行。請在終端機輸入 ", el("code", "", "~/yt-subtitler/ytsub start"));
    $("busy").hidden = true;
    $("list").replaceChildren();
    $("empty").hidden = true;
    return;
  }
  $("dot").className = "dot on";
  $("server").className = "server";
  $("server").textContent = `伺服器執行中（v${health.version}）．AI 校正/翻譯：${health.openai ? "可用" : "未設定 API key"}`;

  const titles = Object.fromEntries(lib.items.map((x) => [x.videoId, x.title]));
  const busy = health.busy || [];
  $("busy").hidden = !busy.length;
  $("busy").replaceChildren(...busy.map((j) => {
    const box = el("div");
    const bar = el("div", "bar");
    const fill = el("i");
    fill.style.width = `${Math.round((j.progress || 0) * 100)}%`;
    bar.append(fill);
    box.append(el("div", "job-title", titles[j.videoId] || j.videoId),
               el("div", "job-stage", `${j.stage} ${Math.round((j.progress || 0) * 100)}%`), bar);
    return box;
  }));

  $("empty").hidden = lib.items.length > 0;
  $("list").replaceChildren(...lib.items.slice(0, 8).map((x) => {
    const a = el("a");
    a.href = `https://www.youtube.com/watch?v=${x.videoId}`;
    a.target = "_blank";
    const meta = el("div", "meta", `${langName(x.language)}．${hm(x.duration)}．${ago(x.updatedAt)}`);
    if (x.corrected) meta.append(el("span", "tag", "已校正"));
    if (x.translated) meta.append(el("span", "tag", "已翻譯"));
    if (x.running) meta.append(el("span", "tag", "處理中"));
    a.append(el("div", "title", x.title || x.videoId), meta);
    const li = el("li");
    li.append(a);
    return li;
  }));
}

$("manage").addEventListener("click", () => chrome.tabs.create({ url: chrome.runtime.getURL("manager.html") }));
refresh();
setInterval(refresh, 2000);
