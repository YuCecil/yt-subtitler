// 字幕管理頁：列出所有已轉好的字幕，可以搜尋、排序、下載、重新整理、重跑 AI、刪除、取消進行中的工作
const BASE = "http://127.0.0.1:8765";
const $ = (id) => document.getElementById(id);

let items = [];
let health = null;
let armed = null; // 正在等待第二次確認的刪除按鈕

const langNames = (() => {
  try { return new Intl.DisplayNames(["zh-TW"], { type: "language" }); } catch { return null; }
})();
const langName = (c) => (c === "zh" ? "中文" : langNames?.of(c) || c);
const hm = (sec) => {
  const m = Math.round(sec / 60);
  return m >= 60 ? `${Math.floor(m / 60)} 小時 ${m % 60} 分` : `${m} 分鐘`;
};
const mb = (b) => (b >= 1048576 ? `${(b / 1048576).toFixed(1)} MB` : `${Math.max(1, Math.round(b / 1024))} KB`);
const date = (ts) => new Date(ts * 1000).toLocaleDateString("zh-TW", { month: "numeric", day: "numeric" });

function el(tag, attrs = {}, ...children) {
  const e = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (k === "class") e.className = v;
    else if (k.startsWith("on")) e.addEventListener(k.slice(2), v);
    else e.setAttribute(k, v);
  }
  e.append(...children.filter((c) => c != null));
  return e;
}

async function call(path, method = "GET", body) {
  const r = await fetch(BASE + path, {
    method,
    headers: body ? { "Content-Type": "application/json" } : undefined,
    body: body ? JSON.stringify(body) : undefined,
  });
  const data = await r.json().catch(() => ({}));
  if (!r.ok) throw new Error(data.error || `HTTP ${r.status}`);
  return data;
}

function toast(text, isError = false) {
  const t = $("toast");
  t.textContent = text;
  t.className = "toast" + (isError ? " error" : "");
  t.hidden = false;
  clearTimeout(toast.timer);
  toast.timer = setTimeout(() => { t.hidden = true; }, 5000);
}

// ---------- 下載 ----------

function save(text, name) {
  const a = el("a", { href: URL.createObjectURL(new Blob([text], { type: "text/plain;charset=utf-8" })),
                      download: name.replace(/[\\/:*?"<>|]/g, "_") });
  a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 1000);
}

function srtTime(s) {
  const ms = Math.round(s * 1000);
  const p = (n, w = 2) => String(n).padStart(w, "0");
  return `${p(Math.floor(ms / 3600000))}:${p(Math.floor(ms / 60000) % 60)}:${p(Math.floor(ms / 1000) % 60)},${p(ms % 1000, 3)}`;
}

async function download(item, kind) {
  const d = await call(`/subs/${item.videoId}`);
  // 有翻譯的用中文譯文，否則用原文（已校正的版本）
  const lines = d.translation ? d.translation.lines : d.segments;
  if (kind === "srt") {
    const srt = lines.map((s, i) => `${i + 1}\n${srtTime(s.start)} --> ${srtTime(s.end)}\n${s.text}\n`).join("\n");
    return save(srt, `${d.title || item.videoId}.srt`);
  }
  const segs = d.translation ? d.translation.cues : d.segments;
  const sep = d.translation ? "，" : ["zh", "ja", "th"].includes(d.language || "zh") ? "" : " ";
  const hms = (t) => [Math.floor(t / 3600), Math.floor(t / 60) % 60, Math.floor(t % 60)]
    .map((n, i) => (i ? String(n).padStart(2, "0") : n)).join(":");
  const paras = [];
  for (const s of segs) {
    const last = paras[paras.length - 1];
    if (!last || s.start - last.start >= 60) paras.push({ start: s.start, texts: [s.text] });
    else last.texts.push(s.text);
  }
  const body = paras.map((p) => `[${hms(p.start)}] ${p.texts.join(sep)}`).join("\n\n");
  save(`${d.title}\nhttps://www.youtube.com/watch?v=${item.videoId}\n\n${body}\n`, `${d.title || item.videoId}.txt`);
}

// ---------- 動作 ----------

async function act(item, action, button) {
  try {
    if (action === "delete") {
      if (armed !== button) {
        disarm();
        armed = button;
        button.textContent = "確定刪除？";
        button.classList.add("armed");
        armed.timer = setTimeout(disarm, 3000);
        return;
      }
      disarm();
      await call(`/subs/${item.videoId}`, "DELETE");
      toast(`已刪除「${item.title}」`);
    } else if (action === "srt" || action === "txt") {
      return await download(item, action);
    } else if (action === "reprocess") {
      await call("/reprocess", "POST", { videoId: item.videoId });
      toast("已開始重新整理字幕（幾秒鐘完成；原本有 AI 校正或翻譯的會再跑一次）");
    } else if (action === "correct" || action === "translate") {
      await call(`/${action}`, "POST", { videoId: item.videoId });
      toast(action === "correct" ? "已開始 AI 校正" : "已開始 AI 翻譯");
    } else if (action === "cancel") {
      await call(`/jobs/${item.videoId}/cancel`, "POST", {});
      toast("已取消");
    }
  } catch (e) {
    toast(String(e.message || e), true);
  }
  refresh();
}

function disarm() {
  if (!armed) return;
  clearTimeout(armed.timer);
  armed.textContent = "刪除";
  armed.classList.remove("armed");
  armed = null;
}

// ---------- 畫面 ----------

function renderBusy() {
  const busy = health?.busy || [];
  const titles = Object.fromEntries(items.map((x) => [x.videoId, x.title]));
  $("busy").hidden = !busy.length;
  $("busy").replaceChildren(...busy.map((j) => {
    const pct = Math.round((j.progress || 0) * 100);
    const fill = el("i");
    fill.style.width = pct + "%";
    return el("div", { class: "job" },
      el("div", {}, el("div", { class: "job-title" }, titles[j.videoId] || j.videoId),
                    el("div", { class: "job-stage" }, `${j.stage} ${pct}%`)),
      el("button", { class: "danger", onclick: () => act({ videoId: j.videoId }, "cancel") }, "取消"),
      el("div", { class: "bar" }, fill));
  }));
}

function renderList() {
  const q = $("q").value.trim().toLowerCase();
  const sort = $("sort").value;
  const shown = items
    .filter((x) => !q || (x.title + " " + (x.prompt || "")).toLowerCase().includes(q))
    .sort((a, b) => sort === "title" ? (a.title || "").localeCompare(b.title || "", "zh-TW")
      : sort === "duration" ? b.duration - a.duration
      : sort === "bytes" ? b.bytes - a.bytes
      : b.updatedAt - a.updatedAt);

  const total = items.reduce((s, x) => s + x.bytes, 0);
  $("totals").textContent = items.length ? `${items.length} 部影片，共 ${mb(total)}` : "";
  $("empty").hidden = shown.length > 0;
  $("empty").textContent = items.length ? "沒有符合的影片" : "還沒有字幕。打開 YouTube 影片，點播放器右下角的「字」開始。";

  // 資料沒變就不重畫：每 3 秒重畫會把按鈕換掉，正要按的時候會按不到、hover 也會閃
  const sig = JSON.stringify([shown, health?.openai]);
  if (armed || sig === renderList.sig) return;
  renderList.sig = sig;
  $("list").replaceChildren(...shown.map((x) => {
    const zh = x.language === "zh";
    const busy = x.running;
    const meta = el("div", { class: "meta" },
      ...[langName(x.language), hm(x.duration), `${x.lines} 句`, `${date(x.updatedAt)} 更新`, mb(x.bytes)].map((t) => el("span", {}, t)),
      x.corrected ? el("span", { class: "tag" }, "已校正") : null,
      x.translated ? el("span", { class: "tag" }, "已翻譯") : null,
      busy ? el("span", { class: "tag" }, "處理中") : null);
    const btn = (label, action, opts = {}) => {
      const b = el("button", { class: opts.danger ? "danger" : "", title: opts.title || "" }, label);
      b.disabled = busy || opts.disabled;
      b.addEventListener("click", () => act(x, action, b));
      return b;
    };
    const ai = health?.openai;
    return el("li", {},
      el("a", { class: "title", href: `https://www.youtube.com/watch?v=${x.videoId}`, target: "_blank" }, x.title || x.videoId),
      meta,
      el("div", { class: "actions" },
        btn("下載 SRT", "srt"),
        btn("下載逐字稿", "txt"),
        x.hasRaw ? btn("重新整理", "reprocess", { title: "用保存的辨識結果套用最新的過濾規則，不用重轉" }) : null,
        zh ? btn(x.corrected ? "重新校正" : "AI 校正", "correct", { disabled: !ai, title: ai ? "" : "還沒設定 OpenAI API key" })
           : btn(x.translated ? "重新翻譯" : "AI 翻譯", "translate", { disabled: !ai, title: ai ? "" : "還沒設定 OpenAI API key" }),
        btn("刪除", "delete", { danger: true })));
  }));
}

async function refresh() {
  try {
    const [h, lib] = await Promise.all([call("/health"), call("/library")]);
    health = h;
    items = lib.items;
    $("server").className = "server";
    $("server").textContent = `伺服器執行中（v${h.version}）。AI 校正與翻譯${h.openai ? "可用" : "需要先設定 OpenAI API key"}`;
  } catch {
    health = null;
    $("server").className = "server off";
    $("server").replaceChildren("伺服器沒有在執行。請在終端機輸入 ", el("code", {}, "~/yt-subtitler/ytsub start"));
  }
  renderBusy();
  renderList();
}

$("q").addEventListener("input", renderList);
$("sort").addEventListener("change", renderList);
refresh();
setInterval(refresh, 3000);
