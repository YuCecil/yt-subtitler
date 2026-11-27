// 由背景轉發請求到本機伺服器（避開 YouTube 頁面的 CORS / 本機網路存取限制）
const BASE = "http://127.0.0.1:8765";

chrome.runtime.onMessage.addListener((msg, _sender, sendResponse) => {
  if (msg?.type !== "api") return;
  fetch(BASE + msg.path, {
    method: msg.method || "GET",
    headers: msg.body ? { "Content-Type": "application/json" } : undefined,
    body: msg.body ? JSON.stringify(msg.body) : undefined,
  })
    .then(async (r) => sendResponse({ ok: r.ok, status: r.status, data: await r.json().catch(() => ({})) }))
    .catch((e) => sendResponse({ ok: false, status: 0, error: String(e) }));
  return true; // 非同步回應
});
