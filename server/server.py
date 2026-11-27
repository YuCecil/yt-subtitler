"""YT Subtitler 本機伺服器（只綁 127.0.0.1:8765）。只處理 HTTP，實際工作在 jobs.py。

API：
  GET    /health                       伺服器狀態、模型、OpenAI 是否可用
  GET    /library                      已轉好的影片清單
  POST   /jobs        {videoId, prompt?, quality?, language?, correct?, translate?, force?}  產生字幕
  GET    /jobs/<id>                    工作狀態 {state, stage, progress, language?, error?}
  POST   /jobs/<id>/cancel             取消進行中的工作
  POST   /correct     {videoId}        只跑 AI 校正（中文）
  POST   /translate   {videoId}        只跑 AI 翻譯（外語 → 中文）
  POST   /reprocess   {videoId}        用保存的原始辨識結果重新產生字幕（不用 GPU）
  GET    /subs/<id>   /subs/<id>.srt   字幕
  DELETE /subs/<id>                    刪除字幕
state：none / running / done / error / cancelled
"""
import json
import re
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import asr
import correct
import jobs
import translate
from config import HOST, MODELS, PORT
from errors import UserError

VERSION = "1.1.0"
VIDEO_ID_RE = re.compile(r"^[A-Za-z0-9_-]{11}$")


def fmt_srt_time(t):
    ms = int(round(t * 1000))
    h, ms = divmod(ms, 3600000)
    m, ms = divmod(ms, 60000)
    s, ms = divmod(ms, 1000)
    return f"{h:02}:{m:02}:{s:02},{ms:03}"


def to_srt(segs):
    return "\n".join(f"{i}\n{fmt_srt_time(s['start'])} --> {fmt_srt_time(s['end'])}\n{s['text']}\n"
                     for i, s in enumerate(segs, 1))


class Handler(BaseHTTPRequestHandler):
    def _send(self, code, body, ctype="application/json; charset=utf-8"):
        if not isinstance(body, (bytes, str)):
            body = json.dumps(body, ensure_ascii=False)
        if isinstance(body, str):
            body = body.encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Access-Control-Allow-Origin", "*")
        self.end_headers()
        self.wfile.write(body)

    def _error(self, code, msg):
        self._send(code, {"error": msg})

    def _body(self):
        length = int(self.headers.get("Content-Length", 0))
        try:
            return json.loads(self.rfile.read(length) or b"{}")
        except json.JSONDecodeError:
            return {}

    def do_OPTIONS(self):
        self.send_response(204)
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, DELETE, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.end_headers()

    def do_GET(self):
        parts = self.path.split("?")[0].strip("/").split("/")
        if parts == ["health"]:
            return self._send(200, {
                "ok": True, "version": VERSION, "models": MODELS,
                "openai": correct.available(), "openaiModel": correct.model(),
                "translateModel": translate.model(), "busy": jobs.active(),
            })
        if parts == ["library"]:
            return self._send(200, {"items": jobs.library()})
        if len(parts) == 2 and parts[0] == "jobs" and VIDEO_ID_RE.match(parts[1]):
            return self._send(200, jobs.status(parts[1]))
        if len(parts) == 2 and parts[0] == "subs":
            vid, srt = parts[1], parts[1].endswith(".srt")
            vid = vid[:-4] if srt else vid
            data = jobs.load(vid) if VIDEO_ID_RE.match(vid) else None
            if not data:
                return self._error(404, "這部影片還沒有字幕")
            if srt:
                return self._send(200, to_srt(data["segments"]), "text/plain; charset=utf-8")
            data["hasRaw"] = jobs.raw_path(vid).exists()  # 有原始結果才能「重新整理字幕」
            return self._send(200, data)
        self._error(404, "not found")

    def do_POST(self):
        path = self.path.split("?")[0].rstrip("/")
        body = self._body()
        m = re.fullmatch(r"/jobs/([A-Za-z0-9_-]{11})/cancel", path)
        if m:
            return self._send(200, {"cancelled": jobs.cancel(m.group(1))})

        vid = body.get("videoId", "")
        if not VIDEO_ID_RE.match(vid):
            return self._error(400, "videoId 格式不對")
        try:
            if path == "/jobs":
                if jobs.subs_path(vid).exists() and not body.get("force"):
                    return self._send(200, jobs.status(vid))
                lang = body.get("language") or "auto"
                if lang != "auto" and lang not in asr.SUPPORTED:
                    return self._error(400, f"不支援的語言：{lang}")
                return self._send(202, jobs.start_transcribe(
                    vid, prompt=(body.get("prompt") or "").strip(),
                    quality="accurate" if body.get("quality") == "accurate" else "fast",
                    lang=lang, do_correct=bool(body.get("correct")), do_translate=bool(body.get("translate"))))
            if path in ("/correct", "/translate"):
                return self._send(202, jobs.start_ai(vid, path[1:]))
            if path == "/reprocess":
                return self._send(202, jobs.start_reprocess(vid))
        except UserError as e:
            return self._error(400, str(e))
        self._error(404, "not found")

    def do_DELETE(self):
        parts = self.path.split("?")[0].strip("/").split("/")
        if len(parts) != 2 or parts[0] != "subs" or not VIDEO_ID_RE.match(parts[1]):
            return self._error(404, "not found")
        try:
            jobs.delete(parts[1])
        except UserError as e:
            return self._error(409, str(e))
        print(f"[delete] {parts[1]}", flush=True)
        self._send(200, {"state": "none"})

    def log_message(self, fmt, *args):
        pass


def main():
    try:
        httpd = ThreadingHTTPServer((HOST, PORT), Handler)
    except OSError as e:
        if e.errno == 48:  # Address already in use
            raise SystemExit(f"連接埠 {PORT} 已被占用：伺服器可能已經在執行了（用 ./ytsub status 確認）")
        raise
    print(f"YT Subtitler {VERSION} on http://{HOST}:{PORT}  models={MODELS}", flush=True)
    httpd.serve_forever()


if __name__ == "__main__":
    main()
