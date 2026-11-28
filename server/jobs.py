"""工作管理：轉錄、AI 校正/翻譯、重新整理字幕、取消，以及字幕檔的讀寫。

字幕檔：cache/<id>.json（給前端顯示）；Whisper 原始結果：cache/<id>.raw.json（重算用）。
同一時間只有一部影片在用 GPU，其他的排隊。
"""
import json
import os
import re
import sys
import tempfile
import threading
import time
import traceback

import openai

import asr
import correct
import languages
import media
import prompts
import translate
import updater
from config import ALIGN_WHISPER_MODEL, CACHE, FALLBACK_ACCURATE_WHISPER, MODELS, SERVER_DIR
from errors import Cancelled, DownloadFailed, UserError
from postprocess import postprocess

RAW_KEYS = ("start", "end", "text", "words", "avg_logprob", "no_speech_prob", "compression_ratio")

_jobs: dict[str, dict] = {}
_lock = threading.Lock()
_gpu = threading.Lock()  # 一次只轉一部，避免 GPU 記憶體打架


# ---------- 字幕檔 ----------

def subs_path(vid):
    return CACHE / f"{vid}.json"


def raw_path(vid):
    return CACHE / f"{vid}.raw.json"


def load(vid):
    p = subs_path(vid)
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def save(vid, data):
    data["updatedAt"] = int(time.time())
    tmp = subs_path(vid).with_suffix(".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    tmp.replace(subs_path(vid))  # 原子寫入：寫到一半當機也不會留下壞掉的檔案


def delete(vid):
    with _lock:
        if _jobs.get(vid, {}).get("state") == "running":
            raise UserError("這部影片正在處理中，完成或取消後才能刪除")
        _jobs.pop(vid, None)
    subs_path(vid).unlink(missing_ok=True)
    raw_path(vid).unlink(missing_ok=True)


def library():
    """已轉好的影片清單（給擴充功能的彈出視窗）。"""
    items = []
    for p in CACHE.glob("*.json"):
        if p.name.endswith(".raw.json"):
            continue
        try:
            d = json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            continue
        segs = d.get("segments") or []
        raw = raw_path(p.stem)
        items.append({
            "videoId": p.stem,
            "title": d.get("title") or "",
            "language": d.get("language", "zh"),
            "duration": d.get("duration") or (segs[-1]["end"] if segs else 0),
            "lines": len(segs),
            "corrected": bool(d.get("rawSegments")),
            "translated": bool(d.get("translation")),
            "updatedAt": d.get("updatedAt") or int(p.stat().st_mtime),
            "running": _jobs.get(p.stem, {}).get("state") == "running",
            "hasRaw": raw.exists(),
            "bytes": p.stat().st_size + (raw.stat().st_size if raw.exists() else 0),
            "prompt": d.get("prompt", ""),
        })
    return sorted(items, key=lambda x: -x["updatedAt"])


# ---------- 工作狀態 ----------

def status(vid):
    with _lock:
        if vid in _jobs:
            return {k: v for k, v in _jobs[vid].items() if k != "cancel"}
    return {"state": "done", "stage": "完成", "progress": 1.0} if subs_path(vid).exists() else {"state": "none"}


def _set(vid, **kw):
    with _lock:
        job = _jobs.setdefault(vid, {})
        # 按下取消後維持「取消中」（前端靠這個字串鎖住取消按鈕），只有結束時（帶 cancel=False）才改
        if job.get("cancel") and "cancel" not in kw:
            kw.pop("stage", None)
        job.update(kw)


def _stage(vid, reset_progress=False):
    """給 asr 回報階段用：先檢查取消，取消後不再改階段文字。"""
    def f(st):
        _check_cancel(vid)
        _set(vid, stage=st, **({"progress": 0.0} if reset_progress else {}))
    return f


def _check_cancel(vid):
    if _jobs.get(vid, {}).get("cancel"):
        raise Cancelled()


def _progress(vid):
    def f(p):
        _check_cancel(vid)
        _set(vid, progress=p)
    return f


def active():
    """進行中的工作（重啟伺服器前要先確認是空的）。"""
    with _lock:
        return [{"videoId": v, "stage": j.get("stage"), "progress": j.get("progress")}
                for v, j in _jobs.items() if j.get("state") == "running"]


def cancel(vid):
    with _lock:
        job = _jobs.get(vid)
        if not job or job.get("state") != "running":
            return False
        job["cancel"] = True
        job["stage"] = "取消中"
        return True


def _start(vid, stage, target, *args):
    """登記工作並開執行緒。已在跑就回傳現在的狀態。"""
    with _lock:
        if _jobs.get(vid, {}).get("state") == "running":
            return {k: v for k, v in _jobs[vid].items() if k != "cancel"}
        _jobs[vid] = {"state": "running", "stage": stage, "progress": 0.0}
        snapshot = dict(_jobs[vid])
    threading.Thread(target=_guard, args=(vid, target, *args), daemon=True).start()
    return snapshot


def _guard(vid, target, *args):
    """統一處理工作結束：完成、取消、使用者錯誤、程式錯誤。"""
    try:
        target(vid, *args)
        _set(vid, state="done", stage="完成", progress=1.0)
    except Cancelled:
        print(f"[cancel] {vid}", flush=True)
        _set(vid, state="cancelled", stage="已取消", cancel=False)
    except UserError as e:
        print(f"[error] {vid} {e}", flush=True)
        _set(vid, state="error", error=str(e))
    except Exception as e:
        traceback.print_exc()
        _set(vid, state="error", error=f"發生未預期的錯誤：{str(e)[:300]}")


def _logger(vid):
    """把「[tag] 訊息」印成「[tag] <影片 id> 訊息」。"""
    return lambda m: print(m.replace("] ", f"] {vid} ", 1), flush=True)


# ---------- 轉錄 ----------

def start_transcribe(vid, prompt="", quality="fast", lang="auto", do_correct=False, do_translate=False):
    return _start(vid, "排隊中", _transcribe, prompt, quality, lang, do_correct, do_translate)


def _transcribe(vid, prompt, quality, lang, do_correct, do_translate):
    repo = MODELS.get(quality, MODELS["fast"])
    log = _logger(vid)
    with tempfile.TemporaryDirectory() as tmp:
        _set(vid, stage="下載音訊", progress=0.0)
        try:
            src, info = media.download_audio(
                vid, tmp, on_progress=_progress(vid), check_cancel=lambda: _check_cancel(vid),
                on_retry=lambda i: _set(vid, stage=f"下載音訊（第 {i} 次重試）", progress=0.0))
        except DownloadFailed as e:
            _try_update_ytdlp(vid, e)
        _check_cancel(vid)
        _set(vid, stage="音訊前處理", progress=0.0)
        wav = media.clean_audio(src, tmp)
        _check_cancel(vid)

        _set(vid, stage="等待其他影片轉錄完成", progress=0.0)
        while not _gpu.acquire(timeout=1):  # 排隊等 GPU 時也要能立刻取消
            _check_cancel(vid)
        try:
            _check_cancel(vid)
            try:
                if asr.is_qwen3_model(repo):
                    if lang == "auto":
                        _set(vid, stage="偵測語言")
                        det_path = asr.ensure_model(ALIGN_WHISPER_MODEL)
                        lang = asr.detect_language(wav, det_path)
                    _set(vid, language=lang)
                    _check_cancel(vid)
                    if asr.qwen3_supports(lang):
                        # whisperPrompt / raw.initial 記錄「ASR 實際收到的提示」：Qwen3 只收使用者手動術語
                        initial = prompts.build_qwen_context(prompt)
                        print(f"[qwen3] {vid} lang={lang} model={repo} align={ALIGN_WHISPER_MODEL} "
                              f"context={initial!r}", flush=True)
                        raw = asr.transcribe_qwen3_aligned(
                            wav, repo, ALIGN_WHISPER_MODEL, lang, info.get("duration") or 0,
                            _progress(vid), _stage(vid), log, context=initial,
                        )
                    else:
                        initial = prompts.build_prompt(info, prompt, lang)
                        repo = FALLBACK_ACCURATE_WHISPER
                        _set(vid, stage="載入模型" if asr.local_model_path(repo) else "首次下載模型（約 3 GB）")
                        model = asr.ensure_model(repo)
                        _set(vid, stage="轉錄中（高準確度）", progress=0.0)
                        raw = asr.transcribe(wav, model, initial, "", lang, info.get("duration") or 0,
                                             _progress(vid), _stage(vid, reset_progress=True), log)
                else:
                    _set(vid, stage="載入模型" if asr.local_model_path(repo) else "首次下載模型（約 1.5 GB）")
                    model = asr.ensure_model(repo)
                    if lang == "auto":
                        _set(vid, stage="偵測語言")
                        lang = asr.detect_language(wav, model)
                    _set(vid, language=lang)  # 讓前端提早知道第二步是「校正」還是「翻譯」
                    initial = prompts.build_prompt(info, prompt, lang)
                    carry = prompts.build_carry_prompt(info, prompt, lang)
                    print(f"[prompt] {vid} lang={lang} {initial}", flush=True)
                    _set(vid, stage="轉錄中" + ("（高準確度）" if quality == "accurate" else ""), progress=0.0)
                    raw = asr.transcribe(wav, model, initial, carry, lang, info.get("duration") or 0,
                                         _progress(vid), _stage(vid, reset_progress=True), log)
            finally:
                print(f"[mem] {vid} peak {asr.release_memory():.1f}GB", flush=True)
        finally:
            _gpu.release()

    # 原子寫入原始辨識輸出（含詞級時間戳與信心），之後調整過濾/音樂規則可直接重算，不必重轉
    raw_tmp = raw_path(vid).with_suffix(".tmp")
    raw_tmp.write_text(json.dumps({"lang": lang, "initial": initial, "segments": [
        {k: s[k] for k in RAW_KEYS if k in s} for s in raw]}, ensure_ascii=False, default=float), encoding="utf-8")
    raw_tmp.replace(raw_path(vid))
    segs = postprocess(raw, initial, lang, log)
    data = {
        "videoId": vid, "title": info.get("title", ""), "channel": info.get("channel", ""),
        "duration": info.get("duration") or 0, "model": repo, "quality": quality, "language": lang,
        "prompt": prompt, "whisperPrompt": initial, "context": prompts.build_context(info, prompt, lang),
        "segments": segs, "createdAt": int(time.time()),
    }
    save(vid, data)  # 先存原稿，校正/翻譯失敗也不會白轉
    print(f"[done] {vid} {data['title']} ({len(segs)} 句)", flush=True)
    _ai_steps(vid, data, do_correct, do_translate)


def _ai_friendly_error(e):
    """把 OpenAI API 錯誤轉成看得懂的說明（避免誤套 yt-dlp 的 YouTube 403 規則）。
    優先看 openai 套件的例外型別與 HTTP 狀態碼；不是 openai 例外時才用完整單字比對訊息。"""
    msg = str(e)
    low = msg.lower()
    code = getattr(e, "status_code", None)
    has = lambda *pats: any(re.search(p, low) for p in pats)
    if isinstance(e, openai.AuthenticationError) or code == 401 or has(r"\b401\b", r"invalid_api_key", r"incorrect api key"):
        return "OpenAI API key 無效，請檢查 server/.env"
    if isinstance(e, openai.RateLimitError) or code == 429 or has(r"\b429\b", r"rate limit", r"insufficient_quota"):
        return "OpenAI 額度不足或請求過於頻繁（429），請檢查帳單或稍後再試"
    if (isinstance(e, (openai.PermissionDeniedError, openai.NotFoundError)) or code in (403, 404)
            or has(r"\b403\b", r"model_not_found", r"does not exist")):
        return f"無法存取設定的 OpenAI 模型，請確認 server/.env 的模型名稱：{msg[:160]}"
    if isinstance(e, (openai.APITimeoutError, openai.APIConnectionError)) or has(r"timed out", r"\btimeout\b"):
        return "連線 OpenAI 逾時或連不上，請確認網路後再試"
    return msg[:300]


def _ai_steps(vid, data, do_correct, do_translate):
    """轉錄後的 AI 步驟：中文影片校正、外語影片翻譯成中文。"""
    lang = data.get("language", "zh")
    try:
        if lang == "zh" and do_correct and correct.available():
            save(vid, _correct(vid, data))
        if lang != "zh" and do_translate and translate.available():
            save(vid, _translate(vid, data))
    except Cancelled:
        raise
    except Exception as e:
        traceback.print_exc()
        step = "校正" if lang == "zh" else "翻譯"
        raise UserError(f"字幕已產生，但 AI {step}失敗：{_ai_friendly_error(e)}") from e


def _ensure_context(vid, data):
    if not data.get("context"):
        data["context"] = prompts.build_context(media.fetch_info(vid), data.get("prompt", ""), data.get("language", ""))


def _correct(vid, data):
    raw = data.get("rawSegments") or data["segments"]
    _ensure_context(vid, data)
    _set(vid, stage="AI 校正中", progress=0.0)
    fixed, usage = correct.correct_segments(raw, data["context"], _progress(vid))
    changed = sum(a["text"] != b["text"] for a, b in zip(raw, fixed))
    data.update(rawSegments=raw, segments=fixed, corrected={"model": correct.model(), "changed": changed, **usage})
    print(f"[correct] {vid} 改了 {changed}/{len(raw)} 句 tokens in={usage['input_tokens']} "
          f"out={usage['output_tokens']} failed_batches={usage['failed_batches']}", flush=True)
    return data


def _translate(vid, data):
    _ensure_context(vid, data)
    _set(vid, stage="AI 翻譯中", progress=0.0)
    cues, lines, usage = translate.translate_segments(data["segments"], data["context"], _progress(vid),
                                                      data.get("language", ""))
    data["translation"] = {"model": translate.model(), "cues": cues, "lines": lines, **usage}
    print(f"[translate] {vid} {len(data['segments'])} 行 → {len(cues)} 句 tokens in={usage['input_tokens']} "
          f"out={usage['output_tokens']} missing={usage['missing']} failed_batches={usage['failed_batches']}",
          flush=True)
    return data


# ---------- yt-dlp 自動更新 ----------

def _try_update_ytdlp(vid, err):
    """下載一直失敗時，多半是 YouTube 改版、yt-dlp 跟不上。更新到新版就重啟伺服器載入。"""
    _set(vid, stage="下載失敗，正在更新下載工具", progress=0.0)
    try:
        old, new = updater.update()
    except Exception as e:
        raise UserError(f"{err}（自動更新下載工具也失敗：{str(e)[:120]}）") from err
    print(f"[update] yt-dlp {old} → {new}", flush=True)
    if new == old:
        raise UserError(f"{err}（下載工具已是最新版，可能是 YouTube 暫時性的問題，稍後再試）") from err
    restart_when_idle()
    raise UserError(f"下載工具已自動從 {old} 更新到 {new}，伺服器正在重新啟動。約 15 秒後再按一次「產生字幕」") from err


_restarting = threading.Event()


def restart_when_idle(delay=8):
    """等所有工作結束後，原地重啟伺服器行程（os.execv，PID 不變，背景服務和 nohup 都適用）。
    多等幾秒，讓前端有時間讀到「正在重新啟動」的訊息。"""
    if _restarting.is_set():
        return
    _restarting.set()

    def run():
        while active():
            time.sleep(2)
        time.sleep(delay)
        print("[update] 重新啟動伺服器以載入新版 yt-dlp", flush=True)
        os.chdir(SERVER_DIR)
        os.execv(sys.executable, [sys.executable, "server.py"])

    threading.Thread(target=run, daemon=True).start()


# ---------- 只跑 AI / 重新整理 ----------

def start_ai(vid, kind):
    if not correct.available():
        raise UserError("還沒設定 OpenAI API key（server/.env）")
    if not subs_path(vid).exists():
        raise UserError("這部影片還沒有字幕")
    stage = "AI 校正中" if kind == "correct" else "AI 翻譯中"
    return _start(vid, stage, _ai_only, kind)


def _ai_only(vid, kind):
    data = load(vid)
    _set(vid, language=data.get("language", "zh"))
    try:
        save(vid, _correct(vid, data) if kind == "correct" else _translate(vid, data))
    except Cancelled:
        raise
    except Exception as e:
        traceback.print_exc()
        step = "校正" if kind == "correct" else "翻譯"
        raise UserError(f"AI {step}失敗：{_ai_friendly_error(e)}") from e


def start_reprocess(vid):
    """用存下來的 Whisper 原始結果重新產生字幕（套用最新的過濾規則），不必重轉、不用 GPU。"""
    if not raw_path(vid).exists():
        raise UserError("這部影片是舊版產生的，沒有保存原始辨識結果，只能重新轉錄")
    return _start(vid, "重新整理字幕", _reprocess)


def _reprocess(vid):
    data = load(vid) or {"videoId": vid}
    raw = json.loads(raw_path(vid).read_text(encoding="utf-8"))
    lang = raw.get("lang", data.get("language", "zh"))
    _set(vid, language=lang)
    log = _logger(vid)
    segs = postprocess(raw["segments"], raw.get("initial", ""), lang, log)
    had_correct, had_translate = bool(data.get("rawSegments")), bool(data.get("translation"))
    for k in ("rawSegments", "corrected", "translation"):
        data.pop(k, None)
    data.update(segments=segs, language=lang)
    save(vid, data)
    print(f"[reprocess] {vid} {len(segs)} 句", flush=True)
    # 原本有校正/翻譯的，重新整理後再跑一次（句子變了，舊的對不上）
    _ai_steps(vid, data, had_correct, had_translate)


# ---------- 給前端的語言名稱 ----------

def language_names():
    return languages.NAMES
