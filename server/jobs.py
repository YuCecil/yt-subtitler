"""工作管理：轉錄、AI 校正/翻譯、重新整理字幕、取消，以及字幕檔的讀寫。

字幕檔：cache/<id>.json（給前端顯示）；Whisper 原始結果：cache/<id>.raw.json（重算用）。
同一時間只有一部影片在用 GPU，其他的排隊。
"""
import json
import tempfile
import threading
import time
import traceback

import asr
import correct
import languages
import media
import prompts
import translate
from config import CACHE, MODELS
from errors import Cancelled, UserError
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
        items.append({
            "videoId": p.stem,
            "title": d.get("title", ""),
            "language": d.get("language", "zh"),
            "duration": d.get("duration") or (segs[-1]["end"] if segs else 0),
            "lines": len(segs),
            "corrected": bool(d.get("rawSegments")),
            "translated": bool(d.get("translation")),
            "updatedAt": d.get("updatedAt") or int(p.stat().st_mtime),
            "running": _jobs.get(p.stem, {}).get("state") == "running",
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
        _jobs.setdefault(vid, {}).update(kw)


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
            return dict(_jobs[vid])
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
        src, info = media.download_audio(
            vid, tmp, on_progress=_progress(vid), check_cancel=lambda: _check_cancel(vid),
            on_retry=lambda i: _set(vid, stage=f"下載音訊（第 {i} 次重試）", progress=0.0))
        _check_cancel(vid)
        _set(vid, stage="降噪處理", progress=0.0)
        wav = media.clean_audio(src, tmp)
        _check_cancel(vid)

        _set(vid, stage="等待其他影片轉錄完成", progress=0.0)
        with _gpu:
            _check_cancel(vid)
            try:
                _set(vid, stage="載入模型" if asr.local_model_path(repo) else "首次下載模型（約 1.5 GB）")
                model = asr.ensure_model(repo)
                if lang == "auto":
                    _set(vid, stage="偵測語言")
                    lang = asr.detect_language(wav, model)
                _set(vid, language=lang)  # 讓前端提早知道第二步是「校正」還是「翻譯」
                initial = prompts.build_prompt(info, prompt, lang)
                carry = prompts.build_carry_prompt(info, prompt, lang)
                print(f"[prompt] {vid} lang={lang} {initial}\n[carry] {carry}", flush=True)
                _set(vid, stage="轉錄中" + ("（高準確度）" if quality == "accurate" else ""), progress=0.0)
                raw = asr.transcribe(wav, model, initial, carry, lang, info.get("duration") or 0,
                                     _progress(vid), lambda st: _set(vid, stage=st, progress=0.0), log)
            finally:
                print(f"[mem] {vid} peak {asr.release_memory():.1f}GB", flush=True)

    # 存下 Whisper 原始輸出（含詞級時間戳與信心），之後調整過濾/音樂規則可直接重算，不必重轉
    raw_path(vid).write_text(json.dumps({"lang": lang, "initial": initial, "segments": [
        {k: s[k] for k in RAW_KEYS if k in s} for s in raw]}, ensure_ascii=False, default=float), encoding="utf-8")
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
        raise UserError(f"字幕已產生，但 AI {step}失敗：{media.friendly_error(e)}") from e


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
    save(vid, _correct(vid, data) if kind == "correct" else _translate(vid, data))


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
