"""YT Subtitler 本機伺服器：下載 YouTube 音訊 → 降噪 → mlx-whisper 轉錄 → 字幕 JSON/SRT。

API（只綁 127.0.0.1）：
  POST /jobs            {"videoId": "...", "prompt": "選填：課名/術語", "force": false}
  GET  /jobs/<videoId>  → {"state", "stage", "progress", "error"}
  GET  /subs/<videoId>  → {"segments": [{"start", "end", "text"}]}
  GET  /subs/<videoId>.srt
"""
import json
import os
import re
import subprocess
import sys
import tempfile
import threading
import traceback
import types
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import mlx.core as mx
import mlx_whisper
import mlx_whisper.transcribe  # noqa: F401  確保子模組載入，下面要替換它的 tqdm
from mlx_whisper.decoding import DecodingOptions
import yt_dlp
import correct
import translate
from huggingface_hub import snapshot_download
from opencc import OpenCC

# 讀取 .env（放 OPENAI_API_KEY 等設定，不進版控）
_env = Path(__file__).resolve().parent / ".env"
if _env.exists():
    for _ln in _env.read_text().splitlines():
        if "=" in _ln and not _ln.lstrip().startswith("#"):
            _k, _v = _ln.split("=", 1)
            os.environ.setdefault(_k.strip(), _v.strip().strip('"').strip("'"))

# yt-dlp 需要 deno 解 YouTube 的 JS；背景啟動時 PATH 可能不含 Homebrew
os.environ["PATH"] = "/opt/homebrew/bin:" + os.environ.get("PATH", "")

HOST, PORT = "127.0.0.1", 8765
MODELS = {
    "fast": os.environ.get("YTS_MODEL", "mlx-community/whisper-large-v3-turbo"),
    "accurate": "mlx-community/whisper-large-v3-mlx",  # 完整版，較準但慢 3~4 倍
}
PROMPT_MAX_CHARS = 150  # Whisper 提示上限約 223 tokens，中文約 1~2 token/字
CACHE = Path(__file__).resolve().parent.parent / "cache"
CACHE.mkdir(exist_ok=True)
FFMPEG = "/opt/homebrew/bin/ffmpeg"
BASE_PROMPT = {
    "zh": "以下是大學課程的繁體中文講解，會夾雜 English 專有名詞。",
    "other": "This is a university lecture.",
}
# 降噪：去低頻嗡嗡聲與高頻嘶聲、FFT 降噪、動態音量正規化（拉高小聲的講者）
AUDIO_FILTER = "highpass=f=80,lowpass=f=8000,afftdn=nf=-25,dynaudnorm=f=150:g=15"

# MLX 預設會把用過的 GPU 記憶體留著當快取，長影片會累積到十幾 GB；限制快取並在每次轉完後釋放
mx.set_cache_limit(1 << 30)  # 1GB

VIDEO_ID_RE = re.compile(r"^[A-Za-z0-9_-]{11}$")
s2t = OpenCC("s2twp")

jobs: dict[str, dict] = {}
jobs_lock = threading.Lock()
# 一次只轉一部，避免 GPU 記憶體打架
whisper_lock = threading.Lock()


def set_job(vid, **kw):
    with jobs_lock:
        jobs.setdefault(vid, {}).update(kw)


def subs_path(vid):
    return CACHE / f"{vid}.json"


def make_progress_tqdm(vid):
    """取代 mlx_whisper 內部的 tqdm，把轉錄進度回報給 job。"""

    class _Bar:
        def __init__(self, total=None, **_):
            self.total, self.n = total or 1, 0

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def update(self, n=1):
            self.n += n
            set_job(vid, progress=min(self.n / self.total, 1.0))

    return types.SimpleNamespace(tqdm=_Bar)


def build_prompt(info, user_prompt, lang="zh"):
    """組合提示詞：基本風格句 + 影片標題 + 使用者術語 + 章節/說明中的關鍵字。"""
    zh = lang == "zh"
    parts = [BASE_PROMPT["zh" if zh else "other"]]
    if info.get("title"):
        parts.append(f"課程：{info['title'].strip()}。" if zh else f" Course: {info['title'].strip()}.")
    if user_prompt and user_prompt.strip():
        parts.append(f"術語：{user_prompt.strip()}。" if zh else f" Terms: {user_prompt.strip()}.")
    head = "".join(parts)
    sep = "、" if zh else ", "
    max_chars = PROMPT_MAX_CHARS if zh else PROMPT_MAX_CHARS * 3  # 英文約 4 字元/token

    extra = [c.get("title", "") for c in info.get("chapters") or []]
    desc = info.get("description") or ""
    desc = re.sub(r"https?://\S+|\S+@\S+|#\S+", " ", desc)
    extra += [ln.strip() for ln in desc.splitlines() if len(ln.strip()) >= 2]
    tail = ""
    for e in extra:
        e = re.sub(r"\s+", " ", e)
        if e in head or e in tail:
            continue
        if len(head) + len(tail) + len(e) + len(sep) > max_chars:
            break
        tail += e + sep
    return (head + (" " if not zh and tail else "") + tail.rstrip(sep))[:max_chars]


def audio_duration(path):
    out = subprocess.run([FFMPEG.replace("ffmpeg", "ffprobe"), "-v", "error", "-show_entries", "format=duration",
                          "-of", "default=nw=1:nk=1", path], capture_output=True, text=True)
    try:
        return float(out.stdout.strip())
    except ValueError:
        return 0.0


def download_audio(vid, workdir, attempts=3):
    """下載音訊。直播錄影常遇到逾時或 403（下載網址過期），所以失敗或檔案不完整就整個重抓。"""
    def hook(d):
        if d.get("status") == "downloading":
            total = d.get("total_bytes") or d.get("total_bytes_estimate") or 0
            if total:
                set_job(vid, progress=d.get("downloaded_bytes", 0) / total)

    opts = {
        "format": "bestaudio/best",
        "outtmpl": str(Path(workdir) / "audio.%(ext)s"),
        "quiet": True,
        "noprogress": True,
        "progress_hooks": [hook],
        "ffmpeg_location": FFMPEG,
        "socket_timeout": 60,
        "retries": 10,
        "fragment_retries": 10,
        "overwrites": True,
    }
    last_err = None
    for i in range(1, attempts + 1):
        if i > 1:
            set_job(vid, stage=f"下載音訊（第 {i} 次重試）", progress=0.0)
            for f in Path(workdir).glob("audio.*"):
                f.unlink()
        try:
            # 每次都重新解析：403 多半是下載網址過期，重新解析會拿到新網址
            with yt_dlp.YoutubeDL(opts) as ydl:
                info = ydl.extract_info(f"https://www.youtube.com/watch?v={vid}", download=True)
                path = ydl.prepare_filename(info)
            expected, got = info.get("duration") or 0, audio_duration(path)
            # 下載中斷時檔案可能只有一部分，轉出來的字幕會只剩前段
            if expected and got < expected * 0.98:
                raise RuntimeError(f"音訊不完整：只有 {got / 60:.0f} 分鐘，影片有 {expected / 60:.0f} 分鐘")
            return path, info
        except Exception as e:
            last_err = e
            print(f"[download] {vid} 第 {i} 次失敗：{str(e)[:200]}", flush=True)
    raise RuntimeError(f"下載失敗（已重試 {attempts} 次）：{str(last_err)[:300]}")


def clean_audio(src, workdir):
    dst = str(Path(workdir) / "clean.wav")
    subprocess.run(
        [FFMPEG, "-y", "-loglevel", "error", "-i", src, "-af", AUDIO_FILTER,
         "-ac", "1", "-ar", "16000", dst],
        check=True,
    )
    return dst


FOREIGN_SCRIPT = re.compile(r"[\u3040-\u30ff\uac00-\ud7af\u1100-\u11ff]")  # 日文假名、韓文


def is_hallucination(seg, prompt="", lang="zh"):
    text = seg["text"].strip()
    if not text:
        return True
    # 中文/英文課程裡冒出日文假名或韓文，幾乎都是雜音或音樂造成的亂碼
    if lang not in ("ja", "ko") and FOREIGN_SCRIPT.search(text):
        return True
    # 每段都帶提示詞時，Whisper 偶爾會在靜音處把提示詞念出來
    if len(text) >= 6 and text in prompt:
        return True
    if seg.get("no_speech_prob", 0) > 0.6 and seg.get("avg_logprob", 0) < -1.0:
        return True
    if seg.get("avg_logprob", 0) < -1.2:  # 實測：課堂播放的影片雜音約 -3.2，正常講課約 -0.1 ~ -0.3
        return True
    if seg.get("compression_ratio", 0) > 2.6:
        return True
    if not re.search(r"\w", text):  # 只剩標點
        return True
    low = text.lower()
    # Whisper 在靜音/音樂時常見的幻覺句。強特徵：出現就整句丟（不論長短）
    strong = ("優優獨播劇場", "yoyo television", "獨播劇場", "series exclusive", "明鏡與點點", "amara",
              "中文字幕志願者", "請不吝點贊", "請不吝點讚", "subtitles by")
    if any(j in low for j in strong):
        return True
    # 弱特徵：正常講課也可能出現的詞，只在短句時才判定為幻覺
    weak = ("字幕", "訂閱", "點贊", "點讚", "感謝觀看", "謝謝觀看", "作曲", "編曲", "作詞",
            "thank you for watching", "thanks for watching", "please subscribe")
    limit = 12 if re.search(r"[\u4e00-\u9fff]", text) else 40  # 中文 12 字、英文 40 字元以內
    return any(j in low for j in weak) and len(text) < limit


def build_carry_prompt(info, user_prompt, lang="zh"):
    """之後每個 30 秒片段都帶的短提示：只放術語。長句子提示會讓 Whisper 提早結束片段而漏字。"""
    zh = lang == "zh"
    terms = [t for t in re.split(r"[，,、;；\s]+" if zh else r"[，,、;；]+", user_prompt or "") if t.strip()]
    title = re.sub(r"[【】\[\]（）()]", " ", info.get("title") or "").strip()
    text = ("、" if zh else ", ").join(t.strip() for t in terms + ([title] if title else []))
    return (text[:60] + "。" if zh else text[:180] + ".") if text else ""


def detect_language(wav, model_path):
    """在影片 15%/45%/75% 處各取 30 秒投票（開頭常是片頭音樂，只看前 30 秒容易誤判）。"""
    from mlx_whisper.audio import N_FRAMES, log_mel_spectrogram, pad_or_trim
    model = sys.modules["mlx_whisper.transcribe"].ModelHolder.get_model(model_path, mx.float16)
    mel = log_mel_spectrogram(wav, n_mels=model.dims.n_mels)
    total = {}
    for frac in (0.15, 0.45, 0.75):
        start = int(max(0, mel.shape[0] - N_FRAMES) * frac)
        seg = pad_or_trim(mel[start:start + N_FRAMES], N_FRAMES, axis=-2).astype(mx.float16)
        _, probs = model.detect_language(seg)
        for k, v in probs.items():
            total[k] = total.get(k, 0) + v
    lang = max(total, key=total.get)
    return "zh" if lang in ("zh", "yue") else lang


def _run_whisper(wav, model, initial, carry, lang="zh", **kw):
    tmod = sys.modules["mlx_whisper.transcribe"]
    # mlx_whisper 在 condition_on_previous_text=False 時只有第一個 30 秒會用到 initial_prompt，
    # 這裡讓後續片段也帶上簡短術語提示
    tmod.DecodingOptions = (
        (lambda **o: DecodingOptions(**{**o, "prompt": o.get("prompt") or carry})) if carry else DecodingOptions
    )
    return mlx_whisper.transcribe(
        wav,
        path_or_hf_repo=model,
        language=lang,
        initial_prompt=initial,
        condition_on_previous_text=False,  # 避免一句話無限重複
        word_timestamps=True,
        verbose=False,
        **kw,
    )["segments"]


def find_gaps(segs, duration, min_gap=5.0):
    edges = [0.0] + [x for s in segs for x in (s["start"], s["end"])] + [duration]
    return [(a, b) for a, b in zip(edges[::2], edges[1::2]) if b - a > min_gap]


RAW_KEYS = ("start", "end", "text", "words", "avg_logprob", "no_speech_prob", "compression_ratio")


def raw_path(vid):
    return CACHE / f"{vid}.raw.json"


def transcribe(vid, wav, initial, carry, model, duration, lang="zh"):
    tmod = sys.modules["mlx_whisper.transcribe"]
    tmod.tqdm = make_progress_tqdm(vid)
    raw = [s for s in _run_whisper(wav, model, initial, carry, lang) if not is_hallucination(s, initial, lang)]

    # 補漏：超過 5 秒沒字幕的區間，不帶提示重轉一次；真的安靜就不會有輸出
    gaps = find_gaps(raw, duration) if duration else []
    if gaps:
        set_job(vid, stage=f"檢查 {len(gaps)} 個空白段", progress=0.0)
        clips = ",".join(f"{a:.2f},{b:.2f}" for a, b in gaps)
        extra = _run_whisper(wav, model, None, "", lang, clip_timestamps=clips)
        added = [s for s in extra
                 if not is_hallucination(s, initial, lang) and s.get("avg_logprob", 0) > -0.8
                 and any(a - 1 <= s["start"] and s["end"] <= b + 1 for a, b in gaps)]
        print(f"[gaps] {vid} {len(gaps)} 段空白，補回 {len(added)} 句", flush=True)
        raw = sorted(raw + added, key=lambda s: s["start"])

    # 存下 Whisper 原始輸出（含詞級時間戳與信心），之後調整過濾/音樂規則可直接重算
    raw_path(vid).write_text(json.dumps({"lang": lang, "initial": initial, "segments": [
        {k: s[k] for k in RAW_KEYS if k in s} for s in raw]}, ensure_ascii=False, default=float), encoding="utf-8")
    return postprocess(vid, raw, initial, lang)


CJK_RE = re.compile(r"[\u3400-\u9fff]")


def _runs(items, pred, max_gap):
    """找出連續（彼此間隔 < max_gap 秒）都符合 pred 的區段，回傳 [(起, 迄)] 的索引範圍。"""
    runs, start = [], None
    for i, s in enumerate(items):
        ok = pred(s) and (start is None or s["start"] - items[i - 1]["end"] < max_gap)
        if ok and start is None:
            start = i
        elif not ok and start is not None:
            runs.append((start, i))
            start = None
            if pred(s):
                start = i
    if start is not None:
        runs.append((start, len(items)))
    return runs


def drop_derailed(raw, lang):
    """移除解碼失控的區段（課堂中播放影片、雜音、切換畫面時 Whisper 會吐出的碎片）：
    - 連續 3 句以上、每句只有 1~2 個字的碎片（「那 / 我 / 這邊 / 我 / 這邊」）
    - 中文影片裡連續 3 句以上的英文句子，且信心偏低或時間長度近乎 0"""
    if lang != "zh":
        return raw
    drop = set()
    tiny = lambda s: len(re.sub(r"[\W_]", "", s["text"])) <= 2
    for a, b in _runs(raw, tiny, 3.0):
        if b - a >= 3:
            drop.update(range(a, b))

    def foreign(s):
        t = s["text"].strip()
        n_cjk = len(CJK_RE.findall(t))
        very_low = s.get("avg_logprob", 0) < -0.6
        low = very_low or (s["end"] - s["start"]) < 0.15
        if n_cjk > 6 or (n_cjk > 2 and not very_low):  # 中文為主的句子不動
            return False
        return len(re.findall(r"[A-Za-z]+", t)) >= 2 and low
    for a, b in _runs(raw, foreign, 5.0):
        if b - a >= 3:
            drop.update(range(a, b))
    if drop:
        print(f"[derail] 移除 {len(drop)} 句解碼失控的碎片", flush=True)
    return [s for i, s in enumerate(raw) if i not in drop]


def postprocess(vid, raw, initial, lang):
    """Whisper 原始句子 → 字幕：音樂區段合併成「♪ 音樂 ♪」、切成短句、過濾幻覺。"""
    raw = drop_derailed(raw, lang)
    music = detect_music(raw)
    if any(music):
        print(f"[music] {vid} {sum(music)} 句判定為音樂", flush=True)

    segs = []
    for s, is_music in zip(raw, music):
        if is_music:
            # 連續的音樂段合併成一條「♪ 音樂 ♪」，取代聽不清楚的歌詞亂碼
            if segs and segs[-1].get("music") and s["start"] - segs[-1]["end"] < MUSIC_MERGE_GAP:
                segs[-1]["end"] = round(s["end"], 2)
            else:
                segs.append({"start": round(s["start"], 2), "end": round(s["end"], 2), "text": "♪ 音樂 ♪", "music": True})
            continue
        # 切句後再過濾一次：幻覺句可能黏在正常句子後面，整段太長時第一次沒被濾掉
        segs.extend(x for x in split_segment(s, lang) if not is_hallucination(x, initial, lang))
    return segs


# 音樂判定：Whisper 辨識歌曲時信心明顯偏低。實測（TAICA 直播課）：
#   講課 avg_logprob 中位數約 -0.17、單句最低約 -0.31；歌曲中位數約 -0.70。
# 用 60 秒視窗中位數判斷區段，避免講課中偶爾一句聽不清楚就被當成音樂。
MUSIC_WINDOW = 60.0
MUSIC_WINDOW_LOGPROB = -0.45
MUSIC_SEG_LOGPROB = -0.35
MUSIC_MERGE_GAP = 60.0
MUSIC_MIN_SPAN = 90.0  # 實測：誤判的講課片段都在 50 秒以內，真的歌曲是連續數分鐘


def detect_music(raw):
    mids = [(s["start"] + s["end"]) / 2 for s in raw]
    out = []
    for i, s in enumerate(raw):
        lp = s.get("avg_logprob")
        if lp is None or lp >= MUSIC_SEG_LOGPROB:
            out.append(False)
            continue
        near = sorted(r.get("avg_logprob", 0) for r, m in zip(raw, mids) if abs(m - mids[i]) <= MUSIC_WINDOW / 2)
        out.append(near[len(near) // 2] < MUSIC_WINDOW_LOGPROB)

    # 把相鄰的低信心句子連成區段，只有連續夠長才判定為音樂；
    # 區段內信心較高的零星句子（歌詞偶爾聽得清楚）也一併算進音樂
    # 判斷看「低信心句子實際加總的時長」，不看區段頭尾距離：
    # 兩段 30 秒的含糊講話中間隔著正常講課，頭尾距離會超過 90 秒，但不是音樂
    spans, cur = [], None
    for s, flag in zip(raw, out):
        if not flag:
            continue
        if cur and s["start"] - cur[1] < MUSIC_MERGE_GAP:
            cur[1] = s["end"]
            cur[2] += s["end"] - s["start"]
        else:
            cur = [s["start"], s["end"], s["end"] - s["start"]]
            spans.append(cur)
    spans = [sp for sp in spans if sp[2] >= MUSIC_MIN_SPAN]
    return [any(a <= m <= b for a, b, _ in spans) for m in mids]


PUNCT = "，。！？、；：,.!?;:"


def split_segment(seg, lang="zh"):
    """用詞級時間戳把長句切成適合字幕的短句（優先在空白/標點處斷）。"""
    zh = lang == "zh"
    soft, hard = (16, 28) if zh else (42, 84)
    conv = s2t.convert if zh else (lambda t: t)
    words = seg.get("words") or []
    if not words:
        return [{"start": round(seg["start"], 2), "end": round(seg["end"], 2),
                 "text": conv(seg["text"].strip())}]
    out, buf, start = [], "", None

    def flush(end):
        nonlocal buf, start
        text = conv(buf.strip())
        if text:
            out.append({"start": round(start, 2), "end": round(end, 2), "text": text})
        buf, start = "", None

    for i, w in enumerate(words):
        if start is None:
            start = w["start"]
        buf += w["word"]
        nxt = words[i + 1]["word"] if i + 1 < len(words) else ""
        n = len(buf.strip())
        at_break = buf.rstrip()[-1:] in PUNCT or nxt.startswith(" ")
        # 英文只在單字邊界斷，避免把單字切開
        if (n >= hard and (zh or at_break or not nxt)) or (n >= soft and at_break):
            flush(w["end"])
    if buf.strip():
        flush(words[-1]["end"])
    return out


def local_model_path(repo):
    """已下載過就直接回傳本機路徑，避免每次都連網檢查（網路不穩時會整個失敗）。"""
    try:
        return snapshot_download(repo_id=repo, local_files_only=True)
    except Exception:
        return None


def build_context(info, prompt):
    desc = re.sub(r"https?://\S+", " ", info.get("description") or "")
    chapters = "、".join(c.get("title", "") for c in info.get("chapters") or [])
    parts = [f"標題：{info.get('title', '')}"]
    if prompt:
        parts.append(f"使用者提供的術語：{prompt}")
    if chapters:
        parts.append(f"章節：{chapters[:500]}")
    if desc.strip():
        parts.append(f"影片說明：{desc.strip()[:800]}")
    return "\n".join(parts)


def fetch_info(vid):
    with yt_dlp.YoutubeDL({"quiet": True, "skip_download": True}) as ydl:
        return ydl.extract_info(f"https://www.youtube.com/watch?v={vid}", download=False)


def apply_correction(vid, data):
    """對 data 跑 OpenAI 校正，原稿存在 rawSegments。"""
    raw = data.get("rawSegments") or data["segments"]
    if not data.get("context"):
        data["context"] = build_context(fetch_info(vid), data.get("prompt", ""))
    set_job(vid, state="running", stage="AI 校正中", progress=0.0)
    fixed, usage = correct.correct_segments(raw, data["context"], lambda p: set_job(vid, progress=p))
    changed = sum(a["text"] != b["text"] for a, b in zip(raw, fixed))
    data.update(rawSegments=raw, segments=fixed, corrected={"model": correct.model(), "changed": changed, **usage})
    print(f"[correct] {vid} 改了 {changed}/{len(raw)} 句 tokens in={usage['input_tokens']} "
          f"out={usage['output_tokens']} failed_batches={usage['failed_batches']}", flush=True)
    return data


def apply_translation(vid, data):
    """非中文影片：翻成中文，結果存在 data["translation"]。"""
    if not data.get("context"):
        data["context"] = build_context(fetch_info(vid), data.get("prompt", ""))
    set_job(vid, state="running", stage="AI 翻譯中", progress=0.0)
    cues, lines, usage = translate.translate_segments(data["segments"], data["context"],
                                                      lambda p: set_job(vid, progress=p))
    data["translation"] = {"model": translate.model(), "cues": cues, "lines": lines, **usage}
    print(f"[translate] {vid} {len(data['segments'])} 行 → {len(cues)} 句 tokens in={usage['input_tokens']} "
          f"out={usage['output_tokens']} missing={usage['missing']} failed_batches={usage['failed_batches']}",
          flush=True)
    return data


def run_post_job(vid, kind):
    try:
        data = json.loads(subs_path(vid).read_text(encoding="utf-8"))
        set_job(vid, language=data.get("language", "zh"))
        data = apply_correction(vid, data) if kind == "correct" else apply_translation(vid, data)
        subs_path(vid).write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
        set_job(vid, state="done", stage="完成", progress=1.0)
    except Exception as e:
        traceback.print_exc()
        set_job(vid, state="error", error=str(e)[:500])


def run_job(vid, prompt, quality, do_correct=False, lang="auto", do_translate=False):
    model = MODELS.get(quality, MODELS["fast"])
    try:
        with tempfile.TemporaryDirectory() as tmp:
            set_job(vid, state="running", stage="下載音訊", progress=0.0)
            src, info = download_audio(vid, tmp)
            title = info.get("title", "")
            set_job(vid, stage="降噪處理", progress=0.0)
            wav = clean_audio(src, tmp)
            set_job(vid, stage="等待轉錄", progress=0.0)
            with whisper_lock:
                local = local_model_path(model)
                set_job(vid, stage="載入模型" if local else "首次下載模型（約 3GB）", progress=0.0)
                model = local or snapshot_download(repo_id=model)
                # 先載入模型，讓進度顯示正確；換模型時舊的會被替換掉
                sys.modules["mlx_whisper.transcribe"].ModelHolder.get_model(model, mx.float16)
                if lang == "auto":
                    set_job(vid, stage="偵測語言", progress=0.0)
                    lang = detect_language(wav, model)
                set_job(vid, language=lang)  # 讓前端提早知道第二步是「校正」還是「翻譯」
                initial = build_prompt(info, prompt, lang)
                carry = build_carry_prompt(info, prompt, lang)
                print(f"[prompt] {vid} lang={lang} {initial}\n[carry] {carry}", flush=True)
                set_job(vid, stage="轉錄中" + ("（高準確度）" if quality == "accurate" else ""), progress=0.0)
                try:
                    segs = transcribe(vid, wav, initial, carry, model, info.get("duration") or 0, lang)
                finally:
                    print(f"[mem] peak {mx.get_peak_memory() / 2**30:.1f}GB", flush=True)
                    mx.clear_cache()
                    mx.reset_peak_memory()
        data = {"videoId": vid, "title": title, "model": MODELS[quality], "quality": quality, "language": lang,
                "prompt": prompt, "whisperPrompt": initial, "context": build_context(info, prompt),
                "segments": segs}
        # 先存原稿，校正失敗也不會白轉
        subs_path(vid).write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
        # 校正 prompt 與拼音防護是針對中文設計的；外語影片改走翻譯
        steps = []
        if lang == "zh" and do_correct and correct.available():
            steps.append(("校正", apply_correction))
        if lang != "zh" and do_translate and translate.available():
            steps.append(("翻譯", apply_translation))
        for name, fn in steps:
            try:
                data = fn(vid, data)
                subs_path(vid).write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
            except Exception as e:
                traceback.print_exc()
                set_job(vid, state="error", error=f"轉錄完成，但 AI {name}失敗：" + str(e)[:300])
                return
        set_job(vid, state="done", stage="完成", progress=1.0)
        print(f"[done] {vid} {title} ({len(segs)} 句)", flush=True)
    except Exception as e:
        traceback.print_exc()
        set_job(vid, state="error", error=str(e)[:500])


def fmt_srt_time(t):
    ms = int(round(t * 1000))
    h, ms = divmod(ms, 3600000)
    m, ms = divmod(ms, 60000)
    s, ms = divmod(ms, 1000)
    return f"{h:02}:{m:02}:{s:02},{ms:03}"


def to_srt(segs):
    return "\n".join(
        f"{i}\n{fmt_srt_time(s['start'])} --> {fmt_srt_time(s['end'])}\n{s['text']}\n"
        for i, s in enumerate(segs, 1)
    )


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

    def do_OPTIONS(self):
        self.send_response(204)
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, DELETE, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.end_headers()

    def do_GET(self):
        parts = self.path.strip("/").split("/")
        if parts == ["health"]:
            return self._send(200, {"ok": True, "models": MODELS,
                                    "openai": correct.available(), "openaiModel": correct.model()})
        if len(parts) == 2 and parts[0] == "jobs":
            vid = parts[1]
            if vid in jobs:
                return self._send(200, jobs[vid])
            if subs_path(vid).exists():
                return self._send(200, {"state": "done", "stage": "完成", "progress": 1.0})
            return self._send(200, {"state": "none"})
        if len(parts) == 2 and parts[0] == "subs":
            vid, srt = parts[1], False
            if vid.endswith(".srt"):
                vid, srt = vid[:-4], True
            p = subs_path(vid)
            if not VIDEO_ID_RE.match(vid) or not p.exists():
                return self._send(404, {"error": "not found"})
            data = json.loads(p.read_text(encoding="utf-8"))
            if srt:
                return self._send(200, to_srt(data["segments"]), "text/plain; charset=utf-8")
            return self._send(200, data)
        self._send(404, {"error": "not found"})

    def do_POST(self):
        path = self.path.rstrip("/")
        if path not in ("/jobs", "/correct", "/translate"):
            return self._send(404, {"error": "not found"})
        length = int(self.headers.get("Content-Length", 0))
        body = json.loads(self.rfile.read(length) or b"{}")
        vid = body.get("videoId", "")
        if not VIDEO_ID_RE.match(vid):
            return self._send(400, {"error": "bad videoId"})
        if path in ("/correct", "/translate"):
            kind = path[1:]
            if not correct.available():
                return self._send(400, {"error": "沒有設定 OPENAI_API_KEY（server/.env）"})
            with jobs_lock:
                if jobs.get(vid, {}).get("state") == "running":
                    return self._send(200, jobs[vid])
                if not subs_path(vid).exists():
                    return self._send(404, {"error": "這部影片還沒轉錄"})
                jobs[vid] = {"state": "running", "stage": "AI 校正中" if kind == "correct" else "AI 翻譯中",
                             "progress": 0.0}
            threading.Thread(target=run_post_job, args=(vid, kind), daemon=True).start()
            return self._send(202, jobs[vid])
        with jobs_lock:
            if jobs.get(vid, {}).get("state") == "running":
                return self._send(200, jobs[vid])
            if subs_path(vid).exists() and not body.get("force"):
                return self._send(200, {"state": "done", "stage": "完成", "progress": 1.0})
            jobs[vid] = {"state": "running", "stage": "排隊中", "progress": 0.0}
        quality = "accurate" if body.get("quality") == "accurate" else "fast"
        lang = body.get("language") if body.get("language") in ("zh", "en") else "auto"
        threading.Thread(target=run_job, args=(vid, body.get("prompt", ""), quality, bool(body.get("correct")),
                                               lang, bool(body.get("translate"))), daemon=True).start()
        self._send(202, jobs[vid])

    def do_DELETE(self):
        parts = self.path.strip("/").split("/")
        if len(parts) != 2 or parts[0] != "subs" or not VIDEO_ID_RE.match(parts[1]):
            return self._send(404, {"error": "not found"})
        vid = parts[1]
        with jobs_lock:
            if jobs.get(vid, {}).get("state") == "running":
                return self._send(409, {"error": "這部影片正在處理中，完成後才能刪除"})
            jobs.pop(vid, None)
        subs_path(vid).unlink(missing_ok=True)
        raw_path(vid).unlink(missing_ok=True)
        print(f"[delete] {vid}", flush=True)
        self._send(200, {"state": "none"})

    def log_message(self, fmt, *args):
        pass


if __name__ == "__main__":
    print(f"YT Subtitler server on http://{HOST}:{PORT}  models={MODELS}", flush=True)
    ThreadingHTTPServer((HOST, PORT), Handler).serve_forever()
