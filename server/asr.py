"""語音辨識：mlx-whisper 的載入、語言偵測、轉錄與補漏。所有碰 GPU 的程式都在這裡。"""
import sys
import types

import mlx.core as mx
import mlx_whisper
import mlx_whisper.transcribe  # noqa: F401  確保子模組載入，下面要替換它的 tqdm
from huggingface_hub import snapshot_download
from mlx_whisper.tokenizer import LANGUAGES

import align
from postprocess import is_hallucination, logprob

_tmod = sys.modules["mlx_whisper.transcribe"]

# MLX 預設會把用過的 GPU 記憶體留著當快取，長影片會累積到十幾 GB；限制快取並在每次轉完後釋放
mx.set_cache_limit(1 << 30)

SUPPORTED = set(LANGUAGES)  # Whisper 支援的語言代碼（約 100 種）

try:
    from qwen3_asr_mlx import LANGUAGE_MAP as _QWEN3_LANG_MAP
    from qwen3_asr_mlx import Qwen3ASR as _Qwen3ASR
except ImportError:
    _QWEN3_LANG_MAP = {}
    _Qwen3ASR = None


def is_qwen3_model(repo: str) -> bool:
    return "qwen3-asr" in (repo or "").lower()


def qwen3_supports(lang: str) -> bool:
    return _Qwen3ASR is not None and lang in _QWEN3_LANG_MAP


def local_model_path(repo):
    """已下載過就直接回傳本機路徑，避免每次都連網檢查（網路不穩時會整個失敗）。"""
    try:
        return snapshot_download(repo_id=repo, local_files_only=True)
    except Exception:
        return None


def ensure_model(repo):
    path = local_model_path(repo) or snapshot_download(repo_id=repo)
    _tmod.ModelHolder.get_model(path, mx.float16)  # 先載入，換模型時舊的會被替換
    return path


def release_memory():
    peak = mx.get_peak_memory() / 2**30
    mx.clear_cache()
    mx.reset_peak_memory()
    return peak


def _progress_tqdm(on_progress):
    """取代 mlx_whisper 內部的 tqdm，把轉錄進度回報出去（on_progress 可以丟 Cancelled 中止）。"""

    class _Bar:
        def __init__(self, total=None, **_):
            self.total, self.n = total or 1, 0

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def update(self, n=1):
            self.n += n
            on_progress(min(self.n / self.total, 1.0))

    return types.SimpleNamespace(tqdm=_Bar)


def detect_language(wav, model_path):
    """在影片 15%/45%/75% 處各取 30 秒投票（開頭常是片頭音樂，只看前 30 秒容易誤判）。"""
    from mlx_whisper.audio import N_FRAMES, log_mel_spectrogram, pad_or_trim
    model = _tmod.ModelHolder.get_model(model_path, mx.float16)
    mel = log_mel_spectrogram(wav, n_mels=model.dims.n_mels)
    total = {}
    for frac in (0.15, 0.45, 0.75):
        start = int(max(0, mel.shape[0] - N_FRAMES) * frac)
        seg = pad_or_trim(mel[start:start + N_FRAMES], N_FRAMES, axis=-2).astype(mx.float16)
        _, probs = model.detect_language(seg)
        for k, v in probs.items():
            total[k] = total.get(k, 0) + v
    lang = max(total, key=total.get)
    return "zh" if lang in ("zh", "yue") else lang  # 粵語課程也用中文流程（繁體、校正）


def run_whisper(wav, model, initial, carry="", lang="zh", on_progress=lambda p: None, **kw):
    _tmod.tqdm = _progress_tqdm(on_progress)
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


def transcribe(wav, model, initial, carry, lang, duration, on_progress, on_stage, log=print):
    """完整轉錄（主轉錄 + 補空白段），回傳過濾過單句幻覺的 Whisper 原始句子。"""
    raw = [s for s in run_whisper(wav, model, initial, carry, lang, on_progress)
           if not is_hallucination(s, initial, lang)]

    # 補漏：超過 5 秒沒字幕的區間，不帶提示重轉一次；真的安靜就不會有輸出。
    # 空白段多半是靜音或雜音，補進來的句子要有一定信心才採用
    gaps = find_gaps(raw, duration) if duration else []
    if gaps:
        on_stage(f"檢查 {len(gaps)} 個空白段")
        clips = ",".join(f"{a:.2f},{b:.2f}" for a, b in gaps)
        extra = run_whisper(wav, model, None, "", lang, on_progress, clip_timestamps=clips)
        added = [s for s in extra
                 if not is_hallucination(s, initial, lang) and logprob(s) > -0.8
                 and any(a - 1 <= s["start"] and s["end"] <= b + 1 for a, b in gaps)]
        log(f"[gaps] {len(gaps)} 段空白，補回 {len(added)} 句")
        raw = sorted(raw + added, key=lambda s: s["start"])
    return raw


def _slice_whisper_window(w_all: list[dict], off: float, end: float) -> list[dict]:
    """取出落在 [off, end] 區間內的 Whisper 句子並將時間歸零至相對於 off。"""
    local = []
    for s in w_all:
        if s["end"] <= off or s["start"] >= end:
            continue
        orig_words = s.get("words") or []
        words = []
        for w in orig_words:
            if w["end"] <= off or w["start"] >= end:
                continue
            words.append({
                "word": w["word"],
                "start": max(0.0, w["start"] - off),
                "end": min(end - off, w["end"] - off),
            })
        # 原段有 words 但全落在視窗外時跳過，避免下游誤將整句全文塞入邊界殘片
        if orig_words and not words:
            continue
        local.append({
            **s,
            "start": max(0.0, s["start"] - off),
            "end": min(end - off, s["end"] - off),
            "words": words,
        })
    return local


def transcribe_qwen3_aligned(
    wav,
    qwen_repo,
    align_whisper_repo,
    lang,
    duration,
    on_progress,
    on_stage,
    log=print,
    chunk_sec=180,
):
    """高準確度本機雙軌轉錄：Qwen3-ASR 聽寫文字 ＋ 輕量 Whisper 詞級時間軸對齊。"""
    import soundfile as sf

    if not qwen3_supports(lang):
        raise RuntimeError(f"Qwen3-ASR 不支援語言 {lang} 或未安裝 qwen3-asr-mlx")

    samples, sr = sf.read(wav, dtype="float32")
    if samples.ndim > 1:
        samples = samples.mean(axis=1)
    if len(samples) == 0 or not sr:
        return []

    chunk_samples = int(chunk_sec * sr)
    ranges = [(i, min(i + chunk_samples, len(samples))) for i in range(0, len(samples), chunk_samples)]
    n_chunks = len(ranges)
    lang_name = _QWEN3_LANG_MAP[lang]

    # 階段 1：Qwen3-ASR 逐段聽寫（不塞長 Context，實測 Clean CER 最低且零靜音幻覺）
    on_stage("載入高準確度模型" if local_model_path(qwen_repo) else "首次下載高準確度模型（約 3.5 GB）")
    qwen_path = local_model_path(qwen_repo) or snapshot_download(repo_id=qwen_repo)
    qwen_model = _Qwen3ASR.from_pretrained(qwen_path)
    chunk_texts: list[tuple[float, float, list[str]]] = []
    try:
        on_stage("高準確度聽寫中")
        for idx, (s0, s1) in enumerate(ranges):
            on_progress(0.70 * (idx / max(1, n_chunks)))
            off = s0 / float(sr)
            dur = (s1 - s0) / float(sr)
            res = qwen_model.transcribe(samples[s0:s1], language=lang_name)
            txt = (res.text if hasattr(res, "text") else str(res)).strip()
            sents = align.split_qwen_text(txt, lang)
            chunk_texts.append((off, dur, sents))
        on_progress(0.70)
    finally:
        qwen_model.close()
        mx.clear_cache()

    # 階段 2：輕量 Whisper 產出全片詞級時間軸
    on_stage("對齊詞級時間軸（載入對齊模型）" if not local_model_path(align_whisper_repo) else "對齊詞級時間軸")
    align_path = ensure_model(align_whisper_repo)
    w_all = run_whisper(
        wav,
        align_path,
        None,
        "",
        lang,
        on_progress=lambda p: on_progress(0.70 + 0.28 * p),
    )

    # 階段 3：逐段繁簡統一詞級錨點對齊
    on_stage("合併對齊字幕")
    merged: list[dict] = []
    for off, dur, sents in chunk_texts:
        local_w = _slice_whisper_window(w_all, off, off + dur)
        if not sents:
            # 靜音或純音樂段：保留 Whisper 低信心原始段供 postprocess.detect_music() 標記 ♪ 音樂 ♪
            for s in w_all:
                if off <= s["start"] < off + dur and not is_hallucination(s, "", lang):
                    if merged and s["start"] < merged[-1]["end"]:
                        continue
                    merged.append(dict(s))
            continue
        aligned = align.align_texts_to_whisper(sents, local_w, dur, offset=off, lang=lang)
        for s in aligned:
            if merged and s["start"] < merged[-1]["start"]:
                continue
            if merged and s["start"] < merged[-1]["end"]:
                prev = merged[-1]
                prev["end"] = round(max(prev["start"] + 0.1, s["start"]), 2)
                prev["words"] = align.make_words(prev["text"], prev["start"], prev["end"])
                if s["start"] < prev["end"]:
                    s["start"] = prev["end"]
                    s["end"] = round(max(s["start"] + 0.15, s["end"]), 2)
                    s["words"] = align.make_words(s["text"], s["start"], s["end"])
            merged.append(s)

    on_progress(1.0)
    log(f"[qwen3] {n_chunks} 段聽寫對齊完成，共 {len(merged)} 句")
    return merged
