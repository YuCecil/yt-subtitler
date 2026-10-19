"""語音辨識：mlx-whisper 的載入、語言偵測、轉錄與補漏。所有碰 GPU 的程式都在這裡。"""
import sys
import types

import mlx.core as mx
import mlx_whisper
import mlx_whisper.transcribe  # noqa: F401  確保子模組載入，下面要替換它的 tqdm 與 DecodingOptions
from huggingface_hub import snapshot_download
from mlx_whisper.decoding import DecodingOptions
from mlx_whisper.tokenizer import LANGUAGES

from postprocess import is_hallucination, logprob

_tmod = sys.modules["mlx_whisper.transcribe"]

# MLX 預設會把用過的 GPU 記憶體留著當快取，長影片會累積到十幾 GB；限制快取並在每次轉完後釋放
mx.set_cache_limit(1 << 30)

SUPPORTED = set(LANGUAGES)  # Whisper 支援的語言代碼（約 100 種）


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


def run_whisper(wav, model, initial, carry, lang, on_progress=lambda p: None, **kw):
    _tmod.tqdm = _progress_tqdm(on_progress)
    # mlx_whisper 在 condition_on_previous_text=False 時只有第一個 30 秒會用到 initial_prompt，
    # 這裡讓後續片段也帶上簡短術語提示
    _tmod.DecodingOptions = (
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
