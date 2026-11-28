"""asr.transcribe_qwen3_aligned 端對端流程，用假的 Qwen3 與 Whisper（不載入真模型、不碰網路）。

需要能匯入 mlx（Apple Metal）；沙盒無 GPU 時整個檔案自動跳過。"""
import types

import numpy as np
import pytest

try:
    import asr
    import soundfile as sf
except Exception as e:  # noqa: BLE001  沙盒沒有 Metal 時 mlx 匯入會失敗
    pytest.skip(f"無法匯入 asr/mlx：{e}", allow_module_level=True)

from errors import Cancelled

SR = 16000


def _w(start, end, text, lp=-0.2):
    return {"start": start, "end": end, "text": text, "avg_logprob": lp,
            "words": [{"word": text, "start": start, "end": end}]}


@pytest.fixture
def env(tmp_path, monkeypatch):
    wav = tmp_path / "t.wav"
    sf.write(wav, np.zeros(SR * 400, dtype="float32"), SR)
    state = {"calls": [], "closed": 0, "texts": []}

    class FakeQwen:
        @classmethod
        def from_pretrained(cls, path):
            return cls()

        def transcribe(self, samples, language=None, context=None):
            state["calls"].append({"n": len(samples), "language": language, "context": context})
            i = len(state["calls"]) - 1
            return types.SimpleNamespace(text=state["texts"][i] if i < len(state["texts"]) else "")

        def close(self):
            state["closed"] += 1

    monkeypatch.setattr(asr, "_Qwen3ASR", FakeQwen)
    monkeypatch.setattr(asr, "_QWEN3_LANG_MAP", {"zh": "Chinese"})
    monkeypatch.setattr(asr, "local_model_path", lambda repo: "/fake")
    monkeypatch.setattr(asr, "ensure_model", lambda repo: "/fake")
    state["wav"] = str(wav)
    state["mp"] = monkeypatch
    return state


def _run(env, whisper, on_progress=lambda p: None, **kw):
    env["mp"].setattr(asr, "run_whisper", lambda *a, **k: whisper)
    return asr.transcribe_qwen3_aligned(env["wav"], "q", "w", "zh", 400, on_progress, lambda s: None,
                                        log=lambda m: None, **kw)


def test_cross_chunk_sentences_are_never_dropped(env):
    # 第 1 段尾端只有少量錨點卻有很多句；第 2 段的開頭句以前會被整句吞掉
    whisper = [_w(0.0, 2.0, "第一句话在这里"), _w(185.0, 186.9, "尾巴"),
               _w(188.0, 191.0, "第二段开头很重要"), _w(192.0, 194.0, "中间内容")]
    env["texts"] = ["第一句話在這裡。" + "".join(f"尾巴第{i}句。" for i in range(6)),
                    "第二段開頭很重要。中間內容。", ""]
    out = _run(env, whisper)
    joined = "".join(s["text"] for s in out)
    assert "第二段開頭很重要" in joined and "中間內容" in joined
    assert all(f"尾巴第{i}句" in joined for i in range(6))
    for a, b in zip(out, out[1:]):
        assert b["start"] >= a["end"] - 1e-9


def test_chunks_are_cut_in_pauses_and_context_is_forwarded(env):
    # 每 0.5 秒一個詞，只有 195~198 秒有停頓：第一段應該切在停頓裡（約 196.5 秒）
    whisper = [_w(t / 2, t / 2 + 0.45, "字") for t in range(0, 800) if not 390 <= t < 396]
    env["texts"] = ["內容。"] * 3
    _run(env, whisper, context="梯度下降")
    first = env["calls"][0]["n"] / SR
    assert 195.0 <= first <= 198.0
    assert sum(c["n"] for c in env["calls"]) == SR * 400  # 全片都送進 Qwen、沒有漏段
    assert all(c["context"] == "梯度下降" and c["language"] == "Chinese" for c in env["calls"])


def test_empty_context_is_not_sent(env):
    env["texts"] = ["內容。"]
    _run(env, [_w(0.0, 1.0, "内容")])
    assert all(c["context"] is None for c in env["calls"])


def test_cancel_releases_qwen_model(env):
    env["texts"] = ["內容。"] * 3

    def prog(p):
        if p > 0.3:  # Whisper 階段跑完、進入 Qwen 聽寫後取消
            raise Cancelled()

    with pytest.raises(Cancelled):
        _run(env, [_w(0.0, 1.0, "内容")], on_progress=prog)
    assert env["closed"] == 1


def test_silent_chunk_keeps_whisper_segments_for_music_detection(env):
    whisper = [_w(10.0, 12.0, "开头"), _w(300.0, 304.0, "啦啦啦", lp=-0.7)]
    env["texts"] = ["開頭。", ""]  # 第 2 段 Qwen 沒聽到任何字
    out = _run(env, whisper)
    assert any(s["text"] == "啦啦啦" and s["avg_logprob"] == -0.7 for s in out)
