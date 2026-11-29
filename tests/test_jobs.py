"""jobs.py 的取消與錯誤訊息（不載入模型、不連網）。需要能匯入 mlx；沙盒無 GPU 時自動跳過。"""
import threading
import time

import httpx2 as httpx
import openai
import pytest

try:
    import jobs
except Exception as e:  # noqa: BLE001
    pytest.skip(f"無法匯入 jobs/mlx：{e}", allow_module_level=True)

from errors import Cancelled

VID = "abcdefghijk"


@pytest.fixture(autouse=True)
def _clean_jobs():
    jobs._jobs.pop(VID, None)
    yield
    jobs._jobs.pop(VID, None)


def test_stage_text_stays_cancelling_after_cancel():
    jobs._jobs[VID] = {"state": "running", "stage": "高準確度聽寫中", "progress": 0.1}
    assert jobs.cancel(VID)
    jobs._set(VID, stage="對齊詞級時間軸", progress=0.5)  # 背景執行緒晚一步回報
    assert jobs.status(VID)["stage"] == "取消中" and jobs.status(VID)["progress"] == 0.5
    with pytest.raises(Cancelled):
        jobs._stage(VID)("合併對齊字幕")
    jobs._set(VID, state="cancelled", stage="已取消", cancel=False)  # _guard 結束時可以改
    assert jobs.status(VID)["stage"] == "已取消"


def test_cancel_while_waiting_for_gpu_returns_quickly(monkeypatch):
    monkeypatch.setattr(jobs.media, "download_audio", lambda *a, **k: ("src", {"duration": 10}))
    monkeypatch.setattr(jobs.media, "clean_audio", lambda src, tmp: "clean.wav")
    jobs._jobs[VID] = {"state": "running", "stage": "排隊中", "progress": 0.0}
    done = threading.Event()

    def run():
        jobs._guard(VID, jobs._transcribe, "", "fast", "auto", False, False)
        done.set()

    assert jobs._gpu.acquire(timeout=5)  # 模擬另一部影片正在用 GPU
    try:
        threading.Thread(target=run, daemon=True).start()
        for _ in range(100):
            if jobs.status(VID)["stage"] == "等待其他影片轉錄完成":
                break
            time.sleep(0.05)
        assert jobs.status(VID)["stage"] == "等待其他影片轉錄完成", "沒有進入排隊等 GPU 的階段，測試前提不成立"
        jobs.cancel(VID)
        assert done.wait(3), "排隊中按取消，應在幾秒內結束，而不是等 GPU 釋放"
        assert jobs.status(VID)["state"] == "cancelled"
    finally:
        jobs._gpu.release()


def _resp(code):
    return httpx.Response(code, request=httpx.Request("POST", "https://api.openai.com/v1/responses"))


@pytest.mark.parametrize("err,expect", [
    (openai.AuthenticationError("bad", response=_resp(401), body=None), "API key 無效"),
    (openai.RateLimitError("slow", response=_resp(429), body=None), "額度不足"),
    (openai.NotFoundError("nope", response=_resp(404), body=None), "無法存取設定的 OpenAI 模型"),
    (openai.APIConnectionError(request=httpx.Request("POST", "https://api.openai.com")), "連線 OpenAI"),
    (RuntimeError("HTTP Error 403 model_not_found"), "無法存取設定的 OpenAI 模型"),
])
def test_friendly_openai_errors(err, expect):
    assert expect in jobs._ai_friendly_error(err)


def test_friendly_error_does_not_match_digits_inside_other_numbers():
    msg = "batch 14013 parse error: unexpected connection_id field"
    assert jobs._ai_friendly_error(RuntimeError(msg)) == msg
