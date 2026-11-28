"""下載失敗時自動更新 yt-dlp 的流程（不真的連網、不真的重啟）。"""
import pytest

try:
    import jobs
except Exception as e:  # noqa: BLE001  沙盒沒有 Metal 時 mlx 匯入會失敗
    pytest.skip(f"無法匯入 jobs/mlx：{e}", allow_module_level=True)

from errors import DownloadFailed, UserError


def test_new_version_triggers_restart(monkeypatch):
    calls = []
    monkeypatch.setattr(jobs.updater, "update", lambda: ("2026.8.19", "2026.10.20"))
    monkeypatch.setattr(jobs, "restart_when_idle", lambda: calls.append(1))
    with pytest.raises(UserError, match="2026.10.20"):
        jobs._try_update_ytdlp("abcdefghijk", DownloadFailed("下載失敗"))
    assert calls == [1]


def test_already_latest_explains(monkeypatch):
    monkeypatch.setattr(jobs.updater, "update", lambda: ("2026.8.19", "2026.8.19"))
    monkeypatch.setattr(jobs, "restart_when_idle", lambda: pytest.fail("不該重啟"))
    with pytest.raises(UserError, match="已是最新版"):
        jobs._try_update_ytdlp("abcdefghijk", DownloadFailed("下載失敗"))


def test_update_failure_keeps_original_error(monkeypatch):
    def boom():
        raise RuntimeError("沒有網路")
    monkeypatch.setattr(jobs.updater, "update", boom)
    with pytest.raises(UserError, match="下載失敗.*沒有網路"):
        jobs._try_update_ytdlp("abcdefghijk", DownloadFailed("下載失敗"))


def test_ai_only_failure_includes_step_name_and_friendly_openai_error(monkeypatch):
    monkeypatch.setattr(jobs, "load", lambda vid: {"videoId": vid, "language": "zh", "segments": [{"start": 0, "end": 1, "text": "hi"}]})
    monkeypatch.setattr(jobs, "_correct", lambda vid, data: (_ for _ in ()).throw(RuntimeError("HTTP Error 403 model_not_found")))
    with pytest.raises(UserError, match=r"AI 校正失敗.*無法存取設定的 OpenAI 模型"):
        jobs._ai_only("abcdefghijk", "correct")
