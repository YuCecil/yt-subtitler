"""下載失敗時自動更新 yt-dlp 的流程（不真的連網、不真的重啟）。"""
import pytest

import jobs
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
