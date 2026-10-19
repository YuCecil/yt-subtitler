#!/bin/zsh
# 啟動 YT Subtitler 本機伺服器（第一次會下載約 1.6GB 的 Whisper 模型）
cd "$(dirname "$0")/server" || exit 1
# 距離上次檢查超過 3 天就更新 yt-dlp（YouTube 常改版，舊版會突然下載失敗）；沒網路不影響啟動
.venv/bin/python updater.py --if-stale
exec .venv/bin/python server.py
