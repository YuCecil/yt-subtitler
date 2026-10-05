#!/bin/zsh
# 啟動 YT Subtitler 本機伺服器（第一次會下載約 1.6GB 的 Whisper 模型）
cd "$(dirname "$0")/server" && exec .venv/bin/python server.py
