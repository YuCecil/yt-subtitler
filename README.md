# YT Subtitler（字幕助手）

給沒有字幕、收音又不好的 YouTube 課程影片自動產生字幕，直接疊在 YouTube 播放器上，跟著播放速度與進度同步。

- 本機 Whisper（mlx-whisper，Apple Silicon）轉錄，影片不上傳
- 中文影片：OpenAI 依上下文校正同音錯字（拼音防護擋掉亂改）
- 外語影片：OpenAI 翻成自然的台灣繁體中文，可切換中文／原文／雙語
- 課堂中播放的音樂自動標成「♪ 音樂 ♪」，不顯示聽不清楚的歌詞亂碼
- 字幕可拖曳、調字級、調時間偏移、下載 SRT、刪除

## 架構

```
YouTube 頁面（Chrome 擴充 extension/）
   │  按「產生字幕」
   ▼
本機伺服器 127.0.0.1:8765（server/）
   yt-dlp 下載音訊 → ffmpeg 降噪 → mlx-whisper 轉錄
   → OpenAI 校正（中文）或翻譯（外語）→ cache/<videoId>.json
```

## 安裝

需要 macOS（Apple Silicon）、Homebrew、uv。

```sh
brew install ffmpeg deno
cd server
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r requirements.txt
cp .env.example .env   # 填入 OPENAI_API_KEY（不填也能用，只是沒有校正/翻譯）
```

Chrome：`chrome://extensions` → 開啟開發人員模式 → 載入未封裝項目 → 選 `extension/`。

## 使用

```sh
./start.sh
```

第一次轉錄會自動下載 Whisper 模型（turbo 約 1.5GB）。打開 YouTube 影片，點播放器右下角的「字」。

## 設定（server/.env）

| 變數 | 用途 | 預設 |
|---|---|---|
| `OPENAI_API_KEY` | 校正與翻譯 | — |
| `OPENAI_MODEL` | 中文校正模型 | `gpt-6-luna` |
| `OPENAI_REASONING` | 校正推理量 | `medium` |
| `OPENAI_TRANSLATE_MODEL` | 翻譯模型 | 同 `OPENAI_MODEL` |
| `OPENAI_TRANSLATE_REASONING` | 翻譯推理量 | `low` |
| `YTS_MODEL` | 快速模式的 Whisper 模型 | `mlx-community/whisper-large-v3-turbo` |

## 檔案

- `server/server.py`：下載、降噪、語言偵測、轉錄、補漏段、幻覺過濾、HTTP API
- `server/correct.py`：中文校正（只回傳修改行 + 拼音相似度防護）
- `server/translate.py`：合併成完整句後翻譯，再依字數切成短行分配時間
- `extension/content.js`、`content.css`：播放器上的字幕與面板
- `cache/`：轉好的字幕 `<id>.json` 與 Whisper 原始結果 `<id>.raw.json`（調整過濾規則時可重算，不必重轉；不進版控）
