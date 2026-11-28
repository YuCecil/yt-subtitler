# 字幕助手 YT Subtitler

幫**沒有字幕、收音又不好**的 YouTube 課程影片產生字幕，直接疊在 YouTube 播放器上，跟著播放速度、拖曳、全螢幕同步。

- **本機轉錄**：用 Mac 的 GPU 跑 MLX 語音模型（快速模式 `whisper-large-v3-turbo`；高準確度模式 `Qwen3-ASR-1.7B` ＋ `whisper-small` 詞級對齊），影片不會上傳到任何地方
- **中文影片**：OpenAI 依上下文校正同音錯字（例如「聖性代數 → 線性代數」），有拼音防護擋掉亂改，原稿隨時可以對照
- **外語影片**：自動偵測語言（約 100 種），翻成自然的台灣繁體中文；可切換中文／原文／雙語
- **聽不清楚的部分**：課堂播放的音樂標成「♪ 音樂 ♪」，雜音產生的亂碼自動過濾
- **字幕管理**：拖曳位置、調字級、調時間偏移、Option+S 開關、下載 SRT 或逐字稿、刪除

## 系統需求

- Apple Silicon（M1 以後）的 Mac
- Google Chrome
- [Homebrew](https://brew.sh)
- 選用：OpenAI API key（AI 校正與翻譯需要；不設定也能產生字幕）

## 安裝

```sh
git clone <這個 repo> ~/yt-subtitler   # 或直接把資料夾複製到 ~/yt-subtitler
cd ~/yt-subtitler
./install.sh
```

安裝程式會自動安裝 ffmpeg、deno、uv 與 Python 套件，詢問 API key，並可設定開機自動啟動伺服器。可以重複執行。

最後在 Chrome 載入擴充功能：

1. 網址列打開 `chrome://extensions`
2. 右上角開啟「開發人員模式」
3. 按「載入未封裝項目」，選 `~/yt-subtitler/extension`

## 使用

1. 打開 YouTube 影片，點播放器右下角的「**字**」
2. 按「**產生字幕**」。一小時的課大約 5 分鐘轉完（M4），關掉面板或切到別的分頁都會繼續
3. 轉好的字幕會存起來，下次打開同一部影片直接載入

點 Chrome 工具列上的擴充功能圖示，可以看到伺服器狀態、處理進度和所有轉好的影片。

**提高辨識率**：在「製作設定」填課程術語或人名（例如「梯度下降, Transformer, 李宏毅」），快速與高準確度模式的語音辨識都會參考。影片標題和說明只在 AI 校正／翻譯階段自動帶入（放進語音辨識反而會降低準確度）。

**按鈕說明**

| 按鈕 | 作用 | 耗時 |
|---|---|---|
| 重新整理 | 用保存的辨識結果套用最新的過濾規則（不重轉） | 幾秒 |
| 重新轉錄 | 重新下載並轉錄整部影片 | 跟第一次一樣 |
| 重新校正／重新翻譯 | 只重跑 AI 步驟 | 數十秒 |

## 管理伺服器

```sh
./ytsub status          # 狀態、進行中的工作
./ytsub start | stop | restart
./ytsub logs            # 即時日誌
./ytsub update          # 更新 yt-dlp（平常會自動更新，見下方）
./ytsub service on|off  # 開機自動啟動
./ytsub test            # 跑自動化測試
```

有影片正在轉錄時，`stop`、`restart`、`update` 與 `service on|off` 會拒絕執行，避免中斷；加 `--force` 可以強制。

## 設定（server/.env）

| 變數 | 用途 | 預設 |
|---|---|---|
| `OPENAI_API_KEY` | AI 校正與翻譯 | — |
| `OPENAI_MODEL` | 中文校正模型 | `gpt-6-luna` |
| `OPENAI_REASONING` | 校正推理量（low / medium / high） | `medium` |
| `OPENAI_TRANSLATE_MODEL` | 翻譯模型 | 同 `OPENAI_MODEL` |
| `OPENAI_TRANSLATE_REASONING` | 翻譯推理量 | `low` |
| `YTS_MODEL` | 快速模式 Whisper 模型 | `mlx-community/whisper-large-v3-turbo` |
| `YTS_ACCURATE_MODEL` | 高準確度模式模型（搭配 `whisper-small-mlx` 對齊時間軸） | `mlx-community/Qwen3-ASR-1.7B-bf16` |

改完 `./ytsub restart` 生效。費用參考（gpt-6-luna）：一小時的課校正約 NT$0.5、翻譯約 NT$0.5。

## 常見問題

| 狀況 | 處理 |
|---|---|
| 面板顯示「連不到本機伺服器」 | `./ytsub start`；常常忘記就 `./ytsub service on` |
| 移動過資料夾後擴充功能載入失敗 | 到 `chrome://extensions` 移除後重新「載入未封裝項目」，並重跑 `./install.sh` |
| 某段字幕怪怪的 | 先按「重新整理」；還是不對就記下時間點回報 |
| 轉錄時電腦很燙 | 正常，GPU 滿載；轉完就會降溫。一次只會轉一部，其他排隊 |
| 私人／會員限定／直播中的影片 | 無法下載，面板會顯示原因 |
| 突然所有影片都下載失敗 | YouTube 改版造成。伺服器每 3 天、以及下載失敗時會自動更新 yt-dlp 並重啟；也可以手動 `./ytsub update` |

## 架構

```
YouTube 頁面（extension/）
   │  按「產生字幕」
   ▼
本機伺服器 127.0.0.1:8765（server/）
   yt-dlp 下載音訊 → ffmpeg 輕量前處理 → 偵測語言 → MLX 轉錄（Whisper，或 whisper-small 時間軸＋在停頓處分段的 Qwen3-ASR 雙軌對齊）
   → 過濾幻覺／音樂／雜音碎片 → 切成字幕短句
   → OpenAI 校正（中文）或翻譯（外語）
   → cache/<id>.json（字幕）＋ cache/<id>.raw.json（原始辨識結果，重新整理用）
```

| 檔案 | 內容 |
|---|---|
| `server/server.py` | HTTP API（只接受擴充功能與本機的請求） |
| `server/jobs.py` | 工作排程、取消、字幕檔讀寫 |
| `server/config.py` / `errors.py` | 設定與共用例外 |
| `server/media.py` | 下載與輕量音訊前處理 |
| `server/asr.py` | Whisper / Qwen3-ASR 雙軌轉錄、語言偵測、補空白段 |
| `server/align.py` | Qwen3 文字斷句與詞級時間軸對齊（純邏輯，有測試） |
| `server/postprocess.py` | 幻覺過濾、音樂偵測、斷句（純邏輯，有測試） |
| `server/prompts.py` / `languages.py` | 提示詞與各語言斷句、幻覺設定 |
| `server/correct.py` / `translate.py` | AI 校正／翻譯 |
| `server/updater.py` | `yt-dlp` 自動更新 |
| `extension/background.js` | MV3 背景 API 代理 |
| `extension/content.js` | 播放器上的面板與字幕 |
| `extension/popup.*` / `manager.*` | 工具列彈出視窗與字幕管理頁 |
| `tests/` | 回歸測試（`./ytsub test`） |

## 注意

這個工具會用 yt-dlp 下載 YouTube 音訊，這不符合 YouTube 的服務條款。請只用在個人學習，不要散布轉出來的字幕或音訊。
