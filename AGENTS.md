# AGENTS.md — YT Subtitler 開發與協作指南

本文件提供給所有參與本專案的 AI Agent 與開發者，說明系統架構、模型設計決策、開發測試指令與關鍵禁區。

---

## 1. 專案定位與運作架構

**YT Subtitler（字幕助手）** 是專為 **Apple Silicon Mac（M1 以上）** 設計的本機 YouTube 字幕工具：透過本機 MLX GPU 進行語音辨識，並由 Chrome 擴充功能直接將字幕疊加在 YouTube 播放器上。

### 核心資料流

```text
Chrome 擴充功能 (extension/)
   │  HTTP JSON (http://127.0.0.1:8765)
   ▼
本機 HTTP 伺服器 (server/server.py → server/jobs.py)
   ├─ 1. 下載與前處理 (server/media.py)
   │     yt-dlp 下載音訊 → ffmpeg 輕量濾波 (highpass=f=80,dynaudnorm → 16kHz mono WAV)
   ├─ 2. 語音辨識 (server/asr.py，由 _gpu 鎖保護，一次僅執行一部影片)
   │     ├─ fast 模式：mlx-community/whisper-large-v3-turbo
   │     └─ accurate 模式（雙軌）：
   │          軌 1：Qwen3-ASR-1.7B-bf16（3 分鐘分段聽寫，完成即釋放記憶體）
   │          軌 2：whisper-small-mlx（詞級時間軸）
   │          對齊：server/align.py（Unicode 詞級錨點對齊 + 長靜音保護 + 單調去重疊）
   │          （不支援語種或未安裝 qwen3-asr-mlx 時自動降級 whisper-large-v3-mlx）
   ├─ 3. 後處理 (server/postprocess.py)
   │     單句幻覺過濾 → 音樂偵測（♪ 音樂 ♪）→ 解碼失控碎片移除 → s2tw 繁簡字型轉換 → 短句切分
   ├─ 4. 選用 AI 校正 / 翻譯 (server/correct.py, server/translate.py)
   │     ├─ 中文：OpenAI 依上下文修正同音字與課程術語（含拼音相似度＋已知術語防護）
   │     └─ 外語：OpenAI 翻譯成台灣繁體中文
   └─ 5. 原子寫入快取 (cache/)
         cache/<videoId>.json      前端顯示用字幕（含 rawSegments 原稿備份）
         cache/<videoId>.raw.json  原始辨識輸出（供「重新整理」不重跑 GPU 直接重算）
```

---

## 2. 目錄與核心檔案說明

| 路徑 | 職責 | 備註 |
|---|---|---|
| `server/server.py` | HTTP API（`127.0.0.1:8765`） | 僅處理路由與 JSON/SRT 回應，無商業邏輯 |
| `server/jobs.py` | 工作排程、狀態追蹤、取消、快取讀寫 | 所有寫入均為 `.tmp -> replace` 原子操作 |
| `server/config.py` | 路徑、`.env` 載入、模型 ID、音訊濾鏡常數 | 集中管理設定 |
| `server/media.py` | `yt-dlp` 下載（含重試與完整性檢查）與 `ffmpeg` 轉檔 | 自動拒絕直播／超長影片 |
| `server/asr.py` | MLX 模型載入、語言偵測、Whisper 與 Qwen3 雙軌轉錄 | **唯一直接操作 GPU/MLX 的模組** |
| `server/align.py` | Qwen3 文字斷句與 Whisper 詞級時間軸對齊 | **純邏輯、不碰 GPU**，便於單元測試 |
| `server/postprocess.py` | 幻覺過濾、解碼失控碎片清除、音樂偵測、斷句 | **純邏輯、不碰 GPU** |
| `server/prompts.py` | Whisper 極簡提示詞與 OpenAI 課程背景組合 | **純邏輯** |
| `server/languages.py` | 多語種斷句長度、允許文字範圍、常見幻覺清單 | 預設支援 ~100 種語言 |
| `server/correct.py` | OpenAI 中文校對與 `merge_fix` 防護邏輯 | 含 `extract_known_terms()` 術語放行 |
| `server/translate.py` | OpenAI 外語翻譯（先合併語意句再翻譯切回） | 支援雙語顯示 |
| `server/updater.py` | `yt-dlp` 自動檢查更新與版本比對 | 需連網 |
| `extension/` | Chrome MV3 擴充功能 | `content.js`（播放器字幕與面板）、`popup.*`、`manager.*`、`background.js` |
| `tests/` | `pytest` 回歸測試套件（60 項測試） | 變更邏輯必須補測試並全數通過 |
| `ytsub` | 伺服器管理 CLI | `start / stop / restart / status / logs / update / service / test` |
| `install.sh` | Apple Silicon Mac 一鍵安裝腳本 | 檢查 `arm64`、安裝 `ffmpeg/deno/uv` 與 `.venv` |

---

## 3. 經實測驗證的關鍵設計原則（切勿走回頭路）

以下規則均透過多部台灣中英夾雜課程（涵蓋不同講者、收音條件與靜音空檔）量化評測驗證，修改前務必遵守：

1. **禁止加回 `carry` prompt 注入**（`server/prompts.py`, `server/asr.py`）
   - 在 `condition_on_previous_text=False` 下強行於每個 30 秒視窗注入標題／術語會干擾解碼器，實測會讓 CER 惡化且推論變慢約 21%。`build_carry_prompt()` 保留函式簽名但固定回傳 `""`。
2. **禁止將影片長說明／章節塞入 ASR 提示詞或 Context**
   - 無論 Whisper 或 Qwen3-ASR，塞入冗長標題與說明文字都會降低辨識率。ASR 階段保持乾淨（Whisper 僅保留簡短風格句與手動術語；Qwen3-ASR 不塞長 Context），將完整的影片標題、章節、說明留給 `correct.py` 校正階段使用。
3. **禁止使用 `afftdn` / `lowpass` 過度降噪**（`server/config.py`）
   - `afftdn` 會削掉氣音、清輔音與英文詞尾（實測導致漏字）。維持輕量 `AUDIO_FILTER = "highpass=f=80,dynaudnorm"`。
4. **中文簡轉繁使用 `OpenCC("s2tw")`，不可改回 `s2twp`**（`server/postprocess.py`, `server/align.py`）
   - `s2twp` 的詞彙替換會將大量課程術語誤轉（例如「圖像」→「影象」）。
5. **Whisper 保持 `condition_on_previous_text=False`**
   - 開啟會導致靜音區重複鬼打牆且整體 CER 上升。
6. **多語種對齊與 `words` 時間戳一致性**（`server/align.py`, `server/asr.py`）
   - `norm_chars()` 必須保留所有 Unicode 文數字元（`[\W_]+` 過濾），且僅在 `lang == "zh"` 時做簡轉繁，確保韓文、日文假名、泰文與歐洲語言正常對齊。
   - 下游 `postprocess.split_segment()` 直接讀取 `seg["words"]` 時間戳；凡調整 `seg["start"]` / `seg["end"]`（包含跨 180 秒 chunk 邊界防重疊修正）都**必須同步重算 `words`**。
   - `_slice_whisper_window()` 若遇到原 `words` 非空但切片後全部落在視窗外的段落，必須跳過，不可留下 `words=[]` 導致整句全文被塞入邊界殘片。
7. **`correct.py` 術語放行不可放寬停用詞或跨行搬字**
   - `extract_known_terms()` 對 2 字母詞僅收錄全大寫縮寫（如 `AI`, `ML`），並展開含連字號術語（如 `Fine-tuning`, `GPT-4o`），確保不誤放 `in/of/to/is` 等普通詞彙，也不放行跨行搬字（如 `ind → individual`）。
8. **GPU 記憶體與取消安全**
   - Qwen3-ASR 執行階段必須在 `try...finally` 內呼叫 `qwen_model.close()` 與 `mx.clear_cache()`，避免 3.5GB+ 權重殘留；所有長步驟須透過 `on_progress` 與 `_check_cancel` 支援隨時中斷。

---

## 4. 常用指令與測試規範

### 伺服器管理
```sh
./ytsub status           # 查看伺服器、模型與進行中的工作
./ytsub start            # 啟動伺服器 (127.0.0.1:8765)
./ytsub stop             # 停止（有進行中工作會拒絕，加 --force 強制）
./ytsub restart          # 修改 server/ 後重啟生效
./ytsub logs             # 追蹤 server.log
./ytsub update           # 更新 yt-dlp
./ytsub service on|off   # 開關 macOS LaunchAgent 開機自啟
```

### 執行測試
```sh
# 完整回歸測試（需要可存取 Apple Metal GPU 的環境，因 test_updater.py 會 import mlx.core）
./ytsub test

# 在無 GPU / 沙盒環境僅跑純邏輯測試（align / postprocess / correct / prompts / translate）
server/.venv/bin/python -m pytest tests --ignore=tests/test_updater.py -q
```

### 擴充功能開發
- 修改 `extension/` 後，至 `chrome://extensions` 點擊「重新載入」，並重新整理 YouTube 分頁。
- 修改 `server/` 後，執行 `./ytsub restart` 使新程式碼生效。

---

## 5. HTTP API 契約（`127.0.0.1:8765`）

變更以下欄位時務必同步檢查 `extension/content.js`、`popup.js`、`manager.js`：

| 方法與路徑 | 用途 |
|---|---|
| `GET /health` | 回傳 `{ok, version, models, openai, openaiModel, translateModel, busy}` |
| `GET /library` | 回傳 `{items: [...]}`（已轉錄影片清單與統計） |
| `POST /jobs` | 建立轉錄工作 `{videoId, prompt?, quality?, language?, correct?, translate?, force?}` |
| `GET /jobs/<id>` | 查詢進度 `{state, stage, progress, language?, error?}` |
| `POST /jobs/<id>/cancel` | 取消工作 |
| `POST /correct` | 對既有字幕執行中文 AI 校正 `{videoId}` |
| `POST /translate` | 對外語字幕執行 AI 翻譯 `{videoId}` |
| `POST /reprocess` | 由 `cache/<id>.raw.json` 重新套用後處理規則 `{videoId}` |
| `GET /subs/<id>` / `.srt` | 取得字幕 JSON（附 `hasRaw`）或下載 SRT |
| `DELETE /subs/<id>` | 刪除字幕與 `.raw.json`（執行中回傳 409） |

---

## 6. 環境變數與安全規範

- **設定檔**：`server/.env`（範本見 `server/.env.example`）
  - `OPENAI_API_KEY`：OpenAI 校正／翻譯金鑰（**嚴禁寫入程式碼或提交進 Git**）
  - `OPENAI_MODEL`（預設 `gpt-6-luna`）、`OPENAI_REASONING`（預設 `medium`）
  - `OPENAI_TRANSLATE_MODEL`、`OPENAI_TRANSLATE_REASONING`（預設 `low`）
  - `YTS_MODEL`（`fast` 預設 `mlx-community/whisper-large-v3-turbo`）
  - `YTS_ACCURATE_MODEL`（`accurate` 預設 `mlx-community/Qwen3-ASR-1.7B-bf16`）
- **不可提交進版控的檔案**（已列於 `.gitignore`）：`server/.env`、`server/.venv/`、`cache/`、`server.log`、`.agents/`、`youtube_screenshot.png`、`.DS_Store`。
- 禁止在程式碼、註解、腳本或測試中硬編碼個人本機絕對路徑（例如 `/Users/<name>/...`）。
