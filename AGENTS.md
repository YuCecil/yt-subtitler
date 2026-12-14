# AGENTS.md — YT Subtitler 開發與協作指南

本文件專為**任何新接手的 AI Agent（不限模型）與人類開發者**撰寫。開始修改程式碼前，請先完整閱讀第 3、4、5 節的紅線與實作契約，避免踩進已驗證的陷阱。

---

## 1. 專案定位與運作架構

**YT Subtitler（字幕助手）** 是專為 **Apple Silicon Mac（M1 以上）** 設計的本機 YouTube 字幕工具：透過本機 MLX GPU 進行語音辨識，並由 Chrome 擴充功能直接將字幕疊加在 YouTube 播放器上。

### 核心資料流

```text
Chrome 擴充功能 (extension/)
   │  content.js → background.js 代理 → HTTP JSON (http://127.0.0.1:8765)
   ▼
本機 HTTP 伺服器 (server/server.py → server/jobs.py，由 jobs._gpu 鎖保護，一次僅執行一部影片)
   ├─ 1. 下載與輕量前處理 (server/media.py)
   │     yt-dlp 下載音訊 → ffmpeg 輕量濾波 (highpass=f=80,dynaudnorm → 16kHz mono WAV)
   ├─ 2. 語音辨識 (server/asr.py)
   │     ├─ fast 模式：mlx-community/whisper-large-v3-turbo
   │     └─ accurate 模式（雙軌）：
   │          ① whisper-small-mlx 先跑全片（詞級時間軸、信心值）
   │          ② align.choose_chunk_ranges()：在約 180 秒附近「最大的詞間停頓」切段（不在詞中間硬切）
   │          ③ Qwen3-ASR-1.7B-bf16 逐段聽寫（逐段讀檔；context 只帶使用者手動術語；完成即釋放記憶體）
   │          ④ server/align.py：Unicode 詞級錨點對齊（保留每個字的 Whisper 實際時間）+ 句內長靜音拆句
   │             + 段落內時間壓回邊界（不丟字）→ split_by_pauses() 依停頓／標點／jieba 詞界斷成字幕行
   │             （高準確度模式的斷句在這裡完成，raw.json 存的已是斷好的行）
   │             → append_monotonic() 跨段落單調合併（不丟句）→ replace_music_spans() 音樂區段
   │          （不支援語種或未安裝 qwen3-asr-mlx 時自動降級 whisper-large-v3-mlx）
   ├─ 3. 後處理 (server/postprocess.py)
   │     單句幻覺過濾 → 音樂偵測（♪ 音樂 ♪）→ 解碼失控碎片移除 → s2tw 繁簡字型轉換 → 短句切分
   ├─ 4. 選用 AI 校正 / 翻譯 (server/correct.py, server/translate.py)
   │     ├─ 中文：OpenAI 依上下文修正同音字與課程術語（含拼音相似度＋已知術語防護）
   │     └─ 外語：OpenAI 翻譯成台灣繁體中文
   └─ 5. 原子寫入快取 (cache/，均走 .tmp → replace)
         cache/<videoId>.json      前端顯示用字幕（含 rawSegments 原稿備份與 translation）
         cache/<videoId>.raw.json  原始辨識輸出（供「重新整理」不重跑 GPU 直接重算）
```

---

## 2. 目錄與核心檔案說明

| 路徑 | 職責 | 備註 |
|---|---|---|
| `server/server.py` | HTTP API（`127.0.0.1:8765`） | 僅處理路由與 JSON/SRT 回應，無商業邏輯 |
| `server/jobs.py` | 工作排程、`_gpu` 互斥鎖、取消、快取讀寫 | 所有寫入均為 `.tmp -> replace` 原子操作 |
| `server/config.py` | 路徑、`.env` 載入、模型 ID、音訊濾鏡常數 | 啟動時載入一次 `.env` |
| `server/errors.py` | 共用例外類別 | `UserError`、`DownloadFailed`、`Cancelled` |
| `server/media.py` | `yt-dlp` 下載（含重試與完整性檢查）與 `ffmpeg` 轉檔 | 自動拒絕直播／超長影片（> 6 小時） |
| `server/asr.py` | MLX 模型載入、語言偵測、Whisper 與 Qwen3 雙軌轉錄 | **唯一直接操作 GPU/MLX 的模組** |
| `server/align.py` | Qwen3 文字斷句與 Whisper 詞級時間軸對齊 | **純邏輯、不碰 GPU**，有完整單元測試 |
| `server/postprocess.py` | 幻覺過濾、解碼失控碎片清除、音樂偵測、斷句 | **純邏輯、不碰 GPU**，有完整單元測試 |
| `server/prompts.py` | Whisper 極簡提示詞、Qwen3 術語 context、OpenAI 課程背景組合 | **純邏輯**，有單元測試 |
| `server/languages.py` | 多語種斷句長度、允許文字範圍、常見幻覺清單 | 預設支援 ~100 種語言 |
| `server/correct.py` | OpenAI 中文校對與 `merge_fix` 防護邏輯 | 含 `extract_known_terms()` 術語放行 |
| `server/translate.py` | OpenAI 外語翻譯（先合併語意句再翻譯切回） | 支援雙語顯示 |
| `server/updater.py` | `yt-dlp` 自動檢查更新與版本比對 | 需連網；啟動逾時 30s、手動逾時 180s |
| `server/requirements.txt` | 執行期 Python 依賴 | 含 `mlx-whisper`、`qwen3-asr-mlx`、`soundfile`、`jieba` |
| `server/requirements-dev.txt` | 測試依賴（`pytest`） | `install.sh` 與 `./ytsub test` 均會自動安裝 |
| `server/.env.example` | 環境變數範本 | `install.sh` 首次複製為 `server/.env` |
| `extension/manifest.json` | Chrome MV3 擴充功能清單 | 宣告 `storage` 與 `http://127.0.0.1:8765/*` 權限 |
| `extension/background.js` | MV3 Service Worker API 代理 | 專供 `content.js` 轉發至本機伺服器 |
| `extension/content.js` / `.css` | YouTube 播放器字幕疊加、控制面板、快捷鍵 | 掛載於 `#movie_player` |
| `extension/popup.*` | 工具列彈出視窗 | 顯示伺服器狀態、進行中工作、快速開管理頁 |
| `extension/manager.*` | 字幕管理頁 | 搜尋、排序、批次下載 SRT/TXT、刪除 |
| `tests/` | `pytest` 回歸測試套件（項目數以 `./ytsub test` 輸出為準） | 變更邏輯必須補測試並全數通過 |
| `start.sh` | 伺服器實際啟動入口（`ytsub` 與 LaunchAgent 呼叫） | 檢查 `updater.py --if-stale` 後 `exec` 啟動 |
| `ytsub` | 伺服器管理 CLI（**zsh 腳本**） | `start / stop / restart / status / logs / update / service / test` |
| `setup.sh` | 給使用者的一行安裝／更新入口（**zsh 腳本**，README 的 `/bin/zsh -c "$(curl …/main/setup.sh)"`） | 裝 Homebrew（沒有時）→ 檢查指令列工具與 Chrome → clone／`git pull` 到 `~/yt-subtitler` → `exec install.sh`；`YTS_BRANCH`／`YTS_DIR`／`YTS_REPO` 供測試 |
| `install.sh` | 安裝本體（**zsh 腳本**，由 `setup.sh` 呼叫，也可直接執行） | 裝 `ffmpeg/deno/uv`（Homebrew 不可寫入時 uv 改用官方安裝程式）、`.venv`、詢問 key、下載 turbo 模型、`ytsub service on`、複製擴充功能路徑並打開 `chrome://extensions` |

---

## 3. 新接手必讀：環境與實作陷阱

任何模型或開發者第一次操作本專案，務必留意以下 7 點：

1. **`server/` 沒有 `__init__.py`（裸匯入架構）**：
   - `server/*.py` 均使用同層裸匯入（例如 `import asr`、`from config import ...`）。
   - **不可**在根目錄執行 `python -m server.server`；手動執行或寫一次性驗證腳本時，必須先 `cd server` 或設 `PYTHONPATH=server`（`tests/conftest.py` 與 `start.sh` 皆採此方式）。
2. **`ytsub`、`setup.sh`、`install.sh`、`start.sh` 為 `#!/bin/zsh` 專屬腳本**：
   - 使用了 zsh 專屬語法（如 `${0:A:h}`、`read -rs`、`read -q`），**不可用 `bash` 或 `sh` 執行**，請直接執行 `./ytsub ...` 或 `zsh ./install.sh`。
3. **歷史保留簽名不可擅自重接**：
   - `prompts.build_prompt(info, user_prompt, lang)` 的 `info` 參數與 `languages.Profile.course` 欄位為刻意保留不使用，**禁止為了「看起來沒用到」就把 `info["title"]` / `description` 重新接回 ASR prompt**（會違反第 4 節原則 #2）。
4. **`127.0.0.1:8765` 硬編碼於 5 個檔案**：
   - 若要變更 Port，必須同步修改：`server/config.py`、`extension/manifest.json`、`extension/background.js`、`extension/popup.js`、`extension/manager.js`（及 `ytsub` 的 `URL` 變數；`setup.sh`、`install.sh` 開頭也用它檢查 `/health` 的 `busy`）。
5. **自動化測試覆蓋邊界**：
   - 純邏輯模組（`align`、`postprocess`、`correct`、`translate`、`prompts`）有完整單元測試。
   - `asr.transcribe_qwen3_aligned()` 以假模型做流程測試（`tests/test_asr_pipeline.py`：跨段落不丟句、停頓處切段、context 轉送、取消時釋放模型）；`jobs.py` 的取消／錯誤訊息（`tests/test_jobs.py`）與 `server.py` 的來源檢查（`tests/test_server.py`）也有測試。
   - 真實模型品質、`media.py` 與 `extension/` 沒有自動化測試，修改後務必以本機伺服器或端對端腳本實測驗證。
   - 會匯入 `asr`／`jobs`／`server`（因而匯入 `mlx`）的測試檔列在 `tests/conftest.py` 的 `MLX_TESTS`：conftest 先在子行程探測 mlx，不能用就整檔不收集。**不可改回只在檔內 try/except**：無 Metal 時同一行程第二次匯入 mlx 會 SIGABRT，整個 pytest 崩潰（exit 134）。新增會匯入 mlx 的測試檔時，記得加進 `MLX_TESTS`。
6. **修改安裝流程（`setup.sh`、`install.sh`）**：
   - 對象是不熟電腦的人，只貼一行指令。`setup.sh` 整份包在 `main()`、最後一行才呼叫（下載到一半斷線時不會執行半截腳本）；任何失敗都用 `die` 說明原因與下一步，不可讓 `set -e` 無訊息中止。
   - 背景程式（`ytsub service on`）啟動失敗也要繼續走到最後的 Chrome 步驟；有影片正在轉錄（`/health` 的 `busy` 非空）時，在 `git pull` 與 `uv pip install` 之前就停止。
   - **不可在開發機上直接跑 `install.sh` 或 `ytsub service on|stop` 測試**：`ytsub` 的 `do_stop` 會 `pkill` 任何 `.venv/bin/python server.py`，並用同一個 LaunchAgent 名稱，會停掉正在使用的伺服器。要用空的 `HOME`、`env -i` 清掉環境變數、把 `ytsub`／`open`／`pbcopy`／`brew` 換成只記錄的替身，並以 `YTS_REPO=file://…` 指向含修改的暫存 clone 模擬全新電腦。
   - README「安裝」章節的畫面文字與表格要跟腳本實際輸出一致，改一邊就要改另一邊。
7. **一般開發任務 vs 本地 `.agents/skills/`**：
   - 本機開發環境可能存在已被 `.gitignore` 排除的 `.agents/skills/`（如個人轉字幕工作流技能），該類技能有其獨立規範；進行本專案程式碼開發與維護時，以本 `AGENTS.md` 為準。

---

## 4. 經實測驗證的關鍵設計原則（切勿走回頭路）

以下規則均透過多部台灣中英夾雜課程（涵蓋不同講者、收音條件與靜音空檔）量化評測驗證，修改前務必遵守：

1. **禁止加回 `carry` prompt 注入**（`server/prompts.py`, `server/asr.py`）
   - 在 `condition_on_previous_text=False` 下強行於每個 30 秒視窗注入標題／術語會干擾解碼器，實測會讓 CER 惡化且推論變慢約 21%。`build_carry_prompt()` 保留函式簽名但固定回傳 `""`。
2. **禁止將影片長說明／章節塞入 ASR 提示詞或 Context**
   - 無論 Whisper 或 Qwen3-ASR，塞入冗長標題與說明文字都會降低辨識率。ASR 階段保持乾淨：Whisper 僅保留簡短風格句與手動術語（`build_prompt`）；Qwen3-ASR 的 `context` 只放使用者手動填的術語（`build_qwen_context`，上限 200 字，沒填就不帶），將完整的影片標題、章節、說明留給 `correct.py` 校正階段使用。
3. **禁止使用 `afftdn` / `lowpass` 過度降噪**（`server/config.py`）
   - `afftdn` 會削掉氣音、清輔音與英文詞尾（實測導致漏字）。維持輕量 `AUDIO_FILTER = "highpass=f=80,dynaudnorm"`。
4. **中文簡轉繁使用 `OpenCC("s2tw")`，不可改回 `s2twp`**（`server/postprocess.py`, `server/align.py`）
   - `s2twp` 的詞彙替換會將大量課程術語誤轉（例如「圖像」→「影象」）。
5. **Whisper 保持 `condition_on_previous_text=False`**
   - 開啟會導致靜音區重複鬼打牆且整體 CER 上升。
6. **多語種對齊與 `words` 時間戳一致性**（`server/align.py`, `server/asr.py`）
   - `norm_chars()` 必須保留所有 Unicode 文數字元（`[\W_]+` 過濾），且僅在 `lang == "zh"` 時做簡轉繁，確保韓文、日文假名、泰文與歐洲語言正常對齊。
   - 下游 `postprocess.split_segment()` 直接讀取 `seg["words"]` 時間戳；凡調整 `seg["start"]` / `seg["end"]`（包含跨 chunk 邊界防重疊修正）都**必須同步重算 `words`**。
   - **不可丟句**：`_finalize_aligned()` 必須把句子壓回 `[offset, offset+dur]`，時間不夠時把放不下的句子文字併進前一句；跨段落合併一律用 `align.append_monotonic()`（只調時間、不刪句）。曾有版本用 `continue` 丟掉重疊句，導致段落開頭整句消失。
   - **沒有標點的長句依停頓斷句**：Qwen3 在快速口語常整段不給標點（實測一部綜藝影片 42% 的句子沒有標點）。`split_qwen_text()` 只依標點切，**不可加回依字數硬切**（會切在詞中間，例如「防／禦」）。對齊時 `_token_words()` 保留每個字的 Whisper 實際時間；`split_by_pauses()` 再在 `[soft, hard]` 字數範圍內挑分數最高的切點，權重是 `split_by_pauses()` 上方的常數（`PAUSE_W`、`PUNCT_BONUS`、`WHISPER_SENT_BONUS`、`WHISPER_WORD_BONUS`、`MID_WORD_PENALTY`、`LENGTH_PENALTY`、`_MIN_PIECE`），只用一部影片調過。
     - 分數＝停頓秒數×`PAUSE_W`＋標點＋Whisper 句首／詞首加分－切在 jieba 詞中間或兩個英文詞之間扣 `MID_WORD_PENALTY`－離目標行長 `(soft+hard)/2` 的距離×`LENGTH_PENALTY`。`PAUSE_W` 與 `MID_WORD_PENALTY` 都是 1.0，所以「停頓超過約 1 秒」才會壓過「不切在詞中間」。強弱順序（0.6 秒停頓 > 標點 > Whisper 句首 > 0.3 秒停頓 > 詞首）由 `tests/test_split_signals.py` 釘住。
     - 硬性約束：每行不超過 `hard`；候選切點要讓這行至少 `soft` 字、剩下至少 `soft//2` 字（避免孤立短尾巴）；下一行不可以標點或泰文聲調等零長度詞元開頭；有空白分詞的語言只切在空白。沒有合格候選時退回「最後一個空白」，再退回「最後一個不超過 hard、且下一行不以零長度詞元開頭的位置」。切點決定後，緊跟在後的標點／泰文聲調一律掛在這行尾巴（所以單一個詞就超過上限、或長詞後面只剩標點時，行可能比 `hard` 多出標點），絕不切出只有標點的行。同分取前面。重新分配時間以 0.01 秒為單位，保證每行至少 0.01 秒（整句短到分不出來時合併成較少行）。
     - 不變量（測試必須守住）：文字一字不少、時間單調不重疊、每行 `end > start`（包含經過 `postprocess` 之後）、每行不超過 `hard`（除非單一個詞本身就超過）。
     - 改動權重後用真實影片比對「滿上限行數」與「切在詞中間」次數（repo 沒有校準腳本，要自己寫：對 jieba 斷詞結果數一行結尾不在詞界的次數）。
   - **中文斷詞用 jieba**（`align.zh_word_starts()`）：先 `OpenCC("t2s")` 轉簡體再斷詞（jieba 詞典以簡體為主，繁體會把「綠不買紅」當一個詞），轉換後字數不同或 jieba 未安裝時退回只看停頓。jieba 0.42 載入時的 `SyntaxWarning` 已在 `_load_jieba()` 擋掉。
   - **中英夾雜不切在兩個英文詞之間**：Qwen 會輸出「g t a」「all in」。`split_by_pauses()`（`_ascii_pair`）與 `postprocess.split_segment()`（`en_pair`）在中文／日文句裡都避免切在「英文 英文」之間。前者是扣分（停頓超過約 1 秒仍可能切開），後者是硬性不當斷點；後者同時影響快速模式。
   - **快速模式 `split_segment()` 的三條規則**（`postprocess.py`）：① 絕不切在同一個英文單字的碎片之間（Whisper 會把 Harness 吐成「H」＋「arness」，中間沒有空白，見 `glued()`），即使已到 `hard` 也一樣；② 再接下一個詞（英文算整個單字，`next_unit()`）就會超過 `hard`、且已達 `soft` 時先斷行，但下一個是標點時不斷，中文只在 jieba 詞界斷；③ 切完後 `_positive_durations()` 保證每行至少 0.01 秒且不重疊（Whisper 偶爾給 0 秒長的字）；整句本身是 0 秒時往後延 0.01 秒，不往前扣（不可出現負數時間或撞進前一句）；沒有 words 的句子也一樣保證 `end > start`；時間不夠分時把 0 秒行併進前一行，有空白分詞的語言才補空白、標點前不補。改動後要用 cache 裡快速模式的影片比對四項指標，每項都不可比舊版差：超過 28 字的行、切斷英文單字、斷出 3 字以內的尾巴、中文行尾切在 jieba 詞中間。曾有一版只看「超過 28 字」，結果切斷英文單字從 43 次增加到 108 次。
   - `words` 裡的 `head` 欄位（1＝Whisper 詞首、2＝句首）會存進 `raw.json`，但只有 `split_by_pauses()` 讀它；`reprocess`／`postprocess` 不讀，存著只是供除錯。高準確度模式的 raw.json 存的是**已經斷好的行**，所以改 `split_by_pauses`／`align_texts_to_whisper`／`_token_words` 後按「重新整理」看不到效果，必須重新轉錄（會跑 GPU 與 Qwen）。舊版 raw.json 的 `words` 是均分時間，同樣必須重新轉錄。
   - `_fit_words()` 保證同一句內詞與詞不重疊（每個詞的結束 ≤ 下一個詞的開始）；`split_by_pauses()` 切出的行若被擠成不到 0.3 秒（字的時間被壓在一起時），改依字數比例重新分配整句時間。
   - **句內長靜音拆句**：同一句裡兩個錨點相隔超過 `LONG_GAP`（8 秒）時拆成不同句，每段只用自己的錨點算時間。以前是整句壓進錨點最多的一群，另一群的字會出現在錯的時間（例如 0～6 秒講的話顯示在 70 秒）。拆句的位置對齊到詞元開頭（英文 embe｜dding 這種跨靜音的單字整個放到後一句），有空白分詞的語言（韓文、英文連字號詞）再往前對齊到空白；往前找不到空白（跨靜音的詞從句首或上一個切點就開始）時，整段移到靜音之後，不切開單字；後一句的開始時間取靜音後第一個字的時間，不沿用詞元在靜音前的開頭。整句完全沒有錨點（只能靠前後句內插）又被拉得太長時，才壓回一般講話速度。`append_monotonic()` 調整時間時用 `_fit_words()` 保留真實詞時間，不換回均分。
   - **中文／日文字間空白**：Qwen3-ASR 偶爾輸出「進攻 型」「好 不 好」這種字間空白。`languages.squash_cjk_spaces()` 在 `split_qwen_text()`（新轉錄）與 `postprocess.split_segment()`（舊 raw 重新整理）兩處清除；中英之間的空白保留。不可拿掉，否則空白會留在字幕裡，還會被 `split_segment` 當成斷句點，切出「新 挑戰」這類碎片。
   - **不可在詞中間切段**：Qwen 的段落邊界由 `align.choose_chunk_ranges()` 依 Whisper 詞間停頓決定。固定每 180 秒硬切實測會把「梯度下降」切成「基／度想象」。
   - `_slice_whisper_window()` 若遇到原 `words` 非空但切片後全部落在視窗外的段落，必須跳過，不可留下 `words=[]` 導致整句全文被塞入邊界殘片。
7. **`correct.py` 術語放行不可放寬停用詞或跨行搬字**
   - `extract_known_terms()` **只讀 context 的「標題：」與「（使用者提供的）術語：」兩行**，不讀影片說明與章節（說明裡的 see/more/channel 等一般字會變成繞過拼音防護的通道）；並排除 `_EN_STOP`（功能詞＋ Lecture/Introduction 等課程標題泛用字）。
   - 2 字母詞僅收錄全大寫縮寫（如 `AI`, `ML`），並展開含連字號術語（如 `Fine-tuning`, `GPT-4o`）。
   - 放行時仍檢查長度：英文→術語不可長度暴增（擋 `ind → individual`）；中文→術語要求中文字數 ≈ 術語音節數（`_syllables`，例：硬背定 → Embedding 3≈3）。
8. **GPU 記憶體與取消安全**
   - Qwen3-ASR 執行階段必須在 `try...finally` 內呼叫 `qwen_model.close()` 與 `mx.clear_cache()`，避免 3.5GB+ 權重殘留。
   - OpenAI 併發執行緒池（`correct.py`、`translate.py`）遇到 `Cancelled` 必須立即設 `stop` 事件並呼叫 `pool.shutdown(wait=False, cancel_futures=True)`；每次送請求（含翻譯的補翻）前都檢查 `stop`，避免取消後繼續送出計費請求（已在送的請求無法中止）。
   - 等 GPU（`jobs._gpu`）時用 `acquire(timeout=1)` 迴圈檢查取消，不可改回 `with _gpu:`（排隊中按取消會卡到前一部轉完）。
   - 按下取消後 `jobs._set()` 不再覆寫 `stage`（維持「取消中」，見第 5 節字串耦合），只有 `_guard` 結束時帶 `cancel=False` 才改成「已取消」；asr 的階段回報一律用 `jobs._stage(vid)`。
9. **Qwen 句子的固定信心值 `align.QWEN_LOGPROB = -0.1`（隱性耦合）**
   - Qwen3-ASR 不提供逐句信心值。`postprocess.is_hallucination`（`< -1.2` 丟句）與 `detect_music`（`< -0.35` 才可能算音樂）都讀 `avg_logprob`，改這個值會讓 Qwen 句子被誤刪或誤判成音樂。
   - 因此高準確度模式的音樂由 `align.replace_music_spans()` 處理：Whisper 判定為音樂，**且** Qwen 那段文字重複率 ≥ `MUSIC_SPAN_REPEAT` 或每秒不到 1 字，兩邊都同意才把該段換回 Whisper 原始低信心句，交給 `postprocess` 標成「♪ 音樂 ♪」。門檻是依 turbo 的實測值訂的，whisper-small 上尚未用真實歌曲量化驗證。

---

## 5. Chrome 擴充功能架構與開發守則（`extension/`）

1. **MV3 通訊代理規則（必看）**：
   - `content.js` 運行於 `https://www.youtube.com/*`，**嚴禁直接呼叫 `fetch("http://127.0.0.1:8765/...")`**（會遭 YouTube CSP 與瀏覽器混合內容限制阻擋），必須透過 `chrome.runtime.sendMessage({ type: "api", path, method, body })` 經 `background.js` 轉發。
   - `popup.js` 與 `manager.js` 為擴充功能自身頁面，直接 `fetch`。
   - **伺服器不回 CORS header**：`server.request_allowed()` 只接受沒有 `Origin`（curl、`ytsub`）或 `chrome-extension://` 來源、且 `Host` 為 `127.0.0.1:8765`／`localhost:8765` 的請求，其餘一律 `403`（含 `OPTIONS` 預檢）。擴充功能靠 `host_permissions` 免 CORS；**不可加回 `Access-Control-Allow-Origin: *`**，否則任何網頁都能觸發轉錄、花 OpenAI 額度或刪字幕。
   - `background.js` 回應解析為 JSON（失敗時退回 `{}`），勿透過它下載純文字 `.srt`（前端 SRT 匯出皆由 `GET /subs/<id>` JSON 在瀏覽器端組裝，以便支援雙語／譯文）。
2. **YouTube SPA 導航與播放器掛載**：
   - 透過 `yt-navigate-finish` 事件偵測換片，僅在 `/watch?v=...` 啟用（不處理 `/shorts/`）。
   - `.yts-overlay` 與 `.yts-panel` 必須掛載在 `#movie_player` 內（全螢幕時才會顯示），控制按鈕 `.yts-btn` 插入 `.ytp-right-controls` 最前面。
   - `stopEvents()` 攔截面板與字幕層的滑鼠／鍵盤／滾輪冒泡，避免誤觸 YouTube 暫停或快捷鍵；`Option+S`（`Alt+S`）在 capture phase 處理且須排除輸入框焦點。
3. **`chrome.storage.local` 設定鍵與刻意不持久化的欄位**：
   - 唯一 key 為 `prefs`：`{ fontSize: 26, x: 50, y: 88, visible: true, offset: 0, correct: true, translate: true, language: "auto", mode: "zh" }`。
   - `accurate`（高準確度模型）與 `prompt`（補充術語）**刻意不存入 `prefs`**，換片重置並在載入快取時從 `/subs/<id>` 還原。
4. **避障動畫實作禁區（`avoidObstacles`）**：
   - 字幕層透過 CSS 變數 `--yts-lift` 自動避開 YouTube 下方控制列 `.ytp-chrome-bottom` 與原生 `.caption-window`。
   - 計算基準位置**必須使用 `offsetLeft / offsetTop / offsetWidth / offsetHeight`**，**嚴禁改用 `getBoundingClientRect()`**（上移動畫期間會讀到位移中間值而越算越歪）。
5. **前後端隱性字串耦合（修改 `jobs.py` 文案前必查）**：
   - `content.js` 透過 `/AI/.test(job.stage)` 判斷是否進入第二步（`jobs.py` 的 `"AI 校正中"` / `"AI 翻譯中"` 必須包含 `"AI"`）。
   - `content.js` 透過 `job.stage === "取消中"` 鎖定取消按鈕（不可隨意改字）。
   - `content.js` 透過 `/校正|翻譯/.test(job.error)` 判斷是否為 AI 階段失敗（`_ai_steps` 與 `_ai_only` 皆須保留「校正」或「翻譯」字眼）。

---

## 6. 快取資料結構契約（`cache/`）

`cache/<videoId>.json` 核心欄位（前後端共同依賴，不可破壞）：

```json
{
  "videoId": "11碼ID",
  "title": "影片標題（字串，不可為 null）",
  "channel": "頻道名稱",
  "duration": 3600.0,
  "model": "mlx-community/Qwen3-ASR-1.7B-bf16",
  "quality": "fast | accurate",
  "language": "zh | en | ja | ...",
  "prompt": "使用者補充術語",
  "whisperPrompt": "ASR 實際收到的提示：Whisper 為 initial_prompt；Qwen3 為使用者術語 context（沒填為空字串）",
  "context": "給 OpenAI 校正/翻譯的完整課程背景",
  "segments": [{"start": 1.2, "end": 4.5, "text": "...", "music": true}],
  "rawSegments": [{"start": 1.2, "end": 4.5, "text": "..."}],
  "corrected": {"model": "gpt-6-luna", "changed": 12, "input_tokens": 0, "output_tokens": 0,
                "failed_batches": 0, "rejected": [{"i": 3, "from": "...", "to": "...", "kept": "..."}]},
  "translation": {"model": "gpt-6-luna", "cues": [{"start": 0, "end": 1, "src": "...", "text": "...", "music": true}],
                  "lines": [{"start": 0, "end": 1, "text": "..."}],
                  "input_tokens": 0, "output_tokens": 0, "failed_batches": 0, "missing": 0},
  "createdAt": 1700000000,
  "updatedAt": 1700000000
}
```

- 前端以 `Boolean(data.rawSegments)` 判斷「已校正」、`Boolean(data.translation)` 判斷「已翻譯」、`language === "zh"` 決定第二步走校正否則走翻譯。
- `cache/<videoId>.raw.json` 存放 `{lang, initial, segments: [{start, end, text, words, avg_logprob, no_speech_prob, compression_ratio}]}`，供 `POST /reprocess` 免重跑 GPU 直接重算字幕。

---

## 7. 修改生效與驗證標準流程（SOP）

### 常用維運指令
```sh
./ytsub status           # 查看伺服器、模型與進行中的工作
./ytsub start            # 啟動伺服器 (127.0.0.1:8765)
./ytsub stop             # 停止（加 --force 強制中斷進行中工作）
./ytsub restart          # 修改 server/ 或 .env 後重啟生效（支援 --force）
./ytsub logs             # 追蹤 server.log
./ytsub update           # 更新 yt-dlp（支援 --force）
./ytsub service on|off   # 開關 macOS LaunchAgent 開機自啟（支援 --force）
```

### 執行測試
```sh
# 1. 完整回歸測試（需要可存取 Apple Metal GPU 的環境；若缺 pytest 會自動安裝 requirements-dev.txt）
./ytsub test

# 2. 無 GPU / 沙盒環境：同一個指令即可，tests/conftest.py 偵測到 mlx 不能用時會不收集
#    MLX_TESTS（test_asr_pipeline / test_jobs / test_server / test_updater），只跑純邏輯測試
server/.venv/bin/python -m pytest tests -p no:cacheprovider -q
```

### 修改後驗證檢查表
- **修改 `server/` 邏輯**：先跑測試套件 → `./ytsub restart` → 只改 `postprocess.py` 時可對既有影片打 `POST /reprocess` 快速驗證；改 `align.py` 的對齊或斷句（`split_by_pauses` 等）時 `/reprocess` 看不到效果，必須用 `force` 重新轉錄（見 §4.6）。
- **拉取新版程式碼後**：`requirements.txt` 有變（例如新增 `jieba`）時要重跑 `zsh ./install.sh` 或 `uv pip install -r server/requirements.txt --python server/.venv/bin/python`；`./ytsub restart` 不會安裝套件。缺 jieba 時中文斷句會退回只看停頓，伺服器 log 會印一行「無法載入 jieba」。
- **修改 `server/.env`**：必須 `./ytsub restart` 才會重新載入。
- **修改 `extension/`**：至 `chrome://extensions` 點擊「重新載入」→ 重新整理 YouTube 分頁。

### 交付前自我審查（改動 `align.py`／`postprocess.py` 這類會影響字幕結果的邏輯時必做）
斷句改動曾經過 4 輪外部審查，每輪都找到問題，多半是作者只量了「要修的那一項」、沒量到副作用。交付前先自己做到審查員的等級：
1. **新舊版多項指標對比，不只看目標指標**：用 `cache/*.raw.json` 對舊版（`git show <舊commit>:server/<檔>` 存到暫存資料夾）與新版各算一次。至少比對：超過上限的行、切斷英文單字、斷出 3 字以內的尾巴、中文行尾切在 jieba 詞中間、0 秒與不到 0.3 秒的行、行與行重疊。任何一項比舊版差都要先處理或說明取捨。
2. **檢查最終輸出，不只中間階段**：隨機測試要跑完 `align` 再經過 `postprocess()`，涵蓋中、日、韓、英、泰（含 emoji、聲調、連字號、重音字元、0 秒長的字、長靜音、`offset > 0`），檢查不變量：文字一字不少、時間單調不重疊、`end > start`、不以標點或聲調開頭、不超過 `hard`（§4.6 列的合法例外要扣掉：單一個詞本身就超過、行尾掛著的標點／聲調、整句時間短到只能合併成較少行）。
3. **自己新加的保護也要找它的邊界**：0 秒整句、句首第一個詞、只剩標點直到句尾、單一個詞就超過上限、時間短到分不出來。
4. **突變測試要針對這次新增的每個條件**：在複本上逐一拿掉或改壞每個新條件，確認有測試會失敗；測不出差異的要說明是等價（行為不變）還是測試漏洞，漏洞就補測試。
5. **真實影片確認沒有退步**：高準確度模式的 GPU 結果每次會略有不同；要比較新舊程式，先存下 `align_texts_to_whisper` 的輸入，再分別交給新舊版重算，不要拿兩次 GPU 執行的結果直接比。
6. 回報時寫出量了哪些、結果如何，沒做到的明說。

---

## 8. HTTP API 契約（`127.0.0.1:8765`）

錯誤回應統一回傳 `{"error": "中文說明"}`（狀態碼 `400` / `403` / `404` / `409`；`403` = 來源不是擴充功能或本機，見第 5 節）；成功回應 `200` 或非同步接受 `202`。

| 方法與路徑 | 用途與關鍵回應 |
|---|---|
| `GET /health` | `200` `{ok, version, models, openai, openaiModel, translateModel, busy: [{videoId, stage, progress}]}` |
| `GET /library` | `200` `{items: [{videoId, title, language, duration, lines, corrected, translated, updatedAt, running, hasRaw, bytes, prompt}]}` |
| `POST /jobs` | `202` 建立轉錄工作 `{videoId, prompt?, quality?, language?, correct?, translate?, force?}`（已存在且非 `force` 回 `200`） |
| `GET /jobs/<id>` | `200` `{state: "none\|running\|done\|error\|cancelled", stage, progress, language?, error?}` |
| `POST /jobs/<id>/cancel` | `200` `{cancelled: bool}` |
| `POST /correct` | `202` 對既有字幕執行中文 AI 校正 `{videoId}` |
| `POST /translate` | `202` 對外語字幕執行 AI 翻譯 `{videoId}` |
| `POST /reprocess` | `202` 由 `cache/<id>.raw.json` 重新套用後處理規則 `{videoId}` |
| `GET /subs/<id>` / `.srt` | `200` 字幕 JSON（附 `hasRaw`）或原文 SRT |
| `DELETE /subs/<id>` | `200` 刪除字幕與 `.raw.json`（執行中回傳 `409`） |

---

## 9. 環境變數與安全規範

- **設定檔**：`server/.env`（範本見 `server/.env.example`）
  - `OPENAI_API_KEY`：OpenAI 校正／翻譯金鑰（**嚴禁寫入程式碼或提交進 Git**）
  - `OPENAI_MODEL`（預設 `gpt-6-luna`；若個人 API 帳號無此模型權限，請改為帳號可用且支援 Responses API structured outputs 的模型）
  - `OPENAI_REASONING`（預設 `medium`）
  - `OPENAI_TRANSLATE_MODEL`（預設留空沿用 `OPENAI_MODEL`）、`OPENAI_TRANSLATE_REASONING`（預設 `low`）
  - `YTS_MODEL`（`fast` 預設 `mlx-community/whisper-large-v3-turbo`）
  - `YTS_ACCURATE_MODEL`（`accurate` 預設 `mlx-community/Qwen3-ASR-1.7B-bf16`）
- **不可提交進版控的檔案**（已列於 `.gitignore`）：`server/.env`、`server/.venv/`、`__pycache__/`、`.pytest_cache/`、`cache/`、`server.log`、`server/.ytdlp-checked`、`.agents/`、`youtube_screenshot.png`、`.DS_Store`。
- 禁止在程式碼、註解、腳本或測試中硬編碼個人本機絕對路徑（例如 `/Users/<name>/...`）。
