#!/bin/zsh
# YT Subtitler 安裝程式（Apple Silicon Mac）。可以重複執行，已裝好的部分會跳過。
# 一般使用者請用 setup.sh 的一行指令安裝（見 README），它會自動下載專案再執行這個檔案。
set -e
ROOT=${0:A:h}
cd $ROOT

say() { print -P "  %F{yellow}▸%f $1" }
ok()  { print -P "  %F{green}✓%f $1" }
die() { print; print -P "  %F{red}✗ $1%f"; print; exit 1 }
part() { print; print -P "%F{cyan}  ── $1%f" }

[[ $(uname -m) == arm64 ]] || die "只支援 Apple Silicon（M1 以後）的 Mac：本機轉錄用的 MLX 需要 Apple 晶片"

if ! command -v brew >/dev/null; then
  [[ -x /opt/homebrew/bin/brew ]] && eval "$(/opt/homebrew/bin/brew shellenv)" \
    || die "需要先安裝 Homebrew。請改用 README 裡的一行安裝指令，它會自動安裝。"
fi

# 有影片正在產生字幕時不動任何東西：否則套件會在處理到一半時被換掉
if curl -s -m 2 http://127.0.0.1:8765/health 2>/dev/null | grep -q '"busy": \[{'; then
  die "字幕助手正在幫影片產生字幕。請等它完成後再重新執行安裝。"
fi

part "安裝需要的工具（ffmpeg、deno、uv）"
# uv 也可能裝在使用者自己的 ~/.local/bin（官方安裝程式的位置）
[[ -x $HOME/.local/bin/uv ]] && path=($HOME/.local/bin $path)
BREW_OK=0; [[ -w $(brew --prefix)/bin ]] && BREW_OK=1
for pkg in ffmpeg deno uv; do
  if command -v $pkg >/dev/null; then ok "$pkg 已安裝"
  elif [[ $pkg == uv && $BREW_OK == 0 ]]; then
    # Homebrew 是別的帳號裝的、這個帳號不能寫入時，改用 uv 官方安裝程式（只裝在自己的帳號裡）
    say "安裝 uv…"
    curl -LsSf https://astral.sh/uv/install.sh | env UV_NO_MODIFY_PATH=1 sh >/dev/null || true
    [[ -x $HOME/.local/bin/uv ]] || die "uv 安裝失敗。請確認網路正常後，重新貼上安裝指令。"
    path=($HOME/.local/bin $path); ok "uv 安裝完成"
  elif [[ $BREW_OK == 0 ]]; then
    die "缺少 $pkg，但 Homebrew 是這台 Mac 的另一個帳號安裝的，這個帳號沒有權限用它安裝東西。
    請用安裝 Homebrew 的那個帳號執行：brew install $pkg，再重新貼上安裝指令。"
  else say "安裝 $pkg…"; brew install --quiet $pkg; ok "$pkg 安裝完成"; fi
done

part "安裝 Python 套件"
if [[ ! -x server/.venv/bin/python ]]; then
  say "建立 Python 環境…"
  uv venv --quiet --python 3.12 server/.venv
fi
say "安裝中（第一次約 1～3 分鐘）…"
uv pip install --quiet --python server/.venv/bin/python -r server/requirements.txt -r server/requirements-dev.txt
date +%s > server/.ytdlp-checked
ok "Python 套件已安裝"

part "OpenAI API key（選用）"
if [[ ! -f server/.env ]]; then
  cp server/.env.example server/.env
  chmod 600 server/.env
fi
if grep -q '^OPENAI_API_KEY=[^[:space:]]' server/.env; then
  ok "之前已設定過 key，保留原設定"
else
  say "有 key 的話，AI 會幫忙修正中文同音錯字、把外語影片翻成中文（要自己付費，一小時的課約 NT\$0.5）。"
  say "沒有 key 也能產生字幕，之後想用再設定就好（見 README）。"
  read -rs "key?  貼上 OpenAI API key 後按 Enter；沒有的話直接按 Enter 跳過："; print
  if [[ -n $key ]]; then
    YTS_KEY="$key" server/.venv/bin/python -c '
import os
from pathlib import Path
p = Path("server/.env")
k = os.environ["YTS_KEY"]
lines = [f"OPENAI_API_KEY={k}" if ln.startswith("OPENAI_API_KEY=") else ln for ln in p.read_text().splitlines()]
p.write_text("\n".join(lines) + "\n")
'
    ok "已存到 server/.env（只有你的帳號能讀）"
  else
    ok "跳過"
  fi
fi

part "下載語音辨識模型（約 1.5 GB）"
say "看網路速度，可能要幾分鐘…"
server/.venv/bin/python -c "
import logging; logging.disable(logging.WARNING)
from huggingface_hub import snapshot_download
snapshot_download('mlx-community/whisper-large-v3-turbo')" >/dev/null 2>&1 \
  && ok "模型已下載" \
  || say "模型下載沒有完成（可能是網路不穩），第一次產生字幕時會自動再下載，不影響使用。"

part "啟動字幕助手的背景程式"
# 背景程式沒啟動成功也繼續，讓使用者至少完成下面的 Chrome 步驟
if ./ytsub service on; then
  ok "之後每次開機都會自動在背景執行（關閉方法見 README）"
else
  say "背景程式還沒啟動成功。先完成下面的 Chrome 步驟，之後在終端機貼上這一行再試一次："
  say "  ~/yt-subtitler/ytsub start"
fi

EXT=$ROOT/extension
print -n -- $EXT | pbcopy
open -a "Google Chrome" "chrome://extensions" 2>/dev/null || true

cat <<EOF

────────────────────────────────────────────────────
 安裝完成！只剩最後一步：把字幕助手加進 Chrome
────────────────────────────────────────────────────
 Chrome 應該已經打開「擴充功能」頁面。
 （沒有的話：打開 Chrome，在網址列輸入 chrome://extensions 按 Enter）

  1. 打開頁面右上角的「開發人員模式」開關
  2. 按左上角出現的「載入未封裝項目」
  3. 在跳出的選檔視窗按 Command + Shift + G，
     再按 Command + V 貼上（路徑已經幫你複製好了），按 Enter
  4. 按右下角的「選取」

 完成後打開任一部 YouTube 影片，
 播放器右下角會多一個「字」按鈕，點它就能產生字幕。

 擴充功能的資料夾位置（已複製）：
   $EXT
────────────────────────────────────────────────────
EOF
