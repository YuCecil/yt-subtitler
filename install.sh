#!/bin/zsh
# YT Subtitler 安裝程式（Apple Silicon Mac）。可以重複執行，已裝好的部分會跳過。
set -e
ROOT=${0:A:h}
cd $ROOT

say() { print -P "%F{yellow}▸%f $1" }
ok()  { print -P "%F{green}✓%f $1" }
die() { print -P "%F{red}✗ $1%f"; exit 1 }

[[ $(uname -m) == arm64 ]] || die "只支援 Apple Silicon（M1 以後）的 Mac：本機轉錄用的 MLX 需要 Apple 晶片"

if ! command -v brew >/dev/null; then
  [[ -x /opt/homebrew/bin/brew ]] && eval "$(/opt/homebrew/bin/brew shellenv)" \
    || die "需要先安裝 Homebrew：https://brew.sh （裝好後重跑 ./install.sh）"
fi

for pkg in ffmpeg deno uv; do
  if command -v $pkg >/dev/null; then ok "$pkg 已安裝"
  else say "安裝 $pkg…"; brew install $pkg; fi
done

if [[ ! -x server/.venv/bin/python ]]; then
  say "建立 Python 環境…"
  uv venv --python 3.12 server/.venv
fi
say "安裝 Python 套件（第一次約 1 分鐘）…"
uv pip install --quiet --python server/.venv/bin/python -r server/requirements.txt -r server/requirements-dev.txt
date +%s > server/.ytdlp-checked
ok "Python 套件已安裝"

if [[ ! -f server/.env ]]; then
  cp server/.env.example server/.env
  chmod 600 server/.env
  print
  print "AI 校正（中文錯字）與翻譯（外語 → 中文）需要 OpenAI API key，可以之後再設定。"
  read -rs "key?貼上 OpenAI API key（直接按 Enter 跳過）："; print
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
    say "跳過。之後可以編輯 server/.env 填入"
  fi
else
  ok "server/.env 已存在，保留原設定"
fi

print
if read -q "ans?要不要現在先下載快速模式 Whisper 模型（約 1.5 GB），之後第一次轉錄就不用等？[y/N] "; then
  print; say "下載模型…"
  server/.venv/bin/python -c "from huggingface_hub import snapshot_download; snapshot_download('mlx-community/whisper-large-v3-turbo')"
  ok "模型已下載"
else
  print
fi

print
if read -q "ans?要不要開機自動啟動伺服器（建議，不然每次都要手動 ./ytsub start）？[y/N] "; then
  print; ./ytsub service on
else
  print; ./ytsub start
fi

cat <<EOF

────────────────────────────────────────
安裝完成！最後一步：在 Chrome 載入擴充功能
  1. 網址列打開 chrome://extensions
  2. 右上角開啟「開發人員模式」
  3. 按「載入未封裝項目」，選這個資料夾：
       $ROOT/extension
  4. 打開任一 YouTube 影片，點播放器右下角的「字」

常用指令：./ytsub status | start | stop | restart | logs
────────────────────────────────────────
EOF
