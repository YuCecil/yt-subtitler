#!/bin/zsh
# 字幕助手一鍵安裝／更新。在「終端機」貼上這一行就好：
#   /bin/zsh -c "$(curl -fsSL https://raw.githubusercontent.com/YuCecil/yt-subtitler/main/setup.sh)"
# 會依序：檢查電腦 → 安裝 Homebrew（沒有的話）→ 檢查 Chrome → 下載字幕助手到 ~/yt-subtitler → 執行 install.sh。
# 已經裝過的話，同一行指令會更新到最新版。
# 整份內容包在 main() 裡、最後一行才執行：下載到一半斷線時，不會跑到半截的腳本。

main() {
set -e

REPO=${YTS_REPO:-https://github.com/YuCecil/yt-subtitler.git}
DIR=${YTS_DIR:-$HOME/yt-subtitler}
BRANCH=${YTS_BRANCH:-main}   # 測試新版時可以指定別的分支

step() { print; print -P "%F{cyan}%B【$1】%b%f $2" }
ok()   { print -P "  %F{green}✓%f $1" }
info() { print -P "  %F{yellow}▸%f $1" }
die()  { print; print -P "  %F{red}✗ $1%f"; print; exit 1 }

print -P "%B字幕助手 安裝程式%b"
print "大約需要 5～15 分鐘（看網路速度）。過程中請不要關掉這個視窗。"

# ── 1. 檢查電腦 ──────────────────────────────
step "1/5" "檢查電腦"
[[ $(uname -s) == Darwin ]] || die "只支援 Mac。"
[[ $(uname -m) == arm64 ]] || die "只支援 Apple 晶片（M1、M2、M3、M4…）的 Mac。
    可以在左上角蘋果選單 →「關於這台 Mac」看「晶片」那一欄。"
ok "Apple 晶片的 Mac"

# ── 2. Homebrew（用來安裝 ffmpeg 等工具）───────
step "2/5" "Homebrew（Mac 的工具安裝程式）"
if ! command -v brew >/dev/null; then
  for b in /opt/homebrew/bin/brew /usr/local/bin/brew; do
    [[ -x $b ]] && eval "$($b shellenv)" && break
  done
fi
if command -v brew >/dev/null; then
  ok "已安裝"
else
  info "還沒安裝，現在安裝。"
  info "等一下會要你輸入「這台 Mac 的開機密碼」：輸入時畫面不會顯示任何字，這是正常的，打完按 Enter。"
  info "如果跳出「安裝指令列開發者工具」的視窗，按「安裝」並等它完成。"
  info "畫面出現「Press RETURN/ENTER to continue」時，按一下 Enter。"
  info "最後出現一段英文的「Next steps」說明時不用理它，安裝程式會自己繼續。"
  /bin/bash -c "$(curl -fsSL https://raw.githubusercontent.com/Homebrew/install/HEAD/install.sh)" \
    || die "Homebrew 安裝失敗。可能的原因：
    1. 網路不穩：確認網路正常後，重新貼上同一行指令。
    2. 這個帳號不是管理者：到「系統設定 → 使用者與群組」確認，或改用管理者帳號安裝。"
  eval "$(/opt/homebrew/bin/brew shellenv)"
  # 讓之後打開的終端機也找得到 brew
  if ! grep -qs 'brew shellenv' ~/.zprofile; then
    print 'eval "$(/opt/homebrew/bin/brew shellenv)"' >> ~/.zprofile
  fi
  ok "Homebrew 安裝完成"
fi

# 指令列開發者工具（git 需要）：macOS 大改版後偶爾會失效
if ! { xcode-select -p >/dev/null 2>&1 && git --version >/dev/null 2>&1 }; then
  xcode-select --install 2>/dev/null || true
  die "需要先安裝「指令列開發者工具」：
    畫面應該跳出了一個安裝視窗，按「安裝」並等它完成（約 5～10 分鐘），
    完成後重新貼上同一行安裝指令。"
fi

# ── 3. Chrome ─────────────────────────────────
step "3/5" "Google Chrome"
if [[ -d "/Applications/Google Chrome.app" || -d "$HOME/Applications/Google Chrome.app" ]]; then
  ok "已安裝"
else
  info "找不到 Google Chrome（字幕助手是 Chrome 的擴充功能）。"
  if read -q "ans?  要現在安裝 Chrome 嗎？[y/N] "; then
    print
    brew install --cask google-chrome \
      || die "Chrome 安裝失敗。請到 https://www.google.com/chrome/ 下載安裝，再重新貼上同一行指令。"
    ok "Chrome 安裝完成"
  else
    print; info "跳過。請之後自己到 https://www.google.com/chrome/ 安裝。"
  fi
fi

# ── 4. 下載字幕助手 ──────────────────────────
step "4/5" "下載字幕助手到 $DIR"
if [[ -d $DIR/.git ]]; then
  # 有影片正在產生字幕時不更新：否則程式會在處理到一半時被換掉
  if curl -s -m 2 http://127.0.0.1:8765/health 2>/dev/null | grep -q '"busy": \[{'; then
    die "字幕助手正在幫影片產生字幕。請等它完成後，再重新貼上同一行指令更新。"
  fi
  info "已經下載過，更新到最新版…"
  git -C "$DIR" pull --ff-only origin "$BRANCH" || die "更新失敗。可能的原因：
    1. 網路不穩：確認網路正常後，重新貼上同一行指令。
    2. $DIR 裡的檔案被改過：如果沒有特別修改過，可以把這個資料夾改名（例如加上「-舊」），再重新貼上安裝指令。"
  ok "已更新"
elif [[ -e $DIR ]]; then
  die "$DIR 已經存在，但不是用這個安裝程式下載的。
    請把它改名（例如加上「-舊」）或搬走，再重新貼上安裝指令。"
else
  git clone --depth 1 --branch "$BRANCH" "$REPO" "$DIR" || die "下載失敗。請確認網路正常後，重新貼上同一行指令。"
  ok "下載完成"
fi

# ── 5. 安裝程式本體 ──────────────────────────
step "5/5" "安裝字幕助手"
exec "$DIR/install.sh"
}

main "$@"
