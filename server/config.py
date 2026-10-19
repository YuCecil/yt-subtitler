"""設定：路徑、環境變數、常數。其他模組都從這裡拿設定。"""
import os
import shutil
from pathlib import Path

SERVER_DIR = Path(__file__).resolve().parent
ROOT = SERVER_DIR.parent
CACHE = ROOT / "cache"
CACHE.mkdir(exist_ok=True)


def _load_env():
    """讀取 server/.env（放 OPENAI_API_KEY 等設定，不進版控）。已存在的環境變數優先。"""
    env = SERVER_DIR / ".env"
    if not env.exists():
        return
    for line in env.read_text().splitlines():
        if "=" in line and not line.lstrip().startswith("#"):
            k, v = line.split("=", 1)
            os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


_load_env()

# yt-dlp 需要 deno 解 YouTube 的 JS；背景服務（LaunchAgent）啟動時 PATH 不含 Homebrew
os.environ["PATH"] = "/opt/homebrew/bin:/usr/local/bin:" + os.environ.get("PATH", "")

HOST, PORT = "127.0.0.1", 8765  # 擴充功能寫死連這個位址

MODELS = {
    "fast": os.environ.get("YTS_MODEL", "mlx-community/whisper-large-v3-turbo"),
    "accurate": "mlx-community/whisper-large-v3-mlx",  # 完整版，慢 3~4 倍；實測不一定比較準
}

FFMPEG = shutil.which("ffmpeg") or "/opt/homebrew/bin/ffmpeg"
FFPROBE = shutil.which("ffprobe") or "/opt/homebrew/bin/ffprobe"

# 降噪：去低頻嗡嗡聲與高頻嘶聲、FFT 降噪、動態音量正規化（拉高小聲的講者）
AUDIO_FILTER = "highpass=f=80,lowpass=f=8000,afftdn=nf=-25,dynaudnorm=f=150:g=15"

MAX_DURATION_HOURS = 6  # 超過就拒絕，避免誤丟 24 小時直播存檔把電腦燒一整晚
