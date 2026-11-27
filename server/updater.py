"""yt-dlp 自動更新。YouTube 常改版，舊版 yt-dlp 會突然不能下載（403、解析失敗），更新通常就好了。

- 啟動伺服器時：距離上次檢查超過 3 天就更新（python updater.py --if-stale，由 start.sh 呼叫）
- 下載失敗時：jobs.py 呼叫 update()，有新版就在沒有工作時重啟伺服器載入新版
- 手動：./ytsub update
"""
import importlib.metadata
import shutil
from pathlib import Path
import subprocess
import sys
import time

from config import SERVER_DIR

STAMP = SERVER_DIR / ".ytdlp-checked"
STALE_DAYS = 3
PACKAGES = ("yt-dlp", "yt-dlp-ejs")  # yt-dlp-ejs：解 YouTube 播放器 JS 用的元件，常跟著一起改


def version():
    return importlib.metadata.version("yt-dlp")


def _installed_version():
    """從新的行程讀版本（目前行程已經載入的舊版不會變）。"""
    out = subprocess.run([sys.executable, "-c", "import importlib.metadata as m; print(m.version('yt-dlp'))"],
                         capture_output=True, text=True)
    return out.stdout.strip() or "?"


def update(timeout=180):
    """更新 yt-dlp，回傳 (舊版, 新版)。失敗會丟 RuntimeError。"""
    uv = shutil.which("uv") or str(Path.home() / ".local/bin/uv")
    before = _installed_version()
    cmd = [uv, "pip", "install", "--quiet", "--python", sys.executable]
    for p in PACKAGES:
        cmd += ["--upgrade-package", p]
    cmd.append("yt-dlp[default]")
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    if r.returncode != 0:
        raise RuntimeError(f"更新 yt-dlp 失敗：{(r.stderr or r.stdout).strip()[:300]}")
    STAMP.write_text(str(int(time.time())))
    return before, _installed_version()


def is_stale():
    try:
        return time.time() - int(STAMP.read_text()) > STALE_DAYS * 86400
    except (OSError, ValueError):
        return True


if __name__ == "__main__":
    if_stale = "--if-stale" in sys.argv
    if if_stale and not is_stale():
        sys.exit(0)
    try:
        old, new = update(timeout=30 if if_stale else 180)
        print(f"[update] yt-dlp {old}" + (f" → {new}" if new != old else "（已是最新版）"), flush=True)
    except Exception as e:
        print(f"[update] {e}", flush=True)
        if not if_stale:
            sys.exit(1)
