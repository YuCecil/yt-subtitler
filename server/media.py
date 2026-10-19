"""YouTube 音訊下載與前處理。"""
import subprocess
from pathlib import Path

import yt_dlp

from config import AUDIO_FILTER, FFMPEG, FFPROBE, MAX_DURATION_HOURS
from errors import Cancelled, DownloadFailed, UserError


def watch_url(vid):
    return f"https://www.youtube.com/watch?v={vid}"


def fetch_info(vid):
    with yt_dlp.YoutubeDL({"quiet": True, "skip_download": True, "noprogress": True}) as ydl:
        return ydl.extract_info(watch_url(vid), download=False)


def friendly_error(e):
    """把 yt-dlp 的英文錯誤轉成看得懂的說明。"""
    msg = str(e)
    rules = [
        ("Private video", "這是私人影片，無法下載"),
        ("members-only", "這是頻道會員限定影片，無法下載"),
        ("Join this channel", "這是頻道會員限定影片，無法下載"),
        ("Sign in to confirm your age", "這部影片有年齡限制，需要登入才能看，無法下載"),
        ("Video unavailable", "影片無法播放（可能已刪除或有地區限制）"),
        ("This live event will begin", "直播還沒開始"),
        ("HTTP Error 403", "YouTube 拒絕下載（403），稍後再試一次"),
        ("timed out", "網路逾時，請確認網路後再試"),
    ]
    for key, text in rules:
        if key.lower() in msg.lower():
            return text
    return msg[:300]


def check_downloadable(info):
    status = info.get("live_status")
    if status in ("is_live", "is_upcoming") or info.get("is_live"):
        raise UserError("這是正在進行或尚未開始的直播，等直播結束、有存檔後再產生字幕")
    dur = info.get("duration") or 0
    if dur > MAX_DURATION_HOURS * 3600:
        raise UserError(f"影片長達 {dur / 3600:.1f} 小時，超過上限 {MAX_DURATION_HOURS} 小時")


def audio_duration(path):
    out = subprocess.run([FFPROBE, "-v", "error", "-show_entries", "format=duration",
                          "-of", "default=nw=1:nk=1", str(path)], capture_output=True, text=True)
    try:
        return float(out.stdout.strip())
    except ValueError:
        return 0.0


def download_audio(vid, workdir, on_progress=None, on_retry=None, check_cancel=lambda: None, attempts=3):
    """下載音訊，回傳 (檔案路徑, 影片資訊)。
    直播錄影常遇到逾時或 403（下載網址過期），所以失敗或檔案不完整就整個重抓。
    on_progress(比例) 可以丟出 Cancelled 中止下載；yt-dlp 可能把它包成自己的錯誤，
    所以下載失敗後都再呼叫 check_cancel() 確認是不是被取消。"""
    def hook(d):
        if d.get("status") == "downloading" and on_progress:
            total = d.get("total_bytes") or d.get("total_bytes_estimate") or 0
            on_progress(d.get("downloaded_bytes", 0) / total if total else 0.0)

    opts = {
        "format": "bestaudio/best",
        "outtmpl": str(Path(workdir) / "audio.%(ext)s"),
        "quiet": True,
        "noprogress": True,
        "progress_hooks": [hook],
        "ffmpeg_location": FFMPEG,
        "socket_timeout": 60,
        "retries": 10,
        "fragment_retries": 10,
        "overwrites": True,
    }
    last_err = None
    for i in range(1, attempts + 1):
        if i > 1:
            if on_retry:
                on_retry(i)
            for f in Path(workdir).glob("audio.*"):
                f.unlink()
        try:
            # 每次都重新解析：403 多半是下載網址過期，重新解析會拿到新網址
            with yt_dlp.YoutubeDL(opts) as ydl:
                info = ydl.extract_info(watch_url(vid), download=False)
                check_downloadable(info)  # 先檢查，避免直播被當成無限長的檔案一直錄
                info = ydl.process_ie_result(info, download=True)
                path = ydl.prepare_filename(info)
            expected, got = info.get("duration") or 0, audio_duration(path)
            # 下載中斷時檔案可能只有一部分，轉出來的字幕會只剩前段
            if expected and got < expected * 0.98:
                raise RuntimeError(f"音訊不完整：只有 {got / 60:.0f} 分鐘，影片有 {expected / 60:.0f} 分鐘")
            return path, info
        except (UserError, Cancelled):
            raise
        except yt_dlp.utils.DownloadError as e:
            check_cancel()
            text = friendly_error(e)
            # 私人、會員限定、已刪除這類重試也沒用
            if text != str(e)[:300] and "稍後再試" not in text and "逾時" not in text:
                raise UserError(text) from e
            last_err = e
        except Exception as e:
            check_cancel()
            last_err = e
        print(f"[download] {vid} 第 {i} 次失敗：{str(last_err)[:200]}", flush=True)
    raise DownloadFailed(f"下載失敗（已重試 {attempts} 次）：{friendly_error(last_err)}")


def clean_audio(src, workdir):
    dst = str(Path(workdir) / "clean.wav")
    subprocess.run([FFMPEG, "-y", "-loglevel", "error", "-i", str(src), "-af", AUDIO_FILTER,
                    "-ac", "1", "-ar", "16000", dst], check=True)
    return dst
