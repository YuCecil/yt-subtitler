"""Whisper 原始句子 → 字幕。純邏輯，不碰模型，可以單獨測試，也能拿存下來的原始結果重算。

流程：過濾幻覺 → 移除解碼失控的碎片 → 音樂區段合併成「♪ 音樂 ♪」→ 切成適合字幕的短句。
"""
import difflib
import re

from opencc import OpenCC

import align
import languages

s2t = OpenCC("s2tw")  # 簡體 → 台灣繁體字型（不用 s2twp，避免「圖像→影象」等專有名詞誤轉）

MUSIC_TEXT = "♪ 音樂 ♪"
CJK_RE = re.compile(r"[㐀-鿿]")
NATIVE_RE = {  # 判斷「這句是不是以影片語言為主」用的文字範圍
    "zh": CJK_RE,
    "ja": re.compile(r"[㐀-鿿぀-ヿ]"),
    "ko": re.compile(r"[가-힯]"),
}


# ---------- 單句過濾 ----------
URL_RE = re.compile(r"^\W*(https?://|www\.)?[\w.-]+\.(com|net|org|tw|br|cn|io)(\.\w+)?\W*$", re.I)


def logprob(seg):
    """Whisper 的平均信心。偶爾會是 NaN（解碼數值溢位，內容多半是亂碼），當成極低信心處理；
    NaN 不處理的話，所有「小於門檻」的比較都會是 False，等於繞過全部過濾。"""
    lp = seg.get("avg_logprob", 0)
    return -2.0 if lp != lp else lp


def is_hallucination(seg, prompt="", lang="zh"):
    text = seg["text"].strip()
    if not text or not re.search(r"\w", text):  # 空白或只剩標點
        return True
    if languages.has_foreign_script(text, lang):
        return True
    # 每段都帶提示詞時，Whisper 偶爾會在靜音處把提示詞念出來
    if len(text) >= 6 and text in (prompt or ""):
        return True
    if URL_RE.match(text):  # 「www.gmail.com.br」這類憑空冒出的網址
        return True
    lp = logprob(seg)
    if seg.get("no_speech_prob", 0) > 0.6 and lp < -1.0:
        return True
    if lp < -1.2:  # 實測：課堂播放的影片雜音約 -3.2，正常講課約 -0.1 ~ -0.3
        return True
    if seg.get("compression_ratio", 0) > 2.6:  # 同一句話鬼打牆重複
        return True
    p = languages.profile(lang)
    low = (s2t.convert(text) if lang == "zh" else text).lower()  # 原始結果可能是簡體，比對前先轉繁體
    if any(j in low for j in p.junk_strong):
        return True
    # 弱特徵：正常講課也可能出現的詞（例如「字幕」），只在短句時才判定為幻覺
    native = NATIVE_RE.get(lang)
    limit = p.weak_limit if native and native.search(text) else 40  # 例：中文 12 字、英文 40 字元以內
    return len(text) < limit and any(j in low for j in p.junk_weak)


# ---------- 解碼失控的區段 ----------

def _runs(items, pred, max_gap):
    """找出連續（彼此間隔 < max_gap 秒）都符合 pred 的區段，回傳 [(起, 迄)] 索引範圍。"""
    runs, start = [], None
    for i, s in enumerate(items):
        ok = pred(s) and (start is None or s["start"] - items[i - 1]["end"] < max_gap)
        if ok and start is None:
            start = i
        elif not ok and start is not None:
            runs.append((start, i))
            start = i if pred(s) else None
    if start is not None:
        runs.append((start, len(items)))
    return runs


def drop_derailed(raw, lang):
    """移除解碼失控的區段（課堂中播放影片、雜音、切換畫面時 Whisper 吐出的碎片）：
    - 連續 3 句以上、每句只有 1~2 個字的碎片（「那 / 我 / 這邊 / 我 / 這邊」）
    - 連續 3 句以上不是影片語言的句子（例如中文課裡的英文亂碼），且信心偏低或長度近乎 0 秒
    只用在中日韓這類「外語句子很容易分辨」的語言。"""
    native = NATIVE_RE.get(lang)
    if native is None:
        return raw
    drop = set()
    tiny = lambda s: len(re.sub(r"[\W_]", "", s["text"])) <= 2
    for a, b in _runs(raw, tiny, 3.0):
        if b - a >= 3:
            drop.update(range(a, b))

    def foreign(s):
        t = s["text"].strip()
        n_native = len(native.findall(t))
        very_low = logprob(s) < -0.6
        if n_native > 6 or (n_native > 2 and not very_low):  # 以影片語言為主的句子不動
            return False
        low = very_low or (s["end"] - s["start"]) < 0.15
        return len(re.findall(r"[A-Za-z]+", t)) >= 2 and low

    for a, b in _runs(raw, foreign, 5.0):
        if b - a >= 3:
            drop.update(range(a, b))
    return [s for i, s in enumerate(raw) if i not in drop]


# ---------- 音樂 ----------
# Whisper 辨識歌曲時信心明顯偏低。實測（TAICA 直播課）：
#   講課 avg_logprob 中位數約 -0.17、單句最低約 -0.31；歌曲中位數約 -0.70。
# 用 60 秒視窗中位數找低信心句子，再要求「低信心句子加總」連續超過 90 秒才算音樂，
# 避免講課中偶爾一段聽不清楚（實測誤判的都在 50 秒以內）就被當成音樂。
MUSIC_WINDOW = 60.0
MUSIC_WINDOW_LOGPROB = -0.45
MUSIC_SEG_LOGPROB = -0.35
MUSIC_MERGE_GAP = 60.0
MUSIC_MIN_SPAN = 90.0
# 第二道確認：收音差的講課也可能信心偏低（實測 API 示範段中位數 -0.51），
# 但歌曲還有兩個講課沒有的特徵（實測：歌曲 -0.77 ~ -0.82、重複 0.50 ~ 0.56；講課 0.06 ~ 0.16）
MUSIC_SPAN_LOGPROB = -0.65   # 整段信心中位數低於這個，或
MUSIC_SPAN_REPEAT = 0.35     # 整段有這個比例以上的句子跟別句幾乎一樣（副歌、同一首歌重播）


def _repeat_ratio(texts):
    """有多少比例的句子跟區段內另一句幾乎一樣（歌詞的副歌、重播）。"""
    norm = [t for t in (re.sub(r"[\W_]", "", x.lower()) for x in texts) if len(t) >= 4]
    if not norm:
        return 0.0
    hit = sum(1 for i, t in enumerate(norm)
              if any(j != i and difflib.SequenceMatcher(None, t, u).ratio() > 0.7 for j, u in enumerate(norm)))
    return hit / len(norm)


def _looks_like_song(raw, a, b):
    inside = [s for s in raw if a <= s["start"] <= b]
    lps = sorted(logprob(s) for s in inside)
    if not lps:
        return False
    return lps[len(lps) // 2] < MUSIC_SPAN_LOGPROB or _repeat_ratio([s["text"] for s in inside]) >= MUSIC_SPAN_REPEAT


def detect_music(raw):
    mids = [(s["start"] + s["end"]) / 2 for s in raw]
    flags = []
    for i, s in enumerate(raw):
        lp = logprob(s) if "avg_logprob" in s else None
        if lp is None or lp >= MUSIC_SEG_LOGPROB:
            flags.append(False)
            continue
        near = sorted(logprob(r) for r, m in zip(raw, mids) if abs(m - mids[i]) <= MUSIC_WINDOW / 2)
        flags.append(near[len(near) // 2] < MUSIC_WINDOW_LOGPROB)

    spans, cur = [], None
    for s, flag in zip(raw, flags):
        if not flag:
            continue
        if cur and s["start"] - cur[1] < MUSIC_MERGE_GAP:
            cur[1] = s["end"]
            cur[2] += s["end"] - s["start"]
        else:
            cur = [s["start"], s["end"], s["end"] - s["start"]]
            spans.append(cur)
    spans = [sp for sp in spans if sp[2] >= MUSIC_MIN_SPAN and _looks_like_song(raw, sp[0], sp[1])]
    # 區段內信心較高的零星句子（歌詞偶爾聽得清楚）也一併算進音樂
    return [any(a <= m <= b for a, b, _ in spans) for m in mids]


# ---------- 斷句 ----------
PUNCT = "，。！？、；：,.!?;:"


def _convert(lang):
    return s2t.convert if lang == "zh" else (lambda t: t)


def split_segment(seg, lang="zh"):
    """用詞級時間戳把長句切成適合字幕的短句（優先在標點或詞界處斷）。"""
    p = languages.profile(lang)
    conv = _convert(lang)
    words = seg.get("words") or []
    if not words:
        text = languages.squash_cjk_spaces(conv(seg["text"].strip()), lang)
        st = max(0.0, round(seg["start"], 2))
        return [{"start": st, "end": max(round(seg["end"], 2), round(st + 0.01, 2)), "text": text}]
    if lang in languages.SQUASH_SPACE_LANGS:
        # 舊的原始結果可能帶有中文字間空白：去掉詞前空白，避免被當成斷句點、也不留在字幕裡
        fixed = []
        for i, w in enumerate(words):
            prev = words[i - 1]["word"] if i else ""
            word = w["word"]
            if prev and languages.squash_cjk_spaces(prev[-1:] + word, lang) != prev[-1:] + word:
                word = word.lstrip()
            fixed.append({**w, "word": word})
        words = fixed
    out, buf, start = [], "", None

    def flush(end):
        nonlocal buf, start
        text = languages.squash_cjk_spaces(conv(buf.strip()), lang)
        if text:
            out.append({"start": round(start, 2), "end": round(end, 2), "text": text})
        buf, start = "", None

    def is_en(c):
        return c.isascii() and c.isalnum()

    def glued(a, b):
        """b 緊接在 a 後面、中間沒有空白，而且兩邊都是英文字母：是同一個英文單字的碎片（Whisper 會把 Harness 吐成 H＋arness）。"""
        return bool(a) and bool(b) and not b[:1].isspace() and is_en(a.rstrip()[-1:]) and is_en(b[:1])

    def next_unit(i):
        """從 words[i] 開始、黏在一起的英文單字碎片合起來的長度（不是英文時就是 words[i] 本身）。"""
        j, n = i, len(words[i]["word"])
        while j + 1 < len(words) and glued(words[j]["word"], words[j + 1]["word"]):
            j += 1
            n += len(words[j]["word"])
        return n

    # 中文：jieba 詞首位置（在 words 串起來的文字裡的位置），讓「快超過上限」時只在詞界提前斷
    word_starts = align.zh_word_starts("".join(w["word"] for w in words)) if lang == "zh" else None
    pos = 0
    for i, w in enumerate(words):
        if start is None:
            start = w["start"]
        buf += w["word"]
        pos += len(w["word"])
        nxt = words[i + 1]["word"] if i + 1 < len(words) else ""
        n = len(buf.strip())
        x, y = buf.rstrip()[-1:], nxt.lstrip()[:1]
        if glued(buf, nxt):
            continue  # 絕不切在同一個英文單字中間
        # 中文／日文句裡的空白只有在不是「英文 英文」之間時才算斷點（避免「all／in」「g／t a」）
        en_pair = not p.spaced and is_en(x) and is_en(y)
        at_break = x in PUNCT or (nxt.startswith(" ") and not en_pair)
        # 再接下一個詞（英文算整個單字）就會超過單行上限：已達 soft 就先在這裡斷，不讓行撐過 hard。
        # 下一個是標點時不斷（行首不放標點）；中文只在 jieba 詞界斷（避免切在詞中間）
        overflow = (nxt and n >= p.soft and re.match(r"\w", y) and n + next_unit(i + 1) > p.hard
                    and (not p.spaced or nxt.startswith(" "))
                    and (is_en(y) or word_starts is None or pos in word_starts))
        # 有空白分詞的語言只在詞界斷，避免把單字切開
        if (n >= p.hard and (not p.spaced or at_break or not nxt)) or (n >= p.soft and at_break) or overflow:
            flush(w["end"])
    if buf.strip():
        flush(words[-1]["end"])
    return _positive_durations(out, seg, p.spaced)


def _positive_durations(out, seg, spaced=False):
    """Whisper 偶爾給 0 秒長的字，切完後某行可能 start == end（播放器上看不到）。
    在整句的時間範圍內，保證每行至少 0.01 秒、而且不和前後行重疊；整句時間不夠分時，把 0 秒行併進前一行。"""
    if not out or all(x["end"] > x["start"] for x in out):
        return out
    lo = max(0.0, min(round(seg["start"], 2), out[0]["start"]))
    hi = max(round(seg["end"], 2), out[-1]["end"], round(lo + 0.01, 2))  # 整句 0 秒時往後延 0.01 秒，不往前扣
    while len(out) > 1 and round((hi - lo) * 100) < len(out):
        k = next((i for i, x in enumerate(out) if x["end"] <= x["start"]), len(out) - 1)
        k = max(k, 1)
        prev = out[k - 1]
        sep = " " if spaced and out[k]["text"][:1] not in PUNCT else ""
        prev["text"] = prev["text"] + sep + out[k]["text"]
        prev["end"] = max(prev["end"], out[k]["end"])
        del out[k]
    t = lo
    for x in out:  # 往後：不早於前一行結束，且至少 0.01 秒
        x["start"] = round(max(x["start"], t), 2)
        x["end"] = round(max(x["end"], x["start"] + 0.01), 2)
        t = x["end"]
    limit = hi
    for x in reversed(out):  # 往前：壓回整句結束之前
        x["end"] = round(min(x["end"], limit), 2)
        x["start"] = round(min(x["start"], x["end"] - 0.01), 2)
        limit = x["start"]
    return out


# ---------- 整體 ----------

def postprocess(raw, prompt, lang, log=print):
    """raw：Whisper 原始句子（已做過單句過濾）。回傳字幕句子列表。"""
    # 先判斷音樂再清碎片：歌詞多半是低信心的外語句子，先清碎片會把歌詞刪掉，音樂段就認不出來了
    music = detect_music(raw)
    if any(music):
        log(f"[music] {sum(music)} 句判定為音樂")
    speech = [s for s, m in zip(raw, music) if not m]
    kept = {id(s) for s in drop_derailed(speech, lang)}
    if len(kept) < len(speech):
        log(f"[derail] 移除 {len(speech) - len(kept)} 句解碼失控的碎片")
    pairs = [(s, m) for s, m in zip(raw, music) if m or id(s) in kept]

    segs = []
    for s, is_music in pairs:
        if is_music:
            # 連續的音樂段合併成一條，取代聽不清楚的歌詞亂碼
            if segs and segs[-1].get("music") and s["start"] - segs[-1]["end"] < MUSIC_MERGE_GAP:
                segs[-1]["end"] = round(s["end"], 2)
            else:
                segs.append({"start": round(s["start"], 2), "end": round(s["end"], 2), "text": MUSIC_TEXT, "music": True})
            continue
        # 切句後再過濾一次：幻覺句可能黏在正常句子後面，整段太長時第一次沒被濾掉
        segs.extend(x for x in split_segment(s, lang) if not is_hallucination(x, prompt, lang))
    return segs
