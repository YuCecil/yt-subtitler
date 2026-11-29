"""純邏輯文字斷句與 Whisper 詞級時間軸對齊（不碰 GPU，便於單元測試）。"""
import bisect
import difflib
import re

from opencc import OpenCC

import languages

_CC = OpenCC("s2tw")
_NON_WORD_RE = re.compile(r"[\W_]+")
_MAJOR_SPLIT_RE = re.compile(r"(?<=[。！？!?；;])\s*|(?<=\.)\s+")
_MINOR_SPLIT_RE = re.compile(r"(?<=[，,、：:])\s*")


def norm_chars(text: str, lang: str = "zh") -> str:
    """保留所有 Unicode 文數字元（支援中日韓英泰俄等所有語種），中文統一轉台灣繁體字型。"""
    t = text or ""
    if lang == "zh":
        t = _CC.convert(t)
    return _NON_WORD_RE.sub("", t).lower()


def split_qwen_text(text: str, lang: str = "zh") -> list[str]:
    """將 Qwen3-ASR 輸出的長文依標點切句。沒有標點的長句保留原長，由 split_by_pauses() 處理。"""
    text = re.sub(r"\s+", " ", (text or "").strip())
    if not text:
        return []
    p = languages.profile(lang)
    if lang == "zh":
        text = _CC.convert(text)
    text = languages.squash_cjk_spaces(text, lang)

    # 先依句號/問號/驚嘆號切開，過長再依逗號切，仍過長則依軟硬上限切
    chunks: list[str] = []
    for sent in _MAJOR_SPLIT_RE.split(text):
        sent = sent.strip()
        if not sent:
            continue
        if len(sent) <= p.hard:
            chunks.append(sent)
            continue
        buf = ""
        for sub in _MINOR_SPLIT_RE.split(sent):
            sub = sub.strip()
            if not sub:
                continue
            joiner = " " if (p.spaced and buf) else ""
            if buf and len(buf) + len(joiner) + len(sub) > p.hard:
                chunks.append(buf)
                buf = sub
            else:
                buf = f"{buf}{joiner}{sub}" if buf else sub
        if buf:
            chunks.append(buf)

    # 沒有標點的超長句不在這裡依字數硬切（會切在詞中間），留給對齊後 split_by_pauses() 依實際停頓斷句
    out = chunks

    # 合併過短的孤立碎片（例如單一字或標點）到前一句（不超過 p.hard）
    merged: list[str] = []
    for c in out:
        if merged and len(norm_chars(c, lang)) <= 1 and len(merged[-1]) + len(c) <= p.hard:
            merged[-1] += c
        else:
            merged.append(c)
    return [m for m in merged if norm_chars(m, lang)]


def _extract_whisper_char_timeline(w_segments: list[dict], dur: float, lang: str = "zh"):
    """攤平成逐字時間軸。heads[i]：0 = 詞中間；1 = Whisper 詞首（詞界）；2 = Whisper 句首（Whisper 自己斷句的位置）。"""
    chars, starts, ends, heads = [], [], [], []
    for seg in w_segments:
        items = seg.get("words") or [{"word": seg.get("text", ""), "start": seg["start"], "end": seg["end"]}]
        first = True
        for w in items:
            w_text = norm_chars(w.get("word") or "", lang)
            if not w_text:
                continue
            ws = max(0.0, min(float(w.get("start", seg["start"])), dur))
            we = max(ws, min(float(w.get("end", seg["end"])), dur))
            step = (we - ws) / len(w_text)
            for i, ch in enumerate(w_text):
                chars.append(ch)
                starts.append(ws + i * step)
                ends.append(ws + (i + 1) * step)
                heads.append((2 if first else 1) if i == 0 else 0)
            first = False
    return "".join(chars), starts, ends, heads


def make_words(text: str, st: float, ed: float) -> list[dict]:
    """將對齊後的句級時間均分給字元/詞，讓下游 postprocess.split_segment 可無縫相容。"""
    toks = re.findall(r"\s*[A-Za-z0-9']+|\s*.", text)
    if not toks:
        return []
    step = max(0.0, ed - st) / len(toks)
    return [
        {"word": tok, "start": round(st + i * step, 3), "end": round(st + (i + 1) * step, 3)}
        for i, tok in enumerate(toks)
    ]


MIN_SEG = 0.15  # 對齊後每句最短顯示秒數
CHAR_SEC = 0.22  # 沒有錨點可內插時，假設每個字約 0.22 秒（一般講話速度）
LONG_GAP = 8.0   # 同一句內兩個錨點相隔超過這麼多秒（長靜音、音樂間奏）就拆成不同句

# Qwen3-ASR 不提供逐句信心值，對齊後的句子一律給這個「高信心」值。
# 下游耦合：postprocess.is_hallucination（lp < -1.2 整句丟棄）與 detect_music（lp < -0.35 才可能算音樂）
# 都會讀 avg_logprob；改這個值會讓 Qwen 句子被誤刪或誤判成音樂。音樂改由 replace_music_spans() 處理。
QWEN_LOGPROB = -0.1


def _joiner(lang: str) -> str:
    return " " if languages.profile(lang).spaced else ""


def _finalize_aligned(aligned: list[dict], max_end: float, lang: str = "zh", min_start: float = 0.0) -> list[dict]:
    """保證時間軸單調無重疊、每句都落在 [min_start, max_end] 內，並同步生成 words。

    時間不夠分時（例如段落尾端擠了多句），把放不下的句子文字併進前一句，絕不丟字、也不超出段落邊界。"""
    if not aligned:
        return []
    segs = [dict(s) for s in aligned]
    # 第一輪（往後）：重疊時取中點分開，並保證每句有正長度
    for i in range(1, len(segs)):
        p, c = segs[i - 1], segs[i]
        if c["start"] < p["end"]:
            mid = round((p["end"] + c["start"]) / 2, 2)
            p["end"] = round(max(p["start"] + 0.1, mid), 2)
            c["start"] = p["end"]
        if c["end"] <= c["start"]:
            c["end"] = round(c["start"] + 0.3, 2)
    # 第二輪（往前）：從段落結尾往回收，超出邊界的部分壓回來；壓不下就併句
    sep = _joiner(lang)
    limit = max_end
    i = len(segs) - 1
    while i >= 0:
        s = segs[i]
        s["end"] = round(min(s["end"], limit), 2)
        s["start"] = round(max(min_start, min(s["start"], s["end"] - MIN_SEG)), 2)
        if i > 0 and s["start"] < segs[i - 1]["start"] + MIN_SEG:
            prev = segs[i - 1]
            prev["text"] = prev["text"].rstrip() + sep + s["text"].lstrip()
            prev["end"] = s["end"]
            if prev.get("words") and s.get("words"):
                sw = [dict(w) for w in s["words"]]
                sw[0]["word"] = sep + sw[0]["word"].lstrip()  # 和文字一樣補上分隔空白，否則會黏成「one.And」
                prev["words"] = prev["words"] + sw
            else:
                prev["words"] = None
            limit = s["end"]
            del segs[i]
            i -= 1
            continue
        limit = s["start"]
        i -= 1
    for s in segs:
        s["end"] = max(s["end"], s["start"])  # 極短段落（< MIN_SEG）時允許短於 MIN_SEG，但不倒退
    return [
        {
            "start": s["start"],
            "end": s["end"],
            "text": s["text"],
            "avg_logprob": QWEN_LOGPROB,
            "words": _fit_words(s.get("words"), s["start"], s["end"]) or make_words(s["text"], s["start"], s["end"]),
        }
        for s in segs
    ]


def _fit_words(words, st: float, ed: float):
    """把詞級時間夾進 [st, ed]：起點單調、每個詞的結束不晚於下一個詞的開始（詞與詞之間不重疊）。
    沒有 words 時回傳 None（呼叫端改用均分）。"""
    if not words:
        return None
    out, t = [], st
    for w in words:
        ws = min(max(float(w["start"]), t), ed)
        out.append({**w, "start": ws, "end": min(max(float(w["end"]), ws), ed)})
        t = ws
    out[0]["start"] = st
    out[-1]["end"] = ed
    for cur, nxt in zip(out, out[1:]):
        cur["end"] = max(cur["start"], min(cur["end"], nxt["start"]))
    for w in out:
        w["start"], w["end"] = round(w["start"], 3), round(w["end"], 3)
    return out


_TOKEN_RE = re.compile(r"\s*[A-Za-z0-9']+|\s*.")


def _token_words(text: str, char_st: list[float], char_ed: list[float], lang: str, heads=None):
    """依每個「正規化字元」的實際時間，組出原文每個詞元的時間（保留講者真實停頓）。

    heads[i]：1 = 第 i 個字是 Whisper 詞首、2 = Whisper 句首；詞元標上 "head" 供 split_by_pauses 優先在這些位置切。
    逐詞元正規化的字數偶爾和整句正規化不同（例如某些字 lower() 後變長）：超出時夾在最後一個字，不整句放棄。"""
    n_chars = len(char_st)
    if not n_chars:
        return None
    words, pos = [], 0
    for tok in _TOKEN_RE.findall(text):
        n = len(norm_chars(tok, lang))
        if n == 0:  # 標點、空白：零長度，貼在前一個字後面
            t = char_ed[min(pos, n_chars) - 1] if pos else char_st[0]
            words.append({"word": tok, "start": t, "end": t})
            continue
        a, b = min(pos, n_chars - 1), min(pos + n - 1, n_chars - 1)
        w = {"word": tok, "start": char_st[a], "end": char_ed[b]}
        if heads and pos < len(heads) and heads[pos]:
            w["head"] = heads[pos]
        words.append(w)
        pos += n
    return words


# ---------- 中文斷詞（避免把「股票」切成「股／票」） ----------
_T2S = OpenCC("t2s")
_jieba = None


def _load_jieba():
    """延遲載入 jieba（約 1 秒）；未安裝時回傳 False，斷句退回只看停頓與 Whisper 詞界。"""
    global _jieba
    if _jieba is None:
        try:
            import logging
            import warnings
            with warnings.catch_warnings():  # jieba 0.42 的舊式正規式寫法會在載入時噴 SyntaxWarning，無害
                warnings.simplefilter("ignore", SyntaxWarning)
                import jieba
            jieba.setLogLevel(logging.WARNING)
            jieba.initialize()
            _jieba = jieba
        except Exception as e:  # noqa: BLE001
            print(f"[align] 無法載入 jieba（{e}），中文斷句退回只看停頓，可能切在詞中間；"
                  f"請執行 ./install.sh 或 uv pip install -r server/requirements.txt", flush=True)
            _jieba = False
    return _jieba


def zh_word_starts(text: str):
    """中文斷詞後，每個詞開頭的字元位置集合（不含 0）。jieba 不可用或轉簡體後長度不同時回傳 None。

    用簡體斷詞：jieba 詞典以簡體為主，繁體輸入會斷錯（實測「綠不買紅」被當成一個詞）。"""
    jb = _load_jieba()
    if not jb:
        return None
    simp = _T2S.convert(text)
    if len(simp) != len(text):
        return None
    starts, pos = set(), 0
    for tok in jb.cut(simp, HMM=True):
        if pos:
            starts.add(pos)
        pos += len(tok)
    return starts


_PUNCT_END = "，。！？、；：,.!?;:"

# split_by_pauses 的切點分數（經驗值，依一部快速口語綜藝影片調整；改動前請用真實影片比對）
PAUSE_W = 1.0          # 每秒實際停頓
PUNCT_BONUS = 0.5      # 切在標點後
WHISPER_SENT_BONUS = 0.4   # 下一個字是 Whisper 句首（Whisper 自己斷句的位置）
WHISPER_WORD_BONUS = 0.15  # 下一個字是 Whisper 詞首
MID_WORD_PENALTY = 1.0     # 中文：切在 jieba 詞的中間（除非停頓超過約 1 秒，否則不會選）
LENGTH_PENALTY = 0.02      # 每偏離目標行長 1 字（目標 = (soft+hard)/2，避免同分時一律塞滿）
_MIN_PIECE = 0.3           # 切出來的每行最少顯示秒數


def _ascii_pair(a: str, b: str) -> bool:
    """兩個詞元交界處都是英數（例如 Qwen 輸出的「g t a」「all in」）：在中文／日文句中不該從這裡切開。"""
    x, y = a.rstrip()[-1:], b.lstrip()[:1]
    return bool(x and y and x.isascii() and x.isalnum() and y.isascii() and y.isalnum())


def split_by_pauses(segs: list[dict], lang: str = "zh") -> list[dict]:
    """超過單行上限（p.hard）的句子，在 [soft, hard] 字數範圍內挑分數最高的位置切開，重複到每行都不超過上限。

    分數 = 實際停頓秒數 + 標點／Whisper 句首／詞首加分 − 中文切斷詞扣分 − 偏離目標行長扣分（權重見上方常數）。
    有空白分詞的語言只在空白處切。文字一字不少，時間單調、不重疊。"""
    p = languages.profile(lang)
    target = (p.soft + p.hard) / 2
    out = []
    for s in segs:
        words = s.get("words") or []
        if len(s["text"]) <= p.hard or len(words) < 2:
            out.append(s)
            continue
        toks = [w["word"] for w in words]
        prefix = [0]
        for t in toks:
            prefix.append(prefix[-1] + len(t))
        lead = [len(t) - len(t.lstrip()) for t in toks]
        seg_len = lambda i, j: prefix[j + 1] - prefix[i] - lead[i]  # words[i..j] 去掉開頭空白後的字數
        cut_ok = zh_word_starts("".join(toks)) if lang == "zh" else None

        pieces, i = [], 0
        while i < len(words):
            rest = seg_len(i, len(words) - 1)
            if rest <= p.hard:
                pieces.append((i, len(words) - 1))
                break
            best_j, best_score, last_ok, last_space = None, None, None, None
            for j in range(i, len(words) - 1):
                n = seg_len(i, j)
                zero_next = not norm_chars(toks[j + 1], lang)
                if n > p.hard:
                    break
                if zero_next:
                    continue  # 下一行不可以標點、泰文聲調等零長度詞元開頭
                last_ok = j
                if p.spaced and not lead[j + 1]:
                    continue  # 不切在單字中間
                last_space = j
                if n < p.soft or rest - n < p.soft // 2:
                    continue  # 太短，或會留下孤立的尾巴
                score = (PAUSE_W * max(0.0, words[j + 1]["start"] - words[j]["end"])
                         + (PUNCT_BONUS if toks[j].rstrip()[-1:] in _PUNCT_END else 0.0)
                         + {2: WHISPER_SENT_BONUS, 1: WHISPER_WORD_BONUS}.get(words[j + 1].get("head"), 0.0)
                         - (MID_WORD_PENALTY if cut_ok is not None and prefix[j + 1] not in cut_ok else 0.0)
                         - (MID_WORD_PENALTY if not p.spaced and _ascii_pair(toks[j], toks[j + 1]) else 0.0)
                         - LENGTH_PENALTY * abs(n - target))
                if best_score is None or score > best_score:
                    best_j, best_score = j, score
            j = next(x for x in (best_j, last_space, last_ok, i) if x is not None)
            # 緊跟在後的標點／泰文聲調等零長度詞元一律掛在這行尾巴（單一個詞就超過上限時也一樣），不掉到下一行開頭
            while j + 1 < len(words) and not norm_chars(toks[j + 1], lang):
                j += 1
            pieces.append((i, j))
            i = j + 1

        # 每行時間：取該行第一個字的開始；結束不可超過下一行開頭
        spans = []
        for k, (i0, i1) in enumerate(pieces):
            st = s["start"] if k == 0 else words[i0]["start"]
            ed = s["end"] if k == len(pieces) - 1 else max(st, min(words[i1]["end"], words[i1 + 1]["start"]))
            spans.append([st, ed])
        # 字的時間被長靜音保護等擠成零長度時，某行可能幾乎沒有時間：改依字數比例重新分配整句時間
        if any(ed - st < _MIN_PIECE for st, ed in spans) and s["end"] > s["start"]:
            c0, c1 = round(s["start"] * 100), round(s["end"] * 100)  # 以 0.01 秒為單位，四捨五入後也不會變成 0 秒
            k = max(1, min(len(pieces), c1 - c0))
            while len(pieces) > k:  # 時間短到每行分不到 0.01 秒：把最短的相鄰兩行合併
                m = min(range(len(pieces) - 1), key=lambda x: seg_len(pieces[x][0], pieces[x + 1][1]))
                pieces[m:m + 2] = [(pieces[m][0], pieces[m + 1][1])]
            total = sum(seg_len(i0, i1) for i0, i1 in pieces) or 1
            spans, acc, b = [], 0, c0
            for x, (i0, i1) in enumerate(pieces):
                acc += seg_len(i0, i1)
                nb = c1 if x == len(pieces) - 1 else round(c0 + (c1 - c0) * acc / total)
                nb = min(max(nb, b + 1), c1 - (len(pieces) - 1 - x))
                spans.append([b / 100, nb / 100])
                b = nb
        for (i0, i1), (st, ed) in zip(pieces, spans):
            ws = [dict(w) for w in words[i0:i1 + 1]]
            ws[0]["word"] = ws[0]["word"].lstrip()
            out.append({**s, "start": round(st, 2), "end": round(ed, 2),
                        "text": "".join(w["word"] for w in ws).strip(), "words": _fit_words(ws, st, ed)})
    return out


def _proportional_fallback(texts, spans, total_c, dur, offset, lang="zh") -> list[dict]:
    """當 Whisper 沒有足夠錨點時，按字數比例分配時間並保持單調無重疊。"""
    aligned = []
    denom = max(1, total_c)
    for t, (s_idx, e_idx) in zip(texts, spans):
        if e_idx <= s_idx:
            continue
        st = round(offset + dur * (s_idx / denom), 2)
        ed = round(offset + dur * (e_idx / denom), 2)
        aligned.append({"start": st, "end": max(st + 0.1, ed), "text": t})
    return split_by_pauses(_finalize_aligned(aligned, offset + dur, lang, min_start=offset), lang)


def append_monotonic(merged: list[dict], segs: list[dict]) -> list[dict]:
    """把新的一批句子接到 merged 後面，保證時間單調無重疊；絕不丟句（只調整時間並重算 words）。"""
    for s in segs:
        s = dict(s)
        if merged and s["start"] < merged[-1]["end"]:
            prev = merged[-1]
            if s["start"] >= prev["start"] + MIN_SEG:
                prev["end"] = round(s["start"], 2)  # 前一句還有空間：縮短前一句
                prev["words"] = _fit_words(prev.get("words"), prev["start"], prev["end"]) or \
                    make_words(prev["text"], prev["start"], prev["end"])
            else:
                s["start"] = prev["end"]  # 沒空間：這句往後挪
                s["end"] = round(max(s["end"], s["start"] + MIN_SEG), 2)
                s["words"] = _fit_words(s.get("words"), s["start"], s["end"]) or make_words(s["text"], s["start"], s["end"])
        merged.append(s)
    return merged


def _word_spans(w_segments: list[dict]) -> list[tuple[float, float]]:
    out = []
    for seg in w_segments:
        items = seg.get("words") or [{"start": seg["start"], "end": seg["end"]}]
        out.extend((float(w["start"]), float(w["end"])) for w in items)
    return sorted(out)


def choose_chunk_ranges(w_segments: list[dict], total: float, target: float = 180.0,
                        lo: float = 0.8, hi: float = 1.15) -> list[tuple[float, float]]:
    """依 Whisper 詞級時間軸，在每段約 target 秒附近「最大的詞間空檔」切開，避免把一個詞切成兩半。

    每段長度落在 [target*lo, target*hi]；該範圍完全沒講話時直接切在 target。"""
    if total <= 0:
        return []
    words = _word_spans(w_segments) + [(total, total)]  # 結尾哨兵：最後一個詞之後的靜音也能當切點
    ranges, a = [], 0.0
    while total - a > target * hi:
        w_lo, w_hi = a + target * lo, a + target * hi
        best_cut, best_gap = a + target, -1.0
        prev_end = None
        for ws, we in words:
            # 空檔 [prev_end, ws] 和搜尋範圍有交集就是候選，切在交集內最接近空檔中點的位置
            if prev_end is not None and ws > prev_end:
                g0, g1 = max(prev_end, w_lo), min(ws, w_hi)
                if g0 <= g1 and ws - prev_end > best_gap:
                    best_gap = ws - prev_end
                    best_cut = min(max((prev_end + ws) / 2, g0), g1)
            prev_end = we if prev_end is None else max(prev_end, we)
            if ws > w_hi:
                break
        if best_cut <= a:  # 保險：每段一定往前推進
            best_cut = a + target
        ranges.append((a, best_cut))
        a = best_cut
    ranges.append((a, total))
    return ranges


def replace_music_spans(qwen_segs: list[dict], w_segments: list[dict], lang: str = "zh") -> list[dict]:
    """高準確度模式的音樂處理：Qwen 句子沒有信心值，postprocess 認不出歌曲。

    用 Whisper（有 avg_logprob）判斷音樂區段，且 Qwen 那段的文字也要像歌（副歌重複）或幾乎沒字，
    兩邊都同意才把該區段的 Qwen 句子換成 Whisper 原始低信心句，交給 postprocess.detect_music 標成「♪ 音樂 ♪」。"""
    import postprocess as pp  # 延遲匯入：postprocess 在頂層 import align，這裡若在頂層 import postprocess 會循環

    if not w_segments:
        return qwen_segs
    flags = pp.detect_music(w_segments)
    spans: list[list[float]] = []
    for s, f in zip(w_segments, flags):
        if not f:
            continue
        if spans and s["start"] - spans[-1][1] < pp.MUSIC_MERGE_GAP:
            spans[-1][1] = max(spans[-1][1], s["end"])
        else:
            spans.append([s["start"], s["end"]])
    mid = lambda s: (s["start"] + s["end"]) / 2
    confirmed = []
    for a, b in spans:
        texts = [q["text"] for q in qwen_segs if a <= mid(q) <= b]
        density = sum(len(norm_chars(t, lang)) for t in texts) / max(1.0, b - a)
        if density < 1.0 or pp._repeat_ratio(texts) >= pp.MUSIC_SPAN_REPEAT:
            confirmed.append((a, b))
    if not confirmed:
        return qwen_segs
    inside = lambda s: any(a <= mid(s) <= b for a, b in confirmed)
    combined = [q for q in qwen_segs if not inside(q)] + [dict(w) for w in w_segments if inside(w)]
    combined.sort(key=lambda s: s["start"])
    return append_monotonic([], combined)


def align_texts_to_whisper(
    texts: list[str],
    w_segments: list[dict],
    dur: float,
    offset: float = 0.0,
    lang: str = "zh",
) -> list[dict]:
    """將切分好的高品質文字句精準對齊至 Whisper 詞級時間軸，回傳相容 raw segments 的列表。"""
    texts = [t.strip() for t in texts if t and t.strip()]
    if not texts or dur <= 0:
        return []

    w_str, w_starts, w_ends, w_heads = _extract_whisper_char_timeline(w_segments, dur, lang)
    g_chars, spans = [], []
    for t in texts:
        c = norm_chars(t, lang)
        s_idx = len(g_chars)
        g_chars.extend(c)
        spans.append((s_idx, len(g_chars)))
    g_str = "".join(g_chars)
    if not g_str:
        return []

    if len(w_str) < 5:
        return _proportional_fallback(texts, spans, len(g_str), dur, offset, lang)

    matcher = difflib.SequenceMatcher(None, g_str, w_str, autojunk=False)
    anchors_g, anchors_ts, anchors_te = [], [], []
    g_heads = {}  # Qwen 文字位置 → 1（對到 Whisper 詞首）或 2（對到 Whisper 句首）
    for block in matcher.get_matching_blocks():
        if block.size < 2:
            continue
        for k in range(block.size):
            anchors_g.append(block.a + k)
            anchors_ts.append(w_starts[block.b + k])
            anchors_te.append(w_ends[block.b + k])
            if w_heads[block.b + k]:
                g_heads[block.a + k] = w_heads[block.b + k]

    if len(anchors_g) < 3:
        return _proportional_fallback(texts, spans, len(g_str), dur, offset, lang)

    anchor_at = {g: (ts, te) for g, ts, te in zip(anchors_g, anchors_ts, anchors_te)}

    def interp_time(pos: int, is_end: bool) -> float:
        """全域內插：只用在「一群裡完全沒有錨點」的字。"""
        idx = bisect.bisect_left(anchors_g, pos)
        if idx < len(anchors_g) and anchors_g[idx] == pos:
            return anchors_te[idx] if is_end else anchors_ts[idx]
        if idx == 0:
            return max(0.0, anchors_ts[0] - (anchors_g[0] - pos) * CHAR_SEC)
        if idx >= len(anchors_g):
            return min(dur, anchors_te[-1] + (pos - anchors_g[-1]) * CHAR_SEC)
        g0, g1 = anchors_g[idx - 1], anchors_g[idx]
        t0 = anchors_te[idx - 1] if is_end else anchors_ts[idx - 1]
        t1 = anchors_te[idx] if is_end else anchors_ts[idx]
        return t0 + (pos - g0) / (g1 - g0) * (t1 - t0)

    def group_time(k: int, ga: list[int], is_end: bool) -> float:
        """群內內插：只用同一群的錨點，群外的時間不會被拉進來（避免跨越長靜音）。"""
        if not ga:
            return interp_time(k, is_end)
        if k in anchor_at:
            return anchor_at[k][1 if is_end else 0]
        i = bisect.bisect_left(ga, k)
        if i == 0:
            return anchor_at[ga[0]][0] - (ga[0] - k) * CHAR_SEC + (CHAR_SEC if is_end else 0.0)
        if i >= len(ga):
            return anchor_at[ga[-1]][1] + (k - ga[-1]) * CHAR_SEC - (0.0 if is_end else CHAR_SEC)
        g0, g1 = ga[i - 1], ga[i]
        t0, t1 = anchor_at[g0][1 if is_end else 0], anchor_at[g1][1 if is_end else 0]
        return t0 + (k - g0) / (g1 - g0) * (t1 - t0)

    aligned = []
    for t, (s_idx, e_idx) in zip(texts, spans):
        if e_idx <= s_idx:
            continue
        # 1) 句內兩個錨點之間超過 LONG_GAP 秒（長靜音、音樂間奏）就分群，每群各用自己的錨點。
        #    以前是整句壓進「錨點最多的一群」，另一群的字會被顯示在錯的時間（例如 0~6 秒的話跑到 70 秒）
        pos_anch = [k for k in range(s_idx, e_idx) if k in anchor_at]
        bounds = [s_idx]
        for k0, k1 in zip(pos_anch, pos_anch[1:]):
            if anchor_at[k1][0] - anchor_at[k0][1] > LONG_GAP:
                bounds.append(k1)
        bounds.append(e_idx)
        # 2) 每個字的時間（群內內插、單調、夾在音檔內）
        cs, ce = [], []
        for g0, g1 in zip(bounds, bounds[1:]):
            ga = [k for k in pos_anch if g0 <= k < g1]
            gs, ge = [], []
            t_run = cs[-1] if cs else 0.0
            for k in range(g0, g1):
                a0 = min(max(group_time(k, ga, False), t_run, 0.0), dur)
                a1 = min(max(group_time(k, ga, True), a0), dur)
                gs.append(a0)
                ge.append(a1)
                t_run = a0
            # 整群都沒有錨點又拉得太長（跨越長靜音的內插）：壓回一般講話速度
            if not ga and ge[-1] - gs[0] > max(10.0, (g1 - g0) * 0.65):
                n = g1 - g0
                step = max(3.5, n * 0.35) / n
                gs = [min(dur, gs[0] + i * step) for i in range(n)]
                ge = [min(dur, gs[0] + (i + 1) * step) for i in range(n)]
            cs.extend(gs)
            ce.extend(ge)
        heads = [g_heads.get(k, 0) for k in range(s_idx, e_idx)]
        words = _token_words(t, [offset + x for x in cs], [offset + x for x in ce], lang, heads)
        # 3) 依分群把詞元切成數句。分界落在某個詞元內（例如英文 embe｜dding 中間有長靜音）時從該詞元開頭切；
        #    有空白分詞的語言（韓文、英文連字號詞）再往前對齊到空白，不把一個詞切成兩半。
        #    後一群的開始時間取「靜音後第一個字」的時間，不沿用詞元開頭在靜音前的時間（否則字幕會掛過整段靜音）
        cut_at = {}  # 詞元索引 → 這一群的最早開始時間
        if words and len(bounds) > 2:
            tpos, acc = [], 0
            for w in words:
                tpos.append(acc)
                acc += len(norm_chars(w["word"], lang))
            prev_ti = 0
            for k in bounds[1:-1]:
                c = k - s_idx
                ti = next((x for x in range(len(words)) if tpos[x] <= c < tpos[x] + len(norm_chars(words[x]["word"], lang))),
                          None)
                if ti is None or ti <= prev_ti:
                    continue
                if languages.profile(lang).spaced:
                    tj = ti
                    while tj > prev_ti and not words[tj]["word"][:1].isspace():
                        tj -= 1
                    if tj > prev_ti:
                        ti = tj
                    else:
                        # 往前找不到空白：跨靜音的這個詞從上一個切點（或句首）就開始了，整段移到靜音之後，不切開單字
                        cut_at[prev_ti] = offset + cs[c]
                        continue
                cut_at[ti] = offset + cs[c]
                prev_ti = ti
        groups, cur = [], []
        for x, w in enumerate(words or []):
            if cur and x in cut_at:
                groups.append(cur)
                cur = []
            cur.append(w)
        if cur:
            groups.append(cur)
        if not groups:
            groups = [None]
        x0 = 0
        for g in groups:
            if g is None:
                st, ed, text, gw = offset + cs[0], offset + ce[-1], t, None
            else:
                floor = cut_at.get(x0, g[0]["start"])
                x0 += len(g)
                g = [dict(w) for w in g]
                g[0]["word"] = g[0]["word"].lstrip()
                st = max(g[0]["start"], floor)
                ed = max(g[-1]["end"], st)
                text, gw = "".join(w["word"] for w in g).strip(), g
            st = max(offset, min(st, offset + max(0.0, dur - MIN_SEG)))
            ed = max(st + MIN_SEG, min(ed, offset + dur))
            aligned.append({"start": round(st, 2), "end": round(ed, 2), "text": text, "words": gw})

    return split_by_pauses(_finalize_aligned(aligned, offset + dur, lang, min_start=offset), lang)
