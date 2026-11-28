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
    """將 Qwen3-ASR 輸出的帶標點長文切成適合字幕顯示的短句。"""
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

    # 最後保護：極少數無標點超長句再依詞界或字數切開
    out: list[str] = []
    for c in chunks:
        while len(c) > p.hard:
            if p.spaced:
                cut = c.rfind(" ", 0, p.hard + 1)
                if cut < p.soft // 2:
                    cut = c.find(" ", p.hard)
                if cut == -1:
                    break
                out.append(c[:cut].strip())
                c = c[cut:].strip()
            else:
                # 盡量不切斷英文單字
                cut = p.hard
                if cut < len(c) and c[cut - 1].isascii() and c[cut - 1].isalnum() and c[cut].isascii() and c[cut].isalnum():
                    back = cut - 1
                    while back > p.soft // 2 and c[back].isascii() and c[back].isalnum():
                        back -= 1
                    if back > p.soft // 2:
                        cut = back + 1
                out.append(c[:cut].strip())
                c = c[cut:].strip()
        if c:
            out.append(c)

    # 合併過短的孤立碎片（例如單一字或標點）到前一句（不超過 p.hard）
    merged: list[str] = []
    for c in out:
        if merged and len(norm_chars(c, lang)) <= 1 and len(merged[-1]) + len(c) <= p.hard:
            merged[-1] += c
        else:
            merged.append(c)
    return [m for m in merged if norm_chars(m, lang)]


def _extract_whisper_char_timeline(w_segments: list[dict], dur: float, lang: str = "zh"):
    chars, starts, ends = [], [], []
    for seg in w_segments:
        items = seg.get("words") or [{"word": seg.get("text", ""), "start": seg["start"], "end": seg["end"]}]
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
    return "".join(chars), starts, ends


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
            "words": make_words(s["text"], s["start"], s["end"]),
        }
        for s in segs
    ]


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
    return _finalize_aligned(aligned, offset + dur, lang, min_start=offset)


def append_monotonic(merged: list[dict], segs: list[dict]) -> list[dict]:
    """把新的一批句子接到 merged 後面，保證時間單調無重疊；絕不丟句（只調整時間並重算 words）。"""
    for s in segs:
        s = dict(s)
        if merged and s["start"] < merged[-1]["end"]:
            prev = merged[-1]
            if s["start"] >= prev["start"] + MIN_SEG:
                prev["end"] = round(s["start"], 2)  # 前一句還有空間：縮短前一句
                prev["words"] = make_words(prev["text"], prev["start"], prev["end"])
            else:
                s["start"] = prev["end"]  # 沒空間：這句往後挪
                s["end"] = round(max(s["end"], s["start"] + MIN_SEG), 2)
                s["words"] = make_words(s["text"], s["start"], s["end"])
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
        ranges.append((a, best_cut))
        a = best_cut
    ranges.append((a, total))
    return ranges


def replace_music_spans(qwen_segs: list[dict], w_segments: list[dict], lang: str = "zh") -> list[dict]:
    """高準確度模式的音樂處理：Qwen 句子沒有信心值，postprocess 認不出歌曲。

    用 Whisper（有 avg_logprob）判斷音樂區段，且 Qwen 那段的文字也要像歌（副歌重複）或幾乎沒字，
    兩邊都同意才把該區段的 Qwen 句子換成 Whisper 原始低信心句，交給 postprocess.detect_music 標成「♪ 音樂 ♪」。"""
    import postprocess as pp  # 延遲匯入：postprocess 不依賴 align，避免循環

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

    w_str, w_starts, w_ends = _extract_whisper_char_timeline(w_segments, dur, lang)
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
    for block in matcher.get_matching_blocks():
        if block.size < 2:
            continue
        for k in range(block.size):
            anchors_g.append(block.a + k)
            anchors_ts.append(w_starts[block.b + k])
            anchors_te.append(w_ends[block.b + k])

    if len(anchors_g) < 3:
        return _proportional_fallback(texts, spans, len(g_str), dur, offset, lang)

    anchor_set = set(anchors_g)

    def interp_time(pos: int, is_end: bool) -> float:
        idx = bisect.bisect_left(anchors_g, pos)
        if idx < len(anchors_g) and anchors_g[idx] == pos:
            return anchors_te[idx] if is_end else anchors_ts[idx]
        if idx == 0:
            return max(0.0, anchors_ts[0] - (anchors_g[0] - pos) * 0.22)
        if idx >= len(anchors_g):
            return min(dur, anchors_te[-1] + (pos - anchors_g[-1]) * 0.22)
        g0, g1 = anchors_g[idx - 1], anchors_g[idx]
        t0 = anchors_te[idx - 1] if is_end else anchors_ts[idx - 1]
        t1 = anchors_te[idx] if is_end else anchors_ts[idx]
        ratio = (pos - g0) / (g1 - g0) if g1 > g0 else 0.0
        return t0 + ratio * (t1 - t0)

    aligned = []
    for t, (s_idx, e_idx) in zip(texts, spans):
        if e_idx <= s_idx:
            continue
        st = interp_time(s_idx, is_end=False)
        ed = interp_time(e_idx - 1, is_end=True)
        # 長靜音跨度保護：避免單句跨越長空檔而被異常拉長
        max_dur = max(10.0, (e_idx - s_idx) * 0.65)
        if ed - st > max_dur:
            seg_anchors = [
                (p, anchors_ts[bisect.bisect_left(anchors_g, p)], anchors_te[bisect.bisect_left(anchors_g, p)])
                for p in range(s_idx, e_idx) if p in anchor_set
            ]
            if seg_anchors:
                clusters = [[seg_anchors[0]]]
                for a in seg_anchors[1:]:
                    if a[1] - clusters[-1][-1][2] <= 8.0:
                        clusters[-1].append(a)
                    else:
                        clusters.append([a])
                best = max(clusters, key=len)
                st = best[0][1]
                ed = min(best[-1][2], st + max_dur)
            else:
                ed = st + max(3.5, (e_idx - s_idx) * 0.35)
        st = max(0.0, min(st, max(0.0, dur - 0.15)))
        ed = max(st + 0.15, min(ed, dur))
        aligned.append({"start": round(offset + st, 2), "end": round(offset + ed, 2), "text": t})

    return _finalize_aligned(aligned, offset + dur, lang, min_start=offset)
