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


def _finalize_aligned(aligned: list[dict], max_end: float) -> list[dict]:
    """保證時間軸嚴格單調遞增無重疊，且每句都有正長度並同步生成 words。"""
    if not aligned:
        return []
    for i in range(1, len(aligned)):
        if aligned[i]["start"] < aligned[i - 1]["end"]:
            mid = round((aligned[i - 1]["end"] + aligned[i]["start"]) / 2, 2)
            aligned[i - 1]["end"] = round(max(aligned[i - 1]["start"] + 0.1, mid), 2)
            aligned[i]["start"] = aligned[i - 1]["end"]
        if aligned[i]["end"] <= aligned[i]["start"]:
            aligned[i]["end"] = round(max(aligned[i]["start"] + 0.15, min(max_end, aligned[i]["start"] + 0.3)), 2)

    return [
        {
            "start": s["start"],
            "end": s["end"],
            "text": s["text"],
            "avg_logprob": -0.1,
            "words": make_words(s["text"], s["start"], s["end"]),
        }
        for s in aligned
    ]


def _proportional_fallback(texts: list[str], spans: list[tuple[int, int]], total_c: int, dur: float, offset: float) -> list[dict]:
    """當 Whisper 沒有足夠錨點時，按字數比例分配時間並保持單調無重疊。"""
    aligned = []
    denom = max(1, total_c)
    for t, (s_idx, e_idx) in zip(texts, spans):
        if e_idx <= s_idx:
            continue
        st = round(offset + dur * (s_idx / denom), 2)
        ed = round(offset + dur * (e_idx / denom), 2)
        if ed <= st:
            ed = round(min(offset + dur, st + 0.25), 2)
        aligned.append({"start": st, "end": max(st + 0.1, ed), "text": t})
    return _finalize_aligned(aligned, offset + dur)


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
        return _proportional_fallback(texts, spans, len(g_str), dur, offset)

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
        return _proportional_fallback(texts, spans, len(g_str), dur, offset)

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

    return _finalize_aligned(aligned, offset + dur)
