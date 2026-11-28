"""用 OpenAI 把外語字幕翻成自然的台灣繁體中文，並維持時間軸。

做法：Whisper 的字幕行常把一句話從中間切開，逐行翻會很破碎。
所以先把字幕行合併成完整句（cue，保留開始/結束時間），再以 cue 為單位、帶前後文翻譯。
"""
import os
import re
import threading
from concurrent.futures import ThreadPoolExecutor

from openai import OpenAI
from pydantic import BaseModel

import languages
from errors import Cancelled


def model():
    return os.environ.get("OPENAI_TRANSLATE_MODEL") or os.environ.get("OPENAI_MODEL") or "gpt-6-luna"


def reasoning():
    return os.environ.get("OPENAI_TRANSLATE_REASONING") or "low"


CHUNK = 40      # 每批 cue 數
OVERLAP = 3     # 前後各附幾個 cue 當上下文
WORKERS = 4
MAX_CUE_SEC = 9.0     # cue 太長字幕會一直停在畫面上，超過就在逗號處或強制斷開
MAX_CUE_CHARS = 180

INSTRUCTIONS = """你是專業的課程影片字幕翻譯。把外語字幕翻成台灣繁體中文字幕。

要求：
- 自然、口語、通順，像台灣老師在上課講話，不要翻譯腔。可以調整語序，但不可漏掉資訊或自行加料。
- 字幕風格：精簡、好讀；句中用全形逗號，句尾不加句號。
- 專有名詞與術語：使用台灣常用譯名；沒有通用譯名或是程式碼、公式、人名時保留原文。
  重要術語第一次出現可用「中文（English）」形式。
- 每個編號都要回傳一行譯文，一個編號對一行，不可合併或拆分；編號之間的語意可以銜接，但不要把下一行的內容提前翻到這一行。
- 口誤、贅詞（um, uh, you know）可省略；講者的玩笑或語氣要保留。
- 「上下文」區塊只供參考，不要翻譯或回傳。"""


class Line(BaseModel):
    i: int
    zh: str


class Result(BaseModel):
    lines: list[Line]


def available():
    return bool(os.environ.get("OPENAI_API_KEY"))


def build_cues(segments, lang=""):
    """把字幕行合併成完整句。句尾標點即斷；太長則在逗號處斷，再不行就強制斷。"""
    spaced = languages.profile(lang).spaced
    join = " " if spaced else ""  # 日文、泰文等沒有空白分詞，合併時不能插空白
    max_chars = MAX_CUE_CHARS if spaced else MAX_CUE_CHARS // 2
    short = (lambda t: len(t.split()) <= 2) if spaced else (lambda t: len(t) <= 3)
    cues, cur = [], None
    for s in segments:
        if s.get("music"):  # 「♪ 音樂 ♪」自成一句，不併進前後的講話
            if cur:
                cues.append(cur)
                cur = None
            cues.append({"start": s["start"], "end": s["end"], "src": s["text"], "music": True})
            continue
        if cur is None:
            cur = {"start": s["start"], "end": s["end"], "src": s["text"].strip()}
        else:
            cur["end"] = s["end"]
            cur["src"] += join + s["text"].strip()
        text = cur["src"]
        dur = cur["end"] - cur["start"]
        sentence_end = re.search(r"[.?!。？！][\"')\]]*$", text)
        clause_end = re.search(r"[,;:，；：]$", text)
        if sentence_end or (dur >= MAX_CUE_SEC * 0.6 and clause_end) or dur >= MAX_CUE_SEC or len(text) >= max_chars:
            cues.append(cur)
            cur = None
    if cur:
        cues.append(cur)
    # 被強制斷開後只剩一兩個字的尾巴（例如 "school."），併回前一句
    merged = []
    for c in cues:
        if (merged and not c.get("music") and not merged[-1].get("music") and short(c["src"])
                and c["start"] - merged[-1]["end"] < 1.0 and not re.search(r"[.?!。？！]$", merged[-1]["src"])):
            merged[-1]["end"] = c["end"]
            merged[-1]["src"] += join + c["src"]
        else:
            merged.append(c)
    return [{**c, "start": round(c["start"], 2), "end": round(c["end"], 2)} for c in merged]


ZH_LINE_MAX = 22  # 中文字幕單行最多字數


def split_zh(cue):
    """長譯文在標點處切成短行，時間依字數比例分配，讓字幕跟著講者節奏前進。"""
    text = cue["text"]
    if len(text) <= ZH_LINE_MAX:
        return [{"start": cue["start"], "end": cue["end"], "text": text}]
    parts = [p for p in re.split(r"(?<=[，。？！；：、,?!;])", text) if p.strip()]
    lines, buf = [], ""
    for p in parts:
        if buf and len(buf) + len(p) > ZH_LINE_MAX:
            lines.append(buf)
            buf = ""
        buf += p
        while len(buf) > ZH_LINE_MAX * 1.5:  # 沒有標點的超長段，硬切
            lines.append(buf[:ZH_LINE_MAX])
            buf = buf[ZH_LINE_MAX:]
    if buf:
        lines.append(buf)
    lines = [ln.rstrip("，,、。") for ln in lines if ln.rstrip("，,、。")]
    total = sum(len(ln) for ln in lines)
    if not total:
        return [{"start": cue["start"], "end": cue["end"], "text": text}]
    out, t = [], cue["start"]
    dur = cue["end"] - cue["start"]
    for ln in lines:
        end = t + dur * len(ln) / total
        out.append({"start": round(t, 2), "end": round(end, 2), "text": ln})
        t = end
    out[-1]["end"] = cue["end"]
    return out


def translate_segments(segments, context, on_progress=None, lang=""):
    """回傳 (cues, lines, 用量)。cue = {start, end, src, text(整句中文)}；lines = 切成短行的中文字幕。"""
    client = OpenAI()
    cues = build_cues(segments, lang)
    src = [c["src"] for c in cues]
    # 「♪ 音樂 ♪」不用翻
    out = [c["src"] if c.get("music") else "" for c in cues]
    todo = [i for i, c in enumerate(cues) if not c.get("music")]
    batches = [(todo[i], todo[min(i + CHUNK, len(todo)) - 1] + 1) for i in range(0, len(todo), CHUNK)]
    if not batches:
        return cues, [ln for c in cues for ln in split_zh({**c, "text": c["src"]})], \
            {"input_tokens": 0, "output_tokens": 0, "failed_batches": 0, "missing": 0}
    usage = {"input_tokens": 0, "output_tokens": 0, "failed_batches": 0, "missing": 0}
    done = 0
    stop = threading.Event()  # 取消後設起來：還沒送出的請求（含補翻）就不送

    def call(a, b, only=None):
        if stop.is_set():
            raise Cancelled()
        idx = only or [i for i in range(a, b) if not cues[i].get("music")]
        before = "\n".join(src[max(0, a - OVERLAP):a])
        after = "\n".join(src[b:b + OVERLAP])
        body = "\n".join(f"{i}\t{src[i]}" for i in idx)
        prompt = (f"課程資訊：\n{context}\n\n上下文（前）：\n{before or '（無）'}\n\n"
                  f"要翻譯的字幕：\n{body}\n\n上下文（後）：\n{after or '（無）'}")
        resp = client.responses.parse(model=model(), instructions=INSTRUCTIONS, input=prompt,
                                      text_format=Result, reasoning={"effort": reasoning()})
        return {ln.i: ln.zh.strip() for ln in resp.output_parsed.lines}, resp.usage

    def run(batch):
        a, b = batch
        got, u = call(a, b)
        tokens = [u.input_tokens, u.output_tokens]
        missing = [i for i in range(a, b) if not cues[i].get("music") and not got.get(i)]
        if missing:  # 漏翻的行補翻一次
            more, u2 = call(a, b, only=missing)
            got.update(more)
            tokens[0] += u2.input_tokens
            tokens[1] += u2.output_tokens
        return batch, got, tokens

    pool = ThreadPoolExecutor(WORKERS)
    try:
        for fut in [pool.submit(run, bt) for bt in batches]:
            try:
                (a, b), got, (tin, tout) = fut.result()
                for i in range(a, b):
                    if not cues[i].get("music"):
                        out[i] = got.get(i, "")
                usage["input_tokens"] += tin
                usage["output_tokens"] += tout
            except Exception as e:
                print(f"[translate] batch failed: {e}", flush=True)
                usage["failed_batches"] += 1
            done += 1
            if on_progress:
                on_progress(done / len(batches))
    except BaseException:
        stop.set()
        pool.shutdown(wait=False, cancel_futures=True)
        raise
    else:
        pool.shutdown(wait=True)

    if usage["failed_batches"] == len(batches):
        raise RuntimeError("OpenAI 翻譯全部失敗，請看伺服器 log")
    usage["missing"] = sum(1 for t in out if not t)
    # 沒翻到的 cue 保留原文，至少看得到東西
    cues = [{**c, "text": t or c["src"]} for c, t in zip(cues, out)]
    lines = [ln for c in cues for ln in split_zh(c)]
    return cues, lines, usage
