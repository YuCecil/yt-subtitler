"""用 OpenAI 依上下文校正 Whisper 字幕的錯字（只改字，不動句數與時間軸）。"""
import difflib
import os
import re
import threading
from concurrent.futures import ThreadPoolExecutor

from openai import OpenAI
from pydantic import BaseModel
from pypinyin import Style, lazy_pinyin, pinyin

from errors import Cancelled


def model():
    return os.environ.get("OPENAI_MODEL") or "gpt-6-luna"


def reasoning():
    return os.environ.get("OPENAI_REASONING") or "medium"


CHUNK = 80     # 每批句數
OVERLAP = 5    # 前後各附幾句當上下文（不校正）
WORKERS = 4
MIN_SOUND_SIM = 0.5  # 修改前後拼音相似度門檻：低於此視為「改寫」而非辨識錯誤

INSTRUCTIONS = """你是大學課程逐字稿的校對員。輸入是語音辨識（Whisper）產生的繁體中文字幕，每行前面有編號。

語音辨識錯誤的特徵：錯字和正確字「發音相同或相近」，只是選錯了字。例如：
- 機器學習課：「梯度下將」→「梯度下降」、「過擬和」→「過擬合」
- 經濟學課：「邊際小用」→「邊際效用」、「機會成本」念成「機會程本」
- 依上下文判斷：講遠距教學時「只有晚上課程」→「只有網上課程」

步驟：
1. 先從課程資訊與上下文判斷這堂課的主題和領域，寫在 topic。
2. 逐行檢查：哪些詞放在這個主題下說不通，但換成同音/近音詞就通順？那就是辨識錯誤。
   領域專有名詞的錯誤常在多行重複出現，每一處都要改。
3. edits 只放有修改的行（編號 + 修改後整行）；沒問題的行不要放。

規則：
- 修正後的字必須和原字發音相同或相近。發音不同的改寫一律不准，也不可刪掉講者說的詞。
- 不改標點、空白、全半形；不潤飾口語（「那」「就是說」「對不對」等保留）。
- 每行獨立修改，不可把字搬到別行。字幕切行時英文單字可能被切斷（例如上一行結尾 "ind"、下一行開頭 "ividual"），保持原樣。
- 英文術語維持英文；使用台灣繁體中文用字。
- 不確定就不改。
- 「上下文」區塊只供參考，不要修改或回傳。"""


class Edit(BaseModel):
    i: int
    text: str


class Result(BaseModel):
    topic: str
    edits: list[Edit]


def _norm(p):
    p = re.sub(r"^(zh|ch|sh)", lambda m: m.group(1)[0], p.lower())  # 捲舌不分
    return p.replace("ng", "n")  # 前後鼻音不分


def _sound(s):
    return "".join(_norm(p) for p in lazy_pinyin(s))


def _readings(ch):
    """一個字的所有讀音（破音字如「行」= xing / hang）。"""
    return {_norm(r) for r in pinyin(ch, style=Style.NORMAL, heteronym=True)[0]}


def _sim(x, y):
    return difflib.SequenceMatcher(None, x, y).ratio()


def _cjk_sound_sim(a, b):
    if len(a) == len(b):  # 逐字比，每個字取最接近的讀音
        per = [max(_sim(x, y) for x in _readings(ca) for y in _readings(cb)) for ca, cb in zip(a, b)]
        avg = sum(per) / len(per)
        # 多字替換至少要有一個字幾乎同音當錨點（遊化→優質 有「遊/優」），
        # 避免破音字的冷僻讀音把整體分數灌高（差別→需求）
        return avg if len(per) == 1 or max(per) >= 0.8 or avg >= 0.75 else min(avg, MIN_SOUND_SIM - 0.01)
    return _sim(_sound(a), _sound(b))


# 英數以整個單字為單位，中文以字為單位，避免把 Column 拆成單一字母比對
TOKEN = re.compile(r"[A-Za-z0-9]+|[\u3400-\u9fff]|\s+|.", re.S)
CJK = re.compile(r"^[\u3400-\u9fff]+$")
# 不當成「已知術語」的英文字：一般功能詞＋課程標題常見的泛用字（Lecture、Introduction…）。
# 這些字若被放行，AI 就能把任意中文詞改成它們而繞過拼音防護。
_EN_STOP = set("""
a an the and or but nor so yet for with from into onto about above after again against all also am any are
as at be been before being below between both by can could did do does doing down during each few further
get got had has have having he her here hers him his how i if in is it its just me more most my no not now
of off on once only other our ours out over own same see she should some such than that their them then
there these they this those through to too under until up very was we were what when where which while
who whom why will would you your yours one two three four five use using used new via vs etc
http https www com net org html
lecture lectures introduction intro chapter part week lesson class course courses video videos episode
unit session final midterm exam review overview basic basics tutorial live demo note notes slide slides
homework quiz semester spring fall summer winter university college school student students teacher
professor online free full guide please subscribe channel like follow link links watch today day
""".split())

_SECTION_RE = re.compile(r"^(標題|術語|使用者提供的術語)[:：]\s*(.*)$")


def extract_known_terms(context: str) -> set[str]:
    """從課程標題與使用者手動術語提取已知英文專有名詞（小寫集合），供校正防護放行。

    只看 context 中「標題：」與「（使用者提供的）術語：」兩行；影片說明、章節雜訊多，不收。"""
    if not context:
        return set()
    src = " ".join(m.group(2) for m in (_SECTION_RE.match(ln.strip()) for ln in context.splitlines()) if m)
    terms = set()
    for w in re.findall(r"[A-Za-z][A-Za-z0-9-]{1,}", src):
        parts = [w.replace("-", "")] + (w.split("-") if "-" in w else [])
        for p in parts:
            if len(p) < 2:
                continue
            # 2 字母詞只接受全大寫縮寫（如 AI、ML、QA），避免把 in/of/to/is 等普通介系詞收進來
            if len(p) == 2 and not p.isupper():
                continue
            lp = p.lower()
            if lp not in _EN_STOP:
                terms.add(lp)
    return terms


def _syllables(word: str) -> int:
    """英文術語大約念幾個音節：全大寫縮寫逐字母念（RAG = 3），其餘數母音群（Embedding = 3）。"""
    if word.isupper() or not re.search(r"[aeiouy]", word.lower()):
        return len(word)
    return len(re.findall(r"[aeiouy]+", word.lower()))


def _known_term_ok(ka: str, kb: str, known_terms) -> bool:
    """已知術語放行：仍要求長度／音節對得上，避免「看 → see」「ind → individual」這類改寫或跨行搬字。"""
    if not known_terms or kb.lower() not in known_terms:
        return False
    n_cjk = len(re.findall(r"[\u3400-\u9fff]", ka))
    if n_cjk:  # 中文聽成英文術語（硬背定 → Embedding）：中文字數 ≈ 術語音節數
        n = n_cjk + len(re.findall(r"[A-Za-z0-9]+", ka))
        return abs(n - _syllables(kb)) <= 1
    # 英文 → 英文術語（Web → RAG、Division → Diffusion）：長度不可暴增／暴減
    return max(len(ka), len(kb)) <= 1.6 * min(len(ka), len(kb)) + 1


def _chunk_ok(a, b, known_terms=None):
    """一處修改是否像「辨識錯誤的修正」：同音/近音替換、英文拼字修正、已知課程術語，或極小的增刪。"""
    ka, kb = re.sub(r"[\W_]", "", a), re.sub(r"[\W_]", "", b)
    if ka == kb:  # 只差標點/空白
        return True
    if not ka or not kb:  # 增刪：最多 1 個字（漏字/多字），擋掉刪詞與跨行搬字
        return len(ka + kb) <= 1
    # 已知課程英文專有名詞（如 WAG/Web → RAG、Division → Diffusion、硬背定 → Embedding）
    if _known_term_ok(ka, kb, known_terms):
        return True
    if CJK.match(ka) and CJK.match(kb):
        # 單字替換門檻放寬：口音或收音差時聲母韻母可能差很多（聖性→線性）
        return _cjk_sound_sim(ka, kb) >= (0.25 if len(ka) == len(kb) == 1 else MIN_SOUND_SIM)
    if not re.search(r"[\u3400-\u9fff]", ka + kb):  # 英數：拼字相近，或很短的代號（MXM→MXN、AE→A12）
        if max(len(ka), len(kb)) > 1.6 * min(len(ka), len(kb)) + 1:  # 長度暴增/暴減：多半是跨行搬字（ind→individual）
            return False
        return _sim(ka.lower(), kb.lower()) >= 0.4 or max(len(ka), len(kb)) <= 3
    return _sim(_sound(ka), _sound(kb)) >= MIN_SOUND_SIM


def merge_fix(old, new, known_terms=None):
    """逐段套用修改：可信的修改採用，不可信的那一段保留原文。回傳 (結果, 被擋的段數)。"""
    ta, tb = TOKEN.findall(old), TOKEN.findall(new)
    out, rejected = [], 0
    for op, a1, a2, b1, b2 in difflib.SequenceMatcher(None, ta, tb, autojunk=False).get_opcodes():
        a, b = "".join(ta[a1:a2]), "".join(tb[b1:b2])
        if op == "equal" or _chunk_ok(a, b, known_terms):
            out.append(b)
        else:
            out.append(a)
            rejected += 1
    return "".join(out), rejected


def available():
    return bool(os.environ.get("OPENAI_API_KEY"))


def correct_segments(segments, context, on_progress=None):
    """回傳 (校正後 segments, 用量統計)。任何一批失敗就保留該批原文。"""
    client = OpenAI()
    known_terms = extract_known_terms(context)
    texts = [s["text"] for s in segments]
    batches = [(i, min(i + CHUNK, len(texts))) for i in range(0, len(texts), CHUNK)]
    fixed = list(texts)
    usage = {"input_tokens": 0, "output_tokens": 0, "failed_batches": 0, "rejected": []}
    done = 0
    stop = threading.Event()  # 取消後設起來：還沒送出的批次就不送

    def run(batch):
        if stop.is_set():
            raise Cancelled()
        a, b = batch
        before = "\n".join(texts[max(0, a - OVERLAP):a])
        after = "\n".join(texts[b:b + OVERLAP])
        body = "\n".join(f"{i}\t{texts[i]}" for i in range(a, b))
        prompt = (f"課程資訊：\n{context}\n\n"
                  f"上下文（前）：\n{before or '（無）'}\n\n"
                  f"要校正的字幕：\n{body}\n\n"
                  f"上下文（後）：\n{after or '（無）'}")
        resp = client.responses.parse(
            model=model(),
            instructions=INSTRUCTIONS,
            input=prompt,
            text_format=Result,
            reasoning={"effort": reasoning()},
        )
        return batch, resp.output_parsed, resp.usage

    pool = ThreadPoolExecutor(WORKERS)
    try:
        futures = [pool.submit(run, bt) for bt in batches]
        for fut in futures:
            try:
                (a, b), parsed, u = fut.result()
                for e in parsed.edits:
                    t = e.text.strip()
                    if not (a <= e.i < b) or not t or t == texts[e.i]:
                        continue
                    merged, bad = merge_fix(texts[e.i], t, known_terms=known_terms)
                    fixed[e.i] = merged
                    if bad:
                        usage["rejected"].append({"i": e.i, "from": texts[e.i], "to": t, "kept": merged})
                usage["input_tokens"] += u.input_tokens
                usage["output_tokens"] += u.output_tokens
            except Exception as e:
                print(f"[correct] batch failed: {e}", flush=True)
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

    if batches and usage["failed_batches"] == len(batches):
        raise RuntimeError("OpenAI 校正全部失敗，請看伺服器 log")
    # 「♪ 音樂 ♪」標記不讓 AI 動
    out = [{**s, "text": s["text"] if s.get("music") else t} for s, t in zip(segments, fixed)]
    return out, usage
