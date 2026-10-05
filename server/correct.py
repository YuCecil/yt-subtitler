"""用 OpenAI 依上下文校正 Whisper 字幕的錯字（只改字，不動句數與時間軸）。"""
import difflib
import os
import re
from concurrent.futures import ThreadPoolExecutor

from openai import OpenAI
from pydantic import BaseModel
from pypinyin import lazy_pinyin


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


def _sound(s):
    out = []
    for p in lazy_pinyin(s):
        p = re.sub(r"^(zh|ch|sh)", lambda m: m.group(1)[0], p.lower())  # 捲舌不分
        out.append(p.replace("ng", "n"))  # 前後鼻音不分
    return "".join(out)


def plausible_fix(old, new):
    """只接受「同音/近音替換」或極小的增刪；擋掉改寫、刪詞、搬字。"""
    sm = difflib.SequenceMatcher(None, old, new, autojunk=False)
    for op, a1, a2, b1, b2 in sm.get_opcodes():
        if op == "equal":
            continue
        a, b = old[a1:a2], new[b1:b2]
        if op == "replace":
            # 只差標點/空白也算可接受
            if re.sub(r"[\W_]", "", a) == re.sub(r"[\W_]", "", b):
                continue
            if difflib.SequenceMatcher(None, _sound(a), _sound(b)).ratio() < MIN_SOUND_SIM:
                return False
        elif len(re.sub(r"[\W_]", "", a + b)) > 1:  # 增刪超過 1 個字
            return False
    return True


def available():
    return bool(os.environ.get("OPENAI_API_KEY"))


def correct_segments(segments, context, on_progress=None):
    """回傳 (校正後 segments, 用量統計)。任何一批失敗就保留該批原文。"""
    client = OpenAI()
    texts = [s["text"] for s in segments]
    batches = [(i, min(i + CHUNK, len(texts))) for i in range(0, len(texts), CHUNK)]
    fixed = list(texts)
    usage = {"input_tokens": 0, "output_tokens": 0, "failed_batches": 0, "rejected": []}
    done = 0

    def run(batch):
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

    with ThreadPoolExecutor(WORKERS) as pool:
        futures = [pool.submit(run, bt) for bt in batches]
        for fut in futures:
            try:
                (a, b), parsed, u = fut.result()
                for e in parsed.edits:
                    t = e.text.strip()
                    if not (a <= e.i < b) or not t or t == texts[e.i]:
                        continue
                    if plausible_fix(texts[e.i], t):
                        fixed[e.i] = t
                    else:
                        usage["rejected"].append({"i": e.i, "from": texts[e.i], "to": t})
                usage["input_tokens"] += u.input_tokens
                usage["output_tokens"] += u.output_tokens
            except Exception as e:
                print(f"[correct] batch failed: {e}", flush=True)
                usage["failed_batches"] += 1
            done += 1
            if on_progress:
                on_progress(done / len(batches))

    if usage["failed_batches"] == len(batches):
        raise RuntimeError("OpenAI 校正全部失敗，請看伺服器 log")
    out = [{**s, "text": t} for s, t in zip(segments, fixed)]
    return out, usage
