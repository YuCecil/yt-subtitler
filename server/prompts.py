"""組合給 Whisper 與 OpenAI 的提示詞（純邏輯）。"""
import re

import languages


QWEN_CONTEXT_CHARS = 200


def _clean_terms(user_prompt):
    return re.sub(r"https?://\S+|\S+@\S+|#\S+", " ", user_prompt or "").strip()


def build_prompt(info, user_prompt, lang):
    """Whisper 第一個片段的極簡提示：語言風格句（＋使用者手動填的術語）。
    實測塞入長標題、章節或影片說明會干擾解碼器、增加漏字與幻覺，改留給 AI 校正階段使用。"""
    p = languages.profile(lang)
    head = p.base_prompt
    clean_terms = _clean_terms(user_prompt)
    if clean_terms:
        head += p.terms.format(clean_terms)
    return head[: p.prompt_chars]


def build_qwen_context(user_prompt):
    """Qwen3-ASR 的 context：只放使用者手動填的短術語（沒填就是空字串＝不帶 context）。
    刻意不放影片標題／說明（見 AGENTS.md 第 4 節原則 #2）。"""
    return _clean_terms(user_prompt)[:QWEN_CONTEXT_CHARS]


def build_carry_prompt(info, user_prompt, lang):
    """已停用每 30 秒強制注入短提示（實測會導致 CER 惡化與速度變慢 ~20%）。"""
    return ""


def build_context(info, prompt, lang=""):
    """給 OpenAI 校正/翻譯的課程背景。"""
    desc = re.sub(r"https?://\S+", " ", info.get("description") or "")
    chapters = "、".join(c.get("title", "") for c in info.get("chapters") or [])
    parts = [f"標題：{info.get('title', '')}"]
    if lang:
        parts.append(f"影片語言：{languages.name(lang)}")
    if prompt:
        parts.append(f"使用者提供的術語：{prompt}")
    if chapters:
        parts.append(f"章節：{chapters[:500]}")
    if desc.strip():
        parts.append(f"影片說明：{desc.strip()[:800]}")
    return "\n".join(parts)
