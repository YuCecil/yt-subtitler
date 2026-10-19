"""組合給 Whisper 與 OpenAI 的提示詞（純邏輯）。"""
import re

import languages


def build_prompt(info, user_prompt, lang):
    """Whisper 第一個片段的提示：語言風格句 + 影片標題 + 使用者術語 + 章節/說明中的關鍵字。"""
    p = languages.profile(lang)
    head = p.base_prompt
    if info.get("title"):
        head += p.course.format(info["title"].strip())
    if user_prompt and user_prompt.strip():
        head += p.terms.format(user_prompt.strip())

    extra = [c.get("title", "") for c in info.get("chapters") or []]
    desc = re.sub(r"https?://\S+|\S+@\S+|#\S+", " ", info.get("description") or "")
    extra += [ln.strip() for ln in desc.splitlines() if len(ln.strip()) >= 2]
    tail = ""
    for e in extra:
        e = re.sub(r"\s+", " ", e)
        if not e or e in head or e in tail:
            continue
        if len(head) + len(tail) + len(e) + len(p.sep) > p.prompt_chars:
            break
        tail += e + p.sep
    glue = " " if p.spaced and tail else ""
    return (head + glue + tail[: -len(p.sep)] if tail else head)[: p.prompt_chars]


def build_carry_prompt(info, user_prompt, lang):
    """之後每個 30 秒片段都帶的短提示：只放術語與標題。長句子提示會讓 Whisper 提早結束片段而漏字。"""
    p = languages.profile(lang)
    split = r"[，,、;；\s]+" if not p.spaced else r"[，,、;；]+"
    terms = [t.strip() for t in re.split(split, user_prompt or "") if t.strip()]
    title = re.sub(r"[【】\[\]（）()「」]", " ", info.get("title") or "").strip()
    text = p.sep.join(terms + ([title] if title else []))
    if not text:
        return ""
    return text[:60] + "。" if not p.spaced else text[:180] + "."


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
