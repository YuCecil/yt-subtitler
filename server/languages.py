"""各影片語言的設定：Whisper 提示詞、字幕斷句方式、常見幻覺句。

沒有列在 PROFILES 的語言用 DEFAULT（以空白分詞的拼音文字，例如西班牙文、法文）。
"""
import re
from dataclasses import dataclass, field


@dataclass(frozen=True)
class Profile:
    base_prompt: str            # Whisper 第一個片段的提示：告訴它這是什麼語言、什麼場合
    course: str                 # 「課程：{title}」的格式
    terms: str                  # 「術語：{terms}」的格式
    sep: str                    # 術語之間的分隔符號
    spaced: bool                # 詞之間有沒有空白（中文/日文/泰文沒有）
    soft: int                   # 字幕單行到這個長度後，遇到標點或詞界就斷
    hard: int                   # 字幕單行最長長度
    prompt_chars: int           # 提示詞字元上限（Whisper 提示約 223 tokens）
    allowed_scripts: str = ""   # 這個語言允許出現的「外國文字」（見 FOREIGN_SCRIPTS）
    junk_strong: tuple = ()     # 出現就整句丟的幻覺句
    junk_weak: tuple = ()       # 只在短句時才判定為幻覺
    weak_limit: int = 40        # 弱特徵的短句長度上限


# Whisper 在靜音、片頭片尾音樂時常吐出的固定句子（訓練資料裡影片字幕的殘留）
_ZH_STRONG = ("優優獨播劇場", "yoyo television", "獨播劇場", "series exclusive", "明鏡與點點", "amara",
              "中文字幕志願者", "請不吝點贊", "請不吝點讚", "subtitles by")
_ZH_WEAK = ("字幕", "訂閱", "點贊", "點讚", "感謝觀看", "謝謝觀看", "作曲", "編曲", "作詞")
_EN_WEAK = ("thank you for watching", "thanks for watching", "please subscribe")

PROFILES = {
    "zh": Profile(
        base_prompt="以下是大學課程的繁體中文講解，會夾雜 English 專有名詞。",
        course="課程：{}。", terms="術語：{}。", sep="、",
        spaced=False, soft=16, hard=28, prompt_chars=150,
        junk_strong=_ZH_STRONG, junk_weak=_ZH_WEAK + _EN_WEAK, weak_limit=12,
    ),
    "ja": Profile(
        base_prompt="以下は大学の講義の日本語の書き起こしです。専門用語は English のまま表記します。",
        course="講義：{}。", terms="用語：{}。", sep="、",
        spaced=False, soft=18, hard=30, prompt_chars=150, allowed_scripts="kana",
        junk_strong=("ご視聴ありがとうございました", "チャンネル登録", "字幕作成"),
        junk_weak=("ありがとうございました", "おやすみなさい") + _EN_WEAK, weak_limit=14,
    ),
    "ko": Profile(
        base_prompt="다음은 대학 강의의 한국어 녹취록입니다. 전문 용어는 English 로 표기합니다.",
        course="강의: {}.", terms="용어: {}.", sep=", ",
        spaced=True, soft=20, hard=36, prompt_chars=200, allowed_scripts="hangul",
        junk_strong=("시청해 주셔서 감사합니다", "시청해주셔서 감사합니다", "구독과 좋아요", "자막 제공"),
        junk_weak=("감사합니다", "구독") + _EN_WEAK, weak_limit=12,
    ),
    "th": Profile(
        base_prompt="ต่อไปนี้เป็นการบรรยายในมหาวิทยาลัยเป็นภาษาไทย",
        course="วิชา: {}", terms="คำศัพท์: {}", sep=", ",
        spaced=False, soft=30, hard=55, prompt_chars=200,
        junk_weak=_EN_WEAK,
    ),
}

DEFAULT = Profile(
    base_prompt="This is a university lecture.",
    course=" Course: {}.", terms=" Terms: {}.", sep=", ",
    spaced=True, soft=42, hard=84, prompt_chars=450,
    junk_strong=("subtitles by", "amara.org"), junk_weak=_EN_WEAK, weak_limit=40,
)


def profile(lang):
    return PROFILES.get(lang, DEFAULT)


# 「外國文字」：出現在不該出現的語言裡，幾乎都是雜音或音樂造成的亂碼
FOREIGN_SCRIPTS = {
    "kana": re.compile(r"[぀-ヿ]"),
    "hangul": re.compile(r"[가-힯ᄀ-ᇿ]"),
}


# 中文／日文字（含全形標點）之間不該有空白。Qwen3-ASR 偶爾會輸出「進攻 型」「好 不 好」這種字間空白；
# 中文與英文之間的空白（「說明 Transformer」）保留
_CJK_CHAR = r"[\u3000-\u303f\u3040-\u30ff\u3400-\u9fff\uf900-\ufaff\uff01-\uff60]"
_CJK_SPACE_RE = re.compile(rf"(?<={_CJK_CHAR})\s+(?={_CJK_CHAR})")
SQUASH_SPACE_LANGS = ("zh", "ja")


def squash_cjk_spaces(text, lang):
    """移除中文／日文字之間多餘的空白（其他語言原樣回傳）。"""
    return _CJK_SPACE_RE.sub("", text) if lang in SQUASH_SPACE_LANGS else text


def has_foreign_script(text, lang):
    allowed = profile(lang).allowed_scripts
    return any(name != allowed and rx.search(text) for name, rx in FOREIGN_SCRIPTS.items())


# 面板與彈出視窗顯示用的語言名稱（其他語言由前端用 Intl.DisplayNames 顯示）
NAMES = {"zh": "中文", "en": "英文", "ja": "日文", "ko": "韓文", "th": "泰文", "vi": "越南文",
         "es": "西班牙文", "fr": "法文", "de": "德文"}


def name(lang):
    return NAMES.get(lang, lang)
