from prompts import build_carry_prompt, build_prompt
from translate import build_cues, split_zh


def s(a, b, t, **kw):
    return {"start": a, "end": b, "text": t, **kw}


def test_cues_merge_into_sentences_and_keep_music_separate():
    segs = [s(0, 2, "Hello there,"), s(2, 4, "how are you?"), s(4, 60, "♪ 音樂 ♪", music=True), s(61, 63, "Okay.")]
    cues = build_cues(segs, "en")
    assert [c["src"] for c in cues] == ["Hello there, how are you?", "♪ 音樂 ♪", "Okay."]


def test_cues_tail_fragment_merged_back():
    segs = [s(0, 9.5, "tell them to go on edX and help out your friends still in high"), s(9.5, 9.8, "school.")]
    assert len(build_cues(segs, "en")) == 1


def test_japanese_cues_joined_without_spaces():
    segs = [s(0, 2, "今日は"), s(2, 4, "機械学習について話します。")]
    assert build_cues(segs, "ja")[0]["src"] == "今日は機械学習について話します。"


def test_split_zh_keeps_time_range():
    cue = {"start": 10, "end": 20, "text": "我說各位的時候，不是指男人，而是指所有人，所以女性同學別介意，這只是我的壞習慣"}
    lines = split_zh(cue)
    assert len(lines) >= 2 and lines[0]["start"] == 10 and lines[-1]["end"] == 20
    assert all(len(l["text"]) <= 33 for l in lines)


def test_split_zh_handles_punctuation_only_safely():
    cue = {"start": 1, "end": 3, "text": "，，，，，，，，，，，，，，，，，，，，，，，，，，，，，，，，，，"}
    lines = split_zh(cue)
    assert len(lines) == 1 and lines[0]["start"] == 1 and lines[0]["end"] == 3


def test_prompts_per_language():
    info = {"title": "Lecture 1: Intro", "description": "Supply and demand\nhttps://x.y/z"}
    zh = build_prompt(info, "", "zh")
    assert zh.startswith("以下是大學課程") and "Supply" not in zh
    assert build_prompt(info, "", "ja").startswith("以下は大学の講義")
    en = build_prompt(info, "elasticity", "en")
    assert "Terms: elasticity" in en and "https" not in en
    # carry prompt 已停用（實測會惡化 CER 與速度）
    assert build_carry_prompt(info, "彈性, 需求", "zh") == ""
    assert build_carry_prompt({}, "", "en") == ""
