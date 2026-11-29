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


def test_cancel_stops_pending_retry_requests(monkeypatch):
    """取消後，其他執行緒中尚未送出的補翻請求不能再送（避免多花錢）。"""
    import threading
    import types

    import pytest

    import translate
    from errors import Cancelled

    calls, go, b_started = [], threading.Event(), threading.Event()

    class FakeResponses:
        def parse(self, input, **kw):
            batch_b = "\n10\t" in input or input.split("要翻譯的字幕：\n")[1].startswith("10\t")
            calls.append("B" if batch_b else "A")
            if batch_b:
                b_started.set()
                go.wait(5)  # B 第一次請求卡住，等主執行緒取消後才回來（並且故意漏翻 → 會想補翻）
                lines = []
            else:
                b_started.wait(5)  # 確保 B 的第一次請求已送出，A 才回來觸發取消
                lines = [types.SimpleNamespace(i=i, zh="中文") for i in range(10)]
            return types.SimpleNamespace(output_parsed=types.SimpleNamespace(lines=lines),
                                         usage=types.SimpleNamespace(input_tokens=1, output_tokens=1))

    monkeypatch.setattr(translate, "OpenAI", lambda: types.SimpleNamespace(responses=FakeResponses()))
    monkeypatch.setattr(translate, "CHUNK", 10)
    monkeypatch.setattr(translate, "WORKERS", 2)
    segs = [{"start": float(i), "end": i + 0.9, "text": f"sentence {i}."} for i in range(20)]

    def prog(p):
        raise Cancelled()

    with pytest.raises(Cancelled):
        translate.translate_segments(segs, "", prog, "en")
    go.set()
    # 等執行緒池的工作執行緒全部結束（不靠固定 sleep：機器慢時固定等待會讓 B 還沒補翻就誤判通過）
    import time
    deadline = time.time() + 5
    while any(t.name.startswith("ThreadPoolExecutor") and t.is_alive() for t in threading.enumerate()):
        assert time.time() < deadline, "翻譯執行緒沒有結束"
        time.sleep(0.02)
    assert calls.count("B") == 1, calls  # B 的補翻沒有送出
