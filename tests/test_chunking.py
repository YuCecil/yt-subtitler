"""高準確度雙軌流程的跨段落邏輯（server/align.py，純邏輯、不碰 GPU）。

涵蓋：段落尾端時間溢出、跨段落合併不丟句、靜音點切段、音樂區段、極短段落。"""
from align import (MIN_SEG, align_texts_to_whisper, append_monotonic, choose_chunk_ranges,
                   replace_music_spans)
from postprocess import MUSIC_TEXT, postprocess
from prompts import QWEN_CONTEXT_CHARS, build_qwen_context


def _w(start, end, text, lp=-0.2):
    return {"start": start, "end": end, "text": text, "avg_logprob": lp,
            "words": [{"word": text, "start": start, "end": end}]}


def _assert_monotonic(segs):
    for a, b in zip(segs, segs[1:]):
        assert b["start"] >= a["end"] - 1e-9, (a, b)
    for s in segs:
        assert s["end"] >= s["start"]
        if s.get("words"):
            assert abs(s["words"][0]["start"] - s["start"]) < 0.02
            assert abs(s["words"][-1]["end"] - s["end"]) < 0.02


# ---------- B1：尾端溢出與跨段落吞句 ----------

TAIL_TEXTS = ["第一句話在這裡。"] + [f"尾巴第{i}句。" for i in range(6)]
TAIL_W = [_w(0.0, 2.0, "第一句话在这里"), _w(179.0, 179.9, "尾巴")]


def test_tail_sentences_never_exceed_chunk_end_and_keep_all_text():
    out = align_texts_to_whisper(TAIL_TEXTS, TAIL_W, dur=180.0, offset=0.0)
    assert max(s["end"] for s in out) <= 180.0
    assert "".join(s["text"] for s in out) == "".join(TAIL_TEXTS)
    _assert_monotonic(out)


def test_offset_chunk_stays_inside_its_window():
    out = align_texts_to_whisper(TAIL_TEXTS, TAIL_W, dur=180.0, offset=360.0)
    assert min(s["start"] for s in out) >= 360.0 and max(s["end"] for s in out) <= 540.0


def test_append_monotonic_never_drops_a_sentence():
    prev = [{"start": 179.0, "end": 180.48, "text": "上一段尾巴", "words": []}]
    nxt = [{"start": 180.0, "end": 183.0, "text": "第二段開頭很重要", "words": []},
           {"start": 184.0, "end": 186.0, "text": "中間內容", "words": []}]
    merged = append_monotonic(prev, nxt)
    assert [s["text"] for s in merged] == ["上一段尾巴", "第二段開頭很重要", "中間內容"]
    _assert_monotonic(merged)


def test_append_monotonic_pushes_when_previous_has_no_room():
    merged = append_monotonic([{"start": 10.0, "end": 12.0, "text": "甲", "words": []}],
                              [{"start": 10.05, "end": 10.1, "text": "乙", "words": []}])
    assert [s["text"] for s in merged] == ["甲", "乙"]
    assert merged[1]["start"] >= merged[0]["end"] and merged[1]["end"] - merged[1]["start"] >= MIN_SEG - 1e-9


def test_tiny_last_chunk_does_not_exceed_audio_end():
    out = align_texts_to_whisper(["好。", "對。"], [], dur=0.05, offset=360.0)
    assert "".join(s["text"] for s in out) == "好。對。"
    assert out[0]["start"] >= 360.0 and out[-1]["end"] <= 360.05 + 1e-9


def test_spaced_language_merge_keeps_word_boundary():
    out = align_texts_to_whisper(["Hello.", "World."], [], dur=0.1, offset=0.0, lang="en")
    assert len(out) == 1 and out[0]["text"] == "Hello. World."


# ---------- M1：在詞間空檔切段 ----------

def _speech(start, end, step=0.5, gap_at=None):
    """每 step 秒一個詞；gap_at=(a, b) 時該區間沒有詞（停頓）。"""
    segs, t = [], start
    while t < end:
        if not (gap_at and gap_at[0] <= t < gap_at[1]):
            segs.append(_w(t, t + step * 0.9, "字"))
        t += step
    return segs


def _inside_word(t, segs):
    return any(w["start"] < t < w["end"] for s in segs for w in s["words"])


def test_cut_points_land_in_largest_pause_not_inside_words():
    w = _speech(0, 400, gap_at=(190.0, 192.0))
    ranges = choose_chunk_ranges(w, 400.0, target=180)
    assert ranges[0] == (0.0, ranges[0][1]) and ranges[-1][1] == 400.0
    assert all(a[1] == b[0] for a, b in zip(ranges, ranges[1:]))  # 連續、無縫
    assert 190.0 <= ranges[0][1] <= 192.0  # 切在 2 秒停頓裡
    for a, _ in ranges[1:]:
        assert not _inside_word(a, w)


def test_cut_respects_window_bounds_and_long_silence():
    # 150 秒後完全沒聲音直到 400 秒：切點必須落在 [144, 207] 的靜音內
    w = _speech(0, 150)
    ranges = choose_chunk_ranges(w, 400.0, target=180)
    assert 150 <= ranges[0][1] <= 180 * 1.15
    assert all(b - a <= 180 * 1.15 + 1e-6 for a, b in ranges)


def test_short_audio_is_single_chunk_and_no_words_cuts_at_target():
    assert choose_chunk_ranges([], 100.0) == [(0.0, 100.0)]
    ranges = choose_chunk_ranges([], 500.0, target=180)
    assert ranges[0] == (0.0, 180.0) and ranges[-1][1] == 500.0
    assert choose_chunk_ranges([], 0.0) == []


def test_last_word_running_past_target_is_not_split():
    # 唯一的長詞橫跨 170~200 秒、之後靜音：不能切在 180（詞中間）
    w = [_w(0, 5, "開頭"), _w(170.0, 200.0, "很長的詞")]
    ranges = choose_chunk_ranges(w, 400.0, target=180)
    assert not _inside_word(ranges[0][1], w)


# ---------- M4：高準確度模式的音樂 ----------

def _song_whisper(a, b):
    return [_w(t, t + 4.0, "啦啦啦我愛你", lp=-0.8) for t in range(a, b, 5)]


def test_music_span_with_repeated_lyrics_becomes_music_marker():
    lecture = [{"start": float(t), "end": t + 4.0, "text": f"今天講第{t}個重點內容。", "avg_logprob": -0.1, "words": []}
               for t in range(0, 60, 5)]
    lyrics = [{"start": float(t), "end": t + 4.0, "text": "啦啦啦我愛你", "avg_logprob": -0.1, "words": []}
              for t in range(60, 200, 5)]
    w = [_w(t, t + 4.0, "今天讲重点") for t in range(0, 60, 5)] + _song_whisper(60, 200)
    combined = replace_music_spans(lecture + lyrics, w, "zh")
    segs = postprocess(combined, "", "zh", log=lambda m: None)
    assert any(s.get("music") for s in segs)
    assert not any("啦啦啦" in s["text"] for s in segs)
    assert any("重點內容" in s["text"] for s in segs)  # 講課部分保留


def test_low_confidence_lecture_with_dense_text_is_not_music():
    # Whisper 小模型信心低（收音差），但 Qwen 聽出密集、不重複的講課內容：不可當成音樂
    lines = ["今天先複習上週的梯度下降", "學習率太大的時候會發散", "所以我們要畫損失函數的曲線",
             "大家看投影片上這張圖", "橫軸是訓練的回合數", "縱軸是驗證集上的錯誤率", "如果驗證錯誤開始上升",
             "代表模型已經過擬合了", "這時候可以加正規化", "或者乾脆提早停止訓練", "另一個方法是資料增強",
             "把圖片旋轉翻轉再丟進去", "期中考會考這一段喔", "接下來進入反向傳播", "它其實就是連鎖律",
             "從輸出層一路往回算偏微分", "每一層都要存前向的結果", "記憶體用量因此變大",
             "有沒有同學有問題", "沒有的話我們休息十分鐘"]
    qwen = [{"start": float(t), "end": t + 8.0, "avg_logprob": -0.1, "words": [], "text": ln}
            for ln, t in zip(lines, range(0, 200, 10))]
    w = [_w(t, t + 8.0, f"含糊不清{t}", lp=-0.9) for t in range(0, 200, 10)]
    assert replace_music_spans(qwen, w, "zh") == qwen


# ---------- M3：Qwen3 context 只放使用者術語 ----------

def test_qwen_context_only_user_terms():
    assert build_qwen_context("") == "" and build_qwen_context(None) == ""
    assert build_qwen_context("梯度下降, Transformer https://x.y/z #tag a@b.c").split() == ["梯度下降,", "Transformer"]
    assert len(build_qwen_context("詞" * 500)) == QWEN_CONTEXT_CHARS
