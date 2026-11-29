"""高準確度雙軌流程的跨段落邏輯（server/align.py，純邏輯、不碰 GPU）。

涵蓋：段落尾端時間溢出、跨段落合併不丟句、靜音點切段、音樂區段、極短段落。"""
import pytest

from align import (MIN_SEG, align_texts_to_whisper, append_monotonic, choose_chunk_ranges,
                   replace_music_spans, split_qwen_text)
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
            assert abs(s["words"][0]["start"] - s["start"]) < 0.006  # 只容許四捨五入誤差
            assert abs(s["words"][-1]["end"] - s["end"]) < 0.006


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


# ---------- 沒有標點的長句：依實際停頓斷句 ----------

def _timed_words(phrases, start=0.0, char_sec=0.2, pause=0.6):
    """依片語產生 Whisper 詞級時間：片語內連續、片語之間停頓 pause 秒。"""
    segs, t = [], start
    for ph in phrases:
        segs.append({"start": t, "end": t + len(ph) * char_sec, "text": ph, "avg_logprob": -0.2,
                     "words": [{"word": ph, "start": t, "end": t + len(ph) * char_sec}]})
        t += len(ph) * char_sec + pause
    return segs, t


PHRASES = ["個人的一個投資策略", "我個人喜歡買那種防禦型的股票", "怎麼樣叫防禦性", "就是它的現金流相對的穩定",
           "然後這間公司也夠大", "然後它目前處於低點"]


def test_unpunctuated_long_text_breaks_at_pauses_not_mid_word():
    pytest.importorskip("jieba")  # 依賴 jieba 的實際斷詞結果
    text = "".join(PHRASES)  # Qwen 完全沒給標點
    w, total = _timed_words(PHRASES)
    out = align_texts_to_whisper(split_qwen_text(text, "zh"), w, dur=total + 1)
    assert "".join(s["text"] for s in out) == text  # 一字不少
    assert all(len(s["text"]) <= 28 for s in out)
    # 每個切點都落在片語交界（講者停頓處），不會切成「防／禦」
    boundaries, acc = set(), ""
    for ph in PHRASES:
        acc += ph
        boundaries.add(len(acc))
    acc = ""
    for s in out[:-1]:
        acc += s["text"]
        assert len(acc) in boundaries, s["text"]
    _assert_monotonic(out)


def test_word_times_keep_real_pauses():
    w, total = _timed_words(["今天天氣很好", "我們出去玩"], pause=2.0)
    out = align_texts_to_whisper(["今天天氣很好我們出去玩"], w, dur=total)
    words = [x for s in out for x in s["words"]]
    gaps = [b["start"] - a["end"] for a, b in zip(words, words[1:])]
    assert max(gaps) >= 1.5  # 真實停頓被保留，而不是整句平均分配


def test_long_text_without_anchors_still_respects_line_limit():
    text = "這是一段完全沒有標點而且整段都對不到任何時間錨點的超長字幕內容需要被切成好幾行才行"
    out = align_texts_to_whisper([text], [], dur=10.0)
    assert "".join(s["text"] for s in out) == text and all(len(s["text"]) <= 28 for s in out)


def test_spaced_language_long_line_breaks_only_between_words():
    words = ("so today we are going to talk about gradient descent and why the learning rate matters so much "
             "when you train a neural network on a very large dataset").split()
    text = " ".join(words)
    w = [{"start": 0.0, "end": 20.0, "text": text, "avg_logprob": -0.2,
          "words": [{"word": " " + x, "start": i * 0.4, "end": i * 0.4 + 0.3} for i, x in enumerate(words)]}]
    out = align_texts_to_whisper([text], w, dur=21.0, lang="en")
    assert " ".join(s["text"] for s in out) == text
    assert all(s["text"].split()[0] in words and s["text"].split()[-1] in words for s in out)
    assert all(len(s["text"]) <= 84 for s in out)


def test_fast_speech_without_pauses_cuts_at_whisper_word_boundary():
    # 講很快、詞與詞之間完全沒停頓：仍要切在 Whisper 的詞界，不可切成「股／票」
    phrases = ["我個人", "喜歡", "買", "那種", "防禦型", "的", "股票", "怎麼樣", "叫", "防禦性", "就是", "它的",
               "現金流", "相對的", "穩定"]
    w, total = _timed_words(phrases, pause=0.0)
    text = "".join(phrases)
    out = align_texts_to_whisper([text], w, dur=total)
    assert "".join(s["text"] for s in out) == text and all(len(s["text"]) <= 28 for s in out)
    boundaries, acc = set(), ""
    for ph in phrases:
        acc += ph
        boundaries.add(len(acc))
    assert len(out[0]["text"]) in boundaries, out[0]["text"]


def test_split_pieces_never_overlap_even_if_word_times_overlap():
    from align import split_by_pauses
    text = "甲" * 20 + "乙" * 20
    # 刻意讓相鄰字的時間互相重疊（end 比下一字 start 晚 0.3 秒）
    words = [{"word": ch, "start": i * 0.2, "end": i * 0.2 + 0.5} for i, ch in enumerate(text)]
    out = split_by_pauses([{"start": 0.0, "end": 8.3, "text": text, "words": words, "avg_logprob": -0.1}], "zh")
    assert len(out) >= 2 and "".join(s["text"] for s in out) == text
    _assert_monotonic(out)


# ---------- 第二輪：斷詞、時間不重疊、退路 ----------

def _char_level_whisper(phrases, char_sec=0.2):
    """模擬 whisper-small 中文幾乎一字一詞、講很快沒有停頓：每個字都是 Whisper 詞首，無法分辨詞界。"""
    text = "".join(phrases)
    words = [{"word": ch, "start": i * char_sec, "end": (i + 1) * char_sec} for i, ch in enumerate(text)]
    return [{"start": 0.0, "end": len(text) * char_sec, "text": text, "avg_logprob": -0.2, "words": words}], text


def test_jieba_keeps_chinese_words_intact_when_whisper_gives_no_hint():
    pytest.importorskip("jieba")  # 依賴 jieba 的實際斷詞結果
    phrases = ["然後", "它", "目前", "處於", "低點", "我", "昨天", "已經", "找", "好", "了", "而且", "我", "買", "股票",
               "喜歡", "買", "綠", "不", "買", "紅", "就是", "它", "一定", "要", "跌", "的", "時候", "我", "才", "買"]
    w, text = _char_level_whisper(phrases)
    out = align_texts_to_whisper([text], w, dur=w[0]["end"] + 1)
    assert "".join(s["text"] for s in out) == text and all(len(s["text"]) <= 28 for s in out)
    boundaries, acc = set(), ""
    for ph in phrases:
        acc += ph
        boundaries.add(len(acc))
    acc = ""
    for s in out[:-1]:
        acc += s["text"]
        assert len(acc) in boundaries, s["text"]  # 不會切成「股／票」「時／候」


def test_without_jieba_still_splits_safely(monkeypatch):
    import align
    monkeypatch.setattr(align, "_jieba", False)
    w, text = _char_level_whisper(["我們今天要講的是梯度下降法"] * 4)
    out = align_texts_to_whisper([text], w, dur=w[0]["end"] + 1)
    assert "".join(s["text"] for s in out) == text and all(len(s["text"]) <= 28 for s in out)
    _assert_monotonic(out)


def test_lines_are_balanced_when_no_signal_at_all():
    # 日文（不跑 jieba）、時間均勻、沒有停頓也沒有 Whisper 詞界：不要一律塞滿上限，行長要接近目標
    text = "あ" * 70
    out = align_texts_to_whisper([text], [], dur=14.0, lang="ja")
    lens = [len(s["text"]) for s in out]
    assert sum(lens) == 70 and max(lens) <= 30
    # 目標行長 = (soft 18 + hard 30) / 2 = 24：不可一律塞滿 30，也不可一律切在最短的 18
    assert all(abs(n - 24) <= 3 for n in lens), lens


def test_words_inside_a_segment_never_overlap():
    from align import _fit_words
    words = [{"word": c, "start": i * 0.2, "end": i * 0.2 + 0.5} for i, c in enumerate("今天天氣很好")]
    fitted = _fit_words(words, 0.0, 1.5)
    for a, b in zip(fitted, fitted[1:]):
        assert a["end"] <= b["start"] + 1e-9 and a["start"] <= a["end"]
    assert fitted[0]["start"] == 0.0 and fitted[-1]["end"] == 1.5


def test_token_words_tolerates_normalization_length_mismatch():
    from align import _token_words
    # 「İ」lower() 後變 2 個字元：逐詞元正規化與整句不一致，不可整句放棄真實時間
    words = _token_words("İstanbul 很大", [0.0, 0.1, 0.2, 0.3, 0.4], [0.1, 0.2, 0.3, 0.4, 0.5], "zh")
    assert words is not None and "".join(w["word"] for w in words) == "İstanbul 很大"
    assert all(w["start"] <= w["end"] for w in words)


def test_long_silence_protection_never_yields_zero_length_lines():
    # 一句 40 字的話，前半在 0~4 秒、後半在 100~104 秒（中間 96 秒空檔）：要在靜音處拆成兩句、各自留在自己的時間，
    # 而且每行都有可讀的顯示時間，不可出現 0 秒字幕
    a_part, b_part = "前半段講的內容在這裡大家聽好喔前半段", "後半段講的內容在這裡大家記得喔後半段結束"
    w = [_w(0.0, 4.0, a_part), _w(100.0, 104.0, b_part)]
    out = align_texts_to_whisper([a_part + b_part], w, dur=110.0)
    assert "".join(s["text"] for s in out) == a_part + b_part
    # 前半段的字要留在 0~4 秒、後半段在 100~104 秒，不可整句被壓到同一邊
    assert out[0]["start"] < 1.0 and out[0]["end"] <= 4.5 and out[0]["text"].startswith("前半段")
    assert any(s["start"] >= 99.0 and s["text"].startswith("後半段") for s in out)
    assert all(s["end"] - s["start"] >= 0.3 - 1e-9 for s in out), [(s["start"], s["end"]) for s in out]
    _assert_monotonic(out)


def test_does_not_split_between_english_letters_in_chinese_text():
    # Qwen 偶爾把 GTA、all in 寫成「g t a」「all in」：中文句裡不可切成「g／t a」
    text = "我們老闆明明就不用當g t a搶錢也可以過得很好而且他每天都在玩all in的遊戲"
    toks_ok = lambda out: all(not (a["text"][-1:].isascii() and a["text"][-1:].isalnum()
                                   and b["text"][:1].isascii() and b["text"][:1].isalnum())
                              for a, b in zip(out, out[1:]))
    out = align_texts_to_whisper([text], [], dur=12.0)
    assert "".join(s["text"] for s in out).replace(" ", "") == text.replace(" ", "")
    assert toks_ok(out), [s["text"] for s in out]
