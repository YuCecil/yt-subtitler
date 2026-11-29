"""split_by_pauses 的每個訊號／權重與對齊細節，各自用「只有這一個訊號」的資料釘住（防止改壞權重而測試照過）。

日文（ja：soft 18、hard 30、目標行長 24，不跑 jieba）＋均勻逐字時間＝沒有任何訊號的基準；
在某一處只加一個訊號，切點就必須移到那裡。"""
import pytest

import align
from align import align_texts_to_whisper, append_monotonic, choose_chunk_ranges, split_by_pauses
from postprocess import postprocess, split_segment


def _seg(text, char_sec=0.2, pause_before=None, heads=None, lang_start=0.0):
    """逐字詞元、均勻時間；pause_before={字位置: 秒} 在該字之前插入停頓；heads={字位置: 1|2}。"""
    words, t = [], lang_start
    for i, ch in enumerate(text):
        t += (pause_before or {}).get(i, 0.0)
        w = {"word": ch, "start": round(t, 3), "end": round(t + char_sec, 3)}
        if heads and i in heads:
            w["head"] = heads[i]
        words.append(w)
        t += char_sec
    return {"start": words[0]["start"], "end": words[-1]["end"], "text": text, "words": words, "avg_logprob": -0.1}


def _cuts(out):
    acc, cuts = 0, []
    for s in out[:-1]:
        acc += len(s["text"])
        cuts.append(acc)
    return cuts


def _check(out, text):
    assert "".join(s["text"] for s in out) == text
    for a, b in zip(out, out[1:]):
        assert b["start"] >= a["end"] - 1e-9
    assert all(s["end"] > s["start"] for s in out)


JA = "あ" * 60


def test_baseline_without_signals_cuts_at_target_length():
    out = split_by_pauses([_seg(JA)], "ja")
    _check(out, JA)
    assert _cuts(out) == [24, 48]


def test_pause_alone_moves_the_cut():
    out = split_by_pauses([_seg(JA, pause_before={20: 1.2})], "ja")
    _check(out, JA)
    assert _cuts(out)[0] == 20


def test_punctuation_alone_moves_the_cut():
    text = JA[:19] + "、" + JA[20:]
    out = split_by_pauses([_seg(text)], "ja")
    _check(out, text)
    assert _cuts(out)[0] == 20 and out[0]["text"].endswith("、")


@pytest.mark.parametrize("head", [2, 1])
def test_whisper_sentence_or_word_head_alone_moves_the_cut(head):
    out = split_by_pauses([_seg(JA, heads={19: head})], "ja")
    _check(out, JA)
    assert _cuts(out)[0] == 19


def test_signal_strengths_are_ordered():
    # Whisper 句首（0.4）勝過 0.3 秒停頓；0.6 秒停頓勝過句首
    out = split_by_pauses([_seg(JA, pause_before={20: 0.3}, heads={22: 2})], "ja")
    assert _cuts(out)[0] == 22
    out = split_by_pauses([_seg(JA, pause_before={20: 0.6}, heads={22: 2})], "ja")
    assert _cuts(out)[0] == 20
    # 標點（0.5）勝過詞首（0.15）
    text = JA[:21] + "、" + JA[22:]
    out = split_by_pauses([_seg(text, heads={19: 1})], "ja")
    assert _cuts(out)[0] == 22
    # 1.2 秒停頓勝過標點
    out = split_by_pauses([_seg(text, pause_before={20: 1.2})], "ja")
    assert _cuts(out)[0] == 20


def test_ties_pick_the_earlier_cut():
    # 20 與 28 距目標 24 一樣遠、停頓一樣長：同分取前面（嚴格大於才換）
    out = split_by_pauses([_seg(JA, pause_before={20: 1.0, 28: 1.0})], "ja")
    assert _cuts(out)[0] == 20


def test_no_line_shorter_than_soft_and_no_orphan_tail():
    # 第 6 字前長停頓：不可切出 6 字的短行
    out = split_by_pauses([_seg(JA, pause_before={6: 2.0})], "ja")
    assert _cuts(out)[0] >= 18
    # 36 字、第 30 字前停頓：切在 30 會只剩 6 字尾巴（< soft//2 = 9），必須切在別處
    text = "あ" * 36
    out = split_by_pauses([_seg(text, pause_before={30: 1.2})], "ja")
    _check(out, text)
    assert all(len(s["text"]) >= 9 for s in out)


def test_long_pause_can_override_mid_word_penalty_but_short_cannot():
    pytest.importorskip("jieba")
    text = "我們今天要講的是梯度下降法然後再來看看反向傳播的時候到底要怎麼計算才會比較好"
    starts = align.zh_word_starts(text)
    p = next(i for i in range(19, 27) if i not in starts)  # 一個 jieba 詞中間的位置
    out = split_by_pauses([_seg(text, pause_before={p: 1.5})], "zh")
    _check(out, text)
    assert _cuts(out)[0] == p  # 停頓 1.5 秒 > 斷詞扣分 1.0：相信講者真的停在這裡
    out = split_by_pauses([_seg(text, pause_before={p: 0.5})], "zh")
    assert _cuts(out)[0] != p and _cuts(out)[0] in starts  # 0.5 秒不夠：仍切在詞界


@pytest.mark.parametrize("k", range(8, 22))
def test_never_cuts_inside_spaced_english_acronym_in_chinese(k):
    text = "我" * k + " g t a" + "你" * 40
    words, t = [], 0.0
    for tok in align._TOKEN_RE.findall(text):
        words.append({"word": tok, "start": t, "end": t + 0.2})
        t += 0.2
    seg = {"start": 0.0, "end": t, "text": text, "words": words, "avg_logprob": -0.1}
    out = split_by_pauses([seg], "zh")
    assert "".join(s["text"] for s in out).replace(" ", "") == text.replace(" ", "")
    for a, b in zip(out, out[1:]):
        assert not (a["text"][-1:].isascii() and a["text"][-1:].isalnum() and b["text"][:1].isascii()), (a, b)


def test_spaced_language_never_splits_hyphenated_words():
    text = ("this is a state-of-the-art approach to large-scale machine-learning problems that "
            "researchers in the deep-learning community have been working on for a very long time now")
    words, t = [], 0.0
    for tok in align._TOKEN_RE.findall(text):
        words.append({"word": tok, "start": t, "end": t + 0.15})
        t += 0.15
    out = split_by_pauses([{"start": 0.0, "end": t, "text": text, "words": words, "avg_logprob": -0.1}], "en")
    assert " ".join(s["text"] for s in out) == text
    for s in out:
        assert not s["text"].startswith("-") and not s["text"].endswith("-")


def test_lines_never_start_with_punctuation():
    text = ("我們" * 9 + "，" + "然後" * 10 + "。" + "接著" * 12)
    out = split_by_pauses([_seg(text)], "zh")
    _check(out, text)
    assert not any(s["text"][:1] in "，。、！？" for s in out)


def test_merge_keeps_space_between_english_sentences():
    # 3 句英文擠在段落最後 0.25 秒：放不下會併句，併句後 words 也要保留分隔空白（不可變成「one.And」）
    texts = ["Here is the first sentence.", "Here is the second one.", "And the final third."]
    w = [{"start": 9.75, "end": 10.0, "text": " ".join(texts), "avg_logprob": -0.2,
          "words": [{"word": " " + x, "start": 9.75 + i * 0.01, "end": 9.76 + i * 0.01}
                    for i, x in enumerate(" ".join(texts).split())]}]
    out = align_texts_to_whisper(texts, w, dur=10.0, lang="en")
    for s in out:
        assert "".join(x["word"] for x in s["words"]).strip() == s["text"]
    final = postprocess(out, "", "en", log=lambda m: None)
    joined = " ".join(s["text"] for s in final)
    assert ".And" not in joined and ".Here" not in joined


def test_second_chunk_offset_keeps_real_word_times():
    phrases = ["個人的一個投資策略", "我個人喜歡買那種防禦型的股票", "怎麼樣叫防禦性", "就是它的現金流相對的穩定"]
    def whisper():
        segs, t = [], 0.0
        for ph in phrases:
            segs.append({"start": t, "end": t + len(ph) * 0.2, "text": ph, "avg_logprob": -0.2,
                         "words": [{"word": ph, "start": t, "end": t + len(ph) * 0.2}]})
            t += len(ph) * 0.2 + 0.6
        return segs, t
    w, total = whisper()
    text = "".join(phrases)
    a = align_texts_to_whisper([text], w, dur=total + 1, offset=0.0)
    b = align_texts_to_whisper([text], w, dur=total + 1, offset=360.0)
    assert [s["text"] for s in a] == [s["text"] for s in b]
    for x, y in zip(a, b):
        assert abs((y["start"] - 360.0) - x["start"]) < 0.011 and abs((y["end"] - 360.0) - x["end"]) < 0.011
        assert all(wd["end"] > wd["start"] for wd in y["words"] if align.norm_chars(wd["word"]))  # 逐字時間沒被壓扁
        assert abs(y["words"][0]["start"] - y["start"]) < 0.006


def test_long_silence_inside_unpunctuated_sentence_keeps_each_part_at_its_time():
    first = "我們今天先來講股票的基本概念還有防禦型投資人怎麼選"
    second = "擇適合自己的標的然後接下來我們再說明債券與基金的差別"
    w = [{"start": 0.0, "end": len(first) * 0.2, "text": first, "avg_logprob": -0.2,
          "words": [{"word": first, "start": 0.0, "end": len(first) * 0.2}]},
         {"start": 70.0, "end": 70 + len(second) * 0.2, "text": second, "avg_logprob": -0.2,
          "words": [{"word": second, "start": 70.0, "end": 70 + len(second) * 0.2}]}]
    out = align_texts_to_whisper([first + second], w, dur=80.0)
    assert "".join(s["text"] for s in out) == first + second
    assert out[0]["start"] < 0.5 and out[0]["text"].startswith("我們今天")
    for s in out:
        mid = (s["start"] + s["end"]) / 2
        assert mid < 8.0 or mid > 69.0, s  # 沒有任何一行落在 6~70 秒的靜音裡
        if s["text"].startswith("擇適合"):
            assert s["start"] >= 69.5


def test_few_anchors_fall_back_without_error():
    # 只有零星單字對得上（block.size < 2 不算錨點）：走比例分配，不可拋錯
    out = align_texts_to_whisper(["今天我們來講梯度下降法的原理"],
                                 [{"start": 0.0, "end": 5.0, "text": "的 是 了", "avg_logprob": -0.2,
                                   "words": [{"word": c, "start": i, "end": i + 0.5} for i, c in enumerate("的是了")]}],
                                 dur=6.0)
    assert "".join(s["text"] for s in out) == "今天我們來講梯度下降法的原理"
    assert out[0]["start"] >= 0.0 and out[-1]["end"] <= 6.0


def test_append_monotonic_keeps_real_word_times_and_heads():
    a = {"start": 0.0, "end": 10.0, "text": "今天天氣很好",
         "words": [{"word": c, "start": i * 1.5, "end": i * 1.5 + 0.4, "head": 1} for i, c in enumerate("今天天氣很好")]}
    b = {"start": 6.0, "end": 12.0, "text": "然後", "words": [{"word": "然", "start": 6.0, "end": 7.0}]}
    m = append_monotonic([a], [b])
    assert m[0]["end"] == 6.0
    assert m[0]["words"][1] == {"word": "天", "start": 1.5, "end": 1.9, "head": 1}  # 沒被換回均分
    assert m[0]["words"][-1]["end"] <= 6.0


def test_qwen_confidence_constant_keeps_sentences_and_never_becomes_music():
    segs = [{"start": float(t), "end": t + 4.0, "text": f"這是第{t}秒的講課內容，大家注意聽",
             "avg_logprob": align.QWEN_LOGPROB, "words": []} for t in range(0, 300, 5)]
    out = postprocess(segs, "", "zh", log=lambda m: None)
    assert len(out) >= len(segs) and not any(s.get("music") for s in out)


def test_chunk_cut_respects_long_word_overlapping_later_words():
    # 長詞 170~200 秒，和它重疊的短詞 175~176：空檔要從 200 秒算起，不可切在長詞中間
    w = [{"start": float(t), "end": t + 1.0, "text": "字", "words": [{"word": "字", "start": float(t), "end": t + 1.0}]}
         for t in range(170)]  # 前面講話連續不斷，沒有其他空檔可選
    w += [{"start": 170.0, "end": 200.0, "text": "長", "words": [{"word": "長", "start": 170.0, "end": 200.0},
                                                               {"word": "短", "start": 175.0, "end": 176.0}]},
          {"start": 201.0, "end": 202.0, "text": "後", "words": [{"word": "後", "start": 201.0, "end": 202.0}]}]
    w += [{"start": float(t), "end": t + 1.0, "text": "字", "words": [{"word": "字", "start": float(t), "end": t + 1.0}]}
          for t in range(202, 400)]  # 後面也連續講話
    cut = choose_chunk_ranges(w, 400.0, target=180)[0][1]
    assert not (170.0 < cut < 200.0)


@pytest.mark.parametrize("text,must_end", [
    ("一二三四五六七八九十一二三四五六七 all right 好的我們繼續往下講下一個主題吧", "七"),  # 中文 → 英文
    ("一二三四五六七八九十一二三四五 okay 中文接著講下去然後再講更多的內容吧", "okay"),  # 英文 → 中文
])
def test_space_between_chinese_and_english_is_still_a_break(text, must_end):
    from align import make_words
    out = split_segment({"start": 0.0, "end": 10.0, "text": text, "words": make_words(text, 0.0, 10.0)}, "zh")
    assert any(s["text"].endswith(must_end) for s in out[:-1]), [s["text"] for s in out]


def test_fast_mode_line_does_not_overflow_with_long_english_word():
    from align import make_words
    text = "因為一二三四五六七八九十一二三四五六七八九十一 Hyperparameter 這個東西很重要"
    out = split_segment({"start": 0.0, "end": 10.0, "text": text, "words": make_words(text, 0.0, 10.0)}, "zh")
    assert all(len(s["text"]) <= 28 for s in out), [s["text"] for s in out]


def test_short_sentence_across_long_silence_is_split_into_two_lines():
    # 不到單行上限的短句，中間隔 60 秒靜音：不可變成一條顯示 60 秒的字幕
    w = [{"start": 0.0, "end": 1.0, "text": "前半段話", "avg_logprob": -0.2,
          "words": [{"word": "前半段話", "start": 0.0, "end": 1.0}]},
         {"start": 61.0, "end": 62.0, "text": "後半段話", "avg_logprob": -0.2,
          "words": [{"word": "後半段話", "start": 61.0, "end": 62.0}]}]
    out = align_texts_to_whisper(["前半段話後半段話"], w, dur=70.0)
    assert [s["text"] for s in out] == ["前半段話", "後半段話"]
    assert out[0]["end"] <= 1.5 and out[1]["start"] >= 60.5


def test_whisper_heads_are_carried_into_aligned_words():
    w = [{"start": 0.0, "end": 2.0, "text": "今天天氣", "avg_logprob": -0.2,
          "words": [{"word": "今天", "start": 0.0, "end": 1.0}, {"word": "天氣", "start": 1.0, "end": 2.0}]},
         {"start": 2.5, "end": 4.5, "text": "很好喔", "avg_logprob": -0.2,
          "words": [{"word": "很好喔", "start": 2.5, "end": 4.5}]}]
    out = align_texts_to_whisper(["今天天氣很好喔"], w, dur=5.0)
    heads = {wd["word"]: wd.get("head") for s in out for wd in s["words"]}
    assert heads["今"] == 2 and heads["天氣"[0]] in (1, 2) and heads["很"] == 2 and heads.get("氣") is None


def test_append_monotonic_shifted_sentence_keeps_real_word_times():
    a = {"start": 4.9, "end": 5.0, "text": "前一句", "words": [{"word": "前一句", "start": 4.9, "end": 5.0}]}
    b = {"start": 4.95, "end": 9.0, "text": "後面這句",
         "words": [{"word": "後", "start": 4.95, "end": 5.2}, {"word": "面", "start": 7.0, "end": 7.3},
                   {"word": "這", "start": 7.3, "end": 8.0}, {"word": "句", "start": 8.0, "end": 9.0}]}
    m = append_monotonic([a], [b])
    assert m[1]["start"] == 5.0
    assert m[1]["words"][0]["start"] == 5.0  # words 跟著句子一起挪，不可早於句子開頭
    assert m[1]["words"][1]["start"] == 7.0  # 只把第一個字往後挪，其餘保留真實時間（不換回均分）


def test_never_cuts_right_before_punctuation_even_after_a_pause():
    text = "あ" * 21 + "、" + "あ" * 38
    out = split_by_pauses([_seg(text, pause_before={21: 1.5})], "ja")  # 停頓在頓號「前面」
    _check(out, text)
    assert not any(s["text"].startswith("、") for s in out)


@pytest.mark.parametrize("a,b,c", [(1, 43, 40), (29, 37, 20), (41, 41, 40)])
def test_spaced_fallback_still_cuts_only_between_words(a, b, c):
    # 英文：「a…a-b…b」是連字號長詞，沒有合格切點時走退路；退路也必須切在空白，不可切在「-」或詞中間
    text = "x" * a + " " + "a" * b + "-" + "b" * c + " c" * 3
    words = [{"word": tok, "start": i * 0.05, "end": i * 0.05 + 0.05}
             for i, tok in enumerate(align._TOKEN_RE.findall(text))]
    out = split_by_pauses([{"start": 0.0, "end": len(words) * 0.05, "text": text, "words": words,
                            "avg_logprob": -0.1}], "en")
    assert "".join(s["text"] for s in out).replace(" ", "") == text.replace(" ", "")
    assert not any(s["text"].startswith(("-", "b")) for s in out)


def test_squeezed_word_times_are_redistributed():
    # 字的時間全被擠在句尾（長靜音保護等）：切出的行不可只有 0 秒，改依字數重分配
    text = "あ" * 60
    words = [{"word": c, "start": 9.9, "end": 9.9} for c in text]
    words[-1]["end"] = 10.0
    out = split_by_pauses([{"start": 0.0, "end": 10.0, "text": text, "words": words, "avg_logprob": -0.1}], "ja")
    _check(out, text)
    assert all(s["end"] - s["start"] >= 0.3 for s in out)


def test_fast_mode_two_english_words_do_not_push_line_over_limit():
    from align import make_words
    text = "我們今天來講 GPU Hyperparameter tuning and optimization 這件事情喔"
    out = split_segment({"start": 0.0, "end": 10.0, "text": text, "words": make_words(text, 0.0, 10.0)}, "zh")
    assert all(len(s["text"]) <= 28 for s in out), [s["text"] for s in out]
    assert "".join(s["text"] for s in out).replace(" ", "") == text.replace(" ", "")


def test_single_char_coincidence_is_not_an_anchor():
    # 句尾的「的」剛好和 50 秒處 Whisper 的「的」一樣：單一字元不可當錨點，否則整句被拉到 50 秒
    w = [{"start": 0.0, "end": 3.0, "text": "今天天氣很好", "avg_logprob": -0.2,
          "words": [{"word": "今天天氣很好", "start": 0.0, "end": 3.0}]},
         {"start": 50.0, "end": 50.6, "text": "啊的", "avg_logprob": -0.2,
          "words": [{"word": "啊的", "start": 50.0, "end": 50.6}]}]
    out = align_texts_to_whisper(["今天天氣很好的"], w, dur=60.0)
    assert len(out) == 1 and out[0]["end"] < 5.0



# ---------- 第三輪審查補的案例 ----------

def _ww(words):
    return {"start": words[0]["start"], "end": words[-1]["end"], "text": "".join(w["word"] for w in words),
            "words": words, "avg_logprob": -0.2}


def test_fast_mode_never_cuts_inside_one_english_word_split_into_fragments():
    # Whisper 把 Harness 吐成「H」＋「arness」：不可切成「…加上H／arness」，要在單字前面斷
    seg = _ww([{"word": "AI", "start": 0.0, "end": 0.3}, {"word": " Agent", "start": 0.3, "end": 0.8},
               {"word": "基本", "start": 0.8, "end": 1.2}, {"word": "上", "start": 1.2, "end": 1.4},
               {"word": "就是", "start": 1.4, "end": 1.8}, {"word": "AI", "start": 1.8, "end": 2.1},
               {"word": " Model", "start": 2.1, "end": 2.8}, {"word": "加上", "start": 2.8, "end": 3.2},
               {"word": "H", "start": 3.2, "end": 3.5}, {"word": "arness", "start": 3.5, "end": 4.5}])
    assert [s["text"] for s in split_segment(seg, "zh")] == ["AI Agent基本上就是AI Model加上", "Harness"]


def test_fast_mode_hard_limit_does_not_cut_inside_english_fragments():
    # 前面只有 10 字（不到 soft，不會提早斷），「Xxxxxxxxxxxxxxxxli」讓這行剛好到 28 字上限，
    # 下一塊「ve」是同一個英文單字的碎片：寧可這行多一點，也不切成「…li／ve」
    words = [{"word": c, "start": i * 0.1, "end": i * 0.1 + 0.1} for i, c in enumerate("一二三四五六七八九十")]
    words += [{"word": "X" + "x" * 15 + "li", "start": 1.0, "end": 2.0}, {"word": "ve", "start": 2.0, "end": 2.1},
              {"word": " Coding", "start": 2.1, "end": 2.5}, {"word": "很好", "start": 2.5, "end": 2.7}]
    out = [s["text"] for s in split_segment(_ww(words), "zh")]
    assert not any(t.endswith("li") for t in out) and not any(t.startswith("ve") for t in out), out


def test_fast_mode_long_english_word_reaching_limit_mid_word_is_not_cut():
    # 10 個中文字後面接一個被拆成兩塊的長英文字：第一塊就讓這行到達上限，也不可在兩塊之間切開
    words = [{"word": c, "start": i * 0.1, "end": i * 0.1 + 0.1} for i, c in enumerate("一二三四五六七八九十")]
    words += [{"word": "Supercalifragilistic", "start": 1.0, "end": 2.0},
              {"word": "expialidocious", "start": 2.0, "end": 3.0}, {"word": "好", "start": 3.0, "end": 3.2}]
    out = [s["text"] for s in split_segment(_ww(words), "zh")]
    assert not any(t.endswith("Supercalifragilistic") for t in out), out


def test_fast_mode_early_break_waits_for_soft_and_skips_punctuation():
    # 不到 soft 字就遇到長英文詞：不可提早切出「我們今天」這種短行
    words = [{"word": c, "start": i * 0.1, "end": i * 0.1 + 0.1} for i, c in enumerate("我們今天")]
    words += [{"word": " Supercalifragilisticexpialidocious", "start": 0.4, "end": 1.4},
              {"word": "好", "start": 1.4, "end": 1.6}]
    out = [s["text"] for s in split_segment(_ww(words), "zh")]
    assert out[0] != "我們今天", out
    # 再接下一個詞會超過上限，但下一個是標點：不在標點前斷（行首不放標點）
    words = [{"word": c, "start": i * 0.1, "end": i * 0.1 + 0.1} for i, c in enumerate("一二三四五六七八九十" * 2 + "一二三四五六七")]
    words += [{"word": "，，", "start": 2.7, "end": 2.8}, {"word": "後面", "start": 2.8, "end": 3.0}]
    out = [s["text"] for s in split_segment(_ww(words), "zh")]
    assert not any(t[:1] == "，" for t in out), out


def test_fast_mode_chinese_early_break_only_at_jieba_word_boundary():
    pytest.importorskip("jieba")
    # 25 字＋「機」＋「器人。」：再接「器人。」會超過上限，但「機｜器人」不是詞界，不可提早切成「…機／器人。」
    head = "我們今天就來介紹一下這個新的技術然後看看它的"
    assert len(head) == 22
    head += "某一個"
    words = [{"word": c, "start": i * 0.1, "end": i * 0.1 + 0.1} for i, c in enumerate(head)]
    words += [{"word": "機", "start": 2.5, "end": 2.6}, {"word": "器人。", "start": 2.6, "end": 2.9}]
    out = [s["text"] for s in split_segment(_ww(words), "zh")]
    assert not any(t.endswith("機") for t in out), out


def test_fast_mode_lines_always_have_positive_duration():
    # Whisper 給了 0 秒長的字：切完的每一行仍要 end > start，而且不重疊
    words = [{"word": c, "start": 5.0, "end": 5.0} for c in "這是一段被擠成零秒的文字，" * 3]
    words[-1]["end"] = 6.0
    out = split_segment(_ww(words), "zh")
    assert len(out) >= 2
    assert all(s["end"] > s["start"] for s in out)
    assert all(b["start"] >= a["end"] for a, b in zip(out, out[1:]))
    assert out[0]["start"] >= 5.0 and out[-1]["end"] <= 6.0


def test_word_straddling_long_silence_starts_after_the_silence():
    w = [{"start": 0.0, "end": 2.0, "text": "前面中文 embe", "avg_logprob": -0.2,
          "words": [{"word": "前面中文", "start": 0.0, "end": 1.0}, {"word": " embe", "start": 1.0, "end": 2.0}]},
         {"start": 52.0, "end": 54.0, "text": "dding 後面中文", "avg_logprob": -0.2,
          "words": [{"word": "dding", "start": 52.0, "end": 53.0}, {"word": "後面中文", "start": 53.0, "end": 54.0}]}]
    out = align_texts_to_whisper(["前面中文 embedding 後面中文"], w, dur=60.0, lang="zh")
    assert [s["text"] for s in out] == ["前面中文", "embedding 後面中文"]
    assert out[1]["start"] >= 51.5 and all(s["end"] - s["start"] < 5 for s in out)


@pytest.mark.parametrize("lang,text,first,second", [
    ("ko", "오늘은 경사하강법 설명", ("오늘은", " 경사"), ("하강법", " 설명")),
    ("en", "this state-of-the-art model", ("this", " state-of"), ("-the-art", " model")),
])
def test_long_silence_split_in_spaced_language_keeps_words_whole(lang, text, first, second):
    w = [{"start": 0.0, "end": 1.0, "text": "".join(first), "avg_logprob": -0.2,
          "words": [{"word": first[0], "start": 0.0, "end": 0.5}, {"word": first[1], "start": 0.5, "end": 1.0}]},
         {"start": 20.0, "end": 21.0, "text": "".join(second), "avg_logprob": -0.2,
          "words": [{"word": second[0], "start": 20.0, "end": 20.5}, {"word": second[1], "start": 20.5, "end": 21.0}]}]
    out = align_texts_to_whisper([text], w, dur=25.0, lang=lang)
    assert " ".join(s["text"] for s in out) == text
    assert len(out) == 2 and out[0]["text"] == text.split(" ")[0] and out[1]["start"] >= 19.5


@pytest.mark.parametrize("gap,split", [(6.0, False), (10.0, True)])
def test_long_gap_threshold_is_about_eight_seconds(gap, split):
    w = [{"start": 0.0, "end": 1.0, "text": "前半段話", "avg_logprob": -0.2,
          "words": [{"word": "前半段話", "start": 0.0, "end": 1.0}]},
         {"start": 1.0 + gap, "end": 2.0 + gap, "text": "後半段話", "avg_logprob": -0.2,
          "words": [{"word": "後半段話", "start": 1.0 + gap, "end": 2.0 + gap}]}]
    out = align_texts_to_whisper(["前半段話後半段話"], w, dur=30.0)
    assert (len(out) == 2) is split


def test_sentence_without_any_anchor_is_not_stretched_across_silence():
    # 中間那句和 Whisper 完全對不上，前後兩句相隔 100 秒：中間那句不可被內插拉成 100 秒長
    w = [{"start": 0.0, "end": 3.0, "text": "今天天氣很好我們開始", "avg_logprob": -0.2,
          "words": [{"word": "今天天氣很好我們開始", "start": 0.0, "end": 3.0}]},
         {"start": 103.0, "end": 106.0, "text": "下課前最後一句話", "avg_logprob": -0.2,
          "words": [{"word": "下課前最後一句話", "start": 103.0, "end": 106.0}]}]
    out = align_texts_to_whisper(["今天天氣很好我們開始", "甲乙丙丁戊己庚辛", "下課前最後一句話"], w, dur=110.0)
    mid = next(s for s in out if s["text"] == "甲乙丙丁戊己庚辛")
    assert mid["end"] - mid["start"] <= 10.0


def test_lines_from_squeezed_tail_never_have_zero_duration():
    t = "我們今天要講的是梯度下降法與反向傳播演算法" * 16
    out = align_texts_to_whisper([t], [{"start": 9.85, "end": 10.0, "text": t, "avg_logprob": -0.2,
                                        "words": [{"word": t, "start": 9.85, "end": 10.0}]}], dur=10.0)
    assert "".join(s["text"] for s in out) == t
    assert all(s["end"] > s["start"] for s in out)
    final = postprocess(out, "", "zh", log=lambda m: None)
    assert all(s["end"] > s["start"] for s in final)


@pytest.mark.parametrize("lang,toks", [
    ("zh", ["HyperparameterOptimizationXX", "，", "這個參數很重要"]),
    ("th", ["A" * 54 + "ก", "้", "า"]),
])
def test_fallback_never_starts_a_line_with_punctuation_or_combining_mark(lang, toks):
    words = [{"word": x, "start": float(i), "end": float(i) + (0.0 if x in ("，", "้") else 1.0)} for i, x in enumerate(toks)]
    out = split_by_pauses([{"start": 0.0, "end": 3.0, "text": "".join(toks), "words": words}], lang)
    assert "".join(s["text"] for s in out) == "".join(toks)
    assert not any(s["text"][:1] in ("，", "้") for s in out)


def test_split_lines_have_no_leading_space_in_words():
    text = " ".join(["learning"] * 30)
    words = [{"word": tok, "start": i * 0.2, "end": i * 0.2 + 0.2} for i, tok in enumerate(align._TOKEN_RE.findall(text))]
    out = split_by_pauses([{"start": 0.0, "end": len(words) * 0.2, "text": text, "words": words}], "en")
    assert len(out) >= 2
    assert all(not s["words"][0]["word"].startswith(" ") for s in out)



# ---------- 第四輪審查補的案例 ----------

@pytest.mark.parametrize("raw", [
    [{"start": 0.0, "end": 0.0, "text": "零秒句", "words": [{"word": c, "start": 0.0, "end": 0.0} for c in "我們今天來講一段非常長的零秒測試字幕內容看它會怎麼處理喔"]}],
    [{"start": 4.5, "end": 5.0, "text": "前一句正常講話內容", "words": [{"word": "前一句正常講話內容", "start": 4.5, "end": 5.0}]},
     {"start": 5.0, "end": 5.0, "text": "這句是零秒原始句", "words": [{"word": "這句是零秒原始句", "start": 5.0, "end": 5.0}]}],
    [{"start": 5.0, "end": 5.0, "text": "沒有詞級時間的零秒句子", "words": []}],
])
def test_zero_length_raw_sentence_never_goes_negative_or_backwards(raw):
    for r in raw:
        r["avg_logprob"] = -0.2
    out = postprocess(raw, "", "zh", log=lambda m: None)
    assert all(s["start"] >= 0.0 and s["end"] > s["start"] for s in out)
    assert all(b["start"] >= a["end"] for a, b in zip(out, out[1:]))
    for s_out in out:  # 不可往前超出原句開頭
        assert s_out["start"] >= min(r["start"] for r in raw)


def test_positive_durations_merges_and_presses_back_inside_the_sentence():
    import postprocess as pp
    # 0.02 秒裡有 3 行：分不出 3 個 0.01 秒，要併成 2 行；全部壓在原句時間內
    lines = [{"start": 1.0, "end": 1.0, "text": "第一行"}, {"start": 1.0, "end": 1.0, "text": "第二行"},
             {"start": 1.0, "end": 1.02, "text": "第三行"}]
    out = pp._positive_durations(lines, {"start": 1.0, "end": 1.02})
    assert "".join(x["text"] for x in out) == "第一行第二行第三行" and len(out) == 2
    assert out[0]["start"] == 1.0 and out[-1]["end"] == 1.02
    assert all(x["end"] > x["start"] for x in out) and out[1]["start"] >= out[0]["end"]
    # 0 秒行擠在整句結尾：往後補 0.01 秒會超出整句結束，要往前壓回去
    lines = [{"start": 2.5, "end": 2.5, "text": "甲"}, {"start": 2.5, "end": 2.5, "text": "乙"}]
    out = pp._positive_durations(lines, {"start": 2.0, "end": 2.5})
    assert out[-1]["end"] == 2.5 and all(x["end"] > x["start"] for x in out)
    assert out[0]["start"] >= 2.0 and out[1]["start"] >= out[0]["end"]


@pytest.mark.parametrize("spaced,lines,expect", [
    (True, [{"start": 1.0, "end": 1.01, "text": "Hello"}, {"start": 1.01, "end": 1.01, "text": ", world"}], "Hello, world"),
    (True, [{"start": 1.0, "end": 1.01, "text": "알고리즘을"}, {"start": 1.01, "end": 1.01, "text": "설명하고"}], "알고리즘을 설명하고"),
    (False, [{"start": 1.0, "end": 1.01, "text": "我們"}, {"start": 1.01, "end": 1.01, "text": "今天"}], "我們今天"),
])
def test_positive_durations_merge_spacing_follows_language(spaced, lines, expect):
    import postprocess as pp
    out = pp._positive_durations(lines, {"start": 1.0, "end": 1.01}, spaced)
    assert out[0]["text"] == expect


@pytest.mark.parametrize("lang,toks,expect", [
    ("zh", ["HyperparameterOptimizationXXX", "，", "這個參數很重要"], ["HyperparameterOptimizationXXX，", "這個參數很重要"]),
    ("zh", ["HyperparameterOptimizationXX", "，", "。", "！"], ["HyperparameterOptimizationXX，。！"]),
])
def test_punctuation_after_overlong_word_hangs_on_the_same_line(lang, toks, expect):
    words = [{"word": x, "start": float(i), "end": float(i) + (1.0 if align.norm_chars(x, lang) else 0.0)}
             for i, x in enumerate(toks)]
    out = split_by_pauses([{"start": 0.0, "end": float(len(toks)), "text": "".join(toks), "words": words}], lang)
    assert [s["text"] for s in out] == expect


def test_thai_combining_mark_after_overlong_word_stays_attached():
    toks = ["A" * 55 + "ก", "้", "า"]
    words = [{"word": x, "start": float(i), "end": float(i) + 1.0} for i, x in enumerate(toks)]
    out = split_by_pauses([{"start": 0.0, "end": 3.0, "text": "".join(toks), "words": words}], "th")
    assert "".join(s["text"] for s in out) == "".join(toks)
    assert not any(s["text"][:1] == "้" for s in out)


@pytest.mark.parametrize("lang,first,second,text", [
    ("ko", "경사", ("하강법", " 설명"), "경사하강법 설명"),
    ("en", "state-of", ("-the-art", " model"), "state-of-the-art model"),
])
def test_first_word_straddling_silence_moves_whole_after_silence(lang, first, second, text):
    w = [{"start": 0.0, "end": 1.0, "text": first, "avg_logprob": -0.2, "words": [{"word": first, "start": 0.0, "end": 1.0}]},
         {"start": 20.0, "end": 21.0, "text": "".join(second), "avg_logprob": -0.2,
          "words": [{"word": second[0], "start": 20.0, "end": 20.5}, {"word": second[1], "start": 20.5, "end": 21.0}]}]
    out = align_texts_to_whisper([text], w, dur=25.0, lang=lang)
    assert [s["text"] for s in out] == [text] and out[0]["start"] >= 19.5


def test_long_silence_split_in_second_chunk_uses_offset():
    w = [{"start": 0.0, "end": 1.0, "text": "前面中文 embe", "avg_logprob": -0.2,
          "words": [{"word": "前面中文", "start": 0.0, "end": 0.5}, {"word": " embe", "start": 0.5, "end": 1.0}]},
         {"start": 52.0, "end": 54.0, "text": "dding 後面中文", "avg_logprob": -0.2,
          "words": [{"word": "dding", "start": 52.0, "end": 53.0}, {"word": "後面中文", "start": 53.0, "end": 54.0}]}]
    out = align_texts_to_whisper(["前面中文 embedding 後面中文"], w, dur=60.0, offset=360.0, lang="zh")
    assert [s["text"] for s in out] == ["前面中文", "embedding 後面中文"]
    assert out[1]["start"] >= 411.5 and out[1]["end"] <= 414.5


def test_fast_mode_punctuation_led_token_is_not_moved_to_line_start():
    words = [{"word": c, "start": i * 0.1, "end": i * 0.1 + 0.1} for i, c in enumerate("我們今天就來介紹一下這個新的技術然後看看它的效果")]
    words += [{"word": "，但是這很重要", "start": 3.0, "end": 4.0}]
    out = [s["text"] for s in split_segment(_ww(words), "zh")]
    assert not any(t[:1] == "，" for t in out), out


def test_fast_mode_keeps_digit_letter_terms_whole():
    # GPT＋4o、3＋D：數字和英文黏在一起也是同一個詞，不可切開
    for frags in (["GPT", "4o"], ["3", "D"], ["v", "2"]):
        words = [{"word": c, "start": i * 0.1, "end": i * 0.1 + 0.1} for i, c in enumerate("一二三四五六七八九十" * 2 + "一二三四五六")]
        t = 2.6
        for f in frags:
            words.append({"word": f, "start": t, "end": t + 0.1}); t += 0.1
        words.append({"word": "很好用", "start": t, "end": t + 0.3})
        out = [s["text"] for s in split_segment(_ww(words), "zh")]
        assert not any(x.endswith(frags[0]) and not x.endswith("".join(frags)) for x in out), out


def test_fast_mode_can_break_between_two_spaced_english_words_when_needed():
    # 「AI」與「 Agent」之間有空白，是兩個詞（不是碎片）：一行快超過上限時可以在這裡斷
    words = [{"word": c, "start": i * 0.1, "end": i * 0.1 + 0.1} for i, c in enumerate("一二三四五六七八九十" * 2 + "一二三四")]
    words += [{"word": "Hello", "start": 2.4, "end": 2.6}, {"word": " Supercalifragilistic", "start": 2.6, "end": 3.0},
              {"word": "好", "start": 3.0, "end": 3.1}]
    out = [s["text"] for s in split_segment(_ww(words), "zh")]
    assert all(len(x) <= 28 for x in out), out


def test_fast_mode_overflow_does_not_break_chinese_before_chinese_mid_word_or_spaced_inside_word():
    # 有空白分詞的語言：提早斷只在空白處，不切在單字中間
    words = [{"word": " word", "start": i * 0.1, "end": i * 0.1 + 0.1} for i in range(15)]
    words += [{"word": " super", "start": 1.5, "end": 1.6}, {"word": "califragilistic", "start": 1.6, "end": 1.8}]
    out = [s["text"] for s in split_segment(_ww(words), "en")]
    assert not any(x.endswith("super") for x in out[:-1]), out



def test_fast_mode_letters_then_digits_reaching_limit_are_not_cut():
    # 10 字中文後接 18 個字母，剛好到 28 字上限，下一塊是「4o」：字母與數字黏在一起是同一個詞，不可切開
    words = [{"word": c, "start": i * 0.1, "end": i * 0.1 + 0.1} for i, c in enumerate("一二三四五六七八九十")]
    words += [{"word": "ABCDEFGHIJKLMNOPQR", "start": 1.0, "end": 2.0}, {"word": "4o", "start": 2.0, "end": 2.2},
              {"word": "很好用", "start": 2.2, "end": 2.5}]
    out = [s["text"] for s in split_segment(_ww(words), "zh")]
    assert not any(x.endswith("R") for x in out), out



# ---------- 第五輪審查：作者誤判為「等價」的條件，補上能區分的案例 ----------

def test_cut_before_punctuation_is_not_a_candidate():
    # 頓號前有 1 秒停頓：不可在頓號前切（切了之後頓號會掛到這行尾巴，把行撐過上限）
    text = "あ" * 30 + "、" + "あ" * 29
    out = split_by_pauses([_seg(text, pause_before={30: 1.0})], "ja")
    _check(out, text)
    assert all(len(s["text"]) <= 30 for s in out), [len(s["text"]) for s in out]


def test_fast_mode_english_next_word_breaks_even_if_jieba_glues_it_to_chinese():
    pytest.importorskip("jieba")
    # jieba 把「阿Q」當成一個詞：下一個是英文時仍可在英文前提早斷，不讓行超過上限
    head = "我們今天要來講魯迅的小說裡面那個很有名的的阿"
    words = [{"word": c, "start": i * 0.1, "end": i * 0.1 + 0.1} for i, c in enumerate(head)]
    words += [{"word": "QQQQQQQ", "start": 3.0, "end": 3.5}, {"word": "正傳", "start": 3.5, "end": 3.8}]
    assert 16 <= len(head) < 28 and len(head) + 7 > 28
    out = [s["text"] for s in split_segment(_ww(words), "zh")]
    assert all(len(t) <= 28 for t in out), out


def test_fast_mode_spaced_language_never_breaks_inside_hyphenated_word():
    # 「state-of-」讓這行到 soft（42）以上，下一塊「the-art-…」接上去會超過 hard（84），但它和前一塊之間沒有空白，是同一個詞
    words = [{"word": " " + "a" * 35, "start": 0.0, "end": 1.5}, {"word": " state-of-", "start": 1.5, "end": 1.6},
             {"word": "the-art-approach-for-absolutely-everything-here", "start": 1.6, "end": 2.0},
             {"word": " ok", "start": 2.0, "end": 2.1}]
    out = [s["text"] for s in split_segment(_ww(words), "en")]
    assert not any(t.endswith("state-of-") for t in out), out


def test_fast_mode_negative_start_without_words_is_clamped():
    out = split_segment({"start": -0.05, "end": -0.05, "text": "異常的負數時間", "words": []}, "zh")
    assert out[0]["start"] >= 0.0 and out[0]["end"] > out[0]["start"]


def test_fast_mode_zero_length_korean_lines_merge_with_space():
    # 經由 split_segment（不是直接呼叫 _positive_durations）：韓文 0 秒行合併時要補空白
    toks = [" 알고리즘을"] * 12 + [" 설명하고"] * 12
    words = [{"word": t, "start": 1.0, "end": 1.0} for t in toks]
    words[-1]["end"] = 1.01
    out = split_segment({"start": 1.0, "end": 1.01, "text": "".join(toks).strip(), "words": words}, "ko")
    assert "을설" not in "".join(s["text"] for s in out) and "을알" not in "".join(s["text"] for s in out)


def test_first_word_straddling_silence_in_second_chunk_uses_offset():
    w = [{"start": 0.0, "end": 1.0, "text": "경사", "avg_logprob": -0.2, "words": [{"word": "경사", "start": 0.0, "end": 1.0}]},
         {"start": 20.0, "end": 21.0, "text": "하강법 설명", "avg_logprob": -0.2,
          "words": [{"word": "하강법", "start": 20.0, "end": 20.5}, {"word": " 설명", "start": 20.5, "end": 21.0}]}]
    out = align_texts_to_whisper(["경사하강법 설명"], w, dur=25.0, offset=360.0, lang="ko")
    assert [s["text"] for s in out] == ["경사하강법 설명"] and out[0]["start"] >= 379.5
