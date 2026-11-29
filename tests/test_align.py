"""純邏輯斷句與詞級時間軸對齊（server/align.py）與 s2tw 專有名詞保護測試。"""
from align import align_texts_to_whisper, make_words, split_qwen_text
from postprocess import postprocess, split_segment


def test_split_qwen_text_preserves_taiwan_terms_and_english_words():
    raw = "今天我们终于进入图像生成的时候，前面一直在介绍Diffusion Model与Autoencoder的原理，希望大家都能听懂！"
    sents = split_qwen_text(raw, "zh")
    joined = "".join(sents)
    assert "圖像生成" in joined and "影象" not in joined
    assert "Diffusion Model" in joined and "Autoencoder" in joined
    # 沒有標點的長子句不在文字階段硬切，對齊後才依停頓斷句，最後每行不超過上限
    aligned = align_texts_to_whisper(sents, [], dur=12.0)
    assert "".join(a["text"] for a in aligned) == joined
    assert all(len(a["text"]) <= 28 for a in aligned)


def test_postprocess_s2tw_does_not_corrupt_image_term():
    seg = {"start": 0.0, "end": 3.0, "text": "图像生成", "words": [
        {"word": "图", "start": 0.0, "end": 0.7},
        {"word": "像", "start": 0.7, "end": 1.4},
        {"word": "生", "start": 1.4, "end": 2.1},
        {"word": "成", "start": 2.1, "end": 3.0},
    ]}
    out = split_segment(seg, "zh")
    assert out[0]["text"] == "圖像生成"


def test_align_texts_to_whisper_monotonic_and_accurate():
    texts = ["今天我們要介紹圖像生成，", "核心技術是 VAE 與 Diffusion Model。"]
    # 模擬 Whisper 輸出（簡體、含小錯字與詞級時間戳）
    w_segs = [
        {"start": 1.0, "end": 4.0, "text": "今天我们要介绍图像生成", "words": [
            {"word": "今天", "start": 1.0, "end": 1.6},
            {"word": "我们", "start": 1.6, "end": 2.2},
            {"word": "要介绍", "start": 2.2, "end": 3.0},
            {"word": "图像生成", "start": 3.0, "end": 4.0},
        ]},
        {"start": 4.2, "end": 8.0, "text": "核心技术是VAE与Division Model", "words": [
            {"word": "核心技术是", "start": 4.2, "end": 5.5},
            {"word": "VAE", "start": 5.5, "end": 6.2},
            {"word": "与", "start": 6.2, "end": 6.5},
            {"word": "Division Model", "start": 6.5, "end": 8.0},
        ]},
    ]
    aligned = align_texts_to_whisper(texts, w_segs, dur=10.0, offset=100.0)
    assert len(aligned) == 2
    assert 100.9 <= aligned[0]["start"] <= 101.2
    assert 103.8 <= aligned[0]["end"] <= 104.2
    assert aligned[1]["start"] >= aligned[0]["end"]
    assert 107.8 <= aligned[1]["end"] <= 108.2
    # 確認能無縫通過 postprocess
    pp = postprocess(aligned, "", "zh", log=lambda m: None)
    assert len(pp) >= 2 and all(s["end"] > s["start"] for s in pp)


def test_align_protects_against_long_silence_span():
    texts = ["這句話在下課前講完。", "下課回來繼續上課。"]
    w_segs = [
        {"start": 10.0, "end": 13.0, "text": "这句话在下课前讲完", "words": [
            {"word": "这句话在下课前讲", "start": 10.0, "end": 12.5},
            {"word": "完", "start": 12.5, "end": 13.0},
        ]},
        {"start": 200.0, "end": 203.0, "text": "下课回来继续上课", "words": [
            {"word": "下课回来继续上课", "start": 200.0, "end": 203.0},
        ]},
    ]
    aligned = align_texts_to_whisper(texts, w_segs, dur=210.0, offset=0.0)
    assert aligned[0]["end"] - aligned[0]["start"] < 10.0
    assert aligned[1]["start"] >= 199.0


def test_align_fallback_when_whisper_empty():
    texts = ["第一句內容。", "短", "第二句內容。"]
    aligned = align_texts_to_whisper(texts, [], dur=1.0, offset=50.0)
    # 1 秒內放不下 3 句：放不下的短句併進相鄰句，但文字一個都不能少、時間不能超出段落
    assert "".join(s["text"] for s in aligned) == "".join(texts)
    assert aligned[0]["start"] >= 50.0 and aligned[-1]["end"] <= 51.0
    for i in range(1, len(aligned)):
        assert aligned[i]["start"] >= aligned[i - 1]["end"]
        assert aligned[i]["end"] > aligned[i]["start"]


def test_align_supports_korean_and_kana_japanese():
    ko_sents = split_qwen_text("오늘은 머신러닝에 대해 이야기합니다. 감사합니다!", "ko")
    assert len(ko_sents) == 2 and "머신러닝에" in ko_sents[0]
    w_ko = [{"start": 1.0, "end": 5.0, "text": "오늘은 머신러닝에 대해 이야기합니다 감사합니다", "words": [
        {"word": "오늘은 ", "start": 1.0, "end": 1.8},
        {"word": "머신러닝에 ", "start": 1.8, "end": 2.8},
        {"word": "대해 ", "start": 2.8, "end": 3.4},
        {"word": "이야기합니다 ", "start": 3.4, "end": 4.3},
        {"word": "감사합니다", "start": 4.3, "end": 5.0},
    ]}]
    aligned_ko = align_texts_to_whisper(ko_sents, w_ko, dur=6.0, offset=0.0, lang="ko")
    assert len(aligned_ko) == 2 and aligned_ko[0]["start"] >= 0.9 and aligned_ko[1]["start"] >= aligned_ko[0]["end"]

    ja_sents = split_qwen_text("こんにちは、ありがとうございます。", "ja")
    assert len(ja_sents) == 1 and "こんにちは" in ja_sents[0]


def test_qwen_spaces_between_chinese_chars_are_removed():
    sents = split_qwen_text("我也 是 進攻 型，好 不 好 現金 存利率 高一點，說明 Transformer 模型", "zh")
    joined = "".join(sents)
    assert "我也是進攻型" in joined and "好不好現金存利率高一點" in joined
    assert "說明 Transformer 模型" in joined  # 中英之間的空白保留
    assert split_qwen_text("오늘은 머신러닝에 대해", "ko") == ["오늘은 머신러닝에 대해"]  # 韓文空白不動


def test_reprocess_old_raw_with_spaced_chinese_words():
    # 舊的 raw.json：Qwen 字間空白已經進到 words 裡（" 是"、" 進"），重新整理要能清掉、也不在空白處亂斷
    text = "麼死我也 是 進攻 型 ，攻擊 型 的 一 死 就 躺 在 地板 上"
    seg = {"start": 0.0, "end": 6.0, "text": text, "words": make_words(text, 0.0, 6.0)}
    out = split_segment(seg, "zh")
    assert all(" " not in s["text"] for s in out)
    assert "".join(s["text"] for s in out) == text.replace(" ", "")
    assert split_segment({"start": 0, "end": 1, "text": "重 新 挑戰"}, "zh")[0]["text"] == "重新挑戰"
