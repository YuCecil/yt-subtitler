"""AI 校正防護：可信的修改放行、亂改擋下。案例都來自實際的校正結果。"""
import pytest

from correct import extract_known_terms, merge_fix

GOOD = [("就加全核加上偏值,然後經過Etivation", "就加權和加上偏置,然後經過Activation"), ("先列後航", "先列後行"),
        ("MXM的矩陣", "MXN的矩陣"), ("後Colon,這個", "後Column,這個"), ("AE。你們", "A12。你們"), ("聖性代數", "線性代數"),
        ("不同的問題", "不同的文體"), ("只有晚上課程", "只有網上課程"), ("混層教學法", "混成教學法"), ("遊化教育", "優質教育"),
        ("讀中寫字的課程", "讀中生智的課程"), ("評論方法", "評量方法"), ("一畫", "一滑"), ("寫著教學", "寫作教學"),
        ("同才互相", "同儕互相"), ("AE2。好", "A12。好"), ("一定是AE什麼", "一定是A1N什麼")]
BAD = [("提供的方法", "評量的方法"), ("寫作的技巧", "閱讀的技巧"), ("永續經營發展", "永續發展"),
       ("個別的差別之外", "個別的需求之外"), ("個別的差別之外", "個別的照顧之外"),
       ("ividual attention個別", "attention個別"), ("可以有ind", "可以有individual"), ("學習成果考試", "學習成績、考試")]


@pytest.mark.parametrize("old,new", GOOD)
def test_accepts_recognition_fixes(old, new):
    assert merge_fix(old, new)[0] == new


@pytest.mark.parametrize("old,new", BAD)
def test_rejects_rewrites(old, new):
    assert merge_fix(old, new)[0] == old


def test_partial_accept():
    merged, rejected = merge_fix("你就會發現現代很容易搞混", "但是你記得先列後行的概念的話,你就會發現現在很容易搞混")
    assert merged == "你就會發現現在很容易搞混" and rejected == 1


def test_known_terms_allow_domain_fixes_without_weakening_guard():
    terms = extract_known_terms("標題：Intro to AI in GPT-4o & Fine-tuning, Diffusion Model 與 RAG\n術語：Embedding, VAE")
    assert {"ai", "gpt4o", "finetuning", "tuning", "diffusion", "rag", "embedding", "vae"} <= terms
    assert "to" not in terms and "in" not in terms
    assert merge_fix("我們在沒有Web的情況底下", "我們在沒有RAG的情況底下", known_terms=terms)[0] == "我們在沒有RAG的情況底下"
    assert merge_fix("這個叫做硬背定的概念", "這個叫做Embedding的概念", known_terms=terms)[0] == "這個叫做Embedding的概念"
    # 無關改寫與跨行搬字仍必須擋下
    assert merge_fix("可以有ind", "可以有individual", known_terms=terms)[0] == "可以有ind"
    assert merge_fix("提供的方法", "評量的方法", known_terms=terms)[0] == "提供的方法"


def test_known_terms_ignore_description_and_generic_words():
    ctx = ("標題：Lecture 5 - Introduction to Machine Learning for Individual Students\n"
           "影片語言：中文\n影片說明：Please subscribe to our channel, see more videos here")
    terms = extract_known_terms(ctx)
    assert {"machine", "learning", "individual"} <= terms
    for w in ("lecture", "introduction", "students", "see", "more", "channel", "subscribe", "our", "here"):
        assert w not in terms
    # 只從標題／術語行取：說明裡的一般英文字不能變成放行通道
    for old, new in [("我們來看", "我們來see"), ("這個模型", "這個channel"), ("大家好", "大家more"),
                     ("今天講的", "今天Lecture")]:
        assert merge_fix(old, new, known_terms=terms)[0] == old, new


def test_known_term_still_blocks_cross_line_moves_and_length_mismatch():
    terms = extract_known_terms("標題：Individual Differences 與 Embedding\n術語：RAG")
    assert "individual" in terms
    assert merge_fix("可以有ind", "可以有individual", known_terms=terms)[0] == "可以有ind"
    # 中文字數要和術語音節數對得上：兩個字聽不成 4 音節的 Individual
    assert merge_fix("個別的學生", "Individual的學生", known_terms=terms)[0] == "個別的學生"
    # 正常的術語修正仍放行
    assert merge_fix("我們在沒有Web的情況", "我們在沒有RAG的情況", known_terms=terms)[0] == "我們在沒有RAG的情況"
    assert merge_fix("叫做硬背定的概念", "叫做Embedding的概念", known_terms=terms)[0] == "叫做Embedding的概念"
