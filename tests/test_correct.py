"""AI 校正防護：可信的修改放行、亂改擋下。案例都來自實際的校正結果。"""
import pytest

from correct import merge_fix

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
