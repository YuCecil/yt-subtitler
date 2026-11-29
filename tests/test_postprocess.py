"""字幕後處理的回歸測試：每個案例都來自實際遇到的問題。"""
from postprocess import MUSIC_TEXT, detect_music, drop_derailed, is_hallucination, postprocess, split_segment


def seg(a, b, text, lp=-0.15, **kw):
    return {"start": a, "end": b, "text": text, "avg_logprob": lp, **kw}


class TestHallucination:
    def test_known_junk_phrases(self):
        for t in ["優優獨播劇場——YoYo Television Series Exclusive", "請不吝點讚 訂閱 轉發 打賞支持明鏡與點點欄目",
                  "謝謝觀看", "Thanks for watching!", "。", "   "]:
            assert is_hallucination(seg(0, 1, t), lang="zh"), t

    def test_normal_sentences_kept(self):
        for t in ["我們今天來講字幕檔的格式要怎麼設計才好讀", "各位同學大家好",
                  "So thanks for watching the demo, now let's move on", "那這個作曲家呢他其實很有名"]:
            assert not is_hallucination(seg(0, 1, t), lang="zh"), t

    def test_foreign_script_depends_on_language(self):
        assert is_hallucination(seg(0, 1, "給你找一個표 wiel放著"), lang="zh")
        assert is_hallucination(seg(0, 1, "コメントロopers合作"), lang="zh")
        assert not is_hallucination(seg(0, 1, "今日は機械学習について話します"), lang="ja")
        assert not is_hallucination(seg(0, 1, "오늘은 머신러닝에 대해 이야기합니다"), lang="ko")
        assert is_hallucination(seg(0, 1, "오늘은 머신러닝"), lang="ja")

    def test_very_low_confidence(self):
        assert is_hallucination(seg(0, 1, "然後再次裏面上", lp=-3.21), lang="zh")  # 課堂播放影片的雜音
        assert not is_hallucination(seg(0, 1, "然後再次", lp=-0.3), lang="zh")

    def test_nan_confidence_is_not_a_bypass(self):
        assert is_hallucination(seg(0, 1, "wear some smartothes and", lp=float("nan")), lang="en")

    def test_url_and_simplified_junk(self):
        assert is_hallucination(seg(0, 1, " www.gmail.com.br", lp=-0.8), lang="zh")
        assert is_hallucination(seg(0, 1, "请不吝点赞 订阅 转发 打赏支持明镜与点点栏目"), lang="zh")
        assert not is_hallucination(seg(0, 1, "大家可以到 github.com 上面下載程式碼"), lang="zh")

    def test_japanese_junk(self):
        assert is_hallucination(seg(0, 1, "ご視聴ありがとうございました"), lang="ja")


class TestDerailed:
    def test_fragments_and_english_garbage_removed(self):
        raw = [seg(0, 4, "我就先下了一個簡單的指令。"),
               seg(10, 10.4, "那"), seg(11, 11.4, "我"), seg(11.5, 12.2, "這邊"), seg(13, 13.4, "我"),
               seg(20, 26, "我當時這篇文章,我分析電子報的範例,"),
               seg(40, 50, "再次一個位置 Are you able", -0.9), seg(50.1, 50.3, "to keep your eyes", -0.9),
               seg(51, 51.1, "are able to keep", -0.9), seg(52, 52.0, "my eyes?", -0.9),
               seg(60, 64, "我會想要把這些文章去做一些分類。")]
        kept = [s["text"] for s in drop_derailed(raw, "zh")]
        assert kept == ["我就先下了一個簡單的指令。", "我當時這篇文章,我分析電子報的範例,", "我會想要把這些文章去做一些分類。"]

    def test_legit_english_kept(self):
        raw = [seg(0, 3, "好"), seg(5, 9, "那我們看下一頁"),
               seg(10, 13, "The quick brown fox jumps over"),
               seg(14, 19, "我們用 Claude 來做 prompt engineering 的練習", -0.2),
               seg(20, 23, "so basically the idea is simple", -0.2)]
        assert len(drop_derailed(raw, "zh")) == len(raw)

    def test_not_applied_to_english_videos(self):
        raw = [seg(i, i + 0.3, w) for i, w in enumerate(["OK", "so", "yes", "right"])]
        assert drop_derailed(raw, "en") == raw


class TestMusic:
    def test_long_low_confidence_span_is_music(self):
        raw = ([seg(i, i + 3, "講課") for i in range(0, 100, 3)]
               + [seg(100 + i, 103 + i, "歌詞", -0.75) for i in range(0, 200, 3)]
               + [seg(300 + i, 303 + i, "講課") for i in range(0, 60, 3)])
        flags = detect_music(raw)
        music = [s for s, f in zip(raw, flags) if f]
        # 邊界可能多吃進一句時間重疊的講課，可以接受
        assert music and min(s["start"] for s in music) >= 96 and max(s["end"] for s in music) <= 306
        assert not any(f for s, f in zip(raw, flags) if s["end"] < 95 or s["start"] > 306)

    def test_short_mumbled_parts_are_not_music(self):
        # 實際案例：兩段約 30 秒的含糊講話（Cij 公式推導），中間隔著正常講課
        raw = ([seg(i, i + 3, "講課") for i in range(0, 60, 3)]
               + [seg(60 + i, 63 + i, "含糊", -0.8) for i in range(0, 28, 3)]
               + [seg(90 + i, 93 + i, "講課") for i in range(0, 30, 3)]
               + [seg(120 + i, 123 + i, "含糊", -0.8) for i in range(0, 27, 3)]
               + [seg(150 + i, 153 + i, "講課") for i in range(0, 60, 3)])
        assert not any(detect_music(raw))

    def test_noisy_lecture_is_not_music(self):
        # 實際案例：老師示範申請 API key、網路斷線，收音差、信心約 -0.5，但每句都不一樣
        lines = ["然後你就可以登錄", "我現在幾乎都是用Google登錄", "登入進去了以後大家就看到了API keys",
                 "然後你就可以再按這邊就是Create API Key", "其實幾乎每一家都是長這樣", "因為我馬上要刪掉了所以這個就隨便來",
                 "你再也看不到他只要按DOWN之後就看不到他了", "所以你一定要把它Copy下來", "你們連得上去嗎", "還是他只是暫時當的",
                 "就是你先在你的雲端硬碟中間儲存一個副本", "我們開始做連線的動作"]
        pool = "的一是了我不在人們有來他這上著個地到大里說就去子得也和那要下看天時過出小麼起你都把好還多沒為又可家學只以主會樣年想能生同老中十從自面前頭道它後然走很像見兩用她國動進成回什邊作對開而己些現山民候經發工向事命給長水幾義三聲於高手知理眼志點心戰二問但身方實吃做叫當住聽革打呢真全才四已所敵之最光產情路分總條白話東席次親如被花口放兒常氣五第使寫軍吧文運再果怎定許快明行因別飛外樹物活部門無往船望新帶隊先力完卻站代員機更九您每風級跟笑啊孩萬少直意夜比階連車重便鬥馬哪化太指變社似士者乾石滿日決百原拿群究各六本思解立河村八難早論嗎根共讓相研今其書坐接應關信覺步反處記將千找爭領或師結塊跑誰草越字加腳緊愛等習陣怕月青半火法題建趕位唱海七女任件感準張團屋離色臉片科倒睛利世剛且由送切星導晚表夠整認響雪流未場該並底深刻平偉忙提確近亮輕講農古黑告界拉名呀土清陽照辦史改歷轉畫造嘴此治北必服雨穿內識驗傳業菜爬睡興形量咱觀苦體眾通衝合破友度術飯公旁房極南槍讀沙歲線野堅空收算至政城勞落錢特圍弟勝教熱展包歌類漸強數鄉呼性音答哥際舊神座章幫啦受系令跳非何牛取入岸敢掉忽種裝頂急林停息句區衣般報葉壓慢叔背細"
        import random
        rnd = random.Random(7)
        lines = [l + "".join(rnd.sample(pool, 10)) for l in lines * 6]  # 每句都不一樣
        raw = ([seg(i, i + 3, "講課") for i in range(0, 60, 3)]
               + [seg(60 + i, 64 + i, lines[i // 4], -0.52) for i in range(0, 280, 4)]
               + [seg(340 + i, 343 + i, "講課") for i in range(0, 60, 3)])
        assert not any(detect_music(raw))

    def test_repetitive_song_is_music_even_if_not_very_low(self):
        chorus = ["I'm gonna be a magician", "cast my spells all day", "生成AI魔法帶你走進門位", "創意變成to the world"]
        raw = ([seg(i, i + 3, "講課") for i in range(0, 60, 3)]
               + [seg(60 + i, 63 + i, chorus[(i // 3) % 4], -0.55) for i in range(0, 240, 3)]
               + [seg(300 + i, 303 + i, "講課") for i in range(0, 60, 3)])
        assert any(detect_music(raw))

    def test_postprocess_merges_music_into_one_marker(self):
        raw = ([seg(i, i + 3, "前面講課") for i in range(0, 30, 3)]
               + [seg(30 + i, 33 + i, "I'm gonna be a magician", -0.7) for i in range(0, 300, 3)]
               + [seg(330 + i, 333 + i, "後面講課") for i in range(0, 30, 3)])
        out = postprocess(raw, "", "zh", log=lambda m: None)
        markers = [s for s in out if s.get("music")]
        assert len(markers) == 1 and markers[0]["text"] == MUSIC_TEXT
        assert not any("magician" in s["text"] for s in out)


class TestSplit:
    def words(self, text, sep=""):
        toks = text.split(" ") if sep else list(text)
        return [{"word": (sep if sep and i else "") + t, "start": i * 0.3, "end": i * 0.3 + 0.3} for i, t in enumerate(toks)]

    def test_chinese_converted_and_short(self):
        text = "这是一个非常长的句子我们需要把它切成适合字幕显示的长度才不会太挤看起来比较舒服"
        out = split_segment({"start": 0, "end": 30, "text": text, "words": self.words(text)}, "zh")
        assert all(len(s["text"]) <= 28 for s in out)
        assert "這是" in out[0]["text"]  # 簡轉繁

    def test_english_never_splits_inside_a_word(self):
        text = "Microeconomics is a study of how individuals and firms make decisions in a world of scarcity and constraints"
        out = split_segment({"start": 0, "end": 30, "text": text, "words": self.words(text, " ")}, "en")
        rebuilt = " ".join(s["text"] for s in out)
        assert rebuilt == text and len(out) >= 2

    def test_japanese_not_converted_and_split_by_chars(self):
        text = "今日は機械学習の基本的な考え方について説明したいと思いますのでよろしくお願いします"
        out = split_segment({"start": 0, "end": 30, "text": text, "words": self.words(text)}, "ja")
        assert "".join(s["text"] for s in out) == text  # 日文漢字不能被簡轉繁改掉
        assert all(len(s["text"]) <= 30 for s in out)


def test_postprocess_empty_and_all_filtered():
    assert postprocess([], "", "zh", log=lambda m: None) == []
    raw = [seg(0, 0.4, "那"), seg(1, 1.4, "我"), seg(2, 2.4, "這邊")]
    assert postprocess(raw, "", "zh", log=lambda m: None) == []


def test_chinese_split_does_not_break_between_english_words():
    from align import make_words
    from postprocess import split_segment
    text = "我們老闆明明就不用當這個 all in 的玩家然後大家就一起去玩這個遊戲吧"
    seg = {"start": 0.0, "end": 8.0, "text": text, "words": make_words(text, 0.0, 8.0)}
    out = split_segment(seg, "zh")
    for a, b in zip(out, out[1:]):
        assert not (a["text"][-1:].isascii() and a["text"][-1:].isalnum() and b["text"][:1].isascii()), (a, b)
