"""单元测试：作业切分引擎（services/models/homework.py）

口径来源：scholar-skill/docs_v1/作业/独立作业页可行方案-v1.md §4 / §4.4。
含真机语料回归（2026-12-07 家长群截图）：@所有人 + 今日任务 + 软换行 +
无锚点数学作业 + 书110页，修复前产出「通知提醒 / 5 项 / 断条」。
"""
from services.models.homework import (
    build_segments,
    match_badges,
    parse_homework_text,
    split_segment_items,
)

REAL_CORPUS = (
    "@所有人\u2005\n"
    "今日任务：\n"
    "1.根据书110页所给数据在图上标出对应边长，在学习单上用多\n"
    "种方法算出甬道面积并在图上体现。\n"
    "2.用横格纸默写平行四边形，三角形，梯形所有公式（文字+字母）"
    "写完自己批改，错的在背面抄写3遍，家长签字。"
)


def items_texts(subjects):
    return [it["text"] for s in subjects for it in s["items"]]


class TestParseRealCorpus:
    """真机语料回归：应产出一张「数学」蓝卡、2 项。"""

    def setup_method(self):
        self.subjects = parse_homework_text(REAL_CORPUS)

    def test_math_bucket_not_notice(self):
        assert [s["key"] for s in self.subjects] == ["math"]
        assert self.subjects[0]["label"] == "数学"
        assert self.subjects[0]["theme_key"] == "blue"

    def test_noise_lines_stripped(self):
        joined = "".join(items_texts(self.subjects))
        assert "所有人" not in joined
        assert "今日任务" not in joined

    def test_soft_linebreak_restored_two_items(self):
        assert items_texts(self.subjects) == [
            "根据书110页所给数据在图上标出对应边长，在学习单上用多种方法算出甬道面积并在图上体现",
            "用横格纸默写平行四边形，三角形，梯形所有公式（文字+字母）写完自己批改，错的在背面抄写3遍，家长签字",
        ]

    def test_page_highlight_and_badges(self):
        s0 = self.subjects[0]
        segs0 = s0["items"][0]["segments"]
        assert any(seg["type"] == "page" and seg["text"] == "书110页" for seg in segs0)
        assert s0["items"][0]["badges"] == ["written"]
        assert s0["items"][1]["badges"] == ["parent", "written"]

    def test_segments_concat_invariant(self):
        for s in self.subjects:
            for it in s["items"]:
                assert "".join(seg["text"] for seg in it["segments"]) == it["text"]

    def test_item_ids_unique(self):
        ids = [it["id"] for s in self.subjects for it in s["items"]]
        assert len(ids) == len(set(ids))
        assert all(i.startswith("it-") for i in ids)


class TestAnchoredMultiSubject:
    """有学科锚点时按锚点切段（草案示例口径）。"""

    def test_multi_subject_split(self):
        raw = "各位家长好，今天作业：语文：背诵古诗第12课。数学：口算题卡第18页，订正昨天试卷。明天带美术水彩笔。"
        subjects = parse_homework_text(raw)
        keys = [s["key"] for s in subjects]
        assert keys == ["chinese", "math", "notice"]
        chinese = subjects[0]
        assert chinese["items"][0]["text"].startswith("背诵古诗")
        assert any(seg["type"] == "page" and seg["text"] == "第12课" for seg in chinese["items"][0]["segments"])

    def test_bring_only_item_relocated_to_notice(self):
        raw = "语文：背诵古诗。明天带美术水彩笔。"
        subjects = parse_homework_text(raw)
        notice = next(s for s in subjects if s["key"] == "notice")
        assert any("水彩笔" in it["text"] for it in notice["items"])
        assert any(it["badges"] == ["bring"] for it in notice["items"])


class TestSplitSegmentItems:
    def test_comma_split_on_action_words(self):
        assert split_segment_items("口算题卡第18页，订正昨天试卷") == [
            "口算题卡第18页",
            "订正昨天试卷",
        ]

    def test_comma_not_split_on_supplement(self):
        # 「家长签字」是补充说明：保持一条，与角标同条展示
        assert split_segment_items("默写生字，家长签字") == ["默写生字，家长签字"]

    def test_decimal_and_page_guards(self):
        # 3.5 / P32-33 不被序号守卫误切；逗号后接「抄写」动作词则切条
        assert split_segment_items("完成3.5道应用题，抄写P32-33") == [
            "完成3.5道应用题",
            "抄写P32-33",
        ]

    def test_fallback_no_silent_drop(self):
        # 无任何学科词 → other 待整理卡，条目不丢
        subjects = parse_homework_text("随便一段没有任何学科词的话")
        assert subjects[0]["key"] == "other"
        assert len(subjects[0]["items"]) >= 1


class TestHelpers:
    def test_badges_parent_first(self):
        assert match_badges("默写生字，家长签字") == ["parent", "written"]

    def test_empty_input(self):
        assert parse_homework_text("") == []
        assert build_segments("没有高亮的句子") == [{"text": "没有高亮的句子", "type": "plain"}]
