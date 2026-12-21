# @File: test_score_report.py
"""评分报告话术与口述视觉权重解析的回归用例 不需要数据库与网络"""

import unittest

from utils.score_report import (
    ENCOURAGEMENTS,
    build_score_report,
    deductions_from_items,
    pick_encouragement,
)
from utils.score_rubric import parse_oral_visual_weight


def _item(number, point, score, full, reason="符合要求"):
    return {
        "number": number,
        "point": point,
        "score": score,
        "full_score": full,
        "reason": reason,
    }


class ScoreReportTest(unittest.TestCase):
    def _result(self, grade, score, items):
        return {
            "grade": grade,
            "total_score": score,
            "full_score": sum(item["full_score"] for item in items),
            "items": items,
        }

    def test_grade_a_report_is_affirmative_and_has_encouragement(self):
        items = [
            _item("①", "选用5号镰形探针", 0.2, 0.2, "画面可见镰形探针"),
            _item("②", "口镜牵拉口角", 0.2, 0.2, "画面可见牵拉"),
        ]
        report = build_score_report(self._result("A", 0.4, items), seed=1)
        self.assertIn("评定为A级", report)
        self.assertIn("表现突出", report)
        self.assertIn("选用5号镰形探针", report)
        self.assertIn("无扣分项", report)
        self.assertTrue(report.endswith(ENCOURAGEMENTS[0]))

    def test_grade_b_report_lists_every_deduction_completely(self):
        items = [
            _item("①", "选用5号镰形探针", 0.2, 0.2, "符合要求"),
            _item("②", "口镜牵拉口角", 0.0, 0.2, "全程未见口镜牵拉"),
            _item("⑤", "无名指支点", 0.1, 0.2, "支点偶有悬空"),
        ]
        result = self._result("B", 0.3, items)
        report = build_score_report(result, seed=2)
        self.assertIn("评定为B级", report)
        self.assertIn("还有提升空间", report)
        # 全部扣分项都要出现 不能只列前几条或截断
        self.assertIn("共2项", report)
        self.assertIn("② 口镜牵拉口角（扣0.2分）：全程未见口镜牵拉", report)
        self.assertIn("⑤ 无名指支点（扣0.1分）：支点偶有悬空", report)
        self.assertTrue(report.endswith(ENCOURAGEMENTS[1]))

    def test_long_point_is_shortened_in_template_but_kept_in_deductions(self):
        point = "口镜牵拉口角，按右上→左上→左下→右下象限顺序行全口牙检查。"
        items = [_item("②", point, 0.15, 0.2, "顺序略有停顿")]
        report = build_score_report(self._result("B", 0.15, items), seed=1)
        self.assertIn("在口镜牵拉口角方面还有提升空间", report)
        # 扣分项列表仍保留完整评分点原文 不能为了排版漏掉内容
        self.assertIn(f"② {point}（扣0.05分）：顺序略有停顿", report)

    def test_grade_c_report_encourages_without_discouragement(self):
        items = [_item("①", "选用5号镰形探针", 0.1, 0.2, "器械选择错误")]
        report = build_score_report(self._result("C", 0.1, items), seed=3)
        self.assertIn("评定为C级", report)
        self.assertIn("从生疏到熟练", report)
        self.assertIn("① 选用5号镰形探针（扣0.1分）：器械选择错误", report)
        self.assertTrue(report.endswith(ENCOURAGEMENTS[2]))

    def test_grade_is_derived_when_missing(self):
        items = [_item("①", "操作", 8, 10)]
        report = build_score_report({"total_score": 8, "full_score": 10, "items": items}, seed=1)
        self.assertIn("评定为A级", report)

    def test_incomplete_grade_is_not_blocked(self):
        items = [_item("①", "操作", 0.6, 1.0, "模型未返回该评分项", )]
        items[0]["fallback"] = True
        report = build_score_report(self._result("D", 0.6, items), seed=1)
        self.assertIn("成绩正在复核中", report)
        self.assertTrue(report.endswith(ENCOURAGEMENTS[0]))

    def test_incomplete_grade_score_falls_back_to_rate_and_full(self):
        report = build_score_report(
            {"grade": "D", "score_rate": 50, "full_score": 2, "items": [_item("①", "操作", 1, 2, "证据不足")]},
            seed=1,
        )
        self.assertIn("当前得分1分", report)

    def test_legacy_text_deductions_are_kept(self):
        result = {
            "grade": "B",
            "total_score": 7,
            "full_score": 10,
            "deductions": [
                {"item": "步骤三", "deduct_score": 3, "reason": "顺序颠倒"},
            ],
        }
        report = build_score_report(result, seed=1)
        self.assertIn("步骤三（扣3分）：顺序颠倒", report)

    def test_encouragement_rotates_by_seed(self):
        self.assertEqual(pick_encouragement(1), ENCOURAGEMENTS[0])
        self.assertEqual(pick_encouragement(2), ENCOURAGEMENTS[1])
        self.assertEqual(
            pick_encouragement(len(ENCOURAGEMENTS) + 1), ENCOURAGEMENTS[0]
        )
        self.assertEqual(pick_encouragement(None), ENCOURAGEMENTS[0])


class DeductionsFromItemsTest(unittest.TestCase):
    def test_all_non_full_items_are_included(self):
        items = [
            _item("①", "达标项", 1.0, 1.0),
            _item("②", "扣分项甲", 0.5, 1.0, "理由甲"),
            _item("③", "扣分项乙", 0.0, 0.5, "理由乙"),
        ]
        deductions = deductions_from_items(items)
        self.assertEqual(len(deductions), 2)
        self.assertEqual(deductions[0]["item"], "② 扣分项甲")
        self.assertEqual(deductions[0]["deduct_score"], 0.5)
        self.assertEqual(deductions[1]["item"], "③ 扣分项乙")
        self.assertEqual(deductions[1]["deduct_score"], 0.5)

    def test_float_tolerance_skips_full_marks(self):
        items = [_item("①", "满分", 0.999, 1.0, "误差")]
        self.assertEqual(deductions_from_items(items), [])


class OralVisualWeightParseTest(unittest.TestCase):
    def test_percent_split(self):
        self.assertEqual(parse_oral_visual_weight("口述20% 视觉80%"), (0.2, 0.8))
        self.assertEqual(parse_oral_visual_weight("视觉80%、口述20%"), (0.2, 0.8))

    def test_ratio_split(self):
        self.assertEqual(parse_oral_visual_weight("口述:视觉=3:7"), (0.3, 0.7))

    def test_single_side(self):
        self.assertEqual(parse_oral_visual_weight("视觉100%"), (0.0, 1.0))
        self.assertEqual(parse_oral_visual_weight("口述100%"), (1.0, 0.0))

    def test_blank_or_unparseable_returns_none(self):
        self.assertIsNone(parse_oral_visual_weight(""))
        self.assertIsNone(parse_oral_visual_weight("以口述为主"))


if __name__ == "__main__":
    unittest.main()
