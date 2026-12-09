"""Synthetic fixtures, without archived comments."""

import unittest
from collections import Counter

from adjudicate import join
from mixed import isolate


class ReviewTests(unittest.TestCase):
    def setUp(self):
        self.group = [
            {"bvid": "example", "rpid": str(i), "gold": y, "new": p}
            for i, (y, p) in enumerate([(0, 1), (1, 0), (1, 1)])
        ]
        self.sheet = [
            {
                "编号": str(i),
                "原评论": f"https://www.bilibili.com/video/example/#reply{i}",
                "类别": kind,
                "原标签依据": "fixture",
            }
            for i, kind in enumerate(["误拦", "漏判"])
        ]
        self.rows = [
            {
                "编号": r["编号"],
                "原分类": r["类别"],
                "原标签依据": "fixture",
                "我的判断": label,
            }
            for r, label in zip(self.sheet, ["AI", "不确定"], strict=True)
        ]

    def test_reordered_and_uncertain(self):
        revised, _ = join(self.group, self.sheet, self.rows[::-1])
        self.assertEqual(revised, [1, None, 1])
        self.assertEqual(self.group[0]["gold"], 0)
        self.rows[1]["我的判断"] = ""
        self.assertEqual(join(self.group, self.sheet, self.rows)[1]["未填写"], 1)

    def test_incomplete_and_duplicate(self):
        for rows in [self.rows[:1], self.rows[:1] * 2]:
            with self.assertRaises(ValueError):
                join(self.group, self.sheet, rows)

    def test_only_disagreements_can_change(self):
        self.sheet[1]["原评论"] = "https://www.bilibili.com/video/example/#reply2"
        with self.assertRaises(ValueError):
            join(self.group, self.sheet, self.rows)

    def test_isolation_and_deduplication(self):
        raw = [
            {
                "rpid": str(i),
                "mid": u,
                "bvid": v,
                "text": t,
                "account": {"uname": "", "level": None, "vip": None},
            }
            for i, (u, v, t) in enumerate(
                [
                    ("a", "x", "test"),
                    ("b", "old", "test"),
                    ("b", "x", "＠甲 例子"),
                    ("b", "x", "new"),
                    ("b", "x", "ＮＥＷ"),
                ]
            )
        ]
        stats = Counter()
        rows = isolate(raw, ({"a"}, {"old"}, {"@ 例子"}), stats)
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["profile"], (-1, -1))
        self.assertEqual(
            stats, {"author": 1, "video": 1, "masked_text": 1, "empty_or_duplicate": 1}
        )
