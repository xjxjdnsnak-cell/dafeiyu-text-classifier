"""Public synthetic fixtures for sample exclusions."""

import hashlib
import unittest
from unittest.mock import patch

from clean import replay, summarize, validate


class FilterTests(unittest.TestCase):
    def test_manifest_is_content_bound(self):
        rows = [{"rpid": "1", "text": "sample"}]
        entry = {
            "rpid": "1",
            "sha256": hashlib.sha256(b"sample").hexdigest(),
            "reason": "ad_review",
        }
        self.assertEqual(validate(rows, [entry]), {"1": "ad_review"})
        for entries in (
            [entry, entry],
            [{**entry, "sha256": "stale"}],
            [{**entry, "rpid": "other"}],
        ):
            with self.assertRaises(ValueError):
                validate(rows, entries)

    @patch("clean.score")
    def test_remove_before_grouping_keep_unlabeled_peers(self, score):
        def sample(i):
            return {
                "rpid": i,
                "uid": i == "unrelated",
                "bvid": "video",
                "username": None,
                "profile": [2, 0],
                "source_name": "sample",
                "text": i,
                "reviewed": 0,
                "gold": 0,
            }

        frame = [sample(k) for k in ("removed", "user-request", "peer", "unrelated")]
        kept = replay({"sample": frame}, frame[:2], {"removed"}, None, True)
        self.assertEqual(
            [r["rpid"] for r in score.call_args.args[2]], ["user-request", "peer"]
        )
        self.assertEqual([r["rpid"] for r in kept], ["user-request"])

    def test_uncertain_is_not_silently_corrected(self):
        report = summarize(
            [
                {"gold": 0, "reviewed": None, "new": 1},
                {"gold": 0, "reviewed": 0, "new": 0},
                {"gold": 0, "reviewed": 1, "new": 1},
                {"gold": 1, "reviewed": 1, "new": 1},
            ]
        )
        self.assertEqual(report["raw"]["fp"], 2)
        self.assertEqual(report["retain"]["fp"], 1)
        self.assertEqual(report["known"]["n"], 3)
