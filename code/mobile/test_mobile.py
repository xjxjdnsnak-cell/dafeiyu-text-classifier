"""Small public fixtures for the selection and grouping invariants."""
import unittest

import numpy as np

from train import choose, context, matrix


class MobileTests(unittest.TestCase):
    def test_ties_and_ineligible_are_not_split_or_dropped(self):
        scores = np.array([4, 3, 3, 1, 6], dtype=float)
        y = np.array([1, 1, 0, 0, 1])
        keep = np.array([True, True, True, True, False])
        point = choose(scores, y, keep, 0.01)
        self.assertEqual((point["tp"], point["fp"], point["fn"], point["tn"]), (1, 0, 2, 2))
        self.assertEqual(point["accuracy"], 3 / 5)
        self.assertGreater(point["threshold"], 3)
        self.assertLessEqual(point["threshold"], 4)

    def test_vocab_never_uses_validation_counts(self):
        keys, x = matrix([np.array(a) for a in [[1, 2], [1], [2, 3], [2, 3]]], 2, 2)
        self.assertEqual(keys.tolist(), [1])
        self.assertEqual(x.toarray().ravel().tolist(), [1, 1, 0, 0])

    def test_context_does_not_cross_videos_authors_or_empty_mentions(self):
        groups = [("a", 1), ("a", 1), ("a", 2), ("b", 1), ("a", 1)]
        result = context(groups, np.array([1, 3, 5, 7, 9]), [True, True, True, True, False])
        np.testing.assert_array_equal(result[:, 0], [2, 2, 1, 1, 0])
        np.testing.assert_array_equal(result[0], [2, 3, 1, 2])


if __name__ == "__main__":
    unittest.main()
