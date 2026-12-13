from __future__ import annotations

import unittest

import numpy as np

from link_budget_app.valley_detection import detect_valleys


class ValleyDetectionTests(unittest.TestCase):
    def test_linear_one_db_crossings_are_interpolated(self) -> None:
        valleys = detect_valleys(np.array([0.0, 1.0, 2.0]), np.array([3.0, 0.0, 3.0]), delta_db=1.0)
        self.assertEqual(len(valleys), 1)
        self.assertAlmostEqual(valleys[0].f_left_ghz, 2.0 / 3.0, places=12)
        self.assertAlmostEqual(valleys[0].f_right_ghz, 4.0 / 3.0, places=12)
        self.assertAlmostEqual(valleys[0].width_ghz, 2.0 / 3.0, places=12)

    def test_multiple_valleys_are_ranked_by_loss_then_width(self) -> None:
        frequency = np.arange(11.0)
        loss = np.array([4.0, 1.0, 0.0, 1.0, 4.0, 5.0, 4.0, 1.0, 0.5, 1.0, 4.0])
        valleys = detect_valleys(frequency, loss, top_n=2)
        self.assertEqual([item.f_min_ghz for item in valleys], [2.0, 8.0])
        self.assertAlmostEqual(valleys[0].width_ghz, 2.0)

    def test_overlapping_threshold_intervals_are_merged(self) -> None:
        frequency = np.arange(5.0)
        loss = np.array([2.0, 0.0, 0.8, 0.2, 2.0])
        valleys = detect_valleys(frequency, loss, delta_db=1.0)
        self.assertEqual(len(valleys), 1)
        self.assertEqual(valleys[0].f_min_ghz, 1.0)
        self.assertLess(valleys[0].f_left_ghz, 1.0)
        self.assertGreater(valleys[0].f_right_ghz, 3.0)

    def test_boundary_minimum_and_monotonic_curve_are_explicit(self) -> None:
        valleys = detect_valleys(np.arange(5.0), np.array([4.0, 3.0, 2.0, 1.0, 0.0]))
        self.assertEqual(len(valleys), 1)
        self.assertEqual(valleys[0].f_min_ghz, 4.0)
        self.assertTrue(valleys[0].edge_clipped)
        self.assertTrue(valleys[0].no_interior_valley)

    def test_plateau_is_one_interior_valley(self) -> None:
        valleys = detect_valleys(np.arange(4.0), np.array([4.0, 1.0, 1.0, 4.0]))
        self.assertEqual(len(valleys), 1)
        self.assertFalse(valleys[0].no_interior_valley)
        self.assertFalse(valleys[0].edge_clipped)

    def test_invalid_frequency_grid_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            detect_valleys(np.array([100.0, 100.0]), np.array([1.0, 2.0]))


if __name__ == "__main__":
    unittest.main()
