"""Regression checks on stored scores using the rounding of the paper tables."""

import unittest
import numpy as np
from tools.report import experiments, shared_prior, paired_intervals, available_mean


class ScoreTests(unittest.TestCase):
    def test_same_prior(self):
        ds, condition, a = next(x for x in shared_prior() if x[:2] == ("tudl", "target16"))
        self.assertEqual(len(a), 600)
        np.testing.assert_allclose(a[:, :, 0].mean(0) * 100, [57.92, 79.42], atol=0.005)
        np.testing.assert_allclose(available_mean(a[:, :, 1]), [57.30, 65.44], atol=0.005)
        same = ((a[:, :, 3] > 0) & (a[:, :, 3] == a[:, :, 4])).all(axis=1)
        self.assertEqual(same.sum(), 565)
        np.testing.assert_allclose(a[same, :, 0].mean(0) * 100, [58.04, 80.21], atol=0.005)

    def test_shape_and_layout(self):
        expected = {
            "lmo": [10.17, -0.10, 0.90, -4.77, -5.66],
            "tudl": [9.45, 0.71, 0.65, -8.01, -8.66],
            "ycbv": [10.23, -0.05, 0.79, 0.66, -0.12],
        }
        for ds, targets, _, _, _, gains in experiments():
            np.testing.assert_allclose(gains.mean(0), expected[ds], atol=0.005)
            if ds == "tudl":
                lo, hi = paired_intervals(targets, gains[:, :2])
                np.testing.assert_allclose(lo, [7.76, 0.21], atol=0.005)
                np.testing.assert_allclose(hi, [11.16, 1.23], atol=0.005)
