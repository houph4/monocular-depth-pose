"""Tests for the public API, the two sampling protocols and the optional torch path."""

import unittest
from importlib.util import find_spec

import numpy as np

from src import adapt_depth
from src.depth_conditions import degraded_depth
from src.diagnostic_depth import sample_target
from src.local_residual import complete_target, rebalance_weights
from tools.demo import make_example


class AdapterTests(unittest.TestCase):
    def setUp(self):
        self.prior, self.sensor, self.mask, self.truth = make_example()

    def test_measurements_and_support(self):
        self.sensor[0, 0] = 1.5
        valid = self.sensor == 0
        y, x = np.nonzero(self.sensor * self.mask)
        valid[y[1:], x[1:]] = True
        valid[96, 96] = False
        for variant in ("fixed", "geometry"):
            z, _, info = adapt_depth(self.prior, self.sensor, self.mask, valid, weights=variant)
            self.assertEqual(info["fit"]["anchors"], 15)
            np.testing.assert_array_equal(z[y, x], self.sensor[y, x])
            self.assertFalse(z[~self.mask].any())
            self.assertEqual(z[96, 96], 0)

    def test_affine_fallback_and_low_support(self):
        z, _, info = adapt_depth(np.ones_like(self.prior), self.sensor, self.mask)
        self.assertEqual(info["fit"]["status"], "scale_fallback_constant_prior")
        self.assertTrue((z[self.mask] > 0).all())
        few, _ = sample_target(self.truth, self.mask, "few", 7, 0)
        z, _, info = adapt_depth(self.prior, few, self.mask)
        self.assertEqual(info["completion"]["filled"], 0)
        np.testing.assert_array_equal(z, few)

    def test_offset_cancellation(self):
        for adjust in (False, True):
            a, _ = complete_target(self.sensor, self.mask, self.prior, balance_geometry=adjust)
            b, _ = complete_target(
                self.sensor, self.mask, self.prior + 0.2, balance_geometry=adjust
            )
            np.testing.assert_allclose(a, b, atol=5e-7, rtol=0)

    def test_feasible_centroid_step(self):
        rng = np.random.default_rng(21)
        offsets = rng.normal(size=(200, 8, 2))
        offsets[:, :, 0] += 2
        base = rng.dirichlet(np.ones(8), size=200)

        def norm(w):
            return np.linalg.norm(np.einsum("nk,nki->ni", w, offsets), axis=1)

        for penalty in (0.1, 1, 10):
            w = rebalance_weights(base, offsets, penalty)
            self.assertTrue((w >= 0).all())
            np.testing.assert_allclose(w.sum(1), 1)
            self.assertTrue((norm(w) <= norm(base) + 1e-12).all())

    def test_budget_nesting_and_matched_background(self):
        scene = np.where(self.mask, self.truth, 1.75)
        a, b = [sample_target(scene, self.mask, "object", n, 0)[0] for n in (16, 64)]
        np.testing.assert_array_equal(a[a > 0], b[a > 0])
        gap, scattered = [
            degraded_depth(scene, self.mask, "image", k)[0] for k in ("gap75", "matched25")
        ]
        self.assertEqual(np.count_nonzero(gap), np.count_nonzero(scattered))
        np.testing.assert_array_equal(gap[~self.mask], scattered[~self.mask])
        z, _, info = adapt_depth(
            1 / scene, gap, self.mask, support="scene", representation="relative_inverse_depth"
        )
        self.assertEqual(info["fit"]["status"], "ok")
        np.testing.assert_array_equal(z[gap > 0], gap[gap > 0])

    @unittest.skipUnless(find_spec("torch"), "Optional PyTorch installation")
    def test_tensor_path(self):
        import torch
        from src.torch_adapter import adapt_sparse

        # Eight anchors remove any ambiguity at the nearest-neighbor cutoff.
        sensor, _ = sample_target(self.truth, self.mask, "test", 8, 0)
        expected, _, _ = adapt_depth(self.prior, sensor, self.mask)
        for device in ["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"]:
            ts = [torch.as_tensor(a, device=device) for a in (self.prior, sensor, self.mask)]
            z, _ = adapt_sparse(*ts)
            np.testing.assert_allclose(z.cpu().numpy(), expected, atol=2e-6, rtol=0)


if __name__ == "__main__":
    unittest.main()
