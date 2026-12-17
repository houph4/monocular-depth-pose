"""Run the adapter on a synthetic fluted surface with 16 measurements."""

import argparse
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import adapt_depth
from src.diagnostic_depth import sample_target, depth_metrics
from src.local_residual import complete_target


def make_example():
    """Generate a curved, grooved object and a biased prediction of its surface."""
    y, x = np.mgrid[-1:1:192j, -1:1:192j]
    angle = np.arctan2(y, x)
    radius = np.hypot(x, y)
    flutes = np.cos(10 * angle + 2 * radius)
    mask = radius < 0.86 + 0.045 * flutes
    relief = np.sqrt(np.maximum(0, 1 - (radius / 0.93) ** 2))
    z = 1.13 - 0.27 * relief - 0.042 * radius * flutes + 0.038 * x
    truth = np.where(mask, z, 0).astype(np.float32)
    # Model a scale error, an additive bias and a slowly varying local error.
    prior = np.where(mask, 1.22 * z + 0.06 + 0.014 * np.sin(4 * x + y), 0).astype(np.float32)
    sensor, _ = sample_target(truth, mask, "fluted", 16, 0)
    return prior, sensor, mask, truth


def run(output):
    output.mkdir(exist_ok=True, parents=True)
    prior, sensor, mask, truth = make_example()
    np.savez_compressed(output / "input.npz", prior=prior, sensor=sensor, mask=mask)
    spatial, _ = complete_target(sensor, mask)
    fixed, _, _ = adapt_depth(prior, sensor, mask, weights="fixed")
    completed, aligned, info = adapt_depth(prior, sensor, mask)
    maps = dict(spatial=spatial, fixed=fixed, completed=completed)
    np.savez_compressed(output / "demo.npz", reference=truth, aligned_prior=aligned, **maps)

    observed = sensor > 0
    print(f"{info['completion']['anchors']} anchors | synthetic target | held-out MAE")
    for name, depth in maps.items():
        np.testing.assert_array_equal(depth[observed], sensor[observed])
        metric = depth_metrics(depth, truth, mask, exclude=observed)
        print(f"{name:>10}  {metric['mae_mm']:6.2f} mm")
    print(f"Saved input.npz and demo.npz in {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("outputs"))
    run(parser.parse_args().output)
