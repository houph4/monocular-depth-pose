"""Make budget or matched-layout inputs from one registered depth observation."""

import argparse
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.depth_conditions import degraded_depth
from src.diagnostic_depth import sample_target


def generate(path, target, draw, output):
    with np.load(path, allow_pickle=False) as data:
        reference = data["reference"]
        prior = data["prior"]
        mask = data["mask"].astype(bool)
        valid = data["valid"] if "valid" in data else np.isfinite(prior)
    if reference.ndim != 2 or any(x.shape != reference.shape for x in (mask, prior, valid)):
        raise ValueError("reference, prior, mask and valid must share a 2D grid")
    output.mkdir(parents=True, exist_ok=True)

    def save(name, sensor, seed):
        dst = output / f"{name}.npz"
        if dst.resolve() == path.resolve():
            raise ValueError("Choose an output directory separate from the input")
        np.savez_compressed(dst, prior=prior, sensor=sensor, mask=mask, valid=valid)
        print(f"{dst}: {np.count_nonzero(sensor[mask])} target pixels, --seed {seed}")

    for n in (16, 64, 256):
        sparse, info = sample_target(reference, mask, target, n, draw)
        save(f"n{n}", sparse, info["selection_seed"])

    image = target.rsplit("_", 1)[0]
    for layout in ("gap75", "matched25"):
        retained, info = degraded_depth(reference, mask, image, layout, draw)
        save(layout, retained, info["seed"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "input", type=Path, help="NPZ containing reference, prior, mask and optional valid"
    )
    p.add_argument("--target", required=True, help="dataset_scene_image_object key")
    p.add_argument("--draw", type=int, default=0)
    p.add_argument("--output", type=Path, default=Path("outputs/samples"))
    args = p.parse_args()
    generate(args.input, args.target, args.draw, args.output)
