"""Convert a registered prior, sparse depth and object mask to metric depth."""

import argparse
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import adapt_depth


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("input", type=Path, help="NPZ with prior, sensor, mask and optional valid")
    p.add_argument("output", type=Path, help="Destination NPZ")
    p.add_argument("--support", choices=("target", "scene"), default="target")
    p.add_argument(
        "--representation",
        choices=("metric_z_meters", "relative_inverse_depth"),
        default="metric_z_meters",
    )
    p.add_argument("--seed", type=int, default=0, help="Calibration subsampling seed")
    p.add_argument(
        "--weights",
        choices=("geometry", "fixed"),
        default="geometry",
        help="Adjust geometry or keep inverse-squared-distance weights",
    )
    p.add_argument("--neighbours", type=int, default=8, help="Maximum local anchor count")
    p.add_argument("--regularization", type=float, default=1.0, help="Weight penalty (lambda)")
    p.add_argument(
        "--cuda", action="store_true", help="PyTorch fast path for up to 16 target anchors"
    )
    args = p.parse_args()
    if args.output.suffix != ".npz" or args.input.resolve() == args.output.resolve():
        p.error("Choose a separate output path ending in .npz.")
    if args.cuda and (
        args.support != "target"
        or args.weights != "geometry"
        or args.representation != "metric_z_meters"
        or args.neighbours != 8
        or args.regularization != 1
    ):
        p.error("CUDA requires the default metric target protocol and default weights.")
    if args.neighbours < 1 or not np.isfinite(args.regularization) or args.regularization <= 0:
        p.error("Neighbour count and weight penalty must be positive and finite.")
    try:
        with np.load(args.input, allow_pickle=False) as data:
            inputs = {k: data[k] for k in ("prior", "sensor", "mask")}
            if "valid" in data:
                inputs["valid"] = data["valid"]
        if args.cuda:
            import torch
            from src.torch_adapter import adapt_sparse

            if not torch.cuda.is_available():
                p.error("CUDA unavailable. Omit --cuda to use NumPy and SciPy.")
            tensors = {k: torch.as_tensor(v, device="cuda") for k, v in inputs.items()}
            completed, aligned = (x.cpu().numpy() for x in adapt_sparse(**tensors))
            print("CUDA target fit. Nonzero output pixels:", np.count_nonzero(completed))
        else:
            completed, aligned, info = adapt_depth(
                **inputs,
                support=args.support,
                representation=args.representation,
                seed=args.seed,
                weights=args.weights,
                neighbours=args.neighbours,
                regularization=args.regularization,
            )
            print(
                f"Calibration {info['fit']['status']}. Filled {info['completion']['filled']} target pixels."
            )
    except (OSError, ValueError, KeyError, ImportError) as exc:
        p.error(str(exc))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output, completed=completed, aligned_prior=aligned)


if __name__ == "__main__":
    main()
