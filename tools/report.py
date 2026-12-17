"""Recompute paired comparisons from per-target scores. No pose model required."""

import csv
import gzip
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1] / "results"
DATASETS = {"lmo": 1445, "tudl": 600, "ycbv": 4123}
BUDGETS = (16, 64, 256)
LAYOUTS = ("matched25", "gap75")
FIELDS = (
    "measured",
    "spatial",
    "fixed",
    "geometry",
    "mae_spatial_mm",
    "mae_fixed_mm",
    "mae_geometry_mm",
    "offset_before_px",
    "offset_after_px",
)


def load_rows(name, keys, fields):
    data = {ds: {} for ds in DATASETS}
    with gzip.open(ROOT / name, "rt", newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            target = row["target"]
            ds = target.split("_")[0]
            values = data[ds].setdefault(target, {})
            key = tuple(row[k] for k in keys)
            if key in values:
                raise ValueError(f"Duplicate entry: {target}, {key}")
            values[key] = [float(row[k] or "nan") for k in fields]
    for ds, records in data.items():
        if len(records) != DATASETS[ds]:
            raise ValueError(f"Incomplete target list for {ds}")
    return data


def available_mean(a, axis=0):
    """Exclude missing depth scores, preserving targets with no predictions as NaN."""
    n = np.isfinite(a).sum(axis=axis)
    return np.divide(
        np.nansum(a, axis=axis), n, out=np.full_like(n, np.nan, dtype=float), where=n > 0
    )


def paired_intervals(targets, deltas):
    """Resample images jointly, retaining their targets and all method pairs."""
    images, ids = np.unique([key.rsplit("_", 1)[0] for key in targets], return_inverse=True)
    sums = np.zeros((len(images), deltas.shape[1]))
    np.add.at(sums, ids, deltas)
    counts = np.bincount(ids)
    rng = np.random.default_rng(6502)
    probs = np.full(len(images), 1 / len(images))
    # Bound memory on the largest dataset.
    samples = []
    for _ in range(40):
        weights = rng.multinomial(len(images), probs, size=100)
        samples.append((weights @ sums) / (weights @ counts)[:, None])
    return np.percentile(np.vstack(samples), [2.5, 97.5], axis=0)


def experiments():
    data = load_rows("wapr.csv.gz", ["condition"], FIELDS)
    for ds, records in data.items():
        targets = sorted(records)

        def block(keys):
            a = np.array([[records[t][(k,)] for k in keys] for t in targets])
            if not np.isfinite(a[:, :, :4]).all():
                raise ValueError("Missing recall score")
            return available_mean(a, axis=1)

        budget = {n: block([f"n{n}_r{i}" for i in range(3)]) for n in BUDGETS}
        dispersed, gap = (block([k]) for k in LAYOUTS)
        a = budget[16]
        gains = np.column_stack(
            [
                a[:, 2] - a[:, 1],
                a[:, 3] - a[:, 2],
                dispersed[:, 3] - dispersed[:, 0],
                gap[:, 3] - gap[:, 0],
            ]
        )
        gains = np.column_stack([gains, gains[:, 3] - gains[:, 2]]) * 100
        yield ds, targets, budget, dispersed, gap, gains


def shared_prior():
    data = load_rows(
        "shared_prior.csv.gz",
        ["condition", "method"],
        ["ar", "mae_mm", "rmse_mm", "reference_pixels", "valid_pixels"],
    )
    for ds, records in data.items():
        for condition in ("target16", "matched25"):
            pair = np.array(
                [
                    [records[t][(condition, m)] for m in ("priorda", "adapter")]
                    for t in sorted(records)
                ]
            )
            if not np.isfinite(pair[:, :, 0]).all():
                raise ValueError("Missing recall score")
            yield ds, condition, pair


def main():
    print("Table I | fast MoGe-3-L | PriorDA vs adapter | AR (%) / MAE (mm) / RMSE (mm)")
    for ds, condition, pair in shared_prior():

        def compare(a):
            return " vs ".join(
                f"{ar * 100:.2f} / {mae:.2f} / {rmse:.2f}"
                for ar, mae, rmse in available_mean(a[:, :, :3])
            )

        print(f"{ds:5} {condition:10} {compare(pair)}")
        if condition == "target16":
            full = ((pair[:, :, 3] > 0) & (pair[:, :, 3] == pair[:, :, 4])).all(axis=1)
            print(f"      full coverage ({full.sum()}): {compare(pair[full])}")

    for ds, targets, budget, dispersed, gap, gains in experiments():
        print(f"\n{ds.upper()} | {len(targets)} targets | original MoGe-3-L")
        print("Tables II & IV | paired AR differences (pp) and 95% intervals")
        lo, hi = paired_intervals(targets, gains)
        for label, value, lower, upper in zip(
            ("Shape", "Weighting", "Dispersed", "Gap", "Gap - dispersed"), gains.mean(0), lo, hi
        ):
            print(f"{label:16} {value:+6.2f} [{lower:+.2f}, {upper:+.2f}]")
        before, after = available_mean(budget[16][:, 7:])
        print(f"16-point centroid offset (px): {before:.2f} -> {after:.2f}")
        print("AR (%) | measured / spatial / fixed / geometry")
        for condition, a in [*budget.items(), ("dispersed", dispersed), ("gap", gap)]:
            print(f"{str(condition):10}", np.round(a[:, :4].mean(0) * 100, 2))
        print("Table VI | MAE (mm) | spatial / fixed / geometry")
        for n, a in budget.items():
            print(n, np.round(available_mean(a[:, 4:7]), 2))


if __name__ == "__main__":
    main()
