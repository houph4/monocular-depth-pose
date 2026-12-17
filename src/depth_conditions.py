"""Shared, image-keyed degradation of real sensor observations."""

import hashlib
import numpy as np

CONDITIONS = ["clean", "sparse05", "gap50", "gap75", "gap90"]


def degraded_depth(depth, mask, image_key, condition, repeat=0):
    if condition == "matched25":
        gap, info = degraded_depth(depth, mask, image_key, "gap75", repeat)
        seed = int(hashlib.sha256(f"{image_key}:matched25:{repeat}".encode()).hexdigest()[:8], 16)
        rng = np.random.default_rng(seed)
        valid = mask & np.isfinite(depth) & (depth > 0)
        indices = np.flatnonzero(valid)
        chosen = rng.choice(indices, size=info["object_anchors"], replace=False)
        result = gap.copy()
        result[mask] = 0
        result.flat[chosen] = np.maximum(
            depth.flat[chosen] + rng.normal(0, 0.001, len(chosen)), 1e-6
        )
        return result, dict(
            seed=seed,
            noise_sigma_m=0.001,
            object_anchors=len(chosen),
            matched_to="gap75",
            repeat=repeat,
        )
    if condition not in CONDITIONS:
        raise ValueError(condition)
    seed = int(hashlib.sha256(f"{image_key}:{condition}:{repeat}".encode()).hexdigest()[:8], 16)
    rng = np.random.default_rng(seed)
    valid = np.isfinite(depth) & (depth > 0)
    anchors = valid.copy()
    angle = None
    if condition == "sparse05":
        anchors &= rng.random(depth.shape) < 0.05
    elif condition.startswith("gap") and mask.any():
        # Same image/seed defines the direction; target silhouette defines the cut.
        angle = float(rng.uniform(0, 2 * np.pi))
        yy, xx = np.indices(depth.shape)
        coordinate = xx * np.cos(angle) + yy * np.sin(angle)
        fraction = int(condition[3:]) / 100
        cut = np.quantile(coordinate[mask], 1 - fraction)
        anchors[mask & (coordinate >= cut)] = False
    sigma = 0.0 if condition == "clean" else 0.001
    sensor = np.where(
        anchors, np.maximum(depth + rng.normal(0, sigma, depth.shape), 1e-6), 0
    ).astype(np.float32)
    return sensor, dict(
        seed=seed,
        noise_sigma_m=sigma,
        half_plane_angle_rad=angle,
        object_anchors=int((anchors & mask).sum()),
        repeat=repeat,
    )
