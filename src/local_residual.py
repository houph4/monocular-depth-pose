"""Paired target-local completion controls, with and without a monocular prior."""

import numpy as np
from scipy.spatial import cKDTree


def rebalance_weights(weight, offsets, regularization=1.0):
    """Take a feasible centroid-reducing step for each query (N x k x 2 offsets)."""
    if not np.isfinite(regularization) or regularization <= 0:
        raise ValueError("regularization must be finite and positive")
    # Normalize each neighborhood and center it to keep the weight sum fixed.
    scale = np.sqrt(np.square(offsets).sum(axis=(1, 2), keepdims=True))
    directions = offsets / scale
    centroid = np.einsum("nki,nk->ni", directions, weight)
    centered = directions - directions.mean(axis=1, keepdims=True)
    gram = np.swapaxes(centered, 1, 2) @ centered
    system = gram + regularization * np.eye(2)
    coefficients = np.linalg.solve(system, centroid[..., None])
    change = -(centered @ coefficients)[..., 0]
    # Stop at the first simplex boundary if the full step gives negative weights.
    limits = np.full_like(change, np.inf)
    np.divide(-weight, change, out=limits, where=change < 0)
    step = np.minimum(1, limits.min(axis=1, keepdims=True))
    updated = np.maximum(0, weight + step * change)
    return updated / updated.sum(axis=1, keepdims=True)


def complete_target(
    sensor, mask, prior=None, neighbours=8, *, balance_geometry=False, geometry_regularization=1.0
):
    """Preserve measurements and fill missing target pixels by inverse-squared-distance weights.

    With a prior, interpolate sensor-minus-prior residuals. Without a prior,
    interpolate measured depth. Identical spatial neighbours and weights isolate
    the local shape increment wherever prior support is shared.
    """
    if not isinstance(neighbours, (int, np.integer)) or neighbours < 1:
        raise ValueError("neighbours must be a positive integer")
    sensor = np.asarray(sensor, np.float32)
    mask = np.asarray(mask, bool)
    anchors = mask & np.isfinite(sensor) & (sensor > 0)
    if prior is not None:
        prior = np.asarray(prior, np.float32)
        prior_valid = np.isfinite(prior) & (prior > 0)
        anchors &= prior_valid
    else:
        prior_valid = np.ones_like(mask)
    query = mask & ~(np.isfinite(sensor) & (sensor > 0)) & prior_valid
    result = sensor.copy()
    n = int(anchors.sum())
    if n < 8 or not query.any():
        return result, dict(
            anchors=n, filled=0, status="insufficient_support" if n < 8 else "no_holes"
        )
    reference_yx = np.column_stack(np.nonzero(anchors))
    query_yx = np.column_stack(np.nonzero(query))
    distance, index = cKDTree(reference_yx).query(query_yx, k=min(neighbours, n), workers=1)
    if neighbours == 1:
        distance, index = distance[:, None], index[:, None]
    weight = 1.0 / np.maximum(distance, 0.5) ** 2
    weight /= weight.sum(1, keepdims=True)
    values = sensor[anchors].astype(np.float64)
    if prior is not None:
        values -= prior[anchors]
    filled = (weight * values[index]).sum(1)
    if prior is not None:
        filled += prior[query]
    if balance_geometry:
        if prior is None:
            raise ValueError("Geometric balancing requires an aligned prior")
        offsets = reference_yx[index] - query_yx[:, None, :]
        adjusted = rebalance_weights(weight, offsets, geometry_regularization)
        candidate = prior[query] + (adjusted * values[index]).sum(1)
        # Keep both variants on the same valid support.
        use = np.isfinite(filled) & (filled > 0) & np.isfinite(candidate) & (candidate > 0)
        filled[use] = candidate[use]
        before = np.linalg.norm(np.einsum("nk,nki->ni", weight, offsets), axis=1)
        after = np.linalg.norm(np.einsum("nk,nki->ni", adjusted, offsets), axis=1)
        geometry = dict(
            reweighted=int(use.sum()),
            mean_centroid_offset_before_px=float(before[use].mean()) if use.any() else None,
            mean_centroid_offset_after_px=float(after[use].mean()) if use.any() else None,
        )
    else:
        geometry = {}
    result[query] = np.where(np.isfinite(filled) & (filled > 0), filled, 0)
    return result, dict(
        anchors=n,
        filled=int(np.count_nonzero(result[query])),
        median_nearest_distance_px=float(np.median(distance[:, 0])),
        p95_nearest_distance_px=float(np.quantile(distance[:, 0], 0.95)),
        neighbours=neighbours,
        status="ok",
        **geometry,
    )
