"""One observation in, two maps in meters and diagnostic metadata out."""

import numpy as np

from .depth_alignment import align_prediction
from .diagnostic_depth import metric_fit
from .local_residual import complete_target


def adapt_depth(
    prior,
    sensor,
    mask,
    valid=None,
    *,
    support="target",
    representation="metric_z_meters",
    seed=0,
    weights="geometry",
    neighbours=8,
    regularization=1.0,
):
    """Align a prior and interpolate residuals only inside the target.

    All arrays share one H x W grid. Sensor values are axial depths in meters.
    'target' discards background measurements. 'scene' uses them for fitting
    and retains them in the output. The validity mask applies only to the prior.
    """
    prior = np.asarray(prior)
    sensor = np.asarray(sensor)
    mask = np.asarray(mask, dtype=bool)
    valid = np.isfinite(prior) if valid is None else np.asarray(valid, dtype=bool)
    if prior.ndim != 2 or any(a.shape != prior.shape for a in (sensor, mask, valid)):
        raise ValueError("prior, sensor, mask and valid must share a 2D grid")
    if support not in ("target", "scene") or weights not in ("fixed", "geometry"):
        raise ValueError("Expected target/scene support and fixed/geometry weights")
    if support == "target" and representation != "metric_z_meters":
        raise ValueError("Relative inverse depth requires scene support")

    observed = np.isfinite(sensor) & (sensor > 0)
    if support == "target":
        observed &= mask
    sensor = np.where(observed, sensor, 0).astype(np.float32)

    if support == "target":
        aligned, fit = metric_fit(prior, valid, sensor, observed, seed=seed)
        aligned = np.where(mask, aligned, 0).astype(np.float32)
    else:
        aligned, fit = align_prediction(
            prior, valid, sensor, observed, representation=representation, seed=seed
        )

    completed, info = complete_target(
        sensor,
        mask,
        aligned,
        neighbours=neighbours,
        balance_geometry=weights == "geometry",
        geometry_regularization=regularization,
    )
    return completed, aligned, {"fit": fit, "completion": info}
