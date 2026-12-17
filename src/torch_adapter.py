"""CUDA implementation of the 16-anchor geometry-weighted depth adapter."""

import torch


def median(x):
    """Average the two middle samples for even-sized inputs, as NumPy does."""
    ordered = x.sort().values
    middle = x.numel() // 2
    return (ordered[middle] + ordered[(x.numel() - 1) // 2]) / 2


def fit_target(depth, prior, anchors):
    valid = (prior > 0) & torch.isfinite(prior)
    x = prior[anchors].double()
    y = depth[anchors].double()
    if len(x) < 8:
        return torch.zeros_like(prior)
    scale = median(y / x)
    spread = x.std(correction=0)
    center = median(x)
    coordinate = (x - center) / spread.clamp_min(1e-8)
    weight = torch.ones_like(x)
    # One ordinary fit, then eight Huber-weighted fits.
    for _ in range(9):
        total = weight.sum()
        m = (weight * coordinate).sum() / total
        z = (weight * y).sum() / total
        u = coordinate - m
        slope = (weight * u * (y - z)).sum() / (weight * u.square()).sum().clamp_min(1e-20)
        intercept = z - slope * m
        residual = slope * coordinate + intercept - y
        deviation = 1.4826 * median((residual - median(residual)).abs())
        weight = (1.345 * deviation.clamp_min(1e-6) / residual.abs().clamp_min(1e-12)).clamp_max(1)
    alpha = slope / spread.clamp_min(1e-8)
    beta = intercept - alpha * center
    usable = (spread > 1e-8) & (alpha > 0) & torch.isfinite(alpha) & torch.isfinite(beta)
    aligned = (
        torch.where(usable, alpha, scale) * prior.double() + torch.where(usable, beta, 0)
    ).float()
    return torch.where(valid & (aligned > 0) & torch.isfinite(aligned), aligned, 0)


def interpolate(depth, mask, aligned):
    measured = torch.isfinite(depth) & (depth > 0)
    valid = (aligned > 0) & torch.isfinite(aligned)
    anchors = mask & measured & valid
    queries = mask & ~measured & valid
    reference = anchors.nonzero().float()
    missing = queries.nonzero().float()
    if len(reference) < 8 or not len(missing):
        return depth
    # Pixel coordinates are integers and these squared distances are exact in FP32.
    distance = (missing[:, None, :] - reference[None, :, :]).square().sum(dim=-1)
    distance, selected = distance.topk(8, largest=False)
    weights = distance.double().clamp_min(0.25).reciprocal()
    weights /= weights.sum(1, keepdim=True)
    offsets = (reference[selected] - missing[:, None, :]).double()
    offsets = offsets / offsets.square().sum((1, 2), keepdim=True).sqrt()
    centroid = (offsets * weights[..., None]).sum(1)
    centered = offsets - offsets.mean(1, keepdim=True)
    # Expand the symmetric 2 x 2 solve for all missing pixels.
    x, y = centered.unbind(-1)
    xx = 1 + x.square().sum(1)
    xy = (x * y).sum(1)
    yy = 1 + y.square().sum(1)
    determinant = xx * yy - xy.square()
    cx, cy = centroid.unbind(-1)
    change = (
        -(x * (yy * cx - xy * cy)[:, None] + y * (xx * cy - xy * cx)[:, None])
        / determinant[:, None]
    )
    limits = torch.where(change < 0, -weights / change, float("inf"))
    step = limits.amin(dim=1, keepdim=True).clamp_max(1)
    updated = (weights + step * change).clamp_min(0)
    updated /= updated.sum(1, keepdim=True)
    residual = depth[anchors].double() - aligned[anchors].double()
    reference_depth = aligned[queries].double()
    original = reference_depth + (weights * residual[selected]).sum(1)
    adjusted = reference_depth + (updated * residual[selected]).sum(1)
    good = torch.isfinite(original) & (original > 0)
    result = torch.where(torch.isfinite(adjusted) & (adjusted > 0), adjusted, original)
    completed = depth.clone()
    completed[queries] = torch.where(good, result, 0).float()
    return completed


@torch.no_grad()
def adapt_sparse(prior, sensor, mask, valid=None):
    """Geometry-weighted target fit on one torch device. Returns (depth, aligned).

    Designed for the 16-point protocol. Pairwise distances take O(queries * anchors)
    memory. Use the CPU KD-tree for dense inputs.
    """
    if prior.ndim != 2 or prior.shape != sensor.shape or mask.shape != prior.shape:
        raise ValueError("Expected registered 2D prior, sensor and mask tensors.")
    if valid is not None and valid.shape != prior.shape:
        raise ValueError("Prior validity must have the same shape as the prior.")
    mask = mask.bool()
    observed = mask & torch.isfinite(sensor) & (sensor > 0)
    if observed.sum().item() > 16:
        raise ValueError("The torch path supports up to 16 target measurements.")
    depth = torch.where(observed, sensor, 0).float()
    usable = mask & torch.isfinite(prior) & (prior > 0)
    if valid is not None:
        usable &= valid.bool()
    aligned = fit_target(depth, torch.where(usable, prior, 0), usable & observed)
    return interpolate(depth, mask, aligned), aligned
