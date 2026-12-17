[Home](../README.md) · [Score files](../results/README.md) · [Gallery](gallery.md)

# Use your own depth maps

Run commands from the repository root. Install `requirements.txt`, then use `python tools/demo.py` to create a small input if you do not have a monocular prediction yet.

## Input contract

Every array has shape `(H, W)`. Register the depth maps to the same RGB grid before calling the adapter. Convert measurements from millimeters to meters and use **optical-axis depth** (z), not Euclidean ray length.

| NPZ key | Meaning |
| --- | --- |
| `prior` | Monocular depth in meters, or relative inverse depth with scene support |
| `sensor` | Registered metric depth. Zero, negative and nonfinite values are missing. |
| `mask` | Boolean object region. Use one target at a time. |
| `valid` | Optional Boolean mask for the prior. A rejected prior pixel can still carry a sensor measurement. |

## Python

```python
import numpy as np
from src import adapt_depth

with np.load("outputs/input.npz", allow_pickle=False) as f:
    completed, aligned, info = adapt_depth(**dict(f))

print(info["fit"])
print(info["completion"])
```

`completed` and `aligned` are float32 arrays in meters. Supply `completed` to the pose estimator alongside the original RGB image, intrinsics, mask and CAD model. Convert units at the estimator boundary if needed. A zero remains where the adapter has no valid estimate.

## CLI

```bash
python tools/adapt_depth.py outputs/input.npz outputs/geometry.npz
python tools/adapt_depth.py outputs/input.npz outputs/fixed.npz --weights fixed
python tools/adapt_depth.py outputs/input.npz outputs/k4.npz --neighbours 4
python tools/adapt_depth.py outputs/input.npz outputs/lambda.npz --regularization 0.1
```

The output keys are `completed` and `aligned_prior`. Use separate paths for inputs and outputs.

| Setting | Default target fit | `--support scene` |
| --- | --- | --- |
| Calibration pairs | Target only, at least 8 | Whole scene, at least 32 |
| Prior | Metric | Metric or relative inverse depth |
| Constant prior or nonpositive slope | Median scale fallback | Reject the fit |
| Outside the target | Zero | Retain sensor measurements |

Both fits draw at most 5,000 valid pairs. With a relative prior, add `--representation relative_inverse_depth` to `--support scene`. Calibration then takes place in inverse meters. The adapter converts the aligned result back to meters before interpolating residuals.

[Local completion](../src/local_residual.py) needs eight valid target anchors even if you change the neighborhood size. It searches in image coordinates, initializes weights by inverse squared distance and applies a centroid adjustment with a default penalty of one. When the support is insufficient it keeps the observed depths. The fixed variant skips the adjustment. For pure spatial interpolation, call `complete_target(sensor, mask)` without a prior on the same sanitized sensor map.

## CUDA

Install a CUDA-enabled PyTorch build for your hardware. The [tensor implementation](../src/torch_adapter.py) is specialized for **up to 16 measured target pixels**, a metric prior, eight neighbors and geometry weighting. The CPU path uses a KD-tree and also handles larger budgets and scene fits.

```bash
python tools/adapt_depth.py outputs/input.npz outputs/gpu.npz --cuda
```

For GPU-resident inputs, import the function with `from src.torch_adapter import adapt_sparse`, then `completed, aligned = adapt_sparse(prior, sensor, mask)` with tensors on the same device. Both implementations preserve valid target measurements. Equidistant anchors at the eighth-neighbor cutoff can give different neighbor sets in KD-tree and top-k search.

## Recreate sampling layouts

Start from a registered observation with keys `reference` (the original sensor depth in meters), `prior`, `mask` and optionally `valid`. Keep the original background for layout experiments. To try the commands with the synthetic example first, create the file below.

```python
import numpy as np

with np.load("outputs/input.npz") as x, np.load("outputs/demo.npz") as y:
    np.savez("outputs/source.npz", reference=y["reference"], prior=x["prior"], mask=x["mask"])
```

```bash
python tools/sample.py outputs/source.npz --target demo_000001_000001_000001
python tools/adapt_depth.py outputs/samples/n16.npz outputs/budget.npz
python tools/adapt_depth.py outputs/samples/gap75.npz outputs/gap.npz --support scene --seed 3818971941
python tools/adapt_depth.py outputs/samples/matched25.npz outputs/dispersed.npz --support scene --seed 3244072745
```

For real observations use `dataset_scene_image_object` keys and the seeds printed by the sampler. Choose a different output directory for each target and draw. The budget files contain nested samples. The two layout files retain the same target count and identical background measurements. They use 1 mm Gaussian noise. See [evaluation protocols](../results/README.md).

## Checks

```bash
python tools/check_depth_alignment.py
python tools/check_local_residual.py
python -m unittest discover -s tests -v
```

The tests cover anchor preservation, prior validity, low support, offset cancellation, centroid adjustment, matched layouts and stored scores. The tensor test uses eight anchors to avoid tie ambiguity and also runs on CUDA if available.
