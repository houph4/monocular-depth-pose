<h1 align="center">Spatial Sampling and Surface Geometry in <br>Depth Completion for 6D Object Pose Estimation</h1>

<p align="center">Pihong Hou &nbsp; · &nbsp; Yongfang Zhang &nbsp; · &nbsp; Boxuan Ye &nbsp; · &nbsp; Jiadong Tan<br>
<sub>Xi’an University of Technology &nbsp; · &nbsp; Imperial College London</sub></p>

<p align="center">
  <a href="https://houph4.github.io/monocular-depth-pose/explorer/"><b>Interactive viewer</b></a> &nbsp; · &nbsp;
  <a href="#quick-start"><b>Quick start</b></a> &nbsp; · &nbsp;
  <a href="docs/gallery.md"><b>Pose gallery</b></a> &nbsp; · &nbsp;
  <a href="results/README.md"><b>Data &amp; scores</b></a> &nbsp; · &nbsp;
  <a href="docs/usage.md"><b>API &amp; CUDA</b></a>
</p>

<p align="center">
  <img src="docs/assets/cover.png" width="100%" alt="TUD-L dragon with 16 sensor measurements, completed depth and the estimated WAPR pose.">
</p>

We study how the spatial distribution of depth measurements affects 6D object pose estimation. Our training-free method uses a monocular depth map to recover surface shape between measured points while preserving the original sensor values.

## Interactive companion

[Open the interactive viewer](https://houph4.github.io/monocular-depth-pose/explorer/) to inspect individual pixels, compare pose estimates and explore paired scores across LM-O, TUD-L and YCB-V. The viewer runs in your browser without model weights or a GPU.

To run it offline, clone the repository and open the local viewer.

```bash
git clone https://github.com/houph4/monocular-depth-pose.git
cd monocular-depth-pose
python tools/viewer.py
```

You can also double-click `docs/explorer/index.html`. [Viewer guide](docs/explorer/README.md)

**Pose comparison on TUD-L.** PriorDA (gold) and our adapter (teal) use the same MoGe-3-L prediction and the same 16 measurements. The white dashed line is the ground-truth CAD projection. Numbers below the maps refer to this single target.

[![Alternating WAPR estimates and depth maps on the same TUD-L frame](docs/assets/swipe.gif)](docs/assets/swipe.png)

[Browse 12 examples](docs/gallery.md) with sparse measurements, dispersed samples and contiguous gaps.

## Quick start

Run the adapter and reproduce the numerical comparisons from the repository root with Python 3.10 or 3.11.

```bash
python -m pip install -r requirements.txt
python tools/demo.py
python tools/report.py
```

The demo synthesizes a grooved surface and samples 16 depths. It writes `outputs/input.npz` and `outputs/demo.npz`. The report aggregates archived WAPR scores for **6,168 scheduled targets** across three datasets.

```python
import numpy as np
from src import adapt_depth

with np.load("outputs/input.npz") as data:
    completed, aligned, info = adapt_depth(data["prior"], data["sensor"], data["mask"])
```

[Bring your own observation](docs/usage.md) · [Run the CLI](tools/adapt_depth.py) · [Inspect the tensor implementation](src/torch_adapter.py)

## Surface shape transfer

[![Interpolation, local shape increment and completed depth at pixel 397, 281 on the TUD-L dragon](docs/assets/relief.png)](https://houph4.github.io/monocular-depth-pose/explorer/#surface)

At the highlighted pixel, the measured depths interpolate to **1.0790 m**. The aligned prior puts the surface **216.2 mm closer** than its neighbors suggest. Adding this local shape increment gives **0.8628 m**.

1. [Fit a shared scale and offset](src/diagnostic_depth.py) with robust regression.
2. [Interpolate the sensor measurements](src/local_residual.py) at each missing pixel using eight nearby anchors.
3. Add the difference between the aligned prior at the pixel and its weighted average at those anchors. The offset cancels. Keep all measured depths unchanged.

Gold marks measurements and red marks the query. The two depth maps share a 0.75–1.25 m range. The signed increment ranges from blue (−250 mm) to red (+250 mm).

## Depth error and pose recall

With 16 samples on TUD-L, PriorDA and our adapter use the same fast MoGe-3-L predictions. PriorDA has the lower depth MAE, while our adapter gains **21.50 percentage points** in pose average recall (AR).

| TUD-L | PriorDA MAE ↓ | Adapter MAE ↓ | PriorDA AR ↑ | Adapter AR ↑ |
| :--- | ---: | ---: | ---: | ---: |
| Full list · 600 targets | **57.30 mm** | 65.44 mm | 57.92% | **79.42%** |
| Full coverage · 565 targets | **54.45 mm** | 59.68 mm | 58.04% | **80.21%** |

[![Per-target changes in MAE and AR for the 565 fully covered targets](docs/assets/disagreement.png)](https://houph4.github.io/monocular-depth-pose/explorer/#paired)

Each dot compares our adapter with PriorDA on one target. In the shaded quadrants, the two metrics favor different methods. Both methods predict every held-out reference pixel for all 565 targets. The horizontal axis uses signed log spacing. [Rebuild the observations](tools/explorer_scores.py) · [Download the scores](results/shared_prior.csv.gz)

## Sampling layout

For each target, we keep the same number of measurements in two layouts. We scatter them across the target or retain them on one side of a 75% gap. Both estimates undergo the same pose refinement on retained measurements.

| Change in pose AR after completion (points) | LM-O | TUD-L | YCB-V |
| :--- | ---: | ---: | ---: |
| Dispersed measurements | +0.90 | +0.65 | +0.79 |
| Contiguous gap | −4.77 | −8.01 | +0.66 |

On LM-O and TUD-L, the retained patch alone gives better pose recall in the gap condition. [Compare both outcomes](docs/gallery.md#contiguous-gaps) · [Check the paired intervals](results/README.md#layout-and-pose-refinement)

## Reproduce and inspect

| Task | Code and data |
| :--- | :--- |
| Adapt a single observation | [API](src/adapter.py) · [16-point CUDA path](src/torch_adapter.py) |
| Generate inputs | [Nested budgets](src/diagnostic_depth.py) · [Gap and dispersed masks](src/depth_conditions.py) · [Sampling CLI](tools/sample.py) |
| Compare methods | [Table I](results/table1.csv) · [Protocols](results/README.md) · [Paired bootstrap](tools/report.py) |
| Rebuild the visuals | [Data layers](docs/explorer/README.md) · [Figure renderer](tools/render_readme.py) · [Tests](tests/) |

Run `python -m unittest discover -s tests -v` to check the adapter and score calculations. The tensor test runs when PyTorch is available.

This repository includes depth adaptation, sampling, visualization and reanalysis of stored scores. New pose runs require the [BOP datasets](https://bop.felk.cvut.cz/datasets/), monocular checkpoints, masks, the relevant pose estimator ([WAPR](https://wangyulin-seu.github.io/wapr/index.html) or [FoundationPose](https://github.com/NVlabs/FoundationPose)) and its evaluation pipeline.
