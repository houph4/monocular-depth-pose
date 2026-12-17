[Home](../README.md) · [Run the adapter](../docs/usage.md) · [Gallery](../docs/gallery.md)

# Recompute the paper comparisons

Run `python tools/report.py` from the repository root. It reads the two compressed CSV files in this directory and aggregates stored scores. No GPU, checkpoint or BOP download is needed. It does not rerun the pose networks.

| File | Contents | Paper |
| --- | --- | --- |
| [table1.csv](table1.csv) | 48 rows of printed AR, MAE and RMSE for eight method/prior combinations across two layouts and three datasets | Table I |
| [shared_prior.csv.gz](shared_prior.csv.gz) | 24,672 rows of per-target results for PriorDA and our adapter with the same fast MoGe-3-L predictions | Table I, shared prior and full-coverage check |
| [wapr.csv.gz](wapr.csv.gz) | 67,848 paired records from three budgets × three draws and two matched layouts | Tables II, IV (main block) and VI |

The two score files use different prior settings. Keep them separate when comparing methods. The aggregate CSV is a transcription of the printed metrics. The analysis script reads the per-target files at full precision.

## Targets and metrics

| BOP test list | Scheduled targets |
| --- | ---: |
| LM-O | 1,445 |
| TUD-L | 600 |
| YCB-V | 4,123 |
| **Total** | **6,168** |

A `target` key encodes dataset, scene, image and object. AR in the compressed files is a fraction between 0 and 1, averaged over VSD, MSSD and MSPD recall. Reports show AR in percent and paired differences in percentage points. Missing masks, insufficient depth support and invalid poses receive zero recall. A blank depth metric is missing and does not count as zero error.

### Fast prior comparison

For `shared_prior.csv.gz`, `target16` uses one fixed draw. `matched25` denotes the dispersed layout. We use MoGe-3-L in FP16 at level 5 with one refinement step. Both methods retain the sensor measurements. `evaluated` indicates whether an inference record exists. Of the 6,168 scheduled targets, 5,991 have records for each method and condition. Missing rows are represented explicitly with zero AR and no depth scores.

Depth errors use held-out pixels inside the predicted target mask with valid sensor and predicted depths. The full-coverage comparison requires both methods to predict every reference pixel on the same target, with a nonempty reference set.

```python
import csv
import gzip

with gzip.open("results/shared_prior.csv.gz", "rt") as f:
    rows = [r for r in csv.DictReader(f)
            if r["target"].startswith("tudl_") and r["condition"] == "target16"]
for method in ("priorda", "adapter"):
    scores = [float(r["ar"]) for r in rows if r["method"] == method]
    print(method, len(scores), round(100 * sum(scores) / len(scores), 2))
```

Expected output for the full list is `priorda 600 57.92` and `adapter 600 79.42`.

### Shape and weighting

`wapr.csv.gz` uses the original MoGe-3-L prior. Each row gives AR for `measured`, `spatial`, `fixed` and `geometry` on the same target and draw. The remaining fields give held-out MAE in millimeters for the three completion methods and mean anchor-centroid offsets in pixels before and after adjustment.

Conditions `n16_r0` through `n256_r2` use budgets of 16, 64 and 256, with three draws per budget. We zero the background and use native pose inference. For each draw we sample a nested sequence of valid target depths. At 16 points we compute **shape** as fixed residual minus spatial interpolation, and **weighting** as adjusted minus fixed residual.

| Dataset | Shape ΔAR [95% CI] | Weighting ΔAR [95% CI] |
| --- | ---: | ---: |
| LM-O | +10.17 [9.21, 11.17] | −0.10 [−0.40, 0.19] |
| TUD-L | +9.45 [7.76, 11.16] | +0.71 [0.21, 1.23] |
| YCB-V | +10.23 [9.63, 10.83] | −0.05 [−0.19, 0.09] |

### Layout and pose refinement

`gap75` removes a randomly oriented half-plane covering 75% of the target mask. `matched25` scatters the same number of retained samples across the target. Background measurements are identical in each pair. Both include 1 mm Gaussian noise and common pose refinement on retained depth. Table IV requires at least 50 valid target pixels in the depth map **after** any completion. The additional BIM and PriorDA coarse controls are a separate experiment.

| Change in AR (points) [95% CI] | Dispersed | 75% gap |
| --- | ---: | ---: |
| LM-O | +0.90 [0.37, 1.45] | −4.77 [−5.96, −3.64] |
| TUD-L | +0.65 [0.09, 1.22] | −8.01 [−10.05, −5.92] |
| YCB-V | +0.79 [0.42, 1.15] | +0.66 [0.00, 1.35] |

[See example poses on both sides of the comparison](../docs/gallery.md#contiguous-gaps).

### Aggregation

We average draws within each target, then weight targets equally. The paired bootstrap resamples images 4,000 times with seed `6502`. All targets, methods and layouts from one image stay together. The reported interval spans the 2.5th and 97.5th percentiles. Differences are computed before rounding. See [report.py](../tools/report.py) and [regression tests](../tests/test_results.py).

## Regenerate the plots

```bash
python -m pip install matplotlib
python tools/plot_results.py
```

This writes `outputs/demo.png` from the synthetic surface and `outputs/layout.png` from the archive. The [viewer guide](../docs/explorer/README.md) explains how to render the README figures and animations directly from the example data.
