[Home](../README.md) · [Run the adapter](usage.md) · [Results](../results/README.md)

# Pose comparisons

The panels below use the same data layers as the [interactive companion](explorer/README.md). Gold dots mark measured samples. White dashed contours show ground truth. Colored outlines and coordinate axes show WAPR estimates. AR labels belong to the individual targets.

## Pose recall with 16 measurements

WAPR average recall (%) over the full test lists. The same 16 sensor pixels are supplied to each method for a target. Each method uses a single fixed draw.

| Depth input | Prior | LM-O ↑ | TUD-L ↑ | YCB-V ↑ |
| :--- | :--- | ---: | ---: | ---: |
| Measured only | — | 42.62 | 29.87 | 26.10 |
| PriorDA | DA2-L | 48.03 | 55.46 | 73.53 |
| PriorDA | MoGe-3-L | 49.04 | 57.92 | 73.36 |
| PromptDA + NN | DA2-L | 35.83 | 33.44 | 46.65 |
| Any2Full-L | DA2-L | 53.16 | 65.38 | 66.01 |
| LDCM | MoGe-2-S | 36.01 | 59.81 | 65.08 |
| Our adapter | Depth Pro 2-L | 57.83 | 77.29 | 79.14 |
| **Our adapter** | **MoGe-3-L** | **60.29** | **79.42** | **79.58** |

In the paper's RTX 5090 timing experiment, MoGe-3-L inference took 49.83 ms and adaptation took 4.35 ms. With Depth Pro 2-L the corresponding times were 15.04 ms and 4.09 ms. These measurements exclude pose inference.

## Sparse samples

PriorDA and our adapter use the same fast MoGe-3-L prediction. Read each row from left to right. The scene, mask, measurements and CAD model stay fixed across methods.

![Three pose comparisons with sixteen anchors](assets/target16.png)

## Dispersed measurements

Each target uses the same number of samples as its own 75% gap control. These examples show different objects from the 16-point rows.

![Dispersed samples and three pose estimates](assets/matched25.png)

[Table I in CSV format](../results/table1.csv) · [Full evaluation protocol](../results/README.md)

## Contiguous gaps

The sensor retains a patch on one side of the object. Both estimates use the same refinement on retained measurements. The heatmaps show absolute depth error on held-out pixels, from black at zero to pale yellow at 50 mm and above. Light gray marks unscored pixels.

![Completion helps on these three targets](assets/gain.png)

![Measured depth alone gives better recall on these three targets](assets/loss.png)

The two groups illustrate different outcomes. For the full lists, see the [paired differences and confidence intervals](../results/README.md#layout-and-pose-refinement).

These examples use [BOP](https://bop.felk.cvut.cz/datasets/) benchmarks and frozen [WAPR](https://wangyulin-seu.github.io/wapr/index.html) inference. Obtain the underlying RGB-D images and CAD models from the dataset providers.
