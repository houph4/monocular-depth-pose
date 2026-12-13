# Spatial Sampling and Surface Geometry in Depth Completion for 6D Object Pose Estimation

Pihong Hou, Yongfang Zhang, Boxuan Ye, and Jiadong Tan

This repository contains the training-free depth adapter from our paper. It takes a monocular depth prediction, partial sensor depth, and an object mask as input. It aligns the prediction to the sensor measurements and interpolates the residuals inside the mask. The completed depth map preserves the measured values and can be passed to a frozen RGB-D pose estimator.

## When does completion help?

We compared scattered measurements with a continuous patch of measured depth while holding the sample count fixed for each object. On LM-O and TUD-L, completion improved pose recall for scattered samples. When the measurements formed a continuous patch, using that patch alone gave higher recall. On YCB-V, completion gave a small gain in both layouts.

In a separate experiment with 16 measurements per object, adding local surface shape from a monocular prior to spatial interpolation improved pose average recall by 9.45 to 10.23 percentage points across LM-O, TUD-L, and YCB-V.

## Install

```sh
python -m pip install -r requirements.txt
```

## Adapt one observation

Create an input `.npz` with the following arrays on the same image grid.

| Array | Contents |
| --- | --- |
| `prior` | Monocular prediction, in camera-axis meters for metric priors |
| `sensor` | Available camera-axis measurements in meters, with zero at missing pixels |
| `mask` | Boolean target mask |
| `valid` | Optional Boolean validity mask for the prior |

```sh
python tools/adapt_depth.py input.npz output.npz --support target
```

The output contains `completed` and `aligned_prior` arrays in meters. The default target fit uses robust affine calibration and the scale-only fallback for degenerate fits. With fewer than eight valid anchors, the completion keeps the available measurements. The target protocol sets depth outside the target mask to zero.

Use `--support scene` to fit on all available scene measurements. This protocol requires at least 32 valid anchors for calibration and retains sensor depth outside the target. For a relative inverse-depth prior, use `--support scene --representation relative_inverse_depth`. In both protocols, local residual completion uses the eight nearest valid target anchors. Geometry-adjusted weights are used by default. Add `--weights fixed` to reproduce the fixed inverse-squared-distance weighting ablation.

The fitting implementations are in `src/depth_alignment.py` and `src/diagnostic_depth.py`. The `complete_target` function in `src/local_residual.py` supports geometry-adjusted weights through `balance_geometry=True` and provides the spatial-interpolation baseline when called without a prior.

## Run the synthetic checks

```sh
python tools/check_depth_alignment.py
python tools/check_local_residual.py
```

The evaluation datasets are LM-O, TUD-L, and YCB-V from the [BOP benchmark](https://bop.felk.cvut.cz/datasets/).
