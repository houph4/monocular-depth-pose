"""Render the two README plots from the demo and per-target scores."""

import argparse
from pathlib import Path
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools.demo import run
from tools.report import experiments, paired_intervals
from src.diagnostic_depth import depth_metrics

INK = "#192E40"
TEAL = "#00796F"
RED = "#C44A2D"
CLOUD = "#F2F6F6"
NAMES = {"lmo": "LM-O", "tudl": "TUD-L", "ycbv": "YCB-V"}
plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 11,
        "text.color": INK,
        "axes.labelcolor": INK,
        "ytick.color": INK,
        "xtick.color": INK,
        "axes.titleweight": "bold",
        "axes.titlecolor": INK,
    }
)


def surface(out):
    run(out)
    cmap = plt.get_cmap("viridis").copy()
    cmap.set_bad("#f2f3f4")
    with np.load(out / "input.npz") as inputs, np.load(out / "demo.npz") as example:
        mask, sensor = inputs["mask"], inputs["sensor"]
        ref = example["reference"]
        fig = plt.figure(figsize=(12, 3.58), facecolor="#f2f3f4")
        for i, (title, z) in enumerate(
            zip(
                ["16 samples", "Spatial only", "With shape", "Synthetic reference"],
                [sensor, example["spatial"], example["completed"], ref],
            )
        ):
            ax = fig.add_axes([0.014 + i * 0.246, 0.20, 0.234, 0.665])
            ax.set_axis_off()
            ax.set_title(title, fontsize=14, pad=6)
            im = ax.imshow(np.ma.masked_where(~mask, z), cmap=cmap, vmin=0.83, vmax=1.10)
            if i == 0:
                ax.contour(mask.astype(float), levels=[0.5], colors=["#2D4E68"], linewidths=1)
                y, x = np.nonzero(sensor)
                ax.scatter(
                    x,
                    y,
                    c=sensor[y, x],
                    s=65,
                    zorder=4,
                    edgecolors="white",
                    linewidths=1.3,
                    vmin=0.83,
                    vmax=1.10,
                    cmap=cmap,
                )
                label = "Measured pixels"
            elif i == 3:
                label = "Known surface"
            else:
                err = depth_metrics(z, ref, mask, sensor > 0)["mae_mm"]
                label = f"MAE  {err:.2f} mm"
            ax.text(
                0.5,
                -0.045,
                label,
                transform=ax.transAxes,
                ha="center",
                fontsize=12,
                color=TEAL if i == 2 else INK,
                weight="bold" if i == 2 else "normal",
            )
        bar = fig.colorbar(
            im,
            cax=fig.add_axes([0.383, 0.057, 0.256, 0.022]),
            orientation="horizontal",
            ticks=[0.83, 1.10],
        )
        bar.outline.set_visible(False)
        bar.ax.tick_params(labelsize=10, length=0, pad=2)
        fig.text(0.365, 0.059, "Axial depth (m)", ha="right", fontsize=10)
        fig.savefig(out / "demo.png", dpi=150)
        plt.close(fig)


def layout(out):
    fig = plt.figure(figsize=(12, 3.85))
    ax = fig.add_axes([0.145, 0.20, 0.805, 0.61])
    ax.set_xlim(-11.5, 3)
    ax.set_ylim(-0.5, 2.5)
    ax.set_yticks([2, 1, 0], list(NAMES.values()), weight="bold", fontsize=13)
    ax.set_xticks([-10, -8, -6, -4, -2, 0, 2])
    ax.tick_params(length=0, pad=8)
    ax.set_xlabel("Change in pose AR vs. measured depth alone (percentage points)", labelpad=9)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.grid(axis="x", color="#DAE1E4", lw=0.9, ls="--")
    ax.axvline(0, color=INK, lw=1.2)
    ax.axhspan(0.5, 1.5, color=CLOUD, zorder=-5)
    for j, (ds, targets, _, _, _, gains) in enumerate(experiments()):
        lo, hi = paired_intervals(targets, gains[:, 2:4])
        for i, (color, marker) in enumerate([(TEAL, "o"), (RED, "D")]):
            y = 2 - j + 0.195 - i * 0.39
            mean = gains[:, i + 2].mean()
            ax.plot([lo[i], hi[i]], [y, y], color=color, lw=2.3, solid_capstyle="round")
            ax.scatter(
                mean,
                y,
                color=color,
                s=93,
                marker=marker,
                zorder=4,
                linewidths=1.3,
                edgecolors="white",
            )
            right = mean > 0
            ax.text(
                hi[i] + 0.18 if right else lo[i] - 0.18,
                y,
                f"{mean:+.2f}",
                va="center",
                ha="left" if right else "right",
                weight="bold",
                color=color,
                bbox=dict(facecolor=CLOUD if j == 1 else "white", edgecolor="none", pad=0.5),
                fontsize=12,
            )
    fig.text(0.055, 0.904, "Same sample count, different layout", fontsize=16, weight="bold")
    for x, c, m, s in [(0.543, TEAL, "o", "Dispersed"), (0.682, RED, "D", "75% gap")]:
        ax.scatter([x], [0.915], transform=fig.transFigure, s=69, marker=m, color=c, clip_on=False)
        fig.text(x + 0.015, 0.904, s, fontsize=11, weight="bold", color=c)
    fig.text(0.811, 0.904, "Bars: 95% CI", color="#51616E", fontsize=11)
    fig.savefig(out / "layout.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("outputs"))
    args = parser.parse_args()
    surface(args.output)
    layout(args.output)
