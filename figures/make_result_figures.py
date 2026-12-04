"""Redraw the paper's scaling and failure-case figures with text readable at print size.

Usage:
    uv run python -m figures.make_result_figures

Reads ``outputs/main/table_scaling_runs.csv`` and the panels of
``outputs/main/figures/fig11c_error_persistent.png``. No model is run.

AI-generated with Claude for a one-off figure update. The authors checked its output.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
MAIN = ROOT / "outputs" / "main"
OUT = ROOT / "printout" / "figures"
TEXT_WIDTH = 6.875  # inches, CVPR text width, so font sizes below are printed sizes
COLUMN_WIDTH = 3.25

METRICS: list[tuple[str, str]] = [
    ("accuracy", "Accuracy ↑"),
    ("macro_f1", "Macro-F1 ↑"),
    ("log_loss", "Log-loss ↓"),
    ("driver_probe_acc", "ID probe ↓"),
]
COLORS: dict[str, str] = {"A": "#8c8c8c", "C": "#9467bd", "D": "#55a868", "F": "#2a9d8f"}

# Panel geometry of the 3459 x 1715 notebook export. Only the three distinct failure types are
# kept, since the other columns repeat a kept one or show a lone gesture.
COL_X: tuple[int, ...] = (765, 1307, 2931)
ROW_Y: tuple[int, ...] = (128, 658)  # the true-class row is omitted, see draw_failures
PANEL = 507
CASES: tuple[str, ...] = ("p081 (98%)\nc2 → c7", "p056 (98%)\nc8 → c7", "p056 (97%)\nc3 → c0")
ROWS: tuple[str, ...] = ("Frame and\nkeypoints", "Grad-CAM\n(predicted)")


def draw_scaling(runs: pd.DataFrame) -> None:
    """Draw the four-panel driver-scaling figure.

    Args:
        runs: One row per scaling run, with the configuration, driver count and metrics.
    """
    fig, axes = plt.subplots(1, len(METRICS), figsize=(TEXT_WIDTH, 2.0))
    for ax, (metric, title) in zip(axes, METRICS, strict=True):
        for config, group in runs.groupby("config", sort=False):
            rung = str(config)[0]
            pretrained = str(config).endswith("(ImageNet)")
            stats = group.groupby("n_drivers")[metric].agg(["mean", "std"])
            spread = stats["std"].fillna(0)
            ax.plot(
                stats.index,
                stats["mean"],
                marker="o",
                ms=2.5,
                lw=1.1,
                ls="--" if pretrained else "-",
                color=COLORS[rung],
                label=f"{rung}-{'I' if pretrained else 'S'}",
            )
            ax.fill_between(
                stats.index,
                stats["mean"] - spread,
                stats["mean"] + spread,
                color=COLORS[rung],
                alpha=0.13,
                lw=0,
            )
        ax.set_xticks(sorted(runs["n_drivers"].unique()))
        ax.tick_params(labelsize=8, pad=1.5, length=2)
        ax.set_title(title, fontsize=9, pad=3)
    fig.supxlabel("Number of training drivers", fontsize=9, y=0.02)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        ncol=len(labels),
        frameon=False,
        fontsize=8.5,
        columnspacing=1.1,
        handlelength=1.8,
    )
    fig.subplots_adjust(left=0.04, right=0.995, top=0.78, bottom=0.2, wspace=0.25)
    fig.savefig(OUT / "fig14_scaling_paper.pdf")
    plt.close(fig)


def draw_failures(sheet: np.ndarray) -> None:
    """Lay three of the notebook's failure cases out as a single-column figure.

    The true-class maps are left out. Each map is rescaled to its own maximum, which makes their
    near-empty activations look as strong as the predicted class's.

    Args:
        sheet: Exported figure, [1715, 3459, channels].
    """
    fig, axes = plt.subplots(len(ROWS), len(CASES), figsize=(COLUMN_WIDTH, 2.25))
    for r, y in enumerate(ROW_Y):
        for c, x in enumerate(COL_X):
            ax = axes[r, c]
            ax.imshow(sheet[y : y + PANEL, x : x + PANEL], interpolation="none")
            ax.set_xticks([])
            ax.set_yticks([])
            ax.spines[:].set_visible(False)
        axes[r, 0].set_ylabel(ROWS[r], fontsize=8)
    for c, label in enumerate(CASES):
        axes[0, c].set_title(label, fontsize=8, pad=2)
    fig.subplots_adjust(left=0.105, right=1, top=0.87, bottom=0, wspace=0.03, hspace=0.03)
    fig.savefig(OUT / "fig11c_error_persistent_paper.pdf", dpi=300)
    plt.close(fig)


def main() -> None:
    """Write both figures to the paper's figure folder."""
    draw_scaling(pd.read_csv(MAIN / "table_scaling_runs.csv"))
    draw_failures(plt.imread(MAIN / "figures" / "fig11c_error_persistent.png"))


if __name__ == "__main__":
    main()
