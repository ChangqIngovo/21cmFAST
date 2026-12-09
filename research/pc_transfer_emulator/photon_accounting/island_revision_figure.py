"""Plot matched blind slices from the scored model and its published controls."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch

from . import island_generalization as data
from . import island_revision_pilot as pilot
from .final_teacher_check import _digest
from .island_revision_report import _predict


def plot(work: Path, output: Path, destination: Path, threads: int = 1) -> None:
    """Use the most neutral reference slice for each seed and verify prediction hashes."""
    result = pilot._load(output / "blind.json")
    models = pilot._load(output / "models.json")
    chosen = result["selected"]
    names = ("frozen", "island_weighted", chosen)
    labels = (
        "1,536-direction reference",
        "Frozen emulator",
        "Previous correction",
        "Selected revision",
    )
    colors = ["#f1f3f4", "#e49f2d", "#955684", "#246777"]
    categories = [
        "Ionized or partially neutral in both",
        "Missed strong neutral",
        "Spurious strong neutral",
        "Strong neutral in both",
    ]
    cmap = ListedColormap(colors)
    fig, axes = plt.subplots(len(data.BLIND), 4, figsize=(7.8, 6.6))
    for row, seed in enumerate(data.BLIND):
        _, s, c, p, reserve, ref, _ = data.sample(work, seed, threads)
        strong = ref > 0.9
        k = int(np.argmax(strong.sum(axis=(1, 2))))
        truth = strong[k]
        im = axes[row, 0].imshow(
            ref[k].T,
            origin="lower",
            interpolation="nearest",
            vmin=0,
            vmax=1,
            cmap="viridis",
            extent=(0, 32, 0, 32),
        )
        axes[row, 0].set_ylabel(f"{seed}\nslice {k}", fontsize=9)
        for j, name in enumerate(names, start=1):
            field, _ = _predict(name, models[name], (s, c, p, reserve), pilot._GEOMETRY)
            receipt = next(r for r in result["blind_fields"][name] if r["seed"] == seed)
            if _digest(field) != receipt["field_sha256"]:
                raise ValueError(
                    f"Prediction differs from scored result for {seed}/{name}"
                )
            mask = (field[k] > 0.9).astype(np.uint8)
            axes[row, j].imshow(
                (truth + 2 * mask).T,
                origin="lower",
                interpolation="nearest",
                cmap=cmap,
                vmin=0,
                vmax=3,
                extent=(0, 32, 0, 32),
            )
    for j, title in enumerate(labels):
        axes[0, j].set_title(title, fontsize=9)
    for ax in axes.ravel():
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_visible(False)
    fig.subplots_adjust(
        left=0.11, right=0.98, bottom=0.16, top=0.93, wspace=0.06, hspace=0.11
    )
    bar = fig.colorbar(
        im, cax=fig.add_axes((0.12, 0.112, 0.17, 0.012)), orientation="horizontal"
    )
    bar.set_ticks([0, 0.5, 1])
    bar.ax.tick_params(labelsize=8, pad=1)
    bar.set_label(r"Reference $x_{\rm HI}$", fontsize=8)
    fig.legend(
        [Patch(facecolor=color) for color in colors],
        categories,
        ncols=2,
        loc="lower right",
        bbox_to_anchor=(0.985, 0.045),
        frameon=False,
        fontsize=8,
    )
    fig.savefig(destination, dpi=160, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--figure", type=Path, required=True)
    parser.add_argument(
        "--threads", type=int, default=1, help="Match the thread count of the blind run"
    )
    args = parser.parse_args()
    plot(args.work, args.output, args.figure, args.threads)
