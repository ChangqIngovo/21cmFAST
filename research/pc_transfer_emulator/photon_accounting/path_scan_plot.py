"""Plot matched rising/falling responses and neutral structure across transport lengths."""

import argparse
import csv
import itertools
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.colors import ListedColormap
from matplotlib.figure import Figure
from matplotlib.lines import Line2D

SLOPES = (("rising", "-"), ("falling", "--"))
COLORS = ("#236489", "#B44E28", "#357D55")


def _rows(work: Path, filename: str) -> list[dict]:
    with (work / filename).open(newline="") as stream:
        return list(csv.DictReader(stream))


def _curves(
    pdf: PdfPages,
    response: dict,
    counts: dict,
    overlap: dict,
    epochs: list[float],
    seeds: list[int],
    periods: list[int],
) -> None:
    fig = Figure(figsize=(4.1 * len(epochs), 8.1))
    axes = fig.subplots(3, len(epochs), sharex=True, sharey="row", squeeze=False)
    for j, z in enumerate(epochs):
        axes[0, j].set_title(f"$z = {z:g}$")
        axes[0, j].axhline(0, lw=0.8, color="0.5")
        for color, seed in zip(COLORS, seeds, strict=True):
            paired = [response[seed, z, p] for p in periods]
            axes[0, j].plot(periods, paired, "o-", color=color, ms=3.8)
            for slope, ls in SLOPES:
                sizes = [
                    int(counts[seed, z, slope, p]["strong_neutral_cells"]) / 1e3
                    for p in periods
                ]
                axes[1, j].plot(periods, sizes, ls, marker="o", color=color, ms=3.8)
                iou = [
                    overlap[seed, z, slope, a, b]
                    for a, b in itertools.pairwise(periods)
                ]
                axes[2, j].plot(periods[1:], iou, ls, marker="o", color=color, ms=3.8)
        axes[2, j].set_xlabel(r"Transport cube side / $L_{\rm box}$")
        axes[2, j].set_xticks(periods)
    axes[0, 0].set_ylabel("Rising minus falling\nneutral fraction (volume, pp)")
    axes[1, 0].set_ylabel("Strongly neutral cells\n(thousands)")
    axes[1, 0].set_ylim(bottom=0)
    axes[2, 0].set_ylabel("Neutral-core IoU\nwith previous length")
    axes[2, 0].set_ylim(-0.04, 1.04)
    seed_keys = [
        Line2D([], [], color=c, marker="o", label=f"Seed {s}")
        for c, s in zip(COLORS, seeds, strict=True)
    ]
    slope_keys = [
        Line2D([], [], color="0.25", ls=ls, label=s.capitalize()) for s, ls in SLOPES
    ]
    fig.legend(
        handles=seed_keys + slope_keys, loc="upper center", ncol=5, frameon=False
    )
    fig.text(
        0.5,
        0.018,
        r"Neutral cores have $x_{\rm HI}>0.9$. Overlap is intersection over union (IoU), undefined for two empty masks.",
        ha="center",
        fontsize=9,
    )
    fig.tight_layout(rect=(0.0, 0.045, 1.0, 0.945))
    pdf.savefig(fig)


def _central_mask(row: dict) -> np.ndarray:
    with np.load(Path(row["folder"]) / "core.npz", allow_pickle=False) as data:
        bits = np.unpackbits(data["core"])
    side = round(len(bits) ** (1 / 3))
    if side**3 != len(bits):
        raise ValueError(f"Expected a cubic, byte-aligned core mask in {row['folder']}")
    return bits.reshape(side, side, side)[side // 2].T


def _slice_page(
    pdf: PdfPages, counts: dict, seed: int, z: float, periods: list[int]
) -> None:
    fig = Figure(figsize=(1.85 * len(periods) + 1, 4.7))
    axes = fig.subplots(2, len(periods), squeeze=False, sharex=True, sharey=True)
    cmap = ListedColormap(["#F3F1EA", "#185771"])
    for i, (slope, _) in enumerate(SLOPES):
        for j, p in enumerate(periods):
            ax = axes[i, j]
            mask = _central_mask(counts[seed, z, slope, p])
            ax.imshow(
                mask,
                origin="lower",
                interpolation="nearest",
                cmap=cmap,
                vmin=0,
                vmax=1,
                extent=(0, 256, 0, 256),
            )
            ax.set_xticks([])
            ax.set_yticks([])
            if i == 0:
                ax.set_title(rf"${p} L_{{\rm box}}$")
            if j == 0:
                ax.set_ylabel(slope.capitalize())
    fig.suptitle(
        rf"Neutral cores ($x_{{\rm HI}}>0.9$)  $\cdot$  seed {seed}  $\cdot$  $z={z:g}$"
    )
    fig.text(
        0.5,
        0.025,
        "Blue marks strongly neutral cells. Each panel shows the same central grid plane, 256 cMpc on a side.",
        fontsize=9,
        ha="center",
    )
    fig.tight_layout(rect=(0.015, 0.055, 0.995, 0.92), w_pad=0.2, h_pad=0.4)
    pdf.savefig(fig, dpi=155)


def _plot(work: Path, output: Path, slices: bool) -> None:
    response = {
        (int(r["seed"]), float(r["redshift"]), int(r["periods"])): float(
            r["rising_minus_falling_volume_pp"]
        )
        for r in _rows(work, "slope_response.csv")
    }
    if not response:
        raise ValueError("The scan has no paired slope responses.")
    counts = {
        (int(r["seed"]), float(r["redshift"]), r["slope"], int(r["periods"])): r
        for r in _rows(work, "neutral_structure.csv")
    }
    overlap = {
        (
            int(r["seed"]),
            float(r["redshift"]),
            r["slope"],
            int(r["from_periods"]),
            int(r["to_periods"]),
        ): float(r["core_iou"]) if r["core_iou"] else np.nan
        for r in _rows(work, "path_comparisons.csv")
    }
    seeds, epochs, periods = (sorted(set(col)) for col in zip(*response, strict=True))
    output.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=output.parent, delete=False) as temporary:
        path = Path(temporary.name)
    try:
        with PdfPages(path) as pdf:
            _curves(pdf, response, counts, overlap, epochs, seeds, periods)
            if slices:
                for seed in seeds:
                    for z in epochs:
                        _slice_page(pdf, counts, seed, z, periods)
        path.replace(output)
    finally:
        path.unlink(missing_ok=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "work",
        type=Path,
        help="Completed scan directory containing the three CSV reports.",
    )
    parser.add_argument(
        "--output", type=Path, help="PDF destination (default: WORK/path_scan.pdf)."
    )
    parser.add_argument(
        "--slices",
        action="store_true",
        help="Include central planes from the original core.npz files.",
    )
    args = parser.parse_args()
    _plot(args.work, args.output or args.work / "path_scan.pdf", args.slices)
