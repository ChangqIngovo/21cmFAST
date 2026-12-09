"""Plot matched, signed blind and confirmation results from the neutral-island pilot."""

import argparse
from itertools import takewhile
from pathlib import Path

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.ticker import ScalarFormatter

from . import island_multifidelity_data as data
from .island_v3_pilot import BASELINE, _read
from .island_v3_study import GRID_TARGET, POWER_TOL

COLORS = ("#545a63", "#0077a5", "#af6100")
MARKERS = ("s", "o", "D")


def _cohorts(directory):
    pairs = []
    lock = None
    for cohort, seeds in (("blind", data.BLIND), ("confirm", data.CONFIRM)):
        result = _read(directory / (cohort + ".json"))
        who = result["selected"], result["coefficients_sha256"]
        if (lock is not None and who != lock) or result["cohort"] != cohort:
            raise ValueError("The two cohorts must use identical locked coefficients")
        lock = who
        if set(result["seeds"]) != set(seeds) or len(result["seeds"]) != len(seeds):
            raise ValueError(f"Missing or duplicated {cohort} realizations")
        rows = result["rows"]
        models = [rows[name] for name in (BASELINE, who[0])]
        indexed = []
        for fields in models:
            by_seed = {r["seed"]: r for r in fields}
            if len(fields) != len(seeds) or set(by_seed) != set(seeds):
                raise ValueError(f"Unpaired model comparison in {cohort}")
            indexed.append(by_seed)
        for seed in seeds:
            old, new = (by_seed[seed] for by_seed in indexed)
            for key in (
                "fine_sha256",
                "source_sha256",
                "redshift",
                "box_len",
                "reference_unabsorbed_per_H",
            ):
                if old[key] != new[key]:
                    raise ValueError(f"Mismatched reference or source at seed {seed}")
            if not all(
                np.isfinite(v["seconds"]) and v["seconds"] > 0 for v in (old, new)
            ):
                raise ValueError(f"Invalid measured runtime at seed {seed}")
            pairs.append((old, new))
    return lock[0], pairs


def _power(row, key, bin_key):
    values = [b[bin_key] for b in row["power"]["bins"]]
    valid = [abs(x) for x in values if x is not None]
    top = row["power"][key]
    if (top is None) != (not valid) or (
        valid and not np.isclose(max(valid), top, atol=1e-14, rtol=1e-12)
    ):
        raise ValueError("Shell table disagrees with its reported maximum")
    failed_undefined = any(
        b[bin_key] is None and not b["pass"] for b in row["power"]["bins"]
    )
    return (
        (100 * top if top is not None else np.nan),
        0 < len(valid) < len(values),
        failed_undefined,
    )


def _paired(ax, vals, partial=None):
    vals = np.asarray(vals, dtype=float)
    if np.isinf(vals).any() or np.any(vals < 0):
        raise ValueError("Invalid verification metric")
    offsets = (-0.13, 0.13) if vals.shape[1] == 2 else (-0.2, 0, 0.2)
    for i, row in enumerate(vals):
        finite = np.isfinite(row)
        xpos = i + np.asarray(offsets)
        ax.plot(xpos[finite], row[finite], color="#bbc1c5", linewidth=0.9, zorder=1)
        for j, val in enumerate(row):
            if np.isnan(val):
                ax.plot(
                    xpos[j],
                    -0.025,
                    marker="x",
                    ms=4,
                    color=COLORS[j],
                    clip_on=False,
                    transform=ax.get_xaxis_transform(),
                )
            else:
                ax.plot(
                    xpos[j],
                    val,
                    ls="none",
                    marker=MARKERS[j],
                    ms=5.6,
                    color=COLORS[j],
                    markeredgewidth=0.9,
                    markerfacecolor="white"
                    if partial is not None and partial[i][j]
                    else COLORS[j],
                )


def render(directory, destination):
    """Render the two complete cohorts as PDF or PNG from their signed score receipts."""
    if destination.suffix.lower() not in (".pdf", ".png"):
        raise ValueError("Output must end in .pdf or .png")
    name, pairs = _cohorts(directory)
    geom = {(r["redshift"], r["box_len"]) for pair in pairs for r in pair}
    if len(geom) != 1:
        raise ValueError("Cohort geometries differ")
    z, box = geom.pop()
    seeds = [str(pair[0]["seed"]) for pair in pairs]
    prefix = "".join(
        col[0]
        for col in takewhile(lambda col: len(set(col)) == 1, zip(*seeds, strict=True))
    )
    fig = Figure(figsize=(8.4, 8.0), facecolor="white")
    FigureCanvasAgg(fig)
    axes = fig.subplots(3, 2).ravel()
    fig.subplots_adjust(
        left=0.092, right=0.985, bottom=0.12, top=0.825, wspace=0.30, hspace=0.52
    )
    fig.text(
        0.092,
        0.969,
        "Neutral-island forecasts on held-out realizations",
        size=16,
        weight="semibold",
    )
    fig.text(
        0.092,
        0.934,
        rf"$z={z:g}$   ·   {box:g} cMpc box   ·   1536-direction reference",
        size=10,
        color="#444b52",
    )
    handles = [
        Line2D([], [], ls="none", marker=m, color=c, ms=6, label=label)
        for m, c, label in zip(
            MARKERS,
            COLORS,
            (
                "Released angular context",
                name.replace("_", " ").capitalize(),
                "Transport reference",
            ),
            strict=True,
        )
    ]
    fig.legend(
        handles=handles,
        loc="upper left",
        bbox_to_anchor=(0.085, 0.918),
        frameon=False,
        ncol=3,
        fontsize=9,
        handletextpad=0.35,
        columnspacing=1.6,
    )
    titles = (
        "Raw power spectrum",
        "Mean-normalized power spectrum",
        "Strong-neutral precision",
        "Strong-neutral recall",
        "Unabsorbed photons",
        "Warm inference",
    )
    ylabels = (
        "Maximum shell error [%]",
        "Maximum shell error [%]",
        "Precision [%]",
        "Recall [%]",
        "Photons per H atom",
        "Wall time [s]",
    )
    for i, ax in enumerate(axes):
        ax.set(xlim=(-0.55, len(seeds) - 0.45), ylabel=ylabels[i])
        ax.set_title(titles[i], loc="left", fontsize=10.5, fontweight="semibold", pad=7)
        ax.set_xticks(np.arange(len(seeds)), [s[len(prefix) :] for s in seeds])
        ax.tick_params(axis="both", labelsize=8, length=3, color="#7f878d")
        ax.tick_params(axis="x", labelbottom=i >= 4)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color("#92999f")
        ax.grid(axis="y", linewidth=0.45, color="#dfe2e4")
        ax.axvline(len(data.BLIND) - 0.5, color="#abb0b4", lw=0.7, ls=":")
        ax.set_axisbelow(True)
    any_undefined_failure = False
    for i, (key, bin_key) in enumerate(
        (("raw_max", "signed_raw"), ("normalized_max", "signed_normalized"))
    ):
        results = [[_power(r, key, bin_key) for r in pair] for pair in pairs]
        _paired(
            axes[i],
            [[q[0] for q in line] for line in results],
            [[q[1] for q in line] for line in results],
        )
        for ix, line in enumerate(results):
            for offset, result in zip((-0.13, 0.13), line, strict=True):
                if result[2]:
                    axes[i].text(
                        ix + offset,
                        0.98,
                        "!",
                        color="#a93227",
                        ha="center",
                        va="top",
                        fontsize=9,
                        weight="bold",
                        transform=axes[i].get_xaxis_transform(),
                    )
                    any_undefined_failure = True
        axes[i].axhline(100 * POWER_TOL, color="#766651", ls="--", lw=0.8)
    max_power = max(axes[0].get_ylim()[1], axes[1].get_ylim()[1])
    for ax in axes[:2]:
        if max_power > 1000 * POWER_TOL:
            ax.set_yscale("symlog", linthresh=100 * POWER_TOL)
            ax.set_ylim(-0.25, max_power)
            ax.yaxis.set_major_formatter(ScalarFormatter(useOffset=False))
        else:
            ax.set_ylim(-0.02 * max_power, max_power)
    for i, metric in enumerate(("precision", "recall"), 2):
        values = [
            [
                np.nan if r["mask"][metric] is None else 100 * r["mask"][metric]
                for r in pair
            ]
            for pair in pairs
        ]
        _paired(axes[i], values)
        axes[i].axhline(100 * GRID_TARGET, color="#766651", ls="--", lw=0.8)
    min_score = min(axes[2].get_ylim()[0], axes[3].get_ylim()[0], 100 * GRID_TARGET - 1)
    for ax in axes[2:4]:
        ax.set_ylim(max(-2, min_score), 101)
    _paired(
        axes[4],
        [
            [r["unabsorbed_per_H"] for r in pair]
            + [pair[0]["reference_unabsorbed_per_H"]]
            for pair in pairs
        ],
    )
    formatter = ScalarFormatter(useMathText=True, useOffset=False)
    formatter.set_powerlimits((-2, 3))
    axes[4].yaxis.set_major_formatter(formatter)
    _paired(axes[5], [[r["seconds"] for r in pair] for pair in pairs])
    for i, (old, new) in enumerate(pairs):
        axes[5].text(
            i,
            0.98,
            f"{new['seconds'] / old['seconds']:.2f}\N{MULTIPLICATION SIGN}",
            transform=axes[5].get_xaxis_transform(),
            ha="center",
            va="top",
            fontsize=7,
            color=COLORS[1],
        )
    for ax in axes[4:]:
        hi = max(1e-15, ax.get_ylim()[1]) * 1.18
        ax.set_ylim(-0.02 * hi, hi)
        ax.set_xlabel(
            f"Seed suffix (prefix {prefix})" if prefix else "Seed", fontsize=9
        )
    fig.text(
        0.092,
        0.058,
        "Dotted lines separate blind seeds (left) from confirmation seeds (right). Dashed lines mark the 5% and 95% targets.",
        fontsize=8,
    )
    fig.text(
        0.092,
        0.032,
        "Open symbols omit undefined shells. A cross below an axis marks an undefined metric. Time ratios are selected / released.",
        fontsize=8,
    )
    if any_undefined_failure:
        fig.text(
            0.092,
            0.012,
            "A red ! marks a failed shell with an undefined fractional error.",
            fontsize=8,
            color="#a93227",
        )
    destination.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(destination, dpi=240, facecolor="white")
    fig.clear()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--study",
        required=True,
        type=Path,
        help="Directory containing signed blind.json and confirm.json",
    )
    parser.add_argument(
        "--output", required=True, type=Path, help="Destination PDF or PNG"
    )
    args = parser.parse_args()
    render(args.study, args.output)
