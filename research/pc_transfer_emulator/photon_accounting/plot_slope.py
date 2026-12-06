"""Plot the Gadi paired histories and independent native count corrections."""
import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def plot(archive, independent, output):
    grouped = defaultdict(list)
    with archive.open(newline="") as stream:
        for row in csv.DictReader(stream):
            grouped[row["arm"], float(row["z"])].append(row)
    corrections = defaultdict(list)
    for filename in independent:
        run = json.loads(filename.read_text())
        if (run["box_cMpc"], run["HII_DIM"], run["DIM"]) != (256, 128, 384):
            raise ValueError("Expected the L256, N128 comparison")
        for row in run["rows"]:
            corrections[row["arm"], float(row["z"])].append(row)
    fig, axes = plt.subplots(2, 2, figsize=(9.0, 6.1), sharex=True, sharey=True)
    for col, arm in enumerate(("original", "matched")):
        epochs = sorted((z for a, z in grouped if a == arm and 5.5 <= z <= 11), reverse=True)
        axes[0, col].set_title(["Original photon yields", "Matched photon budgets"][col])
        for i, weight in enumerate(("volume", "mass")):
            ax = axes[i, col]
            ax.axhline(0, color="#77818a", lw=.75)
            for key, label, color in [("es", "Stock ES", "#b25c26"), ("pc", "Finite PC", "#236a88")]:
                quantities = []
                for z in epochs:
                    records = grouped[arm, z]
                    if len(records) != 3 or len({r["seed"] for r in records}) != 3:
                        raise ValueError("Expected three paired realizations at each redshift")
                    quantities.append([float(r[f"delta_{key}_xHI_{weight}"]) for r in records])
                values = np.array(quantities)
                ax.fill_between(epochs, values.min(axis=1), values.max(axis=1), color=color, alpha=.12,
                                linewidth=0)
                ax.plot(epochs, values.mean(axis=1), color=color, lw=1.9, label=label)
            native_z = sorted(z for a, z in corrections if a == arm)
            native_y = []
            for z in native_z:
                records = corrections[arm, z]
                if len(records) != 3 or len({r["seed"] for r in records}) != 3:
                    raise ValueError("Expected three independent native coevals")
                native_y.append(np.mean([r["rising_minus_falling"][f"global_{weight}"] for r in records]))
            ax.scatter(native_z, native_y, color="#5b3a73", edgecolor="white", linewidth=.7,
                       marker="D", s=48, zorder=5, label="Global-budget ES")
            ax.set_xlim(11.05, 5.45)
            ax.set_xticks(range(11, 5, -1))
            if not col:
                tag = "V" if weight == "volume" else "M"
                ax.set_ylabel(r"$\Delta\langle x_{\rm HI}\rangle_" + tag + "$")
            if i == 1:
                ax.set_xlabel("Redshift")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, frameon=False)
    fig.tight_layout(rect=(0, .065, 1, 1))
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=165)
    plt.close(fig)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--archive", required=True, type=Path)
    cli.add_argument("--independent", required=True, nargs="+", type=Path)
    cli.add_argument("--output", required=True, type=Path)
    args = cli.parse_args()
    plot(args.archive, args.independent, args.output)
