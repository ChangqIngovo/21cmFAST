"""Common-grid figures for the matched ES and C²-Ray comparison."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.lines import Line2D

from .c2ray_es_compare import BOX, SOLVERS, TARGETS, N
from .island_validation_data import ARMS

LABELS = {"ES": "21cmFAST", "RT": "C²-Ray"}
COLORS = {"ES": "#165798", "RT": "#c35022"}
STYLES = {"falling": "-", "rising": (0, (4, 2))}
INK = "#182e43"
THEME = {
    "font.size": 10,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.edgecolor": "#adbac5",
    "axes.labelcolor": INK,
    "text.color": INK,
    "xtick.color": INK,
    "ytick.color": INK,
    "axes.titleweight": "semibold",
    "axes.titlelocation": "left",
    "axes.titlepad": 9,
    "lines.linewidth": 2.1,
    "pdf.fonttype": 42,
    "legend.frameon": False,
    "savefig.facecolor": "white",
}


def _header(fig, title, subtitle, note):
    fig.text(0.075, 0.948, title, fontsize=18, weight="bold")
    fig.text(0.075, 0.906, subtitle, fontsize=10.5, color="#455e74")
    fig.text(0.075, 0.025, note, fontsize=9, color="#455e74")


def _legend(fig, arms=True):
    lines = [Line2D([], [], color=COLORS[s], label=LABELS[s]) for s in SOLVERS]
    if arms:
        lines.extend(
            Line2D([], [], color=INK, ls=STYLES[a], label=a + "  " + val)
            for a, val in zip(ARMS, ("−0.5", "+0.5"), strict=True)
        )
    fig.legend(
        handles=lines,
        loc="upper right",
        bbox_to_anchor=(0.97, 0.995),
        ncol=2,
        handlelength=3,
        columnspacing=1.6,
        fontsize=9,
    )


def _panel(rows, key, title, ylabel, *, delta=False, scale=1, ax, solvers=SOLVERS):
    ax.set_title(title)
    ax.grid(axis="y", color="#dee6eb", lw=0.65)
    ax.set_axisbelow(True)
    if delta:
        ax.axhline(0, color="#8292a2", lw=1)
    for s in solvers:
        ys = {}
        for a in ARMS:
            subset = [r for r in rows if r["arm"] == a and r["solver"] == s]
            z = np.array([r["z"] for r in subset])
            ys[a] = np.array([r[key] for r in subset], dtype=float) * scale
            if not delta:
                ax.plot(z, ys[a], color=COLORS[s], ls=STYLES[a])
        if delta:
            ax.plot(z, ys["rising"] - ys["falling"], color=COLORS[s], marker=".", ms=5)
    ax.set(xlabel="Redshift", ylabel=ylabel, xlim=(10, 5) if delta else (20, 3))
    if not delta:
        ax.set_xticks([20, 17, 14, 11, 8, 5, 3])


def histories(rows, seed, *, archive=False, native_n=None):
    fig, axs = plt.subplots(2, 2, figsize=(12.2, 8.1))
    fig.subplots_adjust(
        left=0.083, right=0.967, top=0.811, bottom=0.119, hspace=0.55, wspace=0.225
    )
    provenance = (
        "Archived ES coevals and RT pilot"
        if archive
        else "Fresh ES coevals and RT pilot"
    )
    note = "Real space, saturated spin temperature. ES uses evolving density and no recombination. C²-Ray uses fixed z = 8 overdensity and H + He chemistry."
    if native_n is not None:
        provenance = f"Both solvers on {native_n}³ grids"
        note = "Real space, saturated spin temperature. Both use evolving density. ES recombination disabled. C²-Ray includes H + He chemistry."
    _header(
        fig,
        "Reionization history and 21-cm signal",
        f"{provenance}    /    seed {seed}    /    256 cMpc    /    matched escaped-photon budget",
        note,
    )
    _legend(fig)
    _panel(
        rows,
        "xHI_volume",
        "Volume-averaged neutral fraction",
        r"$\langle x_{\rm HI}\rangle_V$",
        ax=axs[0, 0],
    )
    for x in TARGETS:
        axs[0, 0].axhline(x, lw=0.7, ls=":", color="#78899b", zorder=0)
    axs[0, 0].set(yticks=[0, 0.3, 0.5, 0.8, 1], ylim=(-0.03, 1.04))
    _panel(
        rows,
        "global_mK",
        "Global 21-cm signal",
        r"$\langle \delta T_b\rangle$  [mK]",
        ax=axs[0, 1],
    )
    _panel(
        rows,
        "xHI_volume",
        "Rising minus falling  /  neutral fraction",
        "Difference [percentage points]",
        ax=axs[1, 0],
        delta=True,
        scale=100,
    )
    _panel(
        rows,
        "global_mK",
        "Rising minus falling  /  21-cm signal",
        "Difference [mK]",
        ax=axs[1, 1],
        delta=True,
    )
    return fig


def _sinks(rows, n=N):
    fig, axs = plt.subplots(2, 2, figsize=(12.2, 8.3))
    fig.subplots_adjust(
        left=0.083, right=0.967, top=0.811, bottom=0.13, hspace=0.55, wspace=0.24
    )
    _header(
        fig,
        "Clumping and recombination",
        f"Resolved moments on the {n}³ grid    /    C²-Ray subgrid multiplier = 1    /    ES recombination disabled",
        "Case B uses nₑ = n(H II) at 10⁴ K for both models. Native totrec includes H II and 0.04 of the He II term.",
    )
    _legend(fig)
    _panel(
        rows,
        "C_gas",
        "Resolved gas clumping",
        r"$\langle n^2\rangle/\langle n\rangle^2$",
        ax=axs[0, 0],
    )
    axs[0, 0].ticklabel_format(axis="y", useOffset=False)
    _panel(
        rows,
        "C_HII",
        "Resolved ionized hydrogen clumping",
        r"$\langle n_{\rm HII}^2\rangle/\langle n_{\rm HII}\rangle^2$",
        ax=axs[0, 1],
    )
    if any((row["C_HII"] or 0) > 0 for row in rows):
        axs[0, 1].set_yscale("log")
    else:
        axs[0, 1].text(
            0.5,
            0.5,
            "No ionized hydrogen",
            transform=axs[0, 1].transAxes,
            ha="center",
            va="center",
            color="#455e74",
        )
    _panel(
        rows,
        "H_caseB_proxy_per_H_Gyr",
        "Shared case-B estimate  /  H only",
        r"Rate per H atom [Gyr$^{-1}$]",
        ax=axs[1, 0],
    )
    _panel(
        rows,
        "native_cumulative_totrec_per_nucleus",
        "C²-Ray native count  /  cumulative",
        "totrec per H + He nucleus",
        ax=axs[1, 1],
        solvers=("RT",),
    )
    return fig


def _slices(maps, summary, arm, signal, n=N):
    fig, axs = plt.subplots(3, 3, figsize=(10.6, 10.6))
    fig.subplots_adjust(
        left=0.084, right=0.873, top=0.838, bottom=0.087, wspace=0.28, hspace=0.27
    )
    label = "21-cm brightness" if signal else "Neutral hydrogen"
    unit = " [mK]" if signal else ""
    _header(
        fig,
        f"{label} slices   /   {arm}",
        f"Interpolated at fixed volume mean xHI    /    slice {n // 2} along axis 2    /    {BOX / n:.4g} cMpc grids",
        "All axes in cMpc. Identical transverse positions. The difference compares matched stages at generally different redshifts.",
    )
    table = {(r["solver"], r["target"]): r["z"] for r in summary if r["arm"] == arm}
    grids = np.full((len(TARGETS), len(SOLVERS), n, n), np.nan)
    for i, t in enumerate(TARGETS):
        for j, s in enumerate(SOLVERS):
            if (arm, s, t) in maps:
                grids[i, j] = maps[arm, s, t][int(signal)][:, :, n // 2].T
    vmax = max(np.nan_to_num(grids).max(), 1e-8) if signal else 1
    diff = max(np.abs(np.nan_to_num(grids[:, 1] - grids[:, 0])).max(), 1e-8)
    for i, t in enumerate(TARGETS):
        for j, arr in enumerate((*grids[i], grids[i, 1] - grids[i, 0])):
            ax = axs[i, j]
            if j < 2:
                s = SOLVERS[j]
                main = ax.imshow(
                    arr,
                    vmin=0,
                    vmax=vmax,
                    cmap="inferno" if signal else "viridis",
                    interpolation="nearest",
                    origin="lower",
                    extent=(0, BOX, 0, BOX),
                )
                stage = f"    z = {table[s, t]:.3f}" if (s, t) in table else ""
                ax.set_title(LABELS[s] + stage, fontsize=10.5)
            else:
                residual = ax.imshow(
                    arr,
                    vmin=-diff,
                    vmax=diff,
                    cmap="RdBu_r",
                    interpolation="nearest",
                    origin="lower",
                    extent=(0, BOX, 0, BOX),
                )
                ax.set_title("C²-Ray − 21cmFAST", fontsize=10.5)
            if np.isnan(arr).all():
                ax.text(
                    0.5,
                    0.5,
                    "No unique stage" if j < 2 else "No matched pair",
                    transform=ax.transAxes,
                    ha="center",
                    va="center",
                    color="#455e74",
                )
            ax.set(xticks=[0, 128, 256], yticks=[0, 128, 256])
            ax.tick_params(labelbottom=i == 2, labelleft=j == 0, labelsize=8)
            if j == 0:
                ax.set_ylabel(
                    r"$\langle x_{\rm HI}\rangle_V$ = " + str(t), weight="bold"
                )
    fig.colorbar(
        main, cax=fig.add_axes([0.89, 0.533, 0.014, 0.294]), label=label + unit
    )
    fig.colorbar(
        residual,
        cax=fig.add_axes([0.89, 0.113, 0.014, 0.294]),
        label="Difference" + unit,
    )
    return fig


def _morphology(paths, pdf, n=N):
    fig, axs = plt.subplots(2, 3, figsize=(13.3, 7.9), sharex=True, sharey="row")
    fig.subplots_adjust(
        left=0.08, right=0.969, top=0.81, bottom=0.144, hspace=0.36, wspace=0.13
    )
    _header(
        fig,
        "Bubble and island free paths",
        "One-sided geometric distances    /    shaded below one grid    /    capped at 256 cMpc",
        "Phase boundary at xHI = 0.5. Curves require a unique stage and a nonempty phase. Survival includes right-censored rays.",
    )
    _legend(fig)
    for i, phase in enumerate(("HII", "HI")):
        for j, t in enumerate(TARGETS):
            ax = axs[i, j]
            ax.axvspan(0.25, BOX / n, color="#eef2f6")
            ax.set_title(
                ("H II" if i == 0 else "H I") + f"    /    mean xHI = {t}", fontsize=11
            )
            for row in paths:
                if (row["target"], row["phase"], row["sample"]) != (
                    t,
                    phase,
                    "matched",
                ):
                    continue
                a, s = row["arm"], row["solver"]
                radius, y = (
                    ("log_centres_cMpc", "dP_dlnR")
                    if pdf
                    else ("radius_cMpc", "survival")
                )
                ax.plot(row[radius], row[y], ls=STYLES[a], color=COLORS[s], lw=1.7)
            ax.set(xscale="log", xlim=(0.25, BOX))
            if j == 0:
                ax.set_ylabel(r"$dP/d\ln R$" if pdf else r"$P(\ell \geq R)$")
            if i == 1:
                ax.set_xlabel("Path length R [cMpc]")
        # Set shared limits only after collecting every peak in this row.
        axs[i, 0].set_ylim(0, None if pdf else 1.025)
    return fig


def _power(rows, n=N):
    fig, axs = plt.subplots(
        2, 3, figsize=(13.3, 8), sharex=True, gridspec_kw={"height_ratios": [1.35, 1]}
    )
    fig.subplots_adjust(
        left=0.08, right=0.97, top=0.809, bottom=0.14, hspace=0.29, wspace=0.23
    )
    _header(
        fig,
        "21-cm power at matched stages",
        f"Shell power interpolated in volume mean xHI    /    same {n}³ grid    /    real space, saturated spin temperature",
        "Shading marks k above half the axial Nyquist frequency. Ratios require both slopes. Individual shells and mode counts are in power_matched.csv.",
    )
    _legend(fig)
    for j, t in enumerate(TARGETS):
        axs[0, j].set_title(f"Mean xHI = {t}", fontsize=11)
        for s in SOLVERS:
            series = {}
            for a in ARMS:
                sub = [
                    r for r in rows if (r["target"], r["solver"], r["arm"]) == (t, s, a)
                ]
                if not sub:
                    continue
                k = np.array([r["k_cMpc_inv"] for r in sub])
                d = np.array([r["delta2_mK2"] for r in sub])
                series[a] = d
                axs[0, j].plot(k, d, color=COLORS[s], ls=STYLES[a], marker=".", ms=6)
            if len(series) != len(ARMS):
                continue
            low = series["falling"]
            ratio = np.divide(
                series["rising"],
                low,
                out=np.full_like(low, np.nan),
                where=low > 1e-12 * np.max(low),
            )
            axs[1, j].plot(k, ratio, color=COLORS[s], marker=".", ms=6)
        for ax in axs[:, j]:
            kn = np.pi * n / BOX
            if not ax.lines:
                ax.text(
                    0.5,
                    0.5,
                    "No matched curves",
                    transform=ax.transAxes,
                    ha="center",
                    va="center",
                    color="#455e74",
                )
            ax.axvspan(kn / 2, kn, color="#eef2f6", zorder=-1)
            ax.grid(axis="y", color="#dee6eb", lw=0.65)
            ticks = (
                [0.03, 0.06, 0.10, 0.15, 0.19]
                if n == N
                else np.linspace(0.03, kn - 0.01, 5).round(2)
            )
            ax.set(xticks=ticks, xlim=(0.025, kn))
        axs[1, j].axhline(1, color="#8193a6", lw=0.9)
        axs[1, j].set_xlabel(r"$k$  [cMpc$^{-1}$]")
    axs[0, 0].set_ylabel(r"$\Delta^2_{21}(k)$  [mK$^2$]")
    axs[1, 0].set_ylabel("Rising / falling")
    return fig


def _resolution(maps, fine, arm):
    fig, axs = plt.subplots(3, 3, figsize=(10.6, 10.6))
    fig.subplots_adjust(
        left=0.084, right=0.873, top=0.838, bottom=0.087, wspace=0.28, hspace=0.27
    )
    _header(
        fig,
        f"21cmFAST resolution check   /   {arm}",
        "Matched neutral hydrogen maps    /    256 cMpc box    /    transverse axes in cMpc",
        "The middle column averages along the line of sight. Averaging each 8 × 8 transverse block then gives the right column.",
    )
    for i, target in enumerate(TARGETS):
        single, slab = fine[arm, target]
        coarse = maps[arm, "ES", target][0][:, :, N // 2]
        for j, grid in enumerate((single, slab, coarse)):
            ax = axs[i, j]
            im = ax.imshow(
                grid.T,
                origin="lower",
                cmap="viridis",
                vmin=0,
                vmax=1,
                interpolation="nearest",
                extent=(0, BOX, 0, BOX),
            )
            ax.set(xticks=[0, 128, 256], yticks=[0, 128, 256])
            ax.tick_params(labelbottom=i == 2, labelleft=j == 0, labelsize=8)
            if i == 0:
                ax.set_title(
                    (
                        "Native   /   2 cMpc",
                        "Projected   /   16 cMpc depth",
                        "Common grid   /   16 cMpc",
                    )[j],
                    fontsize=10.5,
                )
            if j == 0:
                ax.set_ylabel(
                    r"$\langle x_{\rm HI}\rangle_V$ = " + str(target), weight="bold"
                )
    fig.colorbar(
        im, cax=fig.add_axes([0.89, 0.315, 0.014, 0.364]), label="Neutral fraction"
    )
    return fig


def plot_all(
    dest, history, summary, power, maps, paths, fine, *, seed, equal_grid=False
):
    n = history[0]["grid_dimension"] if equal_grid else N
    with plt.rc_context(THEME), PdfPages(dest / "comparison.pdf") as doc:

        def save(fig, name):
            fig.savefig(dest / (name + ".png"), dpi=180)
            doc.savefig(fig)
            plt.close(fig)

        save(histories(history, seed, native_n=n if equal_grid else None), "history")
        for arm in ARMS:
            save(_slices(maps, summary, arm, False, n), "xHI_" + arm)
            save(_slices(maps, summary, arm, True, n), "Tb_" + arm)
        save(_morphology(paths, False, n), "mfp_survival")
        save(_morphology(paths, True, n), "mfp_distribution")
        save(_power(power, n), "power_21cm")
        save(_sinks(history, n), "clumping_recombination")
        if not equal_grid:
            for arm in ARMS:
                save(_resolution(maps, fine, arm), "resolution_" + arm)
