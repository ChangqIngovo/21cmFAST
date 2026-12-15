"""Compare fresh stock-ES coevals with the archived C²-Ray L256 pilot."""

from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path

import numpy as np

from research.c2ray_teacher import data
from research.pc_field_emulator.evaluation import shell_spectra
from research.pc_transfer_emulator.budget_match import native
from research.pc_transfer_emulator.native_replay import replay

from . import c2ray_inputs as inputs
from . import island_validation_data as panel
from .c2ray_es_mfp import mfp
from .c2ray_es_rt import load_rt

TARGETS = (0.8, 0.5, 0.3)
SOLVERS = ("ES", "RT")
BOX = 256.0
N = 16
ALPHA_B = 2.59e-13  # cm^3/s, hydrogen only, 10^4 K
GYR = 31557600e9


def _write(path, rows, *, empty_header=()):
    with path.open("x", newline="") as stream:
        writer = csv.DictWriter(
            stream, fieldnames=list(rows[0]) if rows else empty_header
        )
        writer.writeheader()
        writer.writerows(rows)


def _save(path, obj):
    path.write_text(json.dumps(obj, allow_nan=False, indent=2) + "\n")


def _read(path):
    return json.loads(path.read_text())


def t0(z, cosmo):
    """Real-space, optically thin and saturated spin-temperature prefactor, mK."""
    h2 = cosmo["hlittle"] ** 2
    return (
        27.0
        * cosmo["OMb"]
        * h2
        / 0.023
        * np.sqrt((1.0 + z) / 10.0 * 0.15 / (cosmo["OMm"] * h2))
    )


def hydrogen_density_today(cosmo):
    constants = data._constants()
    hubble = cosmo["hlittle"] * 3.2407e-18
    rho = 3 * hubble**2 * cosmo["OMb"] / (8 * np.pi * constants["G"])
    return rho * (1 - cosmo["Y_He"]) / constants["m_p"]


def _coarsen(x, rho, n):
    """Volume-average xHI, matter and neutral mass *separately*."""
    if (
        x.shape != rho.shape
        or not np.isfinite(x).all()
        or not np.isfinite(rho).all()
        or np.any(rho <= 0)
        or x.min() < 0
        or x.max() > 1
    ):
        raise ValueError("Invalid neutral fraction or density")
    return tuple(inputs._reduce(v, n) for v in (x, rho, x * rho))


def _load_es(root, pilot, rt):
    info = _read(root / "manifest.json")
    pair = _read(pilot / "pair.json")
    template = _read(replay.TEMPLATE)
    epochs = list(panel.EPOCHS)
    if (
        info["complete"] is not True
        or info["inputs"] != pair["inputs"]
        or info["seed"] != pair["seed"]
        or info["redshifts"] != epochs
        or info["geometry"] != native.GEOMETRY
        or info["template_sha256"] != replay.TEMPLATE_SHA
        or info["audit_sha256"] != inputs.AUDIT_SHA
        or info["astro_options"] != template["astro_options"]
        or info["astro_options"]["RECOMB_MODEL"] != "none"
        or info["astro_options"]["CELL_RECOMB"]
        or len(info["snapshots"]) != len(epochs)
    ):
        raise ValueError("The paired ES / C²-Ray source histories or settings differ")
    result = {}
    for arm in panel.ARMS:
        maps, slices = [], []
        with np.load(pilot / "inputs" / arm / "source.npz", allow_pickle=False) as sf:
            source = sf["s"]
        for i, z in enumerate(epochs):
            path = root / arm / f"z{z:g}.npz"
            receipt = info["snapshots"][i][arm]
            anchor = pair["inputs"][i][arm]
            if (
                receipt["z"] != z
                or receipt["initial_density_sha256"] != anchor["ic_sha256"]
                or receipt != _read(path.with_suffix(".json"))
                or replay.digest(path) != receipt["archive_sha256"]
            ):
                raise ValueError(f"Invalid replay receipt at {path}")
            with np.load(path, allow_pickle=False) as f:
                grids = {key: f[key] for key in ("x", "s", "c")}
            if (
                any(v.shape != (pair["source_dimension"],) * 3 for v in grids.values())
                or replay.fingerprint(grids) != receipt["array_sha256"]
                or any(
                    receipt["array_sha256"][k] != anchor["arrays"][k]
                    for k in ("s", "c")
                )
                or not np.array_equal(inputs._reduce(grids["s"], N), source[i])
            ):
                raise ValueError(f"Changed ES or source fields at {path}")
            coarse = _coarsen(grids["x"], grids["c"], N)
            if z == pair["reference_z"] and not np.array_equal(
                coarse[1], rt[arm]["capacity"][i]
            ):
                raise ValueError("Disagreement at the fixed density reference")
            # Keep one native plane near the centre of the displayed slab
            # plus a projection over the exact line-of-sight bin.
            f = len(grids["x"]) // N
            start = (N // 2) * f
            slab = grids["x"][:, :, start : start + f]
            slices.append(
                np.stack((slab[:, :, f // 2], slab.mean(axis=2, dtype=float)))
            )
            maps.append(coarse)
        x, rho, neutral = np.asarray(maps).swapaxes(0, 1)
        result[arm] = {
            "z": np.array(epochs),
            "xHI": x,
            "capacity": rho,
            "neutral": neutral,
            "slices": np.asarray(slices),
        }
    return result


class UnmatchedStage(ValueError):
    """The history does not uniquely locate this stage."""


def crossing(z, xvol, target):
    """Reject missing and ambiguous targets, including plateaux."""
    z, x = np.asarray(z, float), np.asarray(xvol, float)
    if (
        z.ndim != 1
        or x.shape != z.shape
        or not np.all(np.diff(z) < 0)
        or not (
            np.isfinite(z).all()
            and np.isfinite(x).all()
            and np.all((0 <= x) & (x <= 1))
        )
    ):
        raise ValueError("Invalid redshift or neutral history")
    hits = [(i, i) for i in np.flatnonzero(x == target)]
    hits.extend(
        (i, i + 1) for i in np.flatnonzero((x[:-1] - target) * (x[1:] - target) < 0)
    )
    if len(hits) != 1:
        raise UnmatchedStage(f"{len(hits)} crossings for volume xHI={target}")
    a, b = hits[0]
    w = 0.0 if a == b else float((target - x[a]) / (x[b] - x[a]))
    return {
        "i": int(a),
        "j": int(b),
        "weight": w,
        "z": float((1 - w) * z[a] + w * z[b]),
        "z_early": float(z[a]),
        "z_late": float(z[b]),
        "xHI_early": float(x[a]),
        "xHI_late": float(x[b]),
    }


def _blend(seq, match):
    return (1 - match["weight"]) * seq[match["i"]] + match["weight"] * seq[match["j"]]


def _clumping(q):
    mean = q.mean()
    return float(np.mean(q**2) / mean**2) if mean > 0 else None


def _histories(fields, solver, arm, cosmo):
    z, x, rho = (fields[k] for k in ("z", "xHI", "capacity"))
    neutral = fields["neutral"] if solver == "ES" else x * rho
    signal = t0(z, cosmo)[:, None, None, None] * neutral
    nh0 = hydrogen_density_today(cosmo)
    rows, powers = [], []
    cumulative = 0.0
    for i, epoch in enumerate(z):
        ion = rho[i] - neutral[i]
        # Pure-H post-processing on both common meshes, not an in-solver sink.
        rate = ALPHA_B * nh0 * (1 + epoch) ** 3 * np.mean(ion**2) / rho[i].mean()
        row = {
            "solver": solver,
            "arm": arm,
            "z": float(epoch),
            "xHI_volume": float(x[i].mean()),
            "xHI_mass": float(neutral[i].sum() / rho[i].sum()),
            "global_mK": float(signal[i].mean()),
            "rms_mK": float(signal[i].std()),
            "C_gas": _clumping(rho[i]),
            "C_HII": _clumping(ion),
            "H_caseB_proxy_per_H_Gyr": float(rate * GYR),
            "native_totrec": None,
            "native_recomions": None,
            "native_dt_s": None,
            "native_totrec_per_nucleus_Gyr": None,
            "native_cumulative_totrec_per_nucleus": None,
        }
        if solver == "RT":
            count = float(fields["native_totrec"][i])
            total = fields["metadata"]["initial_total_nuclei"]
            dt = float(fields["dt_seconds"][i])
            cumulative += count / total
            row.update(
                native_totrec=count,
                native_recomions=float(fields["native_recomions"][i]),
                native_dt_s=dt,
                native_totrec_per_nucleus_Gyr=count / total * GYR / dt,
                native_cumulative_totrec_per_nucleus=cumulative,
            )
        rows.append(row)
        powers.append(shell_spectra({"teacher": signal[i]}, BOX))
    return rows, signal, powers


def _spectral_rows(key, spec, p, delta):
    width = spec["shell_width_cMpc_inv"]
    for k, modes, pk, d in zip(
        spec["k_cMpc_inv"], spec["modes"], p, delta, strict=True
    ):
        upper = (np.floor(k / width + 0.5) + 0.5) * width
        yield dict(
            **key,
            k_cMpc_inv=k,
            modes=modes,
            primary=bool(upper <= spec["k_max_cMpc_inv"] / 2),
            P_mK2_cMpc3=float(pk),
            delta2_mK2=float(d),
        )


def measure(groups, dest, rays, seed, *, equal_grid=False):
    """Write per-epoch and matched statistics, retaining both bracketing coevals."""
    cosmo, _ = inputs.template()
    history, power, matched, paths, summary, maps = [], [], [], [], [], {}
    fine = {}
    unmatched = []
    if equal_grid:
        if set(groups) != {(arm, s) for arm in panel.ARMS for s in SOLVERS}:
            raise ValueError("Expected paired ES and RT fields for both slopes")
        ref = groups["falling", "ES"]
        n = ref["xHI"].shape[-1]
        shape = (len(ref["z"]), n, n, n)
        for (_, solver), fields in groups.items():
            keys = (
                ("xHI", "capacity", "neutral")
                if solver == "ES"
                else ("xHI", "capacity")
            )
            if not np.array_equal(fields["z"], ref["z"]) or any(
                fields[k].shape != shape for k in keys
            ):
                raise ValueError("Expected identical native meshes and redshift nodes")
    for (arm, solver), fields in groups.items():
        if equal_grid:
            # Even single-precision ES maps need double-precision stage averages.
            fields = dict(fields, xHI=np.asarray(fields["xHI"], dtype=float))
        z, x = fields["z"], fields["xHI"]
        rows, signal, specs = _histories(fields, solver, arm, cosmo)
        history.extend(rows)
        for row, spec in zip(rows, specs, strict=True):
            if equal_grid:
                row["grid_dimension"] = n
            power.extend(
                _spectral_rows(
                    {"arm": arm, "solver": solver, "z": row["z"]},
                    spec,
                    spec["P_teacher"],
                    spec["Delta2_teacher"],
                )
            )
        for target in TARGETS:
            key = {"arm": arm, "solver": solver, "target": target}
            try:
                hit = crossing(z, [r["xHI_volume"] for r in rows], target)
            except UnmatchedStage as exc:
                if not equal_grid:
                    raise
                unmatched.append(dict(**key, reason=str(exc)))
                continue
            xmap, tmap = _blend(x, hit), _blend(signal, hit)
            if not np.isclose(xmap.mean(), target, rtol=0, atol=1e-10):
                raise ValueError("Slice interpolation missed target")
            maps[arm, solver, target] = (xmap, tmap)
            if solver == "ES" and not equal_grid:
                fine[arm, target] = _blend(fields["slices"], hit)
                slab = fine[arm, target][1]
                f = len(slab) // N
                if not np.allclose(
                    slab.reshape(N, f, N, f).mean(axis=(1, 3)),
                    xmap[:, :, N // 2],
                    rtol=0,
                    atol=1e-10,
                ):
                    raise ValueError("Misaligned ES comparison slab")
            summary.append(
                dict(
                    **key,
                    **hit,
                    mean_mK=float(tmap.mean()),
                    strong_neutral_grids=int((xmap > 0.9).sum()),
                )
            )
            # Interpolate power, not Fourier amplitudes. Keep the map estimate too.
            p, d = (
                _blend(np.array([s[k] for s in specs]), hit)
                for k in ("P_teacher", "Delta2_teacher")
            )
            map_d = shell_spectra({"teacher": tmap}, BOX)["Delta2_teacher"]
            for item, estimate in zip(
                _spectral_rows(key, specs[0], p, d), map_d, strict=True
            ):
                matched.append(dict(**item, delta2_of_blended_map_mK2=estimate))
            for kind, grid in (
                ("matched", xmap),
                ("early", x[hit["i"]]),
                ("late", x[hit["j"]]),
            ):
                for phase, mask in (
                    ("HII", grid < 0.5),
                    ("HI", grid >= 0.5),
                    ("core", grid > 0.9),
                ):
                    paths.append(
                        dict(
                            **key,
                            sample=kind,
                            phase=phase,
                            xHI_volume=float(grid.mean()),
                            **mfp(mask, BOX, seed=seed, rays=rays),
                        )
                    )
    _write(dest / "history.csv", history)
    _write(dest / "power_history.csv", power)
    if equal_grid:
        _save(dest / "unmatched.json", unmatched)
    key_columns = ["arm", "solver", "target"]
    _write(
        dest / "matches.csv",
        summary,
        empty_header=key_columns
        + [
            "i",
            "j",
            "weight",
            "z",
            "z_early",
            "z_late",
            "xHI_early",
            "xHI_late",
            "mean_mK",
            "strong_neutral_grids",
        ],
    )
    _write(
        dest / "power_matched.csv",
        matched,
        empty_header=key_columns
        + [
            "k_cMpc_inv",
            "modes",
            "primary",
            "P_mK2_cMpc3",
            "delta2_mK2",
            "delta2_of_blended_map_mK2",
        ],
    )
    _save(dest / "mfp.json", paths)
    _write(
        dest / "mfp_summary.csv",
        [{k: v for k, v in row.items() if not isinstance(v, list)} for row in paths],
        empty_header=key_columns
        + [
            "sample",
            "phase",
            "xHI_volume",
            "phase_fraction",
            "rays",
            "censored_fraction",
            "restricted_mean_cMpc",
            "underflow_fraction",
        ],
    )
    np.savez_compressed(
        dest / "matched_fields.npz",
        **{
            f"{a}_{s}_{round(100 * t):02d}_{name}": pair[i]
            for (a, s, t), pair in maps.items()
            for i, name in enumerate(("xHI", "Tb_mK"))
        },
    )
    if not equal_grid:
        np.savez_compressed(
            dest / "native_es_slices.npz",
            **{f"{a}_{round(100 * t):02d}": stack for (a, t), stack in fine.items()},
        )
    return history, summary, matched, maps, paths, fine


def run(*, pilot, es, output, rays=32768):
    from .c2ray_es_plots import plot_all

    pilot, es, output = map(Path, (pilot, es, output))
    rt = load_rt(pilot)
    stock = _load_es(es, pilot, rt)
    groups = {
        (arm, s): source[arm]
        for arm in panel.ARMS
        for s, source in (("ES", stock), ("RT", rt))
    }
    output.mkdir(parents=True, exist_ok=False)
    seed = rt["falling"]["metadata"]["seed"]
    results = measure(groups, output, rays, seed)
    plot_all(output, *results, seed=seed)
    report = {
        "complete": True,
        "seed": seed,
        "revision": os.getenv("PC_C2RAY_REVISION"),
        "es_manifest_sha256": replay.digest(es / "manifest.json"),
        "pilot_pair_sha256": replay.digest(pilot / "pair.json"),
        "pilot": str(pilot.resolve()),
        "es": str(es.resolve()),
        "epochs": len(panel.EPOCHS),
        "rt": {arm: rt[arm]["metadata"] for arm in panel.ARMS},
        "matched": results[1],
        "common_dimension": N,
        "box_cMpc": BOX,
        "rays_per_phase": rays,
        "saturated_spin_temperature": True,
        "redshift_space_distortions": False,
        "alpha_B_cm3_s": ALPHA_B,
        "proxy_temperature_K": 10000,
        "es_recombination": "disabled",
        "es_density": "evolving",
        "rt_overdensity_reference_z": 8,
        "training_certified": False,
    }
    _save(output / "summary.json", report)
    print("Comparison complete", output / "comparison.pdf", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("pilot", "es", "output"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--rays", type=int, default=32768)
    run(**vars(p.parse_args()))
