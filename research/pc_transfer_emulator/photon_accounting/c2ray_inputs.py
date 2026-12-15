"""Map paired 21cmFAST L-INTEGRAL fields onto the native C²-Ray H+He driver.

s is the escaped effective photon inventory per mean-density cell, c=1+delta.
These are external sources. ES ionization, former RT labels and emulator
predictions never supply an initial condition or a transport coefficient.
"""

from __future__ import annotations

import csv
import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from research.c2ray_teacher import data
from research.pc_evolution.native_history import (
    array_hash,
    native_time_interval,
    rate_from_nion,
)
from research.pc_transfer_emulator.budget_match import native
from research.pc_transfer_emulator.native_replay import replay

from . import island_validation_data as panel

AUDIT = Path(native.__file__).parent / "results_l256/budget_audit.csv"
AUDIT_SHA = "65c9ef513701eca45932db0a5bb0d96c49e977bb6ff08fd574c22072c0d1a8b6"
MODES = ("matched", "sfr", "coeval")
# The earliest archived field is at 20. Its already accrued photons are
# deposited once in a declared startup interval in matched mode only.
STARTUP_Z = 20.5


@dataclass(frozen=True)
class History:
    """A single slope with one frozen gas grid or a grid per redshift."""

    redshifts: np.ndarray
    sources: np.ndarray
    capacity: np.ndarray
    targets: np.ndarray
    reference_z: float | None


def template():
    """Bind the clock and abundances to the replayed source prescription."""
    if replay.digest(replay.TEMPLATE) != replay.TEMPLATE_SHA:
        raise ValueError("Changed native L-INTEGRAL template")
    cfg = json.loads(replay.TEMPLATE.read_text())
    cosmo = cfg["cosmo_params"]
    return cosmo | {"OMl": 1.0 - cosmo["OMm"]}, cfg["astro_params"]["t_STAR"]


def audit_rows(seed):
    """Read only input identities and source budgets from the frozen audit."""
    if seed not in panel.SEEDS or replay.digest(AUDIT) != AUDIT_SHA:
        raise ValueError("Unregistered seed or modified budget audit")
    with AUDIT.open(newline="") as stream:
        return {
            (float(r["z"]), r["case"]): r
            for r in csv.DictReader(stream)
            if int(r["seed"]) == seed
        }


def _reduce(grid, n):
    """Block means preserve counts since each RT cell contains f³ native cells."""
    if grid.ndim != 3 or grid.shape != (len(grid),) * 3 or n < 1 or len(grid) % n:
        raise ValueError("RT dimension must divide the cubic native mesh")
    f = len(grid) // n
    return grid.reshape(n, f, n, f, n, f).mean(axis=(1, 3, 5), dtype=np.float64)


def _snapshot(root, seed, z, arm, rows):
    folder = panel._folder(root, seed, z, arm)
    match = native.read_match(folder)
    saved = json.loads((folder / "stock_receipt.json").read_text())
    anchor = rows[z, "matched_" + arm]
    flat = rows[z, "original_flat"]
    if (
        (match["seed"], match["z"], match["scenario"]) != (seed, z, "fid_" + arm)
        or match["archive_sha256"] != anchor["native_sha256"]
        or match["target_archive_sha256"] != flat["native_sha256"]
        or not math.isclose(
            match["budget_target_mean"], float(flat["mean_source"]), rel_tol=2e-12
        )
        or not math.isclose(
            match["budget_matched_mean"], float(anchor["mean_source"]), rel_tol=2e-12
        )
        or saved["array_sha256"]["s"] != anchor["source_sha256"]
    ):
        raise ValueError(f"Wrong IC, source or flat-budget anchor at {folder}")
    # read_match checked the full archive hash. Only load s and c.
    with np.load(folder / "native.npz", allow_pickle=False) as f:
        s, c = f["s"], f["c"]
    for key, grid in (("s", s), ("c", c)):
        if (
            grid.shape != (native.GEOMETRY["dimension"],) * 3
            or grid.dtype != np.dtype(replay.DTYPES[key])
            or not np.isfinite(grid).all()
            or array_hash(grid) != saved["array_sha256"][key]
        ):
            raise ValueError(f"Invalid {key} at {folder}")
    if (s < 0).any() or (c <= 0).any():
        raise ValueError("Invalid emission or gas grid")
    return (
        s,
        c,
        {
            "seed": seed,
            "z": z,
            "arm": arm,
            "ic_sha256": match["initial_density_sha256"],
            "arrays": {key: saved["array_sha256"][key] for key in ("s", "c")},
            **{
                key: match[key]
                for key in (
                    "target_archive_sha256",
                    "archive_sha256",
                    "budget_target_mean",
                    "budget_matched_mean",
                    "yield_factor",
                    "effective_pop2_ion",
                )
            },
            **panel.SCENARIOS["fid_" + arm],
        },
    )


def load_pair(root, seed, dimension, redshifts, reference_z):
    """Authenticate the two arms and retain a common gas grid at reference_z."""
    rows = audit_rows(seed)
    if (
        type(dimension) is not int
        or dimension < 16
        or native.GEOMETRY["dimension"] % dimension
    ):
        raise ValueError("Choose an RT dimension >=16 dividing the native mesh")
    z = np.asarray(redshifts, dtype=float)
    if z.ndim != 1 or not len(z) or reference_z not in z or not np.all(np.diff(z) < 0):
        raise ValueError("Require descending coevals including the gas reference")
    maps = {a: np.empty((len(z),) + (dimension,) * 3) for a in panel.ARMS}
    records = []
    targets = np.empty(len(z))
    for i, epoch in enumerate(z.tolist()):
        pair = {}
        for a in panel.ARMS:
            s, c, pair[a] = _snapshot(root, seed, epoch, a, rows)
            maps[a][i] = _reduce(s, dimension)
            if epoch == reference_z and a == panel.ARMS[0]:
                gas = _reduce(c, dimension)
        panel.check_pair(*(pair[a] for a in panel.ARMS))
        if (
            records
            and pair["falling"]["ic_sha256"] != records[0]["falling"]["ic_sha256"]
        ):
            raise ValueError("Initial conditions changed between epochs")
        targets[i] = pair["falling"]["budget_target_mean"]
        records.append(pair)
    return {
        a: History(z, maps[a], gas, targets, reference_z) for a in panel.ARMS
    }, records


def _intervals(history, mode, exposure_myr, cosmo):
    z = history.redshifts
    if mode == "coeval":
        if (
            len(z) != 1
            or exposure_myr is None
            or not math.isfinite(exposure_myr)
            or exposure_myr <= 0
        ):
            raise ValueError(
                "A single coeval needs a positive explicit exposure in Myr"
            )
        yield 0, float(z[0]), float(z[0]), exposure_myr * 31557600e6
        return
    if mode not in MODES or exposure_myr is not None or len(z) < 2:
        raise ValueError("A history needs multiple nodes and the cosmological clock")
    if mode == "matched" and z[0] != panel.EPOCHS[0]:
        raise ValueError(
            "The matched history must begin at the first archived redshift"
        )
    for i in range(int(mode == "sfr"), len(z)):
        left, right = float(z[i - 1]) if i else STARTUP_Z, float(z[i])
        yield i, left, right, native_time_interval(left, right, cosmo)[0]


def _emission(history, mode, i, duration, cosmo, t_star):
    """Return integrated photons per mean cell, before absolute unit conversion."""
    s, z, target = history.sources, history.redshifts, history.targets
    if mode == "coeval":
        return s[i].copy()
    if i:

        def endpoint(j):
            return rate_from_nion(s[j], z[j], t_star=t_star, cosmo=cosmo)

        raw = (0.5 * duration) * (endpoint(i - 1) + endpoint(i))
        if mode == "sfr":
            return raw
    else:
        raw = s[0]
    # Only a box integral is differenced. A grid's n_ion can fall as sources
    # move across its faces. Subtracting fields or clipping would change Q.
    increment = target[i] - (target[i - 1] if i else 0.0)
    mean = float(raw.mean(dtype=np.longdouble))
    if increment < 0 or (mean == 0 and increment > 0):
        raise ValueError("Decreasing budget or missing support for emitted photons")
    return raw * (increment / mean if mean else 0.0)


def prepare(
    history,
    path,
    *,
    mode,
    box_len,
    substeps=1,
    exposure_myr=None,
    clumping=1.0,
    temperature=50000.0,
    evolving=False,
    validation=None,
):
    """Write a new physical C²-Ray input and an independently checkable step ledger.

    The RT rate is constant within each interval. Subdivision changes the
    chemistry clock and the midpoint gas density, never the interval budget.
    In evolving mode use each endpoint's 21cmFAST contrast for its entire
    matched interval, including the startup step. Only the cosmological
    dilution is evaluated at the interval midpoint. No gas is renormalized.

    Optional validation controls either split the chemistry clock while
    holding the endpoint maps fixed, or keep the matched startup and use
    the unscaled trapezoid of the two rate maps on subsequent intervals.
    """
    history = History(
        *(
            np.asarray(x, dtype=np.float64)
            for x in (
                history.redshifts,
                history.sources,
                history.capacity,
                history.targets,
            )
        ),
        history.reference_z,
    )
    z, s, c, targets = (
        history.redshifts,
        history.sources,
        history.capacity,
        history.targets,
    )
    if validation is not None and (not evolving or validation not in ("time", "rate")):
        raise ValueError("Unknown evolving history control")
    if evolving and (
        history.reference_z is not None
        or mode != "matched"
        or (substeps not in (2, 4) if validation == "time" else substeps != 1)
    ):
        raise ValueError("Invalid evolving gas control or substep count")
    if z.ndim != 1 or not len(z) or s.ndim != 4:
        raise ValueError("Invalid native source history")
    n = s.shape[-1]
    if (
        n < 16
        or s.shape != (len(z), n, n, n)
        or c.shape != (s.shape if evolving else s.shape[1:])
        or targets.shape != z.shape
        or not all(np.isfinite(x).all() for x in (s, c, z, targets))
        or np.any(c <= 0)
        or np.any(s < 0)
        or np.any(z < 0)
        or np.any(targets < 0)
        or not np.all(np.diff(z) < 0)
        or (not evolving and history.reference_z not in z)
        or not math.isfinite(box_len)
        or box_len <= 0
        or type(substeps) is not int
        or substeps < 1
    ):
        raise ValueError("Invalid native source history, gas, geometry or clock")
    if not np.allclose(
        s.mean(axis=(1, 2, 3), dtype=np.float64),
        targets,
        rtol=native.BUDGET_RTOL,
        atol=0,
    ):
        raise ValueError("Input mean budget does not match the flat reference")
    temperature, clumping = data.validate_physical_controls(temperature, clumping)
    cosmo, t_star = template()
    constants = data._constants()
    h0 = cosmo["hlittle"] * 3.2407e-18
    rho = 3 * h0**2 * cosmo["OMb"] / (8 * np.pi * constants["G"])
    nh = rho * (1 - cosmo["Y_He"]) / constants["m_p"]
    nhe = rho * cosmo["Y_He"] / (4 * constants["m_p"])
    nuclei = nh + nhe
    length = box_len * constants["cm_per_Mpc"]
    atoms = nuclei * (length / n) ** 3
    active = np.any(s > 0, axis=0)
    if not active.any():
        active[(n // 2,) * 3] = True
    positions = (np.argwhere(active) + 1).astype("<i4")
    intervals = list(_intervals(history, mode, exposure_myr, cosmo))
    first_z = intervals[0][1]
    initial = np.array([first_z, length / (1 + first_z), 100.0, 1e-6, 1e-6, 1e-12])
    steps, records = [], []
    elapsed, total = 0.0, 0.0
    for i, left, right, dt in intervals:
        emission_mode = "sfr" if validation == "rate" and i else mode
        count = _emission(history, emission_mode, i, dt, cosmo, t_star)
        luminosity = np.asarray(count[active], dtype=np.float64) * (atoms / dt)
        if not np.isfinite(luminosity).all() or np.any(luminosity < 0):
            raise ValueError("Invalid native luminosity")
        age = data._age(left, cosmo)

        def redshift(frac, left=left, right=right, age=age, dt=dt):
            if left == right or frac == 0:
                return left
            if frac == 1:
                return right
            return data._redshift(age + frac * dt, cosmo)

        duration = dt / substeps
        emitted = float(luminosity.sum(dtype=np.longdouble) * duration)
        for j in range(substeps):
            mid = redshift((j + 0.5) / substeps)
            proper = length / (1 + mid)
            steps.append((np.array([duration, mid, proper]), luminosity))
            records.append(
                {
                    "endpoint_index": i,
                    "endpoint": j + 1 == substeps,
                    "time_start_seconds": elapsed,
                    "time_end_seconds": elapsed + duration,
                    "dt_seconds": duration,
                    "redshift_start": redshift(j / substeps),
                    "redshift_end": redshift((j + 1) / substeps),
                    "redshift_density_evaluation": mid,
                    "proper_box_cm": proper,
                    "emitted_photons": emitted,
                    "source_rates_sha256": array_hash(luminosity),
                }
            )
            if evolving:
                records[-1]["total_nuclei"] = float(
                    c[i].sum(dtype=np.longdouble) * atoms
                )
            elapsed += duration
            total += emitted
        if emission_mode == "matched" and not math.isclose(
            total, targets[i] * atoms * n**3, rel_tol=2e-12
        ):
            raise ValueError("Cumulative emission differs from the flat budget")
    path = Path(path)
    data._write_binary(
        path,
        header=(n, len(steps), len(positions), 1),
        initial=initial,
        positions=positions,
        density=(np.repeat(c, substeps, axis=0) if validation == "time" else c)
        * nuclei,
        steps=steps,
        physical_controls=np.array([temperature, clumping]),
    )
    initial_gas = c[0] if evolving else c
    manifest = {
        "schema_version": 1,
        "mode": mode,
        "transport": "native",
        "portable_logging": True,
        "dimension": n,
        "box_len_cMpc": box_len,
        "input_sha256": replay.digest(path),
        "step_count": len(steps),
        "steps": records,
        "source_count": len(positions),
        "source_positions_sha256": array_hash(positions),
        "source_units": "escaped photons/s",
        "density_units": "proper H+He nuclei/cm^3",
        "source_sha256": array_hash(s),
        "capacity_sha256": array_hash(c),
        "mean_native_cell_nuclei": atoms,
        "initial_total_nuclei": float(initial_gas.sum(dtype=np.longdouble) * atoms),
        "total_emitted_photons": total,
        "reference_z": history.reference_z,
        "initial": initial.tolist(),
        "cosmology": cosmo,
        "physical_constants": constants,
        "t_STAR": t_star,
        "helium_number_fraction": nhe / nuclei,
        "h": cosmo["hlittle"],
        "omega_m": cosmo["OMm"],
        "omega_b": cosmo["OMb"],
        "thermal_evolution": True,
        "blackbody_temperature_K": temperature,
        "clumping_factor": float(np.float32(clumping)),
        "substeps": substeps,
        "exposure_myr": exposure_myr,
    }
    if validation:
        manifest["validation"] = validation
        if validation == "rate":
            manifest["mode"] = "matched_startup_then_sfr"
    if evolving:
        manifest["evolving_density"] = True
        manifest["density_time_sampling"] = (
            "Endpoint overdensity held over each interval with midpoint dilution"
        )
    return manifest
