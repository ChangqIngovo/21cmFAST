"""Audit the archived matched v1 luminosities, independently of the input writer."""

import itertools
import math
from pathlib import Path

import numpy as np

from research.c2ray_teacher import data
from research.pc_evolution.native_history import array_hash, native_hubble
from research.pc_transfer_emulator.native_replay import replay

from . import c2ray_inputs as inputs


def _check(label, actual, expected):
    if not np.isfinite(actual).all() or not np.allclose(
        actual, expected, rtol=2e-12, atol=0
    ):
        raise ValueError(f"Source audit mismatch in {label}")


def _tv(a, b):
    """Total variation of normalized spatial distributions, undefined for empty maps."""
    x, y = a.sum(), b.sum()
    return float(0.5 * np.abs(a / x - b / y).sum()) if x and y else None


def _correlation(a, b):
    if not np.ptp(a) or not np.ptp(b):
        return None
    return float(np.corrcoef(a.ravel(), b.ravel())[0, 1])


def _read_rates(path, manifest, sources, gas):
    n = sources.shape[-1]
    active = np.any(sources > 0, axis=0)
    if not active.any():  # The driver requires one dark placeholder.
        active[(n // 2,) * 3] = True
    count = int(active.sum())
    with path.open("rb") as stream:

        def read(size, dtype="<f8"):
            a = np.fromfile(stream, dtype, size)
            if a.size != size:
                raise ValueError("Truncated native source input")
            return a

        if stream.read(8) != data.PHYSICS_MAGIC or read(4, "<i4").tolist() != [
            n,
            len(sources),
            count,
            1,
        ]:
            raise ValueError("Incorrect native source header")
        _check("initial state", read(6), manifest["initial"])
        _check(
            "physical controls",
            read(2),
            [manifest["blackbody_temperature_K"], manifest["clumping_factor"]],
        )
        positions = read(3 * count, "<i4").reshape(count, 3)
        if (
            count != manifest["source_count"]
            or array_hash(positions) != manifest["source_positions_sha256"]
            or not np.array_equal(positions, np.argwhere(active) + 1)
        ):
            raise ValueError("Incorrect or duplicated native source positions")

        def check_gas(c, length):
            nuclei = read(n**3).reshape((n,) * 3, order="F") * (length / n) ** 3
            _check("gas nuclei", nuclei, c * manifest["mean_native_cell_nuclei"])

        check_gas(gas[0], manifest["initial"][1])
        for step, capacity in zip(manifest["steps"], gas, strict=True):
            clock = read(3)
            check_gas(capacity, step["proper_box_cm"])
            rates = read(count)
            if (
                not np.isfinite(rates).all()
                or (rates < 0).any()
                or array_hash(rates) != step["source_rates_sha256"]
            ):
                raise ValueError("Invalid native luminosities")
            grid = np.zeros_like(active, dtype=float)
            grid[tuple(positions.T - 1)] = rates
            yield clock, grid
        if stream.read(1) or replay.digest(path) != manifest["input_sha256"]:
            raise ValueError("Unexpected bytes or changed input digest")


def source_audit(path, manifest, history):
    """Compare driver photons with the matched target and the unscaled rate integral.

    L-INTEGRAL n_ion is per mean-density cell. Use N_b0 = No + He_No
    (Constants.h), without a second overdensity factor. EmissivityFields.c
    gives the weighted SFRD prescription. The matched yields can change with
    epoch, so this comparison tests neither a galaxy population nor absorption.
    """
    m = manifest
    z, s, t = (
        np.asarray(x, dtype=float)
        for x in (history.redshifts, history.sources, history.targets)
    )
    n = m["dimension"]
    cosmo, star = inputs.template()
    constants = data._constants()
    if (
        m["schema_version"] != 1
        or m["mode"] != "matched"
        or not m["evolving_density"]
        or m["substeps"] != 1
        or m["cosmology"] != cosmo
        or m["t_STAR"] != star
        or m["physical_constants"] != constants
        or m["source_units"] != "escaped photons/s"
        or z.ndim != 1
        or len(z) < 2
        or z[0] != inputs.panel.EPOCHS[0]
        or z[-1] < 0
        or not (np.diff(z) < 0).all()
        or m["step_count"] != len(z)
        or len(m["steps"]) != len(z)
        or n < 16
        or s.shape != (len(z), n, n, n)
        or t.shape != z.shape
        or not np.isfinite(s).all()
        or (s < 0).any()
        or array_hash(s) != m["source_sha256"]
        or not np.isfinite(t).all()
        or (np.diff(t) < 0).any()
        or not np.allclose(
            s.mean(axis=(1, 2, 3)), t, rtol=inputs.native.BUDGET_RTOL, atol=0
        )
    ):
        raise ValueError("Expected archived v1 matched evolving source history")

    length = m["box_len_cMpc"] * constants["cm_per_Mpc"]
    rho = (
        3
        * (cosmo["hlittle"] * 3.2407e-18) ** 2
        * cosmo["OMb"]
        / (8 * math.pi * constants["G"])
    )
    cell = rho * (1 - 0.75 * cosmo["Y_He"]) * (length / n) ** 3 / constants["m_p"]
    _check("mean H+He nuclei", m["mean_native_cell_nuclei"], cell)
    _check(
        "startup clock",
        m["initial"][:2],
        [inputs.STARTUP_Z, length / (1 + inputs.STARTUP_Z)],
    )
    rows = []
    accumulated = np.zeros_like(s[0])
    previous = None
    elapsed = 0.0
    matched_sum = rate_sum = 0.0
    frames = _read_rates(Path(path), m, s, np.asarray(history.capacity, dtype=float))
    for i, (record, (clock, rates)) in enumerate(zip(m["steps"], frames, strict=True)):
        start, end = z[i - 1] if i else inputs.STARTUP_Z, z[i]
        # Analytic age difference cross-checks the writer's dtdz quadrature.
        a, b = data._age(start, cosmo), data._age(end, cosmo)
        dt, mid = b - a, data._redshift((a + b) / 2, cosmo)
        _check("binary clock", clock, [dt, mid, length / (1 + mid)])
        _check(
            "interval",
            [
                record["endpoint_index"],
                record["endpoint"],
                record["redshift_start"],
                record["redshift_end"],
                record["time_start_seconds"],
                record["time_end_seconds"],
            ],
            [i, 1, start, end, elapsed, elapsed + dt],
        )
        _check(
            "interval clock",
            [
                record["dt_seconds"],
                record["redshift_density_evaluation"],
                record["proper_box_cm"],
            ],
            clock,
        )
        elapsed += dt
        photons = rates * clock[0]
        emitted = float(photons.sum())
        target = float((t[i] - (t[i - 1] if i else 0)) * n**3 * cell)
        _check("photon increment", [emitted, record["emitted_photons"]], target)
        rate = s[i] * (native_hubble(end, cosmo) / star)
        raw = s[0] if i == 0 else (previous + rate) * (dt / 2)
        previous = rate
        norm = float(raw.sum())
        _check("spatial distribution", photons, raw * (target / norm if norm else 0))
        sfr = norm * cell if i else None
        if i:
            matched_sum += emitted
            rate_sum += sfr
        accumulated += photons / cell
        rows.append(
            {
                "step": i + 1,
                "startup": i == 0,
                "redshift_end": float(end),
                "archived_photons": emitted,
                "target_photons": target,
                "sfr_photons": sfr,
                "archived_over_sfr": emitted / sfr if sfr else None,
                "cumulative_after_startup_ratio": matched_sum / rate_sum
                if rate_sum
                else None,
                "interval_shape_tv": _tv(photons, raw),
                "cumulative_coeval_tv": _tv(accumulated, s[i]),
                "cumulative_coeval_r": _correlation(accumulated, s[i]),
            }
        )
    archived = math.fsum(r["archived_photons"] for r in rows[1:])
    sfr = math.fsum(r["sfr_photons"] for r in rows[1:])
    _check(
        "total photons",
        m["total_emitted_photons"],
        rows[0]["archived_photons"] + archived,
    )

    def peak(key):
        return max((r[key] for r in rows if r[key] is not None), default=None)

    return {
        "summary": {
            "startup_photons": rows[0]["archived_photons"],
            "archived_post_startup_photons": archived,
            "sfr_post_startup_photons": sfr,
            "archived_over_sfr_post_startup": archived / sfr if sfr else None,
            "archived_over_sfr_to_z6p5": next(
                (
                    r["cumulative_after_startup_ratio"]
                    for r in rows
                    if r["redshift_end"] == 6.5
                ),
                None,
            ),
            "max_interval_shape_tv": peak("interval_shape_tv"),
            "max_cumulative_coeval_tv": peak("cumulative_coeval_tv"),
            "final_cumulative_coeval_tv": rows[-1]["cumulative_coeval_tv"],
            "final_cumulative_coeval_r": rows[-1]["cumulative_coeval_r"],
        },
        "steps": rows,
    }


def archived_means():
    """Cross-check the separate 128³ budget archive without synthesizing fields."""
    cosmo, star = inputs.template()
    for seed in inputs.panel.SEEDS:
        rows = inputs.audit_rows(seed)
        for arm in inputs.panel.ARMS:
            sfr = 0.0
            epochs = inputs.panel.EPOCHS
            start = float(rows[epochs[0], "original_flat"]["mean_source"])
            for old, new in itertools.pairwise(epochs):
                rates = [
                    float(rows[z, "matched_" + arm]["mean_source"])
                    * native_hubble(z, cosmo)
                    / star
                    for z in (old, new)
                ]
                sfr += sum(rates) * (data._age(new, cosmo) - data._age(old, cosmo)) / 2
                matched = float(rows[new, "original_flat"]["mean_source"]) - start
                yield seed, arm, new, matched, sfr, matched / sfr if sfr else None


if __name__ == "__main__":
    print(
        "seed arm redshift inventory_increment_per_nucleus SFR_integral_per_nucleus ratio"
    )
    for entry in archived_means():
        print(*entry)
