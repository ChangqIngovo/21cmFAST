"""Paired field and Fourier audits of a held-out neutral-structure emulator.

All predictions are fixed before this module is called. Shells use the same
physical edges and mode sets as the L256 z20-to-3 comparison, including the
split shell straddling half-Nyquist. Each real Fourier mode counts once.
"""
from __future__ import annotations

from collections import defaultdict
import math
import numpy as np

PHYSICAL_KMAX = np.pi / 16
POWER_TOL = 0.01
LEDGER_TOL = 1e-10
LATE = 0.05
BANDS = ("previous_physical_band", "extended_half_nyquist", "upper_half_to_nyquist")


def _spectra(prediction, reference, atoms, box_len):
    n = len(atoms)
    k_fund = 2 * np.pi / box_len
    coord = np.fft.fftfreq(n) * n
    last = np.arange(n // 2 + 1)
    radius = np.sqrt(coord[:, None, None]**2 + coord[None, :, None]**2 + last[None, None, :]**2)
    mirror = np.full(last.size, 2)
    mirror[0] = 1
    if n % 2 == 0:
        mirror[-1] = 1
    multiplicities = np.broadcast_to(mirror, radius.shape)
    rho = atoms / np.mean(atoms)
    brightness = [rho * prediction, rho * reference]
    transforms = [np.fft.rfftn(b, norm="ortho") for b in brightness]
    floors = [max(float(64*np.finfo(float).eps**2 * b.size * np.mean(b*b)),
                  np.finfo(float).tiny) for b in brightness]
    neutral_norm = float(atoms.size * np.mean(rho*rho))
    edges = (0., min(PHYSICAL_KMAX / k_fund, n / 4), n / 4, n / 2)
    bands = {}
    for name, lo, hi in zip(BANDS, edges[:-1], edges[1:]):
        select = (radius >= lo) & (radius < hi) & (radius > 0)
        if not np.any(select):
            continue
        r = radius[select]
        ids = np.floor(r + .5).astype(np.int32)
        weights = multiplicities[select]
        counts = np.bincount(ids, weights=weights)
        occupied = np.flatnonzero(counts)
        def means(values):
            sums = np.bincount(ids, weights=weights*values)
            return sums[occupied] / counts[occupied]
        p, t = (ft[select] for ft in transforms)
        pp, tt, pt = means(abs(p)**2), means(abs(t)**2), means((p*t.conj()).real)
        kvals = means(r) * k_fund
        residual_rms = np.sqrt(np.sum(weights * abs(p-t)**2)/neutral_norm)
        shells = []
        for i, idx in enumerate(occupied):
            supported = tt[i] > floors[1]
            corr = None
            if supported and pp[i] > floors[0]:
                corr = float(np.clip(pt[i] / (np.sqrt(pp[i])*np.sqrt(tt[i])), -1., 1.))
            shells.append(dict(shell=int(idx), modes=int(counts[idx]), k_cMpc_inv=float(kvals[i]),
                               signed_error=float(pp[i]/tt[i]-1) if supported else None,
                               cross_r=corr))
        errors = [abs(s["signed_error"]) for s in shells if s["signed_error"] is not None]
        correlations = [s["cross_r"] for s in shells if s["cross_r"] is not None]
        bands[name] = dict(shells=shells, defined=len(errors), undefined=len(shells)-len(errors),
                           above_one_percent=sum(e > POWER_TOL for e in errors),
                           mean_abs_error=float(np.mean(errors)) if errors else None,
                           max_abs_error=max(errors, default=None),
                           minimum_cross_r=min(correlations, default=None),
                           complex_residual_rms_over_neutral_rms=float(residual_rms))
    return bands


def _cube(array, shape, name, fraction=False):
    a = np.asarray(array, dtype=float)
    if a.shape != shape or not np.isfinite(a).all():
        raise ValueError(f"Invalid {name}")
    if fraction and (a.min() < 0 or a.max() > 1):
        raise ValueError(f"{name} outside [0, 1]")
    return a


def score_snapshot(source, capacity, teacher_xHI, prediction_xHI, *, box_len,
                   unabsorbed_photons, predicted_xHII=None):
    """Score a frozen estimate using native counts, an independent reservoir and teacher."""
    shape = np.shape(capacity)
    if (len(shape) != 3 or len(set(shape)) != 1 or min(shape) < 8
            or not math.isfinite(box_len) or box_len <= 0):
        raise ValueError("Expected a cubic N>=8 grid and positive physical box length")
    atoms = _cube(capacity, shape, "capacity")
    s = _cube(source, shape, "source")
    if atoms.min() <= 0 or s.min() < 0:
        raise ValueError("Capacity must be positive and photon sources nonnegative")
    t = _cube(teacher_xHI, shape, "teacher_xHI", True)
    p = _cube(prediction_xHI, shape, "prediction_xHI", True)
    ion = 1.-p if predicted_xHII is None else _cube(predicted_xHII, shape, "predicted_xHII", True)
    if predicted_xHII is not None and not np.array_equal(p, 1.-ion):
        raise ValueError("Saved xHI and xHII fields are inconsistent")
    if np.ndim(unabsorbed_photons) != 0 or not np.isfinite(unabsorbed_photons) or unabsorbed_photons < 0:
        raise ValueError("Supply a finite nonnegative predicted unabsorbed photon count")
    emitted = np.sum(s, dtype=np.longdouble)
    absorbed = np.sum(np.multiply(atoms, ion, dtype=np.longdouble))
    residual = abs(emitted - absorbed - np.longdouble(unabsorbed_photons))
    relative = float(residual/max(emitted, np.longdouble(np.finfo(float).tiny)))
    # Volume vs mass weighting is deliberate: brightness is rho*xHI; MAE is
    # computed over cells, independently of their density.
    total_atoms = np.sum(atoms, dtype=np.longdouble)
    def mass(field):
        return float(np.sum(atoms*field, dtype=np.longdouble)/total_atoms)
    tq, pq = mass(t), mass(p)
    late = tq <= LATE
    phase = "late" if late else "active_or_early"
    mae = float(np.mean(abs(p-t)))
    ti, pi = (t >= .5), (p >= .5)
    union = int(np.count_nonzero(ti | pi))
    intersection = int(np.count_nonzero(ti & pi))
    sat_p, sat_t = not np.any(p), not np.any(t)
    bands = _spectra(p, t, atoms, box_len)
    old = bands.get(BANDS[0])
    if not old:
        raise ValueError("No nonzero Fourier modes in the physical reference band")
    resolved = old["defined"] > 0 and not old["undefined"]
    checks = dict(photon_ledger=relative <= LEDGER_TOL, exact_saturation=sat_t == sat_p,
                  neutral_phase_presence=bool(ti.any()) == bool(pi.any()),
                  field_MAE=mae <= (.01 if late else .03), mass_error=abs(tq-pq) <= (.002 if late else .005))
    if late:
        checks["late_absolute_brightness"] = old["complex_residual_rms_over_neutral_rms"] <= POWER_TOL
    else:
        checks["active_mean_low_k"] = bool(resolved and old["mean_abs_error"] <= POWER_TOL)
        checks["every_active_low_k_shell"] = bool(resolved and old["max_abs_error"] <= POWER_TOL)
    return dict(passed=all(checks.values()), checks=checks, phase=phase, MAE=mae,
                teacher_xHI_mass=tq, prediction_xHI_mass=pq, delta_Q_mass=tq-pq,
                teacher_xHI_volume=float(t.mean()), prediction_xHI_volume=float(p.mean()),
                relative_photon_residual=relative, missed_saturation=sat_t and not sat_p,
                false_saturation=sat_p and not sat_t, teacher_saturated=sat_t,
                phase_disagreement=float(np.mean(ti != pi)),
                neutral_iou=intersection/union if union else None,
                low_k_residual_rms=old["complex_residual_rms_over_neutral_rms"],
                minimum_defined_low_k_cross_correlation=old["minimum_cross_r"],
                max_active_low_k_error=old["max_abs_error"] if not late else None,
                bands=bands, dimension=shape[0], box_len_cMpc=float(box_len))


def _metrics(rows, field):
    metrics = [r[field] for r in rows]
    active = [m for m in metrics if m["phase"] == "active_or_early"]
    late = [m for m in metrics if m["phase"] == "late"]
    bands = {}
    for name in BANDS:
        measured = [m["bands"][name] for m in active if name in m["bands"]]
        worst = [b["max_abs_error"] for b in measured if b["max_abs_error"] is not None]
        bands[name] = dict(defined=sum(b["defined"] for b in measured), undefined=sum(b["undefined"] for b in measured),
                           above_one_percent=sum(b["above_one_percent"] for b in measured),
                           worst=max(worst, default=None))
    resolved = [b for name,b in bands.items() if name != BANDS[2] and b["defined"]+b["undefined"] > 0]
    failed = [dict(seed=int(r["seed"]), redshift=float(r["redshift"]),
                   checks=[k for k,v in r[field]["checks"].items() if not v])
              for r in rows if not r[field]["passed"]]
    def maxima(values):
        return max((v for v in values if v is not None), default=None)
    return dict(passed=bool(metrics) and not failed, snapshots=len(metrics), active=len(active),
                late=len(late), missed_saturation=sum(m["missed_saturation"] for m in metrics),
                false_saturation=sum(m["false_saturation"] for m in metrics), failed=failed,
                max_MAE=maxima(m["MAE"] for m in metrics),
                max_abs_delta_Q_mass=maxima(abs(m["delta_Q_mass"]) for m in metrics),
                max_relative_photon_residual=maxima(m["relative_photon_residual"] for m in metrics),
                worst_active_low_k_error=maxima(m["max_active_low_k_error"] for m in active),
                max_late_low_k_absolute_rms=maxima(m["low_k_residual_rms"] for m in late),
                minimum_defined_low_k_cross_r=min((m["minimum_defined_low_k_cross_correlation"]
                    for m in metrics if m["minimum_defined_low_k_cross_correlation"] is not None),default=None),
                diagnostic_every_active_shell_to_half_nyquist=bool(resolved) and all(
                    b["defined"] and not b["above_one_percent"] and not b["undefined"] for b in resolved),
                active_shells_by_band=bands)


def summarize_snapshots(rows, *, expected_pairs=None):
    """Check paired coverage and late-neutral spatial improvements for each seed.

    Pass all expected (seed, redshift) pairs from the predeclared split for a
    release decision. Without that information the report describes the rows
    provided and cannot certify coverage.
    """
    rows = list(rows)
    keys = {(int(r["seed"]), float(r["redshift"])) for r in rows}
    if len(keys) != len(rows):
        raise ValueError("Duplicate evaluated (seed, redshift)")
    for r in rows:
        b,c = r["baseline"],r["candidate"]
        for key in ("teacher_xHI_mass","teacher_xHI_volume","teacher_saturated","dimension","box_len_cMpc"):
            if b[key] != c[key]:
                raise ValueError("Baseline and candidate must use the same snapshot")
    expected = None if expected_pairs is None else set((int(s), float(z)) for s,z in expected_pairs)
    coverage = expected is not None and bool(expected) and keys == expected
    by_seed = defaultdict(list)
    for r in rows:
        by_seed[int(r["seed"])].append(r)
    late_structure = {}
    for seed, case in sorted(by_seed.items()):
        hard = [r for r in case if 0 < r["candidate"]["teacher_xHI_mass"] <= .2]
        saturated = any(r["candidate"]["teacher_saturated"] for r in case)
        detail = {}
        for m in ("MAE", "phase_disagreement","low_k_residual_rms"):
            if hard:
                b,c = (float(np.mean([r[v][m] for r in hard])) for v in ("baseline","candidate"))
                detail[m] = dict(baseline=b, candidate=c, no_regression=bool(c <= b + 64*np.finfo(float).eps))
        late_structure[str(seed)] = dict(hard_snapshots=len(hard), saturated_measured=saturated,
             means=detail, passed=bool(hard) and saturated and all(x["no_regression"] for x in detail.values()))
    candidate = _metrics(rows, "candidate")
    passed = coverage and candidate["passed"] and all(r["passed"] for r in late_structure.values())
    return dict(passed=bool(passed), expected_coverage_verified=coverage,
                missing=sorted(expected-keys) if expected is not None else None,
                unexpected=sorted(keys-expected) if expected is not None else None,
                baseline=_metrics(rows,"baseline"), candidate=candidate,
                late_structure_by_seed=late_structure)
