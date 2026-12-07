"""Replay archived coevals through the compiled native global-budget C path."""
import fcntl
import hashlib
import json
import math
import os
import subprocess
import sys
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from research.pc_transfer_emulator.native_replay import replay as stock


STOCK_FIELD_ATOL = 8. * np.finfo(np.float32).eps.item()


class RegenerationMismatch(ValueError):
    """The full coeval ran or supplied an IC but a specific comparison differed."""

    def __init__(self, field, expected, actual):
        self.details = dict(field=field, expected_sha256=expected, observed_sha256=actual)
        super().__init__(f"Regenerated {field} SHA256 differs from the archive")


def _digest_array(array):
    return hashlib.sha256(np.ascontiguousarray(array)).hexdigest()


def _audit_digest(record):
    return hashlib.sha256(json.dumps(record, sort_keys=True, allow_nan=False).encode()).hexdigest()


def _verify_build(work):
    from py21cmfast import c_21cmfast

    directory = work / "build" / "native_build"
    manifest = json.loads((directory / "build_manifest.json").read_text())
    extension = Path(c_21cmfast.__file__).resolve()
    if extension != (directory / "source" / manifest["extension"]).resolve():
        raise ValueError(f"Expected the campaign's isolated native CFFI module, got {extension}")
    binary_sha = stock.digest(extension)
    if binary_sha != manifest["extension_sha256"]:
        raise ValueError("Native CFFI file differs from its build manifest")
    return binary_sha


def _base_inputs(identity):
    from py21cmfast.input_serialization import deserialize_inputs
    from py21cmfast.wrapper.inputs import InputParameters
    from research.pc_analytic.campaign import native_inputs_for_seed

    if identity["native_template_sha256"] != stock.TEMPLATE_SHA or stock.digest(stock.TEMPLATE) != stock.TEMPLATE_SHA:
        raise ValueError("Archived native template identity changed")
    template = json.loads(stock.TEMPLATE.read_text())
    overrides = identity.get("astro_overrides", {})
    if set(overrides) - {"F_ESC10_ACG", "ALPHA_ESC", "POP2_ION"}:
        raise ValueError(f"Unexpected escape-fraction control parameters: {list(overrides)}")
    template["astro_params"].update(overrides)
    raw = native_inputs_for_seed(template, identity["geometry"], identity["seed"])
    pars = deserialize_inputs({k: v for k, v in raw.items() if k not in {"node_redshifts", "random_seed"}}, safe=True)
    return InputParameters(**pars, random_seed=raw["random_seed"], node_redshifts=raw["node_redshifts"])


def _native_audit(box):
    return {key: float(getattr(box, key)) for key in (
        "pc_photons", "pc_ionized_atoms", "pc_remaining_photons", "pc_budget_residual",
        "pc_recombinations", "pc_xray_ionized_atoms", "pc_amplitude_low", "pc_amplitude_high",
        "pc_boundary_weight", "pc_count_tolerance",
    )} | {"pc_status": int(box.pc_status), "pc_evaluations": int(box.pc_evaluations)}


def audit_field(source, capacity, xhi, audit):
    """Audit the delivered float field and the explicit C reservoir in mean-cell units."""
    if (source.shape != xhi.shape or capacity.shape != xhi.shape
            or not np.isfinite(xhi).all() or np.any((xhi < 0) | (xhi > 1))
            or not np.isfinite(source).all() or np.any(source < 0)
            or not np.isfinite(capacity).all() or np.any(capacity <= 0)):
        raise ValueError("Invalid native photon or absorber field")
    emitted = float(np.sum(source, dtype=np.longdouble))
    atoms = float(np.sum(capacity, dtype=np.longdouble))
    used = float(np.sum(capacity * (1 - xhi.astype(np.float64)), dtype=np.longdouble))
    unused = audit["pc_remaining_photons"]
    if (audit["pc_status"] not in (1, 2, 3) or audit["pc_evaluations"] < 1
            or not all(map(math.isfinite, audit.values())) or unused < 0
            or audit["pc_recombinations"] or audit["pc_xray_ionized_atoms"]):
        raise ValueError(f"Inactive global-budget path or unsupported C diagnostics: {audit}")
    # The stored map and the archived source are float32. The two reductions of
    # these SAME arrays (native double loop and independent widened sum) agree
    # to floating-summation accuracy independently of the solver's fit tolerance.
    budget = min(emitted, atoms)
    scale = max(1., emitted, used)
    if max(abs(audit["pc_photons"] - emitted), abs(audit["pc_ionized_atoms"] - used),
           abs(emitted - used - unused), abs(audit["pc_budget_residual"])) > 1.e-9 * scale:
        raise ValueError("Native C diagnostics disagree with an independent delivered-field photon count")
    return dict(audit, emitted=emitted, total_capacity=atoms, delivered_ionized_atoms=used,
                expected_closed_ionized_atoms=budget, ionization_error_per_atom=(used-budget)/atoms,
                relative_ledger=abs(emitted-used-unused) / (emitted or 1.),
                unresolved_below_saturation=max(0., budget-used))


def _regenerate(inputs, z, receipt, folder, corrected):
    from py21cmfast.drivers.coeval import generate_coeval
    from py21cmfast.drivers.single_field import compute_initial_conditions
    from py21cmfast.io.caching import OutputCache

    if corrected:
        inputs = inputs.evolve_input_structs(PHOTON_CONS_TYPE="global-budget")
    cache = OutputCache(folder)
    ic = compute_initial_conditions(inputs=inputs, regenerate=True, write=False, cache=cache)
    ic_sha = _digest_array(ic.get("hires_density"))
    if ic_sha != receipt["initial_density_sha256"]:
        raise RegenerationMismatch("hires_density", receipt["initial_density_sha256"], ic_sha)
    result = None
    for coeval, requested in generate_coeval(inputs=inputs, initial_conditions=ic, out_redshifts=[z],
                                             regenerate=True, write=False, cache=cache, progressbar=False):
        if not requested:
            continue
        if float(coeval.redshift) != z or result is not None:
            raise ValueError("Unexpected native coeval in single-snapshot replay")
        box = coeval.ionized_box
        x = np.array(box.get("neutral_fraction"), dtype="<f4", copy=True)
        s = np.asarray(coeval.emissivity_fields.get("n_ion"), dtype="<f4")
        c = 1. + np.asarray(coeval.perturbed_field.get("density"), dtype="<f8")
        hashes = stock.fingerprint(dict(x=x, s=s, c=c))
        for k in ("s", "c") if corrected else ("x", "s", "c"):
            if hashes[k] != receipt["array_sha256"][k]:
                raise RegenerationMismatch(k, receipt["array_sha256"][k], hashes[k])
        result = x, audit_field(s, c, x, _native_audit(box)) if corrected else {}
    if result is None:
        raise ValueError("No requested native coeval was generated")
    return result


@contextmanager
def archived_state(config, src, cap, z):
    """Keep the native ABI buffers alive while evaluating a feedback-free ACG coeval."""
    shape = (config.grid,) * 3
    if (cap.shape != shape or src.shape != shape or src.dtype != np.float32
            or not np.isfinite(src).all() or not np.isfinite(cap).all()
            or np.any(src < 0) or np.any(cap <= 0)):
        raise ValueError("Invalid native archived photon or absorber grid")
    src = np.ascontiguousarray(src)
    delta = np.ascontiguousarray(cap - 1., dtype="f4")
    if not np.array_equal(1. + delta.astype("f8"), cap):
        raise ValueError("Cannot recover native float32 density from the archived capacity")
    density, _ = config.box("PerturbedField")
    source, _ = config.box("EmissivityFields")
    density_buffer = config.ffi.from_buffer("float[]", delta)
    source_buffer = config.ffi.from_buffer("float[]", src)
    density.density, source.n_ion = density_buffer, source_buffer
    source.log10_mturn_acg_ave = math.log10(max(config.c.atomic_cooling_threshold(z),
                                                config.astro.M_TURN_STELLAR_FEEDBACK))
    ic, _ = config.box("InitialConditions")
    yield ic, density, source


def fixed_grid_pair(archive, receipt, library, headers, tables, template, z, mode="global-budget", threads=1):
    """Run native stock and calibrated ES on byte-verified cumulative source and density."""
    from tools.validate_lagrangian_slope import Native

    identity = receipt["identity"]
    if type(threads) is not int or not 1 <= threads <= 32:
        raise ValueError("Use one to 32 native correction threads")
    geometry = identity["geometry"]
    grid = geometry["dimension"]
    if (not isinstance(grid, int) or geometry != dict(dimension=grid, highres_dimension=3*grid,
            box_len=256., threads=1) or identity["native_template_sha256"] != stock.TEMPLATE_SHA
            or stock.digest(template) != stock.TEMPLATE_SHA or stock.digest(archive) != receipt["archive_sha256"]
            or receipt["z"] != z):
        raise ValueError("Fixed-grid input geometry, template, redshift or archive hash differs")
    with np.load(archive, allow_pickle=False) as source:
        fields = {k: source[k] for k in stock.DTYPES}
    if (any(v.shape != (grid, grid, grid) or v.dtype != np.dtype(stock.DTYPES[k])
            or not np.isfinite(v).all() for k, v in fields.items())
            or stock.fingerprint(fields) != receipt["array_sha256"]):
        raise ValueError("Fixed-grid array dtype, shape, finiteness or hash differs from receipt")
    src, cap, target = (fields[k] for k in ("s", "c", "x"))
    if np.any((target < 0) | (target > 1)):
        raise ValueError("Archived neutral fraction outside the physical range")
    config = Native(library, grid, headers, template, tables)
    adjustments = identity.get("astro_overrides", {})
    if set(adjustments) - {"F_ESC10_ACG", "ALPHA_ESC", "POP2_ION"}:
        raise ValueError("Unsupported archived astrophysical override")
    for name, value in adjustments.items():
        if not math.isfinite(value):
            raise ValueError(f"Non-finite archived {name}")
        setattr(config.astro, name, 10.**value if name == "F_ESC10_ACG" else value)
    with archived_state(config, src, cap, z) as (ic, density, source):
        _, stock_xhi = config.ionize(ic, density, source, z, 0)
        diff = float(np.max(np.abs(stock_xhi.astype("f8") - target)))
        if not np.isfinite(diff) or diff > STOCK_FIELD_ATOL:
            raise ValueError(f"Fixed-grid stock check failed: maximum absolute xHI error {diff:g}")
        # Keep the archived stock replay single-threaded. The correction acts on
        # its verified input arrays and may use the full worker allocation.
        config.params[0].N_THREADS = threads
        native_modes = {"global-budget": 4, "continuous-budget": 5}
        candidate, x = config.ionize(ic, density, source, z, native_modes[mode])
    metrics = audit_field(src, cap, x, _native_audit(candidate))
    return x, dict(metrics, correction_threads=threads, stock_xhi_sha256=_digest_array(stock_xhi),
                   max_abs_stock_xhi_difference=diff, stock_xhi_absolute_tolerance=STOCK_FIELD_ATOL)


def _archive_worker(request, stage):
    # The previous wrapper call can own C global interpolation tables. A fresh
    # interpreter gives the ABI validation its own native state for each replay.
    req = json.loads(request.read_text())
    build = Path(req["build"])
    manifest = json.loads((build/"build_manifest.json").read_text())
    library = (build/"source"/manifest["extension"]).resolve()
    if stock.digest(library) != req["binary_sha256"]:
        raise ValueError("Fixed-grid native library differs from the verified build")
    pkg = build/"source"/"src"/"py21cmfast"
    x, metrics = fixed_grid_pair(Path(req["archive"]), req["receipt"], library, pkg/"src",
                                 pkg/"_data", stock.TEMPLATE, req["receipt"]["z"], req["mode"], req["threads"])
    np.save(stage/"fixed.npy", x, allow_pickle=False)
    (stage/"fixed.json").write_text(json.dumps(metrics, allow_nan=False))


def _fixed_grid_fallback(work, stage, archive, receipt, binary_sha, mode="global-budget", threads=1):
    request = stage/"request.json"
    request.write_text(json.dumps(dict(archive=str(archive.resolve()), receipt=receipt, mode=mode, threads=threads,
                                       build=str(work/"build"/"native_build"), binary_sha256=binary_sha)))
    subprocess.run([sys.executable, "-m", __spec__.name, str(request), str(stage)], check=True)
    return np.load(stage/"fixed.npy", allow_pickle=False), json.loads((stage/"fixed.json").read_text())


def continuous_on_archive(work, archive, receipt, threads):
    """Apply the continuous ES closure to the exact same archived sources and absorbers."""
    binary_sha = _verify_build(work)
    with TemporaryDirectory(dir=work) as tmp:
        field, audit = _fixed_grid_fallback(work, Path(tmp), archive, receipt, binary_sha,
                                            mode="continuous-budget", threads=threads)
    return field, dict(audit, evidence_mode="archived_source_density", photon_cons_type="continuous-budget",
                       archive_sha256=receipt["archive_sha256"], native_binary_sha256=binary_sha,
                       xhi_sha256=_digest_array(field))


def evaluate(archive, receipt, *, z, seed, work, allow_archive_fallback=True):
    """Return a corrected native xHI grid and its verified accounting diagnostics.

    The original and matched source archives both use the stock replay receipt
    format. On a regenerated hash mismatch, the fallback reuses the exact saved
    source and density in native C and compares the delivered stock field cell by cell.
    """
    work, archive = Path(work).resolve(), Path(archive)
    identity = receipt["identity"]
    if (receipt["z"] != z or identity["seed"] != seed or receipt["archive_sha256"] != stock.digest(archive)):
        raise ValueError(f"Archive or native run identity mismatch: {archive}")
    binary_sha = _verify_build(work)
    key = dict(archive_sha256=receipt["archive_sha256"], native_input_identity_sha256=_audit_digest(identity),
               native_binary_sha256=binary_sha,
               initial_density_sha256=receipt["initial_density_sha256"], source_sha256=receipt["array_sha256"]["s"],
               capacity_sha256=receipt["array_sha256"]["c"], seed=seed, z=z, photon_cons_type="global-budget")
    directory = work / "native_corrected" / f"seed{seed}" / f"z{z:g}"
    directory.mkdir(parents=True, exist_ok=True)
    dest = directory / _audit_digest([key["archive_sha256"], key["native_input_identity_sha256"]])
    with dest.with_suffix(".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if dest.exists():
            record = json.loads((dest / "audit.json").read_text())
            x = np.load(dest / "xhi.npy", allow_pickle=False)
            audit_hash = record.pop("audit_sha256", None)
            if (audit_hash != _audit_digest(record) or any(record[k] != v for k, v in key.items())
                    or record["xhi_sha256"] != _digest_array(x)
                    or record.get("archived_stock_xhi_sha256", record["stock_xhi_sha256"]) != receipt["array_sha256"]["x"]):
                raise ValueError(f"Different or damaged native global-budget cache at {dest}")
            if not allow_archive_fallback and record.get("evidence_mode") == "archived_source_density":
                raise ValueError("Strict regeneration requested for an archived-field cache entry")
            record["audit_sha256"] = audit_hash
            return x, record
        with TemporaryDirectory(dir=directory, prefix=".building-") as d:
            stage = Path(d)
            inputs = _base_inputs(identity)
            try:
                with TemporaryDirectory(dir=stage) as cache:
                    replay, _ = _regenerate(inputs, z, receipt, Path(cache), corrected=False)
                with TemporaryDirectory(dir=stage) as cache:
                    x, metrics = _regenerate(inputs, z, receipt, Path(cache), corrected=True)
                metrics.update(evidence_mode="exact_regeneration", stock_xhi_sha256=_digest_array(replay),
                               max_abs_stock_xhi_difference=0., stock_xhi_absolute_tolerance=0.)
            except RegenerationMismatch as exc:
                if not allow_archive_fallback:
                    raise
                x, metrics = _fixed_grid_fallback(work, stage, archive, receipt, binary_sha)
                metrics.update(evidence_mode="archived_source_density", regeneration_mismatch=exc.details)
            record = dict(**key, **metrics, xhi_sha256=_digest_array(x), archived_stock_xhi_sha256=receipt["array_sha256"]["x"])
            record["audit_sha256"] = _audit_digest(record)
            published = stage / "data"
            published.mkdir()
            np.save(published / "xhi.npy", x, allow_pickle=False)
            (published / "audit.json").write_text(json.dumps(record, allow_nan=False, indent=2) + "\n")
            os.rename(published, dest)
            return x, record


if __name__ == "__main__":
    _archive_worker(Path(sys.argv[1]), Path(sys.argv[2]))
