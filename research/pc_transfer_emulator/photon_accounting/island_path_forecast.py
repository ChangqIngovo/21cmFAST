"""Transfer a locked 8L neutral-field forecast to a finite source-centred path."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from research.pc_transfer_emulator.validated.run import archive

from . import island_monotone_surrogate as monotone
from . import island_v3_pilot as pilot
from .final_teacher_check import _checksum, _digest
from .island_v3_gadi_data import read_result

PARENT_COMMIT = "7b3a1233e1df070a58307b20e15219085f856b4d"
# Canonical digest of the complete _sources() manifest in the parent Git tree.
PARENT_SOURCE_SHA256 = (
    "1a6708f7884149ddb808f9778d8861a9701eb386e1456d1a428094c50f93fa2e"
)
PILOT_MODEL_SHA256 = "5234337ad886f88e2cd557556cda221bd90889ba46be7da791b0d4aa156b9791"
_CHANGED = {
    "island_transport_surrogate.py",
    "island_monotone_surrogate.py",
    "island_v3_pilot.py",
    "island_v3_study.py",
    "island_escape_budget.py",
}
# These exact extensions add size diagnostics and optional partial-dose output.
# They preserve the original prediction and full-exposure execution paths.
_COMPATIBLE_EXTENSIONS = {
    "island_score.py": "59455236a1322d308d7446ed51664626d1e0e7245461e2e000df93225ecc9edb",
    "final_teacher_check.py": "9fc686f56c1103eee117c59217eaf01b40ac24da5b48ac07e5041dc0c811c841",
}
_MODEL = "monotone_surrogate"


def compatible_parent_sources(source):
    """Compare the model's entire pinned manifest and all unmodified local dependencies."""
    if not isinstance(source, dict) or _checksum(source) != PARENT_SOURCE_SHA256:
        raise ValueError(
            "Parent scientific source manifest differs from the pinned 8L release"
        )
    current = pilot._sources()
    if not source.keys() <= current.keys() or any(
        current[k] not in (source[k], _COMPATIBLE_EXTENSIONS.get(k))
        for k in source
        if k not in _CHANGED
    ):
        raise ValueError("Scientific dependency differs from the parent release")
    return {name: current[name] for name in source}


def load_bundle(path, *, expected_model_sha256=None, candidate=None):
    """Authenticate the parent source manifest and independent coefficient receipt.

    The published small-box pilot has a fixed coefficient digest. A Gadi training
    run uses its signed candidate-fit receipt next to selection.json, or a trusted
    coefficient digest supplied independently when only the selection was copied.
    """
    path = Path(path)
    payload = path.read_bytes()
    bundle = json.loads(payload)
    schema = bundle.get("schema")
    if schema == "island-fluence-v3":
        seal = bundle.pop("sha256", None)
        name = bundle.get("name")
    elif schema == "island-fluence-v3-gadi":
        seal = bundle.pop("checksum", None)
        name = bundle.get("selected")
    else:
        raise ValueError("Unknown parent forecast schema")
    if _checksum(bundle) != seal:
        raise ValueError("Parent model bundle checksum failed")
    current = compatible_parent_sources(bundle.get("source_sha256"))
    selected = name
    candidate = name if candidate is None else candidate
    if candidate != _MODEL:
        raise ValueError(
            "Path transfer supports monotone_surrogate; use --candidate monotone_surrogate for its separate Gadi fit"
        )
    is_selected = candidate == selected
    if not is_selected and schema != "island-fluence-v3-gadi":
        raise ValueError("The pilot bundle contains only its selected coefficients")
    model = bundle["model"]
    fit_seal = None
    if schema == "island-fluence-v3-gadi" and (
        not is_selected or expected_model_sha256 is None
    ):
        fit = read_result(path.with_name(f"fit_{candidate}.json"))
        if (
            fit.get("commit") != bundle.get("commit")
            or fit.get("candidate") != candidate
            or fit.get("fit_error") is not None
            or not isinstance(fit.get("model"), dict)
        ):
            raise ValueError(
                "Gadi selection and independent candidate-fit receipt disagree"
            )
        if is_selected and _checksum(fit["model"]) != _checksum(model):
            raise ValueError(
                "Gadi selection and independent candidate-fit receipt disagree"
            )
        model = fit["model"]
        fit_seal = _checksum(fit)
    if model.get("schema") != monotone.SCHEMA or model.get("angles") != 1536:
        raise ValueError("Path transfer requires a 1536-direction monotone model")
    digest = _checksum(model)
    if expected_model_sha256 is not None and digest != expected_model_sha256:
        raise ValueError("Supplied coefficient digest differs from the bundle")
    pilot_refit = schema == "island-fluence-v3" and digest != PILOT_MODEL_SHA256
    if pilot_refit and (
        expected_model_sha256 is None
        or sorted(model.get("training_seeds", ())) != sorted(pilot.data.TRAIN)
        or model.get("shape") != [16, 16, 16]
        or model.get("box_len") != 32.0
        or model.get("redshift") != 6.5
    ):
        raise ValueError(
            "A regenerated pilot fit requires an independent coefficient pin and the registered 8L training configuration"
        )
    current[Path(__file__).name] = hashlib.sha256(
        Path(__file__).read_bytes()
    ).hexdigest()
    return {
        "name": candidate,
        "parent_selected": selected,
        "using_selected_coefficients": is_selected,
        "candidate_fit_sha256": fit_seal,
        "training_commit": bundle.get("commit", PARENT_COMMIT),
        "model": model,
        "model_sha256": digest,
        "parent_commit": PARENT_COMMIT,
        "parent_source_sha256": PARENT_SOURCE_SHA256,
        "bundle_sha256": hashlib.sha256(payload).hexdigest(),
        "extended_source_sha256": _checksum(current),
        "parent_schema": schema,
        "parent_coefficient_origin": (
            "regenerated_pilot"
            if pilot_refit
            else "registered_pilot"
            if schema == "island-fluence-v3"
            else "gadi_local_fit"
        ),
    }


def forecast(
    bundle,
    source,
    capacity,
    *,
    periods=8,
    redshift,
    box_len,
    threads=1,
    phase_mode="parent_phase",
):
    """Evaluate a verified bundle returned by load_bundle on one native source field."""
    if _checksum(bundle["model"]) != bundle["model_sha256"]:
        raise ValueError("Model coefficients changed after verification")
    field, audit = monotone.predict(
        bundle["model"],
        source,
        capacity,
        periods=periods,
        phase_mode=phase_mode,
        redshift=redshift,
        box_len=box_len,
        threads=threads,
    )
    return field, {
        **audit,
        **{k: v for k, v in bundle.items() if k != "model"},
        "training_periods": 8,
        "phase_mode": phase_mode,
        "phase_doses": bundle["model"]["budget"]["phase_doses"],
        "finite_pulse_halfwidth_doses": 0.5 * (8 / periods) ** 0.5
        if phase_mode == "finite_pulse" and periods > 8
        else None,
        "periods": int(periods),
        "path_parameter_transfer": periods != 8,
        "domain_side_cMpc": float(box_len * periods),
        "redshift": redshift,
        "box_len": box_len,
    }


def serve(
    bundle,
    native,
    output,
    *,
    periods=8,
    redshift,
    box_len,
    threads=1,
    expected_model_sha256=None,
    candidate=None,
    front_calibration=None,
    expected_front_sha256=None,
    phase_mode="parent_phase",
):
    """Write a source-only field and its model, geometry and native-array fingerprints."""
    output = Path(output)
    if output.exists():
        raise FileExistsError(output)
    locked = load_bundle(
        bundle, expected_model_sha256=expected_model_sha256, candidate=candidate
    )
    if expected_front_sha256 is not None and front_calibration is None:
        raise ValueError("A front receipt digest also requires --front-calibration")
    if front_calibration is not None:
        from .island_front_path_model import attach

        locked = attach(
            locked, front_calibration, expected_front_sha256=expected_front_sha256
        )
    with np.load(native, allow_pickle=False) as f:
        s, c = (
            (f["s"], f["c"]) if "s" in f and "c" in f else (f["source"], f["capacity"])
        )
        for key, value in (("redshift", redshift), ("box_len", box_len)):
            if key in f and float(f[key]) != value:
                raise ValueError(f"Supplied {key} differs from native input")
    x, a = forecast(
        locked,
        s,
        c,
        periods=periods,
        phase_mode=phase_mode,
        redshift=redshift,
        box_len=box_len,
        threads=threads,
    )
    archive(
        output,
        xHI=x,
        audit=json.dumps(a, sort_keys=True, allow_nan=False),
        field_sha256=_digest(x),
        source_sha256=_digest(s),
        capacity_sha256=_digest(c),
        model_sha256=locked["model_sha256"],
        periods=periods,
        phase_mode=phase_mode,
        box_len=box_len,
        redshift=redshift,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("bundle", "native", "output"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--redshift", required=True, type=float)
    parser.add_argument("--box-len", required=True, type=float)
    parser.add_argument("--periods", type=int, default=8)
    parser.add_argument(
        "--phase-mode", choices=["parent_phase", "finite_pulse"], default="parent_phase"
    )
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--front-calibration", type=Path)
    parser.add_argument("--expected-front-sha256")
    parser.add_argument("--expected-model-sha256")
    parser.add_argument("--candidate", choices=[_MODEL])
    serve(**vars(parser.parse_args()))
