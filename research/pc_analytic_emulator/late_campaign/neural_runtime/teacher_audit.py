"""Resume the prepared teacher and verify each snapshot against its frozen parent."""
import json
from pathlib import Path
from types import SimpleNamespace


def signature_differences(expected, actual):
    """Report the changed fields of a serialized teacher signature."""
    changes = []

    def compare(path, left, right):
        if isinstance(left, dict) and isinstance(right, dict):
            for key in sorted(left.keys() | right.keys()):
                child = f"{path}.{key}" if path else key
                if key not in right:
                    changes.append(f"{child}: missing (expected {left[key]!r})")
                elif key not in left:
                    changes.append(f"{child}: unexpected {right[key]!r}")
                else:
                    compare(child, left[key], right[key])
        elif left != right:
            changes.append(f"{path}: expected {left!r}, found {right!r}")

    compare("", expected, actual)
    return changes


def _explain_mismatch(output, expected):
    from research.pc_analytic_emulator.data import compatibility_signature

    manifest = json.loads((output / "dataset_manifest.json").read_text())
    for row in manifest["samples"]:
        inputs = row["input"]["inputs"]
        physics = {k: v for k, v in inputs.items() if k != "random_seed"}
        physics["simulation_options"] = {k: v for k, v in inputs["simulation_options"].items()
                                         if k != "N_THREADS"}
        dataset = SimpleNamespace(identity=manifest["identity"], physics=physics)
        actual = compatibility_signature(dataset, allow_mixed_geometry=True)
        changes = signature_differences(expected, actual)
        if changes:
            return f"seed={row['seed']} z={row['redshift']}: " + "; ".join(changes)
    return str(output)


def generate(parent, output, *, seeds, redshifts, dimension=128, highres_dimension=384, threads=32):
    from highres_teacher import teacher_config
    from research.pc_analytic.campaign import run, validate_config
    from series_teacher import audited_records

    parent, output = Path(parent).resolve(), Path(output).resolve()
    if output == parent or output.is_relative_to(parent) or parent.is_relative_to(output):
        raise ValueError("Choose a teacher output separate from the frozen parent")
    config, expected = teacher_config(parent, seeds, redshifts, dimension, highres_dimension, threads)
    config = validate_config(config)
    if (output / "COMPLETED").is_file():
        print(f"Re-auditing saved teacher without regeneration: {output}", flush=True)
    else:
        run(config, output)
    try:
        return audited_records(output, config, expected)
    except ValueError as exc:
        if str(exc) != "Teacher physics/runtime differs from the parent's frozen configuration":
            raise
        raise ValueError(f"{exc}: {_explain_mismatch(output, expected)}") from exc
