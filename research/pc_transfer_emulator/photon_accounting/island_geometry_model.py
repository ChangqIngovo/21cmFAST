"""Single-proposal ordered dose decoder with separate inventory and field fits."""

import numpy as np

from . import island_distilled_emulator as base
from . import island_distilled_field as cnn
from . import island_latent_trajectory as trajectory
from . import island_shadow_features as shadow

SCHEMA = "native-geometry-proposal-v1"


def propose(model, s, c, mass, *, redshift, box_len, periods=8):
    """Evaluate a single neural proposal for an absolute dose knot."""
    head = model["geometry"]
    if head.get("schema") != SCHEMA:
        raise ValueError("Unsupported geometry readout")
    frozen = model["parent"]["field"]
    fields = head.get("fields", [frozen])
    x, upper = cnn._native(s, c, redshift, box_len, periods)
    pieces = []
    for field in fields:
        weights = [np.asarray(w, dtype=np.float32) for w in field["weights"]]
        logits = cnn._forward(x, weights).astype(np.float64)
        piece = trajectory._capped_odds(logits, upper, c, mass)
        pieces.append(piece)
    if len(pieces) == 1:
        raw = pieces[0]
    else:
        # Where the pre- and post-refinement fields disagree, reduce the
        # high-neutral prediction smoothly, then restore the assigned mass.
        before, after = pieces
        raw = 0.5 * (before + after)
        uncertainty = 0.5 * np.abs(before - after)
        raw = trajectory._project(raw - 0.5 * uncertainty * raw**2, upper, c, mass)
    if "shadow" in head:
        raw = shadow.apply(head["shadow"], s, c, raw, upper, mass)
    return raw


def package(control, head, *, parent=None):
    """Preserve the training lineage and bind the decoder to its paired control."""
    trajectory._verify(control)
    if not control.get("continuous") or control.get("decoder") != "ordered-dose-v1":
        raise ValueError("Expected an ordered-dose control")
    payload = {
        k: v for k, v in control.items() if k not in ("sha256", "readout", "spectral")
    }
    if parent is not None:
        base._verify(parent)
        payload["parent"] = parent
    payload["stages"] = [32]
    payload["geometry"] = {
        **head,
        "schema": SCHEMA,
        "control_sha256": control["sha256"],
    }
    seeds = set(control["training_seeds"]) | set(
        payload["parent"]["inventory"]["training_seeds"]
    )
    if "shadow" in head:
        if head["shadow"].get("parent_sha256") != control["parent"]["sha256"]:
            raise ValueError("Wrong CNN for the shadow readout")
        seeds.update(head["shadow"]["training_seeds"])
    fields = head.get("fields", [payload["parent"]["field"]])
    if len(fields) not in (1, 2) or any(f.get("schema") != cnn.SCHEMA for f in fields):
        raise ValueError("Missing a trained CNN for the geometry proposal")
    for field in fields:
        seeds.update(field["training_seeds"])
    if seeds.intersection(control.get("spectral_training_seeds", [])):
        raise ValueError("Geometry refinement overlaps spectral calibration")
    payload["training_seeds"] = sorted(seeds)
    return {**payload, "sha256": base._digest(payload)}


def build_l256(continuous, trajectories):
    """Adapt the field head to all four exposures of the authenticated L256 training set.

    Keep the parent's photon reserve fixed in this paired test. The six native
    variants supply at most 24 full cubes. At 128³ these fit in the existing
    training allocation without creating periodic seams at patch boundaries.
    """
    from . import island_projected_training as training
    from . import island_spatial_gadi as spatial
    from . import island_v3_gadi_data as data

    trajectory._verify(continuous)
    seeds = set(spatial.FIT_SEEDS)
    parent = continuous["parent"]
    if not (
        seeds
        == set(continuous["training_seeds"])
        == set(parent["field"]["training_seeds"])
        == set(parent["inventory"]["training_seeds"])
    ):
        raise ValueError("Unexpected training split for L256 geometry refinement")
    expected = {(seed, arm) for seed in seeds for arm in data.ARMS}

    def records():
        for row in trajectories():
            key = row["seed"], row["arm"]
            if key not in expected or tuple(row["stages"]) != (0, *spatial.STAGES):
                raise ValueError("Unexpected or repeated geometry training trajectory")
            expected.remove(key)
            yield row
        if expected:
            raise ValueError("Missing geometry training trajectory")

    volumes = list(training.examples(records()))
    field = training.refine(
        parent["field"],
        volumes,
        training_seeds=seeds,
        steps=4 * len(volumes),
        spectral_weight=0.016,
        rate=0.0002,
        seed=91833,
    )
    return package(
        continuous, {"fields": [parent["field"], field], "volumes": len(volumes)}
    )
