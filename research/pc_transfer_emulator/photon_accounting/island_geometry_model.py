"""Single-proposal ordered dose decoder with separate inventory and field fits."""

import numpy as np
from scipy.special import logit

from . import island_distilled_emulator as base
from . import island_distilled_field as cnn
from . import island_latent_trajectory as trajectory
from . import island_shadow_features as shadow

SCHEMA = "native-geometry-proposal-v1"


def _components(model, s, c, mass, *, redshift, box_len, periods=8):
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
    return raw, upper, pieces, x


def _front(model, raw, upper, pieces, x, c, mass):
    head = model["geometry"]
    if "front_risk" in head:
        from . import island_front_risk

        if head["front_risk"].get("anchor_is_first"):
            anchor = pieces[0]
        else:
            weights = [
                np.asarray(w, dtype=np.float32)
                for w in model["parent"]["field"]["weights"]
            ]
            logits = cnn._forward(x, weights).astype(np.float64)
            anchor = trajectory._capped_odds(logits, upper, c, mass)
        raw = island_front_risk.apply(
            head["front_risk"], raw, upper, c, mass, *pieces, anchor
        )
    return raw


def _concentrate(raw, upper, c, mass):
    """Sharpen partial gas without creating strong cores in a dose proposal.

    Preserve each side of 0.9 while rebalancing the remaining mass. Interpolation
    between adjacent ordered knots can still change the final component mask.
    """
    if not 0 < mass < 0.03:
        return raw
    above = raw > 0.9
    lower = np.where(above, np.nextafter(0.9, 1.0), 0.0)
    span = np.where(above, upper, np.minimum(upper, 0.9)) - lower
    fraction = np.divide(raw, upper, out=np.zeros_like(raw), where=upper > 0)
    scale = 1 + 0.85 * (1 - (mass / 0.03) ** 2) / (1 + (mass / 0.005) ** 2)
    target = mass - np.average(lower, weights=c)
    odds = scale * logit(np.clip(fraction, 1.0e-15, 1 - 1.0e-15))
    sharp = lower + trajectory._capped_odds(odds, span, c, target)
    blend = min(1.0, (0.03 - mass) / 0.008)
    return np.clip(raw + blend * (sharp - raw), lower, lower + span)


def propose(model, s, c, mass, *, redshift, box_len, periods=8, context=None):
    """Evaluate a proposal, applying optional refinements before dose ordering."""
    head = model["geometry"]
    raw, upper, pieces, x = _components(
        model, s, c, mass, redshift=redshift, box_len=box_len, periods=periods
    )
    raw = _front(model, raw, upper, pieces, x, c, mass)
    if "aperture" in head:
        from . import island_aperture

        raw = island_aperture.apply(
            head["aperture"], s, c, raw, upper, mass, *pieces, redshift=redshift
        )
    if "graph" in head:
        from . import island_cubic_graph

        if "topology" in head:
            from . import island_topology7

            base_graph = island_cubic_graph.apply(
                dict(head["graph"], boundary_guard=False),
                s,
                c,
                raw,
                upper,
                mass,
                *pieces,
                redshift=redshift,
            )
            raw = island_topology7.guarded(base_graph, raw, upper, c, mass)
        else:
            raw = island_cubic_graph.apply(
                head["graph"], s, c, raw, upper, mass, *pieces, redshift=redshift
            )
    if "competition_front" in head:
        from . import island_competition_front

        raw = island_competition_front.apply(
            head["competition_front"],
            s,
            c,
            raw,
            upper,
            mass,
            *pieces,
            redshift=redshift,
        )
    if "topology" in head:
        if "graph" not in head:
            raise ValueError("Missing graph for topology correction")
        raw = island_topology7.apply(
            head["topology"],
            s,
            c,
            raw,
            upper,
            mass,
            *pieces,
            redshift=redshift,
            base=base_graph,
        )
    if "exposure" in head:
        from . import island_exposure

        raw = island_exposure.apply(
            head["exposure"],
            s,
            c,
            raw,
            upper,
            mass,
            redshift=redshift,
            box_len=box_len,
            periods=periods,
            context=context,
        )
    if "concentration" in head:
        from .island_learned_inventory import _geometry_key

        if _geometry_key(len(c), box_len, redshift, periods) in head["concentration"]:
            raw = _concentrate(raw, upper, c, mass)
    if "shadow" in head:
        raw = shadow.apply(head["shadow"], s, c, raw, upper, mass)
    if "competition_spectra" in head:
        from . import island_competition_spectra

        raw = island_competition_spectra.apply(
            head["competition_spectra"],
            s,
            c,
            raw,
            upper,
            mass,
            redshift=redshift,
            box_len=box_len,
            periods=periods,
        )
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
    if any(
        k in head
        for k in (
            "front_risk",
            "aperture",
            "response_inventory",
            "concentration",
            "graph",
            "competition_front",
            "competition_spectra",
        )
    ):
        raise ValueError("Use island_response_model.package for response corrections")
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
