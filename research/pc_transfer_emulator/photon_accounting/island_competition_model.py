"""Bind a new proposal to a frozen response model and its training lineage."""

import numpy as np

from . import island_aperture_training as metrics
from . import island_cubic_graph as graph
from . import island_distilled_emulator as base
from . import island_graph_training as training
from . import island_latent_trajectory as decoder


def extend(
    control, *, inventory=None, network=None, front=None, spectra=None, report=None
):
    """Keep a single dose decoder and propagate every distinct training seed."""
    decoder._verify(control)
    head = control.get("geometry", {})
    if (
        "base_sha256" not in head
        or "response_inventory" not in head
        or control.get("decoder") != "ordered-dose-v1"
        or not control.get("continuous")
        or "competition_spectra" in head
    ):
        raise ValueError("Expected a frozen response before spectral calibration")
    if "response_sha256" in head and (report or network or inventory or front):
        raise ValueError("Cannot replace a fitted response correction")
    if not any((inventory, network, front, spectra, report)):
        raise ValueError("Missing candidate")
    new = {**head, "response_sha256": head.get("response_sha256", control["sha256"])}
    seeds = set(control["training_seeds"])
    if report is not None:
        new["competition_report"] = report
        if report.get("selected") != bool(network):
            raise ValueError("Inconsistent graph selection")
    for fit in (network, front):
        if (
            fit is not None
            and fit.get("parent_sha256", control["sha256"]) != control["sha256"]
        ):
            raise ValueError("Different backbone for spatial fit")
    if network is not None:
        if network.get("schema") != graph.SCHEMA or not network.get("members"):
            raise ValueError("Expected a trained cubic graph")
        for member in network["members"]:
            graph.parameters(member)
    if (
        inventory is not None
        and inventory.get("schema") != head["response_inventory"]["schema"]
    ):
        raise ValueError("Wrong photon inventory")
    if spectra is not None and (
        spectra.get("control_sha256") != control["sha256"]
        or any((network, front, inventory, report))
    ):
        raise ValueError("Different parent in spectral fit")
    for name, part in (
        ("response_inventory", inventory),
        ("graph", network),
        ("competition_front", front),
        ("competition_spectra", spectra),
    ):
        if part is not None:
            seeds.update(part["training_seeds"])
            new[name] = part
    if seeds.intersection(control.get("spectral_training_seeds", ())):
        raise ValueError("Graph fitting overlaps reserved spectral calibration")
    payload = {k: v for k, v in control.items() if k != "sha256"}
    payload.update(geometry=new, training_seeds=sorted(seeds))
    return {**payload, "sha256": base._digest(payload)}


def _network(member, seeds, gain):
    return {
        "schema": graph.SCHEMA,
        "members": [member],
        "training_seeds": sorted(seeds),
        "gain": gain,
    }


def _selection(folds):
    """Require a reduction in both continuous and thresholded errors in aggregate."""

    def delta(key):
        return sum(r["trial"][key] - r["control"][key] for r in folds)

    return (
        metrics._select(folds)
        and delta("wrong_cells") < 0
        and all(r["trial"]["mae"] <= 1.05 * r["control"]["mae"] + 1e-10 for r in folds)
    )


def _select(rows, seeds, *, steps=3000):
    """Leave out both source prescriptions of one IC per graph fit.

    These folds are internal selection on training ICs. The shared response
    backbone already saw them. Independent PBS scoring uses separate ICs.
    """
    finals = [r for r in rows if r["k"] == 32]
    report = {
        "method": "cubic-graph",
        "selected": False,
        "training_seeds": sorted(seeds),
        "folds": {},
    }
    if len(finals) != 2 * len(seeds):
        report["reason"] = "Incomplete support for the six terminal coevals"
        return None, report
    choices = [("pool", 0.75), ("straight", 0.75), ("axial", 0.75)]
    candidates = []

    def fit(fit_rows, kind):
        return training.fit_member(fit_rows, kind=kind, steps=steps, depth=3, seed=6840)

    baseline = {(r["seed"], r["arm"]): metrics._metrics(r["x"], r) for r in finals}
    for kind, gain in choices:
        variants = {False: [], True: []}
        for seed in sorted(seeds):
            fit_rows = [r for r in rows if r["seed"] != seed]
            head = _network(fit(fit_rows, kind), seeds - {seed}, gain)
            for r in finals:
                if r["seed"] != seed:
                    continue
                x, c = r["x"], r["rho"]
                for guarded, folds in variants.items():
                    head["boundary_guard"] = guarded
                    trial = graph.correct(
                        head,
                        r["f"],
                        r["l"],
                        x,
                        r["u"],
                        c,
                        float(np.average(x, weights=c)),
                    )
                    folds.append(
                        {
                            "seed": seed,
                            "arm": r["arm"],
                            "control": baseline[seed, r["arm"]],
                            "trial": metrics._metrics(trial, r),
                        }
                    )
        for guarded, folds in variants.items():
            report["folds"][kind + ("_guard" if guarded else "")] = folds
            if _selection(folds):
                score = tuple(
                    sum(row["trial"][key] for row in folds)
                    for key in ("missed", "false", "wrong_cells", "mae")
                )
                candidates.append((score, kind, gain, guarded))
    if not candidates:
        report["reason"] = (
            "No graph improved the training folds under the joint criteria"
        )
        return None, report
    _, kind, gain, guarded = min(candidates)
    member = fit(rows, kind)
    report.update(
        method=kind + ("_guard" if guarded else ""),
        selected=True,
        reason="Passed the paired spatial and spectral selection on training ICs",
    )
    return dict(_network(member, seeds, gain), boundary_guard=guarded), report


def build_l256(response, trajectories, *, selector=None):
    """Do all L256 training on the six authorised native trajectories in PBS."""
    from . import island_spatial_gadi as spatial
    from . import island_v3_gadi_data as data

    decoder._verify(response)
    seeds = set(spatial.FIT_SEEDS)
    if (
        seeds != set(response["training_seeds"])
        or "response_sha256" in response["geometry"]
    ):
        raise ValueError("Unexpected competition training split or parent")
    expected = {(seed, arm) for seed in seeds for arm in data.ARMS}

    def records():
        ic_by_seed = {}
        for row in trajectories():
            key = row["seed"], row["arm"]
            if (
                key not in expected
                or tuple(row["stages"]) != (0, *spatial.STAGES)
                or row["directions"] != 1536
                or row["periods"] != 8
                or row["redshift"] != data.LATE
                or row["box_len"] != 256
                or row["c"].shape != (128,) * 3
            ):
                raise ValueError("Unexpected graph training trajectory")
            if selector is not None:
                ic = row.get("ic_sha256")
                if (
                    not ic
                    or ic_by_seed.setdefault(key[0], ic) != ic
                    or len(set(ic_by_seed.values())) != len(ic_by_seed)
                    or ic in response.get("spectral_initial_conditions", ())
                ):
                    raise ValueError("Mismatched or overlapping graph training ICs")
            expected.remove(key)
            yield row
        if expected:
            raise ValueError("Incomplete graph training trajectories")

    rows = list(training.examples(response, records()))
    head, report = (_select if selector is None else selector)(rows, seeds)
    return extend(response, network=head, report=report)
