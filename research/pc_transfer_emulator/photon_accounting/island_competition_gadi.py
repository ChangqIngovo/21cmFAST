"""Adopt a source-only residual and compare it to the same two frozen controls."""

import os
from contextlib import nullcontext
from functools import partial
from pathlib import Path

from . import island_geometry_gadi as geometry
from . import island_response_gadi as response
from . import island_spatial_gadi as spatial

NAME = "competition"
METHODS = (geometry.NAME, response.NAME, NAME)


def _serial_blas():
    """Use one BLAS thread for graph crops, restoring the paired control budget."""
    try:
        from threadpoolctl import threadpool_limits
    except ImportError:
        # The PBS prologue already selected one thread for a minimal runtime.
        return nullcontext()
    return threadpool_limits(limits=1, user_api="blas")


def predict(function, *args):
    """Restrict the candidate's matrix products without changing either control."""
    with _serial_blas():
        return function(*args)


def predict_scales(function, *args):
    """Keep the limit active through lazy dose-knot evaluation."""
    with _serial_blas():
        yield from function(*args)


def _controls(output, cfg):
    api = spatial.module(spatial.CANDIDATE)
    control = api.load(output / "continuous.json")
    base = api.load(output / "geometry.json")
    previous = api.load(output / "response.json")
    geometry._check(base, control)
    response._check(previous, base["sha256"], control)
    for name, model in ((geometry.NAME, base), (response.NAME, previous)):
        if cfg.get(name + "_sha256", model["sha256"]) != model["sha256"]:
            raise ValueError(f"Pinned {name} weights changed")
    return control, base, previous


def _choice(trial, previous, control, *, search=False):
    original = previous["geometry"]
    response._check(trial, original["base_sha256"], control)
    head = trial["geometry"]
    if head.get("response_sha256") != previous["sha256"]:
        raise ValueError("Competition checkpoint has a different response parent")
    info = head.get("competition_report", {})
    if type(info.get("selected")) is not bool or not all(
        isinstance(info.get(k), str) and info[k] for k in ("method", "reason")
    ):
        raise ValueError("Missing competition decision")
    if search:
        from .island_gadi_search import SCHEMA

        if info.get("schema") != SCHEMA:
            raise ValueError("Missing L256 graph search")
        if info["selected"]:
            recipe = info["folds"][info["method"]]
            graph = head["graph"]
            if not recipe["eligible"] or any(
                graph[key] != recipe[key] for key in ("gain", "boundary_guard")
            ):
                raise ValueError("Adopted graph differs from the selection")
    elif "schema" in info:
        raise ValueError("Graph search requires its own campaign")
    # Skip duplicate inference only for identical executable payloads. The
    # candidate's own identity and training decision remain in its receipt.
    payload = {k: v for k, v in trial.items() if k != "sha256"}
    payload["geometry"] = {
        k: v
        for k, v in head.items()
        if k not in ("response_sha256", "competition_report")
    }
    identical = spatial.cnn._digest(payload) == previous["sha256"]
    if search and identical != (not info["selected"]):
        raise ValueError("Search fallback differs from the response")
    if identical and info["selected"]:
        raise ValueError("Competition selected an unchanged response checkpoint")
    return {
        **{k: info[k] for k in ("method", "reason", "selected")},
        "reuse_response": identical,
    }


def fit(output, cfg):
    """Build the residual in the adoption worker with six signed training trajectories."""
    from .island_competition_model import build_l256

    response.fit(output, cfg)
    path = output / "competition.json"
    if not path.is_file():
        control, _, previous = _controls(output, cfg)
        trained = Path(cfg["trained"])
        options = {}
        if cfg.get("graph_search"):
            from .island_gadi_search import select

            options["selector"] = partial(
                select,
                output=output / "search",
                parent=previous["sha256"],
                workers=min(3, int(os.environ.get("PBS_NCPUS", "1"))),
            )
        with _serial_blas():
            trial = build_l256(
                previous, lambda: geometry._trajectories(trained, previous), **options
            )
        _choice(trial, previous, control, search=cfg.get("graph_search", False))
        spatial.module(spatial.CANDIDATE).save(path, trial)
    if cfg.get("graph_search"):
        from research.pc_transfer_emulator.gadi_campaign.submit import _save

        from .island_v3_gadi_data import signed

        model = spatial.module(spatial.CANDIDATE).load(path)
        _save(
            output / "search.json",
            signed(
                {
                    "model_sha256": model["sha256"],
                    "response_sha256": model["geometry"]["response_sha256"],
                    **model["geometry"]["competition_report"],
                }
            ),
        )


def models(output, cfg):
    """Authenticate the complete lineage, without loading the old grey transport model."""
    student = spatial.cnn.load(output / "emulator.json")
    control, base, previous = _controls(output, cfg)
    if student["sha256"] != control["parent"]["sha256"]:
        raise ValueError("Competition controls have a different parent CNN")
    trial = spatial.module(spatial.CANDIDATE).load(output / "competition.json")
    choice = _choice(trial, previous, control, search=cfg.get("graph_search", False))
    identity = {
        geometry.NAME: base["sha256"],
        response.NAME: previous["sha256"],
        NAME: trial["sha256"],
    }
    return student, choice, identity


def rejection(output, receipt, expected):
    """Produce a terminal search decision without claiming validation coverage."""
    from .island_gadi_search import SCHEMA
    from .island_v3_gadi_data import read_result

    identity = receipt["model_identity"]
    choice = receipt["competition_report"]
    search = read_result(output / "search.json")
    if (
        search.get("schema") != SCHEMA
        or search.get("model_sha256") != identity[NAME]
        or search.get("response_sha256") != identity[response.NAME]
        or choice.get("selected") is not False
        or choice.get("reuse_response") is not True
        or not choice.get("reason")
        or any(
            search.get(key) != choice[key] for key in ("method", "reason", "selected")
        )
    ):
        raise ValueError("Rejected graph does not match its selection receipt")
    return {
        "schema": "graph-selection-rejected-L256-v1",
        "campaign_checksum": receipt["campaign_checksum"],
        "model_identity": identity,
        "competition_report": choice,
        "output": str(output),
        "selection_rejected": True,
        "validation_skipped": True,
        "expected": expected,
        "completed": 0,
        "complete": False,
        "full_release_passed": False,
    }


def reuse_score(row):
    """Copy an identical fallback's verified fields and omit unmeasured timings."""
    previous = row["methods"][response.NAME]
    row["methods"][NAME] = {
        **{k: v for k, v in previous.items() if not k.endswith("wall_seconds")},
        "reused_from": response.NAME,
        "max_abs_change_vs_response": 0.0,
    }
    for region in row["regions"].values():
        for cell in region["cells"]:
            cell[NAME] = cell[response.NAME]
        metrics = region["mae_vs_1536"]
        metrics[NAME] = metrics[response.NAME]


def comparison(result, rows, contrasts, summarize, choice):
    """Report paired gains and require an actual update before promotion."""
    changed = sum(
        r["methods"][NAME]["max_abs_change_vs_response"] > 1e-12 for _, r in rows
    )
    result.update(
        competition_report=choice, changed_vs_response=changed, field_change_atol=1e-12
    )
    for baseline in (response.NAME, geometry.NAME):
        result[f"competition_vs_{baseline}"] = geometry.paired(
            rows, baseline=baseline, trial=NAME
        )
        result[f"competition_minus_{baseline}_by_cohort"] = response.by_cohort(
            rows, contrasts, summarize, baseline=baseline, trial=NAME
        )
    checks = result["full_release_checks"]
    checks.update(
        competition_selected=choice["selected"], changed_vs_response=changed > 0
    )
    result["full_release_passed"] = all(checks.values())
