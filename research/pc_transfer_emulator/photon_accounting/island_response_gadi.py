"""Use the same L256 control and signed training exposures for a response trial."""

import json
from pathlib import Path

import numpy as np

from . import island_geometry_gadi as geometry
from . import island_spatial_gadi as spatial
from . import island_v3_gadi_data as data
from .island_pbs_submit import (
    COMPETITION_REVISION,
    CONTROL_REVISION,
    GEOMETRY_REVISION,
    RESPONSE_REVISION,
)

NAME = "response"


def selection(output, expected_sha):
    """Record the active corrections and fallback choices in the PBS receipt."""
    model = spatial.module(spatial.CANDIDATE).load(output / "response.json")
    if model["sha256"] != expected_sha:
        raise ValueError("Response checkpoint changed before adoption")
    head = model["geometry"]
    report = head["fit_report"]
    inventory = report["inventory"]
    groups = inventory["groups"]
    active = {k for k, group in groups.items() if group["accepted"]}
    installed = head["response_inventory"].get("crossfit", {}).get("heads", {})
    aperture = "aperture" in head
    if (
        active != set(installed)
        or bool(active) != inventory["accepted"]
        or aperture != report["spatial"]["accepted"]
    ):
        raise ValueError("Fitted response heads disagree with their selection scores")
    return {
        "inventory_accepted": bool(active),
        "inventory_groups": {
            key: {"accepted": row["accepted"], "reason": row["reason"]}
            for key, row in groups.items()
        },
        "inventory_fallback": "parent inventory",
        "front_rule": "front_risk" in head,
        "aperture_accepted": aperture,
        "aperture_fallback": "geometry with front rule"
        if "front_risk" in head
        else "geometry",
        "aperture_reason": report["spatial"].get(
            "reason", "accepted" if aperture else "no joint improvement across folds"
        ),
    }


def by_cohort(rows, contrasts, summarize, *, baseline=geometry.NAME, trial=NAME):
    """Subtract the frozen baseline scores within each cohort on the same fields."""
    result = {}
    for group in dict.fromkeys(case[0] for case, _ in rows):
        fields = [row["methods"] for case, row in rows if case[0] == group]
        pairs = [p for p in contrasts if p["cohort"] == group]
        before, after = (
            summarize([f[name] for f in fields], name, pairs)
            for name in (baseline, trial)
        )
        a, b = before["primary_spectra"], after["primary_spectra"]
        if (before["stable_islands"], a["measurable_fields"]) != (
            after["stable_islands"],
            b["measurable_fields"],
        ):
            raise ValueError("Inconsistent paired reference counts")
        delta = {
            k: after[k] - before[k]
            for k in before
            if k.endswith("_passed")
            or k
            in (
                "mean_mae",
                "mean_rmse",
                "stable_islands_found",
                "false_islands",
                "worst_reserve_error_per_H",
            )
        }
        delta["measurable_primary_passed"] = (
            b["measurable_passed"] - a["measurable_passed"]
        )
        complete = not any(
            p["undefined_positive_reference_shells"] or p["incomplete_shell_fields"]
            for p in (a, b)
        )
        for k in ("worst_raw_error", "worst_normalized_error"):
            delta["primary_" + k] = (
                b[k] - a[k] if complete and None not in (a[k], b[k]) else None
            )
        result[group] = {
            "fields": len(fields),
            "slope_pairs": len(pairs),
            "stable_islands": before["stable_islands"],
            "measurable_primary_fields": a["measurable_fields"],
            "delta": delta,
        }
    return result


def _check_adoption(folder, published):
    """Avoid a duplicate fit or adopting a checkpoint left by a failed worker."""
    from . import island_pbs_recovery as recovery

    state = folder / "recovery_state.json"
    if not published and geometry._controller_live(folder):
        raise RuntimeError(f"Geometry controller is still active at {folder}")
    if not state.is_file():
        return
    record = json.loads(state.read_text())
    key = str(folder / "adopt")
    finished = record["finished"].get(key)
    if published and finished and finished["outcome"] != "exit 0":
        raise RuntimeError(f"Unverified geometry checkpoint at {folder}")
    if key in record["active"]:
        job = record["active"][key]["job"]
        if not job:
            raise RuntimeError(f"Unconfirmed geometry submission at {folder}")
        current = recovery._states([job])[job]
        if current and current["job_state"] not in ("F", "C", "X"):
            raise RuntimeError(f"Geometry adoption is still active at {folder}")
        if published and not (
            current
            and current["job_state"] in ("F", "C")
            and str(current.get("Exit_status")) == "0"
        ):
            raise RuntimeError(f"Unverified geometry checkpoint at {folder}")


def _reuse_geometry(root, folder, cfg):
    """Pin the validated model identity and training archive using small receipts."""
    if not (folder / "campaign.json").is_file():
        return False
    source = data.read_result(folder / "campaign.json")
    revision = folder.parent.name
    # Only the frozen geometry and response controls are eligible for reuse.
    # Prior graph decisions and all independent scores remain outside the fit.
    old_competition = folder.name == "competition-candidate"
    if old_competition and (
        not cfg.get("graph_search") or not (folder / "adopted.json").is_file()
    ):
        return False
    paired_response = old_competition or folder.name == "response-candidate"
    if (
        bool(source.get("response")) != paired_response
        or bool(source.get("competition")) != old_competition
        or (paired_response and not cfg.get("competition"))
        or not all(
            source.get(k) for k in ("continuous", "geometry", "multi_epoch", "spatial")
        )
        or source["revision"] != revision
        or any(
            source[k] != cfg[k]
            for k in ("runtime", "study", "work", "previous", "fine", "coarse")
        )
    ):
        return False
    trained = Path(source["trained"])
    origin = source.get("control_revision", revision)
    allowed = {revision, CONTROL_REVISION}
    owners = {folder / "train", root / origin / "spatial-candidate" / "train"}
    if paired_response:
        allowed.add(GEOMETRY_REVISION)
        owners.add(root / origin / "geometry-candidate" / "train")
    if old_competition:
        allowed.add(RESPONSE_REVISION)
        owners.add(root / origin / "response-candidate" / "train")
    if origin not in allowed or trained not in owners:
        raise ValueError("Unexpected geometry training owner")
    if not (trained / "trained.json").is_file():
        if geometry._training_live(trained):
            raise RuntimeError(f"Control training is still active at {trained}")
        return False
    meta = data.read_result(trained / "campaign.json")
    if (
        meta["revision"] != origin
        or (meta["study"], meta["runtime"], meta["archive"])
        != (cfg["study"], cfg["runtime"], cfg["work"])
        or not meta.get("continuous")
        or not meta.get("spatial")
    ):
        raise ValueError("Geometry training does not match this trial")
    receipt = folder / "adopted.json"
    _check_adoption(folder, receipt.is_file())
    cfg.update(
        trained=str(trained), control_revision=origin, geometry_source=str(folder)
    )
    if receipt.is_file():
        adopted = data.read_result(receipt)
        if adopted["campaign_checksum"] != data.teacher._checksum(source):
            raise ValueError("Geometry adoption differs from the control campaign")
        if not (folder / "geometry.json").is_file():
            raise FileNotFoundError(folder / "geometry.json")
        cfg["geometry_sha256"] = adopted["model_identity"][geometry.NAME]
        if paired_response:
            required = [folder / "response.json"]
            for seed in spatial.FIT_SEEDS:
                for arm in data.ARMS:
                    required.extend(spatial.paths(trained, seed, arm))
            for path in required:
                if not path.is_file():
                    raise FileNotFoundError(path)
            cfg["response_sha256"] = adopted["model_identity"][NAME]
    return True


def control_training(root, output, cfg):
    """Choose a frozen baseline once. Never change the control while resuming."""
    existing = output / "campaign.json"
    previous = (RESPONSE_REVISION,) if cfg.get("competition") else ()
    sources = (
        [root / rev / "response-candidate" for rev in (cfg["revision"], *previous)]
        if previous
        else []
    )
    if cfg.get("graph_search"):
        sources.extend(
            root / revision / "competition-candidate"
            for revision in (cfg["revision"], COMPETITION_REVISION)
        )
    sources.extend(
        root / rev / "geometry-candidate"
        for rev in (cfg["revision"], *previous, GEOMETRY_REVISION)
    )
    if existing.is_file():
        pinned = data.read_result(existing)
        if not pinned.get("response"):
            raise ValueError("Expected a response campaign")
        if "geometry_source" in pinned:
            folder = Path(pinned["geometry_source"])
            if folder not in sources or not _reuse_geometry(root, folder, cfg):
                raise ValueError("Pinned geometry control is unavailable")
            for name in (geometry.NAME, NAME):
                key = name + "_sha256"
                if key not in pinned:
                    # The original plan may predate this control's adoption.
                    cfg.pop(key, None)
                elif cfg.get(key) != pinned[key]:
                    raise ValueError(f"Pinned {name} identity changed")
            return True
    elif not (output / "train" / "campaign.json").is_file():
        for source in sorted(sources, key=lambda p: not (p / "adopted.json").is_file()):
            if _reuse_geometry(root, source, cfg):
                return True
    return geometry.control_training(
        root, output, cfg, additional_revisions=(*previous, GEOMETRY_REVISION)
    )


def _key(row):
    return tuple(row[k] for k in ("seed", "arm", "redshift", "doses"))


def _fingerprint(row):
    return tuple(data.teacher._digest(row[k]) for k in ("s", "c", "xhi"))


def _parent_rows(trained, base):
    from . import island_distilled_gadi_train as training

    cfg = data.read_result(trained / "campaign.json")
    metadata = base["parent"]["training"]["cases"]
    expected = {_key(r): r for r in metadata}
    if len(metadata) != len(expected) or any(
        r["seed"] not in spatial.FIT_SEEDS for r in metadata
    ):
        raise ValueError("Unregistered or repeated inventory cases in the parent")
    # Refuse to regenerate missing matched fields during a training-only replay.
    anchors = Path(cfg["labels"]) / "anchors" / "matched_history" / "native"
    for seed in training.ANCHOR_SEEDS:
        for z in cfg["anchor_epochs"]:
            for arm in data.ARMS:
                path = anchors / f"fid_{arm}" / f"seed{seed}" / f"z{z:g}" / "native.npz"
                if not path.is_file():
                    raise FileNotFoundError(path)
    for row in training._candidate_rows(cfg):
        prior = expected.pop(_key(row), None)
        if (
            prior is None
            or any(prior[k] != row[k] for k in ("ic", "native_sha", "unabsorbed_per_H"))
            or data.teacher._digest(row["xhi"]) != prior["xhi_sha256"]
        ):
            raise ValueError(
                "Inventory row differs from the frozen geometry training set"
            )
        yield {
            **row,
            "directions": 1536,
            "fidelity": "native_finite_pulse",
            "parent_sample": True,
        }
    if expected:
        raise ValueError("Missing signed parent training rows")


def samples(trained, base):
    """Stream the original rows followed by extra signed stages, once per exposure."""
    seen = {}
    for row in _parent_rows(trained, base):
        seen[_key(row)] = _fingerprint(row), row["unabsorbed_per_H"]
        yield row
    for tr in geometry._trajectories(trained, base):
        for i, k in enumerate(tr["stages"][1:], 1):
            row = {
                name: tr[name]
                for name in (
                    "seed",
                    "arm",
                    "c",
                    "redshift",
                    "box_len",
                    "periods",
                    "directions",
                )
            }
            # Match the parent's Python scalar multiplication on native
            # float32 sources even when NumPy promotes an int64 dose to float64.
            row.update(
                s=tr["s"] * (int(k) / 32),
                doses=int(k),
                xhi=tr["xhi_stages"][i],
                unabsorbed_per_H=float(tr["unabsorbed_per_H"][i]),
                ic=tr["ic_sha256"],
                native_sha=tr["native_sha256"],
                parent_sample=False,
                fidelity="native_finite_pulse",
            )
            key = _key(row)
            if key in seen:
                fp, reserve = seen[key]
                if fp != _fingerprint(row) or not np.isclose(
                    reserve, row["unabsorbed_per_H"], atol=0.0, rtol=2e-15
                ):
                    raise ValueError("Different signed labels for the same exposure")
                continue
            seen[key] = _fingerprint(row), row["unabsorbed_per_H"]
            yield row


def _check(model, baseline_sha, continuous):
    geometry._check(model, continuous)
    inventory = model["geometry"].get("response_inventory")
    if inventory is not None and (
        inventory.get("schema") != continuous["parent"]["inventory"]["schema"]
        or set(inventory.get("training_seeds", ())) != set(spatial.FIT_SEEDS)
    ):
        raise ValueError(
            "Response inventory differs from the registered training split"
        )
    if model["geometry"].get("base_sha256") != baseline_sha:
        raise ValueError("Response head is bound to a different geometry checkpoint")


def identity(output, baseline_sha, continuous):
    """Verify both control identities before a score worker reads its fields."""
    model = spatial.module(spatial.CANDIDATE).load(output / "response.json")
    _check(model, baseline_sha, continuous)
    return model["sha256"]


def fit(output, cfg):
    """Fit both new heads inside the same PBS worker that adopts the control."""
    from .island_response_model import build_l256

    trained = Path(cfg["trained"])
    api = spatial.module(spatial.CANDIDATE)
    control = api.load(output / "continuous.json")
    path = output / "geometry.json"
    if "geometry_sha256" in cfg:
        if not path.is_file():
            base = api.load(Path(cfg["geometry_source"]) / "geometry.json")
            geometry._check(base, control)
            if base["sha256"] != cfg["geometry_sha256"]:
                raise ValueError("Prior geometry checkpoint changed")
            api.save(path, base)
    else:
        geometry.fit(output, trained)
    base = api.load(path)
    geometry._check(base, control)
    if base["sha256"] != cfg.get("geometry_sha256", base["sha256"]):
        raise ValueError("Unexpected response baseline identity")
    dest = output / "response.json"
    if "response_sha256" in cfg:
        prior = Path(cfg["geometry_source"]) / "response.json"
        model = api.load(dest if dest.is_file() else prior)
        _check(model, base["sha256"], control)
        if model["sha256"] != cfg["response_sha256"]:
            raise ValueError("Prior response checkpoint changed")
        if not dest.is_file():
            api.save(dest, model)
    elif not dest.exists():
        model = build_l256(
            base,
            lambda: geometry._trajectories(trained, base),
            lambda: samples(trained, base),
        )
        _check(model, base["sha256"], control)
        api.save(dest, model)
