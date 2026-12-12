"""Submit the native-emulator campaign and return its PBS dependency endpoint."""

import argparse
import fcntl
import json
import os
import subprocess
import sys
from contextlib import contextmanager
from pathlib import Path


def read(path):
    """Read a small campaign manifest on the submit node."""
    return json.loads(path.read_text())


COMPETITION_REVISION = "dbca77661d5be9a3be606d7d228f1cd4868f4363"
RESPONSE_REVISION = "ddfb6fb5fae247dfb95abb37c15e81debf610d01"
GEOMETRY_REVISION = "b7481fc2870f553dcfb157d545a2198d278fc5fb"
CONTROL_REVISION = "8e868bbf369a9c5f4706e38b5519d53a40df0543"
PRIOR_SPATIAL = "a93304020c23d7d4e87f297abcde48cb4a3dfe2b"
PRIOR_BASE = "531281dd2b043bef5914fde22978616e0194de69"
PARALLEL_SPATIAL = "dae014b270d5527e964de09daf16bcfd4b864914"
REPORT_REPAIR = "78fec2295ccd5421a54dfc7fdc74af906f63a250"


def _has_spatial_campaign(root: Path, revision: str) -> bool:
    spatial = root / revision / "spatial"
    # The reference planner records its plan before the training and scoring
    # manifests exist. A partial qsub run can already own live jobs at this point.
    return any(
        (spatial / part / name).is_file()
        for part in ("", "late-only", "train")
        for name in ("reference_plan.json", "campaign.json", "successor_jobs.json")
    )


def campaign_revision(args):
    """Keep partial and active PBS campaigns at their original scientific output path."""
    if args.action.startswith("spatial-candidate"):
        return args.revision
    if owner := getattr(args, "recovery_owner", None):
        return owner.parent.name
    if not args.action.startswith("spatial") and args.action != "train-spatial":
        return args.revision
    origins = [
        sha
        for sha in (REPORT_REPAIR, PARALLEL_SPATIAL, PRIOR_SPATIAL)
        if sha != args.revision and _has_spatial_campaign(args.root, sha)
    ]
    if origins:
        parent = subprocess.check_output(
            ["git", "-C", args.repo, "show", "-s", "--format=%P", args.revision],
            text=True,
        ).strip()
        if parent == PRIOR_SPATIAL:
            origins = [sha for sha in origins if sha == PRIOR_SPATIAL]
        elif parent == PARALLEL_SPATIAL:
            origins = [sha for sha in origins if sha != REPORT_REPAIR]
        elif parent != REPORT_REPAIR:
            origins = []
    options = [args.revision, *origins]
    if args.action in ("spatial-reset", "spatial-recover") or (
        args.action == "spatial-status" and getattr(args, "forecast", [])
    ):
        full = [
            (args.root / sha / "spatial").resolve()
            for sha in options
            if (args.root / sha / "spatial" / "reference_plan.json").is_file()
        ]
        requested = getattr(args, "forecast", [])
        if len(requested) == 1 and Path(requested[0]).resolve() in full:
            return Path(requested[0]).resolve().parent.name
        if len(full) == 1 and not requested:
            return full[0].parent.name
        raise ValueError(f"Specify one existing full spatial campaign from {full}")
    if _has_spatial_campaign(args.root, args.revision):
        return args.revision
    return origins[0] if origins else args.revision


def _normalize_action(args):
    """Give each trial its own output owner on the paired controller."""
    if args.action.startswith(("geometry-", "response-", "competition-")):
        args.competition = args.action.startswith("competition-")
        args.graph_search = args.action.startswith("competition-search")
        args.response = args.competition or args.action.startswith("response-")
        args.geometry = True
        args.retry_geometry = args.action.endswith("-retry")
        args.action = (
            "spatial-candidate-status"
            if args.action.endswith("status")
            else "spatial-candidate"
        )


def _output(args) -> Path:
    root = args.root / campaign_revision(args)
    if args.action.startswith("spatial-candidate"):
        if getattr(args, "competition", False):
            return root / (
                "competition-search"
                if getattr(args, "graph_search", False)
                else "competition-candidate"
            )
        if getattr(args, "response", False):
            return root / "response-candidate"
        return root / (
            "geometry-candidate"
            if getattr(args, "geometry", False)
            else "spatial-candidate"
        )
    if args.action.startswith("spatial") or args.action == "train-spatial":
        return root / "spatial"
    return root


def _resolve_runtime(args) -> Path:
    """Locate the native environment from the same campaign used for PBS submission."""
    root = args.root / campaign_revision(args)
    spatial = args.action.startswith("spatial") or args.action == "train-spatial"
    owner = _output(args)
    alternate = root if spatial else root / "spatial"
    manifests = [owner / "train" / "campaign.json", owner / "campaign.json"]
    if args.action.startswith("spatial-quick"):
        manifests.insert(0, owner / "late-only" / "campaign.json")
    for folder in (owner, owner / "late-only"):
        plan = folder / "reference_plan.json"
        if plan.is_file():
            manifests.append(Path(read(plan)["study"]) / "campaign.json")
    if args.action == "spatial-candidate":
        if getattr(args, "competition", False):
            if getattr(args, "graph_search", False):
                manifests.extend(
                    args.root / revision / "competition-candidate" / "campaign.json"
                    for revision in (args.revision, COMPETITION_REVISION)
                )
            manifests.extend(
                args.root / revision / "response-candidate" / "campaign.json"
                for revision in (args.revision, RESPONSE_REVISION)
            )
            prior = args.root / RESPONSE_REVISION
            manifests.extend(
                (
                    prior / "geometry-candidate" / "campaign.json",
                    prior / "spatial-candidate" / "train" / "campaign.json",
                )
            )
        if getattr(args, "response", False):
            manifests.extend(
                args.root / rev / "geometry-candidate" / "campaign.json"
                for rev in (args.revision, GEOMETRY_REVISION)
            )
            manifests.append(
                args.root
                / GEOMETRY_REVISION
                / "spatial-candidate"
                / "train"
                / "campaign.json"
            )
        if getattr(args, "geometry", False):
            manifests.extend(
                args.root / rev / "spatial-candidate" / "train" / "campaign.json"
                for rev in (args.revision, CONTROL_REVISION)
            )
        manifests.append(
            args.root / PRIOR_SPATIAL / "spatial" / "train" / "campaign.json"
        )
    manifests.extend(
        [
            alternate / "train" / "campaign.json",
            args.study / "campaign.json",
            args.angular / "campaign.json",
        ]
    )
    for path in manifests:
        if path.is_file():
            record = read(path)
            runtime = record.get("runtime") or record.get("parent")
            if runtime:
                return Path(runtime)
    if getattr(args, "graph_search", False):
        raise SystemExit(
            f"No native runtime found. Checked {args.root / PRIOR_SPATIAL / 'spatial' / 'train' / 'campaign.json'}. "
            "Set PC_DISTILLED_ROOT to the original run root or PC_DISTILLED_RUNTIME to the native "
            "directory containing runtime.env, then repeat competition-search."
        )
    raise SystemExit(
        "Set PC_DISTILLED_RUNTIME to the existing native runtime directory."
    )


def _status_heads(output):
    if output.name == "competition-search":
        search = output / "search"
        patch = sum(1 for _ in search.glob("patch_*.json"))
        full = sum(1 for _ in search.glob("full_*.json"))
        sys.stdout.write(f"Graph search saved folds: patch={patch} full={full}.\n")
        exposure = output / "exposure_transfer.json"
        if exposure.is_file():
            from .island_v3_gadi_data import read_result

            info = read_result(exposure)
            sys.stdout.write(
                f"Single-dose transfer on training seeds only. "
                f"Readouts={len(info.get('recipes', []))} selected={info['selected']} "
                f"recipe={info.get('recipe')}. {info.get('reason', '')} {exposure}\n"
            )
    adopted = output / "adopted.json"
    receipt_info = read(adopted) if adopted.is_file() else {}
    heads = receipt_info.get("response_heads")
    if heads:
        groups = heads["inventory_groups"]
        active = sum(row["accepted"] for row in groups.values())
        mode = (
            "accepted"
            if heads["aperture_accepted"]
            else "fallback to "
            + heads["aperture_fallback"]
            + " ("
            + heads["aperture_reason"]
            + ")"
        )
        sys.stdout.write(
            f"Training selection: inventory accepted for {active}/{len(groups)} geometries, "
            f"fallback to {heads['inventory_fallback']}. "
            f"Front rule={heads['front_rule']}. Aperture {mode}.\n"
        )
    if choice := receipt_info.get("competition_report"):
        sys.stdout.write(
            f"Competition {choice['method']} selected={choice['selected']}. {choice['reason']}\n"
        )


def _search_status(output, result):
    if output.name != "competition-search" or not result.get("selection_rejected"):
        return False
    from .island_v3_gadi_data import read_result

    receipt = output / "summary.json"
    decision = read_result(receipt)
    sys.stdout.write(
        f"Graph search rejected. Validation skipped (0/{decision['expected']}). "
        f"full_release_passed=False. Decision: {receipt}\n"
    )
    return True


def _training_status(result):
    missing = [
        Path(result[k])
        for k in ("model", "example_output")
        if not Path(result[k]).is_file()
    ]
    if not missing:
        sys.stdout.write(f"Trained model: {result['model']}" + "\n")
        return True
    for path in missing:
        sys.stdout.write(f"Missing training output: {path}\n")
    return False


def status(output, training):
    """Use small manifests and directory entries; only the PBS report job aggregates fields."""
    receipt = output / ("trained.json" if training else "summary.json")
    count = None
    controller = output / "recovery_state.json"
    state = read(controller) if controller.is_file() else {}
    if not training and output.name in (
        "response-candidate",
        "competition-candidate",
        "competition-search",
    ):
        _status_heads(output)
    if receipt.is_file() and state.get("phase") != "stopped":
        result = read(receipt)
        if training:
            if _training_status(result):
                return
        elif _search_status(output, result):
            return
        elif result.get("complete"):
            scores = output / "scores"
            expected_files = {
                f"{pair['cohort']}_{pair['seed']}_{arm}_z{pair['z']:g}_p{pair['periods']}.json"
                for pair in result["slopes"]
                for arm in ("falling", "rising")
            }
            present = sum((scores / name).is_file() for name in expected_files)
            if present != result["expected"]:
                count = (
                    f"{present}/{result['expected']}. Report requires reconciliation"
                )
            else:
                sys.stdout.write(
                    f"Scored {present}/{result['expected']}. Report: {receipt}\n"
                )
                if "full_release_passed" in result:
                    sys.stdout.write(
                        f"full_release_passed={result['full_release_passed']}\n"
                    )
                if "changed_vs_response" in result:
                    sys.stdout.write(
                        f"Competition changed {result['changed_vs_response']}/{present} response fields.\n"
                    )
                for variant in (
                    "trajectory",
                    "continuous",
                    "geometry",
                    "response",
                    "competition",
                ):
                    row = result.get("summary", {}).get(variant)
                    if not row or "primary_spectra" not in row:
                        continue
                    power = row["primary_spectra"]
                    sys.stdout.write(
                        f"{variant}  MAE={row['mean_mae']:.6g}  "
                        f"response={row['source_response_passed']}/{row['fields']}  "
                        f"islands={row['stable_islands_found']}/{row['stable_islands']}  "
                        f"false={row['false_islands']}  "
                        f"primary={power['measurable_passed']}/{power['measurable_fields']}  "
                        f"reserve={row['reserve_passed']}/{row['fields']}\n"
                    )
                pair = (
                    "competition_minus_response"
                    if "competition_report" in result
                    else "response_minus_geometry"
                )
                for cohort, row in result.get(pair + "_by_cohort", {}).items():
                    d = row["delta"]
                    sys.stdout.write(
                        f"{cohort} ({row['fields']} fields), {pair.replace('_', ' ')}  "
                        f"MAE={d['mean_mae']:+.4g}  "
                        f"islands={d['stable_islands_found']:+d}  false={d['false_islands']:+d}  "
                        f"primary={d['measurable_primary_passed']:+d}  reserve={d['reserve_passed']:+d}  "
                        f"volume_slope={d['volume_slope_passed']:+d}  mass_slope={d['mass_slope_passed']:+d}\n"
                    )
                return
    reset = output / "reset_status.json"
    if not training and (reset.exists() or state):
        phase = state.get("phase") or read(reset)["phase"]
        sys.stdout.write(
            f"Recovery: {phase}. Recorded active workers: {len(state.get('active', {}))}.\n"
        )
        if state.get("error"):
            sys.stdout.write(f"{state['error']}\n")
        present_scores = sum(1 for _ in (output / "scores").glob("*.json"))
        sys.stdout.write(
            f"Saved field scores: {count if count is not None else present_scores}. Output: {output}\n"
        )
        return
    registry = output / "successor_jobs.json"
    jobs = read(registry) if registry.is_file() else {}
    terminal = "standalone_fit" if training else "report"
    attempts = jobs.get(terminal, [])
    jid = attempts[-1].get("job_id") if attempts else None
    sys.stdout.write(f"Output: {output}" + "\n")
    if jid:
        sys.stdout.write(f"Final PBS job: {jid}. Inspect with qstat -x {jid}" + "\n")
    elif attempts:
        sys.stdout.write(
            "Final PBS job ID unconfirmed. Rerun the same submission command to reconcile.\n"
        )
    elif not jobs:
        sys.stdout.write("No PBS submissions recorded.\n")
    if not training:
        if count is None:
            count = sum(1 for _ in (output / "scores").glob("*.json"))
        sys.stdout.write(f"Saved field scores: {count}\n")


def _require_controller():
    from .island_pbs_recovery import CURRENT

    if CURRENT.get() is None:
        raise RuntimeError("Candidate submission requires the bounded PBS controller")


def _candidate(args):
    candidate = args.action == "spatial-candidate"
    if args.action.startswith(("geometry", "response", "competition")) or (
        getattr(args, "geometry", False) and not candidate
    ):
        raise ValueError("Geometry must use the paired PBS controller")
    if candidate:
        _require_controller()
    return candidate


def _reuse_control(args, output, cfg):
    if not getattr(args, "geometry", False):
        return False
    cfg["geometry"] = True
    if getattr(args, "response", False):
        from .island_response_gadi import control_training

        cfg["response"] = True
        if getattr(args, "competition", False):
            cfg["competition"] = True
            if getattr(args, "graph_search", False):
                cfg["graph_search"] = True
                active = output / "campaign.json"
                requested = os.environ.get("PC_EXPOSURE_AUDIT", "0")
                if requested not in ("0", "1"):
                    raise ValueError("PC_EXPOSURE_AUDIT must be 0 or 1")
                if active.is_file():
                    pinned = read(active).get("exposure_audit", False)
                    if requested == "1" and not pinned:
                        raise ValueError(
                            "Existing search did not request exposure transfer"
                        )
                else:
                    pinned = requested == "1"
                if pinned:
                    cfg["exposure_audit"] = True
    else:
        from .island_geometry_gadi import control_training
    return control_training(args.root, output, cfg)


def _search_phase(output, cfg):
    if not cfg.get("graph_search"):
        return "validation"
    from .island_distilled_gadi import _adoption_receipt

    adopted = _adoption_receipt(output, cfg)
    if adopted is None:
        return "training"
    if cfg.get("exposure_audit"):
        from .island_exposure_gadi import ready

        if not ready(output, adopted["model_identity"]):
            return "exposure"
    return "validation" if adopted["competition_report"]["selected"] else "rejected"


def submit(args):
    """Build the train, reference and evaluation dependencies from registered paths."""
    from . import island_distilled_gadi as g
    from . import island_distilled_gadi_train as train

    root = args.root
    science_revision = campaign_revision(args)
    output = _output(args)
    spatial = args.action.startswith("spatial") or args.action == "train-spatial"
    candidate = _candidate(args)
    trained = output / "train"
    study, work, previous, angular = args.study, args.work, args.previous, args.angular
    runtime = args.runtime
    if (
        (previous / "campaign.json").is_file()
        and spatial
        and args.action
        not in (
            "train-spatial",
            "spatial-train",
            "spatial-predict",
        )
    ):
        cfg = read(previous / "campaign.json")
        if cfg["revision"] != previous.name:
            raise ValueError(f"Reference revision differs at {previous}")
        study, work = Path(cfg["study"]), Path(cfg["work"])

    def training(reference_jobs=None):
        # Reuse archived labels and any original production fit already in flight.
        reuse = root / PRIOR_BASE / "train"
        if candidate:
            prior = root / PRIOR_SPATIAL / "spatial" / "train"
            if (prior / "campaign.json").is_file():
                reuse = prior
        return train.submit(
            trained,
            study,
            work,
            science_revision,
            runtime,
            upgraded=spatial,
            reuse_train=reuse,
            shared_reference_jobs=reference_jobs,
            **({"continuous": True} if candidate else {}),
        )

    if args.action.endswith("predict"):
        from .island_forecast_pbs import submit_prediction

        if len(args.forecast) not in (3, 4, 5):
            raise ValueError(
                "predict requires INPUT.npz OUTPUT.npz REDSHIFT [BOX_CMPC] [PERIODS]"
            )
        native, dest, z, *rest = args.forecast
        weight_override = os.environ.get("PC_DISTILLED_MODEL")
        weights = (
            Path(weight_override).resolve()
            if weight_override
            else trained / ("trajectory.json" if spatial else "emulator.json")
        )
        source, target = Path(native).resolve(), Path(dest).resolve()
        if not source.is_file() or target in (source, weights):
            raise ValueError("Provide an existing input and a distinct forecast output")
        deps = []
        if not weights.is_file():
            if weight_override:
                raise FileNotFoundError(weights)
            deps = [training()]
        job = submit_prediction(
            args.repo,
            args.revision,
            output,
            runtime,
            weights,
            source,
            target,
            float(z),
            float(rest[0]) if rest else 256.0,
            int(rest[1]) if len(rest) > 1 else 8,
            deps=deps,
        )
        return job, target
    if args.forecast:
        raise ValueError(f"Unexpected arguments after {args.action}")
    if args.action in ("train", "spatial-train", "train-spatial"):
        return training(), trained / "trained.json"

    from . import island_reference_pbs as refs
    from . import island_successor_gadi as campaign

    quick = args.action.startswith("spatial-quick")
    if quick:
        output = output / "late-only"
    if getattr(args, "recovery_owner", None) or (
        candidate and (output / "reference_plan.json").is_file()
    ):
        bound = g.data.read_result(output / "reference_plan.json")
        study, work, previous, fine, coarse = (
            Path(bound[key]) for key in ("study", "work", "previous", "fine", "coarse")
        )
        if (study / "campaign.json").is_file():
            angular = Path(read(study / "campaign.json")["angular"])
    elif (previous / "campaign.json").is_file():
        up = read(previous / "campaign.json")
        fine, coarse = Path(up["fine"]), Path(up["coarse"])
    else:
        override = os.environ.get("PC_SUCCESSOR_FINE_PATH")
        fine, _ = campaign._fine_root(
            study, args.path_root, previous.name, Path(override) if override else None
        )
        coarse = args.path_root / previous.name / "matched_d384"
    cfg = {
        "revision": science_revision,
        "runtime": str(runtime),
        "spatial": True,
        "multi_epoch": not quick,
        "study": str(study),
        "previous": str(previous),
        "work": str(work),
        "fine": str(fine),
        "coarse": str(coarse),
        "trained": str(trained),
    }
    if candidate:
        cfg["continuous"] = True
    reuse_control = _reuse_control(args, output, cfg)
    phase = _search_phase(output, cfg)
    if phase in ("exposure", "rejected"):
        # Reconcile the terminal decision before requesting any validation fields.
        job = g.schedule_after_training(output, cfg, [], [])
        return job, output / "summary.json"
    training_only = phase == "training"
    ref_jobs = refs.schedule_references(
        args.repo,
        study,
        angular,
        runtime,
        previous,
        work,
        fine,
        coarse,
        output,
        args.revision,
        late_only=quick,
        **(
            {
                "labels_only": True,
                "training_ready": "response_sha256" in cfg,
                **({"training_only": True} if training_only else {}),
            }
            if cfg.get("competition")
            else {}
        ),
    )
    if not training_only and set(ref_jobs.fields) != set(g.cases(not quick)):
        raise ValueError(
            "Reference plan does not cover the registered validation fields"
        )
    fit_job = None if reuse_control else training(ref_jobs.training_fields)
    job = g.schedule_after_training(
        output,
        cfg,
        [fit_job] if fit_job else [],
        ref_jobs.front,
        worker_revision=args.revision,
        field_jobs=ref_jobs.fields,
    )
    return job, output / "summary.json"


@contextmanager
def _controller_lock(output):
    """Give one submitter exclusive control of this full campaign's queue."""
    output.mkdir(parents=True, exist_ok=True)
    with (output / "controller.lock").open("a") as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit(f"A controller is already active at {output}") from None
        yield


def _recover_campaign(args, output):
    """Finish a single clean cancellation before restarting the surviving receipts."""
    from research.pc_transfer_emulator.gadi_campaign.submit import _save

    from .island_pbs_recovery import recover
    from .island_pbs_reset import cancel_campaign

    marker = output / "reset_status.json"
    record = read(marker) if marker.is_file() else {}
    if record.get("phase") != "cancelled":
        if args.action != "spatial-reset":
            raise SystemExit("Run spatial-reset to reconcile the old PBS queue first.")
        _save(marker, {"phase": "cancelling"})
        evidence = cancel_campaign(output)
        _save(marker, {"phase": "cancelled", "evidence": str(evidence)})
    args.recovery_owner = output
    args.forecast = []
    args.action = "spatial-submit"
    recover(args, output)
    sys.stdout.write(f"Recovery complete. Report: {output / 'summary.json'}\n")


def _paired(args, output):
    from .island_pbs_recovery import recover, retry_geometry

    try:
        if getattr(args, "retry_geometry", False):
            retry_geometry(args, output)
        else:
            recover(args, output)
    except FileNotFoundError as error:
        if not getattr(args, "graph_search", False):
            raise
        raise SystemExit(
            f"Missing campaign input: {error}. Restore the indicated archive or its signed companion. "
            f"The previous native training directory is {args.root / PRIOR_SPATIAL / 'spatial' / 'train'}. "
            "Use competition-search-status to inspect the campaign, then competition-search-retry "
            "for a stopped controller or competition-search to resume."
        ) from error


def main():
    """Submit the requested PBS graph or print a progress snapshot."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--resolve-runtime", action="store_true")
    parser.add_argument("--root", type=Path, required=True)
    for name in ("runtime", "study", "work", "previous", "angular", "path-root"):
        parser.add_argument("--" + name, type=Path)
    parser.add_argument(
        "action",
        choices=(
            "spatial",
            "spatial-run",
            "spatial-submit",
            "response-candidate",
            "response-retry",
            "response-status",
            "competition-search",
            "competition-search-status",
            "competition-search-retry",
            "competition-candidate",
            "competition-retry",
            "competition-status",
            "geometry-candidate",
            "geometry-retry",
            "geometry-status",
            "spatial-candidate",
            "spatial-candidate-status",
            "spatial-quick",
            "spatial-quick-submit",
            "spatial-reset",
            "spatial-recover",
            "train",
            "spatial-train",
            "train-spatial",
            "predict",
            "spatial-predict",
            "spatial-status",
            "spatial-quick-status",
            "train-status",
            "spatial-train-status",
        ),
    )
    parser.add_argument("forecast", nargs="*")
    args = parser.parse_args()
    _normalize_action(args)
    if args.resolve_runtime:
        sys.stdout.write(f"{_resolve_runtime(args)}\n")
        return
    if args.action.endswith("status"):
        out = _output(args)
        if "quick" in args.action:
            out /= "late-only"
        if "train" in args.action:
            out /= "train"
        status(out, "train" in args.action)
        return
    if args.action == "spatial-candidate":
        output = _output(args).resolve()
        with _controller_lock(output):
            sys.stdout.write(f"Paired candidate campaign: {output}\n")
            sys.stdout.flush()
            _paired(args, output)
            status(output, False)
        return
    if args.action in (
        "spatial-reset",
        "spatial-recover",
        "spatial",
        "spatial-run",
        "spatial-submit",
    ):
        output = (args.root / campaign_revision(args) / "spatial").resolve()
        with _controller_lock(output):
            if args.action in ("spatial-reset", "spatial-recover"):
                _recover_campaign(args, output)
                return
            if (output / "reset_status.json").exists():
                raise SystemExit(
                    f"Recovery is registered at {output}. Use spatial-recover or spatial-status."
                )
            job, result = submit(args)
    else:
        job, result = submit(args)
    sys.stdout.write(
        (f"Final PBS job: {job}" if job else "Output already available.") + "\n"
    )
    sys.stdout.write(f"Result: {result}" + "\n")


if __name__ == "__main__":
    main()
