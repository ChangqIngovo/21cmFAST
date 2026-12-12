"""Select the small-volume candidate on development data, then score sealed panels."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from research.pc_transfer_emulator.validated.run import write

from . import island_competition_front as front
from . import island_competition_inventory as compact
from . import island_competition_model as experiment
from . import island_competition_spectra as spectra
from . import island_cubic_graph as graph
from . import island_distilled_score as score
from . import island_geometry_data as cohort
from . import island_geometry_pilot as prior
from . import island_graph_pilot_fit as fit_graph
from . import island_latent_trajectory as decoder
from . import island_ordered_pilot as pilot
from . import island_response_pilot as response
from . import island_survival_inventory as survival

DEV = (*response.PANELS, response.EXTRA_PANEL)
BLIND = ("spectrum_v6", "transfer_v6")
FIXED = ("fineearly", "finelearn", "finewide", "reservoir", "knee", "transition")
FRONT = (*response.SPLITS, "transition")
EXPANDED = (*FIXED, "ensemble6")
RECIPES = {
    "pool": ("pool", 18000),
    "straight": ("straight", 26000),
    "axial": ("axial", 26000),
    "predicted": ("predicted", 26000),
    "extended": ("predicted", 36000),
}
CONTROL = "response"


def rows(root, splits):
    """Load signed training trajectories in the declared split order."""
    return [r for k in splits for r in prior._rows(root / k, cohort.SPLITS[k])]


def _training(splits):
    return sorted({c[0] for k in splits for c in cohort.SPLITS[k].values()})


def build_network(control, recipe, member):
    """Bind a graph to its full training lineage and fixed recipe."""
    kind, stop = RECIPES[recipe]
    if member["kind"] != fit_graph.CONFIGS[kind][0]:
        raise ValueError("Mismatched graph architecture")
    return {
        "schema": graph.SCHEMA,
        "members": [member],
        "training_seeds": _training(fit_graph.SPLITS),
        "gain": 1.0,
        "recipe": kind,
        "steps": stop,
        "parent_sha256": control["sha256"],
    }


def inventory_model(control, records, kind):
    """Fit one scalar law from the same finite-dose training cohort."""
    extra = {}
    fit = compact.fit if kind == "competition" else survival.fit
    if kind == "inverse":
        from . import island_inverse_inventory

        fit = island_inverse_inventory.fit
    elif kind == "product":
        extra.update(algebraic=True)
    elif kind not in ("competition", "survival"):
        raise ValueError("Unknown reserve family")
    inventory = fit(
        control["parent"]["inventory"],
        prior._inventory(records),
        training_seeds=set(control["training_seeds"]) | set(prior._seeds(records)),
        field_model=control["geometry"]["fields"][0],
        directions=1536,
        **extra,
    )
    if not any(k in inventory for k in ("survival", "competition", "inverse")):
        raise ValueError("Missing late inventory calibrator")
    return inventory


def _validate(model, control):
    decoder._verify(model)
    if model["sha256"] != control["sha256"] and (
        model["geometry"].get("response_sha256") != control["sha256"]
        or model["parent"] != control["parent"]
        or not set(control["training_seeds"]) <= set(model["training_seeds"])
    ):
        raise ValueError("Unexpected response lineage")
    used = set(model["training_seeds"]) | set(model["spectral_training_seeds"])
    held = {c[0] for p in (*DEV, *BLIND) for c in score._cases(p).values()}
    if held & used:
        raise ValueError("Development or blind IC used in fitting")


def _fit(out, root, name):
    control = decoder.load(out / "response.json")
    if name in RECIPES:
        recipe, stop = RECIPES[name]
        member = fit_graph.fit(control, rows(root, fit_graph.SPLITS), recipe, stop=stop)
        model = experiment.extend(control, network=build_network(control, name, member))
    elif name == "front":
        head = front.fit(
            control,
            (prior._rows(root / k, cohort.SPLITS[k]) for k in FRONT),
            training_seeds=_training(FRONT),
        )
        model = experiment.extend(control, front=head)
    elif name in ("guard", "guard_predicted", "guard_extended"):
        network = decoder.load(
            out / ("axial.json" if name == "guard" else name[6:] + ".json")
        )["geometry"]["graph"]
        head = decoder.load(out / "front.json")["geometry"]["competition_front"]
        model = experiment.extend(
            control, network=dict(network, boundary_guard=True), front=head
        )
    elif name.endswith("_tail"):
        previous = decoder.load(out / (name.removesuffix("_tail") + ".json"))
        data = rows(root, FIXED)
        head = spectra.fit_control(previous, data, training_seeds=prior._seeds(data))
        model = experiment.extend(previous, spectra=dict(head, tail_only=True))
    else:
        family, sep, kind = name.rpartition("_")
        if not sep:
            raise ValueError("Expected a registered graph or an inventory ablation")
        previous = decoder.load(out / (family + ".json"))
        parts = previous["geometry"]
        inventory = inventory_model(control, rows(root, EXPANDED), kind)
        model = experiment.extend(
            control,
            inventory=inventory,
            network=parts.get("graph"),
            front=parts.get("competition_front"),
        )
    _validate(model, control)
    decoder.save(out / (name + ".json"), model)


def _path(out, model, panel):
    return out / panel / model["sha256"] / "forecast.json"


def _verify_forecast(out, model, panel):
    path = _path(out, model, panel)
    info = score._receipt(path)
    if (
        info["panel"] != panel
        or info["model_sha256"] != model["sha256"]
        or info["runtime_sources"] != score._implementation(model, decoder)
        or set(info["files"]) != set(score._cases(panel))
    ):
        raise ValueError("Wrong checkpoint, inference implementation or panel")
    return path


def _summary(records):
    stats = prior._summary(records)
    stats["spectra"] = response._diagnostic(records)
    return stats


def _development(out, refs, name):
    model = decoder.load(out / (name + ".json"))
    _validate(model, decoder.load(out / "response.json"))
    files = [_verify_forecast(out, model, p) for p in DEV]
    results = []
    for p, f in zip(DEV, files, strict=True):
        record = score._score(refs / p, f)
        results.append(record)
        write(out / f"{p}_{name}.json", record)
    write(
        out / f"{name}_dev.json",
        {
            "model": model["sha256"],
            "scores": _summary(results),
            "history": prior._steps(results[DEV.index("history_v2")]["fields"]),
        },
    )


def _guard(stats, control):
    """Screen for gains without sacrificing the response model's main outcomes."""
    return (
        stats["mean_MAE"] < control["mean_MAE"]
        and stats["monotone_and_continuous"] == stats["fields"]
        and stats["max_relative_ledger"] <= score.study.LEDGER_TOL
        and all(stats["mask"][k] <= control["mask"][k] for k in ("fp", "fn"))
        and stats["islands"]["stable_teacher_islands_recovered"]
        >= control["islands"]["stable_teacher_islands_recovered"]
        and stats["islands"]["false_islands"] <= control["islands"]["false_islands"]
        and all(
            stats[k] >= control[k]
            for k in (
                "primary_passed",
                "all_shells_measurable_passed",
                "placement_passed",
                "joint",
            )
        )
        and all(stats["passed"][k] >= v for k, v in control["passed"].items())
        and stats["mean_abs_mass_error"] <= control["mean_abs_mass_error"] + 1e-14
    )


def _rank(stats):
    return (
        -stats["joint"],
        -stats["primary_passed"],
        -stats["all_shells_measurable_passed"],
        stats["mean_MAE"],
    )


def lock(out, names):
    """Commit the candidate set and the selection before any blind scoring."""
    if CONTROL not in names or len(set(names)) != len(names) or len(names) < 2:
        raise ValueError("Expected the frozen response and distinct candidates")
    data = {}
    control = decoder.load(out / "response.json")
    for name in names:
        model = decoder.load(out / (name + ".json"))
        _validate(model, control)
        info = json.loads((out / f"{name}_dev.json").read_text())
        for p in DEV:
            _verify_forecast(out, model, p)
        if info["model"] != model["sha256"] or info["scores"]["fields"] != sum(
            len(score._cases(p)) for p in DEV
        ):
            raise ValueError("Mismatched development results")
        data[name] = info
    eligible = [k for k in names if _guard(data[k]["scores"], data[CONTROL]["scores"])]
    selected = (
        min(eligible, key=lambda k: _rank(data[k]["scores"])) if eligible else CONTROL
    )
    plan = {
        "development": data,
        "eligible": eligible,
        "selected": selected,
        "panels": list(BLIND),
    }
    with (out / "selection.json").open("x") as handle:
        json.dump(plan, handle, sort_keys=True, indent=2, allow_nan=False)
        handle.write("\n")


def _paired(records, candidate):
    """Resample whole initial conditions with both arms kept together."""
    entries = {}
    for p in BLIND:
        for key, case in score._cases(p).items():
            seed = case[0]
            base, trial = [records[k, p]["fields"][key] for k in (CONTROL, candidate)]
            row = entries.setdefault(seed, np.zeros(6))
            row[0] += 1
            row[1] += base["mae"]
            row[2] += trial["mae"]
            row[3] += int(trial["scientific_pass"] and trial["response"]["pass"]) - int(
                base["scientific_pass"] and base["response"]["pass"]
            )
            if not base["power"]["reference_within_one_ulp_of_ionized"]:
                row[4] += 1
                row[5] += int(trial["power"]["primary_pass"]) - int(
                    base["power"]["primary_pass"]
                )
    data = np.array(list(entries.values()))
    rng = np.random.default_rng(106004)
    total = data[rng.integers(len(data), size=(10000, len(data)))].sum(1)

    def interval(num, den):
        return (
            np.quantile(num[den > 0] / den[den > 0], [0.025, 0.975]).tolist()
            if np.any(den > 0)
            else None
        )

    return {
        "initial_conditions": len(data),
        "draws": len(total),
        "lower_mae_ics": int(np.sum(data[:, 2] < data[:, 1])),
        "higher_mae_ics": int(np.sum(data[:, 2] > data[:, 1])),
        "relative_mae_reduction_95": interval(total[:, 1] - total[:, 2], total[:, 1]),
        "joint_pass_fraction_change_95": interval(total[:, 3], total[:, 0]),
        "active_primary_pass_fraction_change_95": interval(total[:, 5], total[:, 4]),
    }


def _blind(out, refs):
    plan = json.loads((out / "selection.json").read_text())
    models = {
        name: decoder.load(out / (name + ".json")) for name in plan["development"]
    }
    paths = {}
    for name, model in models.items():
        _validate(model, models[CONTROL])
        if plan["development"][name]["model"] != model["sha256"]:
            raise ValueError("Model changed after selection")
        for p in BLIND:
            paths[name, p] = _verify_forecast(out, model, p)
    results = {}
    for (name, p), path in paths.items():
        results[name, p] = score._score(refs / p, path)
        write(out / f"{p}_{name}.json", results[name, p])
    summary = {
        "selection_sha256": score._hash(out / "selection.json"),
        "chosen_on_development": plan["selected"],
        "selected_minus_response_by_seed": _paired(results, plan["selected"]),
    }
    for group, panels in (("all", BLIND), *((p, (p,)) for p in BLIND)):
        summary[group] = {
            name: _summary([results[name, p] for p in panels]) for name in models
        }
    write(out / "ISLAND_COMPETITION_SUMMARY.json", summary)
    records = [
        row
        for name, model in models.items()
        for p in (*DEV, *BLIND)
        for row in pilot._panel_rows(out, name, p, model)
    ]
    with (out / "ISLAND_COMPETITION_PILOT.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(
            handle, fieldnames=list(records[0]), lineterminator="\n"
        )
        writer.writeheader()
        writer.writerows(records)


def main(argv=None):
    """Reproduce the fit, model selection and locked comparison."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "action", choices=["fit", "freeze", "development", "lock", "score", "stress"]
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--data", type=Path)
    parser.add_argument("--model", nargs="+")
    parser.add_argument("--panel", choices=(*DEV, *BLIND))
    args = parser.parse_args(argv)
    out = args.output
    if args.action in ("fit", "development", "score") and not args.data:
        parser.error("--data is required")
    if args.action == "score":
        _blind(out, args.data)
        return
    if not args.model:
        parser.error("--model is required")
    if args.action == "lock":
        lock(out, args.model)
        return
    for name in args.model:
        if args.action == "fit":
            _fit(out, args.data, name)
        elif args.action == "development":
            _development(out, args.data, name)
        elif args.action == "freeze":
            if not args.panel:
                parser.error("Specify a single registered --panel")
            if args.panel in BLIND:
                plan = json.loads((out / "selection.json").read_text())
                if (
                    plan["development"][name]["model"]
                    != decoder.load(out / (name + ".json"))["sha256"]
                ):
                    raise ValueError("Blind forecast absent from selection")
            score._forecast(
                out,
                decoder.load(out / (name + ".json")),
                panel=args.panel,
                predictor=decoder,
            )
        else:
            write(
                out / f"{name}_stress.json",
                prior.stress(decoder.load(out / (name + ".json"))),
            )


if __name__ == "__main__":
    main()
