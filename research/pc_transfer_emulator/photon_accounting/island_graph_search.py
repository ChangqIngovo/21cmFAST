"""Multi-fidelity search for periodic, native-input graph residuals.

The eight signed trajectory splits supply native predictions and fine targets.
A second, seed-paired sweep adds the ensemble6 trajectories to compare
periodic topology losses. Only the training objective uses target mass.
Each stage resets AdamW, reduces peak learning rate by a factor of 0.65,
and halves the number of entrants within its cohort.

Selection uses a one-exposure proxy on 180 historical development fields.
Count passes and continuous errors at fixed scientific thresholds. The rank
is a search heuristic. Evaluate the selected full ordered decoder separately.
The --fit action replays a single recipe without reading development fields.
"""

import argparse
import csv
import json
from dataclasses import asdict, dataclass
from itertools import product
from pathlib import Path

import numpy as np
from scipy.special import expit

from research.pc_transfer_emulator.validated.run import write

from . import island_aperture as aperture
from . import island_competition_pilot as pilot
from . import island_cubic_graph as graph
from . import island_distilled_score as score
from . import island_geometry_model as geometry
from . import island_graph_pilot_fit as base
from . import island_graph_training as training
from . import island_latent_trajectory as decoder
from . import island_learned_inventory as inventory
from . import island_projected_training as projected


@dataclass(frozen=True)
class Trial:
    """One optimizer and architecture configuration, including the training seed."""

    name: str
    seed: int
    lr: float
    spectrum: float
    mask: float
    volume: float
    huber: float
    ce: float = 0.15
    emphasis: float = 1.5
    terminal: int = 2
    schedule: str = "cosine"
    kind: str = "straight"
    depth: int = 4
    width: int = 32
    warm: bool = True
    topology: float = 0.0
    positive: float = 1.0


# The v6 evaluation is now part of model selection. Pin these cohorts so
# adding a future panel to the scoring registry never expands this search.
PANELS = (*pilot.DEV, "spectrum_v6", "transfer_v6")


def _cold(name, seed, lr, spectrum, mask, volume, huber, kind, depth, width):
    return Trial(
        name,
        seed,
        lr,
        spectrum,
        mask,
        volume,
        huber,
        kind=kind,
        depth=depth,
        width=width,
        warm=False,
    )


TRIALS = (
    Trial("balanced", 71101, 0.00022, 0.014, 0.12, 0.3, 0.009),
    Trial("fourier", 71102, 0.00021, 0.060, 0.12, 0.3, 0.009, terminal=3),
    Trial("mask", 71103, 0.00023, 0.010, 0.65, 0.3, 0.009, emphasis=4),
    Trial("volume", 71104, 0.00018, 0.014, 0.12, 1.2, 0.009, schedule="linear"),
    Trial("sharp", 71105, 0.00025, 0.008, 0.15, 0.2, 0.003, ce=0.08),
    Trial("smooth", 71106, 0.00034, 0.025, 0.2, 0.4, 0.025, ce=0.3, schedule="linear"),
    Trial("voxel", 71107, 0.00028, 0, 0, 0, 0.007, ce=0, emphasis=0, terminal=1),
    Trial("axial", 71108, 0.0004, 0.020, 0.2, 0.3, 0.009, kind="axial"),
    Trial("deep", 71109, 0.00038, 0.020, 0.2, 0.3, 0.009, depth=5),
    Trial("wide", 71110, 0.00038, 0.020, 0.2, 0.3, 0.009, width=48),
    Trial("terminal", 71111, 0.0002, 0.032, 0.04, 0.2, 0.005, terminal=5),
    Trial("axialdeep", 71112, 0.0004, 0.012, 0.24, 0.3, 0.008, kind="axial", depth=5),
    _cold("pool24", 71201, 0.004, 0.004, 0.10, 0.2, 0.009, "pool", 5, 24),
    _cold("pool40", 71202, 0.003, 0.012, 0.25, 0.3, 0.007, "pool", 4, 40),
    _cold("small", 71203, 0.004, 0.008, 0.08, 0.2, 0.008, "straight", 3, 16),
    _cold("shallow", 71204, 0.003, 0.008, 0.16, 0.5, 0.01, "straight", 2, 40),
    _cold("regular", 71205, 0.003, 0.014, 0.12, 0.3, 0.009, "straight", 4, 32),
    _cold("large", 71206, 0.0025, 0.02, 0.08, 0.2, 0.007, "straight", 4, 48),
    _cold("paired", 71207, 0.003, 0.012, 0.15, 0.3, 0.009, "axial", 3, 24),
    _cold("radial", 71208, 0.0025, 0.009, 0.25, 0.3, 0.009, "axial", 4, 32),
)

# Pair every topology setting with the same example order under both seeds.
TOPOLOGY = tuple(
    Trial(
        name,
        seed,
        0.0003,
        0.014,
        0.12,
        0.3,
        0.009,
        topology=strength,
        positive=positive,
    )
    for names, strength, positive in (
        (("more", "repeat"), 0.0, 1.0),
        (("soft", "repeatsoft"), 0.12, 1.0),
        (("core", "repeatcore"), 0.48, 1.0),
        (("precision", "repeatprecision"), 0.48, 0.45),
    )
    for name, seed in zip(names, (71301, 71307), strict=True)
)


def _topology(x, y, positive):
    """BCE gradient for isolated neutral cells and connected face pairs.

    Soft singleton membership is p_i times the probability that all six
    periodic face neighbours are absent. Soft edge membership is p_i p_j.
    These local events are proxies for small islands and broken connections.
    The 0.020 prediction temperature is folded into the loss coefficient.
    """
    if x.ndim != 3 or len(set(x.shape)) != 1 or x.shape != y.shape:
        raise ValueError("Periodic island loss requires a complete cube")
    idx = graph.neighbours(len(x))
    p = expit((x.ravel() - 0.9) / 0.020)
    t = expit((y.ravel() - 0.9) / 0.004)
    peers, targets = p[idx], t[idx]
    singleton = p * np.prod(1 - peers, axis=0)
    label = t * np.prod(1 - targets, axis=0)
    # d weighted BCE / d log(singleton). Each cell occurs at its own
    # centre (positive factor) and in six neighbouring products (negative).
    g = (1 - label) * singleton / (1 - singleton) - positive * label
    grad = (1 - p) * g - p * np.sum(g[idx], axis=0)
    edges = peers * p
    edge_labels = targets * t
    grad += (1 - p) * np.sum((edges - edge_labels) / (1 - edges), axis=0) / 3
    return grad.reshape(x.shape)


def _gradient(logits, upper, rho, y, trial, *, topology_fn=_topology):
    """Differentiate all terms through the implicit mass projection."""
    if trial.spectrum and (y.ndim != 3 or len(set(y.shape)) != 1):
        raise ValueError("The Fourier objective requires a complete cube")
    m = np.average(y, weights=rho)
    x = projected._capped_odds(logits, upper, rho, m)
    frac = np.divide(x, upper, out=np.zeros_like(x), where=upper > 0)
    delta = x - y
    emphasis = 1 + trial.emphasis * np.exp(-0.5 * ((y - 0.9) / 0.07) ** 2)
    emphasis /= max(1.0, (emphasis * (upper > 0.001)).sum())
    dx = emphasis * delta / np.hypot(delta, trial.huber)
    if trial.spectrum and m > 0.003:
        dx += trial.spectrum * projected._spectrum(x, y, rho)[1]
    if trial.volume:
        bias = delta.mean()
        dx += trial.volume * bias / np.hypot(bias, 0.0008) / delta.size
    if trial.mask:
        error = expit((x - 0.9) / 0.025) - expit((y - 0.9) / 0.004)
        dx += trial.mask * error / max(1.0, (upper > 0.85).sum())
    if trial.topology:
        dx += (
            trial.topology
            * topology_fn(x, y, trial.positive)
            / max(1.0, (upper > 0.85).sum())
        )
    velocity = x * (1 - frac)
    grad = velocity * dx + trial.ce * emphasis * delta
    normal = velocity * rho
    if normal.sum() <= 1.0e-16:
        return np.zeros_like(logits)
    return grad - normal * (grad.sum() / normal.sum())


def _initialize(trial, start):
    """Preserve the starting function when expanding hidden width or adding hops."""
    import torch
    from torch import nn

    torch.manual_seed(trial.seed)
    net = base._torch_model(trial.kind, trial.depth)
    w = trial.width
    if w != 32:
        net.encoder = nn.Linear(24, w)
        net.decoder[0] = nn.Linear(w, 24)
        for k in range(trial.depth):
            net.edge[k] = nn.Linear(
                w + (graph.KINDS.index(trial.kind) * 8 if k else 0), 8
            )
            net.vertex[k] = nn.Linear(w + (24 if trial.kind == "axial" else 16), w)
    if trial.warm:
        weights = graph.parameters(start)
        if (
            start["kind"] != "straight"
            or len(weights) != 22
            or weights[1].size != 32
            or w < 32
            or trial.depth < 4
            or trial.kind == "pool"
        ):
            raise ValueError("Expected an expandable 4-hop straight graph")
        with torch.no_grad():

            def copy(layer, i):
                a, b = weights[i : i + 2]
                # Map the old hidden units and relocate the message columns.
                layer.weight[: len(b)].zero_()
                if a.shape[0] > 32:
                    layer.weight[: len(b), w : w + a.shape[0] - 32].copy_(
                        torch.from_numpy(a[32:].T)
                    )
                    a = a[:32]
                layer.weight[: len(b), : len(a)].copy_(torch.from_numpy(a.T))
                layer.bias[: len(b)].copy_(torch.from_numpy(b))

            copy(net.encoder, 0)
            for k in range(4):
                copy(net.edge[k], 2 + 4 * k)
                copy(net.vertex[k], 4 + 4 * k)
            for k in range(4, trial.depth):
                net.vertex[k].weight.zero_()
                net.vertex[k].bias.zero_()
            copy(net.decoder[0], -4)
            copy(net.decoder[2], 20)
    return net


def _pack(examples):
    import torch

    idx = {}
    full = []
    for row in examples:
        n = len(row["y"])
        if n not in idx:
            idx[n] = torch.from_numpy(graph.neighbours(n).astype(np.int64))
        full.append(
            (
                torch.from_numpy(row["f"]),
                idx[n],
                row["l"],
                row["rho"],
                row["u"],
                row["y"],
                row["k"],
            )
        )
    if not full:
        raise ValueError("No training exposures")
    return full


def _train(trial, net, full, stage, steps):
    import torch

    rng = np.random.default_rng([trial.seed, stage])
    data = [r for r in full for _ in range(trial.terminal if r[-1] == 32 else 1)]
    lr = trial.lr * 0.65**stage
    optimizer = torch.optim.AdamW(net.parameters(), lr=lr)
    for i in range(steps):
        if i % len(data) == 0:
            order = rng.permutation(len(data))
        f, idx, odds, rho, u, y, _ = data[order[i % len(data)]]
        optimizer.zero_grad(set_to_none=True)
        correction = net(f, idx).view(y.shape)
        grad = _gradient(odds + correction.detach().numpy(), u, rho, y, trial)
        correction.backward(torch.from_numpy(grad.astype("f")))
        torch.nn.utils.clip_grad_norm_(net.parameters(), 0.3, error_if_nonfinite=True)
        phase = i / steps
        factor = (
            1 - phase if trial.schedule == "linear" else (1 + np.cos(np.pi * phase)) / 2
        )
        optimizer.param_groups[0]["lr"] = lr * (0.05 + 0.95 * factor)
        optimizer.step()


def _development(control, refs):
    dev = []
    for panel in PANELS:
        for case in score._cases(panel).values():
            s, c = score._native(case)
            z = case[2]
            geom = {"redshift": z, "box_len": len(c) * 2}
            mass, q = inventory.predict_mass(
                control["geometry"]["response_inventory"], s, c, **geom
            )
            raw, u, pieces, channels = geometry._components(control, s, c, mass, **geom)
            x = geometry._front(control, raw, u, pieces, channels, c, mass)
            x = aperture.apply(
                control["geometry"]["aperture"], s, c, x, u, mass, *pieces, redshift=z
            )
            f, odds = graph.inputs(c / c.mean(), s / c.mean(), u, x, *pieces, z)
            truth, budget, _ = score._reference(refs / panel, case, 1536, s, c)
            coarse = score._reference(refs / panel, case, 384, s, c)[0]
            dev.append(
                (
                    (f, odds, x, u, c, mass),
                    (
                        truth,
                        coarse,
                        s,
                        c,
                        z,
                        2 * len(c),
                        {"predicted_unabsorbed": q * c.sum()},
                        budget,
                    ),
                )
            )
    return dev


def _measure(dev, member, *, gain=1.0, guard=False):
    # Convert JSON arrays once when screening many small fields.
    head = {
        "schema": graph.SCHEMA,
        "members": [dict(member, weights=graph.parameters(member))],
        "gain": gain,
        "boundary_guard": guard,
    }
    rows = []
    for inputs, args in dev:
        x = graph.correct(head, *inputs)
        rows.append(score.study.assess(x, *args))
    result = dict(
        cases=len(rows),
        mae=float(np.mean([r["mae"] for r in rows])),
        volume_mae=float(
            np.mean([abs(r["mean_xhi"] - r["reference_xhi"]) for r in rows])
        ),
        joint=sum(r["scientific_pass"] for r in rows),
        primary=sum(r["power"]["primary_pass"] for r in rows),
        **{k: sum(r["gates"][k] for r in rows) for k in rows[0]["gates"]},
        **{k: sum(r["mask"][k] for r in rows) for k in ("tp", "fp", "fn")},
        **{
            k: sum(r["islands"][k] for r in rows)
            for k in (
                "stable_teacher_islands",
                "stable_teacher_islands_recovered",
                "false_islands",
            )
        },
    )
    return result


def _ranking(m):
    """Weight joint passes twice as much as shell passes, with credit for objects."""
    return (
        4 * m["joint"]
        + 2 * m["power"]
        + 2 * m["primary"]
        + m["objects"]
        + m["global_mean"]
        + m["grid"]
        + 0.5 * (m["stable_teacher_islands_recovered"] - m["false_islands"])
        - 0.03 * (m["fp"] + m["fn"])
        - 10000 * m["mae"]
        - 5000 * m["volume_mae"]
    )


BUDGETS = {True: (1400, 3000, 4800), False: (1800, 4000, 10000)}
EXPANDED = (*base.SPLITS, "ensemble6")
EXTRA_STEPS = (1200, 2400, 3600)


def _splits(trial):
    return EXPANDED if trial in TOPOLOGY else base.SPLITS


def _schedule(trial):
    return EXTRA_STEPS if trial in TOPOLOGY else BUDGETS[trial.warm]


def _config(trial):
    values = asdict(trial)
    # The first screening round did not include topology terms.
    if trial not in TOPOLOGY:
        values.pop("topology")
        values.pop("positive")
    return values


def _head(control, initial, trial, member, steps):
    return {
        "schema": graph.SCHEMA,
        "members": [member],
        "training_seeds": pilot._training(_splits(trial)),
        "gain": 1.0,
        "recipe": "graph_search",
        "parameters": _config(trial),
        "stage_steps": list(steps),
        "steps": sum(steps),
        "initial_sha256": initial["sha256"] if trial.warm else None,
        "parent_sha256": control["sha256"],
    }


def _origin(control, initial, splits):
    """Refuse data overlap or a conditional (teacher-mass) initialization."""
    pilot._validate(initial, control)
    decoder._verify(control)
    held = {case[0] for panel in PANELS for case in score._cases(panel).values()}
    if set(pilot._training(splits)).intersection(
        held | set(control["spectral_training_seeds"])
    ):
        raise ValueError("Selection or calibration cohort overlaps graph training")
    start = initial["geometry"]["graph"]
    if (
        start.get("recipe") != "predicted"
        or start.get("steps") != 36000
        or start["parent_sha256"] != control["sha256"]
        or start["training_seeds"] != pilot._training(base.SPLITS)
        or len(start["members"]) != 1
    ):
        raise ValueError(
            "Warm start must match the frozen predicted-mass training cohort"
        )
    return start["members"][0]


def _examples(control, root, splits):
    for split in splits:
        yield from training.examples(control, pilot.rows(root, (split,)))


def fit(control, initial, root, name, stage=2):
    """Reproduce one candidate from signed trajectories without opening validation data."""
    import torch

    torch.set_num_threads(1)
    trial = {t.name: t for t in (*TRIALS, *TOPOLOGY)}[name]
    schedule = _schedule(trial)
    if not 0 <= stage < len(schedule):
        raise ValueError("Invalid fidelity stage")
    splits = _splits(trial)
    origin = _origin(control, initial, splits)
    net = _initialize(trial, origin)
    full = _pack(_examples(control, root, splits))
    for i, steps in enumerate(schedule[: stage + 1]):
        _train(trial, net, full, i, steps)
    return _head(control, initial, trial, net.export(), schedule[: stage + 1])


def _race(control, initial, full, dev, out, origin, groups):
    baseline = _measure(dev, origin)
    with (out / "scores.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(
            stream,
            fieldnames=[*_config(groups[0][0]), "stage", "steps", "score", *baseline],
        )
        writer.writeheader()
        writer.writerow(
            dict(
                name="origin",
                stage=-1,
                steps=36000,
                score=_ranking(baseline),
                **baseline,
            )
        )
        for trials in groups:
            schedule = _schedule(trials[0])
            active = [(t, _initialize(t, origin)) for t in trials]
            for stage, steps in enumerate(schedule):
                evaluated = []
                for trial, net in active:
                    _train(trial, net, full, stage, steps)
                    member = net.export()
                    metrics = _measure(dev, member)
                    sofar = schedule[: stage + 1]
                    head = _head(control, initial, trial, member, sofar)
                    rank = _ranking(metrics)
                    write(out / f"{trial.name}_{sum(sofar)}.json", head)
                    writer.writerow(
                        dict(
                            **_config(trial),
                            stage=stage,
                            steps=sum(sofar),
                            score=rank,
                            **metrics,
                        )
                    )
                    stream.flush()
                    evaluated.append((rank, trial, net))
                evaluated.sort(key=lambda r: r[0], reverse=True)
                active = [(t, net) for _, t, net in evaluated[: len(active) // 2]]


def search(control, initial, root, refs, out, *, expanded=False):
    """Halve each architecture cohort independently, resetting AdamW each stage."""
    import torch

    torch.set_num_threads(1)
    out.mkdir(exist_ok=True, parents=True)
    groups = (
        [TOPOLOGY]
        if expanded
        else [[t for t in TRIALS if t.warm == warm] for warm in BUDGETS]
    )
    splits = _splits(groups[0][0])
    origin = _origin(control, initial, splits)
    full = _pack(_examples(control, root, splits))
    dev = _development(control, refs)
    _race(control, initial, full, dev, out, origin, groups)


def guard_screen(control, initial, refs, out, paths):
    """Compare fixed gains with the existing neutral-boundary guard on historical panels."""
    origin = _origin(control, initial, EXPANDED)
    dev = _development(control, refs)
    _guard_comparison(dev, control, origin, out, paths)


def _guard_comparison(dev, control, origin, out, paths):
    out.mkdir(parents=True, exist_ok=True)
    with (out / "guard.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(
            stream,
            fieldnames=["name", "gain", "guard", "score", *_measure(dev, origin)],
        )
        writer.writeheader()
        for path in [None, *paths]:
            if path is None:
                name, member = "origin", origin
            else:
                head = json.loads(path.read_text())
                trial = Trial(**head["parameters"])
                if (
                    trial not in (*TRIALS, *TOPOLOGY)
                    or head["parent_sha256"] != control["sha256"]
                    or head["training_seeds"] != pilot._training(_splits(trial))
                ):
                    raise ValueError("Unexpected graph search candidate")
                name, member = path.stem, head["members"][0]
            for gain, guard in product((1.0, 0.75, 0.5), (False, True)):
                metrics = _measure(dev, member, gain=gain, guard=guard)
                writer.writerow(
                    dict(
                        name=name,
                        gain=gain,
                        guard=guard,
                        score=_ranking(metrics),
                        **metrics,
                    )
                )
                stream.flush()


def main(argv=None):
    """Run the initial search, the expanded topology sweep, or one fixed replay."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--release",
        type=Path,
        required=True,
        help="Directory with response.json and extended.json",
    )
    parser.add_argument(
        "--data",
        type=Path,
        required=True,
        help="Registered trajectories and refs/ root",
    )
    parser.add_argument("--out", type=Path, required=True)
    action = parser.add_mutually_exclusive_group()
    action.add_argument(
        "--expanded",
        action="store_true",
        help="Use ensemble6 and paired topology ablations",
    )
    action.add_argument("--fit", choices=[t.name for t in (*TRIALS, *TOPOLOGY)])
    action.add_argument("--guard", nargs="+", type=Path, help="Graph heads to rescore")
    parser.add_argument(
        "--stage",
        type=int,
        choices=(0, 1, 2),
        default=2,
        help="Stop the fixed replay at this stage",
    )
    args = parser.parse_args(argv)
    control = decoder.load(args.release / "response.json")
    initial = decoder.load(args.release / "extended.json")
    if args.fit:
        head = fit(control, initial, args.data, args.fit, args.stage)
        write(args.out / f"{args.fit}_{head['steps']}.json", head)
    elif args.guard:
        guard_screen(control, initial, args.data / "refs", args.out, args.guard)
    else:
        search(
            control,
            initial,
            args.data,
            args.data / "refs",
            args.out,
            expanded=args.expanded,
        )


if __name__ == "__main__":
    main()
