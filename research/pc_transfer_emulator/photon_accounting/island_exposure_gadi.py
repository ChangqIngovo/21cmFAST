"""Transfer the small-box spatial idea to existing L256 training ICs only.

The response backbone has already seen these ICs. Only the exposure readout
is held out by seed here. No test data are loaded or used for model selection.
"""

import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import perf_counter

import numpy as np

from research.pc_transfer_emulator.gadi_campaign.submit import _save

from . import island_aperture_training as metrics
from . import island_competition_gadi as competition
from . import island_exposure as encoder
from . import island_exposure_numpy as training
from . import island_exposure_training as recipes
from . import island_geometry_gadi as geometry
from . import island_geometry_model as proposal
from . import island_learned_inventory as budget
from . import island_spatial_gadi as spatial
from . import island_v3_gadi_data as data
from .island_front_model import local_bound

SCHEMA = "l256-single-dose-encoder-v1"
SAMPLE = 200000


def ready(output, identity):
    """Validate the compact receipt on the login node without opening fields."""
    path = output / "exposure_transfer.json"
    if not path.is_file():
        return False
    summary = data.read_result(path)
    if (
        summary.get("schema") != SCHEMA
        or summary.get("identity") != identity
        or summary.get("complete") is not True
    ):
        raise ValueError("Mismatched exposure transfer receipt")
    if summary.get("selected"):
        model = data.read_result(output / "exposure_readout.json")
        if model.get("parent_sha256") != identity["response"] or data.signed(model)[
            "checksum"
        ] != summary.get("readout_checksum"):
            raise ValueError("Different exposure readout")
    return True


def _cases(control, trajectories, threads):
    expected = {(seed, arm) for seed in spatial.FIT_SEEDS for arm in data.ARMS}
    ics = {}
    for row in trajectories:
        seed, arm = row["seed"], row["arm"]
        key = (seed, arm)
        digest = row["ic_sha256"]
        if (
            key not in expected
            or row["c"].shape != (128,) * 3
            or not digest
            or ics.setdefault(seed, digest) != digest
            or len(set(ics.values())) != len(ics)
            or digest in control["spectral_initial_conditions"]
            or row["stages"][-1] != 32
        ):
            raise ValueError("Invalid or overlapping exposure training inputs")
        expected.remove(key)
        case = {"seed": int(seed), "arm": arm, "ic": digest}
        features = _features(control, row["s"], row["c"], threads)
        if "inputs" in features:
            sys.stdout.write(
                f"Exposure encoder {seed} {arm} {features['encoder_seconds']:.2f} s\n"
            )
            features["inputs"] = (*features["inputs"], row["xhi_stages"][-1])
        yield {**case, **features}
    if expected:
        raise ValueError("Missing L256 training arms")


def _features(control, source, capacity, threads):
    from . import island_exposure_stream as stream

    s, c = budget._fields(source, capacity)
    if c.shape != (128,) * 3:
        raise ValueError("Expected a 128-cubed L256 field")
    geom = {"redshift": data.LATE, "box_len": 256.0, "periods": 8}
    p, d = s / c.mean(), c / c.mean()
    e = float(p.mean())
    start = perf_counter()
    m, reserve = budget.predict_mass(
        control["geometry"]["response_inventory"], s, c, **geom
    )
    info = {"energy": e, "mass": m, "reserve_per_H": reserve}
    if not (0.25 < e < 1.075 and 1.0e-5 < m < 0.9999):
        return {**info, "skip": True}
    x = proposal.propose(control, s, c, m, **geom)
    upper = local_bound(s, c, geom["redshift"], geom["box_len"])
    elapsed = perf_counter() - start
    start = perf_counter()
    t, blocks = stream.encode(p, d, e, threads=threads)
    f, g, _ = encoder.features(p, d, t / e, blocks, x, geom["redshift"])
    return {
        **info,
        "inputs": (f, x, g, upper, d),
        "response_seconds": elapsed,
        "encoder_seconds": perf_counter() - start,
    }


def predict(output, source, capacity, *, redshift, box_len, periods, threads=1):
    """Evaluate the experimental single-dose L256 proposal on native inputs.

    Return the xHI cube and unabsorbed photons per hydrogen. The independent
    graph campaign uses a separate, ordered-dose decoder.
    """
    if (redshift, box_len, periods) != (data.LATE, 256.0, 8):
        raise ValueError("Uncalibrated exposure geometry")
    output = Path(output)
    record = data.read_result(output / "exposure_transfer.json")
    if not record["selected"] or not ready(output, record["identity"]):
        raise ValueError("Exposure readout unavailable")
    control = spatial.module(spatial.CANDIDATE).load(output / "response.json")
    head = data.read_result(output / "exposure_readout.json")
    if head["schema"] != SCHEMA or control["sha256"] != head["parent_sha256"]:
        raise ValueError("Mismatched exposure backbone")
    with competition._serial_blas():
        row = _features(control, source, capacity, threads)
        if row.get("skip"):
            raise ValueError("Outside the fitted exposure or mass range")
        z = _correct(head, row)
    return z, row["reserve_per_H"]


def _correct(head, row):
    f, x, g, u, d = row["inputs"][:5]
    z = encoder.correct(head, f, x, g, u, d, row["mass"])
    if not (
        np.isfinite(z).all()
        and np.all((z >= 0) & (z <= u))
        and abs(np.average(z, weights=d) - row["mass"]) <= 1.0e-10
    ):
        raise ValueError("Exposure prediction violated the prescribed mass or bounds")
    return z


def _sample(row):
    f, *fields = row["inputs"]
    rng = np.random.default_rng([71250, row["seed"], data.ARMS.index(row["arm"])])
    ix = rng.choice(len(f), min(len(f), SAMPLE), replace=False)
    return (f[ix], *[field.ravel()[ix] for field in fields])


def _summary(x, y, d):
    stats = metrics._metrics(x, {"rho": d, "y": y})
    stats["volume_error_pp"] = float((x - y).mean() * 100)
    stats["volume"] = bool(abs(stats["volume_error_pp"]) <= 0.1)
    a, b = (float(np.average(v, weights=d)) for v in (x, y))
    denom = a * a + b * b
    stats["power_error_lower_bound"] = abs(a * a - b * b) / denom if denom else 0.0
    stats["mean_abs_mass_error"] = float(abs(np.average(x - y, weights=d)))
    return stats


def compare(rows, threads, *, steps=None):
    """Withhold both arms together. Never optimize using a withheld target."""
    info = [{k: v for k, v in r.items() if k != "inputs"} for r in rows]
    report = {
        "cases": info,
        "selected": False,
        "folds": [],
        "recipes": [],
        "training_only": True,
        "scope": "Cross-fitted readout on the six shared training fields at z=6.5. The backbone saw all training seeds.",
    }
    seeds = sorted({row["seed"] for row in rows})
    if (
        len(seeds) != 3
        or len(rows) != 6
        or {(r["seed"], r["arm"]) for r in rows}
        != {(s, arm) for s in seeds for arm in data.ARMS}
    ):
        raise ValueError("Expected three complete paired folds")
    if any(r.get("skip") for r in rows):
        report["reason"] = (
            "At least one endpoint outside the registered dose or mass range"
        )
        return report, None
    samples = [_sample(row) for row in rows]

    controls = [_summary(x, y, d) for _, x, _, _, d, y in (r["inputs"] for r in rows)]
    for index, values in enumerate(recipes.RECIPES):
        keys = ("width", "alpha", "factor", "steps", "rate", "smooth")
        if len(values) == 4:
            values = (*values, 0.0025, 0.0025)
        config = dict(zip(keys, values, strict=True))
        if steps is not None:
            config["steps"] = steps
        config["seed"] = 71250 + index
        folds = _folds(rows, samples, seeds, controls, threads, config)
        passed = (
            metrics._select(folds)
            and sum(
                int(r["trial"]["volume"]) - int(r["control"]["volume"]) for r in folds
            )
            >= 0
        )
        report["recipes"].append(
            {
                "index": index,
                "parameters": config,
                "folds": folds,
                "eligible": bool(passed),
            }
        )
    candidates = [r for r in report["recipes"] if r["eligible"]]
    if not candidates:
        report["reason"] = "Training-only spatial guard failed for all readouts"
        return report, None
    best = min(candidates, key=_rank)
    report.update(
        selected=True,
        recipe=best["index"],
        folds=best["folds"],
        reason="Training-only spatial guard passed",
    )
    return report, training.fit(samples, **best["parameters"])


def _rank(trial):
    def total(key):
        return sum(r["trial"][key] for r in trial["folds"])

    return (
        total("missed"),
        total("false"),
        total("wrong_cells"),
        -total("primary"),
        -total("power"),
        -total("volume"),
        total("mae"),
        trial["index"],
    )


def _folds(rows, samples, seeds, controls, threads, config):
    def fit(seed):
        subset = [
            sample
            for row, sample in zip(rows, samples, strict=True)
            if row["seed"] != seed
        ]
        return training.fit(subset, **config)

    with ThreadPoolExecutor(max_workers=min(3, threads)) as executor:
        fits = dict(zip(seeds, executor.map(fit, seeds), strict=True))
    folds = []
    for row, control in zip(rows, controls, strict=True):
        d, y = row["inputs"][-2:]
        start = perf_counter()
        z = _correct(fits[row["seed"]], row)
        readout = perf_counter() - start
        folds.append(
            {
                "seed": row["seed"],
                "arm": row["arm"],
                "readout_seconds": readout,
                "control": control,
                "trial": _summary(z, y, d),
            }
        )
    return folds


def run(output, cfg, threads, identity):
    """Run a separate training diagnostic and publish an atomic result in PBS."""
    if not cfg.get("graph_search") or not cfg.get("exposure_audit") or not identity:
        raise ValueError("Exposure audit requires a signed graph adoption")
    if ready(output, identity):
        return
    _, _, control = competition._controls(output, cfg)
    if control["sha256"] != identity["response"]:
        raise ValueError("Mismatched exposure backbone")
    with competition._serial_blas():
        records = geometry._trajectories(Path(cfg["trained"]), control)
        rows = list(_cases(control, records, threads))
        result, head = compare(rows, threads)
    if head is not None:
        model = data.signed(
            dict(
                head,
                schema=SCHEMA,
                gain=1.0,
                training_seeds=sorted(spatial.FIT_SEEDS),
                parent_sha256=control["sha256"],
            )
        )
        _save(output / "exposure_readout.json", model)
        result["readout_checksum"] = model["checksum"]
    _save(
        output / "exposure_transfer.json",
        data.signed(
            dict(
                result, schema=SCHEMA, complete=True, identity=identity, threads=threads
            )
        ),
    )
