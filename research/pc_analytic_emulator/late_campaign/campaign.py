"""Prepare matched 128³ fields and index the preregistered seed splits on Gadi."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import tempfile

HERE = Path(__file__).resolve().parent
SPLITS = {
    "train": (341101, 341102, 341103, 341104),
    "validation": (341201, 341202),
    "blind": (341301, 341302),
    "regression": (95417,),
}
COARSE = [i / 2 for i in range(40, 5, -1)]
REDSHIFTS = sorted(set(COARSE).union(i / 10 for i in range(60, 71)), reverse=True)


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(4 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def read(path):
    return json.loads(path.read_text())


def freeze(path, data):
    if path.is_file():
        if read(path) != data:
            raise ValueError(f"Campaign identity differs in {path}. Choose another output.")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as tmp:
        json.dump(data, tmp, indent=2, allow_nan=False)
        tmp.write("\n")
        name = tmp.name
    os.replace(name, path)


def protocol(root, parent, v2, series, regression):
    for source in (parent, v2, series, regression, HERE):
        if source.is_relative_to(root) or root.is_relative_to(source):
            raise ValueError("Choose output separate from code, frozen runtimes and regression data")
    code = [*HERE.glob("*.py"), *HERE.glob("*.pbs"), HERE / "submit.sh",
            *HERE.parent.glob("late_*.py")]
    data = {"box_len": 256, "dimension": 128, "highres_dimension": 384, "threads": 32,
            "splits": {s: list(x) for s, x in SPLITS.items()}, "redshifts": REDSHIFTS,
            "diagnosed_seed_grid": COARSE, "parent": str(parent), "v2": str(v2),
            "series": str(series), "regression": str(regression),
            "parent_protocol": digest(parent / "evaluation/protocol.json"),
            "v2_release": digest(v2 / "SHA256SUMS"), "series_release": digest(series / "SHA256SUMS"),
            "code": {str(p.relative_to(HERE.parent)):digest(p) for p in sorted(code)}}
    freeze(root / "protocol.json", data)


def generate_seed(root, parent, v2, seed):
    from series_teacher import generate
    from run_series import run_epoch

    if seed not in (*SPLITS["train"], *SPLITS["validation"], *SPLITS["blind"]):
        raise ValueError("Seed is not scheduled for new simulation")
    output = root / f"seed{seed}"
    records = generate(parent, output / "simulation", seeds=[seed], redshifts=REDSHIFTS,
                       dimension=128, highres_dimension=384, threads=32)
    rows = sorted(records, key=lambda r:-r["redshift"])
    initial = {r["initial_conditions_sha256"] for r in rows}
    if ([r["redshift"] for r in rows] != REDSHIFTS or len(initial) != 1
            or any(r["seed"] != seed or r["dimension"] != 128 for r in rows)):
        raise ValueError("Incomplete or unpaired native/teacher fields")
    index = []
    for row in rows:
        z = row["redshift"]
        item = run_epoch(row, output / "epochs" / f"z{z:.12g}", v2, seed, z, 128)
        index.append(item)
        print(f"seed={seed} z={z:g} frozen v2 + teacher ready", flush=True)
    freeze(output / "epoch_index.json", index)
    freeze(output / "completed.json", {"complete":True, "seed":seed, "output_HII_DIM":128,
           "initial_conditions_sha256":initial.pop(), "epoch_index_sha256":digest(output/"epoch_index.json")})


def indexed_records(directory, split, seed, redshifts):
    completed = read(directory / "completed.json")
    index = directory / "epoch_index.json"
    if (completed.get("complete") is not True or completed["seed"] != seed
            or completed["output_HII_DIM"] != 128 or digest(index) != completed["epoch_index_sha256"]):
        raise ValueError(f"Incomplete series or invalid epoch index at {directory}")
    rows = read(index)
    if sorted((r["redshift"] for r in rows), reverse=True) != redshifts:
        raise ValueError(f"Missing, duplicate or unexpected epochs at {directory}")
    for row in rows:
        z = row["redshift"]
        if row["seed"] != seed:
            raise ValueError(f"Repeated or mismatched seed {seed} at {index}")
        paths = {k:Path(row[k]).resolve() for k in ("native","pc_teacher","emulator","receipt")}
        if any(not p.is_relative_to(directory) for p in paths.values()):
            raise ValueError(f"Referenced field is outside its run directory: {index}")
        if digest(paths["receipt"]) != row["receipt_sha256"]:
            raise ValueError(f"Changed epoch receipt at {paths['receipt']}")
        identity = read(paths["receipt"])["identity"]
        paired = paths["receipt"].parent / "paired_inputs.json"
        if digest(paired) != identity["paired_inputs_sha256"]:
            raise ValueError(f"Changed pair receipt at {paired}")
        pair = read(paired)
        if ((pair["seed"],pair["redshift"]) != (seed,z)
                or pair["initial_conditions_sha256"] != completed["initial_conditions_sha256"]):
            raise ValueError(f"Input seed or redshift mismatch at {paired}")
        checks = {"native":pair["native_sha256"]["source.npz"], "pc_teacher":pair["teacher_sha256"],
                  "emulator":identity["emulator_field_sha256"]}
        for k, expected in checks.items():
            if digest(paths[k]) != expected:
                raise ValueError(f"Changed {k} field at {paths[k]}")
        yield {"seed":seed,"redshift":z,"split":split,"sha256":checks,
               "initial_conditions_sha256":pair["initial_conditions_sha256"],
               **{k:str(paths[k]) for k in checks}}


def make_manifest(root, regression):
    rows, ic_set = [], set()
    for split,seeds in SPLITS.items():
        for seed in seeds:
            folder = regression if split == "regression" else root / f"seed{seed}"
            expected = COARSE if split == "regression" else REDSHIFTS
            items = list(indexed_records(folder, split, seed, expected))
            ic = items[0]["initial_conditions_sha256"]
            if ic in ic_set:
                raise ValueError("Distinct seeds share an initial-conditions hash")
            ic_set.add(ic)
            rows.extend(items)
    freeze(root / "manifest.json", {"box_len":256., "dimension":128, "records":rows,
                                    "protocol_sha256":digest(root/"protocol.json")})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("plan","generate","index"))
    parser.add_argument("--seed",type=int)
    for name in ("output","parent","v2","series","regression"):
        parser.add_argument("--"+name,type=Path,required=True)
    a = parser.parse_args()
    root, parent, v2, series, regression = [p.resolve() for p in (a.output,a.parent,a.v2,a.series,a.regression)]
    protocol(root, parent, v2, series, regression)
    if a.stage=="generate":
        generate_seed(root, parent, v2, a.seed)
    elif a.stage=="index":
        make_manifest(root, regression)
