"""Time the stock PC teacher and frozen surrogate on the same in-memory coeval."""
import argparse
import json
from pathlib import Path
from statistics import median
import time

import numpy as np

from research.pc_analytic import solver
from research.pc_analytic_emulator.late_campaign.neural_runtime import encoder
from research.pc_transfer_emulator import transport
from research.pc_transfer_emulator.dose_network import network
from . import run


def benchmark(source, capacity, model, redshift, threads, predictor):
    solver.build_identity()
    if predictor == "dose_network":
        network.kernel()
        network._stencils(len(capacity))
    else:
        transport._geometry(len(capacity))
        tiny = np.ones((8, 8, 8))
        encoder.exposure(tiny * 1.01, tiny, threads=threads)
        transport.features(tiny * 1.01, tiny, layers=1, threads=threads)
    trials = []
    for method in ("teacher", "emulator", "emulator", "teacher", "teacher", "emulator"):
        wall = time.monotonic()
        cpu = time.process_time()
        if method == "teacher":
            solved = solver.solve(source, capacity, box_len=run.BOX, redshift=redshift,
                                  nH_mean_comoving_cm3=run.N_H, sigma_cm2=run.SIGMA,
                                  directions=96, exposure_steps=32, threads=threads,
                                  boundary="source_periodic_cube", transport_mode="characteristic")
            if not (solved["audit"]["complete"] and solved["audit"]["ledger_passed"]):
                raise ValueError("Reference solve failed its photon audit")
            field = 1. - solved["ionized"] / capacity
            del solved
        elif predictor == "dose_network":
            field, _ = network.predict(model, source, capacity, redshift, box=run.BOX, threads=threads)
        else:
            field, _, _ = run.predict(model, source, capacity, redshift, threads)
        dt_cpu = time.process_time() - cpu
        dt_wall = time.monotonic() - wall
        trial = dict(method=method, wall_seconds=dt_wall, process_cpu_seconds=dt_cpu,
                     xHI_mean=float(field.mean()))
        trials.append(trial)
        print(trial, flush=True)
    result = dict(redshift=redshift, HII_DIM=run.DIM, DIM=run.HIRES, box_cMpc=run.BOX,
                  threads=threads, layers=run.LAYERS, predictor=predictor, rows=trials, compiler=solver.build_identity())
    for key in ("wall_seconds", "process_cpu_seconds"):
        t, e = (median(row[key] for row in trials if row["method"] == m)
                for m in ("teacher", "emulator"))
        result[key] = dict(teacher_median=t, emulator_median=e, speedup=t/e)
    return result


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data", required=True, type=Path)
    cli.add_argument("--method", choices=["ordered32", "dose_network"], default="ordered32")
    cli.add_argument("--model", type=Path)
    cli.add_argument("--z", type=float, default=6.25)
    cli.add_argument("--seed", type=int, default=34792)
    cli.add_argument("--threads", type=int, default=1)
    cli.add_argument("--output", type=Path, required=True)
    args = cli.parse_args()
    if not 1 <= args.threads <= 32:
        cli.error("Use 1 to 32 threads")
    with np.load(args.data/f"field_{args.seed}_{args.z:g}.npz", allow_pickle=False) as f:
        s, c = (np.asarray(f[k], float) for k in ("s", "c"))
    model_path = args.model or (Path(network.__file__).with_name("l64_model.json")
                                if args.method == "dose_network" else run.HERE/"l64_model.json")
    results = benchmark(s, c, json.loads(model_path.read_text()), args.z, args.threads, args.method)
    run.write(args.output, dict(seed=args.seed, **results))


if __name__ == "__main__":
    main()
