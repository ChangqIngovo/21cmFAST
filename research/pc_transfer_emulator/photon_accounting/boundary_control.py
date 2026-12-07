"""Change only the transport boundary on the same two native, matched-budget source maps."""
import argparse
import json
from pathlib import Path

import numpy as np

from research.pc_analytic import solver
from research.pc_analytic.packed_reference import CAMPAIGN_NH, CAMPAIGN_SIGMA
from research.pc_transfer_emulator.validated.run import write
from tools.validate_lagrangian_slope import sha


def compare(folder, directions, doses, threads):
    cases, density = {}, None
    initial = None
    for label, alpha in (("falling", -.5), ("rising", .5)):
        path = folder / f"matched_{label}" / "fields.npz"
        info = json.loads(path.with_name("identity.json").read_text())
        with np.load(path, allow_pickle=False) as data:
            s, c = data["s"], data["c"]
        geometry = (info["seed"], info["z"], info["L"], info["N"], info["hires_density_sha256"])
        if info["arm"] != "matched" or info["alpha_esc"] != alpha or s.shape != (info["N"],) * 3:
            raise ValueError("Expected a matched, cubic native source for each slope")
        if density is not None and (not np.array_equal(density, c) or geometry != initial):
            raise ValueError("The two slopes must share their initial conditions and absorber grid")
        initial, density = geometry, c
        result = cases[label] = {"file_sha256": sha(path), "alpha_esc": alpha,
                                 "emitted_per_H": float(s.sum(dtype=float) / c.sum(dtype=float))}
        for periods in (1, 2):
            # Tiling holds each source, absorber and cell size fixed. Each ray can
            # now traverse twice the original domain before retiring at its boundary.
            tiled_s, tiled_c = (np.tile(a, (periods,) * 3) for a in (s, c))
            boundary = f"trace_{periods}_periods"
            out = solver.solve(tiled_s, tiled_c, box_len=info["L"] * periods, redshift=info["z"],
                               nH_mean_comoving_cm3=CAMPAIGN_NH, sigma_cm2=CAMPAIGN_SIGMA,
                               directions=directions, exposure_steps=doses,
                               exhaustion_tolerance=1e-7, threads=threads, boundary="source_periodic_cube")
            audit = out["audit"]
            if not audit["complete"] or not audit["ledger_passed"] or audit["unemitted_photons"] != 0:
                raise ValueError(f"Incomplete transport comparison for {label}, {boundary}")
            x = 1 - out["ionized"] / tiled_c
            tile = x[:len(c), :len(c), :len(c)]
            repeat_error = float(np.max(np.abs(x - np.tile(tile, (periods,) * 3))))
            if repeat_error > 1e-9:
                raise ValueError("Duplicating the source volume broke periodic symmetry")
            result[boundary] = {"xHI_volume": float(x.mean()), "xHI_mass": float(np.average(x, weights=tiled_c)),
                                "neutral_core_cells_per_original_box": int((tile > .9).sum()),
                                "tile_translation_max_abs_error": repeat_error,
                                "escaped_per_H": audit["escaped_photons"] / audit["atom_total"],
                                **{k: audit[k] for k in ("emitted", "absorbed", "atom_total", "remaining_photons",
                                                         "escaped_photons", "relative_photon_residual")}}
            print(label, boundary, result[boundary]["xHI_volume"], flush=True)
    if not np.isclose(cases["rising"]["emitted_per_H"], cases["falling"]["emitted_per_H"], rtol=1e-6, atol=0):
        raise ValueError("Input source budgets did not match")
    contrasts = {b: {key: cases["rising"][b][key] - cases["falling"][b][key]
                     for key in ("xHI_volume", "xHI_mass")} for b in ("trace_1_periods", "trace_2_periods")}
    return dict(seed=initial[0], z=initial[1], box_cMpc=initial[2], grid=initial[3],
                IC_sha256=initial[4], directions=directions, doses=doses, exhaustion_tolerance=1e-7,
                method="characteristic", source_kernel=solver.build_identity(), cases=cases,
                rising_minus_falling=contrasts)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--coeval", type=Path, nargs="+", required=True,
                     help="One directory per seed, each containing matched_{rising,falling}/fields.npz")
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--directions", type=int, default=24)
    cli.add_argument("--doses", type=int, default=8)
    cli.add_argument("--threads", type=int, default=1)
    args = cli.parse_args()
    comparisons = [compare(p, args.directions, args.doses, args.threads) for p in args.coeval]
    seeds = [r["seed"] for r in comparisons]
    if len(set(seeds)) != len(seeds) or len({(r["z"], r["grid"]) for r in comparisons}) != 1:
        raise ValueError("Supply distinct seeds at one redshift and grid resolution")
    write(args.output, dict(seeds=seeds, comparisons=comparisons))
