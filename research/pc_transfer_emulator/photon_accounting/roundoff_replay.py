"""Compare endpoint arithmetic on identical transport inventories for the z=6.1 control."""
import argparse
import ctypes
import hashlib
import json
from pathlib import Path

import numpy as np

from tools.validate_lagrangian_slope import Native, ROOT, SRC, TEMPLATE, check, sha
from research.pc_analytic import packed_reference as pc
from research.pc_transfer_emulator.opacity_network import hybrid
from .finite_controls import score


def inventory(lib, s, c, opacity):
    direction, weight = pc._angles(96, None, None)
    absorbed = np.zeros_like(c)
    pending = np.zeros(1, dtype=np.longdouble)
    escaped = np.zeros(96)
    steps = ctypes.c_int()
    status = lib.pc_packed_reference(len(c), 1, s.ctypes.data, weight.ctypes.data, c.ctypes.data,
                                    direction.ctypes.data, opacity, pc.TOLERANCE, absorbed.ctypes.data,
                                    pending.ctypes.data, escaped.ctypes.data, ctypes.byref(steps))
    if status or np.any((absorbed < 0.) | (absorbed > c)):
        raise ValueError("Invalid native transport")
    return absorbed


def run(args):
    z, seed = 6.1, 107031
    p = Native(args.library, 32, args.headers, args.template, args.tables)
    ic, init = p.box("InitialConditions", True)
    check(p.c.ComputeInitialConditions(seed, ic), "IC")
    density, evolved = p.box("PerturbedField", True)
    check(p.c.ComputePerturbedField(z, ic, density), "density")
    c = 1.+evolved["density"].astype(float)
    _, flat = p.source(ic, density, z, 0., 5000.)
    _, original = p.source(ic, density, z, .5, 5000.)
    matched = 5000.*flat["n_ion"].mean(dtype=float)/original["n_ion"].mean(dtype=float)
    _, field = p.source(ic, density, z, .5, matched)
    s = field["n_ion"].astype(float)

    model = json.loads(args.model.read_text())
    values = tuple(hybrid.run.basis(np.r_[0., hybrid.run.KNOTS, 1.]) @ np.asarray(model["coefficients"]))
    k = pc.CAMPAIGN_NH*pc.CAMPAIGN_SIGMA*(1.+z)**2*256./len(c)*pc.MPC_CM
    baseline, _ = pc._library()
    alternative = hybrid.packed.compile_kernel(Path(hybrid.__file__).with_suffix(".cpp"), values)
    alternative.set_prefix_override.argtypes = [ctypes.c_int]
    alternative.set_prefix_override(-1)
    c_ref = inventory(baseline, s, c, k)
    c_alt = inventory(alternative, s, c, k)
    ref = 1.-c_ref/c
    raw = (c-c_alt)/c
    metrics = {}
    for name, y in (("reference_teacher_convention",ref),
                    ("reference_neutral_inventory",(c-c_ref)/c),
                    ("learned_neutral_inventory",raw),
                    ("learned_teacher_convention",1.-c_alt/c),
                    ("learned_neutral_inventory_roundtrip",1.-(1.-raw))):
        m = score(dict(s=s,c=c),ref,y,box=256.)
        idx = np.flatnonzero(y)
        metrics[name] = dict(MAE=m["MAE_vs_finite"], max_raw_power_error=m["max_primary_fractional_power_error"],
                             max_normalized_power_error=m["max_primary_normalized_fractional_power_error"],
                             count_nonzero=len(idx), nonzero_flat_index=idx.tolist(), nonzero_xHI=y.ravel()[idx].tolist(),
                             arrays_match_reference=bool(np.array_equal(y,ref)))
    out = dict(seed=seed,z=z,alpha_esc=.5,arm="matched",dimension=32,box_cMpc=256.,matched_pop2_ion=matched,
               c_sha256=hashlib.sha256(c).hexdigest(),s_fp64_sha256=hashlib.sha256(s).hexdigest(),
               ic_sha256=hashlib.sha256(init["hires_density"]).hexdigest(),
               library_sha256=sha(args.library),model_sha256=sha(args.model),
               absorbed_grid_cells_differing=int(np.count_nonzero(c_ref!=c_alt)),
               max_abs_absorbed_cell_difference=float(np.max(np.abs(c_ref-c_alt))),methods=metrics)
    args.output.write_text(json.dumps(out,indent=2,allow_nan=False)+"\n")


if __name__ == "__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--library",type=Path,required=True)
    cli.add_argument("--headers",type=Path,default=SRC)
    cli.add_argument("--template",type=Path,default=TEMPLATE)
    cli.add_argument("--tables",type=Path,default=ROOT/"src/py21cmfast/_data")
    cli.add_argument("--model",type=Path,required=True)
    cli.add_argument("--output",type=Path,required=True)
    run(cli.parse_args())
