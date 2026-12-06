"""Reproduce the paired L-INTEGRAL slope experiment through the native C ABI."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from cffi import FFI


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src/py21cmfast/src"
TEMPLATE = ROOT / "research/pc_transfer_emulator/native_replay/native_template.json"
SLOPES = {"falling": -0.5, "flat": 0.0, "rising": 0.5}

# C representations of the choices used by the pinned fiducial template.
ENUMS = {
    "ST": 1, "EH": 0, "hmf-interpolation": 2, "2LPT": 2, "spherical-tophat": 0,
    "L-INTEGRAL": 2, "MASS-LIMITED": 0, "no-photoncons": 0, "sharp-k": 1,
    "none": 0, "GAUSS-LEGENDRE": 1, "NONE": 0,
}
LOG10_PARAMETERS = {
    "F_STAR10_ACG", "F_STAR7_MCG", "F_ESC10_ACG", "F_ESC7_MCG", "M_TURN_STELLAR_FEEDBACK",
    "ION_Tvir_MIN", "LX_OVER_SFR_ACG", "LX_OVER_SFR_MCG", "X_RAY_Tvir_MIN",
    "UPPER_STELLAR_TURNOVER_MASS",
}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check(status, name):
    if status:
        raise RuntimeError(f"{name} returned native status {status}")


class Native:
    def __init__(self, library, grid, src, template, tables):
        self.grid = grid
        self.ffi = ffi = FFI()
        headers = ("_inputparams_wrapper.h", "_outputstructs_wrapper.h", "_functionprototypes_wrapper.h")
        ffi.cdef("".join((src / h).read_text() for h in headers) + "double T_RECFAST(float,int);")
        self.c = c = ffi.dlopen(str(library.resolve()))
        records = json.loads(template.read_text())
        self.params = []
        for cls, section in (
            ("SimulationOptions", "simulation_options"), ("MatterOptions", "matter_options"),
            ("CosmoParams", "cosmo_params"), ("AstroParams", "astro_params"),
            ("AstroOptions", "astro_options"),
        ):
            p = ffi.new(cls + " *")
            supported = dict(ffi.typeof(p[0]).fields)
            for name, val in records[section].items():
                if name not in supported or val is None:
                    continue
                if name in LOG10_PARAMETERS:
                    val = 10.**val
                setattr(p, name, ENUMS[val] if isinstance(val, str) else val)
            self.params.append(p)
        sim, mat, cos, self.astro, self.opts = self.params
        if grid < 2:
            raise ValueError("HII_DIM must be at least two")
        sim.HII_DIM, sim.DIM, sim.BOX_LEN, sim.N_THREADS = grid, 3 * grid, 256., 1
        cos.OMl = 1 - records["cosmo_params"]["OMm"]
        if self.astro.R_BUBBLE_MAX < max(self.astro.R_BUBBLE_MIN, 0.620350491 * sim.BOX_LEN / grid):
            raise ValueError("The chosen grid has no native ES filtering radii")
        if (mat.SOURCE_MODEL != 2 or mat.POWER_SPECTRUM != 0 or self.opts.RECOMB_MODEL
                or self.opts.USE_TS_FLUCT or self.opts.USE_MCGS or self.opts.USE_REIONIZATION_PHOTOHEATING_FEEDBACK
                or not mat.MINIMIZE_MEMORY or mat.PERTURB_ON_HIGH_RES):
            raise ValueError("This replay requires the archived L-INTEGRAL coeval template")
        self.tables = ffi.new("CosmoTables *", {"ps_norm": 0.8102, "USE_SIGMA_8": True, "V_CB_AVG": 27.})
        self.directory = ffi.new("char[]", str(tables.resolve()).encode())
        c.config_settings.external_table_path = self.directory
        c.config_settings.wisdoms_path = self.directory
        c.Broadcast_struct_global_all(*self.params, self.tables)
        c.init_ps()
        c.initialize_sigma_tables(5e2, 1e20)
        check(c.T_RECFAST(100., 1), "T_RECFAST")

    def box(self, cls, full=False):
        ptr = self.ffi.new(cls + " *")
        arrays = {}
        if full:
            for name, spec in self.ffi.typeof(ptr[0]).fields:
                if spec.type.kind == "pointer" and spec.type.item.cname == "float":
                    n = self.grid * (3 if name.startswith("hires_") else 1)
                    arrays[name] = np.zeros((n, n, n), np.float32)
                    setattr(ptr, name, self.ffi.from_buffer("float[]", arrays[name]))
        return ptr, arrays

    def source(self, ic, density, z, slope, photon_yield):
        self.opts.PHOTON_CONS_TYPE = 0
        self.astro.ALPHA_ESC = slope
        self.astro.POP2_ION = photon_yield
        field, arrays = self.box("EmissivityFields", True)
        halo, _ = self.box("HaloCatalog")
        ts, _ = self.box("TsBox")
        prev, _ = self.box("IonizedBox")
        check(self.c.ComputeEmissivityFields(z, ic, density, halo, ts, prev, field), "ComputeEmissivityFields")
        return field, arrays

    def ionize(self, ic, density, src, z, mode):
        self.opts.PHOTON_CONS_TYPE = mode
        previous_density, _ = self.box("PerturbedField")
        # NumPy owns the C arrays throughout the native call.
        previous, _old_arrays = self.box("IonizedBox", True)
        ts, _ = self.box("TsBox")
        field, arrays = self.box("IonizedBox", True)
        arrays["neutral_fraction"].fill(1.)
        check(self.c.ComputeIonizedBox(z, -1., density, previous_density, previous, ts, src, ic, field),
              "ComputeIonizedBox")
        return field, arrays["neutral_fraction"]

    def pair(self, ic, density, capacity, z, slope, photon_yield, target):
        src, arrays = self.source(ic, density, z, slope, photon_yield)
        if target is not None:
            nominal = arrays["n_ion"].mean(dtype=float)
            if nominal > 0:
                photon_yield *= target / nominal
                src, arrays = self.source(ic, density, z, slope, photon_yield)
            elif target > 0:
                raise ValueError("The nominal source is zero at a positive fiducial budget")
        s = arrays["n_ion"]
        q = s.sum(dtype=np.longdouble)
        if target is not None and abs(float(q / s.size) - target) > 1e-6 * target:
            raise ValueError("Regenerated source does not match the fiducial budget")
        _, stock = self.ionize(ic, density, src, z, 0)
        box, corrected = self.ionize(ic, density, src, z, 4)
        for field in (stock, corrected):
            if not np.isfinite(field).all() or not ((field >= 0) & (field <= 1)).all():
                raise ValueError("Native neutral field exceeds its physical range")
        total = capacity.sum(dtype=np.longdouble)
        used = (capacity * (1. - corrected.astype(float))).sum(dtype=np.longdouble)
        scale = q if q > 0 else 1.
        residual = abs(q - used - box.pc_remaining_photons) / scale
        gap = abs(min(q, total) - used)
        if (q < 0 or box.pc_status not in (1, 2, 3) or box.pc_remaining_photons < 0
                or abs(q - box.pc_photons) > 1e-12 * q or residual > 1e-9
                or gap > box.pc_count_tolerance + 1e-12 * q):
            raise ValueError("Delivered field and source fail native accounting verification")
        numbers = dict(stock_volume=stock.mean(dtype=float), stock_mass=(capacity * stock).sum(dtype=float)/total,
                       global_volume=corrected.mean(dtype=float), global_mass=(capacity * corrected).sum(dtype=float)/total,
                       emitted_per_atom=q/total, effective_pop2_ion=photon_yield, relative_ledger=residual,
                       relative_utilization_gap=gap/scale, pending=box.pc_remaining_photons,
                       native_status=box.pc_status, native_evaluations=box.pc_evaluations,
                       pc_photons=box.pc_photons, pc_ionized_atoms=box.pc_ionized_atoms,
                       pc_remaining_photons=box.pc_remaining_photons, pc_count_tolerance=box.pc_count_tolerance,
                       pc_boundary_weight=box.pc_boundary_weight, pc_budget_residual=box.pc_budget_residual)
        return {k: float(v) for k, v in numbers.items()}, dict(s=s, c=capacity, x=stock, corrected=corrected)


def run(args):
    if (any(s <= 0 for s in args.seeds) or len(set(args.seeds)) != len(args.seeds)
            or not all(np.isfinite(z) and 0 < z <= 500 for z in args.redshifts)
            or len(set(args.redshifts)) != len(args.redshifts)):
        raise ValueError("Use unique positive seeds and valid coeval redshifts in (0, 500]")
    dest = args.output
    dest.mkdir(parents=True, exist_ok=True)
    p = Native(args.shared_library, args.grid, args.headers, args.template, args.tables)
    rows = []
    for seed in args.seeds:
        ic, initial = p.box("InitialConditions", True)
        check(p.c.ComputeInitialConditions(seed, ic), "ComputeInitialConditions")
        ic_sha = hashlib.sha256(initial["hires_density"]).hexdigest()
        for z in args.redshifts:
            density, evolved = p.box("PerturbedField", True)
            check(p.c.ComputePerturbedField(z, ic, density), "ComputePerturbedField")
            capacity = 1. + evolved["density"].astype(float)
            _, flat = p.source(ic, density, z, 0., 5000.)
            fid = flat["n_ion"].mean(dtype=float)
            for arm in ("original", "matched"):
                values = {}
                for name in ("falling", "rising"):
                    values[name], grids = p.pair(ic, density, capacity, z, SLOPES[name], 5000.,
                                                 fid if arm == "matched" else None)
                    if args.save_fields:
                        folder = dest / f"N{args.grid}" / f"seed{seed}" / f"z{z:g}" / f"{arm}_{name}"
                        folder.mkdir(parents=True, exist_ok=True)
                        tmp = folder / "fields.tmp.npz"
                        np.savez(tmp, **grids)
                        tmp.replace(folder / "fields.npz")
                        meta = dict(seed=seed, z=z, N=args.grid, DIM=3*args.grid, L=256.,
                                    N_THREADS=1, alpha_esc=SLOPES[name], log10_fesc10=-1.22,
                                    arm=arm, hires_density_sha256=ic_sha, native_audit=values[name])
                        (folder / "identity.json").write_text(json.dumps(meta, indent=2) + "\n")
                    del grids
                keys = ("stock_volume", "stock_mass", "global_volume", "global_mass", "emitted_per_atom")
                rows.append(dict(seed=seed, z=z, arm=arm, initial_density_sha256=ic_sha, **values,
                                 rising_minus_falling={k: values["rising"][k] - values["falling"][k] for k in keys}))
            print(f"Completed seed {seed}, z={z:g}", flush=True)
    out = dict(box_cMpc=256, HII_DIM=args.grid, DIM=3*args.grid, threads=1,
               log10_fesc10=-1.22, alpha_esc=[-.5, .5], template_sha256=sha(args.template),
               native_library_sha256=sha(args.shared_library), rows=rows)
    temp = dest / "result.json.tmp"
    temp.write_text(json.dumps(out, indent=2, allow_nan=False) + "\n")
    temp.replace(dest / "result.json")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shared-library", type=Path, required=True, help="Compiled native 21cmFAST shared object")
    parser.add_argument("--grid", type=int, default=32)
    parser.add_argument("--seeds", nargs="+", type=int, default=[107031, 107097, 107137])
    parser.add_argument("--redshifts", nargs="+", type=float, default=[7.5])
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--save-fields", action="store_true")
    parser.add_argument("--headers", type=Path, default=SRC)
    parser.add_argument("--tables", type=Path, default=ROOT / "src/py21cmfast/_data")
    parser.add_argument("--template", type=Path, default=TEMPLATE)
    run(parser.parse_args())
