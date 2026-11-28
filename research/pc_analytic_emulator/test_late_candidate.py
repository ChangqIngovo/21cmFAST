"""Round trip the candidate with paired synthetic cubes and archived-v2-shaped receipts."""

import hashlib
from pathlib import Path
import tempfile
import unittest

import numpy as np

from research.pc_analytic_emulator import late_candidate as lc


def synthetic_case(folder, seed, z, split):
    n = 12
    rng = np.random.default_rng(seed)
    density = np.exp(.2*rng.normal(size=(n,n,n)))
    empty = rng.random((n,n,n))<.75
    source = np.where(empty, 0., density*7.)
    truth = np.zeros_like(density)
    neutral = np.zeros_like(density)
    if z >= 6.5:
        amount = .08 if z==6.5 else .8
        truth[empty] = amount*rng.uniform(.65,1.1,empty.sum())
        neutral[empty] = truth[empty]*(.88 + .06*rng.random(empty.sum()))
    else:
        neutral[empty] = 1.e-6
    ionized = 1.-neutral
    neutral = 1.-ionized
    native = folder / "native"
    v2 = folder / "v2"
    native.mkdir(parents=True)
    v2.mkdir()
    inputs = dict(source=source, capacity=density, native_es_xHI=neutral)
    raw = dict(source=source, capacity=density, native_es_xhi=neutral)
    meta = dict(array_sha256={k:hashlib.sha256(a).hexdigest() for k,a in raw.items()},
                initial_conditions_sha256=f"{seed:064x}",
                identity=dict( redshift=z,extension_sha256="native-runtime",inputs=dict(random_seed=seed,
                       simulation_options=dict(HII_DIM=n,BOX_LEN=256.,N_THREADS=1))))
    lc.write_json(native/"native.json",meta)
    np.savez(native/"source.npz",**raw)
    absorbed = np.sum(density*ionized,dtype=np.longdouble)
    np.savez(v2/"fields.npz",**inputs,xHI=neutral,xHII=ionized,raw_xHI=neutral,raw_xHII=ionized,
             latent_xHII=ionized,predicted_absorbed_photons=float(absorbed),
             predicted_unabsorbed_photons=float(source.sum(dtype=np.longdouble)-absorbed),
             absorption_efficiency=float(absorbed/density.sum()))
    lc.write_json(v2/"report.json",dict(method="frozen_l256_v2_resolution_transfer",
                  complete=True,version_sha256={"lowk_params.json":lc.LOWK_HASH},teacher_calls_in_inference=0,
                  saved_field_photon_ledger={"passed":True}, redshift=z, box_len_cMpc=256,
                  implementation_sha256="test-adapter",field_sha256=lc.sha(v2/"fields.npz"),
                  native_physics=dict(sha256=lc.sha(native/"native.json"),native_array_hashes_verified=True)))
    np.savez(folder/"label.npz",**inputs,teacher_xHI=truth)
    return dict(seed=seed,redshift=z,split=split,initial_conditions_sha256=meta["initial_conditions_sha256"],
                native=str(native/"source.npz"),emulator=str(v2/"fields.npz"),pc_teacher=str(folder/"label.npz"))


class CandidateTest(unittest.TestCase):
    def test_train_freeze_infer_and_score(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            records = [synthetic_case(tmp_path/f"{s}_{z}", s,z,split)
                       for s,split in ((71,"train"),(72,"train"),(73,"train"),(75,"blind"))
                       for z in (8.,6.5,6.)]
            manifest, model = tmp_path/"manifest.json", tmp_path/"model.json"
            lc.write_json(manifest, dict(box_len=256.,dimension=12,records=records))
            candidate = lc.fit(manifest,model)
            assert candidate["training_seeds"] == [71,72,73]
            report = lc.evaluate(manifest,model,"blind",tmp_path/"blind.json")
            assert report["expected_coverage_verified"] and {r["seed"] for r in report["snapshots"]} == {75}
            case = records[-2]
            # Remove every teacher field before serving the saved candidate.
            for r in records:
                Path(r["pc_teacher"]).unlink()
            result = lc.serve(model,case["native"],case["emulator"],None,case["redshift"],tmp_path/"pred")
            assert result["teacher_calls_in_inference"]==0 and result["saved_field_photon_ledger"]["passed"]
            with np.load(tmp_path/"pred"/"fields.npz") as out:
                assert np.array_equal(out["xHI"],1.-out["xHII"])
            records[-1]["split"]="train"
            lc.write_json(manifest,dict(box_len=256.,dimension=12,records=records))
            with self.assertRaisesRegex(ValueError, "cross-split"):
                lc.manifest_rows(manifest)
