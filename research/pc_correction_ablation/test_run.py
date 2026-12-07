"""Integration of the four frozen-control arms with local synthetic paired snapshots."""
import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from research.pc_analytic_emulator.late_campaign.neural_runtime import sampling_fit as fit
from research.pc_mass_diagnostic import run as replay
from . import run


class AblationRun(unittest.TestCase):
    def test_training_only_then_four_arms_and_atomic_reports(self):
        z = 6.25
        rng = np.random.default_rng(2349)
        def cube():
            cap = rng.uniform(.75, 1.25, (8, 8, 8))
            source = cap * np.where(np.indices(cap.shape)[0] < 4, 2.35, .05)
            upper = fit.experiment.local_bound(source, cap, z, fit.gadi.BOX)
            native = np.clip(upper + .035*rng.normal(size=cap.shape), 0., 1.)
            teacher = np.where(rng.random(cap.shape) < .6, .99*upper, .09*upper)
            return native, source, cap, teacher, None, None
        train_seed, dev_seed = 77011, fit.DEV_SEED
        arrays = {train_seed: cube(), dev_seed: cube()}
        x, s, c, y = arrays[train_seed][:4]
        upper = fit.experiment.local_bound(s, c, z, fit.gadi.BOX)
        weights = fit.network.fit([(x,s,c,z,upper,y)], epochs=1)
        weights_hash = fit.experiment._digest(weights)
        with TemporaryDirectory() as temp:
            root = Path(temp)
            folder = root/"fits/n12"
            folder.mkdir(parents=True)
            output = root/"results"
            checkpoint = root/".results-heads.json"
            manifest = dict(train_seeds=[train_seed], training_code_sha256="controls", physics_identity="test",
                            records={str(k):str(k) for k in arrays}, source_code_sha256="sealed-fit",
                            parent_protocol_sha256="finite-teacher")
            origin = dict(train_seeds=[train_seed], training_code_sha256="controls", physics_identity="test",
                          fit_options={})
            fit.archive.freeze(folder/"model.json", dict(weights, training_provenance=origin, weights_sha256=weights_hash))
            fit.archive.freeze(folder/"inputs.json", manifest)
            for seed, role, filename in ((train_seed, "in_sample", "training_late.csv"),
                                         (dev_seed, "development", "rows.csv")):
                native, source, cap, truth = arrays[seed][:4]
                u = fit.experiment.local_bound(source, cap, z, fit.gadi.BOX)
                p, reserve = fit.network.predict(weights, native, source, cap, z, u, box_len=fit.gadi.BOX)
                metrics = fit.experiment._score(fit.experiment.METHOD, fit.experiment.bounded_field(p,u),
                                                reserve,native,source,cap,truth,u,fit.gadi.BOX)
                replay.write_csv(folder/filename, [dict(seed=seed,z=z,role=role,dimension=128,input_kind="coeval",**metrics)])
            (folder/"shells.csv").write_text("fixture")
            fit.archive.freeze(folder/"summary.json", {})
            fit.archive.freeze(folder/"outputs.json", fit.output_receipt(folder))
            (root/"jobs").mkdir()
            (root/"jobs/fit_12.sha256").write_text(f"{fit.archive.digest(folder/'outputs.json')}  fits/n12/outputs.json\n")
            inputs = manifest, [dict(seed=train_seed, redshift=z)], [dict(seed=dev_seed, redshift=z)], None
            fail = True
            def load(row):
                if row["seed"] == dev_seed:
                    self.assertTrue(checkpoint.exists(), "development field opened before model freeze")
                    if fail:
                        raise RuntimeError("interrupted evaluation")
                return arrays[row["seed"]]
            with (patch.object(fit, "CODE_ROOT", root/"code"), patch.object(fit,"inputs_for",return_value=inputs),
                  patch.object(fit,"load",side_effect=load), patch.object(fit,"verify_cache"),
                  patch.object(fit,"BASE_SEEDS",(train_seed,)), patch.object(fit,"IN_SAMPLE_Z",(z,)),
                  patch.object(fit.gadi,"EVAL_EPOCHS",[z])):
                with self.assertRaisesRegex(RuntimeError,"interrupted"):
                    run.run(root,root,output)
                self.assertFalse(output.exists())
                fail = False
                with patch.object(run,"train_heads",side_effect=AssertionError("unexpected refit")):
                    run.run(root,root,output)
                    run.run(root,root,output)
            with (output/"rows.csv").open() as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual(len(rows), 8)
            self.assertFalse(checkpoint.exists())
            for split in ("in_sample", "development"):
                arms = {r["arm"]:r for r in rows if r["split"] == split}
                self.assertEqual(set(arms),set(run.ARMS))
                for arm in run.ARMS:
                    row = arms[arm]
                    self.assertEqual(int(row["core_fn"]), int(row["new_fn"]) + int(row["persistent_fn"]))
                    self.assertEqual(row["ledger_passed"], "True")
                for no_spatial, with_spatial in (("baseline","spatial_only"),("budget_only","joint")):
                    self.assertAlmostEqual(float(arms[no_spatial]["predicted_mass"]),
                                           float(arms[with_spatial]["predicted_mass"]), places=13)
                    self.assertEqual(arms[no_spatial]["predicted_unabsorbed_photons"],
                                     arms[with_spatial]["predicted_unabsorbed_photons"])
            report = json.loads((output/"summary.json").read_text())
            self.assertEqual(len(report["development_at_z6_25"]),4)
            self.assertEqual(report["subsets"]["development_late"]["joint"]["epochs"],1)
            receipt = json.loads((output/"outputs.json").read_text())
            self.assertEqual(receipt["outputs"], {p:fit.archive.digest(output/p) for p in run.PRODUCTS})
