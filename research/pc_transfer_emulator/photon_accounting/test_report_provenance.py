"""Software fixtures for Gadi reporting, separate from scientific validation data."""

from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from . import campaign, continuity_check, native_control, submit
from ..budget_match import submit as shards


def sealed(path, data):
    campaign.write(path, dict(**data, score_sha256=campaign.old._checksum(data)))


def fixture(work, seed, epochs):
    """Score actual small arrays, using exact reference fields as positive controls."""
    build = work / "build"
    directory = build / "native_build"
    binary = directory / "source" / "test.bin"
    binary.parent.mkdir(parents=True)
    binary.write_bytes(b"software fixture for checking binary identity")
    binary_sha = campaign.old.stock.digest(binary)
    campaign.write(directory / "build_manifest.json", dict(schema=1, run=str(build.resolve()),
                   extension=binary.name, extension_sha256=binary_sha))
    (build / "revision.txt").write_text(work.name)
    rng = np.random.default_rng(seed)
    capacity = 1. + rng.integers(0, 4, (8, 8, 8)) / 8
    ic_sha = native_control._digest_array(rng.normal(size=(24,) * 3).astype("f4"))

    crossings = []
    for z, base in zip(epochs, (.25, .75), strict=True):
        for case in campaign.CASES:
            offset = {"flat": 0., "falling": -.125, "rising": .125}[case.split("_")[1]]
            closed = np.full(capacity.shape, 1. - base - offset, dtype="f4")
            s = (capacity * (1. - closed)).astype("f4")
            stock = np.asarray(np.clip(1 - s, 0., 1.), dtype="f4")
            fields = dict(s=s, c=capacity, x=stock)
            hashes = campaign.old.stock.fingerprint(fields)
            archive = work / "inputs" / f"z{z:g}" / f"{case}.npz"
            archive.parent.mkdir(exist_ok=True, parents=True)
            np.savez(archive, **fields)
            archive_sha = campaign.old.stock.digest(archive)
            if case == "original_flat":
                flat_archive_sha = archive_sha
            native = dict(archive_sha256=archive_sha, seed=seed, z=z,
                          source_sha256=hashes["s"], capacity_sha256=hashes["c"], initial_density_sha256=ic_sha,
                          archived_stock_xhi_sha256=hashes["x"], stock_xhi_sha256=hashes["x"],
                          xhi_sha256=native_control._digest_array(closed), native_binary_sha256=binary_sha,
                          evidence_mode="archived_source_density", max_abs_stock_xhi_difference=0.,
                          pc_remaining_photons=0., relative_ledger=0.)
            finite, audit = campaign.packed_reference.solve(s, capacity, box_len=256., redshift=z, threads=1)
            learned = dict(escaped=audit["escaped_photons"], unprocessed=audit["unresolved_photons"],
                           relative_ledger=audit["relative_photon_residual"], model_sha256=campaign.MODEL_SHA256)
            corrections = dict(global_budget_ES=(closed, dict(native, photon_cons_type="global-budget"), 1.),
                               continuous_budget_ES=(closed, dict(native, photon_cons_type="continuous-budget"), 1.),
                               periodic=(closed, dict(reservoir=0., relative_photon_residual=0.), 1.),
                               finite_learned=(finite, learned, 1.))
            metrics = campaign.measure(fields, corrections, z, 1)
            identity = dict(commit=work.name, seed=seed, z=z, case=case, archive_sha256=archive_sha,
                            arrays=hashes, ic_sha256=ic_sha, finite_model_sha256=campaign.MODEL_SHA256,
                            baseline_sha256=campaign.old._checksum(metrics["stock_ES"]["spectra"]))
            sealed(work / "scores" / f"seed{seed}" / f"z{z:g}" / f"{case}.json", dict(identity=identity, methods=metrics))
            if z == 7.5 and case.startswith("matched_"):
                idx, _, brackets = continuity_check._brackets(
                    lambda f: np.array([0.75 if f < 1.013 else 0.0]), depth=8)
                changes = {}
                for level, (lo, hi) in brackets.items():
                    left, right = closed * lo, closed * hi
                    changes[level] = continuity_check._response(right, left, capacity, (0, 0, idx[0]),
                                                                 1. - float(right.mean()), 1. - float(left.mean()))
                tests = continuity_check._criteria(changes[4], changes[8])
                crossings.append(dict(seed=seed, z=z, alpha_esc=(-.5 if case.endswith("falling") else .5),
                    archive_sha256=archive_sha, source_sha256=hashes["s"], capacity_sha256=hashes["c"],
                    hires_density_sha256=ic_sha, matched_target_archive_sha256=flat_archive_sha,
                    nested_intervals={n: {"methods": {"continuous_budget_ES": r}} for n, r in changes.items()},
                    stock_archive_reproduced=True, finest_tests={"continuous_budget_ES": tests},
                    continuous_budget_passed=all(tests.values())))
    scan = dict(depth=8, campaign_commit=work.name, cases=crossings, matched_pair_passed=continuity_check._check_pair(crossings),
                all_passed=all(r["continuous_budget_passed"] for r in crossings), native_library_sha256=binary_sha,
                native_template_sha256=campaign.old.stock.TEMPLATE_SHA)
    campaign.write(work / "continuity" / f"seed{seed}.json", scan)
    cell = dict(status="bracketed", selected_cell=[0, 0, 0])
    campaign.write(work / "thresholds" / f"seed{seed}" / "threshold_scan.json",
                   dict(settings=dict(seed=seed), slopes={arm: dict(cell_threshold=cell) for arm in ("falling", "rising")}))
    sealed(work / campaign.ENDPOINT_REPORT, dict(status="scored", archive="software-fixture", commit=work.name,
           seed=105242, z=6., model_sha256=campaign.MODEL_SHA256, campaign_model=True,
           reproduces_historical_teacher_scalars=True, baseline_projection=dict(strict_pass=False, false_saturation=True),
           finite_readout=dict(strict_pass=True, false_saturation=False, strict_failures=[])))


class ReportProvenanceTests(unittest.TestCase):
    def test_complete_report_status_and_invalid_evidence(self):
        seed, epochs = 19, (8., 7.5)
        with TemporaryDirectory() as tmp, patch.object(campaign, "SEEDS", (seed,)), patch.object(
            campaign, "redshifts", return_value=epochs
        ):
            root = Path(tmp)
            work = root / "synthetic"
            fixture(work, seed, epochs)
            campaign.write(root / "campaign.json", dict(commit=work.name))
            campaign.write(submit.receipt(work, f"seed{seed}.0"), dict(commit=work.name, seed=seed, shard=0))

            def report():
                return campaign.report(work, (seed,), epochs)

            def status():
                with (patch.object(submit, "SEEDS", (seed,)), patch.object(shards, "SEEDS", (seed,)),
                      patch.object(shards, "SHARDS", 1), patch.object(sys, "argv", ["submit", "status", "--root", str(root)]),
                      redirect_stdout(io.StringIO()) as output):
                    submit.main()
                return output.getvalue()

            summary = report()
            self.assertTrue(summary["continuous_ES_validation"]["passed"], summary["continuous_ES_validation"])
            finite = summary["production_finite_validation"]
            self.assertTrue(finite["passed"], finite["checks"])
            self.assertGreater(summary["methods"]["finite_learned"]["finite_resolved_order_tests"], 0)
            out = status()
            for msg in ("1/1 shards complete", "continuous_ES_validation: passed", "production_finite_validation: passed"):
                self.assertIn(msg, out)

            path = work / "scores" / f"seed{seed}" / "z8" / "original_rising.json"
            original = path.read_bytes()
            data = campaign.read_sealed(path)
            audit = data["methods"]["continuous_budget_ES"]["audit"]
            audit["xhi_sha256"] = "1" * 64
            sealed(path, data)
            wrong = report()
            self.assertFalse(wrong["continuous_ES_validation"]["passed"])
            self.assertTrue(wrong["production_finite_validation"]["passed"])

            # Two matching audit hashes still have to resolve to the binary that was built.
            path.write_bytes(original)
            data = campaign.read_sealed(path)
            for name in ("global_budget_ES", "continuous_budget_ES"):
                data["methods"][name]["audit"]["native_binary_sha256"] = "1" * 64
            sealed(path, data)
            wrong = report()
            self.assertFalse(wrong["continuous_ES_validation"]["passed"])
            self.assertFalse(wrong["production_finite_validation"]["checks"]["verified_native_replays"])

            # Reversing a resolved measured slope must fail independently of core and power scores.
            path.write_bytes(original)
            data = campaign.read_sealed(path)
            data["methods"]["finite_learned"]["xHI_volume"] = 1.
            sealed(path, data)
            finite = report()["production_finite_validation"]
            self.assertFalse(finite["checks"]["finite_learned_field_power_ledger_and_slope"])
            self.assertIn("production_finite_validation: failed", status())
            path.write_bytes(original)
            data = campaign.read_sealed(path)
            data["identity"]["arrays"]["x"] = "2" * 64
            sealed(path, data)
            finite = report()["production_finite_validation"]
            self.assertFalse(finite["checks"]["verified_archives_and_production_weights"])
            self.assertFalse(finite["checks"]["verified_native_replays"])
            path.write_bytes(original)

            path = work / "continuity" / f"seed{seed}.json"
            scan = json.loads(path.read_text())
            fine = scan["cases"][0]["nested_intervals"]["8"]["methods"]["continuous_budget_ES"]
            fine["max_abs_cell_change"] = .5
            campaign.write(path, scan)
            self.assertFalse(report()["continuous_ES_validation"]["passed"])
            scan["cases"][0]["source_sha256"] = scan["cases"][1]["source_sha256"]
            campaign.write(path, scan)
            with self.assertRaisesRegex(ValueError, "different native inputs or builds"):
                report()
