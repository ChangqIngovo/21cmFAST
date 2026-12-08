from contextlib import redirect_stdout
import csv
import io
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from . import campaign, conservative, submit


class AccountingCampaignTests(unittest.TestCase):
    def test_small_grid_runs_through_real_reference_and_published_report(self):
        seed = 19
        epochs = (8., 7.)
        with TemporaryDirectory() as tmp:
            work = Path(tmp) / "rev"
            for z, supply in zip(epochs, (.3, .95)):
                for i, case in enumerate(campaign.CASES):
                    c = np.ones((8,8,8))
                    c[0] = 1.05
                    s = np.full_like(c, supply * (1+i*.001))
                    closed, audit = conservative.solve(s, c)
                    x = np.ones_like(c)
                    native_audit = dict(pc_remaining_photons=audit["reservoir"], relative_ledger=audit["relative_photon_residual"])
                    finite, finite_audit = campaign.packed_reference.solve(s, c, box_len=256., redshift=z, threads=1)
                    # Subtract a constant from B. Raw nonzero Fourier modes stay identical while mean B changes.
                    shifted = finite - .035*np.mean(finite*c)/c
                    mock_audit = dict(escaped=finite_audit["escaped_photons"], unprocessed=finite_audit["unresolved_photons"],
                                      relative_ledger=finite_audit["relative_photon_residual"])
                    methods = campaign.measure({"c": c, "s": s, "x": x}, {
                        "periodic": (closed, audit, .1),
                        "global_budget_ES": (closed, native_audit, .1),
                        "continuous_budget_ES": (closed, native_audit, .1),
                        "finite_learned": (shifted, mock_audit, .1)}, z, 1)
                    self.assertTrue(methods["periodic"]["closed_mass_within_tolerance"])
                    self.assertFalse(methods["stock_ES"]["closed_mass_within_tolerance"])
                    self.assertEqual(methods["finite_PC"]["MAE_vs_finite"], 0.)
                    data = dict(identity=dict(commit="rev", seed=seed, z=z, case=case), methods=methods)
                    path = work / "scores" / f"seed{seed}" / f"z{z:g}" / f"{case}.json"
                    campaign.write(path, dict(**data, score_sha256=campaign.old._checksum(data)))
            result = campaign.report(work, (seed,), epochs)
            self.assertEqual(result["coevals_per_method"], 10)
            self.assertTrue(result["methods"]["periodic"]["closed_accounting_passed"])
            p = result["methods"]["periodic"]
            self.assertLess(p["max_abs_reconstructed_relative_ledger"], 1e-12)
            self.assertLess(p["max_abs_source_utilization_error"], 1e-12)
            shifted = result["methods"]["finite_learned"]
            self.assertEqual(shifted["finite_power_applicable"], 10)
            self.assertEqual(shifted["finite_power_passes"], 10)
            self.assertEqual(shifted["finite_both_power_passes"], 0)
            self.assertEqual(shifted["finite_both_power_passes_1pct"], 0)
            self.assertEqual(shifted["finite_core_passes"], 10)
            self.assertFalse(shifted["retains_finite_reference_metrics"])
            self.assertEqual(shifted["ledger_passes"], 0)
            production = result["production_finite_validation"]
            self.assertFalse(production["passed"])
            for check in ("verified_archives_and_production_weights", "full_seed_and_redshift_matrix",
                          "historical_endpoint", "finite_learned_field_power_ledger_and_slope"):
                self.assertFalse(production["checks"][check])
            with (work/"reports"/"matched_power.csv").open() as f:
                read = list(csv.DictReader(f))
            self.assertTrue(any(row["periodic_status"] == "interpolated" for row in read))
            self.assertTrue(all(row["stock_ES_over_finite_PC"] == "" for row in read))
            with (work/"reports"/"slope_order.csv").open() as f:
                self.assertEqual(len(list(csv.DictReader(f))), len(epochs)*2*len(campaign.METHODS))
            path.write_text(path.read_text().replace('"seed": 19', '"seed": 18'))
            with self.assertRaisesRegex(ValueError, "checksum"):
                campaign.report(work, (seed,), epochs)

    def test_power_denominators_and_zero_cases(self):
        primary = np.array([True, True, False])
        both_zero = campaign.primary_power([0,0,0], [0,0,0], primary, 0., 0.)
        self.assertIsNone(both_zero["both_primary_power_pass_5pct"])
        self.assertEqual(both_zero["primary_normalized_undefined"], 2)
        miss = campaign.primary_power([0,0,0], [1,2,0], primary, 0., 0.1)
        self.assertEqual(miss["primary_defined"], 2)
        self.assertEqual(miss["max_primary_fractional_power_error"], 1.)
        self.assertIsNone(miss["max_primary_normalized_fractional_power_error"])
        self.assertFalse(miss["both_primary_power_pass_5pct"])
        partial = campaign.primary_power([1,0,0], [1,0,0], primary, .1, .1)
        self.assertEqual(partial["primary_undefined"], 1)
        self.assertFalse(partial["primary_normalized_power_pass_5pct"])
        self.assertIsNone(campaign._strict_primary_power(both_zero))
        self.assertFalse(campaign._strict_primary_power(partial))
        self.assertFalse(campaign._strict_primary_power(miss))
        same = campaign.primary_power([1.009, 2, 0], [1, 2, 0], primary, .1, .1)
        self.assertTrue(campaign._strict_primary_power(same))
        # The archived 5% booleans pass, but every shell must meet 1% independently.
        outside = campaign.primary_power([1, 2.04, 0], [1, 2, 0], primary, .1, .1)
        self.assertTrue(outside["both_primary_power_pass_5pct"])
        self.assertFalse(campaign._strict_primary_power(outside))
        normalized_only = campaign.primary_power([1, 2, 0], [1, 2, 0], primary, .099, .1)
        self.assertTrue(normalized_only["both_primary_power_pass_5pct"])
        self.assertFalse(campaign._strict_primary_power(normalized_only))

    def test_five_percent_power_limits_are_inclusive(self):
        primary = np.array([True])
        for ratio, accepted in (
            (np.nextafter(.95, 0.), False), (.95, True),
            (1.05, True), (np.nextafter(1.05, np.inf), False),
        ):
            with self.subTest(ratio=ratio):
                same_mean = campaign.primary_power([ratio], [1.], primary, 1., 1.)
                for flag in ("primary_power_pass_5pct", "primary_normalized_power_pass_5pct",
                             "both_primary_power_pass_5pct"):
                    self.assertEqual(same_mean[flag], accepted)
                # The mean ratio doubles, giving four times the raw power ratio.
                scaled = campaign.primary_power([ratio / 4.], [1.], primary, .5, 1.)
                self.assertFalse(scaled["primary_power_pass_5pct"])
                self.assertEqual(scaled["primary_normalized_power_pass_5pct"], accepted)
                self.assertFalse(scaled["both_primary_power_pass_5pct"])

    def test_slope_resolution_distinguishes_missing_and_reversed_responses(self):
        group = {n: {m: {"xHI_volume": .3, "xHI_mass": .3} for m in campaign.METHODS} for n in campaign.CASES}
        for arm in ("matched", "original"):
            for m, v in zip(campaign.METHODS, (.2, .5, .301, .1)):
                group[arm+"_rising"][m]["xHI_volume"] = v
        rows = list(campaign.slope_rows({(123,7.5):group}))
        a = {r["method"]:r for r in rows if r["arm"]=="matched"}
        self.assertTrue(a["periodic"]["opposite_volume_order_if_resolved"])
        self.assertTrue(a["global_budget_ES"]["finite_order_resolved"])
        self.assertFalse(a["global_budget_ES"]["candidate_order_resolved"])
        self.assertIsNone(a["global_budget_ES"]["opposite_volume_order_if_resolved"])
        self.assertFalse(a["global_budget_ES"]["reproduces_resolved_reference_order"])
        self.assertFalse(a["global_budget_ES"]["slope_response_pass"])
        self.assertFalse(a["periodic"]["slope_response_pass"])
        self.assertTrue(a["finite_PC"]["slope_response_pass"])
        # Equal signs alone would accept an incorrect response amplitude.
        group["matched_rising"]["finite_learned"]["xHI_volume"] = .7
        slope = next(r for r in campaign.slope_rows({(123,7.5):group})
                     if r["method"] == "finite_learned" and r["arm"] == "matched")
        self.assertTrue(slope["reproduces_resolved_reference_order"])
        self.assertFalse(slope["slope_response_pass"])

    def test_optional_endpoint_reports_missing_and_preserves_scientific_failures(self):
        from . import endpoint_replay
        with TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()):
            work = Path(tmp)/"revision"
            archive, weights = Path(tmp)/"z6.npz", Path(tmp)/"model.json"
            campaign.replay_endpoint(work, archive, weights, 32)
            result = campaign.endpoint_summary(work)
            self.assertEqual(result["status"], "archive_unavailable")
            self.assertIsNone(result["endpoint_repair_verified"])
            archive.touch()
            historical = dict(campaign_model=True, reproduces_historical_teacher_scalars=True,
                baseline_projection=dict(strict_pass=False, false_saturation=True),
                finite_readout=dict(strict_pass=False, strict_failures=["raw_low_k"], false_saturation=False))
            with (patch.object(endpoint_replay, "fields_from_archive", return_value=({},{})) as load,
                  patch.object(endpoint_replay, "evaluate", return_value=historical) as evaluate):
                campaign.replay_endpoint(work, archive, weights, 32)
                load.assert_called_once_with(archive)
                evaluate.assert_called_once_with({}, {}, weights, campaign.MODEL_SHA256, 32)
            result = campaign.endpoint_summary(work)
            self.assertTrue(result["historical_failure_reproduced"])
            self.assertFalse(result["endpoint_repair_verified"])
            self.assertEqual(result["finite_strict_failures"], ["raw_low_k"])

    def test_resume_does_not_duplicate_12_jobs(self):
        with TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()):
            root=Path(tmp)/"out"
            vals=dict(commit="hash", matched="/matched", prior="/original", parent="/parent")
            submitted=[]
            def pbs(cmd, **kwargs):
                self.assertEqual(kwargs["env"]["PA_MATCHED"],"/matched")
                submitted.append(kwargs["env"]["PA_TASK"])
                return subprocess.CompletedProcess(cmd,0,f"{len(submitted)}.gadi-pbs","")
            with (patch.object(submit, "config", return_value=(vals,root/"hash")),
                  patch.object(submit.subprocess,"check_output",return_value="#PBS mock"),
                  patch.object(submit,"_pbs",side_effect=pbs),
                  patch.object(submit,"current_job",return_value=True)):
                submit.submit(Path(tmp),root,Path(tmp))
                submit.submit(Path(tmp),root,Path(tmp))
            self.assertEqual(submitted,[key for key,_,_ in submit.partitions()])
            with self.assertRaisesRegex(FileNotFoundError, "threshold scan"):
                submit.finish(root/"hash", submit.SEEDS[0], 0)


if __name__ == "__main__":
    unittest.main()
