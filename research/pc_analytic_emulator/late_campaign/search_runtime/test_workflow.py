"""Exercise the validation-before-test decision and PBS dependency graph."""
import importlib.util
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

spec = importlib.util.spec_from_file_location("search_workflow", Path(__file__).with_name("workflow.py"))
workflow = importlib.util.module_from_spec(spec)
spec.loader.exec_module(workflow)


class SearchWorkflowTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = Path(tmp.name)
        self.root = self.tmp / "out"
        self.root.mkdir()
        for name, record in (("manifest.json", {"dimension":128}), ("protocol.json", {"started":True}),
                             ("incumbent.json", {"weights":[] })):
            workflow.freeze(self.root/name, record)
        workflow.freeze(self.root/"incumbent.sha256.json",
                        workflow.checksums(self.root, ["manifest.json","protocol.json","incumbent.json"]))

    def fake_cli(self, suitable, passed_blind=True):
        def cli(cmd):
            if "select" in cmd:
                folder = Path(cmd[cmd.index("--output")+1])
                manifest_hash = workflow.digest(self.root/"manifest.json")
                workflow.freeze(folder/"protocol.json",{"manifest_sha256":manifest_hash,
                                "incumbent_sha256":workflow.digest(self.root/"incumbent.json")})
                selection = {"suitable":suitable,"winner":"fixture" if suitable else None,"manifest_sha256":manifest_hash,
                             "protocol_sha256":workflow.digest(folder/"protocol.json")}
                if suitable:
                    workflow.freeze(folder/"winner.json", {"name":"fixture","design_sha256":"design"})
                    selection["model_sha256"]=workflow.digest(folder/"winner.json")
                    report = {"split":"validation", "passed":True,"used_for_model_selection":True, "model_sha256":workflow.digest(folder/"winner.json"),
                              "manifest_sha256":workflow.digest(self.root/"manifest.json")}
                    workflow.freeze(folder/"validation.json",report)
                workflow.freeze(folder/"selection.json",selection)
                return subprocess.CompletedProcess(cmd,0 if suitable else 2)
            self.assertIn("evaluate",cmd)
            filename = Path(cmd[cmd.index("--output")+1])
            split = cmd[cmd.index("--split")+1]
            passed = split != "blind" or passed_blind
            model = Path(cmd[cmd.index("--model")+1])
            workflow.freeze(filename, {"passed":passed,"split":split,"used_for_model_selection":False,"model_sha256":workflow.digest(model)})
            return subprocess.CompletedProcess(cmd,0 if passed else 2)
        return cli

    def test_no_winner_stops_before_holdout(self):
        with patch.object(workflow.subprocess,"run",side_effect=self.fake_cli(False)) as launch, \
                patch.object(workflow.assessment,"summarize") as summarize:
            self.assertFalse(workflow.select(self.root))
            self.assertFalse(workflow.select(self.root))
            self.assertTrue(workflow.score(self.root,"blind"))
            self.assertTrue(workflow.score(self.root,"regression"))
            self.assertFalse(workflow.decision(self.root))
            launch.assert_called_once()
            summarize.assert_not_called()
        result=workflow.read(self.root/"reports/decision.json")
        self.assertEqual(result["status"],"no_eligible_candidate")
        self.assertFalse(result["held_out_scored"] or (self.root/"candidate.json").exists())

    def test_freeze_before_blind_and_retry(self):
        with self.assertRaises(FileNotFoundError):
            workflow.score(self.root,"blind")
        with patch.object(workflow.subprocess,"run",side_effect=self.fake_cli(True,False)) as launch:
            self.assertTrue(workflow.select(self.root))
            self.assertTrue(workflow.select(self.root))
            self.assertFalse(workflow.score(self.root,"blind"))
            self.assertFalse(workflow.score(self.root,"blind"))
            self.assertTrue(workflow.score(self.root,"regression"))
            self.assertEqual(launch.call_count,3)
        (self.root/"candidate.json").write_text("{}")
        with self.assertRaisesRegex(ValueError,"changed"):
            workflow.score(self.root,"regression")
        self.assertFalse(workflow.decision(self.root))
        self.assertIn("changed",workflow.read(self.root/"reports/decision.json")["error"])

    def test_incomplete_selection_does_not_create_receipt(self):
        with patch.object(workflow.subprocess,"run",return_value=subprocess.CompletedProcess([],1)):
            with self.assertRaisesRegex(RuntimeError,"exited"):
                workflow.select(self.root)
        self.assertFalse((self.root/"selection.receipt.json").exists())

    def test_scheduler_orders_validation_then_two_assessments(self):
        fields = {str(s):str(self.tmp/f"seed{s}") for ss in workflow.SPLITS.values() for s in ss}
        directory=Path(fields["341101"])
        directory.mkdir()
        (directory/"completed.json").write_text("{}")
        jobs=[]
        def capture(root,stage,stamp,seed=0,dependencies=()):
            job=f"{len(jobs)+1}.gadi-pbs"
            jobs.append((job,stage,list(dependencies)))
            return job
        with patch.object(workflow,"qsub",side_effect=capture):
            workflow.submit(self.root,{"field_directories":fields})
        self.assertEqual([s for j,s,d in jobs],["generate"]*7+["fit","select","blind","regression","decision"])
        self.assertEqual(jobs[7][2],[j[0] for j in jobs[:7]])
        self.assertEqual(jobs[8][2],[jobs[7][0]])
        self.assertEqual(jobs[9][2],jobs[10][2])
        self.assertEqual(jobs[9][2],[jobs[8][0]])
        self.assertEqual(jobs[-1][2],[jobs[9][0],jobs[10][0]])
        self.assertTrue(set(workflow.SPLITS["blind"]).isdisjoint(workflow.archive.SPLITS["blind"]))

    def test_index_all_declared_fields_and_reject_duplicate_initials(self):
        fields = {str(s):str(self.tmp/f"seed{s}") for ss in workflow.SPLITS.values() for s in ss}
        out = self.tmp/"volume"
        out.mkdir()
        workflow.freeze(out/"protocol.json", {"experiment":"test"})
        def archived(directory, split, seed, redshifts):
            self.assertEqual(directory.name,f"seed{seed}")
            return [{"seed":seed,"split":split,"redshift":z,"initial_conditions_sha256":f"{seed:064x}"}
                    for z in redshifts]
        with patch.object(workflow.archive,"indexed_records",side_effect=archived):
            workflow.index({"field_directories":fields},out)
        manifest = workflow.read(out/"manifest.json")
        self.assertEqual(len(manifest["records"]),379)
        self.assertEqual(manifest["protocol_sha256"],workflow.digest(out/"protocol.json"))
        with patch.object(workflow.archive,"indexed_records",
                          return_value=[{"initial_conditions_sha256":"same"}]):
            with self.assertRaisesRegex(ValueError,"share initial"):
                workflow.index({"field_directories":fields},out)

    def test_pbs_reuse_and_transient_lookup_errors(self):
        (self.root/"jobs").mkdir()
        (self.root/"logs").mkdir()
        job = self.root/"jobs/select.id"
        job.write_text("551.gadi-pbs\n")
        with patch.object(workflow.subprocess,"run",return_value=subprocess.CompletedProcess(
                [],0,"job_state = R","")) as check:
            self.assertEqual(workflow.qsub(self.root,"select","now"),"551.gadi-pbs")
            check.assert_called_once()
        with patch.object(workflow.subprocess,"run",return_value=subprocess.CompletedProcess(
                [],1,"","PBS server down")) as check:
            with self.assertRaisesRegex(RuntimeError,"Could not verify"):
                workflow.qsub(self.root,"select","now")
            check.assert_called_once()
        with patch.object(workflow.subprocess,"run",side_effect=[
                subprocess.CompletedProcess([],153,"","Unknown Job Id"),
                subprocess.CompletedProcess([],0,"992.gadi-pbs\n","")]) as commands:
            self.assertEqual(workflow.qsub(self.root,"select","now",dependencies=["74.gadi-pbs"]),"992.gadi-pbs")
            call=commands.call_args_list[1]
            self.assertIn("depend=afterany:74.gadi-pbs",call.args[0])
            self.assertEqual(call.kwargs["env"]["PC_LATE_STAGE"],"select")
        self.assertEqual(job.read_text().strip(),"992.gadi-pbs")

    def test_archive_reuse_is_frozen_and_limited_to_training_and_validation(self):
        p={k:self.tmp/k for k in ("root","parent","series","v2","regression","field_cache")}
        for v in p.values():v.mkdir()
        (p["parent"]/"evaluation").mkdir()
        (p["parent"]/"evaluation/protocol.json").write_text("{}")
        for k in ("series","v2"):(p[k]/"SHA256SUMS").write_text("fixture")
        old={"box_len":256,"dimension":128,"highres_dimension":384,"threads":32,
             "redshifts":workflow.archive.REDSHIFTS,"diagnosed_seed_grid":workflow.archive.COARSE,
             "parent_protocol":workflow.digest(p["parent"]/"evaluation/protocol.json"),
             "v2_release":workflow.digest(p["v2"]/"SHA256SUMS"),"series_release":workflow.digest(p["series"]/"SHA256SUMS"),
             "splits":{k:list(ss) for k,ss in workflow.SPLITS.items()}}
        workflow.freeze(p["field_cache"]/"protocol.json",old)
        for s in (341101,341401):
            previous=p["field_cache"]/f"seed{s}"
            previous.mkdir()
            (previous/"completed.json").write_text("{}")
        package=self.tmp/"package"
        (package/"sweep_models").mkdir(parents=True)
        (package/"sweep_models/search.py").touch()
        campaign=package/"late_campaign"
        here=campaign/"search_runtime"
        here.mkdir(parents=True)
        for f in ("campaign.py","report.py","candidate_entry.py","submit_search.sh"):(campaign/f).touch()
        for f in ("entry.py","workflow.py","worker.pbs"):(here/f).touch()
        with patch.multiple(workflow,PACKAGE=package,CAMPAIGN=campaign,HERE=here):
            first=workflow.plan(p)
            dirs=first["field_directories"]
            self.assertEqual(Path(dirs["341101"]).parent,p["field_cache"])
            self.assertEqual(Path(dirs["341401"]).parent,p["root"])
            self.assertEqual(Path(dirs["95417"]),p["regression"])
            previous=p["field_cache"]/"seed341102"
            previous.mkdir()
            (previous/"completed.json").write_text("{}")
            self.assertEqual(workflow.plan(p),first)
            (package/"sweep_models/search.py").write_text("changed")
            with self.assertRaisesRegex(ValueError,"identity differs"):
                workflow.plan(p)


if __name__ == "__main__":
    unittest.main()
