"""Check the frozen campaign against the existing numerical runner."""

import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from research.pc_transfer_emulator.native_replay.replay import EPOCHS

from .__main__ import prepare, read_manifest
from .protocol import CONTROL_SEEDS, MODEL_PATH, MODEL_SHA256, redshifts, seeds


class TestCampaignProtocol(unittest.TestCase):
    """Regression checks for numerical and job-level identities."""

    def test_declared_workload(self):
        self.assertEqual(len(set(seeds())), 64)
        self.assertEqual(seeds()[:2], CONTROL_SEEDS)
        self.assertEqual(tuple(EPOCHS), redshifts())
        self.assertEqual(len(EPOCHS), 48)
        repo = Path(__file__).resolve().parents[3]
        self.assertEqual(hashlib.sha256((repo / MODEL_PATH).read_bytes()).hexdigest(), MODEL_SHA256)

    def test_resumed_manifest_validation(self):
        repo = Path(__file__).resolve().parents[3]
        if not (repo / ".git").exists():
            self.skipTest("A Git checkout is required to pin a commit")
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            commit = prepare(root, repo)
            self.assertEqual(prepare(root, repo), commit)
            path = root / "campaign.json"
            manifest = read_manifest(path)
            self.assertEqual(manifest["expected_pairs"], 3072)
            manifest["model_sha256"] = "changed"
            path.write_text(json.dumps(manifest))
            with self.assertRaises(ValueError):
                prepare(root, repo)
