"""Publication tamper, source and CLI tests; tiny synthetic campaigns only."""
from copy import deepcopy
import gzip
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from nca.contracts import ContractError, canonical_json, sha256_json
from nca.embodied.__main__ import parser, inspect_target
from nca.embodied.campaign import run_control_campaign, verify_artifacts
from nca.embodied.qualification import load_public_manifest, run_campaign

ROOT = Path(__file__).resolve().parents[1]
SOURCE = {"commit": "1"*40, "tree": "2"*40, "clean": True,
          "files_sha256": {}, "closure_sha256": sha256_json({})}


def write_json(path, value):
    path.write_text(canonical_json(value) + "\n", encoding="utf-8")


def rehash_inventory(directory):
    index = json.loads((directory / "artifacts.json").read_text())
    for name in index["files"]:
        data = (directory / name).read_bytes()
        index["files"][name] = {"sha256": hashlib.sha256(data).hexdigest(), "bytes": len(data)}
    write_json(directory / "artifacts.json", index)
    terminal = json.loads((directory / "terminal.json").read_text())
    terminal["artifact_index_sha256"] = hashlib.sha256((directory / "artifacts.json").read_bytes()).hexdigest()
    terminal["summary_sha256"] = hashlib.sha256((directory / "summary.json").read_bytes()).hexdigest()
    write_json(directory / "terminal.json", terminal)


class DiagnosticCLITests(unittest.TestCase):
    def test_inspector_has_independent_original_target_witness(self):
        args = parser().parse_args(["inspect", "--lengths", "2", "1", "--target", "1", "1"])
        result = inspect_target(args)
        self.assertEqual(result["candidate"]["status"], "solved")
        self.assertLess(result["independent_witness"]["original_target_error_cells"], 1e-6)
        self.assertFalse(result["physical_execution"])
        args.target = (100., 100.)
        projected = inspect_target(args)
        self.assertEqual(projected["candidate"]["status"], "projected")
        self.assertGreater(projected["independent_witness"]["original_target_error_cells"], 100)

    def test_inspector_rejects_invalid_lengths_without_host_import(self):
        args = parser().parse_args(["inspect", "--lengths", "-1", "1", "--target", "1", "1"])
        with self.assertRaises(ContractError):
            inspect_target(args)


class ArtifactReplayTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.directory = Path(self.temp.name) / "smoke"
        manifest = load_public_manifest(ROOT / "configs/embodied/public-development-v1.json")
        self.summary = run_campaign(manifest, self.directory, source_identity=SOURCE, case_limit=1)
        self.addCleanup(self.temp.cleanup)

    def audit(self):
        return verify_artifacts(self.directory, require_source_match=False)

    def test_complete_smoke_replays_without_new_inference(self):
        with patch("nca.embodied.qualification.invoke_method", side_effect=AssertionError("no inference")):
            result = self.audit()
        self.assertTrue(result["verified"])
        self.assertEqual(result["row_count"], 4)
        self.assertEqual(result["policy_invocations"], 0)
        self.assertEqual(self.summary["scope"], "partial-software-smoke")

    def test_missing_terminal_is_not_publication(self):
        (self.directory / "terminal.json").unlink()
        with self.assertRaises(FileNotFoundError):
            self.audit()

    def test_rehashed_removed_row_cannot_claim_complete(self):
        rows = (self.directory / "rows.jsonl").read_text().splitlines()
        (self.directory / "rows.jsonl").write_text("\n".join(rows[:-1]) + "\n")
        rehash_inventory(self.directory)
        with self.assertRaises(ContractError):
            self.audit()

    def test_rehashed_reservation_counter_is_refused(self):
        ledger = [json.loads(row) for row in (self.directory / "reservations.jsonl").read_text().splitlines()]
        ledger[0]["reservation_sequence"] = 999
        (self.directory / "reservations.jsonl").write_text("".join(canonical_json(row)+"\n" for row in ledger))
        rehash_inventory(self.directory)
        with self.assertRaises(ContractError):
            self.audit()

    def test_rehashed_wrong_seed_label_is_refused(self):
        rows = [json.loads(row) for row in (self.directory / "rows.jsonl").read_text().splitlines()]
        rows[0]["seed"] = 77
        rows[0].pop("row_sha256")
        rows[0]["row_sha256"] = sha256_json(rows[0])
        (self.directory / "rows.jsonl").write_text("".join(canonical_json(row)+"\n" for row in rows))
        rehash_inventory(self.directory)
        with self.assertRaises(ContractError):
            self.audit()

    def test_undeclared_extra_file_is_not_ignored(self):
        (self.directory / "orphan").write_text("unfinished evidence")
        with self.assertRaises(ContractError):
            self.audit()

    def test_false_publication_flag_is_refused(self):
        terminal = json.loads((self.directory / "terminal.json").read_text())
        terminal["publication_complete"] = False
        write_json(self.directory / "terminal.json", terminal)
        with self.assertRaises(ContractError):
            self.audit()

    def test_verifier_source_mismatch_is_refused(self):
        with patch("nca.embodied.campaign.exact_source", return_value={**SOURCE, "closure_sha256": "f"*64}):
            with self.assertRaises(ContractError):
                verify_artifacts(self.directory)


class ControlPublicationTests(unittest.TestCase):
    def test_post_trial_cancel_preserves_returned_trace_and_actual_work(self):
        manifest = json.loads((ROOT / "configs/embodied/control-development-v1.json").read_text())
        cancelled = [False]
        def fake_trial(manifest, body, scenario, seed, mode):
            cancelled[0] = True
            return {"completed_ticks": 12, "decisions": [{"latency_ns": 3}, {"latency_ns": 4}],
                    "owner_step_latency_ns": [2]*12, "trace": [], "physical_trace_sha256": sha256_json([]),
                    "mode": mode, "seed": seed}
        score = {"body_id": "nominal", "scenario_id": "flat_forward", "seed": 3907,
                 "mode": "fixed_nominal", "success": False, "integrity_valid": True,
                 "execution_complete": False, "denominator": 1,
                 "failure_classes": ["synthetic_cancel"], "metrics": {}}
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary) / "cancel"
            with patch("nca.embodied.fixture.run_control_trial", side_effect=fake_trial), \
                    patch("nca.embodied.campaign.score_control_trial", return_value=score):
                summary = run_control_campaign(manifest, output, source_identity=SOURCE,
                                               cancelled=lambda: cancelled[0])
            self.assertFalse(summary["execution_complete"])
            self.assertEqual(summary["failure"], "cancelled")
            self.assertEqual(summary["completed_fixture_ticks"], 12)
            self.assertEqual(summary["policy_decisions"], 2)
            self.assertEqual(summary["completed_trials"], 1)
            self.assertEqual(len(list(output.glob("*.json.gz"))), 1)
            self.assertTrue((output / "terminal.json").is_file())


if __name__ == "__main__":
    unittest.main()
