"""Independent public-fixture, leakage, witness and interruption checks.

Temporary campaign records below are SOFTWARE UNIT FIXTURES with mocked policy
calls and all-zero source tokens.  They are never published as source evidence.
"""

from copy import deepcopy
from dataclasses import fields, replace
import hashlib
import json
import math
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from nca.contracts import ContractError, sha256_json
from nca.ik.kinematics import cpu_fk
from nca.embodied.qualification import (
    METHODS, CampaignStopped, DevelopmentBudget, GeometryInputs,
    _finite_number, chain_for_family, coarse_grid_witness, generate_cases,
    independent_endpoint, invoke_method, load_public_manifest, run_campaign,
    score_output, summarize_rows, validate_manifest,
)


ROOT = Path(__file__).resolve().parents[1]
MANIFEST_PATH = ROOT / "configs" / "embodied" / "public-development-v1.json"
FROZEN_SHA256 = "9687548a4cfd9aaa15235036be9e3b5c652806e5db76650fd03f0dc436566c52"


class PublicGeometryManifestTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.manifest = load_public_manifest(MANIFEST_PATH)
        cls.cases = generate_cases(cls.manifest)

    def test_frozen_public_declaration_bytes_and_topology(self):
        self.assertEqual(hashlib.sha256(MANIFEST_PATH.read_bytes()).hexdigest(), FROZEN_SHA256)
        audit = validate_manifest(self.manifest)
        self.assertEqual(audit["case_count"], 1920)
        self.assertEqual(audit["known_feasible_count"], 1440)
        self.assertEqual(audit["workspace_probe_count"], 480)
        self.assertEqual(audit["seed_ids"], [91111, 91123, 91139])
        self.assertEqual(len(audit["related_family_strata_overlap"]), 1)
        self.assertIn("not a withheld split", audit["related_family_strata_overlap"][0]["reason"])

    def test_generation_is_candidate_independent_complete_and_repeatable(self):
        second = generate_cases(self.manifest)
        self.assertEqual(sha256_json([case.to_dict() for case in self.cases]),
                         sha256_json([case.to_dict() for case in second]))
        self.assertEqual(len({case.case_id for case in self.cases}), 1920)
        self.assertEqual(len({sha256_json(case.inputs.to_dict()) for case in self.cases}), 1920)
        for seed in self.manifest["seed_ids"]:
            cases = [case for case in self.cases if case.seed == seed]
            self.assertEqual(len(cases), 640)
            self.assertEqual(sum(case.known_feasible for case in cases), 480)
        for case in self.cases:
            if case.known_feasible:
                self.assertEqual(independent_endpoint(case.inputs.chain, case.witness_q), case.nominal_target_root)
                self.assertTrue(all(j.lower <= q <= j.upper for j, q in zip(case.inputs.chain.joints, case.witness_q)))

    def test_independent_complex_fk_agrees_with_existing_matrix_fk(self):
        for case in self.cases[::31]:
            current = case.inputs.current
            existing = cpu_fk(case.inputs.chain, current)
            self.assertTrue(existing.valid)
            self.assertLess(math.dist(existing.point, independent_endpoint(case.inputs.chain, current)), 1e-12)

    def test_mirrored_known_targets_keep_related_family_identity(self):
        lookup = {case.case_id: case for case in self.cases}
        for seed in self.manifest["seed_ids"]:
            for index in (0, 13, 32, 39, 47):
                a = lookup[f"small-asymmetric/seed-{seed}/case-{index:02d}"]
                b = lookup[f"mirror-asymmetric/seed-{seed}/case-{index:02d}"]
                self.assertEqual(a.family_group, b.family_group)
                self.assertEqual(b.witness_q, tuple(-v for v in a.witness_q))
                self.assertAlmostEqual(a.nominal_target_root[0], b.nominal_target_root[0], places=13)
                self.assertAlmostEqual(a.nominal_target_root[1], -b.nominal_target_root[1], places=13)

    def test_duplicate_seeds_families_and_renamed_geometry_are_refused(self):
        for mutation in ("seed", "id", "geometry"):
            manifest = deepcopy(self.manifest)
            if mutation == "seed":
                manifest["seed_ids"][1] = manifest["seed_ids"][0]
            elif mutation == "id":
                manifest["families"][1]["id"] = manifest["families"][0]["id"]
            else:
                duplicate = deepcopy(manifest["families"][0])
                duplicate["id"] = "same-body-renamed"
                manifest["families"][1] = duplicate
            with self.subTest(mutation=mutation), self.assertRaises(ContractError):
                validate_manifest(manifest)

    def test_final_or_protected_namespace_is_not_accepted_as_this_suite(self):
        for key, value in (("official_final", True), ("evidence_kind", "learner_final"),
                           ("generation", "archived_ik54_payload")):
            manifest = deepcopy(self.manifest)
            manifest[key] = value
            with self.subTest(key=key), self.assertRaises(ContractError):
                validate_manifest(manifest)

    def test_malformed_and_nonfinite_declaration_is_refused(self):
        for value in (float("nan"), float("inf"), 10 ** 500, True, -1):
            manifest = deepcopy(self.manifest)
            manifest["max_elapsed_seconds"] = value
            with self.subTest(value_type=type(value).__name__), self.assertRaises(ContractError):
                validate_manifest(manifest)
        self.assertFalse(_finite_number(10 ** 500))
        self.assertFalse(_finite_number(True))

    def test_evaluator_labels_do_not_enter_callable_input(self):
        names = {field.name for field in fields(GeometryInputs)}
        self.assertEqual(names, {"chain", "target_world", "current", "root_position", "root_angle"})
        case = self.cases[3]
        poisoned = replace(case, witness_q=(99.0, -99.0), seed=1, family="false-label",
                           partition="forged-outcome", reach_cells=1e9)
        original = invoke_method("guarded-two-link-v1", case.inputs)
        counterfactual = invoke_method("guarded-two-link-v1", poisoned.inputs)
        self.assertEqual(original, counterfactual)
        renamed = replace(case.inputs, chain=replace(case.inputs.chain, id="counterfactual-metadata"))
        self.assertEqual(original, invoke_method("guarded-two-link-v1", renamed))

    def test_callable_has_no_training_or_optional_tensor_import_dependency(self):
        import subprocess
        import sys
        code = ("import sys; import nca.embodied.qualification; "
                "assert 'torch' not in sys.modules; assert 'numpy' not in sys.modules; "
                "assert 'nca.learning.training' not in sys.modules")
        result = subprocess.run([sys.executable, "-B", "-c", code], capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)


class IndependentOutputWitnessTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.manifest = load_public_manifest(MANIFEST_PATH)
        cls.case = generate_cases(cls.manifest)[1]

    def output(self):
        case = self.case
        point = independent_endpoint(case.inputs.chain, case.witness_q)
        return {"status": "solved", "actionable": True, "configuration": case.witness_q,
                "point_root": point, "residual_cells": 0.0}

    def test_observed_geometry_overrides_claimed_success(self):
        output = self.output()
        output["configuration"] = self.case.inputs.current
        score = score_output(self.case, output)
        self.assertFalse(score["feasible_success"])
        self.assertIn("false_solved_claim", score["failures"])
        self.assertIn("reported_point_disagrees_with_independent_fk", score["failures"])

    def test_held_diagnostic_pose_is_not_an_admitted_action(self):
        output = self.output()
        output.update(status="time_budget_exhausted", actionable=False)
        score = score_output(self.case, output)
        self.assertLess(score["error_cells"], 1e-12)
        self.assertFalse(score["feasible_success"])
        self.assertIn("known_feasible_target_failed", score["failures"])

    def test_nan_huge_integer_wrong_shape_and_boolean_outputs_fail_closed(self):
        for q in ((math.nan, 0), (math.inf, 0), (10 ** 500, 0), (True, 0), (0,), "pose", None):
            output = self.output()
            output["configuration"] = q
            with self.subTest(q_type=type(q).__name__):
                score = score_output(self.case, output)
                self.assertFalse(score["feasible_success"])
                self.assertIn("actionable_without_finite_configuration", score["failures"])

    def test_one_ulp_hard_limit_violation_is_not_tolerated(self):
        output = self.output()
        output["configuration"] = (math.nextafter(self.case.inputs.chain.joints[0].upper, math.inf), 0.0)
        score = score_output(self.case, output)
        self.assertEqual(score["joint_limit_violations"], 1)
        self.assertFalse(score["feasible_success"])

    def test_refusal_stays_in_denominator_including_missing_error(self):
        output = {"status": "refused", "actionable": False, "configuration": None,
                  "point_root": None, "residual_cells": None}
        score = score_output(self.case, output)
        summary = summarize_rows([{"method": METHODS[0], "score": score,
                                   "output": output, "elapsed_ns": 1000}])[METHODS[0]]
        self.assertEqual(summary["known_feasible_denominator"], 1)
        self.assertEqual(summary["known_feasible_successes"], 0)
        self.assertEqual(summary["known_feasible_error_cells"]["count"], 0)

    def test_grid_witness_uses_only_exactly_feasible_joint_values(self):
        family = deepcopy(self.manifest["families"][0])
        family["lower"], family["upper"] = [-.72, -.27], [.72, .27]
        chain = chain_for_family(family)
        case = replace(self.case, inputs=replace(self.case.inputs, chain=chain))
        original = independent_endpoint

        def checked(chain, q):
            self.assertTrue(all(j.lower <= v <= j.upper for j, v in zip(chain.joints, q)))
            return original(chain, q)

        with patch("nca.embodied.qualification.independent_endpoint", side_effect=checked):
            witness = coarse_grid_witness(case)
        self.assertEqual(witness["evaluations"], 1089)
        self.assertIn("cannot prove global optimality", witness["meaning"])


class DevelopmentBudgetTests(unittest.TestCase):
    def budget(self, **overrides):
        kwargs = dict(max_calls=2, max_seconds=10, max_bytes=100, max_rss_bytes=1024,
                      clock=lambda: 0.0, rss=lambda: 512)
        kwargs.update(overrides)
        return DevelopmentBudget(**kwargs)

    def test_reserved_calls_are_not_refunded_and_ceiling_is_preinvocation(self):
        budget = self.budget()
        budget.claim_call()
        budget.claim_call()
        with self.assertRaisesRegex(CampaignStopped, "call_ceiling"):
            budget.claim_call()
        self.assertEqual(budget.calls, 2)

    def test_cancellation_is_checked_before_call_consumption(self):
        budget = self.budget(cancelled=lambda: True)
        with self.assertRaisesRegex(CampaignStopped, "cancelled"):
            budget.claim_call()
        self.assertEqual(budget.calls, 0)

    def test_missing_memory_exceeded_memory_elapsed_and_reversed_clock_fail_stop(self):
        for kwargs, reason in (({"rss": lambda: None}, "rss_unmeasured"),
                               ({"rss": lambda: 1025}, "rss_ceiling")):
            with self.subTest(reason=reason), self.assertRaisesRegex(CampaignStopped, reason):
                self.budget(**kwargs).claim_call()
        for second, reason in ((10, "elapsed_ceiling"), (-1, "invalid_clock"), (math.nan, "invalid_clock")):
            times = iter((0.0, second))
            with self.subTest(reason=reason), self.assertRaisesRegex(CampaignStopped, reason):
                self.budget(clock=lambda: next(times)).claim_call()

    def test_output_reservations_include_terminal_storage_inside_same_cap(self):
        budget = self.budget(terminal_reserve_bytes=20)
        budget.claim_bytes(80)
        with self.assertRaisesRegex(CampaignStopped, "output_ceiling"):
            budget.claim_bytes(1)
        budget.claim_bytes(20, terminal=True)
        with self.assertRaisesRegex(CampaignStopped, "output_ceiling"):
            budget.claim_bytes(1, terminal=True)
        self.assertEqual(budget.bytes, 100)

    def test_invalid_budget_never_starts(self):
        for kwargs in ({"max_calls": True}, {"max_seconds": math.inf}, {"max_seconds": 10 ** 500},
                       {"max_bytes": 0}, {"max_rss_bytes": -1}, {"terminal_reserve_bytes": 100}):
            with self.subTest(kwargs=tuple(kwargs)), self.assertRaises(ContractError):
                self.budget(**kwargs)


class ImmutableCampaignSoftwareFixtureTests(unittest.TestCase):
    """A mocked partial invocation tests machinery, never measures the candidate."""
    @classmethod
    def setUpClass(cls):
        cls.manifest = load_public_manifest(MANIFEST_PATH)
        cls.synthetic_identity = {"commit": "0" * 40, "tree": "0" * 40, "clean": True,
                                  "unit_test_fixture": True}

    @staticmethod
    def mocked_policy(method, inputs):
        point = independent_endpoint(inputs.chain, inputs.current)
        return {"status": "fixture", "actionable": False, "configuration": inputs.current,
                "point_root": point, "residual_cells": 1.0}

    def test_interrupted_attempt_keeps_rows_reservations_and_terminal_failure(self):
        calls = 0

        def invoke(method, inputs):
            nonlocal calls
            calls += 1
            return self.mocked_policy(method, inputs)

        with tempfile.TemporaryDirectory() as temporary:
            destination = Path(temporary) / "attempt"
            with patch("nca.embodied.qualification.invoke_method", side_effect=invoke):
                summary = run_campaign(self.manifest, destination, source_identity=self.synthetic_identity,
                                       case_limit=2, cancelled=lambda: calls >= 17)
            self.assertFalse(summary["execution_complete"])
            self.assertEqual(summary["failure"], "cancelled")
            self.assertEqual(summary["completed_rows"], 1)
            self.assertEqual(summary["budget"]["policy_calls_consumed"], 17)
            reservations = [json.loads(line) for line in (destination / "reservations.jsonl").read_text().splitlines()]
            self.assertEqual(sum(item["event"] == "call_reserved_no_refund" for item in reservations), 17)
            row = json.loads((destination / "rows.jsonl").read_text())
            expected_hash = row.pop("row_sha256")
            self.assertEqual(sha256_json(row), expected_hash)
            terminal = json.loads((destination / "terminal.json").read_text())
            self.assertFalse(terminal["execution_complete"])
            self.assertTrue(terminal["publication_complete"])
            self.assertEqual(terminal["summary_sha256"], hashlib.sha256((destination / "summary.json").read_bytes()).hexdigest())
            self.assertTrue((destination / "failures.jsonl").stat().st_size)

    def test_existing_attempt_is_not_overwritten(self):
        with tempfile.TemporaryDirectory() as temporary:
            destination = Path(temporary) / "attempt"
            with patch("nca.embodied.qualification.invoke_method", side_effect=self.mocked_policy):
                summary = run_campaign(self.manifest, destination, source_identity=self.synthetic_identity, case_limit=1)
                self.assertTrue(summary["execution_complete"])
                with self.assertRaises(FileExistsError):
                    run_campaign(self.manifest, destination, source_identity=self.synthetic_identity, case_limit=1)

    def test_unfrozen_source_and_unbounded_smoke_are_rejected_before_storage(self):
        with tempfile.TemporaryDirectory() as temporary:
            destination = Path(temporary) / "never-created"
            for identity, limit in (({**self.synthetic_identity, "clean": False}, 1),
                                    ({**self.synthetic_identity, "commit": "unknown"}, 1),
                                    (self.synthetic_identity, 0), (self.synthetic_identity, 1921)):
                with self.assertRaises(ContractError):
                    run_campaign(self.manifest, destination, source_identity=identity, case_limit=limit)
                self.assertFalse(destination.exists())


if __name__ == "__main__":
    unittest.main()
