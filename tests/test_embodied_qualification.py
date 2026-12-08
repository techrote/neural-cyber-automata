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
    score_output, summarize_rows, validate_manifest, score_control_trial, validate_control_manifest, summarize_control_scores,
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

    def test_nonmapping_model_output_is_an_explicit_failed_witness(self):
        for output in (None, [], "model-output", 3.0):
            with self.subTest(output_type=type(output).__name__):
                score = score_output(self.case, output)
                self.assertFalse(score["feasible_success"])
                self.assertIn("malformed_output_record", score["failures"])
                self.assertIn("known_feasible_target_failed", score["failures"])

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


class IndependentControlWitnessTests(unittest.TestCase):
    """Synthetic traces verify the scorer; they are not controller trials."""
    @classmethod
    def setUpClass(cls):
        cls.manifest = json.loads((ROOT / "configs" / "embodied" / "control-development-v1.json").read_text())

    def trial(self):
        from nca.embodied.contracts import BodyMorphology
        manifest = self.manifest
        body = BodyMorphology.from_dict(manifest["bodies"][0]).to_dict()
        scale = sum(body["leg_lengths"])
        target = [2.5 * scale, -.75 * scale]
        trace = [{"tick": tick, "position": list(target), "velocity": [0.0, 0.0],
                  "angle": 0.0, "angular_velocity": 0.0, "contacts": [True, True],
                  "foot_positions": [[target[0] - 6, 0.0], [target[0] + 6, 0.0]],
                  "applied_force": [0.0, 0.0], "applied_torque": 0.0,
                  "requested_action": None, "admitted_action": None,
                  "phase": "this-is-not-an-outcome", "constraint_flags": [],
                  "perturbations": [], "impulse_applied": False} for tick in range(901)]
        return {"schema": "embodied-control-trial/v1", "evidence_kind": "mathematical_fixture",
                "body": body, "scenario_id": "flat_forward", "seed": 3907,
                "mode": "morphology_conditioned", "goal": {
                    "id": "unit-fixture", "target": target, "tolerance": .1 * scale,
                    "deadline_tick": 900, "schema": "embodied-goal/v1"},
                "protocol": deepcopy(manifest["protocol"]),
                "outcome_contract": deepcopy(manifest["outcome"]),
                "status": "completed", "failure_reason": None,
                "requested_ticks": 900, "completed_ticks": 900, "trace": trace,
                "unit_test_fixture": True}

    def test_all_frozen_body_seed_scenario_denominators_are_known(self):
        audit = validate_control_manifest(self.manifest)
        self.assertEqual(audit["paired_cases"], 126)
        self.assertEqual(audit["expected_trials"], 252)
        self.assertFalse(audit["official_final"])

    def test_full_quiet_window_is_scored_from_physical_state_only(self):
        trial = self.trial()
        score = score_control_trial(trial, self.manifest)
        self.assertTrue(score["success"])
        self.assertTrue(score["integrity_valid"])
        self.assertEqual(score["metrics"]["final_quiet_ticks_passed"], 60)
        self.assertEqual(score["denominator"], 1)
        changed = deepcopy(trial)
        changed["decisions"] = [{"success": False, "arrival_advisory": False, "phase": "failed"}]
        for row in changed["trace"]:
            row["phase"] = "claimed-failed"
        self.assertEqual(score, score_control_trial(changed, self.manifest))

    def test_success_advisory_cannot_override_moving_or_unplanted_body(self):
        for mutation in ("velocity", "contacts", "angle", "angular_velocity", "position"):
            trial = self.trial()
            trial["success"] = True
            trial["trace"][-1]["phase"] = "arrived"
            trial["trace"][-1][mutation] = {
                "velocity": [30.0, 0.0], "contacts": [False, False], "angle": .21,
                "angular_velocity": .41, "position": [100.0, 100.0]}[mutation]
            with self.subTest(mutation=mutation):
                score = score_control_trial(trial, self.manifest)
                self.assertFalse(score["success"])
                self.assertIn("final_quiet_window_failed", score["failure_classes"])

    def test_missing_or_duplicate_base_tick_cannot_pass(self):
        for mutation in ("missing", "duplicate", "early-stop"):
            trial = self.trial()
            if mutation == "missing":
                del trial["trace"][100]
            elif mutation == "duplicate":
                trial["trace"][100]["tick"] = 99
            else:
                trial["status"] = "fixture_failed"
                trial["completed_ticks"] = 700
                trial["trace"] = trial["trace"][:701]
            with self.subTest(mutation=mutation):
                self.assertFalse(score_control_trial(trial, self.manifest)["success"])

    def test_nonfinite_state_unknown_contacts_and_admitted_overdrive_fail_closed(self):
        for field, value in (("angle", math.nan), ("angular_velocity", 10 ** 500),
                             ("contacts", [None, True]), ("applied_torque", 10501.0),
                             ("applied_force", [281.0, 0.0]), ("applied_force", [0.0, 1.0]),
                             ("admitted_action", {"move": [2.0, 0.0]})):
            trial = self.trial()
            trial["trace"][1][field] = value
            with self.subTest(field=field):
                score = score_control_trial(trial, self.manifest)
                self.assertFalse(score["success"])
                self.assertFalse(score["integrity_valid"])

    def test_changed_goal_body_seed_or_outcome_cannot_buy_a_pass(self):
        for mutation in ("goal", "body", "seed", "outcome", "protocol", "physical-label"):
            trial = self.trial()
            if mutation == "goal":
                trial["goal"]["target"] = [0.0, 0.0]
            elif mutation == "body":
                trial["body"]["mass"] = 40.0
            elif mutation == "seed":
                trial["seed"] = 42
            elif mutation == "outcome":
                trial["outcome_contract"]["position_tolerance_leg_fraction"] = 100.0
            elif mutation == "protocol":
                trial["protocol"]["duration_ticks"] = 1
            else:
                trial["evidence_kind"] = "actual_host"
            with self.subTest(mutation=mutation):
                score = score_control_trial(trial, self.manifest)
                self.assertFalse(score["success"])
                self.assertEqual(score["denominator"], 1)

    def test_nonmapping_goal_is_an_explicit_integrity_failure(self):
        for goal in (None, [], "goal-output", 2.0):
            trial = self.trial()
            trial["goal"] = goal
            with self.subTest(goal_type=type(goal).__name__):
                score = score_control_trial(trial, self.manifest)
                self.assertFalse(score["success"])
                self.assertFalse(score["integrity_valid"])
                self.assertIn("malformed_goal_record", score["failure_classes"])

    def test_impossible_wall_remains_an_explicit_failure_denominator(self):
        trial = self.trial()
        trial["scenario_id"] = "impossible_wall"
        scale = sum(trial["body"]["leg_lengths"])
        trial["goal"]["target"] = [2.5 * scale, -(1.15 + .75) * scale]
        trial["status"] = "fixture_failed"
        score = score_control_trial(trial, self.manifest)
        self.assertFalse(score["success"])
        self.assertEqual(score["denominator"], 1)
        self.assertIn("incomplete_or_failed_trial", score["failure_classes"])



class ControlSummaryAccountingTests(unittest.TestCase):
    """Hand-written score metadata tests accounting, not physical outcomes."""
    @classmethod
    def setUpClass(cls):
        cls.manifest = json.loads((ROOT / "configs" / "embodied" / "control-development-v1.json").read_text())

    def scores(self):
        return [{"body_id": body["id"], "scenario_id": scenario["id"], "seed": seed,
                 "mode": mode, "success": scenario["id"] != "impossible_wall",
                 "integrity_valid": True, "execution_complete": True, "metrics": {},
                 "failure_classes": [] if scenario["id"] != "impossible_wall" else ["unit_fixture_impossible_wall"]}
                for body in self.manifest["bodies"] for scenario in self.manifest["scenarios"]
                for seed in self.manifest["seed_protocol"]["seeds"]
                for mode in self.manifest["comparison"]["controllers"]]

    def test_full_denominator_includes_all_impossible_walls_and_seeds(self):
        summary = summarize_control_scores(self.scores(), self.manifest)
        self.assertTrue(summary["complete_denominator"])
        self.assertEqual(summary["expected_trials"], 252)
        for mode in self.manifest["comparison"]["controllers"]:
            self.assertEqual(summary["methods"][mode]["declared_denominator"], 126)
            self.assertEqual(summary["methods"][mode]["successes"], 108)
            self.assertEqual(summary["methods"][mode]["observed_failures"], 18)
            for seed in self.manifest["seed_protocol"]["seeds"]:
                self.assertEqual(summary["by_seed"][str(seed)][mode]["declared_denominator"], 42)
        self.assertEqual(summary["matched_pairs"]["both_fail"], 18)

    def test_missing_scores_stay_unmeasured_and_do_not_invent_zero_cost(self):
        summary = summarize_control_scores([], self.manifest)
        self.assertFalse(summary["complete_denominator"])
        self.assertEqual(len(summary["missing_or_duplicate_trial_keys"]), 252)
        self.assertEqual(summary["matched_pairs"]["missing_pairs"], 126)
        for mode in self.manifest["comparison"]["controllers"]:
            self.assertIsNone(summary["methods"][mode]["success_fraction"])
            self.assertIsNone(summary["methods"][mode]["final_distance_cells"]["p50"])

    def test_duplicate_success_cannot_replace_failed_seed(self):
        rows = self.scores()
        duplicate = dict(rows[-1])
        duplicate["success"] = True
        rows.append(duplicate)
        summary = summarize_control_scores(rows, self.manifest)
        self.assertFalse(summary["complete_denominator"])
        self.assertEqual(len(summary["duplicate_trial_keys"]), 1)
        self.assertEqual(summary["unique_admissible_score_rows"], 251)
        self.assertEqual(summary["methods"]["morphology_conditioned"]["successes"], 108)
        self.assertIsNone(summary["methods"]["morphology_conditioned"]["success_fraction"])

    def test_paired_gains_regressions_and_unknown_rows_are_preserved(self):
        rows = self.scores()
        rows[0]["success"] = False
        rows[3]["success"] = False
        rows.append({**rows[0], "seed": 999})
        summary = summarize_control_scores([{"score": row} for row in rows], self.manifest)
        self.assertEqual(len(summary["matched_pairs"]["candidate_gains"]), 1)
        self.assertEqual(len(summary["matched_pairs"]["candidate_regressions"]), 1)
        self.assertEqual(len(summary["unexpected_score_rows"]), 1)
        self.assertFalse(summary["complete_denominator"])


if __name__ == "__main__":
    unittest.main()
