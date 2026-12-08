"""Independent original-source, geometry and physical-boundary witnesses."""
from copy import deepcopy
from dataclasses import replace
import unittest

from nca.contracts import ContractError, WireAction
from nca.embodied.adapters import GuardedIKAdapter, HostContractPreview
from nca.embodied.contracts import BodyMorphology, ControlObservation, ControlProposal
from nca.controllers.morphology import SemanticAction
from nca.ik.profiles import runner_right_sole_profile
from test_ik_reference import issued, request, runner_endpoint
from test_morphology import fixture, goal


class SharedContractTests(unittest.TestCase):
    def setUp(self):
        self.body = BodyMorphology("body", 1, 20, (4, 3), 2, 400, 900)
        self.observation = ControlObservation(30, "fixture:1", 2, (0, -4), (0, 0), 0, 0,
            (True, None), ((-2, 0), (2, 0)), morphology_sha256=self.body.sha256)
        self.proposal = ControlProposal(WireAction(effort=0), "balance", 30, 42, "fixture:1", 2,
            morphology_sha256=self.body.sha256)

    def test_strict_morphology_and_missing_contact(self):
        self.assertEqual(self.observation.contacts, (True, None))
        self.assertEqual(ControlObservation.from_json(self.observation.to_json()), self.observation)
        for value in (True, float("nan"), float("inf"), 0, -1):
            with self.subTest(value=value), self.assertRaises(ContractError):
                replace(self.body, mass=value)
        with self.assertRaises(ContractError):
            ControlObservation.from_dict({**self.observation.to_dict(), "evaluator_success": True})

    def test_lease_and_source_cannot_be_refreshed(self):
        self.proposal.validate_source(self.observation, current_tick=41)
        for tick in (29, 42, 43, 41.0, True):
            with self.subTest(tick=tick), self.assertRaises(ContractError):
                self.proposal.validate_source(self.observation, current_tick=tick)
        for changes in ({"tick": 31}, {"lifetime": "fixture:2"}, {"control_generation": 3},
                        {"morphology_sha256": "f"*64}, {"valid": False}, {"controllable": False}):
            with self.subTest(changes=changes), self.assertRaises(ContractError):
                self.proposal.validate_source(replace(self.observation, **changes), current_tick=31)
        with self.assertRaises(ContractError):
            replace(self.proposal, cancel_owner=True).validate_source(self.observation, current_tick=31)


class ExistingIKContractBridgeTests(unittest.TestCase):
    def setUp(self):
        self.profile = runner_right_sole_profile()
        self.solver = GuardedIKAdapter(profile=self.profile)

    def test_positions_and_exact_deltas_match_independent_contract(self):
        for current in ((0., 0.), (.72, .27), (-.72, -.27), (.7, -.25)):
            for desired in ((.35, .12), (-.65, .21), (.72, .27), (-.72, -.27)):
                for output_kind in ("joint_position", "joint_delta"):
                    view = issued(self.profile, current)
                    target, authority = request(self.profile, view, runner_endpoint(desired), output_kind=output_kind)
                    result = self.solver.solve(self.profile, target, view, authority)
                    self.assertIn(result.status, ("solved", "best_effort"))
                    result.validate_against(self.profile, target, view, authority)
                    if output_kind == "joint_delta":
                        self.assertLessEqual(max(abs(v) for v in result.reference.values), self.profile.max_delta_radians)
                    else:
                        self.assertEqual(result.status, "solved")

    def test_unreachable_projection_retains_original_target(self):
        view = issued(self.profile)
        target, authority = request(self.profile, view, (100., -100.))
        result, diagnostic = self.solver.solve_with_diagnostics(self.profile, target, view, authority)
        self.assertEqual(result.status, "best_effort")
        self.assertEqual(diagnostic.status, "projected")
        self.assertEqual(result.target_sha256, target.sha256)
        self.assertGreater(result.residual_cells, 100)
        result.validate_against(self.profile, target, view, authority)

    def test_legacy_tolerance_status_keeps_separate_roundoff_confidence(self):
        view = issued(self.profile)
        target, authority = request(self.profile, view, runner_endpoint((0., 0.)),
                                    tolerance_cells=1e-14)
        result, diagnostic = self.solver.solve_with_diagnostics(self.profile, target, view, authority)
        self.assertEqual(result.status, "solved")
        self.assertEqual(diagnostic.status, "projected")
        self.assertEqual(diagnostic.reachability, "unknown")
        self.assertIn("roundoff confidence not certified", result.reason)
        self.assertIsNotNone(result.reference)
        result.validate_against(self.profile, target, view, authority)

    def test_malformed_proposal_has_accounted_fallback(self):
        view = issued(self.profile)
        target, authority = request(self.profile, view, runner_endpoint((.2, .1)))
        for proposal in ((float("nan"), 0), (4, 4), (0,), (True, 0)):
            result, diagnostic = self.solver.solve_with_diagnostics(self.profile, target, view, authority,
                                                                    proposal=proposal)
            self.assertEqual(result.status, "solved")
            self.assertTrue(result.used_fallback)
            self.assertFalse(diagnostic.proposal_used)

    def test_expiry_takeover_replay_and_view_drift_refuse_actions(self):
        view = issued(self.profile)
        target, authority = request(self.profile, view, runner_endpoint((.2, .1)))
        for changed in (replace(authority, revoked=True), replace(authority, current_tick=target.expires_at(self.profile)),
                        replace(authority, grant_generation=authority.grant_generation + 1),
                        replace(authority, last_consumed_sequence=target.sequence)):
            result = self.solver.solve(self.profile, target, view, changed)
            self.assertEqual(result.status, "invalid_input")
            self.assertIsNone(result.reference)
        changed_view = replace(view, root_pose=replace(view.root_pose, position=(12., 20.)))
        self.assertIsNone(self.solver.solve(self.profile, target, changed_view, authority).reference)


class HostPreviewTests(unittest.TestCase):
    def boundary(self, model="jev"):
        adapter, view = fixture(model)
        return HostContractPreview(adapter.profile, expected_sha256=adapter.profile_sha256), view, goal(view)

    def test_capability_maps_and_single_use_with_no_execution_authority(self):
        for model in ("jev", "astra", "monowheel", "ripper"):
            boundary, view, context = self.boundary(model)
            proposal = boundary.prepare(SemanticAction(.5, 0, .1, .5, True), view, context,
                                        current_tick=0, deadline_tick=60)
            self.assertFalse(proposal.host_execution_authorized)
            self.assertEqual(boundary.consume_preview(proposal, view, context, current_tick=6), proposal.action)
            with self.assertRaises(ContractError):
                boundary.consume_preview(proposal, view, context, current_tick=6)
            with self.assertRaises(ContractError):
                boundary.prepare(SemanticAction(), view, context, current_tick=6, deadline_tick=60)

    def test_privileged_fields_do_not_change_features(self):
        boundary, view, context = self.boundary()
        changed = deepcopy(view)
        changed.update(evaluator_success=True, reward=999, hidden_target=(-999, -999))
        self.assertEqual(boundary.observe(view, context), boundary.observe(changed, context))
        self.assertEqual(boundary.adapter.source_sha256(view), boundary.adapter.source_sha256(changed))

    def test_fresh_view_expiry_goal_change_and_copy_refused(self):
        for mutation in ("new_tick", "expiry", "goal", "copy"):
            boundary, view, context = self.boundary()
            proposal = boundary.prepare(SemanticAction(), view, context, current_tick=0, deadline_tick=60)
            changed, selected, selected_goal, tick = deepcopy(view), proposal, context, 6
            if mutation == "new_tick":
                changed["tick"] = 6
                changed["observation_id"] = f"{changed['run_id']}:1:{changed['actor_id']}:0:6"
            elif mutation == "expiry":
                tick = 12
            elif mutation == "goal":
                selected_goal = replace(context, id="another-goal")
            else:
                selected = type(proposal).from_json(proposal.to_json())
            with self.subTest(mutation=mutation), self.assertRaises(ContractError):
                boundary.consume_preview(selected, changed, selected_goal, current_tick=tick)
            with self.assertRaises(ContractError):
                boundary.consume_preview(proposal, view, context, current_tick=6)

    def test_cancel_and_fixture_conversion_explicitly_refused(self):
        boundary, view, context = self.boundary()
        boundary.cancel()
        with self.assertRaises(ContractError):
            boundary.prepare(SemanticAction(), view, context, current_tick=0, deadline_tick=60)
        with self.assertRaisesRegex(ContractError, "embodied_host_mapping_required"):
            boundary.from_fixture(None)
