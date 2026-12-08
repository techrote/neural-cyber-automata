"""Bounded synthetic unit checks; no real-host or frozen-campaign invocation."""

from dataclasses import replace
import math
import unittest

from nca.contracts import ContractError, WireAction
from nca.embodied.contracts import BodyMorphology, ControlGoal, ControlObservation, ControlProposal
from nca.embodied.controller import MorphologyController, NOMINAL_MORPHOLOGY
from nca.embodied.fixture import (
    FixtureProtocol, FixtureScenario, FixtureTerrain, ReducedOrderFixture,
    run_control_trial,
)


def body() -> BodyMorphology:
    return BodyMorphology("unit_body", 2.0, 20.0, (2.0, 3.0), 0.5, 30.0, 80.0,
                          com_height=3.75, gravity=10.0, air_control=0.1)


def protocol() -> FixtureProtocol:
    return FixtureProtocol(60, 6, 12, 120, 0.75, 0.12, 0.55, 48, 0.45, 0.3,
                           0.9, 1.5, 1.5, 13)


def scenario() -> FixtureScenario:
    return FixtureScenario("unit_floor", FixtureTerrain(0.0, None, 0.0, 0.08),
                           1.0, 0.0, 0.0, (), ())


def fixture() -> ReducedOrderFixture:
    return ReducedOrderFixture(body(), scenario(), protocol(), seed=42,
                               initial_angle_jitter_radians=0.0,
                               initial_velocity_jitter_cells_per_second=0.0)


def observation(morphology: BodyMorphology | None = None, **changes) -> ControlObservation:
    morphology = morphology or body()
    clearance = 0.75 * sum(morphology.leg_lengths)
    original = ControlObservation(
        0, "unit_lifetime", 0, (0.0, -clearance), (0.0, 0.0), 0.0, 0.0,
        (True, True), ((-morphology.half_width, 0.0), (morphology.half_width, 0.0)),
        terrain_ahead=((-100.0, 0.0), (0.0, 0.0), (100.0, 0.0)),
        morphology_sha256=morphology.sha256,
    )
    return replace(original, **changes)


def goal(**changes) -> ControlGoal:
    return replace(ControlGoal("unit_goal", (5.0, -3.75), deadline_tick=120), **changes)


def packet(view: ControlObservation, action: WireAction) -> ControlProposal:
    return ControlProposal(action, "unit_action", view.tick, view.tick + 12,
                           view.lifetime, view.control_generation,
                           morphology_sha256=view.morphology_sha256)


class EmbodiedControllerContracts(unittest.TestCase):
    def test_nominal_comparison_has_identical_actions_on_the_nominal_body(self):
        left = MorphologyController(NOMINAL_MORPHOLOGY, mode="fixed_nominal")
        right = MorphologyController(NOMINAL_MORPHOLOGY, mode="morphology_conditioned")
        target = ControlGoal("nominal_unit", (20, -15), deadline_tick=120)
        for tick in range(0, 36, 6):
            view = observation(NOMINAL_MORPHOLOGY, tick=tick, angle=.11, angular_velocity=-.2)
            a, b = left.step(view, target), right.step(view, target)
            self.assertEqual(a.action, b.action)
            self.assertEqual(a.foot_target_root, b.foot_target_root)

    def test_descriptor_name_is_metadata_and_not_a_controller_feature(self):
        other = replace(body(), id="different_public_name")
        a = MorphologyController(body()).step(observation(), goal())
        b = MorphologyController(other).step(observation(other), goal())
        self.assertEqual(a.action, b.action)
        self.assertEqual(a.foot_target_root, b.foot_target_root)

    def test_controller_cannot_accept_an_unbound_or_different_body(self):
        for digest in (None, "f" * 64):
            with self.subTest(digest=digest):
                result = MorphologyController(body()).step(observation(morphology_sha256=digest), goal())
                self.assertTrue(result.cancel_owner)
                self.assertEqual(result.action.effort, 0.0)
                self.assertEqual(result.reason, "morphology_descriptor_mismatch")

    def test_real_host_evidence_is_not_silently_a_fixture_actuator_map(self):
        result = MorphologyController(body()).step(observation(evidence_kind="copied_host_observation"), goal())
        self.assertTrue(result.cancel_owner)
        self.assertEqual(result.reason, "real_host_mapping_requires_separate_admission")

    def test_unknown_contact_withholds_both_traction_and_launch(self):
        result = MorphologyController(body()).step(observation(contacts=(False, None)), goal())
        self.assertEqual(result.phase, "contact_unknown")
        self.assertEqual(result.action.move, (0.0, 0.0))
        self.assertEqual(result.action.effort, 0.0)
        self.assertFalse(result.action.primary)
        self.assertIsNone(result.foot_target_root)

    def test_all_airborne_observations_do_not_create_a_support_pulse(self):
        control = MorphologyController(body())
        for tick in (0, 6, 12, 18):
            result = control.step(observation(tick=tick, contacts=(False, False)), goal())
            self.assertEqual(result.phase, "airborne")
            self.assertFalse(result.action.primary)

    def test_source_expiry_is_exclusive_and_deadline_caps_lease(self):
        view = observation()
        result = MorphologyController(body()).step(view, goal(deadline_tick=5), current_tick=4)
        self.assertEqual(result.expires_tick, 5)
        result.validate_source(view, current_tick=4)
        with self.assertRaisesRegex(ContractError, "embodied_expired"):
            result.validate_source(view, current_tick=5)
        refused = MorphologyController(body()).step(view, goal(), current_tick=12)
        self.assertTrue(refused.cancel_owner)
        self.assertEqual(refused.expires_tick, refused.source_tick)

    def test_gap_replay_and_takeover_retire_the_current_invocation(self):
        for changed in (observation(tick=0), observation(tick=12),
                        observation(tick=6, control_generation=1), observation(tick=6, lifetime="new_lifetime")):
            with self.subTest(changed=changed):
                control = MorphologyController(body())
                control.step(observation(), goal())
                result = control.step(changed, goal())
                self.assertTrue(result.cancel_owner)
                self.assertEqual(result.action.effort, 0.0)
                self.assertTrue(control.step(observation(tick=18), goal()).cancel_owner)

    def test_cancel_does_not_auto_resume_from_a_fresh_observation(self):
        control = MorphologyController(body())
        control.step(observation(), goal())
        control.cancel()
        self.assertTrue(control.step(observation(tick=6), goal()).cancel_owner)
        control.reset()
        self.assertFalse(control.step(observation(tick=6), goal(id="new_goal")).cancel_owner)

    def test_goal_identity_cannot_change_payload(self):
        control = MorphologyController(body())
        control.step(observation(), goal())
        result = control.step(observation(tick=6), goal(target=(6, -3.75)))
        self.assertEqual(result.reason, "goal_payload_changed")

    def test_recovery_requires_an_uninterrupted_quiet_window(self):
        control = MorphologyController(body())
        self.assertEqual(control.step(observation(angle=.9), goal()).phase, "posture_recovery")
        self.assertEqual(control.step(observation(tick=6, angle=.1), goal()).phase, "posture_recovery")
        self.assertEqual(control.step(observation(tick=12, angle=.3), goal()).phase, "posture_recovery")
        for tick in (18, 24, 30):
            self.assertEqual(control.step(observation(tick=tick, angle=.1), goal()).phase, "posture_recovery")
        self.assertNotEqual(control.step(observation(tick=36, angle=.1), goal()).phase, "posture_recovery")

    def test_mirrored_geometry_reverses_drive_and_trim(self):
        right = MorphologyController(body()).step(observation(angle=.1, angular_velocity=.2, velocity=(.3, 0)), goal())
        left = MorphologyController(body()).step(observation(angle=-.1, angular_velocity=-.2, velocity=(-.3, 0)), goal(target=(-5, -3.75)))
        self.assertAlmostEqual(right.action.move[0], -left.action.move[0])
        self.assertAlmostEqual(right.action.trim, -left.action.trim)
        self.assertAlmostEqual(right.foot_target_root[0], -left.foot_target_root[0])
        self.assertAlmostEqual(right.foot_target_root[1], left.foot_target_root[1])

    def test_repeated_terrain_coordinates_are_a_refusal(self):
        view = observation(terrain_ahead=((0.0, 0.0), (0.0, 10.0)))
        result = MorphologyController(body()).step(view, goal())
        self.assertEqual(result.reason, "invalid_local_terrain_samples")
        self.assertTrue(result.cancel_owner)

    def test_advisory_is_not_a_terminal_success(self):
        control = MorphologyController(body())
        quiet_goal = goal(target=(0, -3.75))
        result = None
        for tick in (0, 6, 12, 18, 24):
            result = control.step(observation(tick=tick), quiet_goal)
        self.assertTrue(result.arrival_advisory)
        self.assertEqual(result.phase, "settle_hold")
        self.assertFalse(result.cancel_owner)
        self.assertNotIn("success", result.to_dict())

    def test_evaluator_labels_are_rejected_at_the_typed_input_boundary(self):
        value = observation().to_dict()
        value["evaluator_success"] = True
        with self.assertRaises(ContractError):
            ControlObservation.from_dict(value)
        for value in (math.nan, math.inf, True):
            with self.subTest(value=value), self.assertRaises(ContractError):
                observation(angle=value)


class EmbodiedFixtureOwnership(unittest.TestCase):
    def test_neutral_equilibrium_has_no_position_repair(self):
        owner = fixture()
        view = owner.observe()
        initial = (owner.x, owner.y, owner.angle)
        action = packet(view, WireAction(effort=0.0))
        for _ in range(6):
            row = owner.step(action, view)
            self.assertEqual((owner.x, owner.y, owner.angle), initial)
            self.assertEqual(row["passive_force"], [0.0, 0.0])
            self.assertEqual(row["contacts"], [True, True])

    def test_accepted_force_and_torque_change_velocity_by_declared_equations(self):
        owner = fixture()
        view = owner.observe()
        row = owner.step(packet(view, WireAction(move=(0.5, 0), trim=.2, effort=1)), view)
        self.assertAlmostEqual(owner.vx, (15.0 / 2.0) / 60.0)
        self.assertAlmostEqual(owner.omega, (16.0 / 20.0) / 60.0)
        self.assertAlmostEqual(owner.x, owner.vx / 60.0)
        self.assertAlmostEqual(owner.angle, owner.omega / 60.0)
        self.assertEqual(row["applied_force"], [15.0, 0.0])
        self.assertEqual(row["applied_torque"], 16.0)

    def test_impulse_is_a_velocity_change_not_teleport_or_inferred_arrival(self):
        owner = fixture()
        view = owner.observe()
        initial_y = owner.y
        action = packet(view, WireAction(primary=True, effort=1))
        row = owner.step(action, view)
        self.assertTrue(row["impulse_applied"])
        self.assertLess(owner.vy, 0)
        self.assertAlmostEqual(owner.y - initial_y, owner.vy / 60.0)
        row2 = owner.step(action, view)
        self.assertFalse(row2["impulse_applied"])
        self.assertEqual(owner.tick, 2)

    def test_owner_cancellation_preserves_body_motion_and_revokes_old_packet(self):
        owner = fixture()
        view = owner.observe()
        action = packet(view, WireAction(move=(.5, 0), effort=1))
        owner.step(action, view)
        before = (owner.x, owner.y, owner.vx, owner.vy, owner.angle, owner.omega)
        owner.cancel()
        self.assertEqual(before, (owner.x, owner.y, owner.vx, owner.vy, owner.angle, owner.omega))
        self.assertEqual(owner.control_generation, 1)
        with self.assertRaisesRegex(ContractError, "embodied_fixture_terminal"):
            owner.step(action, view)
        self.assertEqual(owner.tick, 1)

    def test_forged_observation_cannot_authorize_a_body_step(self):
        owner = fixture()
        issued = owner.observe()
        fake = replace(issued, position=(1.0, issued.position[1]))
        with self.assertRaisesRegex(ContractError, "embodied_fixture_source"):
            owner.step(packet(fake, WireAction()), fake)
        self.assertEqual(owner.tick, 0)

    def test_old_source_expires_at_exactly_twelve_ticks(self):
        owner = fixture()
        view = owner.observe()
        action = packet(view, WireAction(effort=0))
        for _ in range(12):
            owner.step(action, view)
        with self.assertRaisesRegex(ContractError, "embodied_expired"):
            owner.step(action, view)
        self.assertEqual(owner.tick, 12)

    def test_unmapped_fixture_channel_is_refused_without_a_tick(self):
        owner = fixture()
        view = owner.observe()
        for action in (WireAction(move=(0, 1)), WireAction(aim=(1, 0)), WireAction(auxiliary=True)):
            with self.subTest(action=action), self.assertRaisesRegex(ContractError, "embodied_fixture_capability"):
                owner.step(packet(view, action), view)
            self.assertEqual(owner.tick, 0)

    def test_unit_trial_cancellation_retains_every_confirmed_tick(self):
        # This is a separate tiny generated smoke declaration, not a frozen
        # public campaign case or a behaviour-success comparison.
        manifest = {
            "schema": "embodied-control-development/v1", "evidence_kind": "mathematical_fixture",
            "seed_protocol": {"seeds": [5], "generator": "python_random_Random",
                              "initial_angle_jitter_radians": 0.0,
                              "initial_velocity_jitter_cells_per_second": 0.0,
                              "impulse_multiplier_range": [1.0, 1.0]},
            "protocol": protocol().to_dict(), "bodies": [body().to_dict()],
            "scenarios": [scenario().to_dict()],
            "comparison": {"controllers": ["morphology_conditioned"], "nominal_morphology_id": body().id},
            "outcome": {"position_tolerance_leg_fraction": 0.1},
        }
        result = run_control_trial(manifest, body().id, scenario().id, 5,
                                   "morphology_conditioned", cancel_after_tick=12)
        self.assertEqual(result["status"], "cancelled")
        self.assertEqual(result["completed_ticks"], 12)
        self.assertEqual([row["tick"] for row in result["trace"]], list(range(13)))
        self.assertEqual(result["physical_host_calls"], 0)
        self.assertEqual(result["optimizer_updates"], 0)
        self.assertTrue(result["terminal_owner_receipt"]["confirmed"])
        self.assertTrue(result["terminal_owner_receipt"]["motion_preserved"])
        self.assertEqual(result["terminal_owner_receipt"]["physical_ticks_added"], 0)
        self.assertNotIn("success", result)


if __name__ == "__main__":
    unittest.main()
