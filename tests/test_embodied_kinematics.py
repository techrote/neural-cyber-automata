"""Fresh mathematical fixtures for the opt-in embodied CPU geometry path.

These tests access no historical learned artifacts or protected evaluation data.
The independent matrix FK supplies witnesses; it does not generate candidates.
"""

from dataclasses import replace
import math
import subprocess
import sys
import unittest

from nca.contracts import ContractError
from nca.embodied.kinematics import (FEATURE_NAMES, GeometryEncoding, GuardedTwoLink,
                                      IKControlResult, encode_features, root_to_world,
                                      world_to_root)
from nca.ik.kinematics import PlanarChain, PlanarJoint, chain_from_profile, cpu_fk
from nca.ik.profiles import runner_right_sole_profile


def fixture(a=2., b=1., *, limits=((-math.pi, math.pi), (-math.pi, math.pi)),
            center=(0., 0.), zeros=(0., 0.)):
    return PlanarChain(
        "embodied-unit-geometry", "root",
        (PlanarJoint("first", "root", "middle", center, (0., 0.), zeros[0], *limits[0]),
         PlanarJoint("second", "middle", "tip", (a, 0.), (0., 0.), zeros[1], *limits[1])),
        (b, 0.),
    )


def witnessed(chain, q):
    result = cpu_fk(chain, q)
    assert result.valid
    return result.point


def retained_tolerance_boundary_chain():
    """Opened public case near-equal-fold/seed-91111/case-52, never final data."""
    return PlanarChain(
        "embodied-near-equal-fold", "root",
        (PlanarJoint("q1", "root", "proximal", (0., 0.), (.13, -.07),
                     0., -math.pi, math.pi),
         PlanarJoint("q2", "proximal", "distal", (1.13, -.07),
                     (-.11000011, .030000029999999997), 0., -math.pi, math.pi)),
        (.8900008899999999, .030000029999999997),
    )


class EmbodiedKinematicsTests(unittest.TestCase):
    def assertWitness(self, chain, result, target, tolerance=1e-9):
        self.assertIn(result.status, ("solved", "projected"))
        actual = witnessed(chain, result.configuration)
        self.assertLessEqual(math.dist(actual, result.point_root), tolerance)
        self.assertAlmostEqual(math.dist(actual, target), result.residual_cells, delta=tolerance)
        for q, joint in zip(result.configuration, chain.joints):
            self.assertLessEqual(joint.lower, q)
            self.assertLessEqual(q, joint.upper)

    def test_same_public_runner_geometry_and_limits(self):
        chain = chain_from_profile(runner_right_sole_profile())
        solver = GuardedTwoLink(chain)
        for q in ((0., 0.), (-.75, -.3), (.75, .3), (-.4, .21), (.3, -.27)):
            with self.subTest(q=q):
                target = witnessed(chain, q)
                result = solver.solve(target, (0., 0.))
                self.assertEqual(result.status, "solved")
                self.assertFalse(result.proposal_used)
                self.assertFalse(result.fallback_used)
                self.assertWitness(chain, result, target)
                self.assertLessEqual(result.residual_cells, 1e-8)

    def test_synthetic_lengths_asymmetry_and_displaced_anchors(self):
        chain = PlanarChain(
            "embodied-displaced-unit", "base",
            (PlanarJoint("a", "base", "middle", (1., 2.), (.5, -1.), .7, -1.2, .8),
             PlanarJoint("b", "middle", "end", (-1., .5), (.25, .5), -.4, -.7, 1.1)),
            (.75, -.25),
        )
        solver = GuardedTwoLink(chain)
        for q in ((-.6, .8), (-1.2, -.7), (.8, 1.1), (.2, -.4)):
            target = witnessed(chain, q)
            result = solver.solve(target, (0., 0.))
            self.assertEqual(result.status, "solved")
            self.assertWitness(chain, result, target)

    def test_scale_conditioning_preserves_same_reachable_domain(self):
        for scale in (1e-6, .001, 1., 1000., 1e5):
            with self.subTest(scale=scale):
                chain = fixture(2. * scale, .7 * scale)
                target = witnessed(chain, (.6, -.8))
                result = GuardedTwoLink(chain).solve(target, (0., 0.))
                self.assertEqual(result.status, "solved")
                self.assertLess(result.residual_relative, 1e-10)
                self.assertWitness(chain, result, target, tolerance=1e-9 * max(scale, 1.))

    def test_both_branches_ranked_by_hard_stop_distance(self):
        chain = fixture()
        target = witnessed(chain, (.3, 1.2))
        solver = GuardedTwoLink(chain)
        positive = solver.solve(target, (.3, 1.2))
        negative = solver.solve(target, (1.1, -1.2))
        self.assertEqual(positive.branch, 1)
        self.assertEqual(negative.branch, -1)
        self.assertWitness(chain, positive, target)
        self.assertWitness(chain, negative, target)

    def test_explicit_posture_can_select_other_accurate_branch(self):
        chain = fixture()
        current = (.3, 1.2)
        target = witnessed(chain, current)
        solver = GuardedTwoLink(chain)
        preferred = solver.solve(target, (1.1, -1.2)).configuration
        ordinary = solver.solve(target, current)
        hinted = solver.solve(target, current, posture=preferred)
        self.assertEqual(ordinary.branch, 1)
        self.assertEqual(hinted.branch, -1)
        self.assertWitness(chain, hinted, target)
        proposed = solver.solve(target, current, proposal=current, posture=preferred)
        self.assertEqual(proposed.branch, -1)
        self.assertEqual(proposed.proposal_status, "posture_preference")
        self.assertTrue(proposed.fallback_used)
        self.assertFalse(proposed.proposal_used)
        # The preference cannot make an opposite-branch proposal look near current.
        rejected = solver.solve(target, current, proposal=preferred, posture=preferred)
        self.assertEqual(rejected.proposal_status, "branch_discontinuity")

    def test_malformed_or_illegal_posture_is_explicit_invalid_input(self):
        solver = GuardedTwoLink(fixture())
        for posture in ([], (math.nan, 0.), (4., 0.), (True, 0.)):
            result = solver.solve((2., 1.), (0., 0.), posture=posture)
            self.assertEqual(result.status, "invalid_input")
            self.assertIsNone(result.configuration)

    def test_singular_outer_inner_and_equal_folded_continuum(self):
        for chain, current, target in (
            (fixture(), (0., 0.), (3., 0.)),
            (fixture(), (0., 3.), (1., 0.)),
            (fixture(1., 1.), (.7, 3.), (0., 0.)),
        ):
            result = GuardedTwoLink(chain).solve(target, current)
            self.assertEqual(result.status, "solved")
            self.assertEqual(result.branch, 0)
            self.assertWitness(chain, result, target)
        equal = GuardedTwoLink(fixture(1., 1.)).solve((0., 0.), (.7, 3.))
        self.assertAlmostEqual(equal.configuration[0], .7)

    def test_near_singular_targets_remain_in_valid_denominator(self):
        chain = fixture()
        solver = GuardedTwoLink(chain)
        for elbow in (1e-8, -1e-8, 1e-5, -1e-5, math.pi - 1e-7, -math.pi + 1e-7):
            target = witnessed(chain, (.2, elbow))
            result = solver.solve(target, (.2, elbow))
            self.assertEqual(result.status, "solved")
            self.assertWitness(chain, result, target)

    def test_retained_open_tolerance_boundary_is_not_claimed_solved(self):
        chain = retained_tolerance_boundary_chain()
        solver = GuardedTwoLink(chain)
        current = (1.931682974690017, .8113578469906164)
        result = solver.solve((0., 0.), current)
        self.assertEqual(result.status, "projected")
        self.assertEqual(result.reachability, "outside_annulus")
        self.assertEqual(result.configuration, (current[0], math.pi))
        self.assertAlmostEqual(result.residual_cells, 9.999999999604984e-7, delta=1e-15)
        self.assertGreater(result.residual_cells + result.roundoff_allowance_cells, solver.tolerance)
        self.assertTrue(result.actionable)
        self.assertIn("uncertified", result.reason)
        self.assertWitness(chain, result, (0., 0.))
        # The original point/residual remain available; representation through
        # a world frame cannot manufacture a solved claim at this boundary.
        for position, angle in (((0., 0.), 0.), ((7., -11.), math.pi / 2),
                                ((-13., 5.), -2.7), ((100., -80.), math.pi)):
            target_world = root_to_world((0., 0.), position, angle)
            converted = world_to_root(target_world, position, angle)
            transformed = solver.solve(converted, current)
            self.assertEqual(transformed.status, "projected")
            self.assertEqual(transformed.configuration, result.configuration)
            self.assertEqual(transformed.residual_cells, result.residual_cells)
            independent_world = root_to_world(witnessed(chain, transformed.configuration), position, angle)
            self.assertAlmostEqual(math.dist(independent_world, target_world), 1e-6, delta=1e-13)

    def test_tolerance_boundary_proposal_cannot_bypass_arithmetic_guard(self):
        chain = retained_tolerance_boundary_chain()
        proposed = (1.931682974690017, math.pi)
        result = GuardedTwoLink(chain).solve((0., 0.), proposed, proposal=proposed)
        self.assertEqual(result.status, "projected")
        self.assertEqual(result.proposal_status, "residual")
        self.assertFalse(result.proposal_used)
        self.assertTrue(result.fallback_used)
        self.assertEqual(result.configuration, proposed)

    def test_mirrored_geometry_and_limits_retain_same_residual(self):
        original = fixture(2., .8, limits=((-1.2, .8), (-.7, 1.1)), center=(.4, -.2), zeros=(.3, -.2))
        def mirror(v):
            return -v[0], v[1]
        mirrored = replace(original, id="embodied-mirrored-unit", joints=tuple(
            replace(j, parent_anchor=mirror(j.parent_anchor), child_anchor=mirror(j.child_anchor),
                    zero_radians=-j.zero_radians, lower=-j.upper, upper=-j.lower)
            for j in original.joints), effector_local=mirror(original.effector_local))
        target = witnessed(original, (.4, .9))
        one = GuardedTwoLink(original).solve(target, (0., 0.))
        two = GuardedTwoLink(mirrored).solve(mirror(target), (0., 0.))
        self.assertEqual(one.status, "solved")
        self.assertEqual(two.status, "solved")
        self.assertWitness(mirrored, two, mirror(target))
        for a, b in zip(one.configuration, two.configuration):
            self.assertAlmostEqual(a, -b, places=10)

    def test_world_root_round_trip_and_wrapped_frame_angles(self):
        target = (4.3, -2.6)
        for angle in (0., .6, -math.pi, math.pi, 7 * math.pi):
            world = root_to_world(target, (113.5, -78.), angle)
            local = world_to_root(world, (113.5, -78.), angle)
            self.assertLess(math.dist(target, local), 1e-12)
        self.assertLess(math.dist(root_to_world(target, (3., 2.), .3),
                                 root_to_world(target, (3., 2.), .3 + math.tau)), 1e-12)

    def test_frame_conversion_refuses_nonfinite_and_overflow(self):
        for fn in (root_to_world, world_to_root):
            for point, origin, angle in (((math.nan, 0.), (0., 0.), 0.),
                                         ((0., 0.), (0., 0.), True),
                                         ((0., 0.), (0., 0.), math.inf)):
                with self.assertRaises(ContractError):
                    fn(point, origin, angle)
        with self.assertRaises(ContractError):
            world_to_root((1e308, 0.), (-1e308, 0.), 0.)

    def test_outer_and_inner_projection_preserve_original_error(self):
        chain = fixture()
        solver = GuardedTwoLink(chain)
        for target, expected in (((4., 0.), 1.), ((0., 0.), 1.), ((0., -5.), 2.)):
            result = solver.solve(target, (0., 0.))
            self.assertEqual(result.status, "projected")
            self.assertEqual(result.reachability, "outside_annulus")
            self.assertAlmostEqual(result.residual_cells, expected, places=12)
            self.assertWitness(chain, result, target)

    def test_joint_limited_projection_reports_original_target_failure(self):
        chain = fixture(limits=((-0.5, 0.5), (0.2, 1.2)))
        target = (-.2, 2.5)
        result = GuardedTwoLink(chain).solve(target, (0., .4))
        self.assertEqual(result.status, "projected")
        self.assertEqual(result.reachability, "joint_limited")
        self.assertWitness(chain, result, target)
        self.assertIn(0, result.active_limits)

    def test_projection_no_worse_than_independent_dense_grid_witness(self):
        chain = fixture(1.3, 1.8, limits=((-1.3, .4), (-.7, 2.4)), zeros=(.4, -.2))
        solver = GuardedTwoLink(chain)
        for target in ((-3., -2.), (.1, .2), (3., -1.5), (-2., 2.3)):
            result = solver.solve(target, (0., 0.))
            self.assertWitness(chain, result, target)
            grid_best = min(math.dist(witnessed(chain, (min(.4, -1.3 + 1.7 * i / 36),
                                                       min(2.4, -.7 + 3.1 * j / 36))), target)
                            for i in range(37) for j in range(37))
            self.assertLessEqual(result.residual_cells, grid_best + 1e-10)
            self.assertLessEqual(result.candidate_count, 48)

    def test_locked_override_bounds_and_initial_pose_outside_solve_interval(self):
        chain = fixture()
        q = (.2, .6)
        target = witnessed(chain, q)
        result = GuardedTwoLink(chain).solve(target, (-.4, -.3), lower=q, upper=q)
        self.assertEqual(result.status, "solved")
        self.assertEqual(result.configuration, q)
        self.assertEqual(result.active_limits, (0, 1))

    def test_collapsed_solve_box_retains_exact_error_when_target_unreachable(self):
        chain = fixture()
        locked = (.2, -.8)
        target = (-2., 3.)
        result = GuardedTwoLink(chain).solve(target, (0., 0.), lower=locked, upper=locked)
        self.assertEqual(result.status, "projected")
        self.assertEqual(result.configuration, locked)
        self.assertTrue(result.actionable)
        self.assertWitness(chain, result, target)

    def test_projection_arc_center_continua_retain_nearest_current(self):
        chain = fixture()
        for current, target, lower, upper in (
            ((0., .3), (2., 0.), (0., -.8), (0., .8)),
            ((.3, .7), (0., 0.), (-.6, .7), (.8, .7)),
        ):
            with self.subTest(current=current):
                result = GuardedTwoLink(chain).solve(target, current, lower=lower, upper=upper)
                self.assertEqual(result.status, "projected")
                self.assertEqual(result.configuration, current)
                self.assertWitness(chain, result, target)

    def test_restricted_bounds_not_silently_expanded(self):
        solver = GuardedTwoLink(fixture())
        result = solver.solve((-3., 0.), (0., 0.), lower=(-.3, -.2), upper=(.3, .2))
        self.assertEqual(result.status, "projected")
        self.assertTrue(all(lo <= q <= hi for q, lo, hi in zip(result.configuration, (-.3, -.2), (.3, .2))))

    def test_valid_external_proposal_is_counted_without_fallback(self):
        chain = fixture()
        q, current = (.1, .6), (.05, .5)
        target = witnessed(chain, q)
        result = GuardedTwoLink(chain).solve(target, current, proposal=q)
        self.assertEqual(result.source, "proposal")
        self.assertTrue(result.proposal_used)
        self.assertFalse(result.fallback_used)
        self.assertEqual(result.proposal_status, "accepted")
        self.assertWitness(chain, result, target)

    def test_rejected_proposals_always_keep_valid_target(self):
        chain = fixture()
        q, current = (.1, .6), (.05, .5)
        target = witnessed(chain, q)
        for proposal, reason in (([], "invalid_shape"), ((math.nan, 0.), "nonfinite"),
                                 ((True, .6), "nonfinite"), ((4., .6), "joint_limit"),
                                 ((.05, .5), "residual"), ((1., 1.), "branch_discontinuity")):
            with self.subTest(reason=reason):
                result = GuardedTwoLink(chain).solve(target, current, proposal=proposal)
                self.assertEqual(result.status, "solved")
                self.assertFalse(result.proposal_used)
                self.assertTrue(result.fallback_used)
                self.assertEqual(result.proposal_status, reason)
                self.assertWitness(chain, result, target)

    def test_correct_but_branch_jumping_proposal_uses_nearer_fallback(self):
        chain = fixture()
        q = (.3, 1.2)
        target = witnessed(chain, q)
        other = GuardedTwoLink(chain).solve(target, (1.1, -1.2))
        result = GuardedTwoLink(chain).solve(target, q, proposal=other.configuration)
        self.assertEqual(result.proposal_status, "branch_discontinuity")
        self.assertTrue(result.fallback_used)
        self.assertEqual(result.branch, 1)

    def test_current_measurement_never_wrapped_or_clamped(self):
        solver = GuardedTwoLink(fixture())
        for current in ((0., 2 * math.pi), (math.nan, 0.), (True, 0.), (0.,), None):
            result = solver.solve((2., 1.), current)
            self.assertEqual(result.status, "invalid_input")
            self.assertIsNone(result.configuration)
            self.assertIsNone(result.point_root)

    def test_invalid_bounds_targets_and_boolean_config(self):
        solver = GuardedTwoLink(fixture())
        for kwargs in ({"lower": (-4., 0.)}, {"lower": (.4, 0.), "upper": (.1, .2)},
                       {"upper": (math.inf, 0.)}):
            self.assertEqual(solver.solve((1., 1.), (0., 0.), **kwargs).status, "invalid_input")
        for target in ((math.inf, 0.), (True, 0.), (1e308, 1e308), (0.,), "bad"):
            self.assertEqual(solver.solve(target, (0., 0.)).status, "invalid_input")
        with self.assertRaises(ContractError):
            GuardedTwoLink(fixture(), tolerance_cells=True)
        with self.assertRaises(ContractError):
            GuardedTwoLink(fixture(1e-6, 1e-6), tolerance_relative=5e-324)

    def test_unsupported_morphology_is_explicit(self):
        chain = fixture()
        for invalid in (None, fixture(0., 1.), replace(chain, joints=(chain.joints[0],)),
                        replace(chain, joints=(chain.joints[0], replace(chain.joints[1], participation="passive")))):
            with self.assertRaises(ContractError):
                GuardedTwoLink(invalid)

    def test_feature_version_scale_invariance_and_hard_stop_identity(self):
        q = (.3, -.4)
        values = []
        for scale in (.001, 1., 1000.):
            chain = fixture(2. * scale, scale, center=(.7 * scale, -.3 * scale))
            feature = encode_features(chain, witnessed(chain, q), q)
            self.assertIsInstance(feature, GeometryEncoding)
            self.assertEqual(feature.feature_names, FEATURE_NAMES)
            self.assertEqual(feature.version, "embodied-two-link-v1")
            values.append(feature.values)
        for row in values[1:]:
            self.assertLess(max(abs(a - b) for a, b in zip(values[0], row)), 1e-12)
        solver = GuardedTwoLink(fixture())
        negative = solver.encode((1., 0.), (-math.pi, 0.))
        positive = solver.encode((1., 0.), (math.pi, 0.))
        self.assertNotEqual(negative.values[12], positive.values[12])

    def test_result_roundtrip_and_invalid_pose_refusal(self):
        result = GuardedTwoLink(fixture()).solve((2., 1.), (0., 0.))
        self.assertEqual(result, IKControlResult.from_json(result.to_json()))
        with self.assertRaises(ContractError):
            IKControlResult("invalid_input", "bad", configuration=(0., 0.))
        with self.assertRaises(ContractError):
            replace(result, proposal_status="residual", fallback_used=False)
        with self.assertRaises(ContractError):
            replace(result, status="projected", reachability="reachable")

    def test_cpu_module_imports_no_optional_runtime_or_host(self):
        program = """
import importlib.abc
import sys
class Forbid(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] in ('torch', 'numpy') or fullname == 'nca.adapters.godot':
            raise AssertionError('unexpected optional or host import: ' + fullname)
sys.meta_path.insert(0, Forbid())
from nca.embodied.kinematics import GuardedTwoLink
from nca.ik.kinematics import chain_from_profile
from nca.ik.profiles import runner_right_sole_profile
assert GuardedTwoLink(chain_from_profile(runner_right_sole_profile())).solve((4.6, 9.), (0., 0.)).status == 'solved'
"""
        subprocess.run([sys.executable, "-c", program], check=True, capture_output=True, text=True)


if __name__ == "__main__":
    unittest.main()
