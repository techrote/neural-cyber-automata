"""Guarded, morphology-conditioned nominal two-link control on the CPU.

This module produces geometric references, never physical actuation. Existing
``PlanarChain`` anchor/zero conventions remain authoritative. The compact path
retains both analytic branches and solves each constrained workspace boundary;
an optional external proposal must pass the same geometry and bound checks.
No model, checkpoint, dataset, optional numerical runtime or host is imported.

For two active rotary joints, an interior distance minimum either reaches the
target or has a singular Jacobian. Other minima lie on the four joint-interval
edges. Each edge and singular locus is a circular arc, whose nearest point is
an aligned angle or an endpoint. Enumerating these finite candidates covers the
continuous rectangle in exact arithmetic. Floating-point output is still an
independently checkable nominal candidate, not a physical feasibility proof.

© 2026 techrote. All rights reserved.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Literal

from nca.contracts import ContractError, Record, digest
from nca.ik.kinematics import PlanarChain


ENCODING_VERSION = "embodied-two-link-v1"
FEATURE_NAMES = (
    "target_x_over_reach", "target_y_over_reach",
    "first_length_over_reach", "second_length_over_reach",
    "first_direction_x", "first_direction_y",
    "second_direction_x", "second_direction_y",
    "current_first_sin", "current_first_cos",
    "current_second_sin", "current_second_cos",
    "current_first_over_pi", "current_second_over_pi",
    "first_lower_over_pi", "first_upper_over_pi",
    "second_lower_over_pi", "second_upper_over_pi",
)


@dataclass(frozen=True)
class GeometryEncoding(Record):
    """Versioned features; hard-stop representatives accompany periodic values."""

    values: tuple[float, ...]
    reach_cells: float
    chain_sha256: str
    feature_names: tuple[str, ...] = FEATURE_NAMES
    version: Literal["embodied-two-link-v1"] = ENCODING_VERSION

    def validate(self) -> None:
        digest(self.chain_sha256, "features.chain_sha256")
        if self.feature_names != FEATURE_NAMES or len(self.values) != len(FEATURE_NAMES):
            raise ContractError("embodied_features", "exact versioned feature ordering required")
        if self.reach_cells <= 0:
            raise ContractError("embodied_features", "positive nominal reach required")


@dataclass(frozen=True)
class IKControlResult(Record):
    """Auditable geometric output; ``solved`` means nominal tolerance only.

    A projected result remains a failed original-target solve. Its target is
    never replaced when reporting residuals. ``fallback_used`` specifically
    records a supplied proposal being rejected before the exact CPU path.
    """

    status: Literal["solved", "projected", "invalid_input"]
    reason: str
    configuration: tuple[float, float] | None = None
    point_root: tuple[float, float] | None = None
    residual_cells: float | None = None
    residual_relative: float | None = None
    source: Literal["none", "proposal", "analytic", "projection"] = "none"
    proposal_status: Literal[
        "not_supplied", "accepted", "nonfinite", "invalid_shape",
        "joint_limit", "residual", "branch_discontinuity", "posture_preference",
    ] = "not_supplied"
    proposal_used: bool = False
    fallback_used: bool = False
    branch: Literal[-1, 0, 1] | None = None
    candidate_count: int = 0
    reachability: Literal["reachable", "outside_annulus", "joint_limited", "unknown"] = "unknown"
    active_limits: tuple[int, ...] = ()
    roundoff_allowance_cells: float = 0.0
    feature_encoding: Literal["embodied-two-link-v1"] = ENCODING_VERSION
    evidence_kind: Literal["nominal_geometry"] = "nominal_geometry"
    schema_version: Literal[1] = 1

    def validate(self) -> None:
        if self.roundoff_allowance_cells < 0:
            raise ContractError("embodied_result", "arithmetic allowance must be nonnegative")
        if self.candidate_count < 0 or any(i not in (0, 1) for i in self.active_limits):
            raise ContractError("embodied_result", "invalid candidate or active-bound accounting")
        values = (self.configuration, self.point_root, self.residual_cells, self.residual_relative)
        if self.status == "invalid_input":
            if (any(v is not None for v in values) or self.source != "none"
                    or self.branch is not None or self.candidate_count != 0
                    or self.active_limits or self.reachability != "unknown"):
                raise ContractError("embodied_result", "refused inputs cannot contain a pose")
        elif any(v is None for v in values) or self.source == "none":
            raise ContractError("embodied_result", "usable nominal result requires complete geometry")
        if self.residual_cells is not None and min(self.residual_cells, self.residual_relative) < 0:
            raise ContractError("embodied_result", "residuals must be nonnegative")
        if self.proposal_used != (self.source == "proposal"):
            raise ContractError("embodied_result", "proposal contribution must match output source")
        if self.proposal_used and (self.proposal_status != "accepted" or self.fallback_used):
            raise ContractError("embodied_result", "accepted proposal has no fallback contribution")
        if self.fallback_used != (self.proposal_status not in ("not_supplied", "accepted")):
            raise ContractError("embodied_result", "proposal rejection must account for fallback")
        if self.status == "solved" and self.reachability != "reachable":
            raise ContractError("embodied_result", "solved result must report nominal reachability")
        if self.status == "projected" and (self.source != "projection" or self.reachability == "reachable"):
            raise ContractError("embodied_result", "projected target remains an unsuccessful original solve")

    @property
    def actionable(self) -> bool:
        """Eligible as a nominal reference; this grants no host actuation."""
        return self.status in ("solved", "projected")


def _pair(value, name: str) -> tuple[float, float]:
    if not isinstance(value, (tuple, list)) or len(value) != 2:
        raise ContractError("invalid_shape", name + " requires two finite numeric values")
    if any(type(v) not in (int, float) for v in value):
        raise ContractError("nonfinite", name + " requires numbers, excluding booleans")
    try:
        result = float(value[0]), float(value[1])
    except OverflowError as exc:
        raise ContractError("nonfinite", name + " is not representable") from exc
    if not all(math.isfinite(v) for v in result):
        raise ContractError("nonfinite", name + " requires finite values")
    return result


def _angle(value, name: str) -> float:
    if type(value) not in (int, float):
        raise ContractError("nonfinite", name + " requires a finite angle")
    try:
        result = float(value)
    except OverflowError as exc:
        raise ContractError("nonfinite", name + " is not representable") from exc
    if not math.isfinite(result):
        raise ContractError("nonfinite", name + " requires a finite angle")
    return result


def _rotate(v: tuple[float, float], angle: float) -> tuple[float, float]:
    c, s = math.cos(angle), math.sin(angle)
    return c * v[0] - s * v[1], s * v[0] + c * v[1]


def world_to_root(point, root_position, root_angle) -> tuple[float, float]:
    """Observed root frame only; x right/y down, cells and clockwise radians."""
    point, position = _pair(point, "world point"), _pair(root_position, "root position")
    angle = _angle(root_angle, "root angle")
    result = _rotate((point[0] - position[0], point[1] - position[1]), -angle)
    if not all(math.isfinite(v) for v in result):
        raise ContractError("nonfinite", "world-to-root conversion overflow")
    return result


def root_to_world(point, root_position, root_angle) -> tuple[float, float]:
    """Inverse frame conversion, with no change of physical state."""
    point, position = _pair(point, "root point"), _pair(root_position, "root position")
    offset = _rotate(point, _angle(root_angle, "root angle"))
    result = position[0] + offset[0], position[1] + offset[1]
    if not all(math.isfinite(v) for v in result):
        raise ContractError("nonfinite", "root-to-world conversion overflow")
    return result


def _equivalents(angle: float, lower: float, upper: float) -> tuple[float, ...]:
    """Legal static representatives, without treating hard stops as periodic."""
    reduced = math.remainder(angle, math.tau)
    start = math.ceil((lower - reduced) / math.tau - 1e-14)
    end = math.floor((upper - reduced) / math.tau + 1e-14)
    return tuple(min(upper, max(lower, reduced + k * math.tau)) for k in range(start, end + 1))


def _arc_angles(angle: float, lower: float, upper: float) -> tuple[float, ...]:
    return (lower, upper, *_equivalents(angle, lower, upper))


class GuardedTwoLink:
    """Cached morphology geometry with finite constrained analytic fallback.

    Constructor validation and feature encoding are separate setup costs. Every
    ``solve`` validates its complete target/current/bounds/proposal and computes
    endpoint residuals. Benchmark callers must identify whether they also time
    setup and coordinate conversion. No hidden mutable controller state exists.
    """

    id = "embodied-guarded-two-link-v1"

    def __init__(self, chain: PlanarChain, *, tolerance_cells: float = 1e-6,
                 tolerance_relative: float = 1e-6, proposal_max_step_radians: float = 0.35):
        if (not isinstance(chain, PlanarChain) or len(chain.joints) != 2
                or any(j.kind != "rotary" or j.participation != "active" for j in chain.joints)):
            raise ContractError("unsupported_profile", "two measured active rotary path joints required")
        controls = tuple(_angle(v, "solver control") for v in
                         (tolerance_cells, tolerance_relative, proposal_max_step_radians))
        if any(v <= 0 for v in controls) or controls[2] > math.pi:
            raise ContractError("embodied_config", "positive tolerances and proposal step at most pi required")
        self.chain = chain
        self.tolerance_cells, self.tolerance_relative, self.proposal_max_step_radians = controls
        first, second = chain.joints
        self.center = first.parent_anchor
        self.a = _rotate((second.parent_anchor[0] - first.child_anchor[0],
                          second.parent_anchor[1] - first.child_anchor[1]), first.zero_radians)
        self.b = _rotate((chain.effector_local[0] - second.child_anchor[0],
                          chain.effector_local[1] - second.child_anchor[1]),
                         first.zero_radians + second.zero_radians)
        self.length_a, self.length_b = math.hypot(*self.a), math.hypot(*self.b)
        self.reach = self.length_a + self.length_b
        if min(self.length_a, self.length_b) <= 1e-12 or not math.isfinite(self.reach):
            raise ContractError("unsupported_profile", "nondegenerate finite two-link geometry required")
        self.phi_a, self.phi_b = math.atan2(self.a[1], self.a[0]), math.atan2(self.b[1], self.b[0])
        self.hard_lower = tuple(j.lower for j in chain.joints)
        self.hard_upper = tuple(j.upper for j in chain.joints)
        self.tolerance = min(self.tolerance_cells, self.tolerance_relative * self.reach)
        if self.tolerance == 0.:
            raise ContractError("embodied_config", "relative tolerance underflows at this morphology scale")
        self.roundoff = 64 * math.ulp(self.reach)
        self._operand_scale = math.hypot(*chain.effector_local) + sum(
            math.hypot(*joint.parent_anchor) + math.hypot(*joint.child_anchor)
            for joint in chain.joints)

    def _guard_allowance(self, target: tuple[float, float]) -> float:
        """Conservative engineering allowance, not a formal libm error bound.

        Two rotations, anchor accumulation and a norm can round differently
        from an independently composed FK, especially after near-equal links
        cancel. Reserve 64 binary64 ulps at their coordinate/anchor operand
        scale before asserting a tolerance pass. This never changes the raw
        residual, candidate pose, requested tolerance or witness threshold.
        External world-frame conversion has its own representational limits.
        """
        return 64 * math.ulp(max(self._operand_scale, abs(target[0]), abs(target[1])))

    def _point(self, q: tuple[float, float]) -> tuple[float, float]:
        a, b = _rotate(self.a, q[0]), _rotate(self.b, q[0] + q[1])
        return self.center[0] + a[0] + b[0], self.center[1] + a[1] + b[1]

    def _branch(self, q: tuple[float, float]) -> int:
        sine = math.sin(q[1] + self.phi_b - self.phi_a)
        return 0 if abs(sine) <= 1e-12 else (1 if sine > 0 else -1)

    def _inputs(self, target, current, lower, upper):
        target, current = _pair(target, "target"), _pair(current, "current")
        lo = self.hard_lower if lower is None else _pair(lower, "lower")
        hi = self.hard_upper if upper is None else _pair(upper, "upper")
        if any(not a <= q <= b for q, a, b in zip(current, self.hard_lower, self.hard_upper)):
            raise ContractError("current_joint_limit", "current measurement exceeds a hard stop")
        if any(not a <= l <= h <= b for a, l, h, b in zip(self.hard_lower, lo, hi, self.hard_upper)):
            raise ContractError("solve_bounds", "solve interval must be a closed subset of the hard interval")
        relative = target[0] - self.center[0], target[1] - self.center[1]
        radius = math.hypot(*relative)
        if (not math.isfinite(radius) or not math.isfinite(radius / self.reach)
                or radius > 1e100):
            raise ContractError("nonfinite", "target exceeds the declared representational domain")
        return target, current, lo, hi, relative, radius

    def encode(self, target_root, current, *, lower=None, upper=None) -> GeometryEncoding:
        target, current, lo, hi, relative, _ = self._inputs(target_root, current, lower, upper)
        values = (
            relative[0] / self.reach, relative[1] / self.reach,
            self.length_a / self.reach, self.length_b / self.reach,
            self.a[0] / self.length_a, self.a[1] / self.length_a,
            self.b[0] / self.length_b, self.b[1] / self.length_b,
            math.sin(current[0]), math.cos(current[0]), math.sin(current[1]), math.cos(current[1]),
            current[0] / math.pi, current[1] / math.pi,
            lo[0] / math.pi, hi[0] / math.pi, lo[1] / math.pi, hi[1] / math.pi,
        )
        return GeometryEncoding(values, self.reach, self.chain.sha256)

    def solve(self, target_root, current, proposal=None, lower=None, upper=None, *,
              posture=None) -> IKControlResult:
        """Solve or project the original target; malformed proposals fall back.

        ``current`` is a real measured coordinate within its hard limits. It is
        never wrapped or clamped into a fabricated observation. Closed override
        bounds may exclude that current pose and may fix either joint exactly.
        An optional legal ``posture`` ranks equally accurate candidates only;
        it never replaces measured current in proposal motion/branch guards.
        """
        try:
            target, current, lo, hi, relative, radius = self._inputs(target_root, current, lower, upper)
            ranking_pose = current if posture is None else _pair(posture, "posture")
            if any(not l <= q <= h for q, l, h in zip(ranking_pose, self.hard_lower, self.hard_upper)):
                raise ContractError("posture_joint_limit", "posture preference exceeds a hard stop")
        except ContractError as exc:
            return IKControlResult("invalid_input", str(exc))

        proposal_status = "not_supplied"
        if proposal is not None:
            try:
                proposed = _pair(proposal, "proposal")
                if any(not l <= q <= h for q, l, h in zip(proposed, lo, hi)):
                    proposal_status = "joint_limit"
                elif max(abs(q - c) for q, c in zip(proposed, current)) > self.proposal_max_step_radians:
                    proposal_status = "branch_discontinuity"
                elif (self._branch(current) * self._branch(proposed) < 0
                      and min(abs(math.sin(q[1] + self.phi_b - self.phi_a))
                              for q in (current, proposed)) > 1e-3):
                    proposal_status = "branch_discontinuity"
                elif math.dist(self._point(proposed), target) + self._guard_allowance(target) > self.tolerance:
                    proposal_status = "residual"
                elif posture is None:
                    return self._result(proposed, target, lo, hi, "solved", "proposal", "accepted", 1,
                                        "reachable", "external proposal passed complete nominal guards")
                else:
                    # A fast proposal cannot bypass an explicit branch preference.
                    # Preserve its valid guard outcome as a separate fallback cause.
                    proposal_status = "posture_preference"
            except ContractError as exc:
                proposal_status = "invalid_shape" if exc.code == "invalid_shape" else "nonfinite"

        candidates: list[tuple[float, float]] = []

        def add(q1, q2):
            q = (q1, q2)
            if all(l <= v <= h for v, l, h in zip(q, lo, hi)) and q not in candidates:
                candidates.append(q)

        inner = abs(self.length_a - self.length_b)
        in_annulus = inner - self.roundoff <= radius <= self.reach + self.roundoff
        if in_annulus:
            scale = max(self.length_a, self.length_b, radius)
            a, b, r = self.length_a / scale, self.length_b / scale, radius / scale
            cosine = max(-1., min(1., (r * r - a * a - b * b) / (2 * a * b)))
            # Heron's product retains useful sine information near both tangencies.
            product = max(0., (a + b + r) * max(0., a + b - r)
                          * max(0., r + a - b) * max(0., r - a + b))
            sine = math.sqrt(product) / (2 * a * b)
            bend = math.atan2(sine, cosine)
            for elbow in (bend, -bend):
                q2 = elbow + self.phi_a - self.phi_b
                if radius == 0. and self.length_a == self.length_b:
                    shoulder = min(hi[0], max(lo[0], ranking_pose[0]))
                else:
                    shoulder = math.atan2(relative[1], relative[0]) - math.atan2(
                        b * math.sin(elbow), a + b * math.cos(elbow)) - self.phi_a
                for q1 in _equivalents(shoulder, lo[0], hi[0]):
                    for q2_legal in _equivalents(q2, lo[1], hi[1]):
                        add(q1, q2_legal)

        exact_count = len(candidates)
        exact = [(q, math.dist(self._point(q), target)) for q in candidates]
        accepted = [(q, error) for q, error in exact if error <= self.tolerance]
        if accepted:
            q, _ = min(accepted, key=lambda row: (math.dist(row[0], ranking_pose), row[0]))
            return self._result(q, target, lo, hi, "solved", "analytic", proposal_status,
                                exact_count, "reachable", "legal analytic branch nearest " +
                                ("measured configuration" if posture is None else "explicit posture preference"))

        # Each q1 edge is the circle centered at h + R(q1) a.
        for q1 in (lo[0], hi[0]):
            a = _rotate(self.a, q1)
            dx, dy = relative[0] - a[0], relative[1] - a[1]
            if dx == 0. and dy == 0.:
                # Target at the edge-circle center: every elbow ties exactly.
                add(q1, min(hi[1], max(lo[1], ranking_pose[1])))
            aligned = math.atan2(dy, dx) - q1 - self.phi_b
            for q2 in _arc_angles(aligned, lo[1], hi[1]):
                add(q1, q2)

        # Each q2 edge, and each singular interior q2, rotates one fixed vector.
        q2_levels = {lo[1], hi[1]}
        for elbow in (0., math.pi):
            q2_levels.update(_equivalents(elbow + self.phi_a - self.phi_b, lo[1], hi[1]))
        for q2 in sorted(q2_levels):
            b = _rotate(self.b, q2)
            vector = self.a[0] + b[0], self.a[1] + b[1]
            if radius == 0. or math.hypot(*vector) <= self.roundoff:
                # Centered target or folded continuum: retain the legal current
                # shoulder when every angle has the same endpoint distance.
                add(min(hi[0], max(lo[0], ranking_pose[0])), q2)
            aligned = math.atan2(relative[1], relative[0]) - math.atan2(vector[1], vector[0])
            for q1 in _arc_angles(aligned, lo[0], hi[0]):
                add(q1, q2)

        scored = [(q, math.dist(self._point(q), target)) for q in candidates]
        smallest = min(error for _, error in scored)
        # A floating-point tie keeps the nearest legal measured branch. This
        # tolerance is arithmetic roundoff, independent of acceptance tolerance.
        tied = [(q, error) for q, error in scored if error <= smallest + self.roundoff]
        q, error = min(tied, key=lambda row: (math.dist(row[0], ranking_pose), row[0]))
        solved = error <= self.tolerance
        reachability = ("reachable" if solved else "outside_annulus" if not in_annulus else "joint_limited")
        return self._result(q, target, lo, hi, "solved" if solved else "projected",
                            "analytic" if solved else "projection", proposal_status, len(candidates),
                            reachability, "bounded workspace candidate; original target residual retained")

    def _result(self, q, target, lower, upper, status, source, proposal_status, candidate_count,
                reachability, reason) -> IKControlResult:
        point = self._point(q)
        residual = math.dist(point, target)
        allowance = self._guard_allowance(target)
        if status == "solved" and residual + allowance > self.tolerance:
            # Keep the selected pose and measured residual. A rounded value at
            # the tolerance boundary is insufficient for a solved assertion.
            status, source = "projected", "projection"
            radius = math.dist(target, self.center)
            outside = (radius < abs(self.length_a - self.length_b) - self.roundoff
                       or radius > self.reach + self.roundoff)
            reachability = "outside_annulus" if outside else "unknown"
            reason += "; nominal tolerance boundary is numerically uncertified"
        return IKControlResult(
            status, reason, q, point, residual, residual / self.reach, source, proposal_status,
            source == "proposal", proposal_status not in ("not_supplied", "accepted"), self._branch(q),
            candidate_count, reachability,
            tuple(i for i, (v, lo, hi) in enumerate(zip(q, lower, upper))
                  if min(abs(v - lo), abs(v - hi)) <= 1e-12),
            roundoff_allowance_cells=allowance,
        )


def encode_features(chain: PlanarChain, target_root, current, *, lower=None, upper=None) -> GeometryEncoding:
    """Convenient one-shot versioned encoding; repeated users may cache a solver."""
    return GuardedTwoLink(chain).encode(target_root, current, lower=lower, upper=upper)
