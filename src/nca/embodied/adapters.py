"""Strict existing-contract bridges without physical execution authority.

IK uses existing nominal IKResult contracts. Wire previews use admitted ACT004
semantic mappings, never calibrated fixture force/torque or actual host IO.
© 2026 techrote. All rights reserved.
"""
from __future__ import annotations
from dataclasses import dataclass
import math
from typing import Any, Literal, Mapping

from nca.contracts import ContractError, Record, WireAction, digest
from nca.controllers.morphology.core import (
    MorphologyAdapter, MorphologyFrame, MorphologyGoal, MorphologyIdentity,
    SemanticAction, map_action,
)
from nca.ik.contracts import IKAuthority, IKObservation, IKResult, IKTarget, JointReference
from nca.ik.kinematics import chain_from_profile
from nca.ik.profiles import IKProfile, nominal_pose
from .contracts import ControlProposal
from .kinematics import GuardedTwoLink


class GuardedIKAdapter:
    """Nominal IKSolver over the accepted source-bound Runner contract.

    No physical joint-target admission follows. Independent contract FK checks
    original source, inner limits, exact delta and exclusive target lifetime.
    """
    id = "embodied-guarded-ik-v1"

    def __init__(self, *, profile: IKProfile | None = None):
        if profile is not None and not isinstance(profile, IKProfile):
            raise ContractError("unsupported_profile", "validated source-bound IKProfile required")
        self.profile = profile

    def solve(self, profile, target, observation, authority, *, proposal=None):
        return self.solve_with_diagnostics(profile, target, observation, authority, proposal=proposal)[0]

    def solve_with_diagnostics(self, profile, target, observation, authority, *, proposal=None):
        if not isinstance(target, IKTarget):
            raise ContractError("ik_target", "typed target required for an identified refusal")

        def refuse(status, reason):
            return IKResult(target.sha256, self.id, status, reason), None

        if not isinstance(profile, IKProfile):
            return refuse("unsupported_profile", "validated source-bound IKProfile required")
        if self.profile is not None and self.profile.sha256 != profile.sha256:
            return refuse("unsupported_profile", "solver profile identity changed")
        if not isinstance(observation, IKObservation) or not isinstance(authority, IKAuthority):
            return refuse("invalid_input", "issued observation and trusted authority required")
        try:
            target.validate_against(profile, observation, authority)
            coordinates = observation.configuration(profile)
            chain = chain_from_profile(profile)
            current = tuple(coordinates[j] for j in profile.solver_joint_ids)
            lower = tuple(j.target_lower for j in profile.effector_chain)
            upper = tuple(j.target_upper for j in profile.effector_chain)
            if target.output_kind == "joint_delta":
                lower = tuple(max(lo, q - profile.max_delta_radians) for lo, q in zip(lower, current))
                upper = tuple(min(hi, q + profile.max_delta_radians) for hi, q in zip(upper, current))
                if any(lo > hi for lo, hi in zip(lower, upper)):
                    return refuse("invalid_input", "no feasible position in exact bounded-delta envelope")
            solver = GuardedTwoLink(chain, tolerance_cells=target.tolerance_cells,
                                    tolerance_relative=target.tolerance_cells / max(1., chain.geometry_scale_cells))
            diagnostic = solver.solve(target.point_root, current, proposal=proposal, lower=lower, upper=upper,
                                      posture=target.posture_preference)
        except ContractError as exc:
            status = ("missing_required_measurement" if exc.code == "missing_required_measurement"
                      else "unsupported_profile" if exc.code == "unsupported_profile" else "invalid_input")
            return refuse(status, exc.code)
        if diagnostic.status == "invalid_input":
            return IKResult(target.sha256, self.id, "invalid_input", diagnostic.reason[:512]), diagnostic
        positions = diagnostic.configuration
        if target.output_kind == "joint_delta":
            emitted, resolved = [], []
            for desired, old, lo, hi in zip(positions, current, lower, upper):
                delta = min(profile.max_delta_radians, max(-profile.max_delta_radians, desired - old))
                for _ in range(8):
                    if lo <= old + delta <= hi:
                        break
                    delta = math.nextafter(delta, math.inf if old + delta < lo else -math.inf)
                if not (lo <= old + delta <= hi and abs(delta) <= profile.max_delta_radians):
                    return refuse("nonfinite_result", "no representable emitted delta inside admitted box")
                emitted.append(delta)
                resolved.append(old + delta)
            values, positions = tuple(emitted), tuple(resolved)
        else:
            values = positions
        pose = nominal_pose(profile, dict(zip(profile.solver_joint_ids, positions)))
        residual = math.dist(pose.point, target.point_root)
        reason = diagnostic.reason
        if residual <= target.tolerance_cells and diagnostic.status != "solved":
            # Frozen IKResult requires solved iff its own nominal FK meets
            # tolerance. Keep the bounded pose, and expose arithmetic confidence
            # separately without inventing nonfinite input or changing the wire.
            reason = "legacy nominal tolerance met; roundoff confidence not certified: " + reason
        result = IKResult(
            target.sha256, self.id, "solved" if residual <= target.tolerance_cells else "best_effort",
            reason[:512], JointReference(profile.solver_joint_ids, values, target.output_kind),
            pose.point, residual, pose.orientation_radians, used_fallback=diagnostic.fallback_used,
        )
        result.validate_against(profile, target, observation, authority)
        return result, diagnostic


@dataclass(frozen=True)
class PreparedWireAction(Record):
    """Source-bound preview; no accepted or consumed host receipt implied."""
    action: WireAction
    identity: MorphologyIdentity
    source_sha256: str
    goal_sha256: str
    expires_tick: int
    masked_requests: tuple[str, ...]
    host_execution_authorized: Literal[False] = False
    evidence_kind: Literal["software_contract_preview"] = "software_contract_preview"
    schema: Literal["embodied-wire-preview/v1"] = "embodied-wire-preview/v1"

    def validate(self):
        digest(self.source_sha256, "preview.source_sha256")
        digest(self.goal_sha256, "preview.goal_sha256")
        if not self.identity.tick < self.expires_tick <= self.identity.tick + 12:
            raise ContractError("embodied_lease", "preview needs an exclusive source-bound lease")


class HostContractPreview:
    """Original semantic mapping with single-use, lifetime-bound previews.

    Future physical work must supply runtime, mapping, admission and receipts.
    This class cannot execute a host or authenticate physical consumption.
    """
    def __init__(self, profile: Mapping[str, Any], *, expected_sha256: str):
        self.adapter = MorphologyAdapter(profile, expected_sha256=expected_sha256)
        self._pending: PreparedWireAction | None = None
        self._latest: MorphologyIdentity | None = None
        self._last_consumed_tick = -1
        self._closed = False

    def observe(self, view, goal: MorphologyGoal) -> MorphologyFrame:
        return self.adapter.frame(view, goal)

    def prepare(self, action: SemanticAction, view, goal: MorphologyGoal, *, current_tick: int,
                deadline_tick: int, source_generation: int = 1) -> PreparedWireAction:
        if self._closed:
            raise ContractError("embodied_cancelled", "cancelled preview cannot regain authority")
        if self._pending is not None:
            raise ContractError("embodied_pending", "previous preview must be consumed or cancelled")
        identity = self.adapter.identity(view, source_generation=source_generation)
        if type(current_tick) is not int or type(deadline_tick) is not int:
            raise ContractError("embodied_clock", "trusted integer tick and explicit deadline required")
        expires = min(identity.tick + 12, deadline_tick)
        if not identity.tick <= current_tick < expires:
            raise ContractError("embodied_expired", "original source or explicit deadline expired")
        if identity.tick <= self._last_consumed_tick:
            raise ContractError("embodied_replay", "source observation already consumed")
        if self._latest is not None and (
            identity.lifetime != self._latest.lifetime
            or identity.control_generation != self._latest.control_generation
            or identity.source_generation != self._latest.source_generation
            or identity.topology_sha256 != self._latest.topology_sha256
        ):
            self._closed = True
            raise ContractError("embodied_authority", "lifetime, topology or source ownership changed")
        wire, masked = map_action(self.adapter, action, view, goal)
        prepared = PreparedWireAction(wire, identity, self.adapter.source_sha256(view), goal.sha256,
                                      expires, masked)
        self._latest = identity
        self._pending = prepared
        return prepared

    def consume_preview(self, prepared, original_view, goal, *, current_tick: int) -> WireAction:
        pending = self._pending
        self._pending = None
        if pending is None or prepared is not pending or self._closed:
            raise ContractError("embodied_replay", "exact pending preview required once")
        self._last_consumed_tick = pending.identity.tick
        identity = self.adapter.identity(original_view, source_generation=pending.identity.source_generation)
        if (identity != pending.identity or self.adapter.source_sha256(original_view) != pending.source_sha256
                or not isinstance(goal, MorphologyGoal) or goal.sha256 != pending.goal_sha256):
            raise ContractError("embodied_source", "original view, topology, goal and generation must match")
        if type(current_tick) is not int or not identity.tick <= current_tick < pending.expires_tick:
            raise ContractError("embodied_expired", "preview cannot renew its original lease")
        return pending.action

    def cancel(self) -> None:
        self._pending = None
        self._closed = True

    @staticmethod
    def from_fixture(proposal: ControlProposal):
        raise ContractError("embodied_host_mapping_required",
                            "fixture force/torque controls have no admitted ACT004 calibration")
