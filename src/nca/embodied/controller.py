"""Opt-in authored feedback for the explicitly mathematical embodied fixture.

This module never integrates a body, assigns contact, writes a joint, or declares
task success.  Its inverse actuation model belongs to ``embodied-fixture/v1``;
ACT004 trim is not assumed to be a calibrated torque actuator.  Copied real-host
observations therefore require a separately admitted mapping, and are refused.
The fixed-nominal comparison has exactly the same state machine and authority.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from typing import Literal

from nca.contracts import ContractError, WireAction
from nca.controllers.morphology import SemanticAction

from .contracts import BodyMorphology, ControlGoal, ControlObservation, ControlProposal


ControllerMode = Literal["fixed_nominal", "morphology_conditioned"]

NOMINAL_MORPHOLOGY = BodyMorphology(
    id="nominal", mass=4.0, inertia=1100.0, leg_lengths=(10.0, 10.0),
    half_width=6.0, max_force=280.0, max_torque=10500.0,
    air_control=0.08, com_height=15.0, gravity=120.0,
)


def _clip(value: float, lower: float = -1.0, upper: float = 1.0) -> float:
    return min(upper, max(lower, value))


def _wrapped(angle: float) -> float:
    return math.atan2(math.sin(angle), math.cos(angle))


def _surface_at(samples: tuple[tuple[float, float], ...], x: float) -> float | None:
    """Interpolate only inside the copied local sensor span, never extrapolate."""
    if not samples:
        return None
    ordered = sorted(samples)
    if any(right[0] <= left[0] for left, right in zip(ordered, ordered[1:])):
        raise ContractError("embodied_terrain", "terrain samples must have distinct x coordinates")
    if x < ordered[0][0] or x > ordered[-1][0]:
        return None
    for left, right in zip(ordered, ordered[1:]):
        if left[0] <= x <= right[0]:
            fraction = (x - left[0]) / (right[0] - left[0])
            return left[1] + fraction * (right[1] - left[1])
    return ordered[0][1] if x == ordered[0][0] else ordered[-1][1]


@dataclass(frozen=True)
class ControllerTuning:
    """Authored dimensionless frequencies; no learned or fitted parameters."""

    translation_frequency: float = 1.35
    attitude_frequency: float = 3.5
    damping_ratio: float = 0.95
    maximum_speed_leg_fraction: float = 1.15
    support_dwell_ticks: int = 6
    recovery_enter_angle: float = 0.80
    recovery_exit_angle: float = 0.24
    recovery_enter_angular_speed: float = 3.0
    recovery_exit_angular_speed: float = 0.60
    recovery_quiet_ticks: int = 18
    sampled_arrival_ticks: int = 18
    anticipation_ticks: int = 6
    maximum_hop_requests: int = 2
    hop_separation_ticks: int = 120
    obstacle_step_fraction: float = 0.12
    jump_apex_fraction: float = 0.55
    minimum_terrain_preview_fraction: float = 0.45
    forward_foot_fraction: float = 0.28
    capture_velocity_fraction: float = 0.25
    linear_drag_per_second: float = 0.45
    decision_ticks: int = 6
    base_hz: int = 60


class MorphologyController:
    """Small contact/posture/obstacle hierarchy with source-anchored requests.

    ``fixed_nominal`` intentionally uses nominal mechanical parameters in the
    feedback equations.  It receives the same observation and is subject to the
    same current body's authored force, torque, impulse and lease limits.
    ``morphology_conditioned`` substitutes the current descriptor.  Both are
    nonlearned controls.  No classification here is an evaluator outcome.
    """

    def __init__(self, morphology: BodyMorphology, *,
                 mode: ControllerMode = "morphology_conditioned",
                 nominal_morphology: BodyMorphology = NOMINAL_MORPHOLOGY) -> None:
        if not isinstance(morphology, BodyMorphology) or not isinstance(nominal_morphology, BodyMorphology):
            raise ContractError("embodied_morphology", "typed current and nominal descriptors required")
        if mode not in ("fixed_nominal", "morphology_conditioned"):
            raise ContractError("embodied_controller", "unknown authored comparison mode")
        self.morphology = morphology
        self.mode = mode
        self.nominal_morphology = nominal_morphology
        self.tuning = ControllerTuning()
        self.reset()

    def reset(self) -> None:
        """Explicit new local episode; does not reset or otherwise edit a plant."""
        self._lifetime: str | None = None
        self._generation: int | None = None
        self._last_tick: int | None = None
        self._last_current_tick: int | None = None
        self._goal: ControlGoal | None = None
        self._retired_goals: set[str] = set()
        self._cancelled = False
        self._cancel_reason = ""
        self._support_since: int | None = None
        self._recovering = False
        self._recovery_quiet_since: int | None = None
        self._arrival_since: int | None = None
        self._anticipation_since: int | None = None
        self._hop_requests = 0
        self._last_hop_tick: int | None = None
        self._last_support: bool | None = None
        self._diagnostic: dict[str, object] = {"phase": "idle", "mode": self.mode}

    def cancel(self, reason: str = "caller_cancelled") -> None:
        """Retire local intent.  The caller must separately revoke its owner."""
        if not isinstance(reason, str) or not 0 < len(reason) <= 256:
            raise ContractError("embodied_cancel", "a bounded cancellation reason is required")
        if self._goal is not None:
            self._retired_goals.add(self._goal.id)
        self._cancelled = True
        self._cancel_reason = reason
        self._support_since = None
        self._recovery_quiet_since = None
        self._arrival_since = None
        self._anticipation_since = None

    def specification(self) -> dict[str, object]:
        return {
            "schema": "embodied-controller/v1",
            "mode": self.mode,
            "evidence_kind": "mathematical_fixture",
            "tuning": asdict(self.tuning),
            "nominal_morphology": self.nominal_morphology.to_dict(),
            "action_mapping": "embodied-fixture-force-torque-impulse/v1",
            "learned_parameters": 0,
            "host_mapping_admitted": False,
        }

    def diagnostic_state(self) -> dict[str, object]:
        """Return a copy; mutable diagnostics cannot modify controller memory."""
        return dict(self._diagnostic)

    def _refuse(self, observation: ControlObservation, reason: str,
                *, retire: bool = True) -> ControlProposal:
        if retire:
            self.cancel(reason)
        self._diagnostic = {
            "phase": "refused", "mode": self.mode, "reason": reason,
            "hop_requests": self._hop_requests, "arrival_advisory": False,
        }
        return ControlProposal(
            WireAction(effort=0.0), "refused", observation.tick, observation.tick,
            observation.lifetime, observation.control_generation,
            reason=reason, cancel_owner=True,
            morphology_sha256=observation.morphology_sha256,
        )

    def _begin_goal(self, goal: ControlGoal) -> None:
        if self._goal is not None:
            self._retired_goals.add(self._goal.id)
        self._goal = goal
        self._support_since = None
        self._recovering = False
        self._recovery_quiet_since = None
        self._arrival_since = None
        self._anticipation_since = None
        self._hop_requests = 0
        self._last_hop_tick = None
        self._last_support = None

    def step(self, observation: ControlObservation, goal: ControlGoal, *,
             current_tick: int | None = None) -> ControlProposal:
        if not isinstance(observation, ControlObservation) or not isinstance(goal, ControlGoal):
            raise ContractError("embodied_controller", "typed observation and goal required")
        now = observation.tick if current_tick is None else current_tick
        if type(now) is not int:
            raise ContractError("embodied_clock", "current_tick must be an integer")
        if observation.evidence_kind != "mathematical_fixture":
            return self._refuse(observation, "real_host_mapping_requires_separate_admission")
        if observation.morphology_sha256 != self.morphology.sha256:
            return self._refuse(observation, "morphology_descriptor_mismatch")
        if self._cancelled:
            return self._refuse(observation, self._cancel_reason or "cancelled", retire=False)
        if not observation.valid or not observation.controllable:
            return self._refuse(observation, "invalid_or_unowned_observation")
        if not observation.tick <= now < observation.tick + 12:
            return self._refuse(observation, "observation_expired_or_future")
        if self._last_current_tick is not None and now < self._last_current_tick:
            return self._refuse(observation, "owner_clock_reversed")
        if now >= goal.deadline_tick:
            return self._refuse(observation, "goal_deadline")
        if self._lifetime is None:
            self._lifetime = observation.lifetime
            self._generation = observation.control_generation
        elif (observation.lifetime, observation.control_generation) != (self._lifetime, self._generation):
            return self._refuse(observation, "owner_or_lifetime_changed")
        if self._last_tick is not None and observation.tick - self._last_tick != self.tuning.decision_ticks:
            return self._refuse(observation, "nonconsecutive_observation")
        if goal.id in self._retired_goals:
            return self._refuse(observation, "retired_goal")
        if self._goal is not None and self._goal.id == goal.id and self._goal != goal:
            return self._refuse(observation, "goal_payload_changed")
        if self._goal is None or self._goal.id != goal.id:
            if len(self._retired_goals) >= 1024:
                return self._refuse(observation, "invocation_capacity")
            self._begin_goal(goal)
        self._last_tick = observation.tick
        self._last_current_tick = now

        support = True if True in observation.contacts else (
            False if all(value is False for value in observation.contacts) else None)
        if support is True:
            if self._support_since is None:
                self._support_since = observation.tick
        else:
            self._support_since = None
            self._anticipation_since = None
        if support is None:
            self._arrival_since = None
            self._recovery_quiet_since = None
            self._last_support = None
            self._diagnostic = {
                "phase": "contact_unknown", "mode": self.mode,
                "reason": "missing_contact_measurement", "hop_requests": self._hop_requests,
                "arrival_advisory": False,
            }
            return ControlProposal(
                WireAction(effort=0.0), "contact_unknown", observation.tick,
                min(observation.tick + 12, goal.deadline_tick), observation.lifetime,
                observation.control_generation, reason="missing_contact_measurement",
                morphology_sha256=self.morphology.sha256,
            )

        mechanics = self.morphology if self.mode == "morphology_conditioned" else self.nominal_morphology
        length_scale = sum(mechanics.leg_lengths)
        x, y = observation.position
        vx, vy = observation.velocity
        angle, omega = _wrapped(observation.angle), observation.angular_velocity
        dx, dy = goal.target[0] - x, goal.target[1] - y
        heading = 1.0 if dx >= 0.0 else -1.0
        distance = math.hypot(dx, dy)
        speed = math.hypot(vx, vy)

        if (abs(angle) >= self.tuning.recovery_enter_angle or
                abs(omega) >= self.tuning.recovery_enter_angular_speed):
            self._recovering = True
            self._recovery_quiet_since = None
        if self._recovering:
            quiet = (abs(angle) <= self.tuning.recovery_exit_angle and
                     abs(omega) <= self.tuning.recovery_exit_angular_speed)
            if quiet:
                if self._recovery_quiet_since is None:
                    self._recovery_quiet_since = observation.tick
                if observation.tick - self._recovery_quiet_since >= self.tuning.recovery_quiet_ticks:
                    self._recovering = False
                    self._recovery_quiet_since = None
            else:
                self._recovery_quiet_since = None

        # Dimensional feedback: mass/inertia convert desired acceleration to
        # bounded requests.  Both modes divide by the same CURRENT actuator cap.
        w = self.tuning.translation_frequency
        desired_speed = _clip(w * dx,
                              -self.tuning.maximum_speed_leg_fraction * length_scale,
                              self.tuning.maximum_speed_leg_fraction * length_scale)
        desired_ax = 2.0 * self.tuning.damping_ratio * w * (desired_speed - vx)
        try:
            local_half_span = max(0.25, min(mechanics.half_width, 0.1 * length_scale))
            low_y = _surface_at(observation.terrain_ahead, x - local_half_span)
            high_y = _surface_at(observation.terrain_ahead, x + local_half_span)
            surface_here = _surface_at(observation.terrain_ahead, x)
            slope = (high_y - low_y) / (2.0 * local_half_span) if low_y is not None and high_y is not None else None
        except ContractError:
            return self._refuse(observation, "invalid_local_terrain_samples")
        slope_acceleration = 0.0 if slope is None or not support else mechanics.gravity * slope / (1.0 + slope * slope)
        force = mechanics.mass * (desired_ax - slope_acceleration +
                                  self.tuning.linear_drag_per_second * vx)
        # Airborne horizontal intent is still bounded by the plant's declared
        # air-control fraction.  No division by that small authority inflates it.
        requested_drive = force / self.morphology.max_force
        wa = self.tuning.attitude_frequency
        desired_alpha = -wa * wa * angle - 2.0 * self.tuning.damping_ratio * wa * omega
        gravity_torque = mechanics.mass * mechanics.gravity * mechanics.com_height * math.sin(angle) if support else 0.0
        torque = mechanics.inertia * desired_alpha - gravity_torque
        requested_trim = torque / self.morphology.max_torque
        drive, trim = _clip(requested_drive), _clip(requested_trim)

        phase, reason, pulse = ("traverse", "position_velocity_feedback", False)
        if not support:
            phase, reason = "airborne", "measured_contact_loss"
        if self._recovering:
            drive = 0.0
            self._anticipation_since = None
            phase, reason = "posture_recovery", "attitude_hysteresis"
        elif support:
            preview = max(mechanics.half_width + 0.2 * length_scale,
                          self.tuning.minimum_terrain_preview_fraction * length_scale)
            surface_preview = _surface_at(observation.terrain_ahead, x + heading * preview)
            rise = None if surface_here is None or surface_preview is None else surface_here - surface_preview
            steep = rise is not None and rise > self.tuning.obstacle_step_fraction * length_scale
            if steep:
                if rise > self.tuning.jump_apex_fraction * length_scale:
                    drive = 0.0
                    self._anticipation_since = None
                    phase, reason = "infeasible_obstacle", "preview_exceeds_declared_jump_height"
                elif (self._hop_requests >= self.tuning.maximum_hop_requests or
                      (self._last_hop_tick is not None and observation.tick - self._last_hop_tick < self.tuning.hop_separation_ticks)):
                    phase, reason = "obstacle_wait", "bounded_hop_request_budget"
                    drive = 0.0
                elif self._support_since is not None and observation.tick - self._support_since >= self.tuning.support_dwell_ticks:
                    if self._anticipation_since is None:
                        self._anticipation_since = observation.tick
                    drive = 0.0
                    phase, reason = "anticipation", "fresh_supported_obstacle"
                    if observation.tick - self._anticipation_since >= self.tuning.anticipation_ticks:
                        pulse = True
                        self._hop_requests += 1
                        self._last_hop_tick = observation.tick
                        self._anticipation_since = None
                        phase, reason = "hop_request", "bounded_supported_impulse_request"
            else:
                self._anticipation_since = None

        local_quiet = (support and distance <= goal.tolerance and speed <= 0.12 * sum(self.morphology.leg_lengths)
                       and abs(angle) <= 0.20 and abs(omega) <= 0.40 and not self._recovering)
        if local_quiet:
            if self._arrival_since is None:
                self._arrival_since = observation.tick
            phase, reason = "settle_hold", "sampled_arrival_is_advisory"
        else:
            self._arrival_since = None
        advisory = self._arrival_since is not None and observation.tick - self._arrival_since >= self.tuning.sampled_arrival_ticks

        # A geometry proposal only.  It cannot move a foot, grant contact, or
        # excuse an infeasible joint configuration.  The separate IK witness
        # sees the unprojected target and records feasibility/fallback honestly.
        foot_x = x + heading * mechanics.half_width + (
            self.tuning.capture_velocity_fraction * vx / math.sqrt(mechanics.gravity / mechanics.com_height))
        foot_x += _clip(dx, -self.tuning.forward_foot_fraction * length_scale,
                        self.tuning.forward_foot_fraction * length_scale) if support else 0.0
        foot_y = _surface_at(observation.terrain_ahead, foot_x)
        foot_target = None
        if foot_y is not None:
            c, s = math.cos(observation.angle), math.sin(observation.angle)
            fx, fy = foot_x - x, foot_y - y
            foot_target = (c * fx + s * fy, -s * fx + c * fy)

        semantic = SemanticAction(drive_x=drive, trim=trim, effort=1.0, impulse=pulse)
        # This particular mapping is FIXTURE ONLY.  Existing host mappings and
        # policy registries are unchanged; production callers cannot select it
        # through an old ACT004 policy identifier.
        action = WireAction(move=(semantic.drive_x, 0.0), trim=semantic.trim,
                            effort=semantic.effort, primary=semantic.impulse,
                            aim=(heading / math.sqrt(2.0), -1.0 / math.sqrt(2.0)))
        self._last_support = support
        self._diagnostic = {
            "phase": phase, "reason": reason, "mode": self.mode,
            "support_measured": support, "hop_requests": self._hop_requests,
            "recovery_active": self._recovering, "arrival_advisory": advisory,
            "distance_cells": distance, "speed_cells_per_second": speed,
            "conditioning_mass": mechanics.mass, "conditioning_inertia": mechanics.inertia,
            "conditioning_com_height": mechanics.com_height,
            "conditioning_leg_scale": length_scale,
            "requested_force": force, "requested_torque": torque,
            "drive_saturated": abs(requested_drive) > 1.0,
            "trim_saturated": abs(requested_trim) > 1.0,
            "terrain_slope": slope,
            "foot_target_available": foot_target is not None,
        }
        return ControlProposal(
            action, phase, observation.tick, min(observation.tick + 12, goal.deadline_tick),
            observation.lifetime, observation.control_generation,
            foot_target_root=foot_target, reason=reason, arrival_advisory=advisory,
            morphology_sha256=self.morphology.sha256,
        )
