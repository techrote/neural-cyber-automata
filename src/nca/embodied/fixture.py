"""Deterministic reduced-order DEVELOPMENT fixture, explicitly not Cybersand.

The fixture owns its body state, contact springs, friction, bounded gyro torque,
vertical impulse primitive and perturbations.  It is a planar point-body and
attitude model with two geometric contact witnesses, not an articulated Rapier
simulation.  A controller's foot target is logged but never teleports a foot.
The separate IK witness qualifies that geometry proposal.  No result here is a
physical-host, learned-skill, withheld-generalization or official-final result.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
import math
import random
import time
from typing import Any

from nca.contracts import ContractError, Record, WireAction, identifier, sha256_json

from .contracts import BodyMorphology, ControlGoal, ControlObservation, ControlProposal
from .controller import MorphologyController


def _clip(value: float, lower: float, upper: float) -> float:
    return min(upper, max(lower, value))


@dataclass(frozen=True)
class FixtureProtocol(Record):
    base_hz: int
    decision_ticks: int
    action_lease_ticks: int
    duration_ticks: int
    stance_clearance_fraction: float
    maximum_ground_step_fraction: float
    jump_apex_fraction: float
    jump_cooldown_ticks: int
    linear_drag_per_second: float
    angular_drag_per_second: float
    friction_coefficient: float
    failure_angle_radians: float
    terrain_sensor_span_leg_lengths: float
    terrain_sensor_samples: int

    def validate(self) -> None:
        if (self.base_hz, self.decision_ticks, self.action_lease_ticks) != (60, 6, 12):
            raise ContractError("embodied_fixture_cadence", "v1 declares exactly 60 Hz / 6 / 12 ticks")
        if not 1 <= self.duration_ticks <= 3600 or self.duration_ticks % 6:
            raise ContractError("embodied_fixture_budget", "a finite complete decision horizon is required")
        if not 0.1 <= self.stance_clearance_fraction <= 0.95:
            raise ContractError("embodied_fixture_geometry", "stance clearance outside the reduced model")
        if not 0 <= self.maximum_ground_step_fraction <= 0.5 or not 0 < self.jump_apex_fraction <= 2:
            raise ContractError("embodied_fixture_geometry", "invalid step/impulse envelope")
        if not 1 <= self.jump_cooldown_ticks <= 600:
            raise ContractError("embodied_fixture_budget", "invalid impulse cooldown")
        if not 0 <= self.linear_drag_per_second <= 10 or not 0 <= self.angular_drag_per_second <= 10:
            raise ContractError("embodied_fixture_dynamics", "invalid passive drag")
        if not 0 <= self.friction_coefficient <= 2 or not 0.5 <= self.failure_angle_radians <= math.pi:
            raise ContractError("embodied_fixture_dynamics", "invalid contact/fall envelope")
        if not 0 < self.terrain_sensor_span_leg_lengths <= 4:
            raise ContractError("embodied_fixture_sensors", "local sensor span exceeds v1")
        if not 3 <= self.terrain_sensor_samples <= 31 or self.terrain_sensor_samples % 2 != 1:
            raise ContractError("embodied_fixture_sensors", "odd bounded local ray count required")


@dataclass(frozen=True)
class FixtureTerrain(Record):
    slope: float
    step_at_leg_fraction: float | None
    step_height_leg_fraction: float
    ramp_width_leg_fraction: float

    def validate(self) -> None:
        if abs(self.slope) > 1 or not 0 <= self.step_height_leg_fraction <= 2:
            raise ContractError("embodied_fixture_terrain", "terrain exceeds v1 envelope")
        if self.step_at_leg_fraction is not None and abs(self.step_at_leg_fraction) > 10:
            raise ContractError("embodied_fixture_terrain", "step location exceeds v1 envelope")
        if not 0.01 <= self.ramp_width_leg_fraction <= 2:
            raise ContractError("embodied_fixture_terrain", "positive bounded ramp width required")

    def height(self, x: float, length: float) -> float:
        base = self.slope * x
        if self.step_at_leg_fraction is None:
            return base
        start = self.step_at_leg_fraction * length
        width = self.ramp_width_leg_fraction * length
        fraction = _clip((x - start) / width, 0.0, 1.0)
        return base - fraction * self.step_height_leg_fraction * length

    def gradient(self, x: float, length: float) -> float:
        if self.step_at_leg_fraction is not None:
            start = self.step_at_leg_fraction * length
            end = start + self.ramp_width_leg_fraction * length
            if start < x < end:
                return self.slope - self.step_height_leg_fraction / self.ramp_width_leg_fraction
        return self.slope


@dataclass(frozen=True)
class FixturePerturbation(Record):
    tick: int
    delta_vx: float
    delta_omega: float

    def validate(self) -> None:
        if not 0 <= self.tick < 3600 or abs(self.delta_vx) > 100 or abs(self.delta_omega) > 10:
            raise ContractError("embodied_fixture_perturbation", "bounded fixture-owned impulse required")


@dataclass(frozen=True)
class FixtureScenario(Record):
    id: str
    terrain: FixtureTerrain
    target_x_leg_fraction: float
    initial_angle_radians: float
    initial_angular_velocity: float
    perturbations: tuple[FixturePerturbation, ...]
    support_disabled_intervals: tuple[tuple[int, int], ...]
    diagnostic_intent: str = ""

    def validate(self) -> None:
        identifier(self.id, "scenario.id")
        if abs(self.target_x_leg_fraction) > 10 or abs(self.initial_angle_radians) > 1.5:
            raise ContractError("embodied_fixture_scenario", "initial state or target exceeds declaration")
        if abs(self.initial_angular_velocity) > 5 or len(self.perturbations) > 32:
            raise ContractError("embodied_fixture_scenario", "perturbation/state budget exceeds declaration")
        ticks = [event.tick for event in self.perturbations]
        if ticks != sorted(set(ticks)):
            raise ContractError("embodied_fixture_scenario", "perturbations need unique ordered ticks")
        if len(self.support_disabled_intervals) > 16:
            raise ContractError("embodied_fixture_scenario", "too many support changes")
        previous_end = -1
        for start, end in self.support_disabled_intervals:
            if not previous_end <= start < end <= 3600:
                raise ContractError("embodied_fixture_scenario", "support-loss intervals must be bounded and disjoint")
            previous_end = end


class ReducedOrderFixture:
    """One deterministic owner with source and cancellation fences.

    Per base tick, the equations are semi-implicit Euler.  Horizontal force is
    bounded drive, a declared slope component and passive drag.  Vertical force
    is gravity minus two bounded unilateral compliant supports.  Supported
    attitude receives m*g*h*sin(theta), bounded trim torque and passive angular
    drag.  Airborne attitude omits the support-pivot gravity term.  These are
    explicit mathematical assumptions, not identified Cybersand mechanics.
    """

    CONTACT_POSITION_GAIN = 180.0
    CONTACT_VELOCITY_GAIN = 24.0
    MAXIMUM_NORMAL_GRAVITY_MULTIPLIER_PER_FOOT = 4.0

    def __init__(self, morphology: BodyMorphology, scenario: FixtureScenario,
                 protocol: FixtureProtocol, *, seed: int,
                 initial_angle_jitter_radians: float = 0.04,
                 initial_velocity_jitter_cells_per_second: float = 0.25,
                 impulse_multiplier_range: tuple[float, float] = (0.9, 1.1)) -> None:
        if not isinstance(morphology, BodyMorphology) or not isinstance(scenario, FixtureScenario) or not isinstance(protocol, FixtureProtocol):
            raise ContractError("embodied_fixture", "typed descriptor/scenario/protocol required")
        if type(seed) is not int or not 0 <= seed <= 2**32 - 1:
            raise ContractError("embodied_fixture_seed", "bounded integer seed required")
        for value in (initial_angle_jitter_radians, initial_velocity_jitter_cells_per_second, *impulse_multiplier_range):
            if type(value) not in (float, int) or not math.isfinite(value):
                raise ContractError("embodied_fixture_seed", "finite numeric perturbation ranges required")
        if (not 0 <= initial_angle_jitter_radians <= 0.25 or
                not 0 <= initial_velocity_jitter_cells_per_second <= 10 or
                not 0 <= impulse_multiplier_range[0] <= impulse_multiplier_range[1] <= 2):
            raise ContractError("embodied_fixture_seed", "perturbation range exceeds fixture envelope")
        if any(event.tick >= protocol.duration_ticks for event in scenario.perturbations):
            raise ContractError("embodied_fixture_budget", "perturbation outside the declared horizon")
        if any(end > protocol.duration_ticks for _, end in scenario.support_disabled_intervals):
            raise ContractError("embodied_fixture_budget", "support interval outside the declared horizon")
        self.morphology, self.scenario, self.protocol = morphology, scenario, protocol
        self.seed = seed
        self.morphology_sha256 = morphology.sha256
        self.length = sum(morphology.leg_lengths)
        self.clearance = protocol.stance_clearance_fraction * self.length
        self.lifetime = f"fixture-{morphology.id}-{scenario.id}-{seed}"
        self.control_generation = 0
        self.tick = 0
        self.cancelled = False
        self.failure_reason: str | None = None
        self._views: dict[int, ControlObservation] = {}
        self._primary_held = False
        self._jump_cooldown_until = 0
        self._last_receipt: dict[str, Any] = {}
        rng = random.Random(seed)
        heading = 1.0 if scenario.target_x_leg_fraction >= 0 else -1.0
        self.x = 0.0
        self.y = scenario.terrain.height(self.x, self.length) - self.clearance
        self.vx = heading * rng.uniform(-initial_velocity_jitter_cells_per_second, initial_velocity_jitter_cells_per_second)
        self.vy = 0.0
        self.angle = scenario.initial_angle_radians + heading * rng.uniform(-initial_angle_jitter_radians, initial_angle_jitter_radians)
        self.omega = scenario.initial_angular_velocity
        self._perturbations = {
            event.tick: (event, rng.uniform(*impulse_multiplier_range))
            for event in scenario.perturbations
        }

    def specification(self) -> dict[str, Any]:
        return {
            "schema": "embodied-fixture/v1", "evidence_kind": "mathematical_fixture",
            "integrator": "semi_implicit_euler",
            "protocol": self.protocol.to_dict(),
            "contact_position_gain_per_second_squared": self.CONTACT_POSITION_GAIN,
            "contact_velocity_gain_per_second": self.CONTACT_VELOCITY_GAIN,
            "normal_force_cap_per_foot_in_body_weights": self.MAXIMUM_NORMAL_GRAVITY_MULTIPLIER_PER_FOOT,
            "supported_attitude_model": "inverted_pendulum_m_g_com_height_sin_angle",
            "airborne_attitude_model": "bounded_gyro_plus_passive_drag",
            "foot_targets_actuated": False,
            "articulated_joint_dynamics": False,
            "real_host": False,
            "terrain_height": "slope*x-step_height*clamp((x-step_start)/ramp_width,0,1)",
        }

    def _support_enabled(self) -> bool:
        return not any(start <= self.tick < end for start, end in self.scenario.support_disabled_intervals)

    def _feet(self) -> tuple[tuple[float, float], tuple[float, float]]:
        c, s = math.cos(self.angle), math.sin(self.angle)
        return tuple((self.x + c * side * self.morphology.half_width - s * self.clearance,
                      self.y + s * side * self.morphology.half_width + c * self.clearance)
                     for side in (-1.0, 1.0))

    def _wall_occludes_support(self, foot_x: float, foot_y: float) -> bool:
        terrain = self.scenario.terrain
        if terrain.step_at_leg_fraction is None or terrain.step_height_leg_fraction <= self.protocol.maximum_ground_step_fraction:
            return False
        start = terrain.step_at_leg_fraction * self.length
        end = start + terrain.ramp_width_leg_fraction * self.length
        return self.x < end and foot_x > start and foot_y > terrain.height(end, self.length) + 0.05

    def _contacts(self) -> tuple[tuple[bool, bool], tuple[float, float], tuple[tuple[float, float], tuple[float, float]]]:
        feet = self._feet()
        forces, contacts, witnesses = [], [], []
        enabled = self._support_enabled()
        body = self.morphology
        for fx, fy in feet:
            surface = self.scenario.terrain.height(fx, self.length)
            penetration = fy - surface
            slope = self.scenario.terrain.gradient(fx, self.length)
            foot_vx = self.vx - self.omega * (fy - self.y)
            foot_vy = self.vy + self.omega * (fx - self.x)
            normal = 0.0
            if enabled and penetration >= -1e-10 and not self._wall_occludes_support(fx, fy):
                normal = 0.5 * body.mass * (
                    body.gravity + self.CONTACT_POSITION_GAIN * penetration +
                    self.CONTACT_VELOCITY_GAIN * (foot_vy - slope * foot_vx))
                normal = _clip(normal, 0.0, self.MAXIMUM_NORMAL_GRAVITY_MULTIPLIER_PER_FOOT * body.mass * body.gravity)
            active = normal > 0.0
            forces.append(normal)
            contacts.append(active)
            witnesses.append((fx, surface if active else fy))
        return tuple(contacts), tuple(forces), tuple(witnesses)

    def observe(self) -> ControlObservation:
        contacts, _, feet = self._contacts()
        span = self.protocol.terrain_sensor_span_leg_lengths * self.length
        count = self.protocol.terrain_sensor_samples
        terrain = tuple((self.x - span + 2 * span * i / (count - 1),
                         self.scenario.terrain.height(self.x - span + 2 * span * i / (count - 1), self.length))
                        for i in range(count))
        observation = ControlObservation(
            self.tick, self.lifetime, self.control_generation, (self.x, self.y),
            (self.vx, self.vy), self.angle, self.omega, contacts, feet,
            terrain_ahead=terrain, valid=self.failure_reason is None,
            controllable=not self.cancelled and self.tick < self.protocol.duration_ticks,
            evidence_kind="mathematical_fixture", morphology_sha256=self.morphology_sha256,
        )
        self._views = {tick: item for tick, item in self._views.items() if self.tick - tick < 12}
        self._views[self.tick] = observation
        return observation

    def cancel(self) -> None:
        """Revoke future requests.  Velocity, pose and loaded contact remain."""
        if not self.cancelled:
            self.control_generation += 1
        self.cancelled = True
        self._views.clear()
        self._primary_held = False

    def snapshot(self) -> dict[str, Any]:
        contacts, _, feet = self._contacts()
        return {
            "tick": self.tick, "position": [self.x, self.y],
            "velocity": [self.vx, self.vy], "angle": self.angle,
            "angular_velocity": self.omega, "contacts": list(contacts),
            "foot_positions": [list(point) for point in feet],
            "applied_force": [0.0, 0.0], "passive_force": [0.0, 0.0],
            "applied_torque": 0.0, "passive_torque": 0.0,
            "requested_action": None, "admitted_action": None,
            "phase": "initial", "impulse_applied": False,
            "applied_impulse": [0.0, 0.0], "constraint_flags": [],
            "perturbations": [], "control_generation": self.control_generation,
        }

    def step(self, proposal: ControlProposal, observation: ControlObservation) -> dict[str, Any]:
        if not isinstance(proposal, ControlProposal) or not isinstance(observation, ControlObservation):
            raise ContractError("embodied_fixture_action", "typed proposal and original issued observation required")
        if self.cancelled or self.failure_reason is not None or self.tick >= self.protocol.duration_ticks:
            raise ContractError("embodied_fixture_terminal", "terminal owner cannot consume another action")
        if (observation.evidence_kind != "mathematical_fixture" or
                observation.lifetime != self.lifetime or observation.control_generation != self.control_generation or
                observation.morphology_sha256 != self.morphology_sha256 or
                self._views.get(observation.tick) != observation):
            raise ContractError("embodied_fixture_source", "source is not this owner's original issued view")
        proposal.validate_source(observation, current_tick=self.tick)
        action = proposal.action
        if (action.move[1] != 0.0 or action.aim != (0.0, 0.0) or action.reel != 0.0 or action.secondary or action.auxiliary or
                action.tool or action.release_usable or action.attach_usable):
            raise ContractError("embodied_fixture_capability", "v1 maps drive_x, trim and primary only")
        flags, events = [], []
        perturbation = self._perturbations.get(self.tick)
        if perturbation is not None:
            event, multiplier = perturbation
            dvx, domega = event.delta_vx * multiplier, event.delta_omega * multiplier
            self.vx += dvx
            self.omega += domega
            events.append({"tick": self.tick, "kind": "fixture_owned_impulse",
                           "delta_vx": dvx, "delta_omega": domega,
                           "linear_impulse_x": self.morphology.mass * dvx,
                           "angular_impulse": self.morphology.inertia * domega})
        for start, end in self.scenario.support_disabled_intervals:
            if self.tick in (start, end):
                events.append({"tick": self.tick, "kind": "fixture_support_disabled" if self.tick == start else "fixture_support_restored"})
        contacts, normals, _ = self._contacts()
        supported = any(contacts)
        body, dt = self.morphology, 1.0 / self.protocol.base_hz
        requested_fx = action.move[0] * action.effort * body.max_force
        if supported:
            friction_bound = self.protocol.friction_coefficient * sum(normals)
            force_x = _clip(requested_fx, -friction_bound, friction_bound)
            if abs(force_x - requested_fx) > 1e-12:
                flags.append("contact_friction_limited")
        else:
            force_x = requested_fx * body.air_control
            if requested_fx != 0.0:
                flags.append("air_control_limited")
        applied_torque = action.trim * action.effort * body.max_torque
        gradient = self.scenario.terrain.gradient(self.x, self.length)
        slope_force = body.mass * body.gravity * gradient / (1 + gradient * gradient) if supported else 0.0
        passive_fx = slope_force - self.protocol.linear_drag_per_second * body.mass * self.vx
        passive_fy = body.mass * body.gravity - sum(normals)
        passive_torque = (-self.protocol.angular_drag_per_second * body.inertia * self.omega +
                          (body.mass * body.gravity * body.com_height * math.sin(self.angle) if supported else 0.0))
        impulse_y = 0.0
        rising_primary = action.primary and not self._primary_held
        if rising_primary:
            if supported and self.tick >= self._jump_cooldown_until and action.effort > 0:
                jump_speed = math.sqrt(2 * body.gravity * self.protocol.jump_apex_fraction * self.length) * action.effort
                self.vy -= jump_speed
                impulse_y = -body.mass * jump_speed
                self._jump_cooldown_until = self.tick + self.protocol.jump_cooldown_ticks
                # The impulse unloads the already sampled support for this tick.
                passive_fy = body.mass * body.gravity
            else:
                flags.append("impulse_refused_no_contact_or_cooldown")
        self._primary_held = action.primary
        self.vx += (force_x + passive_fx) / body.mass * dt
        self.vy += passive_fy / body.mass * dt
        self.omega += (applied_torque + passive_torque) / body.inertia * dt
        new_x = self.x + self.vx * dt
        terrain = self.scenario.terrain
        if terrain.step_at_leg_fraction is not None and terrain.step_height_leg_fraction > self.protocol.maximum_ground_step_fraction:
            start = terrain.step_at_leg_fraction * self.length
            end = start + terrain.ramp_width_leg_fraction * self.length
            bottom = self.y + self.clearance * math.cos(self.angle) + abs(body.half_width * math.sin(self.angle))
            if self.vx > 0 and self.x < end and new_x > start and bottom > terrain.height(end, self.length) + 0.05:
                new_x = min(self.x, start)
                self.vx = 0.0
                flags.append("obstacle_nonpenetration")
        self.x = new_x
        self.y += self.vy * dt
        self.angle += self.omega * dt
        self.tick += 1
        if abs(self.angle) > self.protocol.failure_angle_radians:
            self.failure_reason = "fixture_attitude_envelope_exceeded"
        if max(abs(self.x), abs(self.y), abs(self.vx), abs(self.vy)) > 1e4:
            self.failure_reason = "fixture_numeric_envelope_exceeded"
        row = self.snapshot()
        row.update({
            "applied_force": [force_x, 0.0], "passive_force": [passive_fx, passive_fy],
            "applied_torque": applied_torque, "passive_torque": passive_torque,
            "requested_action": action.to_dict(), "admitted_action": action.to_dict(),
            "phase": proposal.phase, "impulse_applied": impulse_y != 0.0,
            "applied_impulse": [0.0, impulse_y], "constraint_flags": flags,
            "perturbations": events, "contacts_consumed": list(contacts),
            "normal_force_consumed": list(normals), "source_tick": proposal.source_tick,
            "expires_tick": proposal.expires_tick,
        })
        self._last_receipt = row
        return row


def _manifest_selection(manifest: Mapping[str, Any], body_id: str, scenario_id: str,
                        seed: int, mode: str) -> tuple[BodyMorphology, FixtureScenario, FixtureProtocol, BodyMorphology]:
    if not isinstance(manifest, Mapping) or manifest.get("schema") != "embodied-control-development/v1":
        raise ContractError("embodied_fixture_manifest", "public v1 control declaration required")
    if manifest.get("evidence_kind") != "mathematical_fixture":
        raise ContractError("embodied_fixture_manifest", "fixture cannot be relabelled as another evidence lane")
    if type(seed) is not int or seed not in manifest["seed_protocol"]["seeds"]:
        raise ContractError("embodied_fixture_seed", "every run must name a declared seed")
    if mode not in manifest["comparison"]["controllers"]:
        raise ContractError("embodied_fixture_controller", "undeclared comparison mode")
    if not 1 <= len(manifest["bodies"]) <= 64 or not 1 <= len(manifest["scenarios"]) <= 64:
        raise ContractError("embodied_fixture_manifest", "bounded public family lists required")
    bodies = [BodyMorphology.from_dict(item) for item in manifest["bodies"]]
    scenarios = [FixtureScenario.from_dict(item) for item in manifest["scenarios"]]
    if len({body.id for body in bodies}) != len(bodies) or len({scenario.id for scenario in scenarios}) != len(scenarios):
        raise ContractError("embodied_fixture_manifest", "duplicate family identities")
    nominal_id = manifest["comparison"]["nominal_morphology_id"]
    try:
        return (next(body for body in bodies if body.id == body_id),
                next(scenario for scenario in scenarios if scenario.id == scenario_id),
                FixtureProtocol.from_dict(manifest["protocol"]),
                next(body for body in bodies if body.id == nominal_id))
    except StopIteration as exc:
        raise ContractError("embodied_fixture_manifest", "body/scenario/nominal identity absent") from exc


def run_control_trial(manifest: Mapping[str, Any], body_id: str, scenario_id: str,
                      seed: int, mode: str, *, cancel_after_tick: int | None = None) -> dict[str, Any]:
    """Execute one bounded fixture trial and return all states, never a verdict.

    The independent qualification module scores these base-tick states.  A
    caller cancellation returns preserved partial evidence and does not retry.
    The timing boundary includes policy construction of its validated proposal;
    owner admission and each plant tick are separately timed and recorded.
    """
    start_ns = time.perf_counter_ns()
    body, scenario, protocol, nominal = _manifest_selection(manifest, body_id, scenario_id, seed, mode)
    if cancel_after_tick is not None and (type(cancel_after_tick) is not int or not 0 <= cancel_after_tick <= protocol.duration_ticks):
        raise ContractError("embodied_fixture_cancel", "cancellation tick outside the declared horizon")
    seed_cfg = manifest["seed_protocol"]
    if seed_cfg["generator"] != "python_random_Random":
        raise ContractError("embodied_fixture_seed", "unsupported random generator")
    fixture = ReducedOrderFixture(
        body, scenario, protocol, seed=seed,
        initial_angle_jitter_radians=seed_cfg["initial_angle_jitter_radians"],
        initial_velocity_jitter_cells_per_second=seed_cfg["initial_velocity_jitter_cells_per_second"],
        impulse_multiplier_range=tuple(seed_cfg["impulse_multiplier_range"]),
    )
    controller = MorphologyController(body, mode=mode, nominal_morphology=nominal)
    target_x = scenario.target_x_leg_fraction * fixture.length
    target = (target_x, scenario.terrain.height(target_x, fixture.length) - fixture.clearance)
    goal = ControlGoal(f"goal-{body.id}-{scenario.id}-{seed}", target,
                       tolerance=manifest["outcome"]["position_tolerance_leg_fraction"] * fixture.length,
                       deadline_tick=protocol.duration_ticks)
    trace, decisions, owner_step_ns = [fixture.snapshot()], [], []
    status, reason = "completed", None
    while fixture.tick < protocol.duration_ticks:
        if cancel_after_tick is not None and fixture.tick >= cancel_after_tick:
            controller.cancel("development_cancellation")
            fixture.cancel()
            status, reason = "cancelled", "development_cancellation"
            break
        observation = fixture.observe()
        decision_start = time.perf_counter_ns()
        proposal = controller.step(observation, goal)
        if not proposal.cancel_owner:
            proposal.validate_source(observation, current_tick=fixture.tick)
        decision_ns = time.perf_counter_ns() - decision_start
        decisions.append({"observation": observation.to_dict(), "proposal": proposal.to_dict(),
                          "latency_ns": decision_ns, "diagnostic": controller.diagnostic_state()})
        if proposal.cancel_owner:
            fixture.cancel()
            status, reason = "cancelled", proposal.reason
            break
        for _ in range(min(protocol.decision_ticks, protocol.duration_ticks - fixture.tick)):
            if cancel_after_tick is not None and fixture.tick >= cancel_after_tick:
                controller.cancel("development_cancellation")
                fixture.cancel()
                status, reason = "cancelled", "development_cancellation"
                break
            owner_start = time.perf_counter_ns()
            try:
                row = fixture.step(proposal, observation)
            except ContractError as exc:
                fixture.cancel()
                status, reason = "invalid_action", exc.code
                break
            owner_step_ns.append(time.perf_counter_ns() - owner_start)
            trace.append(row)
            if fixture.failure_reason is not None:
                status, reason = "fixture_failed", fixture.failure_reason
                fixture.cancel()
                break
        if status != "completed":
            break
    before_cancel = (fixture.x, fixture.y, fixture.vx, fixture.vy, fixture.angle, fixture.omega)
    controller.cancel("fixture_terminal_cleanup")
    fixture.cancel()
    terminal_owner_receipt = {
        "operation": "cancel", "confirmed": fixture.cancelled, "tick": fixture.tick,
        "control_generation": fixture.control_generation, "physical_ticks_added": 0,
        "motion_preserved": before_cancel == (fixture.x, fixture.y, fixture.vx, fixture.vy, fixture.angle, fixture.omega),
    }
    physical_trace_sha256 = sha256_json(trace)
    elapsed_ns = time.perf_counter_ns() - start_ns
    return {
        "schema": "embodied-control-trial/v1", "evidence_kind": "mathematical_fixture",
        "manifest_sha256": sha256_json(manifest), "body": body.to_dict(),
        "scenario_id": scenario.id, "scenario": scenario.to_dict(), "seed": seed, "mode": mode,
        "goal": goal.to_dict(), "protocol": protocol.to_dict(),
        "outcome_contract": dict(manifest["outcome"]),
        "controller_specification": controller.specification(),
        "fixture_specification": fixture.specification(),
        "status": status, "failure_reason": reason, "requested_ticks": protocol.duration_ticks,
        "completed_ticks": fixture.tick, "trace": trace, "decisions": decisions,
        "owner_step_latency_ns": owner_step_ns, "whole_trial_ns": elapsed_ns,
        "physical_trace_sha256": physical_trace_sha256,
        "terminal_owner_receipt": terminal_owner_receipt,
        "whole_trial_timing_boundary": "selection_construction_rollout_cleanup_and_trace_hash",
        "physical_host_calls": 0, "optimizer_updates": 0, "learned_parameters": 0,
    }
