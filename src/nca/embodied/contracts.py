"""Versioned, immutable control requests for the public development lane.

Units are game cells, seconds, mass units and clockwise radians (screen y
points down). Physical state and contact truth belong to the environment;
arrival and phase are controller advisories, never evaluator verdicts.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from nca.contracts import ContractError, Record, WireAction, digest, identifier


@dataclass(frozen=True)
class BodyMorphology(Record):
    id: str
    mass: float
    inertia: float
    leg_lengths: tuple[float, float]
    half_width: float
    max_force: float
    max_torque: float
    air_control: float = 0.0
    com_height: float | None = None
    gravity: float = 120.0
    schema: Literal["embodied-body/v1"] = "embodied-body/v1"

    def validate(self) -> None:
        identifier(self.id, "morphology.id")
        for name in ("mass", "inertia", "half_width", "max_force", "max_torque", "gravity"):
            if not 1e-6 <= getattr(self, name) <= 1e9:
                raise ContractError("embodied_morphology", name + " must be positive and bounded")
        if any(not 1e-3 <= length <= 1e4 for length in self.leg_lengths):
            raise ContractError("embodied_morphology", "leg lengths must be in [1e-3, 1e4] cells")
        if not 0 <= self.air_control <= 1:
            raise ContractError("embodied_morphology", "air control must be in [0, 1]")
        if self.com_height is None:
            object.__setattr__(self, "com_height", .75 * sum(self.leg_lengths))
        if not 1e-6 <= self.com_height <= sum(self.leg_lengths) * 2:
            raise ContractError("embodied_morphology", "COM height outside declared fixture envelope")


@dataclass(frozen=True)
class ControlObservation(Record):
    tick: int
    lifetime: str
    control_generation: int
    position: tuple[float, float]
    velocity: tuple[float, float]
    angle: float
    angular_velocity: float
    contacts: tuple[bool | None, bool | None]
    foot_positions: tuple[tuple[float, float], tuple[float, float]]
    terrain_ahead: tuple[tuple[float, float], ...] = ()
    valid: bool = True
    controllable: bool = True
    morphology_sha256: str | None = None
    evidence_kind: Literal["mathematical_fixture", "copied_host_observation"] = "mathematical_fixture"
    schema: Literal["embodied-observation/v1"] = "embodied-observation/v1"

    def validate(self) -> None:
        identifier(self.lifetime, "observation.lifetime")
        if self.morphology_sha256 is not None:
            digest(self.morphology_sha256, "observation.morphology_sha256")
        if self.tick < 0 or self.control_generation < 0:
            raise ContractError("embodied_identity", "negative source tick or generation")
        if len(self.terrain_ahead) > 32:
            raise ContractError("embodied_sensors", "at most 32 local terrain samples")
        values = (*self.position, *self.velocity, self.angle, self.angular_velocity,
                  *(v for point in self.foot_positions for v in point),
                  *(v for point in self.terrain_ahead for v in point))
        if any(abs(v) > 1e7 for v in values):
            raise ContractError("embodied_scale", "observation exceeds the numeric development envelope")


@dataclass(frozen=True)
class ControlGoal(Record):
    id: str
    target: tuple[float, float]
    tolerance: float = 2.0
    deadline_tick: int = 600
    schema: Literal["embodied-goal/v1"] = "embodied-goal/v1"

    def validate(self) -> None:
        identifier(self.id, "goal.id")
        if not 1e-6 <= self.tolerance <= 1e4 or not 0 < self.deadline_tick <= 10_000_000:
            raise ContractError("embodied_goal", "invalid tolerance or deadline")
        if any(abs(v) > 1e7 for v in self.target):
            raise ContractError("embodied_goal", "target exceeds numeric envelope")


@dataclass(frozen=True)
class ControlProposal(Record):
    action: WireAction
    phase: str
    source_tick: int
    expires_tick: int
    source_lifetime: str
    control_generation: int
    foot_target_root: tuple[float, float] | None = None
    reason: str = ""
    arrival_advisory: bool = False
    cancel_owner: bool = False
    morphology_sha256: str | None = None
    schema: Literal["embodied-proposal/v1"] = "embodied-proposal/v1"

    def validate(self) -> None:
        identifier(self.phase, "proposal.phase")
        identifier(self.source_lifetime, "proposal.source_lifetime")
        if self.morphology_sha256 is not None:
            digest(self.morphology_sha256, "proposal.morphology_sha256")
        if self.source_tick < 0 or self.control_generation < 0:
            raise ContractError("embodied_identity", "negative source identity")
        if not self.source_tick <= self.expires_tick <= self.source_tick + 12:
            raise ContractError("embodied_lease", "proposal is bounded by its original twelve-tick lease")
        if len(self.reason) > 1024:
            raise ContractError("embodied_reason", "reason is too long")
        if self.foot_target_root is not None and any(abs(v) > 1e6 for v in self.foot_target_root):
            raise ContractError("embodied_scale", "foot proposal exceeds numeric envelope")

    def validate_source(self, observation: ControlObservation, *, current_tick: int) -> None:
        if not isinstance(observation, ControlObservation) or type(current_tick) is not int:
            raise ContractError("embodied_source", "typed observation and integer owner tick required")
        if (self.source_lifetime != observation.lifetime
                or self.control_generation != observation.control_generation
                or self.source_tick != observation.tick
                or self.morphology_sha256 != observation.morphology_sha256):
            raise ContractError("embodied_source", "proposal cannot be rebound to a different observation")
        if not self.source_tick <= current_tick < self.expires_tick:
            raise ContractError("embodied_expired", "source-anchored lease expired or tick reversed")
        if not observation.valid or not observation.controllable or self.cancel_owner:
            raise ContractError("embodied_authority", "owner cancellation or invalid observation")
