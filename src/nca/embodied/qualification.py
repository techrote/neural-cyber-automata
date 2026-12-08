"""Independent public development geometry and fail-stop qualification.

No protected corpus, checkpoint, training or physical-host execution is used.
Direct complex-number FK is independent of candidate and existing matrix FK.
Copyright 2026 techrote. All rights reserved.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass, replace
from datetime import datetime, timezone
import hashlib
import math
import os
from pathlib import Path
import platform
import sys
import time
from typing import Any, Callable, Iterable, Mapping

from nca.contracts import ContractError, canonical_json, sha256_json, strict_json_loads
from nca.ik.kinematics import PlanarChain, PlanarJoint
from nca.ik.reference import SolverConfig, analytic_two_link, solve_numeric

METHODS = ("guarded-two-link-v1", "existing-dls-v1", "existing-analytic-v1",
           "unconstrained-then-clamp-v1")
EVIDENCE_KIND = "generated_public_development_geometry"

def _finite_number(value: Any) -> bool:
    try:
        return type(value) in (int, float) and math.isfinite(value)
    except (OverflowError, ValueError):
        return False

def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ContractError("embodied_development_manifest", message)

def validate_manifest(manifest: Mapping[str, Any]) -> dict[str, Any]:
    """Reject ambiguous seeds, duplicate families and nondevelopment inputs."""
    _require(isinstance(manifest, Mapping), "manifest must be a mapping")
    _require(manifest.get("schema_version") == 1, "unsupported schema")
    _require(manifest.get("evidence_kind") == EVIDENCE_KIND, "public development only")
    _require(manifest.get("official_final") is False, "official-final input is forbidden")
    _require(manifest.get("generation") == "sha256-keyed-uniform-v1", "unknown generator")
    _require(tuple(manifest.get("methods", ())) == METHODS, "matched comparator set is fixed")
    seeds = manifest.get("seed_ids", [])
    _require(bool(seeds) and all(type(s) is int and s >= 0 for s in seeds), "invalid seed IDs")
    _require(len(set(seeds)) == len(seeds), "duplicate seed IDs")
    _require(manifest.get("known_feasible_random") == 32 and
             manifest.get("known_feasible_boundary") == 16 and
             manifest.get("workspace_probes") == 16 and
             manifest.get("cases_per_family_seed") == 64, "versioned case topology changed")
    _require(manifest.get("projection_grid_points_per_joint") == 33 and
             manifest.get("projection_grid_subset_stride") == 4, "versioned witness grid changed")
    for key in ("known_feasible_tolerance_cells", "independent_fk_tolerance_cells",
                "max_elapsed_seconds"):
        _require(_finite_number(manifest.get(key)) and manifest[key] > 0,
                 key + " must be finite positive")
    for key in ("max_cases", "max_policy_calls", "max_output_bytes", "max_rss_bytes",
                "timing_warmup_calls_per_method"):
        _require(type(manifest.get(key)) is int and manifest[key] > 0,
                 key + " must be positive integer")
    families = manifest.get("families", [])
    _require(bool(families), "no morphology families")
    ids, signatures, family_by_id = set(), set(), {}
    for family in families:
        _require(isinstance(family, Mapping), "family must be a mapping")
        fid = family.get("id")
        _require(type(fid) is str and fid and fid not in ids, "duplicate or invalid family ID")
        ids.add(fid)
        family_by_id[fid] = family
        _require(family.get("partition") in ("development", "public-stress"), "nonpublic stratum")
        for key in ("lengths", "lower", "upper", "zeros", "root_anchor"):
            values = family.get(key)
            _require(isinstance(values, (list, tuple)) and len(values) == 2 and
                     all(_finite_number(v) for v in values), "invalid family " + key)
        _require(min(family["lengths"]) > 0, "nonpositive link length")
        _require(all(-math.pi <= lo < hi <= math.pi
                     for lo, hi in zip(family["lower"], family["upper"])), "invalid hard limits")
        _require(all(abs(z) <= math.pi for z in family["zeros"]), "invalid authored zero")
        _require(_finite_number(family.get("anchor_angle")), "invalid anchor angle")
        signature = sha256_json({key: family[key] for key in
                                 ("lengths", "lower", "upper", "zeros", "anchor_angle", "root_anchor")})
        _require(signature not in signatures, "duplicate geometry under a different family label")
        signatures.add(signature)
    overlaps = []
    for family in families:
        if "mirror_of" in family:
            original = family_by_id.get(family["mirror_of"])
            _require(original is not None and "mirror_of" not in original and
                     original["id"] != family["id"], "invalid/cyclic mirror family")
            _require(family["lengths"] == original["lengths"] and
                     family["lower"] == [-v for v in original["upper"]] and
                     family["upper"] == [-v for v in original["lower"]] and
                     family["zeros"] == [-v for v in original["zeros"]], "inconsistent mirror fixture")
            if family["partition"] != original["partition"]:
                overlaps.append({"family_group": original["id"],
                    "members": [original["id"], family["id"]],
                    "reason": "intentional mirrored public development witnesses; not a withheld split"})
    frames = manifest.get("root_frames", [])
    _require(bool(frames), "no root frames")
    for frame in frames:
        _require(isinstance(frame.get("position"), (list, tuple)) and len(frame["position"]) == 2
                 and all(_finite_number(v) for v in frame["position"])
                 and _finite_number(frame.get("angle_radians")), "invalid root frame")
    count = len(families) * len(seeds) * 64
    warmups = len(METHODS) * manifest["timing_warmup_calls_per_method"]
    _require(count <= manifest["max_cases"], "case declaration exceeds its ceiling")
    _require(count * len(METHODS) + warmups <= manifest["max_policy_calls"],
             "call declaration exceeds ceiling")
    return {"case_count": count, "known_feasible_count": len(families) * len(seeds) * 48,
            "workspace_probe_count": len(families) * len(seeds) * 16,
            "seed_ids": list(seeds), "family_count": len(families),
            "related_family_strata_overlap": overlaps, "duplicate_geometry_count": 0,
            "partition_semantics": "reporting strata only; every case is public development"}

def load_public_manifest(path: str | Path) -> dict[str, Any]:
    manifest = strict_json_loads(Path(path).read_bytes())
    validate_manifest(manifest)
    return manifest

def _unit(seed: int, family: str, index: int, coordinate: str) -> float:
    payload = f"embodied-public-geometry-v1|{seed}|{family}|{index}|{coordinate}".encode("ascii")
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], "big") / (1 << 64)

def chain_for_family(family: Mapping[str, Any]) -> PlanarChain:
    """Nonzero child anchors exercise the existing accepted chain convention."""
    first, second = family["lengths"]
    angle = family["anchor_angle"]
    direction = complex(math.cos(angle), math.sin(angle))
    child1, child2 = complex(.13 * first, -.07 * first), complex(-.11 * second, .03 * second)
    if "mirror_of" in family:
        child1, child2 = child1.conjugate(), child2.conjugate()
    anchor2, effector = child1 + first * direction, child2 + second * direction
    return PlanarChain("embodied-" + family["id"], "root", (
        PlanarJoint("q1", "root", "proximal", tuple(family["root_anchor"]),
                    (child1.real, child1.imag), family["zeros"][0], family["lower"][0], family["upper"][0]),
        PlanarJoint("q2", "proximal", "distal", (anchor2.real, anchor2.imag),
                    (child2.real, child2.imag), family["zeros"][1], family["lower"][1], family["upper"][1]),
    ), (effector.real, effector.imag))

def independent_endpoint(chain: PlanarChain, q: Iterable[float]) -> tuple[float, float]:
    """Direct complex rigid transforms; no candidate/reference FK is called."""
    values = tuple(q)
    if len(values) != len(chain.joints) or not all(_finite_number(v) for v in values):
        raise ContractError("embodied_witness_shape", "finite complete joint configuration required")
    position, orientation = 0j, 1 + 0j
    for joint, coordinate in zip(chain.joints, values):
        position += orientation * complex(*joint.parent_anchor)
        if joint.kind != "rotary":
            raise ContractError("embodied_witness_domain", "this public witness supports rotary paths only")
        angle = joint.zero_radians + coordinate
        orientation *= complex(math.cos(angle), math.sin(angle))
        position -= orientation * complex(*joint.child_anchor)
    position += orientation * complex(*chain.effector_local)
    return position.real, position.imag

def _to_world(point, position, angle):
    transformed = complex(*position) + complex(*point) * complex(math.cos(angle), math.sin(angle))
    return transformed.real, transformed.imag

def _to_root(point, position, angle):
    transformed = (complex(*point) - complex(*position)) * complex(math.cos(angle), -math.sin(angle))
    return transformed.real, transformed.imag

@dataclass(frozen=True)
class GeometryInputs:
    """The callable interface contains no witness, label, seed or outcome."""
    chain: PlanarChain
    target_world: tuple[float, float]
    current: tuple[float, float]
    root_position: tuple[float, float]
    root_angle: float

    def to_dict(self):
        return {"chain": self.chain.to_dict(), "target_world": self.target_world,
                "current": self.current, "root_position": self.root_position, "root_angle": self.root_angle}

@dataclass(frozen=True)
class GeometryCase:
    index: int
    case_id: str
    family: str
    family_group: str
    partition: str
    seed: int
    category: str
    inputs: GeometryInputs
    witness_q: tuple[float, float] | None
    nominal_target_root: tuple[float, float]
    reach_cells: float

    @property
    def known_feasible(self):
        return self.witness_q is not None

    def to_dict(self):
        return {"index": self.index, "case_id": self.case_id, "family": self.family,
                "family_group": self.family_group, "partition": self.partition,
                "seed": self.seed, "category": self.category, "inputs": self.inputs.to_dict(),
                "evaluator_only": {"witness_q": self.witness_q, "known_feasible": self.known_feasible,
                    "nominal_target_root": self.nominal_target_root, "reach_cells": self.reach_cells}}

def generate_cases(manifest: Mapping[str, Any]) -> tuple[GeometryCase, ...]:
    """Generate the frozen recipe without inspecting any candidate output."""
    validate_manifest(manifest)
    cases = []
    lookup = {family["id"]: family for family in manifest["families"]}
    for seed in manifest["seed_ids"]:
        for family in manifest["families"]:
            chain = chain_for_family(family)
            original = lookup[family.get("mirror_of", family["id"])]
            mirrored, group = "mirror_of" in family, original["id"]
            lower, upper = tuple(original["lower"]), tuple(original["upper"])
            length1, length2 = family["lengths"]
            inner, outer = abs(length1 - length2), length1 + length2
            for local_index in range(64):
                current = tuple(lo + (hi - lo) * _unit(seed, group, local_index, f"current-{j}")
                                for j, (lo, hi) in enumerate(zip(lower, upper)))
                witness = None
                if local_index < 32:
                    category = "known-feasible-random"
                    witness = tuple(lo + (hi - lo) * _unit(seed, group, local_index, f"target-{j}")
                                    for j, (lo, hi) in enumerate(zip(lower, upper)))
                elif local_index < 48:
                    category = "known-feasible-boundary"
                    boundary = local_index - 32
                    q1 = (lower[0], upper[0], (lower[0] + upper[0]) / 2,
                          math.nextafter(upper[0], lower[0]))[boundary // 4]
                    singular = -original["zeros"][1]
                    q2 = (lower[1], upper[1], min(upper[1], max(lower[1], singular)),
                          min(upper[1], max(lower[1], math.pi + singular)))[boundary % 4]
                    witness = q1, q2
                else:
                    category = "workspace-probe"
                if mirrored:
                    current = tuple(-v for v in current)
                    if witness is not None:
                        witness = tuple(-v for v in witness)
                if witness is not None:
                    target = independent_endpoint(chain, witness)
                else:
                    probe = local_index - 48
                    angle = -math.pi + math.tau * _unit(seed, group, probe, "probe-angle")
                    if probe < 4:
                        radius = outer * (1.0 + (1e-8, .05, 1e-6, .15)[probe])
                    elif probe < 8:
                        radius = inner * (0.0, .5, 1.0 - 1e-8, 1.0 - 1e-6)[probe - 4]
                    else:
                        radius = outer * _unit(seed, group, probe, "probe-radius")
                    if mirrored:
                        angle = -angle
                    center = chain.joints[0].parent_anchor
                    target = center[0] + radius * math.cos(angle), center[1] + radius * math.sin(angle)
                frame = manifest["root_frames"][(local_index + manifest["seed_ids"].index(seed)) % len(manifest["root_frames"])]
                position, angle = tuple(frame["position"]), frame["angle_radians"]
                inputs = GeometryInputs(chain, _to_world(target, position, angle), current, position, angle)
                case_id = f"{family['id']}/seed-{seed}/case-{local_index:02d}"
                cases.append(GeometryCase(len(cases), case_id, family["id"], group, family["partition"],
                                          seed, category, inputs, witness, target, outer))
    return tuple(cases)

def _clamp_reference(inputs: GeometryInputs, target) -> dict[str, Any]:
    """Strong simple comparator: BOTH unrestricted branches, then hard clipping.

    Targets first project to the unrestricted annulus. Joint clipping generally
    fails to minimize endpoint distance. This is a named development comparator.
    """
    chain = inputs.chain
    free = replace(chain, joints=tuple(replace(j, lower=-math.pi, upper=math.pi) for j in chain.joints))
    first, second = chain.joints
    length1 = math.dist(second.parent_anchor, first.child_anchor)
    length2 = math.dist(chain.effector_local, second.child_anchor)
    center = first.parent_anchor
    x, y = target[0] - center[0], target[1] - center[1]
    radius = math.hypot(x, y)
    admitted_radius = min(length1 + length2, max(abs(length1 - length2), radius))
    projected_target = ((center[0] + admitted_radius, center[1]) if radius == 0 else
                        (center[0] + x / radius * admitted_radius, center[1] + y / radius * admitted_radius))
    result = analytic_two_link(free, projected_target, inputs.current)
    choices = []
    for raw in result.configurations:
        q = tuple(min(j.upper, max(j.lower, v)) for j, v in zip(chain.joints, raw))
        point = independent_endpoint(chain, q)
        choices.append((math.dist(point, target), math.dist(q, inputs.current), q, point))
    if not choices:
        return {"status": result.status, "actionable": False, "configuration": None,
                "point_root": None, "residual_cells": None, "source": "unconstrained-clamp"}
    error, _, q, point = min(choices)
    return {"status": "solved" if error <= 1e-6 else "projected", "actionable": True,
            "configuration": q, "point_root": point, "residual_cells": error,
            "source": "unconstrained-clamp", "fallback_used": False, "proposal_used": False}

def invoke_method(method: str, inputs: GeometryInputs) -> dict[str, Any]:
    """Complete one-shot boundary includes construction, guards and conversions."""
    target = _to_root(inputs.target_world, inputs.root_position, inputs.root_angle)
    current = tuple(float(v) for v in inputs.current)
    if method == METHODS[0]:
        from .kinematics import GuardedTwoLink
        result = GuardedTwoLink(inputs.chain).solve(target, current)
        output = result.to_dict()
        output["actionable"] = result.status in ("solved", "projected") and result.configuration is not None
    elif method == METHODS[1]:
        result = solve_numeric(inputs.chain, target, current, config=SolverConfig())
        output = result.to_dict()
        output["point_root"] = output.pop("point")
        output["actionable"] = result.actionable
        output["source"] = "existing-dls"
    elif method == METHODS[2]:
        result = analytic_two_link(inputs.chain, target, current)
        output = {"status": result.status, "reason": result.reason,
                  "configuration": result.configuration,
                  "point_root": result.points[0] if result.points else None,
                  "residual_cells": math.dist(result.points[0], target) if result.points else None,
                  "actionable": result.status == "solved", "source": "existing-analytic"}
    elif method == METHODS[3]:
        output = _clamp_reference(inputs, target)
    else:
        raise ContractError("embodied_comparator", "unknown public comparator")
    point = output.get("point_root")
    output["point_world"] = (_to_world(tuple(point), inputs.root_position, inputs.root_angle)
                            if isinstance(point, (tuple, list)) and len(point) == 2 and
                            all(_finite_number(v) for v in point) else None)
    return output

def coarse_grid_witness(case: GeometryCase, points: int = 33) -> dict[str, Any]:
    """A feasible upper bound on optimum error, not an optimality certificate."""
    target = _to_root(case.inputs.target_world, case.inputs.root_position, case.inputs.root_angle)
    first, second = case.inputs.chain.joints
    best = None
    for i in range(points):
        q1 = min(first.upper, max(first.lower, first.lower + (first.upper - first.lower) * i / (points - 1)))
        for j in range(points):
            q2 = min(second.upper, max(second.lower, second.lower + (second.upper - second.lower) * j / (points - 1)))
            q = q1, q2
            error = math.dist(independent_endpoint(case.inputs.chain, q), target)
            if best is None or error < best[0]:
                best = error, q
    return {"points_per_joint": points, "evaluations": points * points,
            "best_error_cells": best[0], "configuration": best[1],
            "meaning": "feasible coarse-grid witness; cannot prove global optimality"}

def score_output(case: GeometryCase, output: Mapping[str, Any], *, tolerance_cells: float = 1e-6,
                 consistency_tolerance_cells: float = 1e-9,
                 grid: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Score exact returned q independently, ignoring a method's success flag."""
    failures = []
    if not isinstance(output, Mapping):
        failures.append("malformed_output_record")
        output = {"status": "invalid_output", "actionable": False, "configuration": None}
    q = output.get("configuration")
    shape_ok = isinstance(q, (tuple, list)) and len(q) == len(case.inputs.chain.joints)
    finite = shape_ok and all(_finite_number(v) for v in q)
    violations = (sum(not j.lower <= v <= j.upper for j, v in zip(case.inputs.chain.joints, q))
                  if finite else 0)
    if q is not None and not finite:
        failures.append("malformed_or_nonfinite_configuration")
    if violations:
        failures.append("joint_limit_violation")
    actionable = output.get("actionable") is True
    independent_point, error, relative_error = None, None, None
    if finite:
        local_point = independent_endpoint(case.inputs.chain, q)
        independent_point = _to_world(local_point, case.inputs.root_position, case.inputs.root_angle)
        error = math.dist(independent_point, case.inputs.target_world)
        relative_error = error / case.reach_cells
        reported_point = output.get("point_root")
        if (not isinstance(reported_point, (tuple, list)) or len(reported_point) != 2 or
                not all(_finite_number(v) for v in reported_point) or
                math.dist(local_point, reported_point) > consistency_tolerance_cells):
            failures.append("reported_point_disagrees_with_independent_fk")
        reported_error = output.get("residual_cells")
        root_target = _to_root(case.inputs.target_world, case.inputs.root_position, case.inputs.root_angle)
        local_error = math.dist(local_point, root_target)
        if not _finite_number(reported_error) or abs(local_error - reported_error) > consistency_tolerance_cells:
            failures.append("reported_residual_disagrees_with_independent_fk")
        if grid is not None and actionable and error > grid["best_error_cells"] + tolerance_cells:
            failures.append("worse_than_independent_feasible_grid")
    if actionable and not finite:
        failures.append("actionable_without_finite_configuration")
    feasible_success = (case.known_feasible and actionable and finite and not violations and
                        error <= tolerance_cells and not any("disagrees" in f for f in failures))
    if case.known_feasible and not feasible_success:
        failures.append("known_feasible_target_failed")
    if output.get("status") == "solved" and (not actionable or error is None or error > tolerance_cells):
        failures.append("false_solved_claim")
    return {"known_feasible": case.known_feasible, "feasible_success": bool(feasible_success),
            "actionable": actionable, "finite_configuration": bool(finite),
            "joint_limit_violations": violations, "independent_point_world": independent_point,
            "error_cells": error, "error_over_total_link_length": relative_error,
            "joint_travel_radians": math.dist(q, case.inputs.current) if finite else None,
            "failures": sorted(set(failures))}

class CampaignStopped(RuntimeError):
    def __init__(self, code: str):
        self.code = code
        super().__init__(code)

def current_rss_bytes() -> int | None:
    """Resident memory of this single-process CPU-only campaign."""
    if sys.platform.startswith("linux"):
        try:
            pages = int(Path("/proc/self/statm").read_text().split()[1])
            return pages * os.sysconf("SC_PAGE_SIZE")
        except (OSError, ValueError, IndexError):
            return None
    if sys.platform == "win32":
        try:
            import ctypes
            from ctypes import wintypes
            class Counters(ctypes.Structure):
                _fields_ = [("cb", wintypes.DWORD), ("faults", wintypes.DWORD)] + [
                    (name, ctypes.c_size_t) for name in ("peak_working", "working", "peak_paged",
                                                       "paged", "peak_nonpaged", "nonpaged", "pagefile", "peak_pagefile")]
            counters = Counters()
            counters.cb = ctypes.sizeof(counters)
            kernel = ctypes.WinDLL("kernel32", use_last_error=True)
            kernel.GetCurrentProcess.restype = wintypes.HANDLE
            psapi = ctypes.WinDLL("psapi", use_last_error=True)
            psapi.GetProcessMemoryInfo.argtypes = (wintypes.HANDLE, ctypes.POINTER(Counters), wintypes.DWORD)
            if psapi.GetProcessMemoryInfo(kernel.GetCurrentProcess(), ctypes.byref(counters), counters.cb):
                return int(counters.working)
        except (ImportError, OSError, AttributeError):
            return None
    return None

class DevelopmentBudget:
    """In-process no-refund counters; runner durably journals call reservations.

    Checks before/after each bounded CPU call are not a continuous process-tree
    watchdog or authority for unbounded foreign inference. The fixed four
    methods spawn no workers and have finite loops. Bytes reserve before write.
    """
    def __init__(self, *, max_calls: int, max_seconds: float, max_bytes: int, max_rss_bytes: int,
                 clock: Callable[[], float] = time.perf_counter,
                 rss: Callable[[], int | None] = current_rss_bytes,
                 cancelled: Callable[[], bool] = lambda: False,
                 terminal_reserve_bytes: int = 0):
        if (type(max_calls) is not int or max_calls < 1 or type(max_bytes) is not int or max_bytes < 1
                or type(max_rss_bytes) is not int or max_rss_bytes < 1 or
                not _finite_number(max_seconds) or max_seconds <= 0):
            raise ContractError("embodied_development_budget", "finite positive fail-stop ceilings required")
        if type(terminal_reserve_bytes) is not int or not 0 <= terminal_reserve_bytes < max_bytes:
            raise ContractError("embodied_development_budget", "terminal reserve must fit inside output ceiling")
        self.max_calls, self.max_seconds = max_calls, max_seconds
        self.max_bytes, self.max_rss_bytes = max_bytes, max_rss_bytes
        self.terminal_reserve_bytes = terminal_reserve_bytes
        self.clock, self.rss, self.cancelled = clock, rss, cancelled
        self.started = clock()
        self.calls, self.bytes, self.peak_rss = 0, 0, 0

    def check(self) -> None:
        if self.cancelled():
            raise CampaignStopped("cancelled")
        elapsed = self.clock() - self.started
        if not math.isfinite(elapsed) or elapsed < 0:
            raise CampaignStopped("invalid_clock")
        if elapsed >= self.max_seconds:
            raise CampaignStopped("elapsed_ceiling")
        resident = self.rss()
        if type(resident) is not int or resident < 0:
            raise CampaignStopped("rss_unmeasured")
        self.peak_rss = max(self.peak_rss, resident)
        if resident > self.max_rss_bytes:
            raise CampaignStopped("rss_ceiling")

    def claim_call(self) -> None:
        self.check()
        if self.calls >= self.max_calls:
            raise CampaignStopped("call_ceiling")
        self.calls += 1

    def claim_bytes(self, size: int, *, terminal: bool = False) -> None:
        if type(size) is not int or size < 0:
            raise ContractError("embodied_development_budget", "invalid byte reservation")
        ceiling = self.max_bytes if terminal else self.max_bytes - self.terminal_reserve_bytes
        if self.bytes + size > ceiling:
            raise CampaignStopped("output_ceiling")
        self.bytes += size

    def telemetry(self) -> dict[str, Any]:
        return {"policy_calls_consumed": self.calls, "retained_bytes_reserved": self.bytes,
                "elapsed_seconds": self.clock() - self.started, "peak_sampled_rss_bytes": self.peak_rss,
                "terminal_reserve_inside_output_ceiling_bytes": self.terminal_reserve_bytes,
                "guard_scope": "single process; before/after each bounded call; no child workers"}

def _percentiles(values: Iterable[float]) -> dict[str, Any]:
    ordered = sorted(values)
    if not ordered:
        return {"count": 0, "p50": None, "p95": None, "worst": None}
    return {"count": len(ordered), "p50": ordered[max(0, math.ceil(.5 * len(ordered)) - 1)],
            "p95": ordered[max(0, math.ceil(.95 * len(ordered)) - 1)], "worst": ordered[-1],
            "definition": "nearest rank"}

def summarize_rows(rows: Iterable[Mapping[str, Any]]) -> dict[str, Any]:
    rows, result = tuple(rows), {}
    for method in METHODS:
        selected = [row for row in rows if row["method"] == method]
        known = [row for row in selected if row["score"]["known_feasible"]]
        result[method] = {
            "rows": len(selected), "known_feasible_denominator": len(known),
            "known_feasible_successes": sum(row["score"]["feasible_success"] for row in known),
            "known_feasible_fraction": sum(row["score"]["feasible_success"] for row in known) / len(known) if known else None,
            "actionable_rows": sum(row["score"]["actionable"] for row in selected),
            "constraint_violations": sum(row["score"]["joint_limit_violations"] for row in selected),
            "failure_classes": dict(Counter(code for row in selected for code in row["score"]["failures"])),
            "status_counts": dict(Counter(row["output"]["status"] for row in selected)),
            "known_feasible_error_cells": _percentiles(row["score"]["error_cells"] for row in known if row["score"]["error_cells"] is not None),
            "known_feasible_error_over_total_link_length": _percentiles(row["score"]["error_over_total_link_length"] for row in known if row["score"]["error_over_total_link_length"] is not None),
            "all_emitted_error_cells": _percentiles(row["score"]["error_cells"] for row in selected if row["score"]["error_cells"] is not None),
            "full_request_latency_ms": _percentiles(row["elapsed_ns"] / 1e6 for row in selected),
            "fallback_rows": sum(row["output"].get("fallback_used", False) for row in selected),
            "proposal_rows": sum(row["output"].get("proposal_used", False) for row in selected),
            "error_denominator_note": "error percentiles include finite retained diagnostic poses; missing outputs remain in success denominator"}
    return result

def _environment() -> dict[str, Any]:
    cpu = platform.processor() or "unreported"
    if sys.platform.startswith("linux"):
        try:
            for line in Path("/proc/cpuinfo").read_text().splitlines():
                if line.startswith("model name"):
                    cpu = line.split(":", 1)[1].strip()
                    break
        except OSError:
            pass
    return {"python": platform.python_version(), "implementation": platform.python_implementation(),
            "system": platform.system(), "release": platform.release(), "machine": platform.machine(),
            "cpu": cpu, "logical_cpu_count": os.cpu_count(), "campaign_threads": 1,
            "arithmetic": "stdlib Python binary64 CPU", "numpy_used": False, "torch_used": False,
            "cuda_used": False, "host_executed": False, "training_updates": 0}

def _write_record(path: Path, value: Mapping[str, Any], budget: DevelopmentBudget,
                  *, terminal: bool = False) -> str:
    data = (canonical_json(value) + "\n").encode("utf-8")
    budget.claim_bytes(len(data), terminal=terminal)
    with path.open("xb") as stream:
        stream.write(data)
        stream.flush()
        os.fsync(stream.fileno())
    return hashlib.sha256(data).hexdigest()

def run_campaign(manifest: Mapping[str, Any], output_dir: str | Path, *,
                 source_identity: Mapping[str, Any], case_limit: int | None = None,
                 cancelled: Callable[[], bool] = lambda: False) -> dict[str, Any]:
    """One immutable public-development attempt; parent supplies exact source.

    case_limit means a visibly partial SOFTWARE SMOKE. Every policy invocation
    has a fsynced prospective no-refund reservation. Incomplete attempts retain
    rows and a failure summary. Final publication requires terminal.json and
    all matching hashes; a missing receipt is never successful publication.
    """
    audit = validate_manifest(manifest)
    for key in ("commit", "tree"):
        value = source_identity.get(key)
        if type(value) is not str or len(value) != 40 or any(c not in "0123456789abcdef" for c in value):
            raise ContractError("embodied_development_source", "exact commit and tree required")
    if source_identity.get("clean") is not True:
        raise ContractError("embodied_development_source", "clean frozen source required")
    if case_limit is not None and (type(case_limit) is not int or not 1 <= case_limit <= audit["case_count"]):
        raise ContractError("embodied_development_limit", "positive bounded smoke limit required")
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=False)
    budget = DevelopmentBudget(max_calls=manifest["max_policy_calls"], max_seconds=manifest["max_elapsed_seconds"],
                               max_bytes=manifest["max_output_bytes"], max_rss_bytes=manifest["max_rss_bytes"],
                               cancelled=cancelled,
                               terminal_reserve_bytes=min(1_048_576, manifest["max_output_bytes"] // 4))
    declaration = {"schema_version": 1, "evidence_kind": EVIDENCE_KIND,
                   "disposition": "Experimental / Draft / HOLD", "official_final": False,
                   "created_utc": datetime.now(timezone.utc).isoformat(), "source": dict(source_identity),
                   "manifest": dict(manifest), "manifest_sha256": sha256_json(manifest),
                   "manifest_audit": audit, "environment": _environment(),
                   "scope": "full-public-development" if case_limit is None else "partial-software-smoke",
                   "case_limit": case_limit, "external_admission_supplied": False}
    _write_record(output_path / "declaration.json", declaration, budget)
    rows, warmups, input_hashes, failure = [], [], [], None
    all_cases = generate_cases(manifest)
    selected_cases = all_cases if case_limit is None else all_cases[:case_limit]
    with (output_path / "rows.jsonl").open("xb") as raw_stream, \
            (output_path / "failures.jsonl").open("xb") as failure_stream, \
            (output_path / "reservations.jsonl").open("xb") as reservation_stream:
        def write_line(stream, row):
            data = (canonical_json(row) + "\n").encode("utf-8")
            budget.claim_bytes(len(data))
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())

        def reserve(method, case_id, *, warmup_index=None):
            budget.claim_call()
            write_line(reservation_stream, {"reservation_sequence": budget.calls, "method": method,
                       "case_id": case_id, "warmup_index": warmup_index, "event": "call_reserved_no_refund"})
            return budget.calls

        try:
            for method in METHODS:
                for index in range(manifest["timing_warmup_calls_per_method"]):
                    sequence = reserve(method, selected_cases[0].case_id, warmup_index=index)
                    output = invoke_method(method, selected_cases[0].inputs)
                    warmup = {"method": method, "index": index, "status": output["status"],
                              "reservation_sequence": sequence, "event": "warmup_completed"}
                    write_line(reservation_stream, warmup)
                    warmups.append(warmup)
                    budget.check()
            for case in selected_cases:
                budget.check()
                input_hash = sha256_json(case.inputs.to_dict())
                input_hashes.append(input_hash)
                grid = (coarse_grid_witness(case, manifest["projection_grid_points_per_joint"])
                        if case.category == "workspace-probe" and
                        case.index % manifest["projection_grid_subset_stride"] == 0 else None)
                rotation = case.index % len(METHODS)
                ordered = METHODS[rotation:] + METHODS[:rotation]
                for method in ordered:
                    sequence = reserve(method, case.case_id)
                    started = time.perf_counter_ns()
                    try:
                        output = invoke_method(method, case.inputs)
                    except (ArithmeticError, ValueError, TypeError) as exc:
                        output = {"status": "exception", "reason": type(exc).__name__,
                                  "actionable": False, "configuration": None,
                                  "point_root": None, "residual_cells": None}
                    elapsed_ns = time.perf_counter_ns() - started
                    score = score_output(case, output, tolerance_cells=manifest["known_feasible_tolerance_cells"],
                                         consistency_tolerance_cells=manifest["independent_fk_tolerance_cells"], grid=grid)
                    row = {"case_id": case.case_id, "case_index": case.index, "seed": case.seed,
                           "reservation_sequence": sequence, "family": case.family,
                           "family_group": case.family_group, "partition": case.partition,
                           "category": case.category, "input_sha256": input_hash, "method": method,
                           "elapsed_ns": elapsed_ns, "output": output, "score": score, "grid_witness": grid}
                    row["row_sha256"] = sha256_json(row)
                    write_line(raw_stream, row)
                    rows.append(row)
                    if score["failures"]:
                        write_line(failure_stream, {"case": case.to_dict(), "row": row})
                    budget.check()
        except (CampaignStopped, KeyboardInterrupt) as exc:
            failure = exc.code if isinstance(exc, CampaignStopped) else "keyboard_interrupt"
        except Exception as exc:
            failure = "campaign_exception:" + type(exc).__name__
    by_case = defaultdict(dict)
    for row in rows:
        by_case[row["case_id"]][row["method"]] = row
    paired, adverse = [], []
    for case_id, methods in by_case.items():
        candidate, comparator = methods.get(METHODS[0]), methods.get(METHODS[3])
        if candidate is None or comparator is None:
            continue
        left, right = candidate["score"]["error_cells"], comparator["score"]["error_cells"]
        if left is None or right is None:
            adverse.append({"case_id": case_id, "reason": "missing paired output"})
            continue
        difference = right - left
        paired.append(difference)
        if difference < -manifest["known_feasible_tolerance_cells"]:
            adverse.append({"case_id": case_id, "candidate_error_cells": left,
                            "clamp_error_cells": right, "candidate_minus_clamp_cells": -difference})
    expected_rows = len(selected_cases) * len(METHODS)
    complete = failure is None and len(rows) == expected_rows
    if not complete and failure is None:
        failure = "incomplete_rows"
    summary = {"schema_version": 1, "evidence_kind": EVIDENCE_KIND, "official_final": False,
               "disposition": "Experimental / Draft / HOLD", "execution_complete": complete,
               "failure": failure, "scope": declaration["scope"], "source": dict(source_identity),
               "manifest_sha256": sha256_json(manifest), "environment": declaration["environment"],
               "expected_rows": expected_rows, "completed_rows": len(rows),
               "completed_call_receipts": len(rows) + len(warmups),
               "generated_case_count": len(all_cases), "selected_case_count": len(selected_cases),
               "policy_input_sequence_sha256": sha256_json(input_hashes), "warmups": warmups,
               "budget": budget.telemetry(), "methods": summarize_rows(rows),
               "by_seed": {str(seed): summarize_rows(row for row in rows if row["seed"] == seed)
                           for seed in manifest["seed_ids"]},
               "by_family": {family["id"]: summarize_rows(row for row in rows if row["family"] == family["id"])
                             for family in manifest["families"]},
               "matched_candidate_vs_clamp": {"pairs": len(paired),
                   "strict_improvements": sum(v > manifest["known_feasible_tolerance_cells"] for v in paired),
                   "ties_within_tolerance": sum(abs(v) <= manifest["known_feasible_tolerance_cells"] for v in paired),
                   "regressions": sum(v < -manifest["known_feasible_tolerance_cells"] for v in paired),
                   "clamp_minus_candidate_error_cells": _percentiles(paired), "all_adverse_pairs": adverse},
               "evidence_limits": ["generated nominal geometry, no physical tracking or transfer",
                   "public development and stress strata are not sealed or withheld partitions",
                   "coarse grid can expose a worse feasible endpoint but does not prove global optimum",
                   "latencies are one-shot guarded requests on the recorded shared CPU; no IK54 admission gate",
                   "zero optimizer updates, no learned proposals, no training/final/host admission"]}
    try:
        summary_hash = _write_record(output_path / "summary.json", summary, budget, terminal=True)
    except CampaignStopped:
        summary["execution_complete"], summary["failure"] = False, "terminal_output_ceiling"
        _write_record(output_path / "FAILED.json", {"execution_complete": False,
            "failure": summary["failure"], "policy_calls_consumed": budget.calls,
            "completed_rows": len(rows),
            "terminal_reserve_inside_output_ceiling_bytes": budget.terminal_reserve_bytes}, budget, terminal=True)
        return summary
    hashes = {}
    for path in sorted(output_path.iterdir()):
        if path.is_file():
            hashes[path.name] = {"sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                                "bytes": path.stat().st_size}
    artifact_hash = _write_record(output_path / "artifacts.json", {"schema_version": 1, "files": hashes,
        "official_final": False, "execution_complete": complete}, budget, terminal=True)
    _write_record(output_path / "terminal.json", {"schema_version": 1, "execution_complete": complete,
        "publication_complete": True, "official_final": False, "summary_sha256": summary_hash,
        "artifact_index_sha256": artifact_hash, "budget_before_terminal_write": budget.telemetry(),
        "requirement": "Without this receipt and matching hashes publication is incomplete."}, budget, terminal=True)
    return summary


def validate_control_manifest(manifest: Mapping[str, Any]) -> dict[str, Any]:
    """Validate the independent authority for reduced-order fixture outcomes."""
    _require(isinstance(manifest, Mapping) and manifest.get("schema") == "embodied-control-development/v1",
             "wrong public control manifest")
    _require(manifest.get("evidence_kind") == "mathematical_fixture", "physical/final evidence is not supported")
    seeds = manifest.get("seed_protocol", {}).get("seeds", [])
    _require(bool(seeds) and all(type(seed) is int and seed >= 0 for seed in seeds) and
             len(seeds) == len(set(seeds)), "invalid or duplicate control seeds")
    body_ids = [body.get("id") for body in manifest.get("bodies", [])]
    scenario_ids = [scenario.get("id") for scenario in manifest.get("scenarios", [])]
    _require(bool(body_ids) and len(body_ids) == len(set(body_ids)), "missing or duplicate body families")
    _require(bool(scenario_ids) and len(scenario_ids) == len(set(scenario_ids)), "missing or duplicate scenarios")
    protocol, outcome = manifest.get("protocol", {}), manifest.get("outcome", {})
    for field in ("base_hz", "decision_ticks", "duration_ticks"):
        _require(type(protocol.get(field)) is int and protocol[field] > 0, "invalid control protocol " + field)
    for field in ("position_tolerance_leg_fraction", "speed_tolerance_leg_fraction_per_second",
                  "angle_tolerance_radians", "angular_speed_tolerance_radians_per_second"):
        _require(_finite_number(outcome.get(field)) and outcome[field] > 0, "invalid outcome " + field)
    _require(type(outcome.get("final_quiet_ticks")) is int and
             1 <= outcome["final_quiet_ticks"] <= protocol["duration_ticks"], "invalid quiet window")
    _require(outcome.get("contacts_required") == "at_least_one_measured_contact", "unknown contact criterion")
    _require(manifest.get("comparison", {}).get("controllers") == ["fixed_nominal", "morphology_conditioned"],
             "fixed matched controller pair required")
    from .contracts import BodyMorphology
    for body in manifest["bodies"]:
        BodyMorphology.from_dict(body)
    return {"body_ids": body_ids, "scenario_ids": scenario_ids, "seeds": list(seeds),
            "paired_cases": len(body_ids) * len(scenario_ids) * len(seeds),
            "expected_trials": len(body_ids) * len(scenario_ids) * len(seeds) * 2,
            "evidence_kind": "mathematical_fixture", "official_final": False}

def _fixture_target(body, scenario, protocol):
    scale = sum(body["leg_lengths"])
    x = scenario["target_x_leg_fraction"] * scale
    terrain = scenario["terrain"]
    height = terrain["slope"] * x
    if terrain["step_at_leg_fraction"] is not None:
        start = terrain["step_at_leg_fraction"] * scale
        width = terrain["ramp_width_leg_fraction"] * scale
        fraction = min(1.0, max(0.0, (x - start) / width))
        height -= terrain["step_height_leg_fraction"] * scale * fraction
    return x, height - protocol["stance_clearance_fraction"] * scale

def _reversal_count(values, deadband):
    signs = [1 if value > deadband else -1 for value in values if abs(value) > deadband]
    return sum(a != b for a, b in zip(signs, signs[1:]))

def score_control_trial(trial: Mapping[str, Any], manifest: Mapping[str, Any]) -> dict[str, Any]:
    """External outcome witness over the frozen manifest and every base-tick row.

    Policy phases, arrival advisories, success fields and decisions never define
    arrival. Metadata must bind to the frozen body/scenario/seed and the entire
    final quiet window must pass measured state/contact checks. This remains a
    mathematical-fixture result, regardless of any caller-supplied label.
    """
    audit = validate_control_manifest(manifest)
    failures, integrity = [], []
    base = {"schema": "embodied-control-witness/v1", "evidence_kind": "mathematical_fixture",
            "official_final": False, "success": False, "denominator": 1,
            "manifest_sha256": sha256_json(manifest)}
    if not isinstance(trial, Mapping):
        return {**base, "integrity_valid": False, "failure_classes": ["malformed_trial"], "metrics": None}
    if trial.get("schema") != "embodied-control-trial/v1" or trial.get("evidence_kind") != "mathematical_fixture":
        integrity.append("trial_schema_or_evidence_mismatch")
    body = trial.get("body", {})
    body_id = body.get("id") if isinstance(body, Mapping) else None
    scenario_id, seed, mode = trial.get("scenario_id"), trial.get("seed"), trial.get("mode")
    base.update(body_id=body_id, scenario_id=scenario_id, seed=seed, mode=mode)
    declared_body = next((b for b in manifest["bodies"] if b["id"] == body_id), None)
    scenario = next((s for s in manifest["scenarios"] if s["id"] == scenario_id), None)
    if declared_body is None or scenario is None or type(seed) is not int or seed not in audit["seeds"]:
        return {**base, "integrity_valid": False, "failure_classes": ["unfrozen_body_scenario_or_seed"], "metrics": None}
    from .contracts import BodyMorphology
    from nca.contracts import WireAction
    expected_body = BodyMorphology.from_dict(declared_body).to_dict()
    if body != expected_body:
        integrity.append("body_descriptor_mismatch")
    if mode not in manifest["comparison"]["controllers"]:
        integrity.append("unfrozen_controller_mode")
    protocol, outcome = manifest["protocol"], manifest["outcome"]
    if trial.get("protocol") != protocol:
        integrity.append("protocol_mismatch")
    if trial.get("outcome_contract") != outcome:
        integrity.append("outcome_contract_mismatch")
    scale = sum(declared_body["leg_lengths"])
    target = _fixture_target(declared_body, scenario, protocol)
    goal = trial.get("goal", {})
    if not isinstance(goal, Mapping):
        integrity.append("malformed_goal_record")
        goal = {}
    given_target = goal.get("target")
    if (not isinstance(given_target, (list, tuple)) or len(given_target) != 2 or
            not all(_finite_number(v) for v in given_target) or math.dist(given_target, target) > 1e-9):
        integrity.append("goal_target_mismatch")
    if (not _finite_number(goal.get("tolerance")) or
            abs(goal["tolerance"] - outcome["position_tolerance_leg_fraction"] * scale) > 1e-9 or
            goal.get("deadline_tick") != protocol["duration_ticks"]):
        integrity.append("goal_contract_mismatch")
    requested, completed = trial.get("requested_ticks"), trial.get("completed_ticks")
    if requested != protocol["duration_ticks"] or type(completed) is not int or not 0 <= completed <= requested:
        integrity.append("tick_contract_mismatch")
        completed = 0
    trace = trial.get("trace")
    if not isinstance(trace, (tuple, list)) or not trace:
        return {**base, "integrity_valid": False, "failure_classes": sorted(set(integrity + ["missing_trace"])), "metrics": None}
    if len(trace) != completed + 1:
        integrity.append("trace_denominator_mismatch")
    valid_rows, admitted_violations, requested_refusals = [], 0, 0
    flags = Counter()
    for index, row in enumerate(trace):
        if not isinstance(row, Mapping) or type(row.get("tick")) is not int or row.get("tick") != index:
            integrity.append("nonconsecutive_base_tick_trace")
            continue
        numeric = []
        valid = True
        for name in ("position", "velocity", "applied_force"):
            value = row.get(name)
            if not isinstance(value, (tuple, list)) or len(value) != 2:
                valid = False
            else:
                numeric.extend(value)
        numeric.extend(row.get(name) for name in ("angle", "angular_velocity", "applied_torque"))
        feet, contacts = row.get("foot_positions"), row.get("contacts")
        if (not isinstance(feet, (tuple, list)) or len(feet) != 2 or
                any(not isinstance(p, (tuple, list)) or len(p) != 2 for p in feet)):
            valid = False
        else:
            numeric.extend(v for point in feet for v in point)
        if (not isinstance(contacts, (tuple, list)) or len(contacts) != 2 or
                any(type(contact) is not bool for contact in contacts)):
            valid = False
        if not valid or not all(_finite_number(value) for value in numeric):
            integrity.append("malformed_or_nonfinite_trace_state")
            continue
        if (abs(row["applied_torque"]) > declared_body["max_torque"] + 1e-9 or
                abs(row["applied_force"][0]) > declared_body["max_force"] * (1 + 1e-12) + 1e-9 or
                abs(row["applied_force"][1]) > 1e-12):
            admitted_violations += 1
        for key in ("requested_action", "admitted_action"):
            action = row.get(key)
            if action is not None:
                try:
                    WireAction.from_dict(action)
                except (ContractError, TypeError, ValueError):
                    if key == "admitted_action":
                        admitted_violations += 1
                    else:
                        requested_refusals += 1
        constraint_flags = row.get("constraint_flags")
        if not isinstance(constraint_flags, (tuple, list)) or any(type(v) is not str for v in constraint_flags):
            integrity.append("malformed_constraint_flags")
        else:
            flags.update(constraint_flags)
        valid_rows.append(row)
    if admitted_violations:
        integrity.append("admitted_action_envelope_violation")
    complete = trial.get("status") == "completed" and completed == requested and len(valid_rows) == requested + 1
    if not complete:
        failures.append("incomplete_or_failed_trial")
    if not valid_rows:
        return {**base, "integrity_valid": False, "failure_classes": sorted(set(integrity + failures)),
                "metrics": None}
    position_limit = outcome["position_tolerance_leg_fraction"] * scale
    speed_limit = outcome["speed_tolerance_leg_fraction_per_second"] * scale
    angle_limit, angular_limit = outcome["angle_tolerance_radians"], outcome["angular_speed_tolerance_radians_per_second"]
    quiet_window = outcome["final_quiet_ticks"]
    ticks = valid_rows[1:]
    errors = [math.dist(row["position"], target) for row in ticks]
    speeds = [math.hypot(*row["velocity"]) for row in ticks]
    posture = [abs(row["angle"]) <= angle_limit and abs(row["angular_velocity"]) <= angular_limit
               and any(row["contacts"]) for row in ticks]
    quiet = [error <= position_limit and speed <= speed_limit and stable
             for error, speed, stable in zip(errors, speeds, posture)]
    terminal_quiet = quiet[-quiet_window:]
    final_quiet_pass = len(terminal_quiet) == quiet_window and all(terminal_quiet)
    if not final_quiet_pass:
        failures.append("final_quiet_window_failed")
    final_rows = ticks[-quiet_window:]
    final_components = {
        "position": len(final_rows) == quiet_window and all(math.dist(row["position"], target) <= position_limit for row in final_rows),
        "speed": len(final_rows) == quiet_window and all(math.hypot(*row["velocity"]) <= speed_limit for row in final_rows),
        "angle": len(final_rows) == quiet_window and all(abs(row["angle"]) <= angle_limit for row in final_rows),
        "angular_speed": len(final_rows) == quiet_window and all(abs(row["angular_velocity"]) <= angular_limit for row in final_rows),
        "measured_contact": len(final_rows) == quiet_window and all(any(row["contacts"]) for row in final_rows)}
    for component, passed in final_components.items():
        if not passed:
            failures.append("final_" + component + "_failed")
    first, last = valid_rows[0], valid_rows[-1]
    direction = (target[0] - first["position"][0], target[1] - first["position"][1])
    distance = math.hypot(*direction)
    displacement = tuple(b - a for a, b in zip(first["position"], last["position"]))
    purposeful = sum(a * b for a, b in zip(displacement, direction)) / distance if distance else 0.0
    slips = []
    for previous, row in zip(valid_rows, valid_rows[1:]):
        if row["tick"] != previous["tick"] + 1:
            continue
        for leg in range(2):
            if previous["contacts"][leg] and row["contacts"][leg]:
                slips.append(math.dist(previous["foot_positions"][leg], row["foot_positions"][leg]) * protocol["base_hz"])
    recoveries = []
    for perturbation in scenario["perturbations"]:
        start = perturbation["tick"]
        run, recovered_at = 0, None
        for row, stable in zip(ticks, posture):
            if row["tick"] < start:
                continue
            run = run + 1 if stable else 0
            if run >= quiet_window:
                recovered_at = row["tick"] - quiet_window + 1
                break
        recoveries.append({"perturbation_tick": start, "recovered": recovered_at is not None,
                           "seconds_to_sustained_posture_contact": (recovered_at - start) / protocol["base_hz"] if recovered_at is not None else None,
                           "required_consecutive_ticks": quiet_window,
                           "criterion": "angle and angular speed within frozen limits, at least one measured contact; excludes target position"})
    quiet_runs, run = [], 0
    for row, passed in zip(ticks, quiet):
        run = run + 1 if passed else 0
        if run == quiet_window:
            quiet_runs.append(row["tick"] - quiet_window + 1)
    metrics = {
        "confirmed_base_ticks": completed, "retained_trace_rows": len(trace),
        "valid_trace_rows": len(valid_rows), "final_quiet_ticks_required": quiet_window,
        "final_quiet_ticks_passed": sum(terminal_quiet), "final_components": final_components,
        "final_distance_cells": math.dist(last["position"], target),
        "final_distance_over_leg_length": math.dist(last["position"], target) / scale,
        "endpoint_error_cells": _percentiles(errors), "speed_cells_per_second": _percentiles(speeds),
        "absolute_angle_radians": _percentiles(abs(row["angle"]) for row in ticks),
        "purposeful_displacement_cells": purposeful, "purposeful_displacement_over_leg_length": purposeful / scale,
        "distance_reduction_cells": math.dist(first["position"], target) - math.dist(last["position"], target),
        "measured_contact_fraction": sum(any(row["contacts"]) for row in ticks) / len(ticks) if ticks else None,
        "planted_foot_speed_cells_per_second": _percentiles(slips),
        "horizontal_velocity_reversals": _reversal_count((row["velocity"][0] for row in ticks), .01 * scale),
        "angular_velocity_reversals": _reversal_count((row["angular_velocity"] for row in ticks), .05),
        "oscillation_deadbands": {"horizontal_cells_per_second": .01 * scale, "angular_radians_per_second": .05},
        "first_sustained_arrival_tick": quiet_runs[0] if quiet_runs else None,
        "perturbation_recoveries": recoveries, "constraint_flags": dict(flags),
        "admitted_action_envelope_violations": admitted_violations,
        "malformed_requested_actions": requested_refusals}
    return {**base, "integrity_valid": not integrity, "execution_complete": complete,
            "success": complete and not integrity and final_quiet_pass,
            "failure_classes": sorted(set(integrity + failures)), "metrics": metrics,
            "evidence_limit": "Reduced-order mathematical fixture only. No physical-host, learned, withheld or official-final qualification."}


def summarize_control_scores(rows: Iterable[Mapping[str, Any]], manifest: Mapping[str, Any]) -> dict[str, Any]:
    """Complete-denominator aggregation; missing trials remain unmeasured.

    Accept either witness dictionaries or wrapper rows with a 'score' member.
    Duplicate identities cannot replace a failed seed with a successful repeat.
    """
    audit = validate_control_manifest(manifest)
    modes = manifest["comparison"]["controllers"]
    expected = {(body, scenario, seed, mode) for body in audit["body_ids"]
                for scenario in audit["scenario_ids"] for seed in audit["seeds"] for mode in modes}
    all_scores, counts, keyed, unknown = [], Counter(), {}, []
    for row in rows:
        score = row.get("score", row) if isinstance(row, Mapping) else None
        if not isinstance(score, Mapping):
            unknown.append({"reason": "malformed_score"})
            continue
        identity = tuple(score.get(field) for field in ("body_id", "scenario_id", "seed", "mode"))
        if (not all(type(value) is str for value in (identity[0], identity[1], identity[3])) or
                type(identity[2]) is not int or identity not in expected):
            unknown.append({"reason": "unexpected_trial_identity",
                            "identity": [v if type(v) in (str, int, bool, type(None)) else type(v).__name__ for v in identity]})
            continue
        all_scores.append(score)
        counts[identity] += 1
        keyed[identity] = score
    duplicates = [key for key, count in counts.items() if count > 1]
    # Remove every duplicate, including apparently successful ones. Its outcomes
    # stay in the raw caller records; aggregation cannot silently select a repeat.
    valid = {key: value for key, value in keyed.items() if counts[key] == 1}
    missing = expected - set(valid)

    def accepted(score):
        return (score.get("success") is True and score.get("integrity_valid") is True
                and score.get("execution_complete") is True)

    def group(predicate):
        subset = {key for key in expected if predicate(key)}
        result = {}
        for mode in modes:
            mode_expected = {key for key in subset if key[3] == mode}
            observed = [valid[key] for key in mode_expected if key in valid]
            successes = sum(accepted(score) for score in observed)
            metric_rows = [score["metrics"] for score in observed if isinstance(score.get("metrics"), Mapping)]
            def metric(name):
                return _percentiles(value[name] for value in metric_rows if _finite_number(value.get(name)))
            result[mode] = {
                "declared_denominator": len(mode_expected), "observed_unique_trials": len(observed),
                "unmeasured_trials": len(mode_expected) - len(observed), "successes": successes,
                "observed_failures": len(observed) - successes,
                "success_fraction": successes / len(mode_expected) if len(observed) == len(mode_expected) and mode_expected else None,
                "observed_success_fraction": successes / len(observed) if observed else None,
                "integrity_failures": sum(score.get("integrity_valid") is not True for score in observed),
                "incomplete_trials": sum(score.get("execution_complete") is not True for score in observed),
                "failure_classes": dict(Counter(code for score in observed for code in score.get("failure_classes", []))),
                "final_distance_cells": metric("final_distance_cells"),
                "final_distance_over_leg_length": metric("final_distance_over_leg_length"),
                "purposeful_displacement_cells": metric("purposeful_displacement_cells"),
                "purposeful_displacement_over_leg_length": metric("purposeful_displacement_over_leg_length"),
                "measured_contact_fraction": metric("measured_contact_fraction"),
                "horizontal_velocity_reversals": metric("horizontal_velocity_reversals"),
                "angular_velocity_reversals": metric("angular_velocity_reversals"),
                "first_sustained_arrival_tick": metric("first_sustained_arrival_tick"),
                "admitted_action_envelope_violations": sum(value.get("admitted_action_envelope_violations", 0) for value in metric_rows),
                "retained_tick_receipts": sum(value.get("confirmed_base_ticks", 0) for value in metric_rows),
            }
        return result

    gains, regressions, equal_pass, equal_fail = [], [], 0, 0
    pairs = 0
    for body in audit["body_ids"]:
        for scenario in audit["scenario_ids"]:
            for seed in audit["seeds"]:
                left, right = valid.get((body, scenario, seed, modes[0])), valid.get((body, scenario, seed, modes[1]))
                if left is None or right is None:
                    continue
                pairs += 1
                baseline, candidate = accepted(left), accepted(right)
                identity = {"body_id": body, "scenario_id": scenario, "seed": seed}
                if candidate and not baseline:
                    gains.append(identity)
                elif baseline and not candidate:
                    regressions.append(identity)
                elif candidate:
                    equal_pass += 1
                else:
                    equal_fail += 1
    return {"schema": "embodied-control-summary/v1", "evidence_kind": "mathematical_fixture",
            "official_final": False, "disposition": "Experimental / Draft / HOLD",
            "manifest_sha256": sha256_json(manifest), "expected_trials": len(expected),
            "observed_known_score_rows": len(all_scores), "unique_admissible_score_rows": len(valid),
            "complete_denominator": not missing and not duplicates and not unknown,
            "duplicate_trial_keys": [list(key) for key in sorted(duplicates)],
            "missing_or_duplicate_trial_keys": [list(key) for key in sorted(missing)],
            "unexpected_score_rows": unknown,
            "failed_trial_keys": [list(key) for key, score in sorted(valid.items()) if not accepted(score)],
            "methods": group(lambda key: True),
            "by_seed": {str(seed): group(lambda key, seed=seed: key[2] == seed) for seed in audit["seeds"]},
            "by_body": {body: group(lambda key, body=body: key[0] == body) for body in audit["body_ids"]},
            "by_scenario": {scenario: group(lambda key, scenario=scenario: key[1] == scenario) for scenario in audit["scenario_ids"]},
            "matched_pairs": {"declared_pairs": audit["paired_cases"], "observed_pairs": pairs,
                              "missing_pairs": audit["paired_cases"] - pairs,
                              "candidate_gains": gains, "candidate_regressions": regressions,
                              "both_succeed": equal_pass, "both_fail": equal_fail},
            "limits": ["All families and all seeds are public development; no withheld generalization claim.",
                       "Impossible-wall and all early failures remain in the declared denominator.",
                       "Missing or duplicate trials are unmeasured, never zero cost or selected successes.",
                       "This aggregates independent fixture witnesses and does not confer physical-host or learning admission."]}
