"""Finite, immutable public-development campaigns; no learning or host IO.

Every run has an exact source identity, prospective reservations, complete
failure retention and a terminal hash inventory. Neither local completion nor
hosted CPU conformance supplies independent scientific admission.
© 2026 techrote. All rights reserved.
"""
from __future__ import annotations

from datetime import datetime, timezone
import gzip
import hashlib
import io
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import time
from typing import Callable, Mapping, Any

from nca.contracts import ContractError, canonical_json, sha256_json, strict_json_loads
from .qualification import (
    CampaignStopped, DevelopmentBudget, load_public_manifest, run_campaign,
    score_control_trial, summarize_control_scores, validate_control_manifest,
)

CONTROL_BUDGET = {
    "schema": "embodied-control-budget/v1",
    "evidence_kind": "mathematical_fixture",
    "max_trials": 252,
    "reserved_ticks_per_trial": 900,
    "max_reserved_ticks": 226800,
    "max_policy_decisions": 37800,
    "max_elapsed_seconds": 900.0,
    "max_rss_bytes": 1073741824,
    "max_output_bytes": 134217728,
    "terminal_reserve_bytes": 1048576,
    "workers": 1,
    "physical_host_calls": 0,
    "optimizer_updates": 0,
    "publication": "one deterministic-mtime gzip full trace per trial; all outcomes retained",
    "reservation": "fsynced full trial horizon before invocation, no refunds or automatic retries",
    "guard": "before and after each bounded 900-tick trial and publication; no continuous watchdog claim",
}


def exact_source() -> dict[str, Any]:
    """Read the actual clean checkout and hash the relevant source closure."""
    root = Path(__file__).resolve().parents[3]
    def git(*args):
        return subprocess.check_output(["git", "-C", str(root), *args], text=True,
                                       stderr=subprocess.DEVNULL).strip()
    if Path(git("rev-parse", "--show-toplevel")).resolve() != root:
        raise ContractError("embodied_source", "installed source must be the identified checkout")
    dirty = git("status", "--porcelain", "--untracked-files=normal")
    if dirty:
        raise ContractError("embodied_source", "campaign requires a clean committed source tree")
    paths = git("ls-files", "src/nca/embodied", "src/nca/ik", "src/nca/contracts.py",
                "src/nca/controllers/morphology/core.py", "configs/embodied",
                "tools/embodied_ci.py", ".github/workflows/embodied-development.yml").splitlines()
    files = {name: hashlib.sha256((root / name).read_bytes()).hexdigest() for name in paths}
    return {"commit": git("rev-parse", "HEAD"), "tree": git("rev-parse", "HEAD^{tree}"),
            "clean": True, "files_sha256": files, "closure_sha256": sha256_json(files),
            "github_run_id": os.environ.get("GITHUB_RUN_ID"),
            "github_run_attempt": os.environ.get("GITHUB_RUN_ATTEMPT")}


def load_control_manifest(path: str | Path) -> dict[str, Any]:
    manifest = strict_json_loads(Path(path).read_bytes())
    if (manifest.get("schema") != "embodied-control-development/v1"
            or manifest.get("evidence_kind") != "mathematical_fixture"):
        raise ContractError("embodied_control_manifest", "versioned public fixture manifest required")
    if (len(manifest["bodies"]) != 6 or len(manifest["scenarios"]) != 7
            or manifest["seed_protocol"]["seeds"] != [3907, 3911, 3917]
            or manifest["comparison"]["controllers"] != ["fixed_nominal", "morphology_conditioned"]
            or manifest["protocol"]["duration_ticks"] != 900):
        raise ContractError("embodied_control_manifest", "frozen case and denominator contract changed")
    return manifest


def environment() -> dict[str, Any]:
    processor = platform.processor()
    if sys.platform.startswith("linux"):
        try:
            for line in Path("/proc/cpuinfo").read_text().splitlines():
                if line.startswith("model name"):
                    processor = line.split(":", 1)[1].strip()
                    break
        except OSError:
            pass
    return {"python": platform.python_version(), "implementation": platform.python_implementation(),
            "platform": platform.platform(), "machine": platform.machine(), "processor": processor,
            "logical_cpus": os.cpu_count(), "workers": 1, "device": "CPU",
            "torch_imported": "torch" in sys.modules, "numpy_imported": "numpy" in sys.modules}


def _write(path: Path, payload: bytes, budget: DevelopmentBudget, *, terminal=False):
    budget.claim_bytes(len(payload), terminal=terminal)
    with path.open("xb") as stream:
        stream.write(payload)
        stream.flush()
        os.fsync(stream.fileno())
    return {"sha256": hashlib.sha256(payload).hexdigest(), "bytes": len(payload)}


def _json_write(path, value, budget, *, terminal=False):
    return _write(path, (canonical_json(value) + "\n").encode("utf-8"), budget, terminal=terminal)


def _record_latency(groups, mode, seed, request_ns, trial):
    for key in (mode, f"{mode}:seed:{seed}"):
        group = groups.setdefault(key, {"policy": [], "fixture_step": [], "whole_request": []})
        group["policy"].extend(row["latency_ns"] for row in trial["decisions"])
        group["fixture_step"].extend(trial["owner_step_latency_ns"])
        group["whole_request"].append(request_ns)


def _latency_report(groups):
    from .qualification import _percentiles
    return {"unit": "nanoseconds", "groups": {
        key: {name: _percentiles(values) for name, values in group.items()}
        for key, group in sorted(groups.items())},
        "policy_boundary": "controller step plus final source guard; constructor is in whole request",
        "fixture_step_boundary": "owner action validation and reduced-order integration",
        "whole_request_boundary": "selection, construction, all steps, cleanup and trace hash"}


def run_control_campaign(manifest: Mapping[str, Any], output_dir: str | Path, *,
                         source_identity: Mapping[str, Any],
                         cancelled: Callable[[], bool] = lambda: False) -> dict[str, Any]:
    """Run all frozen pairs serially; any interrupted attempt remains immutable."""
    from .fixture import run_control_trial
    for key in ("commit", "tree"):
        value = source_identity.get(key)
        if not isinstance(value, str) or len(value) != 40 or any(c not in "0123456789abcdef" for c in value):
            raise ContractError("embodied_source", "exact commit and tree required")
    if source_identity.get("clean") is not True:
        raise ContractError("embodied_source", "clean source required")
    validate_control_manifest(manifest)
    # Validate full versioned case totals even when called independently of CLI.
    bodies, scenarios = manifest["bodies"], manifest["scenarios"]
    seeds, modes = manifest["seed_protocol"]["seeds"], manifest["comparison"]["controllers"]
    if (len(bodies), len(scenarios), tuple(seeds), tuple(modes)) != (
            6, 7, (3907, 3911, 3917), ("fixed_nominal", "morphology_conditioned")):
        raise ContractError("embodied_control_manifest", "frozen trial denominator changed")
    if manifest["protocol"]["duration_ticks"] != CONTROL_BUDGET["reserved_ticks_per_trial"]:
        raise ContractError("embodied_control_manifest", "trial horizon differs from resource reservation")
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=False)
    budget = DevelopmentBudget(
        max_calls=CONTROL_BUDGET["max_trials"], max_seconds=CONTROL_BUDGET["max_elapsed_seconds"],
        max_bytes=CONTROL_BUDGET["max_output_bytes"], max_rss_bytes=CONTROL_BUDGET["max_rss_bytes"],
        terminal_reserve_bytes=CONTROL_BUDGET["terminal_reserve_bytes"], cancelled=cancelled,
    )
    inventory = {}
    declaration = {"schema": "embodied-control-declaration/v1", "official_final": False,
        "evidence_kind": "mathematical_fixture", "disposition": "Experimental / Draft / HOLD",
        "source": dict(source_identity), "manifest": dict(manifest),
        "manifest_sha256": sha256_json(manifest), "budget": CONTROL_BUDGET,
        "created_utc": datetime.now(timezone.utc).isoformat(), "environment": environment(),
        "external_admission_supplied": False, "controller_order": "rotate by paired-case index"}
    inventory["declaration.json"] = _json_write(output / "declaration.json", declaration, budget)
    scores, failure, ticks, decisions = [], None, 0, 0
    latencies = {}
    reserved_ticks = 0
    with (output / "reservations.jsonl").open("xb") as reservations, \
            (output / "rows.jsonl").open("xb") as rows, \
            (output / "failures.jsonl").open("xb") as failures:
        def append(stream, value):
            data = (canonical_json(value) + "\n").encode("utf-8")
            budget.claim_bytes(len(data))
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        try:
            case_index = 0
            for body in bodies:
                for scenario in scenarios:
                    for seed in seeds:
                        order = modes if case_index % 2 == 0 else list(reversed(modes))
                        case_index += 1
                        for mode in order:
                            budget.claim_call()
                            reserved_ticks += CONTROL_BUDGET["reserved_ticks_per_trial"]
                            if reserved_ticks > CONTROL_BUDGET["max_reserved_ticks"]:
                                raise CampaignStopped("tick_reservation_ceiling")
                            case_id = f"{body['id']}--{scenario['id']}--{seed}--{mode}"
                            append(reservations, {"event": "trial_reserved_no_refund",
                                "sequence": budget.calls, "case_id": case_id,
                                "reserved_ticks": CONTROL_BUDGET["reserved_ticks_per_trial"]})
                            started = time.perf_counter_ns()
                            trial = run_control_trial(manifest, body["id"], scenario["id"], seed, mode)
                            elapsed = time.perf_counter_ns() - started
                            pending_stop = None
                            try:
                                budget.check()
                            except CampaignStopped as exc:
                                pending_stop = exc
                            ticks += trial["completed_ticks"]
                            decisions += len(trial["decisions"])
                            if decisions > CONTROL_BUDGET["max_policy_decisions"]:
                                pending_stop = CampaignStopped("decision_ceiling")
                            score = score_control_trial(trial, manifest)
                            name = f"{budget.calls:03d}-{case_id}.json.gz"
                            packed = gzip.compress(canonical_json(trial).encode("utf-8"), mtime=0)
                            inventory[name] = _write(output / name, packed, budget)
                            row = {"case_id": case_id, "reservation_sequence": budget.calls,
                                "trial_file": name, "trial_sha256": inventory[name]["sha256"],
                                "trace_sha256": trial["physical_trace_sha256"], "score": score,
                                "whole_request_ns": elapsed, "completed_ticks": trial["completed_ticks"],
                                "policy_decisions": len(trial["decisions"])}
                            row["row_sha256"] = sha256_json(row)
                            append(rows, row)
                            if not score["success"]:
                                append(failures, row)
                            scores.append(row)
                            _record_latency(latencies, mode, seed, elapsed, trial)
                            if pending_stop is not None:
                                raise pending_stop
                            budget.check()
        except (CampaignStopped, KeyboardInterrupt) as exc:
            failure = exc.code if isinstance(exc, CampaignStopped) else "keyboard_interrupt"
        except Exception as exc:
            failure = type(exc).__name__ + ":" + str(exc)[:200]
    for name in ("reservations.jsonl", "rows.jsonl", "failures.jsonl"):
        data = (output / name).read_bytes()
        inventory[name] = {"sha256": hashlib.sha256(data).hexdigest(), "bytes": len(data)}
    outcomes = summarize_control_scores(scores, manifest)
    complete = (failure is None and len(scores) == CONTROL_BUDGET["max_trials"]
                and outcomes["complete_denominator"])
    if not complete and failure is None:
        failure = "incomplete_denominator"
    summary = {"schema": "embodied-control-campaign/v1", "evidence_kind": "mathematical_fixture",
        "official_final": False, "disposition": "Experimental / Draft / HOLD",
        "source": dict(source_identity), "manifest_sha256": sha256_json(manifest),
        "environment": declaration["environment"], "execution_complete": complete,
        "failure": failure, "completed_trials": len(scores), "expected_trials": 252,
        "reserved_ticks_no_refund": reserved_ticks, "completed_fixture_ticks": ticks,
        "policy_decisions": decisions, "physical_host_calls": 0, "optimizer_updates": 0,
        "budget": {**budget.telemetry(), "counter_unit": "control_trial_invocations"},
        "latency": _latency_report(latencies), "outcomes": outcomes}
    inventory["summary.json"] = _json_write(output / "summary.json", summary, budget, terminal=True)
    index = {"schema": "embodied-artifact-index/v1", "execution_complete": complete,
             "official_final": False, "files": inventory}
    index_meta = _json_write(output / "artifacts.json", index, budget, terminal=True)
    _json_write(output / "terminal.json", {
        "schema": "embodied-control-terminal/v1", "execution_complete": complete,
        "publication_complete": True, "official_final": False,
        "summary_sha256": inventory["summary.json"]["sha256"],
        "artifact_index_sha256": index_meta["sha256"],
        "budget_before_terminal_write": budget.telemetry(),
    }, budget, terminal=True)
    return summary


def verify_artifacts(directory: str | Path, *, require_source_match: bool = True) -> dict[str, Any]:
    """Read-only inventory, reservation and independent-outcome replay.

    This recomputes public witnesses, never candidate inference, and refuses
    incomplete completion claims even if a caller rehashes a shortened record.
    """
    path = Path(directory)
    if path.is_symlink() or not path.is_dir():
        raise ContractError("embodied_audit", "regular evidence directory required")
    terminal = strict_json_loads((path / "terminal.json").read_bytes())
    index_bytes = (path / "artifacts.json").read_bytes()
    index = strict_json_loads(index_bytes)
    if (terminal.get("publication_complete") is not True
            or terminal.get("official_final") is not False
            or hashlib.sha256(index_bytes).hexdigest() != terminal["artifact_index_sha256"]):
        raise ContractError("embodied_audit", "terminal or artifact index binding mismatch")
    expected = set(index["files"]) | {"artifacts.json", "terminal.json"}
    if {p.name for p in path.iterdir()} != expected:
        raise ContractError("embodied_audit", "missing or unexpected inventory member")
    for name, meta in index["files"].items():
        member = path / name
        if Path(name).name != name or member.is_symlink() or not member.is_file():
            raise ContractError("embodied_audit", "nonregular or unsafe inventory member")
        data = member.read_bytes()
        if len(data) != meta["bytes"] or hashlib.sha256(data).hexdigest() != meta["sha256"]:
            raise ContractError("embodied_audit", "artifact bytes do not match inventory")
    summary_data = (path / "summary.json").read_bytes()
    if hashlib.sha256(summary_data).hexdigest() != terminal["summary_sha256"]:
        raise ContractError("embodied_audit", "summary binding mismatch")
    summary = strict_json_loads(summary_data)
    declaration = strict_json_loads((path / "declaration.json").read_bytes())
    if (summary["source"] != declaration["source"]
            or summary["manifest_sha256"] != sha256_json(declaration["manifest"])
            or summary["manifest_sha256"] != declaration["manifest_sha256"]
            or terminal["execution_complete"] != summary["execution_complete"]
            or index["execution_complete"] != summary["execution_complete"]
            or summary.get("official_final") is not False or index.get("official_final") is not False
            or declaration.get("official_final") is not False
            or declaration["evidence_kind"] != summary["evidence_kind"]
            or summary["execution_complete"] and summary["failure"] is not None):
        raise ContractError("embodied_audit", "source, manifest or completion mismatch")
    source = summary["source"]
    if (source.get("clean") is not True or any(
            not isinstance(source.get(key), str) or len(source[key]) != 40
            or any(c not in "0123456789abcdef" for c in source[key]) for key in ("commit", "tree"))):
        raise ContractError("embodied_audit", "invalid source identity")
    if source.get("closure_sha256") != sha256_json(source.get("files_sha256", {})):
        raise ContractError("embodied_audit", "source closure digest mismatch")
    verifier_source = exact_source() if require_source_match else None
    if verifier_source is not None and verifier_source["closure_sha256"] != source["closure_sha256"]:
        raise ContractError("embodied_audit", "verifier executable source differs from recorded closure")
    def lines(name):
        return [strict_json_loads(line) for line in (path / name).read_bytes().splitlines()]
    rows = lines("rows.jsonl")
    for row in rows:
        unsigned = dict(row)
        digest_value = unsigned.pop("row_sha256")
        if sha256_json(unsigned) != digest_value:
            raise ContractError("embodied_audit", "row digest mismatch")
    reservations = lines("reservations.jsonl")
    control = summary["evidence_kind"] == "mathematical_fixture"
    event = "trial_reserved_no_refund" if control else "call_reserved_no_refund"
    claims = [row for row in reservations if row.get("event") == event]
    sequence_key = "sequence" if control else "reservation_sequence"
    if [row[sequence_key] for row in claims] != list(range(1, len(claims) + 1)):
        raise ContractError("embodied_audit", "noncontiguous prospective reservations")
    if len(claims) != summary["budget"]["policy_calls_consumed"]:
        raise ContractError("embodied_audit", "reserved-call total differs from retained ledger")
    claims_by_sequence = {row[sequence_key]: row for row in claims}
    consumed_sequences = set()
    for row in rows:
        sequence = row["reservation_sequence"]
        claim = claims_by_sequence.get(sequence)
        if sequence in consumed_sequences or claim is None or claim["case_id"] != row["case_id"]:
            raise ContractError("embodied_audit", "duplicate or unmatched invocation receipt")
        if not control and (claim["method"] != row["method"] or claim.get("warmup_index") is not None):
            raise ContractError("embodied_audit", "geometry method or warmup reservation differs")
        consumed_sequences.add(sequence)
    manifest = declaration["manifest"]
    recomputed_latency = {}
    if control:
        expected_keys = {
            f"{body['id']}--{scenario['id']}--{seed}--{mode}"
            for body in manifest["bodies"] for scenario in manifest["scenarios"]
            for seed in manifest["seed_protocol"]["seeds"] for mode in manifest["comparison"]["controllers"]
        }
        seen = set()
        for row in rows:
            if row["case_id"] not in expected_keys or row["case_id"] in seen:
                raise ContractError("embodied_audit", "unknown or duplicate control trial")
            seen.add(row["case_id"])
            claim = claims_by_sequence[row["reservation_sequence"]]
            if claim["reserved_ticks"] != 900:
                raise ContractError("embodied_audit", "full trial horizon was not reserved")
            name = row["trial_file"]
            if name not in index["files"] or Path(name).name != name:
                raise ContractError("embodied_audit", "trial is outside bound inventory")
            packed = (path / name).read_bytes()
            if hashlib.sha256(packed).hexdigest() != row["trial_sha256"]:
                raise ContractError("embodied_audit", "control row and trial disagree")
            with gzip.GzipFile(fileobj=io.BytesIO(packed), mode="rb") as stream:
                uncompressed = stream.read(32*1024*1024 + 1)
            trial = strict_json_loads(uncompressed, max_bytes=32*1024*1024)
            identity = f"{trial['body']['id']}--{trial['scenario_id']}--{trial['seed']}--{trial['mode']}"
            from .fixture import FixtureScenario
            declared_scenario = next(item for item in manifest["scenarios"] if item["id"] == trial["scenario_id"])
            if canonical_json(trial["scenario"]) != canonical_json(FixtureScenario.from_dict(declared_scenario).to_dict()):
                raise ContractError("embodied_audit", "trial scenario differs from frozen normalized scenario")
            if (identity != row["case_id"] or trial["manifest_sha256"] != summary["manifest_sha256"]
                    or trial["physical_trace_sha256"] != row["trace_sha256"]
                    or row["completed_ticks"] != trial["completed_ticks"]
                    or row["policy_decisions"] != len(trial["decisions"])):
                raise ContractError("embodied_audit", "trial identity, trace or counter binding mismatch")
            _record_latency(recomputed_latency, trial["mode"], trial["seed"], row["whole_request_ns"], trial)
            if (sha256_json(trial["trace"]) != row["trace_sha256"]
                    or canonical_json(score_control_trial(trial, manifest)) != canonical_json(row["score"])):
                raise ContractError("embodied_audit", "independent control outcome replay disagrees")
        if (len(rows) != summary["completed_trials"]
                or summary["expected_trials"] != len(expected_keys)
                or summary["reserved_ticks_no_refund"] != len(claims) * 900
                or summary["execution_complete"] and (seen != expected_keys or len(claims) != 252)):
            raise ContractError("embodied_audit", "control denominator mismatch")
        if (summary["completed_fixture_ticks"] != sum(row["completed_ticks"] for row in rows)
                or summary["policy_decisions"] != sum(row["policy_decisions"] for row in rows)
                or len(claims) > CONTROL_BUDGET["max_trials"]
                or summary["policy_decisions"] > CONTROL_BUDGET["max_policy_decisions"]):
            raise ContractError("embodied_audit", "actual control consumption differs or exceeds ceiling")
        if canonical_json(lines("failures.jsonl")) != canonical_json([row for row in rows if not row["score"]["success"]]):
            raise ContractError("embodied_audit", "control failure retention differs")
        if canonical_json(_latency_report(recomputed_latency)) != canonical_json(summary["latency"]):
            raise ContractError("embodied_audit", "control latency replay differs")
        if canonical_json(summarize_control_scores(rows, manifest)) != canonical_json(summary["outcomes"]):
            raise ContractError("embodied_audit", "control aggregate mismatch")
    else:
        from .qualification import generate_cases, summarize_rows, score_output, coarse_grid_witness
        generated = generate_cases(manifest)
        selected = generated if declaration["case_limit"] is None else generated[:declaration["case_limit"]]
        cases = {case.case_id: case for case in selected}
        expected_keys = {(case.case_id, method) for case in selected for method in manifest["methods"]}
        seen = set()
        grid_cache = {}
        for row in rows:
            key = (row["case_id"], row["method"])
            if key not in expected_keys or key in seen:
                raise ContractError("embodied_audit", "unknown or duplicate geometry request")
            case = cases[row["case_id"]]
            if (row["input_sha256"] != sha256_json(case.inputs.to_dict())
                    or (row["seed"], row["family"], row["partition"], row["category"]) !=
                       (case.seed, case.family, case.partition, case.category)):
                raise ContractError("embodied_audit", "geometry input or family label mismatch")
            seen.add(key)
            if case.case_id not in grid_cache:
                grid_cache[case.case_id] = (
                    coarse_grid_witness(case, manifest["projection_grid_points_per_joint"])
                    if case.category == "workspace-probe" and
                    case.index % manifest["projection_grid_subset_stride"] == 0 else None)
            grid = grid_cache[case.case_id]
            if canonical_json(grid) != canonical_json(row["grid_witness"]):
                raise ContractError("embodied_audit", "independent coarse grid differs")
            score = score_output(case, row["output"],
                tolerance_cells=manifest["known_feasible_tolerance_cells"],
                consistency_tolerance_cells=manifest["independent_fk_tolerance_cells"], grid=grid)
            if canonical_json(score) != canonical_json(row["score"]):
                raise ContractError("embodied_audit", "geometry outcome replay disagrees")
        warmups = [row for row in reservations if row.get("event") == "warmup_completed"]
        expected_warmups = {(method, index) for method in manifest["methods"]
                            for index in range(manifest["timing_warmup_calls_per_method"])}
        found_warmups = set()
        for row in warmups:
            key = row["method"], row["index"]
            claim = claims_by_sequence.get(row["reservation_sequence"])
            if (key in found_warmups or key not in expected_warmups or claim is None
                    or claim["method"] != row["method"] or claim["warmup_index"] != row["index"]
                    or row["reservation_sequence"] in consumed_sequences):
                raise ContractError("embodied_audit", "warmup reservation mismatch")
            found_warmups.add(key)
            consumed_sequences.add(row["reservation_sequence"])
        if (len(rows) != summary["completed_rows"] or summary["expected_rows"] != len(expected_keys)
                or len(claims) > manifest["max_policy_calls"]
                or summary["execution_complete"] and (
                    seen != expected_keys or found_warmups != expected_warmups
                    or len(claims) != len(expected_keys) + len(expected_warmups))):
            raise ContractError("embodied_audit", "geometry denominator mismatch")
        expected_failures = [{"case": cases[row["case_id"]].to_dict(), "row": row}
                             for row in rows if row["score"]["failures"]]
        if canonical_json(lines("failures.jsonl")) != canonical_json(expected_failures):
            raise ContractError("embodied_audit", "geometry failure retention differs")
        if canonical_json(summarize_rows(rows)) != canonical_json(summary["methods"]):
            raise ContractError("embodied_audit", "geometry aggregate mismatch")
        for seed in manifest["seed_ids"]:
            computed = summarize_rows(row for row in rows if row["seed"] == seed)
            if canonical_json(computed) != canonical_json(summary["by_seed"][str(seed)]):
                raise ContractError("embodied_audit", "seed aggregate mismatch")
        for family in manifest["families"]:
            computed = summarize_rows(row for row in rows if row["family"] == family["id"])
            if canonical_json(computed) != canonical_json(summary["by_family"][family["id"]]):
                raise ContractError("embodied_audit", "family aggregate mismatch")
        from .qualification import _percentiles
        by_case = {}
        for row in rows:
            by_case.setdefault(row["case_id"], {})[row["method"]] = row
        paired, adverse = [], []
        for case_id, methods in by_case.items():
            candidate, comparator = methods.get(manifest["methods"][0]), methods.get(manifest["methods"][3])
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
        tolerance = manifest["known_feasible_tolerance_cells"]
        comparison = {"pairs": len(paired), "strict_improvements": sum(v > tolerance for v in paired),
            "ties_within_tolerance": sum(abs(v) <= tolerance for v in paired),
            "regressions": sum(v < -tolerance for v in paired),
            "clamp_minus_candidate_error_cells": _percentiles(paired), "all_adverse_pairs": adverse}
        if canonical_json(comparison) != canonical_json(summary["matched_candidate_vs_clamp"]):
            raise ContractError("embodied_audit", "paired comparison or adverse-case accounting differs")
    return {"verified": True, "policy_invocations": 0, "row_count": len(rows),
            "file_count": len(expected), "execution_complete": summary["execution_complete"],
            "source_commit": summary["source"]["commit"],
            "verifier_source": verifier_source, "official_final": False}
