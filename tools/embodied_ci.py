#!/usr/bin/env python3
"""Exact-source CPU-only embodied development and downloadable evidence."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import traceback

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from nca.contracts import canonical_json, sha256_json
from nca.embodied.campaign import (
    exact_source, load_control_manifest, run_control_campaign, verify_artifacts,
)
from nca.embodied.qualification import load_public_manifest, run_campaign
from nca.embodied.__main__ import parser as diagnostic_parser, inspect_target


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args(argv)
    output = args.output.resolve()
    if output.is_relative_to(ROOT):
        raise SystemExit("Evidence destination must be outside the source checkout")
    output.mkdir(parents=True, exist_ok=False)
    report = {"schema": "embodied-hosted-development/v1", "official_final": False,
              "disposition": "Experimental / Draft / HOLD", "source": None,
              "software_tests_passed": False, "geometry": None, "control": None,
              "failure": None, "new_candidate_physical_host_calls": 0, "optimizer_updates": 0}
    try:
        report["source"] = exact_source()
        process = subprocess.run(
            [sys.executable, "-B", "-m", "unittest", "discover", "-s", "tests",
             "-p", "test_embodied*.py", "-v"],
            cwd=ROOT, capture_output=True, text=True, encoding="utf-8", errors="replace",
            env={**os.environ, "PYTHONPATH": str(ROOT / "src"), "PYTHONDONTWRITEBYTECODE": "1"},
        )
        log = (process.stdout + process.stderr).replace(str(ROOT), "<checkout>").replace(str(output), "<evidence>")
        (output / "software-tests.log").write_text(log, encoding="utf-8")
        report["software_tests_passed"] = process.returncode == 0
        print(log)
        if process.returncode:
            raise RuntimeError("embodied_unit_tests_failed")
        for label, argv in (
            ("feasible", ["inspect", "--lengths", "4", "1", "--target", "3", "1"]),
            ("projected", ["inspect", "--lengths", "4", "1", "--target", "20", "20"]),
            ("runner", ["inspect", "--runner", "--target", "4.6", "9.0"]),
        ):
            sample = inspect_target(diagnostic_parser().parse_args(argv))
            (output / f"inspect-{label}.json").write_text(canonical_json(sample)+"\n", encoding="utf-8")
        report["geometry"] = run_campaign(
            load_public_manifest(ROOT / "configs/embodied/public-development-v1.json"),
            output / "geometry", source_identity=report["source"])
        report["geometry_audit"] = verify_artifacts(output / "geometry")
        report["control"] = run_control_campaign(
            load_control_manifest(ROOT / "configs/embodied/control-development-v1.json"),
            output / "control", source_identity=report["source"])
        report["control_audit"] = verify_artifacts(output / "control")
        if not report["geometry"]["execution_complete"] or not report["control"]["execution_complete"]:
            raise RuntimeError("public_development_execution_incomplete")
    except Exception as exc:
        report["failure"] = type(exc).__name__ + ":" + str(exc)[:300]
        detail = traceback.format_exc().replace(str(ROOT), "<checkout>").replace(str(output), "<evidence>")
        (output / "execution-failure.log").write_text(detail, encoding="utf-8")
        print(detail)
    report_bytes = (canonical_json(report)+"\n").encode("utf-8")
    (output / "report.json").write_bytes(report_bytes)
    inventory = {}
    for path in sorted(output.rglob("*")):
        if path.is_file():
            data = path.read_bytes()
            inventory[path.relative_to(output).as_posix()] = {
                "sha256": hashlib.sha256(data).hexdigest(), "bytes": len(data)}
    (output / "delivery-index.json").write_text(canonical_json({
        "schema": "embodied-delivery-index/v1", "source": report["source"], "files": inventory,
        "report_sha256": hashlib.sha256(report_bytes).hexdigest(), "official_final": False,
        "complete": report["failure"] is None,
    })+"\n", encoding="utf-8")
    print("EMBODIED_DEVELOPMENT_REPORT " + canonical_json({
        "source": report["source"]["commit"] if report["source"] else None,
        "tree": report["source"]["tree"] if report["source"] else None,
        "software_tests_passed": report["software_tests_passed"], "failure": report["failure"],
        "geometry_complete": bool(report["geometry"] and report["geometry"]["execution_complete"]),
        "control_complete": bool(report["control"] and report["control"]["execution_complete"]),
        "geometry_methods": report["geometry"]["methods"] if report["geometry"] else None,
        "control_outcomes": report["control"]["outcomes"] if report["control"] else None,
        "report_sha256": hashlib.sha256(report_bytes).hexdigest(), "official_final": False,
    }))
    return 0 if report["failure"] is None else 1


if __name__ == "__main__":
    raise SystemExit(main())
