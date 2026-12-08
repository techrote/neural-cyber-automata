"""Command-line diagnostics for the opt-in public embodied development lane."""
from __future__ import annotations
import argparse
import gzip
import json
import math
from pathlib import Path
import sys

from nca.contracts import ContractError, canonical_json, sha256_json
from nca.ik.kinematics import PlanarChain, PlanarJoint, chain_from_profile
from nca.ik.profiles import runner_right_sole_profile
from nca.ik.reference import analytic_two_link, solve_numeric
from .kinematics import GuardedTwoLink, world_to_root
from .qualification import independent_endpoint, load_public_manifest, score_control_trial


def parser():
    result = argparse.ArgumentParser(prog="python -m nca.embodied",
        description="Opt-in CPU development diagnostics; no host, training or protected data.")
    commands = result.add_subparsers(dest="command", required=True)
    inspect = commands.add_parser("inspect", help="compare one morphology/target against independent references")
    inspect.add_argument("--runner", action="store_true", help="use unchanged accepted nominal Runner descriptor")
    inspect.add_argument("--lengths", type=float, nargs=2, default=(10., 10.))
    inspect.add_argument("--lower", type=float, nargs=2, default=(-math.pi, -math.pi))
    inspect.add_argument("--upper", type=float, nargs=2, default=(math.pi, math.pi))
    inspect.add_argument("--zeros", type=float, nargs=2, default=(0., 0.))
    inspect.add_argument("--target", type=float, nargs=2, required=True)
    inspect.add_argument("--current", type=float, nargs=2, default=(0., 0.))
    inspect.add_argument("--proposal", type=float, nargs=2)
    inspect.add_argument("--posture", type=float, nargs=2)
    inspect.add_argument("--world-root", type=float, nargs=3, metavar=("X", "Y", "ANGLE"))
    inspect.add_argument("--tolerance", type=float, default=1e-6)
    for name, default in (
        ("geometry-campaign", "configs/embodied/public-development-v1.json"),
        ("control-campaign", "configs/embodied/control-development-v1.json"),
    ):
        command = commands.add_parser(name, help="run the complete frozen public development comparison")
        command.add_argument("--manifest", type=Path, default=Path(default))
        command.add_argument("--output", type=Path, required=True)
    trial = commands.add_parser("control-trial", help="one labelled mathematical fixture with full trace")
    trial.add_argument("--manifest", type=Path, default=Path("configs/embodied/control-development-v1.json"))
    trial.add_argument("--body", default="heavy_tall")
    trial.add_argument("--scenario", default="flat_forward")
    trial.add_argument("--seed", type=int, default=3907)
    trial.add_argument("--mode", choices=("fixed_nominal", "morphology_conditioned"), default="morphology_conditioned")
    trial.add_argument("--output", type=Path, required=True)
    verify = commands.add_parser("verify", help="read-only hashes, reservations and independent outcome replay")
    verify.add_argument("directory", type=Path)
    return result


def inspect_target(args):
    if args.runner:
        chain = chain_from_profile(runner_right_sole_profile())
    else:
        if any(not math.isfinite(v) or v <= 1e-12 for v in args.lengths):
            raise ContractError("embodied_lengths", "positive finite nondegenerate lengths required")
        chain = PlanarChain("cli-public-geometry", "root", (
            PlanarJoint("hip", "root", "upper", (0., 0.), (0., 0.), args.zeros[0], args.lower[0], args.upper[0]),
            PlanarJoint("knee", "upper", "lower", (args.lengths[0], 0.), (0., 0.),
                        args.zeros[1], args.lower[1], args.upper[1]),
        ), (args.lengths[1], 0.))
    target = tuple(args.target)
    if args.world_root is not None:
        target = world_to_root(target, args.world_root[:2], args.world_root[2])
    solver = GuardedTwoLink(chain, tolerance_cells=args.tolerance)
    result = solver.solve(target, tuple(args.current), proposal=args.proposal, posture=args.posture)
    analytic = analytic_two_link(chain, target, tuple(args.current))
    numerical = solve_numeric(chain, target, tuple(args.current))
    witness = None
    if result.configuration is not None:
        endpoint = independent_endpoint(chain, result.configuration)
        witness = {"point_root": endpoint, "original_target_error_cells": math.dist(endpoint, target),
                   "limit_violations": sum(not j.lower <= q <= j.upper
                                          for j, q in zip(chain.joints, result.configuration))}
    features = None if result.status == "invalid_input" else solver.encode(target, tuple(args.current)).to_dict()
    return {"schema": "embodied-inspector/v1", "evidence_kind": "nominal_geometry",
        "official_final": False, "physical_execution": False, "chain": chain.to_dict(),
        "target_root": target, "current": args.current, "feature_encoding": features,
        "candidate": result.to_dict(), "existing_analytic": analytic.to_dict(),
        "existing_dls": numerical.to_dict(), "independent_witness": witness,
        "limits": "Projection retains original target error. No collision, tracking, learned or physical claim."}


def main(argv=None):
    args = parser().parse_args(argv)
    try:
        if args.command == "inspect":
            output = inspect_target(args)
        else:
            from .campaign import exact_source, load_control_manifest, run_control_campaign, verify_artifacts
            if args.command == "verify":
                output = verify_artifacts(args.directory)
            elif args.command == "geometry-campaign":
                from .qualification import run_campaign
                output = run_campaign(load_public_manifest(args.manifest), args.output, source_identity=exact_source())
            elif args.command == "control-campaign":
                output = run_control_campaign(load_control_manifest(args.manifest), args.output,
                                              source_identity=exact_source())
            else:
                from .fixture import run_control_trial
                source = exact_source()
                manifest = load_control_manifest(args.manifest)
                trial = run_control_trial(manifest, args.body, args.scenario, args.seed, args.mode)
                score = score_control_trial(trial, manifest)
                record = {"scope": "single-public-development-trial", "source": source,
                          "official_final": False, "trial": trial, "score": score}
                data = gzip.compress(canonical_json(record).encode("utf-8"), mtime=0)
                if len(data) > 16*1024*1024:
                    raise ContractError("embodied_output", "single-trial output exceeds 16 MiB")
                with args.output.open("xb") as stream:
                    stream.write(data)
                output = {"evidence_kind": "mathematical_fixture", "official_final": False,
                          "score": score, "source": source,
                          "trace_sha256": trial["physical_trace_sha256"], "bytes": len(data)}
        print(json.dumps(output, sort_keys=True, indent=2, allow_nan=False))
        return 0 if output.get("execution_complete", True) else 2
    except (ContractError, OSError, ValueError) as exc:
        print(json.dumps({"error": getattr(exc, "code", type(exc).__name__),
                          "evidence_complete": False, "official_final": False}), file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
