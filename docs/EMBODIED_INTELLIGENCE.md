---
title: Opt-in embodied intelligence development
kind: guide
summary: CPU geometry, morphology-conditioned fixture control, replay diagnostics and the preserved physical admission boundary.
owns: [embodied.operations]
verified: 2026-12-08
---

# Opt-in embodied intelligence development

This is the executable candidate for
[issue 89](https://github.com/techrote/neural-cyber-automata/issues/89) and
[Draft PR 90](https://github.com/techrote/neural-cyber-automata/pull/90).
Disposition: **Experimental / Draft / HOLD**. Existing authored controls,
accepted wire contracts and production defaults remain unchanged.

The [evidence report](evidence/2026-12-08-embodied-intelligence.md) separates
generated geometry, reduced-order mathematical control, routine repository
conformance and the missing physical qualification. The
[authority decision](decisions/2026-12-08-embodied-intelligence.md) preserves
every historical no-go and unopened allocation.

## What is implemented

| Component | Callable surface | Responsibility |
|---|---|---|
| Morphology and observation contract | `nca.embodied.contracts` | Finite body descriptors, source identity, measured/unknown contacts, exclusive leases and cancellation |
| Two-link geometry | `GuardedTwoLink.solve` | Both inverse branches, hard limits, singular cases, constrained projection and guarded optional proposals |
| Existing IK contract adapter | `GuardedIKAdapter.solve_with_diagnostics` | Source-bound Runner requests, exact delta envelopes and independent unchanged contract FK |
| Adaptive authored controller | `MorphologyController.step` | Posture, grounded approach, obstacle anticipation, airborne trim, recovery and settling |
| Mathematical plant | `ReducedOrderFixture` | Owns integration, contacts, admitted force/torque, impulses and terminal retirement |
| Host mapping preview | `HostContractPreview` | Existing semantic mappings and lifetime checks; no physical dispatch authority |
| Independent qualification | `qualification` and `campaign` | Frozen cases, independent FK/outcomes, budgets, full receipts and read-only replay |
| Diagnostic CLI | `python -m nca.embodied` | Inspect geometry, compare methods, run public fixtures and verify artifacts |

No neural model or optimizer is required. A supplied joint proposal must pass
finite-shape, limit, branch/step and original-target residual guards; otherwise
the analytic path is used and the intervention is counted. Ordinary campaign
rows supply no learned proposal, so their fallback count is zero. Negative
software fixtures exercise rejected proposals and accepted bounded proposals.

## CPU setup and first diagnostic

Use Python 3.11 or newer and Git. Hosted evidence uses CPython 3.12.10.
The embodied lane uses the standard library; it imports neither Torch nor
NumPy. Run from a clean checkout and put experiment outputs outside it.

```bash
git clone --branch renaissance/embodied-intelligence-001 https://github.com/techrote/neural-cyber-automata.git
cd neural-cyber-automata
PYTHONPATH=src python -B -m nca.embodied inspect --lengths 4 1 --target 3 1
```

PowerShell:

```powershell
git clone --branch renaissance/embodied-intelligence-001 https://github.com/techrote/neural-cyber-automata.git
cd neural-cyber-automata
$env:PYTHONPATH = 'src'
$env:PYTHONDONTWRITEBYTECODE = '1'
python -B -m nca.embodied inspect --lengths 4 1 --target 3 1
```

The JSON contains morphology, versioned normalized features, original target,
candidate output, existing analytic/DLS references, independent endpoint,
constraint violations, projection reason and contribution/fallback accounting.
Distances are game cells; angles are clockwise radians in a world with positive
Y downward. A world target may be supplied with `--world-root X Y ANGLE`.

An explicitly unreachable target keeps its error:

```bash
PYTHONPATH=src python -B -m nca.embodied inspect --lengths 4 1 --target 20 20
```

A joint-limit example demonstrates why solving an unrestricted problem and
clipping its joints can produce a poor endpoint:

```bash
PYTHONPATH=src python -B -m nca.embodied inspect --lengths 1 1 --lower 0 -0.7853981633974483 --upper 0.7853981633974483 0.7853981633974483 --target 0 2
```

The accepted nominal Runner descriptor is available through `--runner`.
It is a source-derived geometry contract, not a measurement of a live actor.

## Geometry behavior and arithmetic confidence

The solver reduces the accepted planar anchors and joint zeros to two rotated
vectors. It enumerates both analytic inverse branches and angle representatives
inside the requested closed box. If an exact endpoint is unavailable, it checks
the box edges and the interior aligned/folded singular loci. Nearest-current and
optional posture tie-breaking preserve branch continuity where the geometry
admits a continuum. Coarse independent grids are falsification witnesses; they
do not constitute a formal proof of global optimality.

No reachable domain is silently enlarged. Collapsed boxes remain supported;
malformed, unsupported and nonfinite inputs are explicit. A projected bounded
pose remains available, together with error to the original target.

The first public campaign exposed one arithmetic-boundary solved claim. The
correction retains the same pose and raw residual but reserves 64 binary64 ulps
at coordinate/anchor operand scale before asserting a tolerance pass. The
reported `roundoff_allowance_cells` is an engineering allowance, not a formal
platform-`libm` guarantee. Numerically ambiguous results remain `projected`;
uncertain feasibility is `unknown`, not invented joint-limit infeasibility.

The frozen `IKResult` wire contract separately requires `solved` exactly when
its own recomputed nominal residual meets the requested tolerance. The adapter
preserves that rule and the bounded pose. Call `solve_with_diagnostics` to
inspect the stronger confidence distinction; the reason explicitly records a
legacy nominal pass without certified roundoff confidence. Plain wire
`solve().status` is not an arithmetic certificate or physical arrival claim.

## Full public development campaigns

```bash
PYTHONDONTWRITEBYTECODE=1 python -B tools/embodied_ci.py --output ../embodied-evidence-001
PYTHONPATH=src python -B -m nca.embodied verify ../embodied-evidence-001/geometry
PYTHONPATH=src python -B -m nca.embodied verify ../embodied-evidence-001/control
```

PowerShell uses the same commands after setting the two environment variables
above. An output directory must be new: attempts cannot overwrite old evidence.

The runner records exact commit/tree, a relevant source-file closure, runtime
and CPU, manifest hashes, all seeds, reservations, every outcome and failures.
It executes focused software tests, both complete campaigns and independent
artifact replay. A nonzero exit denotes software/integrity/resource failure;
a completed campaign may still contain adverse behavioral results.

| Public campaign | Inventory per invocation | Finite development ceilings |
|---|---|---|
| Geometry v1 | 1,920 targets; four methods; 7,680 scored calls plus 16 warmups | 7,696 calls; 600 s; 1 GiB sampled RSS; 64 MiB output |
| Control v1 | Six bodies; seven scenarios; three seeds; two methods; 252 trials | 226,800 prospectively reserved base ticks; 900 s; 1 GiB sampled RSS; 128 MiB output |

Each operating-system job is a separately accounted invocation. Reproductions
of the same identities do not add new independent evidence. Public
development/stress strata are open; mirrored families are related and are not
claimed as a fresh withheld partition.

Resource checks occur before and after each bounded call/trial in one process.
They are not a continuous process-tree watchdog and do not admit a physical or
learning allocation. Whole-trial reservations are fsynced before execution and
never refunded. Cancellation retains a completed returned trace before stopping.
A terminal receipt and matching inventory hashes are required for completeness.

Replay validates source closure, file inventory, bounded decompression, original
case identities, all reservations, seeds, retained rows and outcomes without
invoking the policy again. It rejects missing/duplicate cases, fabricated
success advisories, unmeasured contact claims, changed source, orphan files and
changed summaries. Verify original artifacts at their execution source; a later
source correction is a different candidate even when manifests are unchanged.

## Control trace and limits

One diagnostic trial, without a claim of full-suite qualification:

```bash
PYTHONPATH=src python -B -m nca.embodied control-trial --body heavy_tall --scenario flat_forward --seed 3907 --mode morphology_conditioned --output ../heavy-tall-trial.json.gz
```

The controller uses the same state machine, cadence, observations and actual
actuation caps in both modes. Only its feedback mechanics change: the nominal
mode uses frozen nominal mass/inertia/COM/length; the candidate uses the current
descriptor. Arrival is independently scored from 60 consecutive final base
ticks satisfying position, speed, angle, angular-speed and measured-contact
requirements. Controller phase and arrival advisory have no outcome authority.

The plant is a reduced-order COM/attitude system with compliant support,
friction, gravity, bounded gyro/traction and explicit impulses. It is not
Rapier or an articulated foot/joint simulator. Foot-placement targets are
logged proposals and are **not actuated**. The first campaign retains 764/18,548
supported candidate proposals outside even an unconstrained two-link annulus;
these cannot support a claim of feasible planted feet. Full joint limits,
collision, contact friction cones and real actuator mapping remain unqualified.

## Physical handoff and admission

`HostContractPreview` validates existing source-bound semantic mappings for
Jev, Astra, Monowheel and Ripper, with single-use, lifecycle and lease checks.
It refuses conversion of the fixture's uncalibrated force/torque into host
actions. The controller rejects observations labelled as real-host evidence;
changing that label is not admission. State, contacts and successful arrival
remain owned by the physical host.

Existing routine host conformance remains executable through
[the pinned-host workflow](../.github/workflows/host.yml) and
[4LY bridge conformance](../.github/workflows/flight-bridge-conformance.yml).
Their exact setup/test commands qualify existing accepted contracts. They do
not dispatch this new controller. No truthful new physical experiment command
exists until its actuator mapping and allocation are admitted.

The [future admission packet](evidence/embodied-intelligence-001/future-admission.json)
lists the missing exact-source review, actual-host morphology/actuator mapping,
resource enforcement, owner allocation, independent custody where applicable,
and unopened qualification protocol. It supplies none of those approvals.
Specialist review and public fixture success do not satisfy external admission.
