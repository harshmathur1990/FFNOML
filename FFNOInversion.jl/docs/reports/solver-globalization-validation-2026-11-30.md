# Solver globalization and reference validation — 30 November 2026

## Scope

Changes are on `solver-globalization`, based on `88d37d3`. CPU validation uses Hyades14 with
`loadgcc.sh`, `CXX=g++`, Julia 1.12.3 and two Julia threads. Production-network experiments use
Eagle7 with `loadnvidia.sh`, four Julia threads and two T4 GPU service ranks per experiment.
No Olivia access was performed. Olivia requires explicit approval, recorded before access in
`/mn/stornext/d9/data/harshm/data/ffnoml/analysis/olivia_actions.md`, with each access logged.

## Changes

- A preconditioned direction is scaled as a whole to an initial displacement of at most
  `preconditioner_max_step` in scaled controls (default 1; `Inf` disables). Projection can only
  reduce that displacement. The curvature floor bounds an inverse-diagonal ratio, not a step ratio.
- Armijo requires a finite, strictly descending **projected displacement**. Projection can turn
  an initially descending direction into an ascending one; those trials skip the forward model.
- Failed preconditioned searches retain the diagonal, clear the history and try an independent
  unscaled projected gradient. They do not repeat the expensive probes at the same state.
- Probing checks forward budgets and soft stops between probes. Logs distinguish raw data,
  approximate regularization and floored curvature, and report the floored fraction.
- Regularization curvature restores the controls on failure and applies full-field clamp masks
  consistently with the production pullback. Hermite control penalties are not generally quadratic.
- Small objective changes and small steps stop as **stagnation**, with `converged=false`.
  The projected-gradient criterion is required for convergence. Old checkpoints whose objective
  or step stalls were marked converged are reassessed on restart.
- Step logs include actual decrease, gradient pairing, unit-metric gradient mapping, physical
  step sizes, bound fractions and accepted/rejected secant pairs. The mapping is a diagnostic;
  its magnitude depends on the chosen control scaling.

## Validation checks

- `scripts/validate_phase6_mpi.jl` passed on Hyades15 after the stop-priority correction:
  one/four-rank parity and one-to-four-rank checkpoint restart, ending at iteration 8 with
  objective `5.170931249714725e-10` and `PHASE6_MPI_TOPOLOGY_RESTART_OK`.
- The standalone flat-node diagnostic ran successfully and reproduced the values below.
- All three Eagle7 jobs (reachable target, RH observations, linear-node derivative check)
  exited successfully. Their numeric tables and manifests are retained under benchmark results.
- The regression suite initially caught a stationary-start optimization overriding stop-file
  and deadline reasons. The early stationarity check now respects those stop requests and
  skips probes when a stop is pending. The original expectations were retained.
- New analytic Jacobian/LM tests pass 22 checks, including independent directional checks,
  cross-column responses, multiple regularization residual shapes and checkpoint equivalence.
- TOML solver selection, the production execution route with a controlled FSDP protocol fixture,
  HDF5 solver metadata and finish-from-checkpoint pass six checks. The fixture verifies plumbing;
  it is not a GPU accuracy test.
- Native Wittmann hydrogen AD passes 13 checks against unchanged native values and independent
  directional oracles. Mesh tests pass 42 + 198 + 34 checks; Muspel population-cap tests pass 31.
- Analytic LM one/four-rank parity and one-to-four-rank restart pass on Hyades16, ending at
  `1.9714056574016042e-5` with `ANALYTIC_LM_MPI_TOPOLOGY_RESTART_OK`.

## Real-network analytic LM smoke test

The current H/Ca zaug networks, FALC geometry, fixed population mesh and all 50 controls ran
on Eagle7 with the new analytic adjoint-row backend. Twelve active spectral residuals were
retained across the configured spectral cube to bound validation cost; other weights were
zero, and regularization was disabled for an exactly reachable control-generated target.
This is a full Jacobian of that active objective, not a benchmark of the full RH objective.

| Quantity | Result |
| --- | ---: |
| Initial data objective | 124.5021663701 |
| After first accepted step | 10.7959641559 |
| After second accepted step | 0.0191837008 |
| Actual/predicted ratios | 1.00132, 0.99857 |
| Full atmosphere forward evaluations | 5 |
| Analytic Jacobian assemblies / adjoint rows | 2 / 24 |
| LM timed section | 76.14 s |

The forward count excludes the FFNO forward work internal to reverse-mode differentiation;
24 adjoints are substantial work, not free probes. No finite differences assemble either
Jacobian. Independent finite-difference **validation** runs separately before the solver.
The smoke test stops at its two-iteration budget with `converged=false`. It does not establish
atmospheric recovery or large-map performance.

Per-variable directional checks at the flat Hermite start retain weak-variable discrepancies.
In particular, the vturb adjoint pairing is about -0.000983 while central differences range
from 0.146 to 0.012 as the step shrinks from 0.01 to 0.001. These checks do not validate a
classical smooth Jacobian at that start. The limiter limitation and small float32 signals
must be resolved or controlled for quantitative weak-variable studies; successful global
step acceptance alone is insufficient evidence. Results and input hashes are retained under
`benchmarks/results/analytic-lm-self-smoke-20261130-v2/`.

## Reference experiment

`scripts/compare_global_solvers.jl` compares plain L-BFGS, capped diagonal L-BFGS and a dense,
globally accepted damped Gauss–Newton/LM reference. It supports one Julia rank and at most 128
controls. It is a diagnostic, not a production solver for millions of controls. The Jacobian
includes every data residual and every regularization residual; their squared norm is checked
against the production objective. Rejected damping trials reuse the Jacobian.

Both targets use the actual H/Ca zaug checkpoints and the existing joint FALC factory/configuration:
`falc_halpha_inv/inversion_stic10_reg01_haca_precond.toml`, 50 controls (ten nodes for each of
T, vx, vy, vz, vturb), fixed 452-height population mesh and configured Hermite nodes.
Every method starts from the same controls. The self target is synthesized from an explicit
control vector, displaced by `0.2 sin(i)` in scaled controls, and has regularization disabled.
Its exact target vector is checked to reproduce zero data misfit before fitting.
The observations target retains RH spectra and the configured regularization strength 0.1.

These are three-iteration smoke comparisons. Equal iteration counts are not equal compute;
forward counts include L-BFGS gradient-forward and probe calls, while wall times include
adjoints and communication. Startup, directional checks and final reporting evaluations are
outside the method timings. Shared-node load and first-use compilation affect wall times.

RH results (total objective starts at 971.370334):

| Method | Total | Data | Regularization | Forward calls | Seconds |
| --- | ---: | ---: | ---: | ---: | ---: |
| Plain L-BFGS | 856.202779 | 186.368665 | 669.834113 | 17 | 28.37 |
| Diagonal L-BFGS | 750.187959 | 165.610796 | 584.577164 | 11 | 33.84 |
| Global LM reference | 787.603032 | 245.448028 | 542.155005 | 310 | 179.90 |

LM accepted all three global steps, with actual/predicted ratios 1.028, 0.909 and 0.989.
Large model residuals therefore do not by themselves justify discarding global LM. This
experiment does not establish a convergence-rate advantage, atmosphere accuracy, or scalable
cost advantage. The initial full-residual Jacobian singular values span about 42.74 to
0.000628; that spectrum includes regularization and finite-difference noise, and is not a
measurement of data-only information or proof of physical identifiability.

Reachable-target results (data objective starts at 118.184172; regularization is zero):

| Method | Final data objective | Forward calls | Seconds |
| --- | ---: | ---: | ---: |
| Plain L-BFGS | 1.65540603 | 18 | 31.96 |
| Diagonal L-BFGS | 3.39180998 | 11 | 34.95 |
| Global LM reference | 0.00094696 | 310 | 199.32 |

LM accepted all three global steps, with ratios 0.999, 0.983 and 1.017. This establishes that
the global reference can make substantial progress on an exactly reachable control-generated
target, unlike the discarded per-column acceptance experiments. It does not establish recovery
of the generating atmosphere, success at a tighter tolerance, or performance at equal compute.
The RMS distance to the generating control vector in scaled units is 0.14175 initially,
0.13714 for plain L-BFGS, 0.16142 for diagonal L-BFGS and 0.13970 for LM. Thus LM's very
good spectral fit has not recovered the target controls; spectrum error alone is insufficient.
The initial flat-node directional mismatch affects the interpretation of both the adjoint
gradient and a finite-difference linearization near branch changes.

## Derivative limitation at flat Hermite nodes

The harmonic-mean limiter in STiC Hermite interpolation changes branch at zero adjacent
slopes. At an exactly flat node profile, the implemented branch pullback is not a derivative
for every joint direction. This is an interpolation nonsmoothness, independently of network
roundoff or equilibrium physics.

Reproduce with `scripts/check_flat_node_derivative.jl`. Ten zero-valued nodes over log tau
[-8, 1.5], 96 output depths, a sinusoidal node direction and cosine output cotangent give:

| Step | Pullback pairing | Central directional difference | Relative mismatch |
| --- | ---: | ---: | ---: |
| 0.01 | 6.4344081831 | 6.5771241983 | 2.1699% |
| 0.001 | 6.4344081831 | 6.5771241983 | 2.1699% |
| 0.0001 | 6.4344081831 | 6.5771241983 | 2.1699% |

This uses only Float64 node interpolation, without an atmosphere, FFNO, GPU or EOS. No
single linear gradient can capture all joint directions at such a point. A temperature-dominated
whole-gradient cosine can conceal weak-variable discrepancies.

For the real RH objective at the initial configured node profile, per-variable directional
mismatches across steps 0.01, 0.003 and 0.001 are: T 0.55–0.84%, vx 7.77–10.76%, vy
0.58–8.10%, vz 1.51–7.28%, vturb 2.99–3.41%. The reachable-target checks also show
step-dependent weak-variable discrepancies. These combine limiter behavior, other discrete
branches and float32/network effects; they cannot all be assigned to the limiter alone.
Default interpolation and the production physics have not been changed.

A separate linear-node diagnostic keeps the networks, mesh and spectra but changes the node
parameterization, so it is not a same-objective solver comparison. At step 0.01, its relative
errors are T 1.61%, vx 3.06%, vy 1.19%, vz 0.46%, vturb 0.116%. At step 0.003, vturb is
within 0.0051%, while shrinking to 0.001 increases vy/vz errors to 14–15%. Thus linear nodes
remove the known limiter issue but do not remove all end-to-end discrepancies; smaller
finite-difference steps are not automatically more accurate through float32 populations.

## Follow-up decisions

### Analytic Jacobian and selectable LM

`[solver] method = "lm"` selects globally coupled LM; `method = "lbfgs"` retains the
existing solver. The dense backend assembles complete analytic residual Jacobian rows through
an arbitrary-spectrum adjoint seed at one recorded forward state. The Krylov backend applies
the same complete residual derivative and transpose without forming J or JᵀJ; residuals remain
distributed. `linear_solver = "auto"` selects Krylov above the dense control limit.

Both backends use one global normal problem, bound projection, damping retries and total
actual/predicted decrease. Checkpoints retain accepted controls, backend, damping and objective
patience. A partial dense matrix or interrupted inner solve never implies convergence.

The H/Ca Muspel path replaces cell-local numerical opacity derivatives with analytic
interpolant derivatives and forward AD of broadening/continuum formulas. Mesh extension
pullbacks use forward AD and analytic EOS-interpolant derivatives. Native Wittmann hydrogen
AD is implemented in the sibling WittBifrostEOS repository, with
`WittDifferentialContext` and `hydrogen_with_derivatives`. FFNO currently uses that local
source checkout. Its partition functions, tolerances and abundances are retained; primal
hydrogen is checked against the active synthesis EOS. HSEMHS's existing adjoint is paired with a new recorded column-HSE tangent for Krylov.

LM rejects unsupported derivative backends rather than falling back to finite differences.
Opaque Wittmann Kurucz opacities are not yet supported by this path; NLTE hydrogen analytic
derivatives currently require states inside the table. Fixed population meshes are required.
AD remains conditional on active branches, including the flat-node limitation above.

Dense LM is limited to 256 controls and 1 GB for J by default. Krylov LM has no dense
control-count guard and has passed an opt-in manufactured 252 × 252 / 3,175,200-control
CPU storage test. This is not a full-network solar validation. See the
[matrix-free implementation](../matrix-free-lm.md) and
[matrix-free validation report](matrix-free-lm-validation-2026-11-30.md) for supported
modes, product checks, actual network/crop results and remaining limitations.

The earlier tables in this report are the initial finite-difference **reference** comparison,
before the analytic opacity update. They must not be reported as timings of the new analytic
LM backend. The analytic H/Ca run uses a bounded active-residual subset as a smoke test.

### Recommended sequence

1. Check weak-variable derivatives individually, including non-flat starts and several
   perturbation sizes, before spending on a new production solver or adjusting the floor.
2. Evaluate an explicitly selectable smooth node basis separately from STiC Hermite. Validate
   its gradients, bounded full fields and spectral/atmosphere behavior before choosing defaults.
   A tiny arbitrary slope perturbation avoids some exact ties but does not establish smoothness.
3. Extend reachable-target runs to a fixed forward/adjoint budget and several targets/starts.
   Track parameter error as well as spectrum fit; a zero-residual target can still be degenerate.
4. Revisit global matrix-free Gauss–Newton/trust-region methods only after end-to-end tangent
   products and derivative consistency are validated. Dense finite differences do not scale.
5. On a Bifrost crop, compare progress per wall time and per forward/adjoint call, per-variable
   motion, core/wing residuals, raw curvature and floored fractions. Choose an explicit floor
   and step cap, and test that failed searches do not initiate another probe batch.
6. Any production-scale Olivia validation remains separate and requires explicit permission
   and the approval/access log. No large-scale performance claim follows from these tests.

Benchmark CSVs, control summaries and input hashes are under
`benchmarks/results/solver-globalization-{rh,self,linear-check}-20261130*`.
