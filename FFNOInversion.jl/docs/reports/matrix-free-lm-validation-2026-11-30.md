# Matrix-free analytic LM validation — 30 November 2026

## Requested configuration and implementation

The target is 252 × 252 independent control columns, ten nodes each in temperature, vx,
vy, vz and vturb: **3,175,200 scaled controls**. The prepared configuration is
[`configs/bifrost_252_matrix_free_lm.toml`](../../configs/bifrost_252_matrix_free_lm.toml).
Its full joint H/Ca observation and initial-atmosphere paths exist in the shared data directory.
It uses LTE column HSE on log tau, a fixed cubic population mesh and globally coupled Krylov LM.

`method = "lm", linear_solver = "krylov", jacobian = "analytic"` applies `Jv` and `Jᵀw`
without allocating J or JᵀJ. The objective is the squared norm of whitened data residuals
divided by sqrt(Nactive), plus individual normalized regularization residuals. The operator
is `2JᵀJ + λD` on a fixed free-control subspace. Controls/Krylov vectors are replicated;
atmospheric and residual work is distributed. Control dot products count one copy, while
residual dot products sum rank-owned contributions. One global actual/predicted decrease
decides each entire atmospheric step.

The complete tangent includes the recorded HSEMHS column solve, global pressure alignment
and height gauge, moving cubic mesh knots/query heights, deep/corona extensions, FFNO forward
AD, analytic Muspel/continuum/hydrogen primitives, formal-solver substeps, PSFs and exact
regularization/halo transposes. No finite differences are used by either production LM backend.
Independent finite differences remain validation oracles only.

The implementation spans the FFNO source, a new `HSEMHS/src/Tangent.jl` and the native
hydrogen AD API in WittBifrostEOS. The project currently references the two sibling source
checkouts. Existing unrelated HSEMHS working-tree changes were preserved. Published dependency
revisions still need to be pinned before distributing this as a standalone release.

## Product, solver and MPI checks

- Manufactured coupled residuals: 14 checks pass. `Jv`, `Jᵀw`, gradient and Gram products
  agree with the complete dense analytic Jacobian, CG agrees with a direct solve, and global
  LM improves the objective. Checkpoint restart and automatic large-control dispatch also pass.
- Recorded HSE tangent: 36 serial checks pass across log-tau/column-mass modes, pressure
  alignment enabled/disabled, temperature and magnetic directions, and all eight output fields.
  The same 36 checks also pass on each of four MPI ranks, including global alignment and
  height-gauge contributions.
- Matrix-free LM one/four-rank parity and one-to-four-rank checkpoint restart pass, with final
  manufactured objective `2.0293715016989214e-5` and
  `ANALYTIC_LM_MPI_TOPOLOGY_RESTART_OK backend=krylov`.
- Dense analytic LM, configuration/execution/HDF5/finish, native hydrogen AD and mesh/opacity
  checks are documented in the [solver validation report](solver-globalization-validation-2026-11-30.md).

## Requested-size storage check

`test/matrix_free_large_map_worker.jl` ran on Hyades14, two Julia threads, using a 95-depth,
252 × 252 atmosphere and all 3,175,200 controls. It deliberately uses manufactured population
and equilibrium models with three spectral samples, not the real solar networks or observations.

| Measurement | Result |
| --- | ---: |
| Initial objective | 192.6543753919894 |
| After one accepted global step | 4.8448229610954973e-8 |
| Inner CG iterations | 1 |
| JVP / adjoint actions | 2 / 2 |
| Process wall time, including startup/compilation | 67.92 s |
| Peak resident memory | 5,333,964 KiB (about 5.09 GiB) |

This verifies the control-count/storage path and a global step without a dense Jacobian.
It does not predict the real networks' memory, communication, convergence or solar accuracy.
The three-sample manufactured problem is much easier than the physical inverse problem.

## Real H/Ca per-pixel check

Eagle7, four Julia threads, two T4 GPU service ranks: a 5 × 5 FALC atmosphere with ten nodes
for every variable **in every pixel**, giving 1,250 controls and all 5,050 H/Ca spectral residuals.
The target is exactly control-generated; regularization is disabled for this test.

| Measurement | Result |
| --- | ---: |
| JVP/VJP transpose relative error | 6.583122002672425e-7 |
| Initial objective | 65.89887031199312 |
| After first / second accepted step | 22.982731723891746 / 7.647731680900284 |
| Actual/predicted decrease ratios | 1.00320 / 0.98932 |
| Timed solver section | 63.38 s |
| Full forward / JVP / adjoint actions | 5 / 10 / 14 |

Both inner solves were deliberately capped at four CG iterations (relative linear residual
about 0.50 and 0.49). Their truncated steps passed the global acceptance test. The run ends
at its two-outer-iteration budget with `converged=false`; this is not proof of atmospheric
recovery or a converged inversion. The separate transpose check and startup are outside the
timed solver section. Forward counts exclude network-forward work internal to AD actions.

Raw CSVs, controls and input hashes are under
`benchmarks/results/matrix-free-lm-per-pixel-20261130/`. This process loaded an earlier
diagnostic label that said `analytic_adjoint`; its recorded `linear_solver = "krylov"` and
JVP/action counts identify the actual matrix-free backend. The label is corrected in source.

## Real Bifrost observation check

A 21 × 21 crop used all 22,050 per-pixel controls and all 89,082 H/Ca spectral residuals,
with the actual MULTI3D observations and vertical regularization enabled. Eagle7 ran four
Julia threads and two GPU service ranks. This is an observation-fit test, not a self-generated target.

| Measurement | Result |
| --- | ---: |
| JVP/VJP transpose relative error | 1.1724797092283084e-5 |
| Initial objective | 369.17915695976546 |
| After one accepted global step | 236.45456708895182 |
| Final data / regularization terms | 235.90402029316672 / 0.5505467957850912 |
| Actual/predicted decrease ratio | 1.0755730498238163 |
| Timed solver section | 410.48 s |
| Full forward / JVP / adjoint actions | 3 / 5 / 7 |

The inner solve was capped at four CG iterations and the outer solve at one iteration.
The run correctly reports `converged=false`, `termination=maximum_iterations`. Raw metrics
and provenance are in `benchmarks/results/matrix-free-lm-bifrost-crop21-20261130/`.
The separate transpose check is outside the timed solver section. This short run establishes
physical-data progress, not convergence, parameter recovery or a performance comparison with L-BFGS.

The full-size configuration preflight also succeeded: the observation dataset has Julia shape
`(1, 202, 252, 252)` and the initial temperature dataset `(252, 252, 96)` before the configured
Python-storage-order conversion. All five control maps specify ten nodes and 252 × 252 pixels.

## Limits and next production validation

The supported large-map path currently requires log-tau or column-mass column HSE, a fixed
population mesh and analytic opacity backends. Native-z HSE tangents and inclined native-z
footprint tangents are not implemented for Krylov. Opaque Wittmann Kurucz opacities are
rejected. Analytic NLTE hydrogen currently requires table-interior states. These exclusions
do not affect the prepared LTE/log-tau H/Ca configuration.

Flat Hermite nodes, median ties and other nonsmooth switches yield a selected branch
linearization; there is no classical derivative valid in every direction there. Default
interpolation remains unchanged. Transpose consistency verifies that forward/reverse actions
match, not that an ill-posed inversion recovers unique atmospheric parameters. Weak-variable
directional discrepancies and finite-precision effects remain relevant.

No real 252 × 252 solar inversion has been run as part of this validation. A production run
must measure physical-data progress, peak CPU/GPU memory and communication at fixed GPU
topology. No Olivia access was performed. Access or execution there requires explicit
approval recorded before access in
`/mn/stornext/d9/data/harshm/ffnoml_data/analysis/olivia_actions.md`, with each access logged.
