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
hydrogen AD API in WittBifrostEOS. Validation initially used the two sibling source
checkouts; the project now pins the published dependency revisions. Existing unrelated HSEMHS
working-tree changes were preserved and excluded from those commits.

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

## Batched GPU service with CPU MPI on Hyades

The batched service now supports analytic JVP/VJP and advertises `BATCHED_AD`. Its derivatives
stream complete FFT planes and independent vertical columns; weighted normalization includes
whole-volume moment derivatives. Reverse mode checkpoints block boundaries and recomputes one
block with batch-local GPU graphs. The vertical Fourier period is selected from the whole cube,
including when only a subset of columns exceeds the reference height range.

The real 21 × 21 observation fit was repeated on idle Hyades21 with **eight CPU MPI ranks,
sixteen Julia threads per rank** (128 configured computational threads on 64 physical cores),
and the service on Eagle7 GPUs 2 and 3. Both GPU batch dimensions were two. All 22,050 controls,
89,082 H/Ca spectral residuals, and the configured regularization were retained.

| Measurement | Result |
| --- | ---: |
| Initial total objective | 369.1795353862702 |
| After one accepted global step | 254.94002199838548 |
| Final data chi-squared | 254.3733490779688 |
| Final regularization | 0.5666729204166767 |
| Total objective decrease | 30.94% |
| Actual/predicted decrease ratio | 1.0592713242296659 |
| Inner CG iterations / relative residual | 2 / 0.5133373800833495 |
| Solver forward / JVP / adjoint actions | 3 / 3 / 4 |
| Logged peak summed Julia rank RSS | 28.1 GB |
| Logged GPU peak allocation | about 0.4 GB per GPU |

The inner solve was deliberately truncated at two iterations and the outer solve at one.
`termination=maximum_iterations`, `converged=false` is correct. Forward-action counts exclude
the factory's initial population prediction and the final output evaluation. The CPU profile
inside a normal-operator action showed waiting for the GPU service; allocating more CPU threads
does not eliminate streamed GPU derivative cost. This is an integration and progress check,
not a throughput comparison or a converged atmospheric inversion.

Raw compact results are in `benchmarks/results/batched-lm-bifrost-crop21-20261130/`.
The checkpoint, synthesis, atmosphere and runtime logs are under the ignored
`outputs/batched_lm_hyades21/` directory. The first run's generic execution capability tag still
said `fsdp_distributed_h_slab`, because both services share a Julia client type; the actual
service handshake and requests establish `BATCHED_AD`. Subsequent output provenance records
the backend/device count explicitly and uses `batched_whole_volume` for this route.

Regression evidence added for this route:

- Whole-network AD reference comparisons pass on CPU and two GPUs, with two batch shapes,
  feature and height VJPs, fixed-height JVPs, transpose pairing and scratch cleanup.
- Forced memory-limit subdivision preserves both derivative actions.
- Cross-host CPU control startup, internal timeout and recovery pass on Hyades14/15:
  `MPI_GPU_STATUS_TIMEOUT_RECOVERY_OK ranks=2`. An MPI barrier completes endpoint distribution
  before root waits for TCP peers; the initial cross-host attempt stalled without that barrier.
- The full FFNOInversion suite passes on Hyades18 with 72 threads. The earlier full suite
  on Hyades17 also passed. Native EOS tests pass 417 core, 13 derivative and six concurrent
  compiler/cache checks. The cache uses unique staging directories and atomic library publication.
- The complete HSEMHS runner also exits successfully on Hyades15, including all eleven MPI
  subprocess launches over two, three, four and six ranks. No test failure markers occur.
  Existing unrelated HSEMHS working-tree edits were preserved; only the new tangent, module
  include/export and API documentation were committed for this integration.
- Focused checks after the output-provenance update pass seven service-capability/provenance
  assertions, four production-backend assertions and 24 executable input/output assertions.
- The full Python suite reports one failure and seven errors, reproduced on base revision
  `88d37d3`: stale atomic-training checkpoint tests, missing `compute_line_source_function_batched` and
  `ZScaleBucketBatchSampler`, and the forced-expand validation-baseline assertion. No new
  failure was introduced by the batched derivative changes; these unrelated failures remain.
- The login submission preflight explicitly calls `Pkg.instantiate` with `allow_build=false`;
  native package build hooks remain inside the allocated accelerator initializer. The focused
  environment/submission regressions pass 86 checks after this guard was added.

Launch instructions and memory estimates are in [hyades-batched-lm.md](../hyades-batched-lm.md).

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

No completed real 252 × 252 solar inversion has been established by this validation. A production run
must measure physical-data progress, peak CPU/GPU memory and communication at fixed GPU
topology. All scientific validation above ran on Hyades/Eagle7. Subsequent explicit user approval
authorized preparation and submission of one H-alpha-only Olivia LM run; login preparation
accesses are logged. The user subsequently required passing regressions and their own merge
before submission. No unmerged checkout will be deployed. An additional local full-map pilot
was cancelled before its first LM iteration when this workflow was clarified.
The three touched Julia packages' full runners have now completed successfully. No Olivia job
has been submitted; submission awaits the user's merge of the inversion branch.
Access or execution there requires explicit approval recorded before access in
`/mn/stornext/d9/data/harshm/data/ffnoml/analysis/olivia_actions.md`, with each access logged.
