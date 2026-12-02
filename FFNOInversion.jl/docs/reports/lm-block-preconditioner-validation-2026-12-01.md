# Krylov LM block preconditioner validation — 1 December 2026

This report records the earlier whole-column implementation (`a8cd97a`) and its
integration with main. The newer spatial control-grid tiling is described in the
[spatial-block validation report](lm-spatial-block-validation-2026-12-01.md).

## Change

Krylov LM now defaults to a block-diagonal curvature preconditioner. All variables and
depth nodes at a spatial control column share a block, capped at 64 controls by default.
Different spatial control grids form separate families. Five ten-node variables therefore
give 50-by-50 blocks, with estimated off-diagonal entries retained.

The existing analytic adjoint curvature probes are reused. Positive diagonal shrinkage
keeps each block SPD with few probes, and compact Woodbury inverse factors avoid dense
block storage. Active-bound controls are excluded from the inverse. Block setup and
application are threaded, with no added MPI collectives or GPU derivative calls.
The full coupled normal operator, damping diagonal and acceptance objective are unchanged.
`preconditioner = "diagonal"` selects the previous scalar Jacobi path. Dense LM retains
its direct solve. Zero curvature probes use identity curvature and scalar preconditioning.

See [the implementation equations and resource controls](../matrix-free-lm.md#preconditioning-and-resource-controls).

## Validation

- `test/lm_block_preconditioner.jl`: **52 checks passed**, including exact comparison
  against explicit SPD block inverses, mixed-grid grouping, block splitting, active-bound
  elimination, scalar compatibility and option validation. On a manufactured correlated
  block, block-preconditioned CG takes one iteration and fewer iterations than Jacobi.
- `LM_VALIDATION_LINEAR_SOLVER=krylov scripts/validate_analytic_lm_mpi.jl`: **passed**
  on Hyades17, two Julia threads per MPI rank. One-rank and four-rank four-iteration fits,
  and a one-rank checkpoint resumed on four ranks, agree in parameters, objective and
  damping within the existing strict tolerances. All finish at objective
  `2.029371497022519e-5`.
- `test/lm_block_large_map_worker.jl`: **passed** on Hyades17 with 32 Julia threads,
  252-by-252 control columns and 3,175,200 controls. It verifies 63,504 blocks of 50,
  positive finite inverse application, agreement with an explicit first-block solve and
  bounded storage. Complete preconditioner storage is **107,071,392 bytes** per rank.
  First-call setup took 1.037 s and application 0.403 s, including compilation; these are
  not steady-state timings. No atmosphere or neural network is allocated in this check.
- Full `Pkg.test()` on Hyades20 with 48 threads: **passed**, exit code 0, including
  the matrix-free LM integration/restart tests and the new 52-check preconditioner set.
- Technical and physics LaTeX manuals: both PDFs rebuilt successfully.
- `git diff --check`: passed.

The full suite uses `source ~/loadgcc.sh`, `CXX=g++ CC=gcc`, and
`OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1`. An initial attempt omitted the explicit
compiler overrides and stopped in an existing Wittmann library test with a missing
`libhcoll.so.1`; the new block tests had passed. The corrected run uses the documented
compiler settings.

Shared validation logs are under
`/mn/stornext/d9/data/harshm/ffnoml_data/analysis/lm_block_preconditioner_20261201/`.
MPI and storage checks use the resolved package-test environment copied into `env/` there.
No Olivia access or GPU use was needed.

## Integration with current main

The branch was combined with main commit `5fd7e21`, which contains adaptive GPU batching
and column-height forward inputs. Runtime sources and LaTeX sources merged without
conflicts. The two generated PDF manuals conflicted and were rebuilt from the combined
LaTeX text. This integration was prepared in a separate checkout; the running FALC
experiment continues to use its original `a8cd97a` source.

- Combined Python CPU backend/service/derivative/height tests: **28 passed**.
- Mocked launcher regression: **1 passed**, without Slurm, GPU or Olivia access.
- Combined MPI topology/restart validation: **passed**, exit code 0; one-rank,
  four-rank and cross-topology resumed runs agree at objective `2.029371497022519e-5`.
- Combined full Julia package regression suite: **passed**, exit code 0, on
  Hyades20 with 48 threads, including both block-preconditioner and column-height tests.
- Both merged PDF manuals rebuilt successfully; no unresolved Git conflicts remain.

Integration logs:
`/mn/stornext/d9/data/harshm/ffnoml_data/analysis/lm_block_merge_validation_20261201/`.

## Limits

These are stochastic block estimates, not exact per-column Jacobian blocks. Two probes
give a low-rank estimate, so physical-inversion CG improvements must be measured against
Jacobi using identical inputs, probes and tolerances. The manufactured CG test is a
correctness and capability check, not evidence of faster solar inversions.
