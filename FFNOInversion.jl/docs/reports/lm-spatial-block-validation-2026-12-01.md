# Spatial block LM preconditioner validation — 1 December 2026

## Behaviour

The block shape was validated below as `[2,2,2]`. On 2 December the default changed
to `[7,7,7]` with `preconditioner_block_size = 2048`, and undivided dimensions are
balanced (see the last section).
Neighbouring x/y control columns and native-depth node planes form each tile.
All variable controls at these locations share the block. Its inverse therefore couples different columns and depth nodes.
The full normal operator continues to include couplings between tiles.

Depth planes use the sorted union of actual native coordinates across variables.
This handles unequal and descending node lists without assuming matching array
indices. Different horizontal control grids or native coordinate kinds form
separate families. These are logical control-grid tiles; log-tau tiles are not
geometrical cubes in metres. In the original `[2,2,2]` validation, edge tiles could be
smaller; since 2 December undivided dimensions are balanced instead.

Preflight validates the tile size without allocating a global parameter vector.
Oversized spatial tiles are rejected, rather than silently split. `[1,1,0]` restores
legacy whole-column blocks and their previous size-cap splitting. `[2,2,0]` groups
whole columns across a 2-by-2 patch; for five ten-node variables it needs a cap of 200.

The SPD curvature sketch, active-bound elimination and compact Woodbury solve are
retained. They use the existing analytic probes with no finite differences or added
GPU requests at a fixed probe budget. Control vectors are replicated, so tiles can
cross MPI atmosphere partitions without adding preconditioner collectives.

## Checks

- Spatial unit checks: **44 passed**, covering cross-column inverse entries,
  active bounds, tile edges, unequal/descending node lists, signed-zero native
  coordinates, coordinate-kind separation, parsing and the preflight size guard.
  The existing **52** block-inverse checks also passed.
- Full package regression: **passed** (`Pkg.test()`, exit code 0, no failures) on
  Hyades20, 48 threads, with `CXX=g++ CC=gcc OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1`.
- MPI: **passed** on the final exact-allocation source, exit code 0. One-rank,
  four-rank and cross-topology resumed runs agree at objective
  `2.0293714983554828e-5`.
- Full-map storage and inverse application: **passed**, 252-by-252 maps, five
  ten-node variables, **3,175,200 controls**, **79,380 blocks of 40 controls**.
  Complete preconditioner storage is **108,214,464 bytes per rank**. First-call
  setup was 1.437 s and application 0.529 s, including compilation. The check
  allocates no atmosphere or neural network; these are not physical-run timings.
- An allocation check initially found 167.9 MB of storage from growing index
  buffers. Exact-size index allocation reduced this to the reported 108.2 MB.
- Both LaTeX manuals rebuilt successfully; example TOMLs were updated for spatial tiles.
- The exact planned full-map Halpha-core-weighted replacement configuration passed
  campus preflight with LTE EOS, regularisation 0.1 and ten nodes in each of the
  five variables. No replacement was submitted during validation.

## Manufactured coupled-Jacobian benchmark

`scripts/benchmark_lm_spatial_blocks.jl` builds an independent exact Jacobian
factor for a positive-definite manufactured curvature with strong modes spanning
neighbouring columns and a weaker mode crossing tile boundaries. Each matched
probe-budget comparison uses the same Jacobian, right-hand side, damping diagonal
and random signs for diagonal, column and spatial preconditioning. Five seeds are
checked per budget. Every solve passed its explicit true-residual check.

Median CG iterations to relative tolerance `1e-8`:

| Curvature probes | Diagonal | Whole-column blocks | Spatial tiles |
| --- | ---: | ---: | ---: |
| 2 | 25 | 61 | 19 |
| 8 | 25 | 58 | 18 |
| 16 | 25 | 50 | 16 |

The damping diagonal is re-estimated when the probe budget changes, as in production;
comparisons are controlled between methods at a given budget. The manufactured
operator deliberately contains modes aligned with spatial tiles. This demonstrates
the intended numerical benefit, not an expected speedup for a solar inversion.
Two probes still give a low-rank stochastic estimate; physical effectiveness must
be measured using identical atmospheric, spectral and solver settings.

Validation logs and benchmark CSV:
`/mn/stornext/d9/data/harshm/ffnoml_data/analysis/lm_spatial_validation_20261201/`.

## Default changed to `[7,7,7]` — 2 December 2026

The default tile became 7 columns in x, 7 in y and 7 depth planes, with
`preconditioner_block_size = 2048`. A dimension the shape does not divide is now
balanced: it uses the fewest tiles within the requested size, with sizes differing
by at most one. Ten node planes at depth 7 therefore form 5+5 rather than 7+3, and
252 columns form 36 tiles of 7. With five ten-node variables, each tile holds 1225
controls and a 252-by-252 map has 2,592 blocks. The size cap is checked against the
balanced tile. `[1,1,0]` and all shapes that divide their dimensions are unchanged.

The block inverse still uses only the K curvature probes (default 2), so each
1225-control block receives a rank-K correction to its diagonal. Larger tiles
capture longer-range coupling but spread the same probe information over more
controls. The manufactured benchmark above was built for 2-by-2 modes and does not
measure the 7-by-7-by-7 default; its benefit on a solar inversion is untested.

Checks on the final `[7,7,7]` source, Hyades20/21 with the settings above:

- Full package regression: **passed** (`Pkg.test()`, exit code 0, 98 test sets, no failures).
- Spatial unit checks: **54 passed**, including balancing of undivided dimensions
  and the cap applied to the balanced tile; block-inverse checks **52 passed**;
  matrix-free LM **14 passed**.
- Full-map storage and inverse application: **passed**, 3,175,200 controls in
  **2,592 blocks**, **101,817,848 bytes per rank**; first-call setup 0.895 s and
  application 0.467 s, including compilation.
- MPI dense and Krylov: **passed**. One-rank, four-rank and cross-topology resumed
  runs agree (Krylov objective `2.0293714983554828e-5`, unchanged). This fixture has
  8 controls, so every shape forms one block; it checks parity, not tiling.

Logs: `/mn/stornext/d9/data/harshm/ffnoml_data/analysis/lm_spatial_777_regression_20261202/`.

## Deployment boundary

The previously prepared column-block job 3234005 was cancelled while pending,
with zero runtime, at the explicit request to implement, test and merge spatial
blocks first. The campus FALC comparison uses its original `a8cd97a` source;
that checkout was not modified. Replacement Olivia submission is separate from
validation and requires the spatial feature to be tested and merged first.
