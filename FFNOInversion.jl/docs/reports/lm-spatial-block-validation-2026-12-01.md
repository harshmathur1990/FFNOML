# Spatial block LM preconditioner validation — 1 December 2026

## Behaviour

The default block shape is `[2,2,2]`: neighbouring x/y control columns and two
native-depth node planes form each tile. All variable controls at these locations
share the block. Its inverse therefore couples different columns and depth nodes.
The full normal operator continues to include couplings between tiles.

Depth planes use the sorted union of actual native coordinates across variables.
This handles unequal and descending node lists without assuming matching array
indices. Different horizontal control grids or native coordinate kinds form
separate families. These are logical control-grid tiles; log-tau tiles are not
geometrical cubes in metres. Edge tiles can be smaller.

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
  The existing **52** block-inverse checks also passed. Full package regression
  is in progress on Hyades20, 48 threads, with
  `CXX=g++ CC=gcc OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1`.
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

## Deployment boundary

The previously prepared column-block job 3234005 was cancelled while pending,
with zero runtime, at the explicit request to implement, test and merge spatial
blocks first. The campus FALC comparison uses its original `a8cd97a` source;
that checkout was not modified. Replacement Olivia submission is separate from
validation and requires the spatial feature to be tested and merged first.
