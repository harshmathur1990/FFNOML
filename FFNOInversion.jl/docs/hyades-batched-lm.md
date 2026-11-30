# Analytic LM with Hyades CPU workers and an Eagle7 batched GPU service

## What runs where

MPI partitions the atmosphere, equilibrium, synthesis and residuals across Hyades workers.
Only MPI rank zero communicates with the persistent service on Eagle7. The service streams
whole-map FFNO operations through small GPU batches and supports `PREDICT`, `JVP`, `VJP`
and `MEMORY`. This is the `BATCHED_AD` backend; a single GPU is allowed.

The analytic Krylov LM solver keeps the complete spatially coupled residual derivative.
It applies `Jv` and `Jᵀw` and accepts one global atmospheric step. Neither the FFT nor
normalization is approximated by independent tiles. No finite differences are used.

The same implementation supports L-BFGS through its population VJP. Older services
advertising `BATCHED_FORWARD` remain usable for prediction, but are rejected by analytic LM.

## Launch

The data, repository, checkpoints, EOS assets and Julia executable must be visible at the
same paths from every CPU worker and Eagle7. Load the CPU environment before running
this launcher. Each MPI worker also loads `~/loadgcc.sh` (or `FFNO_CPU_SETUP`), while the
remote GPU launcher sources `~/loadnvidia.sh`. It does not use Olivia.

From `FFNOInversion.jl` on Hyades:

```bash
source ~/loadgcc.sh
export CXX=g++ OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export FFNO_JULIA=/absolute/shared/path/to/julia
export FFNO_CPU_HOSTS=hyades2,hyades3,hyades4,hyades5,hyades6,hyades7,hyades8,hyades9,hyades10,hyades11,hyades12,hyades13,hyades14,hyades15,hyades16,hyades17,hyades18,hyades19,hyades20,hyades21
export FFNO_CPU_RANKS_PER_HOST=1 FFNO_CPU_THREADS=4
export CUDA_VISIBLE_DEVICES=0,1,2
export FFNO_BATCHED_CHUNK_DEPTH=2 FFNO_BATCHED_CHUNK_ROWS=2
export FFNO_FSDP_SERVICE_HOST=eagle7 FFNO_FSDP_SERVICE_PORT=29971
export FFNO_FSDP_PYTHON="$HOME/nvidiaenv/bin/python"
export FFNOML_RUN_DIR=/mn/stornext/d9/data/harshm/ffnoml_data/models/zaug/ffnoinversion/en024048_hion_385_inv_haca/crop21
"$FFNO_JULIA" --project=. scripts/run_hyades_batched_lm.jl \
    configs/bifrost_252_matrix_free_lm.toml "$FFNOML_RUN_DIR/model_factory.jl"
```

Use available worker/GPU resources and a free service port. This launcher restricts CPU
hosts to `hyades2`–`hyades21` and the service to Eagle7. It uses the project's MPI launcher
rather than assuming a system MPI ABI. The full-map configuration already enables MPI,
all five 252 × 252 control maps and ten nodes per variable. Set `method = "lm"`,
`linear_solver = "krylov"`, `jacobian = "analytic"` in other inversion configurations.

For a short integration check, use `benchmarks/configs/falc_batched_lm_hyades_smoke.toml`
and the FALC asset/factory directory instead. That configuration has 5 × 5 independent
control columns, 1,250 controls and one outer iteration. To finish a saved LM run without
iteration, append `--finish`; normal restarts use the configuration's `resume` option.

## Derivatives and memory

`ffno_batched_derivatives.py` differentiates each local layer/FFT/column operation with
PyTorch AD, moving only its batch to the GPU. Global weighted normalization has explicit
moment derivatives, including the transpose contributions through the level weights.
JVPs carry a primal/tangent pair. VJPs save block boundaries, recompute one block, and
reverse its operations with batch-local GPU graphs. Model parameters are frozen.

`FFNO_BATCHED_CHECKPOINT_DIR` optionally moves block-boundary checkpoints to a directory
on Eagle7's scratch filesystem. Temporary checkpoint files are removed after each request,
including failures. Choose a filesystem with enough capacity; Eagle7's small `/tmp` is
unsuitable for large-map checkpoints. Intermediate tensors and cotangents for one block
still occupy host RAM. Disk checkpoints do not make memory use independent of map size.

For a float32 hidden field, bytes = `width × population_depth × nx × ny × 4`. For example,
width 96, depth 452 and 252² pixels give about **10.27 GiB per hidden field**. Reverse mode
uses multiple such fields plus checkpoint boundaries and cotangents, so it can require
hundreds of GiB of host RAM. The population depth is the extended fixed mesh, not merely
the input atmosphere's depth. Check actual peak memory before a long full-map run.

OOM retries subdivide depth/column batches down to one index. Whole horizontal FFT planes
are preserved. If one plane or one row of full columns cannot fit, the request fails with
an explicit error rather than dropping spatial coupling. GPU JVP critical sections are
serialized because PyTorch forward-AD levels are process-wide; prediction and VJP batches
can use the GPU worker threads concurrently. More GPUs therefore need not accelerate JVPs.

## Validation

`tests/test_batched_derivatives.py` compares prediction, JVP, feature VJP, height VJP and
the transpose pairing with full-network AD using two distinct batch shapes, and checks
scratch cleanup. It passes on CPU and on two T4 GPUs. To repeat the GPU test:

```bash
source ~/loadnvidia.sh
CUDA_VISIBLE_DEVICES=2,3 FFNO_TEST_BATCHED_DEVICES=cuda:0,cuda:1 \
    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
    "$HOME/nvidiaenv/bin/python" tests/test_batched_derivatives.py
```

A small manufactured reference verifies derivatives; it does not establish convergence
of the physical 3.18-million-control inverse problem. See the
[matrix-free LM validation report](reports/matrix-free-lm-validation-2026-11-30.md)
for solver/MPI checks and real H/Ca fits. Native-z HSE/footprint tangents, adaptive population
meshes and the other unsupported analytic backends remain excluded.
