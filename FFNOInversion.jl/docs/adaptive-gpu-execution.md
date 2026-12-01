# Automatic GPU execution without changing the operator

The local and SSH memory-aware service now defaults to `FFNO_BATCHED_MODE=auto`.
For each prediction, JVP or VJP it prefers the original complete FFNO on one GPU.
Derivatives have larger working sets than prediction, so their choices can differ.

The admission check reads current free GPU memory and excludes requests whose unavoidable
input/hidden/output footprint cannot fit. A conservative peak estimate is logged, but does
not by itself reject a capable GPU. Otherwise the complete graph is attempted. An actual
CUDA OOM falls back to streaming, with failed graph references released first. Failure
history is specific to operation, geometry and device; additional available memory permits
a later full-graph attempt.

## Execution modes and controls

| Variable | Default | Meaning |
| --- | --- | --- |
| `FFNO_BATCHED_MODE` | `auto` | Prefer the original whole-network graph; stream when memory requires it |
| `FFNO_BATCHED_MODE=full` | explicit choice | Enforce the original unbatched graph; an OOM fails rather than silently batching |
| `FFNO_BATCHED_MODE=stream` | explicit choice | Force the host-backed path for controlled comparisons or known large maps |
| `FFNO_BATCHED_CHUNK_DEPTH` / `CHUNK_ROWS` | unset | Optional upper limits on streaming chunks; they do not force an otherwise fitting whole graph to stream |
| `FFNO_BATCHED_MEMORY_FRACTION` | `0.75` | Admission headroom relative to reported free memory, with a 256 MiB reserve; not a hard CUDA allocator quota |
| `FFNO_BATCHED_CPU_THREADS` | `1` | Torch and OMP/OpenBLAS/MKL/NumExpr CPU pools in the GPU service |
| `FFNO_BATCHED_CHECKPOINT_DIR` | host RAM | Scratch for streamed reverse-mode block boundaries; live states still need host RAM |

Without explicit chunk limits, streaming starts from the entire independent axis and
subdivides an operation only when it runs out of GPU memory. Per-device, per-operation
limits are retained so repeated derivative products avoid the same failed allocations.
The atmosphere is never divided into independent radiative-transfer tiles: horizontal FFT
planes remain whole, the vertical branch uses the global height period, and normalization
and its derivatives retain whole-volume statistics. An indivisible operation that cannot
fit still fails explicitly.

The wire capability remains `BATCHED_AD` for client compatibility. The log records the actual
path, for example:

```text
FFNO_EXECUTION operation=PREDICT path=full device=cuda:0 estimated_bytes=...
FFNO_EXECUTION operation=VJP path=stream depth_batch=... row_batch=...
```

The memory-aware service is one process and can use one GPU. It is separate from the regular
two-or-more-rank FSDP service. To use the same unbatched distributed route as Olivia on campus,
choose `ffno_fsdp_service_ssh.sh` with CPU MPI on Hyades and two available Eagle7 GPUs per run.
Do not use the Hyades batched convenience launcher for that route; it selects the memory-aware
service. The FALC experiments started on 1 December use the regular FSDP path by request.

## Numerical contract and tests

Full and streamed execution represent the same neural operator: same checkpoint, physical
coordinates, Fourier mixing, normalization, population conversion and active branches.
No interpolation, independent-column approximation, changed Fourier cutoff or finite-difference
derivative is introduced by batching. Floating-point reductions and FFT execution can change
roundoff; bitwise identity across devices and batch shapes is not promised.

The regression tests compare predictions, feature JVPs, feature/height VJPs and transpose
pairings against the original unbatched network, with different batch shapes, global height
periods and explicit memory failures. A shared-height optimization is disabled when heights
are differentiated: otherwise a local row batch could place independent height cotangents
in its first column. A dedicated finite-difference test checks that correction; finite
differences are used only as validation oracles.

From the repository root:

```bash
PYTHONPATH=tests python -m unittest test_adaptive_backend test_adaptive_service \
    test_batched_backend test_batched_derivatives test_height_operator
```

CPU tests and actual H/Ca checkpoint comparisons are run without using GPUs assigned to
ongoing fits. GPU tests require free devices. See `tests/test_adaptive_backend.py` and the
[test guide](../test/README.md) for the explicit GPU-device option.


Validation on 1 December 2026:

- The full Julia package regression suite passed on Hyades17.
- All 29 combined Python backend, derivative, socket-service, height-operator and launcher tests passed on CPU.
- All 10 adaptive-backend tests passed on two AMD GPUs on Eagle9, including device-specific OOM history.
- Real H and Ca checkpoint comparisons on CPU gave relative prediction, JVP and feature/height VJP differences below 5e-6 across the checked batch shapes.
- All 10 adaptive-backend tests also passed on two NVIDIA GPUs on Eagle7 after the scientific fits finished and released those devices.


## Column-height forward inputs

A given-atmosphere forward run on z may set `atmosphere.datasets.z_columns_m`
to a full `(z,y,x)` field in Python storage order (optionally preceded by time).
The required one-dimensional `z_m` axis is a reference column; each physical column
uses its own strictly decreasing `z_columns_m` for mesh interpolation and formal synthesis.
MPI distribution/gather preserves this geometry. This input is currently restricted to
vertical forward synthesis with supplied thermodynamics; it does not enable inversion
nodes or inclined Cartesian footprints on an irregular column grid.

Hidden fields stay in host RAM; dynamic GPU batching bounds GPU working memory.


The updated full Julia suite, including independent column-height input and
MPI distribution/gather checks, passed on Hyades20 on 1 December 2026.
The 29 Python backend/service/derivative/launcher checks passed again after
removal of the experimental disk-backed hidden-buffer path. Hidden buffers
remain in host RAM. An 8x8 real RH-input MPI/GPU smoke test produced finite
Halpha/Ca spectra and preserved every input column height exactly in output.
