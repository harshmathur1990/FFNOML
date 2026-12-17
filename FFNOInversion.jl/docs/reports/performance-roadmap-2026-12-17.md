# Performance assessment and optimisation roadmap of the matrix-free LM inversion (17 Dec 2026)

Code: main 0d009a8 (after the allocation and GC work: 67 min → ~470 s per LM iteration, GC 600 s → 4 s). Production
layout on Olivia: 8 nodes × 4 GH200, 2 Julia ranks per node × 128 threads, FSDP FFNO service on all 32 GPUs.
Problem: en024048_hion 385, Hα + Ca II 8542, 252² columns, 96 levels, 2 × 101 wavelengths, population mesh of 452
heights, 3,175,200 controls (5 variables × 10 nodes).

Nothing here has been implemented. The timings come from the log of Olivia job 3382655 (iterations 1–9, CG 20,
2 curvature probes; `data/ffnoml/analysis/lm_cg_3382655_20261217/slurm-3382655.out`). The rest comes from reading the
code. Gains marked "est." are estimates until the Phase 0 measurement replaces them.

## 1. Where one ~470 s iteration goes

Each LM iteration makes 44 derivative products, each calling both FFNO models (88 calls):

- 1 gradient VJP
- 2 curvature-probe VJPs
- 20 CG steps of one JVP plus one VJP
- 1 JVP after the step
- 1 trial forward

| part | s / iteration | share |
| --- | --- | --- |
| FFNO service, VJP (46 calls, ~4.5 s each) | 210 | 45% |
| FFNO service, JVP (42 calls, ~2.7 s each) | 115 | 24% |
| Julia socket send/receive | 18 | 4% |
| trial forward (equilibrium, populations, synthesis) | 12 | 3% |
| everything else: Julia JVP/VJP products, MPI, rank-0 transfers, checkpoint, debug dump | 117 | 25% |

GC is ~4 s per iteration. PREDICT takes ~1.6 s per species, a JVP ~2.7 s and a VJP ~4.5 s.

**Amdahl's law says both sides need work:**

- With an infinitely fast FFNO, an iteration still takes ~127 s.
- With a 3× faster FFNO and nothing else changed, it takes ~240 s.
- Reaching 120–180 s needs roughly 3–4× on the FFNO calls and ~2× on the Julia side, or Julia hidden behind the GPU.

**What "service time" includes.** It covers Python host copies, transposes and finiteness checks as well as GPU kernels.
The split between these is not measured yet (Phase 0).

**CG 50 runs are not a baseline.** With CG 50 and 8 probes (the setting job 3382655 switched to after its iteration
26), an iteration costs ~2.2× as much (~1,000 s). The baseline for this roadmap is CG 20 and 2 probes.

## 2. Already done vs. still open

**Done:**

- allocation and GC work
- EOS hydrogen cached per column
- service inputs sent once per atmosphere (`SAME_INPUTS`)
- persistent FFNO service
- columns with no cotangent are skipped in VJPs
- socket transfers without full-size copies
- synthesis threaded over 128 tasks
- BLAS and FFTW on 1 thread
- `--cpu-bind=cores`
- `RUN phase=` timers and `FFNO_PROFILE_DIR` (whole-run CPU profile per rank)
- `FFNO_FSDP_DIAGNOSTICS` (per-rank service logs)

**Still open:**

- per-stage timers inside the JVP/VJP products
- a GPU profiler or NVTX ranges
- caching of the linearisation, on the Python or the Julia side
- running CA and H concurrently (they are fully serialised today)
- overlapping Julia work with the FFNO calls
- SIMD annotations, NUMA pinning and first-touch
- CG warm start, adaptive tolerance and recycling
- GPU synthesis

## 3. Findings

### FFNO service (Python, `ffno/service`, `ffno/distributed_inference.py`, `ffno/models/ffno_model.py`)

1. **Every VJP runs the forward twice.** Every block is wrapped in activation checkpointing (`fsdp_runtime.py:212-221`),
   and so are the lift and the head. A GPU peaks at 32 GB of 95 GB, so dropping the recompute is probably affordable.
2. **No reuse between calls at one LM point.** Each of the 88 calls recomputes the forward. "inputs=held" only skips
   resending the inputs. (Fix 1 of `docs/repeated-evaluations-plan.md` is not implemented for the FSDP service.)
3. **FSDP FULL_SHARD on a model of a few MB.**
   - Every forward and every recompute all-gathers the parameters.
   - The VJP deliberately runs a full `backward()` and reduce-scatters parameter gradients nobody uses
     (`fsdp_runtime.py:384-391`).
4. **Synchronisation inside the forward:**
   - two `torch.cuda.empty_cache()` calls per spectral layer (`distributed_inference.py:456,472`), so memory is
     re-allocated on every call
   - `.item()` and all-reduces of sizes that never change (`:80-83`, `:414-417`)
   - `mem_get_info` on every norm
   - three separate all-reduces per GroupNorm (`:291-294`)
   - JVP sends primal and tangent in separate all-to-alls (`:192-200`)
   - host syncs in the height operator (`ffno_model.py:296,312-313`)
5. **Host round trips on every call:**
   - single-threaded Fortran→C transpose of 0.69 GB on rank 0 (`fsdp_service.py:82-90`)
   - each rank copies its slab back to the host for `np.isfinite`, then uploads it again (`fsdp_service.py:290-291`;
     `fsdp_runtime.py:311-316`)
   - results go device → host → device → NCCL → host (`fsdp_service.py:101-125`)
   - no pinned memory, and `OMP_NUM_THREADS=1` for the service
6. **CA and H run one after the other on the same 32 GPUs** (one socket and one lock; species loops in
   `ForwardTangents.jl:101` and `ProductionGradients.jl:647`). At 8 x-rows per GPU, communication probably dominates,
   so two 16-GPU groups running concurrently may lose little per call.
7. No torch.compile, CUDA graphs or TF32. bf16 exists (`FFNO_FSDP_PRECISION`) but is unvalidated, with ~10%
   derivative error per `docs/service.md`.

### Julia side (the ~117 s)

1. **Mesh work is done twice, once per species, though the inputs are identical:**
   - JVP: feature tangent, mesh tangents, the 689 MB gather to rank 0 and the socket send
   - VJP: columns-VJP and `distribute_field!`
   - The map is linear, so the H and CA cotangents could be summed before one columns-VJP
     (`RankMeshDerivatives.jl:81-113`).
2. **Rank-0 transfers:**
   - one blocking `Send` or `Recv` per rank (`Parallel.jl:373-423`)
   - populations sent as Float64 (1.38 GB) and converted on one thread (`FSDPService.jl:83-104`)
   - every call also does a TCP accept of 15 peers and 3 barriers (`Parallel.jl:680-760`)
3. **Linearisation recomputed on every product:**
   - HSEMHS Heun replay and EOS `state_d` (`HSEMHS/src/Tangent.jl:8,120`)
   - mesh splines, extensions and log-splines (`MeshTangents.jl:14-40`, `PopulationMesh.jl:544,627,703,707`)
   - synthesis χ/η and Voigt profiles (`ForwardTangents.jl:159`, `ProductionGradients.jl:557`)
   - the VJP reruns the forward formal solution twice (`ProductionGradients.jl:277-305`)
4. **No overlap with the GPU, though the maths allows it.** The products are linear:
   - JVP: the synthesis tangent of the atmosphere term can run while the GPU works on the population term.
   - VJP: the equilibrium and controls pullback of the synthesis cotangent can run in parallel with the FFNO call.
5. **Serial loops and collectives:**
   - `controls_tangent` (`ForwardTangents.jl:15-23`), the Hermite VJP, the HSEMHS `state_d` and gauge loops, and the
     `permutedims!` between layouts
   - five full-size `MPI.Allreduce!` per VJP on mostly-zero node fields (`Gradients.jl:96-104`)
6. **Layout:**
   - 2 ranks × 128 threads per node, so each rank spans two Grace NUMA domains
   - arrays are zero-filled by the main thread, so their pages probably sit on one domain
   - no thread pinning, no `--gcthreads`
   - the opacity JVP/VJP loops are k outer, λ inner, so the writes are strided (`FFNOInversionMuspelExt.jl:315`)
   - no `@simd` or `@fastmath`
7. **No GPU synthesis.** `ffnoml-gpu-nlte` (gate 0a) put synthesis at about 5% of an iteration.

### LM/CG solver (`MatrixFreeLM.jl`)

1. **CG never converges** (relative residual 0.22–1.28 at 20 iterations), for three reasons:
   - The diagonal floor is 1e-3 × max D (MFL:265-269), and max D is set by one hot column, (194, 175). Most controls
     sit at the floor, so the preconditioner is nearly scalar and the effective damping is tiny.
   - A rank-2 sketch spread over 1225-control blocks is weak.
   - The stop test uses the unpreconditioned Euclidean residual (MFL:156,166).
2. No warm start (MFL:155), a fixed tolerance, and no Krylov recycling.
3. **Avoidable products:**
   - The gradient and probe VJPs are three cotangents at one point and could be one batched call (MFL:252,261-267).
   - The post-step JVP (MFL:329) could be accumulated inside CG.
   - Together these save ~3 of 44 products.
4. **Per-iteration I/O is minor:**
   - checkpoint, serialised synchronously on rank 0
   - debug dump: 158 MB/iteration, ~51 MB of it the constant lower/upper bounds
   - together ~1–3 s

## 4. Roadmap

### Phase 0: measure (no physics change)

- Per-stage timers in `_residual_jvp` / `residual_vjp`, with the `lap!` + `allreduce_max` pattern of
  `objective_gradient!`.
- An env-gated `torch.profiler` with `record_function` ranges in the service, on ranks 0–1 only.
- One short Olivia benchmark run (production layout, 3 LM iterations at CG 20 from the 3382655 checkpoint) with
  `FFNO_FSDP_DIAGNOSTICS=1`, the new timers, and nsys on one node.

This run splits the service time into host copies, communication and kernels, and replaces the estimates below.

### Phase 1: low risk, days (same maths; results equal to fp32 rounding or bitwise)

| # | change | gain / iteration (est.) | effort | risk |
| --- | --- | --- | --- | --- |
| 1a | no activation checkpointing in the VJP (`factory_kwargs`) | 45–70 s | hours | none (GPU memory check) |
| 1b | remove `empty_cache`, `.item()` / size all-reduces and host syncs; cache sizes per shape | 20–60 s | 1 day | none |
| 1c | slabs kept on the GPU, finiteness checks on the GPU, multithreaded/pinned transposes | 15–40 s | 1–2 days | none |
| 1d | replicated model instead of FSDP; `autograd.grad` on the inputs only | 15–40 s | 1–2 days | low (FSDP hook lifecycle) |
| 1e | Julia: mesh work, gather and send shared by the species; Float32 on MPI and the socket; threaded conversions; `Gatherv`/`Scatterv`; persistent GPU-control connection | 25–45 s | 2–3 days | low |
| 1f | gradient and probe VJPs batched into one call | ~10 s | 1 day | none |

After Phase 1 (est.): ~470 → 300–340 s.

### Phase 2: architectural, 1–3 weeks each, mathematically equivalent

| # | change | gain (est.) | risk |
| --- | --- | --- | --- |
| 2a | FFNO linearisation cached per LM point: saved graph for the VJP, `torch.func.linearize` for the JVP | FFNO service −40–50% | GPU memory per species |
| 2b | CA and H concurrent: two 16-GPU process groups, or a two-species command issued without waiting | FFNO wall −30–45% | low; depends on how comms-bound the calls are |
| 2c | Julia's linear pieces overlapped with the FFNO calls | hides 40–70 s | low; restructures the products |
| 2d | Julia linearisation cached per LM point: HSEMHS replay, mesh splines, synthesis χ/η/profiles | Julia −30–50% | memory ~1–2 GB/rank |
| 2e | NUMA: 4 ranks × ~64 threads per node, pinning, first-touch, `--gcthreads` | Julia −10–25% | configuration; changes the decomposition |

After Phases 1 and 2 (Amdahl, middle of the estimates): FFNO ~80–120 s + visible Julia ~40–60 s ≈ **130–180 s per
iteration**.

### Phase 3: algorithmic

These change the iterates, so they are judged on time to solution, not seconds per iteration.

- **3a. Preconditioner metric and CG stop.**
  - A percentile or per-variable diagonal floor, so one column cannot set it.
  - CG stopped on the quadratic-model decrease or √(rᵀz).
  - Likely the cause of the CG non-convergence, and the largest lever on time to solution: CG 50 costs ~2.2× per
    iteration.
  - Risk: D also enters the damping, so the step changes.
- **3b. Reuse of the previous iteration's CG information.**
  - A limited-memory preconditioner or deflation from earlier (p, Ap) pairs, or a projected warm start.
  - Risk: drift between LM points; needs SPD and descent checks.
- **3c. Eisenstat–Walker forcing:** a looser CG tolerance early, tighter near convergence.
- **3d. Post-step JVP dropped:** accumulated inside CG, with controls about to clip frozen. Saves ~10 s; slightly
  changes the free set.

### Phase 4: deferred

- **GPU synthesis port.** A large job, and synthesis is a minor part of the ~117 s; once overlapped with the FFNO
  calls (2c) it is off the critical path. Revisit if Phase 0 shows otherwise.
- **bf16 / TF32.** bf16 has a documented ~10% derivative error. Consider TF32 only after Phases 1–2, with a
  finite-difference check.
- **torch.compile / CUDA graphs.** Only after the syncs of 1b are gone; until then they cannot capture anything.
- **SIMD / LoopVectorization in the Julia kernels.** Second order after 2c/2d; only targeted loop-order fixes (opacity
  k/λ).
- **Parallel or asynchronous I/O.** I/O is ~1–3 s. Dropping the constant bounds from the debug dump, or turning it
  off, is enough.

## 5. Benchmarks and regression tests before any change

1. **Product level**, against 0d009a8 at fixed controls and fixed random seeds v, w:
   - J v and Jᵀ w: relative error ≤ 1e-6 for fp32 reorderings, bitwise where expected
   - the adjoint identity ⟨Jv, w⟩ = ⟨v, Jᵀw⟩
   - the existing finite-difference derivative check
2. **LM level:** 3 iterations from the 3382655 checkpoint, comparing:
   - objective trajectory
   - CG residual history
   - step norms
   - accepted/rejected trials
3. **Quality, for Phase 3 only:** N iterations; χ² maps and parameter maps compared against the reference run.
4. **Benchmarks:**
   - Julia side: the stand-in-FFNO harness (`data/ffnoml/analysis/e2e_profile_20261209/inversion_proxy252`) on hyades.
   - Service micro-benchmarks: single JVP/VJP calls on eagle7.
   - End to end: Olivia.
5. **`./run_regression.sh`, all parts,** before every commit or submission.
