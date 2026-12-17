# Performance assessment and optimisation roadmap of the matrix-free LM inversion (17 Dec 2026)

Code: main 0d009a8 (after the allocation and GC work: 67 min → ~470 s per LM iteration, GC 600 s → 4 s). Production
layout on Olivia: 8 nodes × 4 GH200, 2 Julia ranks per node × 128 threads, FSDP FFNO service on all 32 GPUs.
Problem: en024048_hion 385, Hα + Ca II 8542, 252² columns, 96 levels, 2 × 101 wavelengths, population mesh of 452
heights, 3,175,200 controls (5 variables × 10 nodes).

The first timings came from the log of Olivia job 3382655 (iterations 1–9, CG 20, 2 curvature probes;
`data/ffnoml/analysis/lm_cg_3382655_20261217/slurm-3382655.out`), the rest from reading the code.

**Updated after Phase 0** (`phase0-profile-2026-12-17.md`). The per-stage timers and `torch.profiler` ran on the same
job (segment 3, CG 50, 8 probes, median damping floor). §1 now has the measured split, and the Phase 1 table is
re-estimated and re-ordered from it. Gains marked "est." are still estimates until each change is measured.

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

### Measured in Phase 0

Per product, independent of the CG settings:

| | total | FFNO stage | of which service | Julia stages |
| --- | --- | --- | --- | --- |
| VJP product (CA + H) | ~11.5 s | ~10.3 s | 2 × 4.7 s | ~1.2 s |
| JVP product (CA + H) | ~8 s | ~7 s | 2 × 2.85 s | ~1.0 s |

**Inside one service call (rank 0):**
- **Moving data:** read, scatter, gather and send take ~1.0 s of a VJP and ~0.7 s of a JVP.
- **Compute:** 3.74 s (VJP) and 2.15 s (JVP). In it:
  - The GPU is busy only 53% of the wall time.
  - `cudaMalloc`/`cudaFree` take ~half of it: 1,102 calls each over four commands, caused by the per-layer
    `empty_cache()`.
  - Host syncs take ~0.7 s per call.
  - Communication is 41% of GPU kernel time. The FFT all-to-alls are 28%, 570 small all-reduces 12%, and FSDP's own
    parameter traffic only ~3%.

**The FFNO stage holds ~1.1 s per product beyond the service and socket time.** That time is spent on rank 0 around
each call.

**Julia stages inside the products are ~1.5 s per product, ~13% of an iteration.** The "~117 s everything else" of
the table above was mostly that rank-0 overhead and the socket, not Julia compute.

**A CG 20 iteration rebuilt from these numbers (88 calls):**

| part | s |
| --- | --- |
| service (compute ~262, data movement ~75) | ~337 |
| socket | ~26 |
| rank-0 overhead around the calls | ~50 |
| Julia stages | ~68 |
| trial forward | ~12 |
| CG vectors, checkpoint | ~25 |
| **total** | **≈ 520** |

That matches the 467–522 s of segment 0. With an infinitely fast FFNO (service, socket and rank-0 overhead all zero),
an iteration would still take ~105 s.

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
- Phase 0 instrumentation (branch `tmp/phase0-timers`, not on main yet):
  - per-stage timers inside the JVP/VJP products (`PRODUCT` lines)
  - per-command phase times in the service
  - env-gated `torch.profiler` with `record_function` ranges (`FFNO_TORCH_PROFILE_DIR`)
  - optional nsys wrapper (`FFNO_NSYS`), not yet tested on Olivia

**Still open:**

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
   - *Phase 0: this traffic is only ~3% of GPU kernel time, so it is a minor cost.*
4. **Synchronisation inside the forward:**
   - `torch.cuda.empty_cache()` per spectral layer (`distributed_inference.py:384,457,473`), so memory is re-allocated
     on every call. *Phase 0: `cudaMalloc`/`cudaFree` are ~half of the compute wall time, the largest single cost
     found.*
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

### Julia side

*Phase 0:*
- The Julia stages inside a product take ~1.5 s, ~13% of an iteration. The largest are scatter, features and gather;
  none dominates.
- ~1.1 s per product is spent on rank 0 around each FFNO call outside the socket transfer, and the socket takes
  another ~0.3 s per product. Items 1 and 2 below matter more than the per-stage compute.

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

1. **CG never converges** (relative residual 0.22–1.28 at 20 iterations; with CG 50 and the median floor still
   0.13–0.64 at the cap), for three reasons:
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

### Phase 0: measure (no physics change) — done

- Per-stage timers in `_residual_jvp` / `residual_vjp` (`PRODUCT` lines).
- Per-command phase times in the service.
- An env-gated `torch.profiler` with `record_function` ranges, on ranks 0–1 only.
- Run on job 3382655 itself, by an in-allocation restart (segment 3), instead of a separate benchmark job.
- nsys was left for a later submission.
- Results: `phase0-profile-2026-12-17.md` and §1.

The timers stay on, so every later change is measured the same way: a restart of the running job, then the
`PRODUCT iteration` line and the service `COMMAND_OK` times.

### Phase 1: low risk, days (same maths; results equal to fp32 rounding or bitwise)

Re-ordered by the Phase 0 measurement. Gains are for a CG 20 iteration (88 FFNO calls, ~520 s); they scale with the
number of products.

| # | change | measured cost behind it | gain / iteration (est.) | effort | risk |
| --- | --- | --- | --- | --- | --- |
| 1b | remove the per-layer `empty_cache()`; remove `.item()` / size all-reduces and avoidable host syncs; one all-reduce per GroupNorm | malloc/free ~1.7 s and syncs ~0.7 s per call; GPU busy 53% | 90–150 s | 1 day | none |
| 1a | no activation checkpointing in the VJP (`factory_kwargs`) | recompute ~1 s per VJP call | ~45 s | hours | none (GPU memory check) |
| 1e | Julia: persistent GPU-control connection (no per-call accept and barriers); mesh work, gather and send shared by the species; Float32 on MPI and the socket; `Gatherv`/`Scatterv` | ~1.1 s per product on rank 0 around the calls, socket ~0.3 s, gather/scatter/features ~0.9 s | 40–70 s | 2–3 days | low |
| 1c | slabs kept on the GPU, finiteness checks on the GPU, pinned/threaded transposes | data movement ~1.0 s (VJP) / ~0.7 s (JVP) per call | 30–50 s | 1–2 days | none |
| 1f | gradient and probe VJPs batched into one call | per-call overhead ~2 s | 5–10 s (more with 8 probes) | 1 day | none |

1d (replicated model instead of FSDP) moves to Phase 4: FSDP's parameter traffic is only ~3% of kernel time.

**Order:**
1. 1b first, starting with `empty_cache()` alone. It is the largest and simplest change.
2. Then 1a.
3. Then 1e and 1c together.

After Phase 1 (est.): ~520 → ~200–300 s at CG 20. At the current CG 50 / 8 probes, ~1,280 → ~500–750 s.

### Phase 2: architectural, 1–3 weeks each, mathematically equivalent

| # | change | gain (est.) | risk |
| --- | --- | --- | --- |
| 2a | FFNO linearisation cached per LM point: saved graph for the VJP, `torch.func.linearize` for the JVP | FFNO service −40–50% | GPU memory per species |
| 2b | CA and H concurrent: two 16-GPU process groups, or a two-species command issued without waiting | FFNO wall −30–45% | low; depends on how comms-bound the calls are |
| 2c | Julia's linear pieces overlapped with the FFNO calls | hides 40–70 s | low; restructures the products |
| 2d | Julia linearisation cached per LM point: HSEMHS replay, mesh splines, synthesis χ/η/profiles | Julia −30–50% | memory ~1–2 GB/rank |
| 2e | NUMA: 4 ranks × ~64 threads per node, pinning, first-touch, `--gcthreads` | Julia −10–25% | configuration; changes the decomposition |

*Phase 0 on 2a and 2b:*
- **2a:** the JVP's dual forward is ~2× a plain forward, and the VJP backward ~2.5 s. A cached linearisation removes
  the forward from every call (~1 s each), after 1a.
- **2b:** with half the GPU time idle today, CA and H running concurrently overlap well. Re-measure after 1b, when the
  GPUs are busier.

After Phases 1 and 2 (Amdahl, middle of the estimates): FFNO ~80–120 s + visible Julia ~40–60 s ≈ **130–180 s per
iteration**. Phase 0 makes this more reachable than first estimated: the FFNO side has ~1.7 s per call of non-GPU
time to remove before any kernel work.

### Phase 3: algorithmic

These change the iterates, so they are judged on time to solution, not seconds per iteration.

- **3a. Preconditioner metric and CG stop.**
  - A percentile or per-variable diagonal floor, so one column cannot set it.
  - CG stopped on the quadratic-model decrease or √(rᵀz).
  - Likely the cause of the CG non-convergence, and the largest lever on time to solution: CG 50 costs ~2.2× per
    iteration.
  - Risk: D also enters the damping, so the step changes.
  - **First test (temporary branch `tmp/lm-median-floor`, `damping_floor_rule = "median"`, job 3382655 segments
    2–3):**
    - The objective went 302.3 → 218.8 in 3 iterations, against 314.1 → 302.3 in 5 iterations without it, and
      → 204.2 in the next.
    - CG still stops at its 50-step cap (relative residual 0.13–0.64).
    - The line search keeps 16–32× the CG step every iteration, so the CG step is still far too short.
    - The regularization grew 10.6 → 17.8 while the data term fell 291.8 → 201.0.
    - The CG stop test and the preconditioner strength remain open.
- **3b. Reuse of the previous iteration's CG information.**
  - A limited-memory preconditioner or deflation from earlier (p, Ap) pairs, or a projected warm start.
  - Risk: drift between LM points; needs SPD and descent checks.
- **3c. Eisenstat–Walker forcing:** a looser CG tolerance early, tighter near convergence.
- **3d. Post-step JVP dropped:** accumulated inside CG, with controls about to clip frozen. Saves ~10 s; slightly
  changes the free set.

### Phase 4: deferred

- **Replicated model instead of FSDP (was 1d).** FSDP's parameter traffic is ~3% of GPU kernel time (Phase 0).
  Revisit only if it grows after 1b and 1a.
- **GPU synthesis port.** A large job, and synthesis is a minor part of the ~117 s; once overlapped with the FFNO
  calls (2c) it is off the critical path. Phase 0 confirms it: synthesis is ~29 s of a 1,280 s iteration.
- **bf16 / TF32.** bf16 has a documented ~10% derivative error. Consider TF32 only after Phases 1–2, with a
  finite-difference check.
- **torch.compile / CUDA graphs.** Only after the syncs of 1b are gone; until then they cannot capture anything.
- **nsys.** Wired in (`FFNO_NSYS=1`) but not yet tested on Olivia. Use it in a later submission if `torch.profiler`
  is not enough, e.g. to see communication overlapping compute after 2b.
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
