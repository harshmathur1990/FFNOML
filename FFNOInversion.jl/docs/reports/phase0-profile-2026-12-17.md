# Phase 0 measurement of the matrix-free LM inversion (17 Dec 2026)

Phase 0 of `performance-roadmap-2026-12-17.md`: where the time of one LM iteration goes, measured on the production
run. No physics change.

## Setup

- **Run:** Olivia job 3382655 (en024048_hion 385, Hα + Ca II 8542, 252² columns, 3,175,200 controls), segment 3,
  restarted in its allocation on branch `tmp/phase0-timers` (69df326 = `tmp/lm-median-floor` plus the instrumentation).
  Production layout: 8 nodes × 4 GH200, 16 Julia ranks × 128 threads, FSDP FFNO service on 32 GPUs.
- **Solver settings:** CG 50, 8 curvature probes, median damping floor, line search. The iteration measured is
  segment 3's LM iteration 1: 51 JVP and 59 VJP products, 6 forward runs (trial and line search).
- **Instrumentation:**
  - Julia: one `PRODUCT` line per JVP/VJP with the slowest and mean rank's seconds per stage
    (`src/ProductTimers.jl`), and a `PRODUCT iteration` summary of products against the rest.
  - Service: rank 0's `read`/`scatter`/`compute`/`gather`/`send` seconds in each `COMMAND_OK` line.
  - `torch.profiler` (`FFNO_TORCH_PROFILE_DIR`, `ffno/service/fsdp_profile.py`) over service commands 23–26, the
    first CG step's JVP CA, JVP H, VJP CA and VJP H, on GPU ranks 0 and 1. Rank 1 looks the same as rank 0.
- **Data:** `data/ffnoml/analysis/phase0_timers_20261217/olivia_3382655_segment3/` (segment 3 log, service command
  lines, profiler tables).

## 1. One iteration: 1,281.5 s

| part | s | share |
| --- | --- | --- |
| FFNO stage of the 110 products | 994.6 | 78% |
| Julia stages of the 110 products | 168.9 | 13% |
| everything else | 118.0 | 9% |

**Everything else (118 s):** the 6 forward runs take 72.2 s. The remaining ~46 s is CG vector work, the checkpoint and
logging.

**Julia stages over the iteration** (slowest rank, s):

| scatter | features | gather | synthesis | regularization | equilibrium | columns | controls | mesh state | observation |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 40.7 | 32.9 | 30.5 | 28.9 | 26.7 | 26.4 | 21.6 | 20.2 | 15.4 | 8.7 |

No Julia stage stands out; together they are ~1.5 s per product.

**FFNO stage (994.6 s) = service 804.4 s + socket 63.7 s + ~126 s around the calls.**
- Service: VJP 531.1 s over 118 calls, JVP 273.3 s over 102 calls.
- The ~126 s is ~1.1 s per product on rank 0, outside the socket transfer. It is not split further yet; the likely
  parts are the per-call GPU-control round of `launch_gpu!` (accept of 15 peers, barriers; `Parallel.jl:680-760`) and
  building each request.

**Typical products:**

| | total | FFNO stage | Julia stages |
| --- | --- | --- | --- |
| VJP | ~11.5 s | ~10.3 s | ~1.2 s |
| JVP | ~7.2–9.3 s | ~6.2–8.3 s | ~1.0 s |

## 2. One service call (rank 0, mean over segment 3)

| | read | scatter | compute | gather | send | total |
| --- | --- | --- | --- | --- | --- | --- |
| VJP (126 calls) | 0.14 | 0.35 | 3.74 | 0.40 | 0.09 | 4.72 s |
| JVP (102 calls) | 0.08 | 0.24 | 2.15 | 0.29 | 0.10 | 2.85 s |
| PREDICT (14 calls) | 0.10 | 0.40 | 0.98 | 0.29 | 0.09 | 1.86 s |

Moving data (read, scatter, gather, send) is ~1.0 s of a VJP and ~0.7 s of a JVP.

## 3. Inside compute (`torch.profiler`, commands 23–26, rank 0)

**The GPU is busy only half the time.** The four commands take 14.2 s of wall time; GPU kernels run for 7.56 s (53%).

**Host side:**

| | s | calls | per call |
| --- | --- | --- | --- |
| `cudaMalloc` | 3.97 | 1,102 | 3.6 ms |
| `cudaFree` | 2.86 | 1,102 | 2.6 ms |
| `cudaStreamSynchronize` | 2.17 | 1,296 | 1.7 ms |
| `cudaDeviceSynchronize` | 0.78 | 61 | 12.7 ms |

`cudaMalloc` and `cudaFree` together take ~6.8 s, about half the wall time. The caching allocator gives memory back
and takes it again on every layer: the `torch.cuda.empty_cache()` calls in `ffno/distributed_inference.py:384,457,473`.
A GPU peaks at 32 of 95 GB, so the cache can stay.

**GPU kernels (7.56 s):**

| | s | share |
| --- | --- | --- |
| NCCL all_to_all (distributed FFTs), 80 calls | 2.11 | 28% |
| NCCL all_reduce, 570 small calls (~1.6 ms each) | 0.92 | 12% |
| FSDP parameter traffic (all_gather, reduce_scatter, coalesced) | ~0.21 | 3% |
| `bmm` (spectral mixing) | 1.33 | 18% |
| copies (`aten::copy_`) | 0.88 | 12% |
| elementwise (mul, add, …) | ~2.0 | ~26% |
| cuFFT | 0.06 | 1% |

All communication together is 41% of kernel time.

**Forward, backward and the dual forward:**
- **JVP:** `forward_dual` takes 2.08 s per call, about twice a plain forward (1.0 s).
- **VJP:** forward 1.0 s, backward ~2.5 s. The backward includes the activation-checkpoint recompute, about one
  forward.

## 4. Conclusions

1. **The largest single cost found is the per-layer `empty_cache()`.**
   - It makes `cudaMalloc`/`cudaFree` ~half of the service's compute wall time.
   - Removing it changes no numbers.
2. **Host syncs are the next GPU-side cost:** ~3 s over the four commands, ~0.7 s per call. Some are needed (the
   finiteness checks before the result leaves the GPU); the `.item()` and size all-reduces are not.
3. **Communication is 41% of kernel time,** mostly the FFT all-to-alls.
   - FSDP's own parameter traffic is ~3%, so replacing FSDP by a replicated model gains little.
   - The 570 small all-reduces (GroupNorm statistics, sizes) are worth fusing.
4. **The roadmap's "~117 s of other Julia" was mostly not Julia compute.**
   - Julia stages inside a product are ~1.5 s, ~13% of the iteration.
   - The ~1.1 s per product around the FFNO calls on rank 0, and the socket transfer, cost about as much as all the
     Julia stages together.
5. **The checkpoint recompute in the VJP costs ~1 s per call,** as the roadmap estimated (1a).
