# The GPU population service

The inversion does not call `ffno/pipeline.py`. Julia MPI rank 0 starts a persistent service that keeps the trained
networks on the GPUs for the whole run and answers prediction, JVP and VJP requests for one or more species.

| Service | Module | When |
|---|---|---|
| FSDP | `ffno/service/fsdp_service.py`, `fsdp_runtime.py` | large GPUs (Olivia): parameters sharded with FSDP, activations and FFTs distributed in slabs; at least two GPU ranks |
| batched | `ffno/service/batched_service.py` | small GPUs or CPUs: the whole network on one GPU when it fits, otherwise the same operator streamed through the available GPUs from host memory |

The FSDP service is launched by `FFNOInversion.jl/scripts/ffno_fsdp_service.sh` (one `srun --overlap` torchrun job across
the allocation), or on another host's GPUs with `ffno_fsdp_service_ssh.sh`. The model factory picks the launcher named by
`FFNO_FSDP_LAUNCHER`. The service feeds log₁₀ T and velocities in km s⁻¹, as in training;
`scripts/compare_service_with_ffnonet.py` checks that it agrees with a direct prediction to float32 round-off.

## Environment variables

| Variable | Effect |
|---|---|
| `FFNO_FSDP_PRECISION`, `FFNO_BATCHED_PRECISION` | `float32` (default) or `bf16`, inference only. bf16 saves a third to a half of the GPU memory and changes populations by 0.005–0.01 dex; derivatives differ by about 10 %, not yet validated in inversions. Refused on GPUs without native bfloat16. |
| `FFNO_FSDP_DIAGNOSTICS` | `1` or `2`: per-rank logs of inputs, memory and progress through every block (slow) |
| `FFNO_FSDP_CORE_DUMPS` | `1`: core files per rank |
| `FFNO_POPULATION_MODEL_ORDER` | e.g. `H,CA`: order of the models |

In float32 the service is bit for bit the float32 code. Training is float32 only.

## Timings and population exchange

Rank 0 prints one timing line per population-service request:

```text
FFNO call=JVP model=CA features=0.0 send=0.08 service=2.64 receive=0.16 inputs=held
```

All times are seconds. `features` measures feature preparation; `send` measures sending the request while the service
reads it; `service` measures waiting for the reply, including service-side scatter, compute and gather; `receive`
measures receiving the result. The service field is not a GPU kernel-only timing. `PREDICT`, `JVP` and `VJP` distinguish
forward population predictions from derivative products, and `model` identifies the species.

The FSDP H-slab service can retain unchanged feature/height inputs between derivative requests (`inputs=held`), avoiding
their repeated transfer within one linearisation. Directions and cotangents still have to be sent. `inputs=sent` means
the feature/height inputs travelled with that request. This cache does not eliminate the cost of repeated products.

Julia also prints `populations rank-mesh seconds features=... gather=... predict=... scatter=... columns=...`:
column mesh preparation and back-mapping run on the owning MPI ranks, while root communicates with the GPU service.
Population distribution packs all levels into one message per rank using a reusable root buffer; increasing MPI ranks
does not remove root/service transfers. This exchange optimisation preserves the operator and its spatial coupling.

For LM, one CG operator application needs a JVP and a VJP through the complete residual model. Curvature probes add
VJPs; trial evaluation and line-search expansion add forward predictions. A model with H and Ca has separate species
requests, so count both. The [solver guide](solvers.md#read-an-lm-log) separates CG progress, trial acceptance and
allocation churn from resident CPU/GPU memory. Do not add a parent stage time to the nested call times it includes.
