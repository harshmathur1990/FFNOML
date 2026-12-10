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
