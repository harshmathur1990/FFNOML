# Examples

Run directories for `FFNOInversion.jl`: copy one, link the files it lists, run it.

| Folder | What | Where |
|---|---|---|
| [`forward`](forward/README.md) | spectra of a 21 × 21 FAL-C atmosphere | Slurm cluster with GPUs (MPI + FSDP service) |
| [`inversion`](inversion/README.md) | LM inversion of a 21 × 21 crop, H-alpha + Ca II 8542, from FAL-C | Slurm cluster with GPUs |
| [`forward_local`](forward_local/README.md) | the same synthesis | one machine, GPUs or CPU (batched service) |
| [`inversion_local`](inversion_local/README.md) | the same inversion | one machine, GPUs or CPU |

Training and predicting with the Python pipeline: [Quick start: train and predict](https://ffnoml.readthedocs.io/en/latest/quickstart-python/).
