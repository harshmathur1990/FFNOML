# Run-directory examples

These directories are templates for keeping code in a permanent checkout while
all large inputs, generated files, temporary files, and scheduler logs live in a
separate run location.

- `python_run`: Python dataset/training/prediction jobs.
- `inversion_run`: production `FFNOInversion.jl` job. Its [`START_HERE.md`](inversion_run/START_HERE.md) describes how the run treats the atmosphere: the population mesh, the corona above a column's top, the extension below its bottom, the forward-only use of electron density, density, pressure or hydrogen populations from the input in place of HSEMHS, line centres and the wavelength frame.
- The inversion template includes [`inversion_lm.toml`](inversion_run/inversion_lm.toml) for analytic matrix-free LM and guides for [Eagle7](inversion_run/start_here_eagle7.md), [other GPU hosts](inversion_run/start_here_local_cluster_gpu.md), and [Hyades CPU MPI with Eagle7 GPUs](../FFNOInversion.jl/docs/hyades-batched-lm.md). Batched FFNO supports both LM and L-BFGS inversions.
- `runtime_test_run`: Olivia Julia/MPI/GPU regression jobs.

Copy the appropriate template to the target filesystem. Replace the placeholder
files with symlinks to permanent assets; do not copy large scientific files into
the Git checkout.
