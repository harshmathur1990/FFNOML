# Installation

```bash
git clone https://github.com/harshmathur1990/FFNOML.git
cd FFNOML
```

## Python: the `ffno` package

| Requirement | Notes |
|---|---|
| Python ≥ 3.10 | |
| PyTorch ≥ 2.4 with CUDA | Install the cluster's own CUDA build first; FSDP and NCCL are needed for multi-GPU training and prediction. |
| NumPy, SciPy, h5py, matplotlib, tqdm | installed with the package |
| [helita](https://github.com/ITA-Solar/helita) | reads MULTI3D outputs; installed with the package |
| [DistributedBridge](https://github.com/harshmathur1990/DistributedBridge) (`distributed-bridge`) | the FFNO service's slab transfers between ranks; installed with the package, pinned to a commit in `pyproject.toml` |

Into an environment that already has a CUDA PyTorch:

```bash
pip install -e .
```

or, without installing, run from the repository root (`python -m ffno.pipeline ...`) or put the root on `PYTHONPATH`;
the dependencies above must then be installed, DistributedBridge at the commit `pyproject.toml` names:

```bash
pip install "distributed-bridge @ git+https://github.com/harshmathur1990/DistributedBridge.git@b7971f8e4c98656b26bb6ebca7aaa069f8e30d62#subdirectory=python"
```
Trained checkpoints are not part of the repository.

Check:

```bash
PYTHONPATH=. python -m unittest discover -s tests
```

## Julia: `FFNOInversion.jl`

Needed only for synthesis and inversion.

| Requirement | Notes |
|---|---|
| Julia | the version recorded in `FFNOInversion.jl/Manifest.toml` |
| MPI | any MPI supported by MPI.jl; production runs use the cluster's MPI |
| C++17 compiler | builds the Wittmann EOS library (`libwitt_ffno`) at the start of a run |
| [HSEMHS](https://github.com/harshmathur1990/HSEMHS) and its EOS table | the hydrostatic equilibrium; the table `eos_table_fullz.h5` is built by HSEMHS |
| [WittBifrostEOS](https://github.com/harshmathur1990/WittBifrostEOS) | equation of state, pinned in `Project.toml` |
| Muspel | the formal solution and line opacities, pinned in `Project.toml` |
| the Python environment above | the GPU population service runs the trained networks |

```bash
cd FFNOInversion.jl
julia --project=. -e 'using Pkg; Pkg.instantiate()'
HSEMHS_EOS_TABLE=/path/to/eos_table_fullz.h5 julia --project=. -e 'using Pkg; Pkg.test()'   # no GPU needed
```

For MPI runs, point MPI.jl at the machine's MPI once:

```bash
julia --project=. -e 'using MPIPreferences; MPIPreferences.use_system_binary()'
```

The EOS library (`libwitt_ffno`) is built by `scripts/build_wittmann_backend.jl`; the example launch scripts build it
on the node that runs the job, since login and compute nodes may differ. If the C++ compiler is not `g++`, set `CXX`
(and `CC`) to it; MPI compiler wrappers do not work there.

## All tests

```bash
./run_regression.sh OUTPUT_DIR
```

runs every part where it can run: the Julia suite and the multi-rank MPI checks on a CPU host, the Python suite and the
runtime tests on an NVIDIA GPU host, and the bf16 tests on a GPU with native bfloat16. Each part runs on this machine
unless a host is given. The settings (hosts, interpreters, `HSEMHS_EOS_TABLE`, and for the tests that need a trained
model `FFNOML_TEST_H_CHECKPOINT` and `FFNOML_TEST_MODEL_DIR`) can be kept in a file named by `REGRESSION_ENV`; the
script's header lists them all.
