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

Into an environment that already has a CUDA PyTorch:

```bash
pip install -e .
```

or, without installing, run from the repository root (`python -m ffno.pipeline ...`) or put the root on `PYTHONPATH`.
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
julia --project=. -e 'using Pkg; Pkg.test()'        # unit, integration and contract tests, no GPU needed
```

On hyades set `CXX=g++ CC=gcc` after `loadgcc.sh`.

On Olivia the production job builds its own Julia environment and the EOS library on the accelerator node; see the
[Olivia starter guide](olivia.md) and, for a fresh installation, the Olivia environment guide in
`FFNOInversion.jl/docs/reports/olivia-runtime-test-guide.md`.

## The full regression

```bash
./run_regression.sh OUTPUT_DIR
```

runs every test where it can run: the Julia suite and the multi-rank MPI checks on a CPU host, the Python suite and the
cluster runtime tests on an NVIDIA GPU host, and the bf16 tests on a GPU with native bfloat16. Its header lists the parts
and the hosts.
