# FFNOInversion tests

`runtests.jl` is the suite: one process, no GPU and no network (the FFNO is replaced by stand-ins). It builds the
Wittmann EOS library and needs the HSEMHS EOS table.

```bash
cd FFNOInversion.jl
HSEMHS_EOS_TABLE=/path/to/eos_table_fullz.h5 julia --project=. --threads=8 -e 'using Pkg; Pkg.test()'
```

| Variable | |
|---|---|
| `HSEMHS_EOS_TABLE` | the LTE EOS table (`eos_table_fullz.h5`); required, the suite stops without it |
| `HSEMHS_NLTE_EOS_TABLE` | the NLTE table, optional; without it the NLTE equilibrium tests are skipped and the MPI density-backend worker uses the LTE table |
| `CXX`, `CC` | a plain C++/C compiler for the Wittmann library (not an MPI wrapper) |

The suite takes 30–40 minutes with 8 threads. One file alone: `using Test, FFNOInversion` and
`include("test/<file>.jl")` (files that use the HSEMHS table first include `test/hsemhs_equilibrium.jl`), or
`julia --project=. test/run_equilibrium_adjoint.jl`.

`test/configs/` holds the configurations the tests read; `unit_coordinates.jl` also loads the four run directories in
`../examples`.

## Outside the suite

- `mpi_*_worker.jl`: multi-rank checks (`mpiexec -n R julia --project=. test/mpi_<name>_worker.jl OUT`), compared
  across rank counts.
- Python service tests: `tests/` at the repository root (`python -m unittest discover -s tests`).
- `../run_regression.sh OUTPUT_DIR` runs all of them, each where it can run (CPU host, NVIDIA GPU host, a GPU with
  native bfloat16); its header lists the parts and the variables that choose the hosts.
