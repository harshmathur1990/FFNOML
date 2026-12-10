# Forward.jl

`Forward.jl` is a standalone Julia script that synthesizes line profiles, column by column, from the populations predicted
by the Python pipeline (`"ml"` mode) or from MULTI3D's own (`"bifrost"` mode), for comparison. It reads the atoms in
`inputs/atoms`, the same as FFNOInversion.

```bash
FFNOML_ACTIVE_ATOMS=H julia Forward.jl --predname en024048_hion_386
```

| Setting | How |
|---|---|
| species | `FFNOML_ACTIVE_ATOMS` (`H`, `CA` or `H,CA`; default `CA`), or `FORWARD_ATOMS` near the top of the script |
| atmosphere | `--predname <simulation>_<snapshot>`, read from `PRED_DIR/bifrost_data/<simulation>/<snapshot>/`; without it, every entry of `MULTI3D_PRED_DATA` |
| threads | all CPUs by default (the script restarts itself with `--threads=auto`); `julia --threads=N Forward.jl …` or `JULIA_NUM_THREADS` to choose |

In ML mode it reads `output_3D_sim_s5_<NAME>_<MODEL>_<atoms>.hdf5` and writes an intensity HDF5 with the same atom tag.
Atoms already present in the intensity file are skipped. Before synthesis it checks that `mesh`, `atm3d` and the
prediction exist and names any that are missing.

For full 3D synthesis with HSEMHS, several spectral regions, LTE blends, inclined views and instrument models, use
[FFNOInversion.jl](quickstart-julia.md) instead.
