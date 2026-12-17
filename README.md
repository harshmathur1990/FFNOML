# FFNOML

FFNOML predicts NLTE level populations of hydrogen and Ca II in 3D solar atmospheres with a Fourier neural operator
(FFNO3D), and uses them to synthesize and invert chromospheric spectra such as Hα and Ca II 8542 Å.

A 3D NLTE solution (MULTI3D) of one snapshot costs thousands of CPU hours. The network, trained on MULTI3D solutions
of Bifrost simulations, predicts the populations of a whole cube in seconds to minutes, keeping the radiative coupling
between columns. That makes 3D synthesis cheap and 3D inversions possible.

```text
MULTI3D / Bifrost ──► python -m ffno.pipeline --build ──► --train ──► checkpoint (.pt)
                                                                       │
atmosphere ──► FFNOInversion.jl ── HSEMHS ── FFNO service ── synthesis ──► spectra, atmosphere
                    ▲                                              │
              observations ◄──────── LM / L-BFGS (inversion) ◄─────┘
```

| Part | | |
|---|---|---|
| `ffno/` | Python, PyTorch | builds training sets from MULTI3D runs, trains and validates the network, predicts populations on one or many GPUs; the population service used by the inversion |
| `FFNOInversion.jl/` | Julia, MPI | hydrostatic equilibrium (HSEMHS), populations from the service, spectral synthesis, 3D inversion |
| `Forward.jl` | Julia | synthesis from populations written by the Python pipeline |
| `examples/` | | four run directories: forward and inversion, on a Slurm cluster or one machine |
| `inputs/` | | the atoms of the FFNO lines and a Kurucz line list |
| `scripts/` | | input builders and converters |
| `docs/` | | the user manual (Read the Docs) and the physics and technical documents |

## Start

```bash
git clone https://github.com/harshmathur1990/FFNOML.git && cd FFNOML
pip install -e .                                                   # into an environment with PyTorch
julia --project=FFNOInversion.jl -e 'using Pkg; Pkg.instantiate()'  # for synthesis and inversion
```

- Train and predict: `python -m ffno.pipeline --build`, `--train`, `--test`, `--buildforpredict`, `--predict`
  ([quick start](docs/quickstart-python.md)).
- Synthesize or invert: copy a folder of [`examples/`](examples/README.md) and follow its README.

The manual is in [`docs/`](docs/index.md) and on Read the Docs: installation, the model, configuration, how a run works
(the Julia program and the Python service), every TOML key, solvers and limitations. Trained checkpoints are not part
of the repository.

## Tests

```bash
PYTHONPATH=. python -m unittest discover -s tests              # Python
julia --project=FFNOInversion.jl -e 'using Pkg; Pkg.test()'     # Julia
./run_regression.sh OUTPUT_DIR                                  # everything, including MPI and GPU tests
```

## License and citation

MIT License (`LICENSE`). Please cite H. Mathur and T. Pereira (2026, in preparation).
