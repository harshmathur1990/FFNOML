# FFNOML

FFNOML predicts **NLTE level populations** of hydrogen and Ca II in 3D solar atmospheres with a Fourier neural operator
(FFNO3D), and uses those predictions to **synthesize and invert chromospheric spectra** such as Hα and Ca II 8542 Å.

A full 3D NLTE solution (MULTI3D) of one snapshot takes many thousands of CPU hours. The network, trained on MULTI3D
solutions of Bifrost simulations, predicts the populations of a whole cube in seconds to minutes on GPUs, keeping the 3D
radiative coupling between columns. That makes 3D forward synthesis cheap and 3D inversions possible.

```text
MULTI3D / Bifrost ──► ffno.pipeline --build ──► --train ──► checkpoint (.pt)
                                                             │
          atmosphere ──► --buildforpredict ──► --predict / --fsdppredict ──► populations (HDF5) ──► Forward.jl
                                                             │
log τ / log m / z atmosphere ─► FFNOInversion.jl ── HSEMHS ── FFNO service ── synthesis ──► spectra, atmosphere
                                  ▲                                             │
                            observations ◄──────── L-BFGS / LM (inversion) ◄────┘
```

## The two halves

| Part | Language | What it does | Start here |
|---|---|---|---|
| `ffno` (`ffno/pipeline.py`) | Python, PyTorch | builds training sets from MULTI3D runs, trains the network, validates it, predicts populations for new atmospheres on one or many GPUs | [Quick start: train and predict](quickstart-python.md) |
| `FFNOInversion.jl` | Julia, MPI | takes an atmosphere, reconstructs its pressure and geometry with HSEMHS, gets populations from the trained networks through a GPU service, synthesizes spectra, and fits 3D atmospheres to observations | [Quick start: synthesis and inversion](quickstart-julia.md) |

`Forward.jl` is a small standalone Julia script that synthesizes spectra from populations written by the Python pipeline.

## Which page do I need?

| I want to | Go to |
|---|---|
| install the code | [Installation](installation.md) |
| predict populations for a Bifrost or MURaM snapshot with the trained model | [Quick start: train and predict](quickstart-python.md#predict-with-a-trained-model) |
| train a network on my own MULTI3D runs | [Quick start: train and predict](quickstart-python.md#train) |
| understand the network | [The model](model.md) |
| change splits, paths or hyperparameters | [Python configuration](python-config.md) |
| know what the HDF5 files contain | [Python data formats](python-data.md) |
| synthesize Hα and Ca II 8542 from an atmosphere | [Quick start: synthesis and inversion](quickstart-julia.md) |
| invert observations | [Quick start: synthesis and inversion](quickstart-julia.md#inversion), then the [reference](inversion-reference.md) |
| choose an LM solver, change its step policy or restart from a checkpoint | [Solvers, checkpoints and run logs](solvers.md) |
| look up a TOML key of a synthesis or inversion run | [FFNOInversion reference](inversion-reference.md#configuration-reference) |

## The trained model

The released model (**zaug**) has 3.18 M parameters, one network per species (H I and Ca II, six levels each, the last
the continuum). It was trained on six Bifrost/MULTI3D snapshots and validated on six others; see [The model](model.md).
Checkpoints are not in the repository.

## Citing

Please cite H. Mathur and T. Pereira (2026, in preparation). The code is released under the MIT License.
