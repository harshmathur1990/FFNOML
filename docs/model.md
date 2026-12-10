# The model

## What it maps

FFNO3D maps the state of a whole atmosphere cube to the NLTE populations of one species, on the simulation's own height
grid:

```text
[B, Cin = 6, D, H, W]  ──►  [B, Cout = levels, D, H, W]
```

| Input channel | Units (before normalisation) |
|---|---|
| log₁₀ T | K |
| vx, vy, vz | km s⁻¹ |
| log₁₀ nₑ | m⁻³ |
| log₁₀ ρ | kg m⁻³ |

besides the heights of the levels (`z_scale`, per column) and the horizontal spacing dx, dy, which the operators use as
physical coordinates. The targets are log₁₀ of MULTI3D's NLTE populations [m⁻³], one channel per level; predictions are
written back as populations in m⁻³. Channels are normalised with the mean and standard deviation of the training set,
stored in every checkpoint.

## The output head

The last layer does not predict the populations directly. Per species it gives one departure value δᵢ per level and one
total correction u:

```text
n_i     = n_total × share_i
n_total = ρ / m × 10^s,        s = 6 tanh(u / 6)                      (m: mass per atom of the species)
share_i = softmax(ln f*_i + δ_i),  δ_i = ln b_i up to a constant common to the atom's levels
```

f*ᵢ(T, nₑ) is MULTI3D's own LTE level fraction (Saha–Boltzmann with its Debye lowering and atom data), computed in the head
from the input T and nₑ. bᵢ = nᵢ/nᵢ(LTE) is the departure coefficient, so δ = 0 gives MULTI3D's LTE populations and the
network learns only the departures from LTE and a small correction of the total. With δ = 0 the head reproduces MULTI3D's
stored LTE populations to 1.3 × 10⁻⁵ dex. The head adds no parameters.

## Architecture

Each of the four blocks has

* a **horizontal spectral branch**: a 2-D FFT on each height plane, with weights that are a learned function of the
  physical wavenumber (so the network works on any dx, dy and box size);
* a **vertical branch**, `HeightSpectralConv`: a spectral convolution along height on each column's own heights, keeping
  only the wavenumbers the column's level spacing resolves;
* pointwise side paths, and a GroupNorm that weights every level by the height it stands for, so nothing counts grid
  points in any direction.

## The released model (zaug)

The defaults of `ffno/config.py` are this model, for H I and Ca II alike.

| Setting | Value | What it does |
|---|---|---|
| `width`, `n_layers` | 96, 4 | hidden channels, blocks |
| `z_reference_length`, `z_min_wavelength` | 40 Mm, 0.04 Mm | period of the height operator and its shortest wavelength (1001 modes) |
| `z_feature_wavelength` | 0.3 Mm | scale on which the frequency MLPs see the vertical wavenumber |
| `freq_mix_rank` | 8 | low-rank per-wavenumber channel mixing, horizontal and vertical |
| `LAM_TOTAL` | 0.3 | loss = data loss + 0.3 × species-total term |

3.18 M parameters. Training on six snapshots, validation on six others (`TRAIN_SPLIT`, `VAL_SPLIT`), in two stages:
first without, then for 400 epochs with **height augmentation** (`FFNOML_AUGMENT_Z=1`): every patch also appears cut to a
random window of its levels and to a random uneven selection of them, so the network sees many vertical grids.

| Species | Training job | Best epoch (of 400) | Validation data loss |
|---|---|---|---|
| H | 3087598 | 174 | 4.243 × 10⁻³ |
| Ca II | 3087628 | 240 | 1.060 × 10⁻² |

Older architectures (the paper model, which predicted log₁₀ populations directly) load only with FFNOML `main` of their
time; this version builds only zaug.

## Diagrams

The data flow of the network, drawn from `ffno/models/ffno_model.py`:

{% include-markdown "ffno_model_flowchart.md" start="## Full Forward Pass" %}
