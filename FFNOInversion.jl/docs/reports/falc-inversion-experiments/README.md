# FALC inversion experiments (28–30 Nov 2026)

Can the FFNO-based inversion recover a known atmosphere? Hα and Ca II 8542 were synthesized from FALC with RH and
inverted on eagle7 from a cool FALC start (`start_cool.h5`).

Setup: one control column on a 5 × 5 grid, σ = 5×10⁻³ in normalized units, STiC-style value nodes with Hermite
interpolation, fixed population mesh with cubic column↔mesh interpolation, L-BFGS with the ε-active set. Unless
stated otherwise: 10 nodes per variable at log τ₅₀₀ = −8, −7, −6, −5, −4, −3, −2, −1, 0, 1.5 for T, vx, vy, vz, vturb,
and all vertical regularization terms `[4, 1, 3, 0, 0, 0, 1]`.

The same report as a page: `falc_report.html` (published at https://claude.ai/artifact/3aDQYtPMhZKv572xSgt2zY).
Figures and `metrics.json` come from `report_falc.py`, run in `ffnoml_data/models/zaug/ffnoinversion/falc_halpha_inv`.

## Short answer

| Lines | Result |
| --- | --- |
| Hα alone | Fits RH to χ² 0.13–3.0, but T is 1–3 kK off somewhere between log τ −6 and −1 (rms 660–1600 K over −5…0). No regularization strength fixes it. |
| Ca 8542 alone | Recovers log τ −3…0 to within about 300 K, but builds the transition region at log τ ≈ −4.7 (+9 kK at −5) and misses the core peaks (χ² 5.4). |
| Hα + Ca 8542 | Recovers T from log τ −5 to 0 to within about 250 K (rms 83 K); with the Hα core weighted ×3, rms 79 K and both lines fit (Hα 0.54, Ca 1.25). |

The two lines constrain different heights and break each other's degeneracies. Regularization alone did not do that:
it shapes the solution (velocities, smoothness) but did not move any Hα-only run toward FALC.

## All runs

χ² is the mean over wavelength points of ((fit − RH)/σ)², recomputed from each run's synthesis; "Hα core" is
6562.80 ± 0.5 Å. ΔT is inverted minus FALC [K]; rms ΔT is over log τ −5…0. FALC's vturb is about 5 km/s at log τ −5.

| Run | Nodes | Reg. | Iter. | Stop | χ² Hα | χ² Hα core | χ² Ca | rms ΔT | ΔT −6 | ΔT −5 | ΔT −4 | ΔT −3 | ΔT −2 | ΔT −1 | ΔT 0 | vturb −5 [km/s] |
| --- | --- | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Hα | 6/6/4 | 0 | 79 | line search | 2.96 | 3.94 | – | 1599 | −1844 | −1693 | −2050 | −1952 | −949 | +1630 | −82 | 1.04 |
| Hα | 10 | 0 | 54 | line search | 0.125 | 0.35 | – | 658 | −3087 | −1521 | +674 | +633 | −961 | +974 | −431 | 1.02 |
| Hα | 10 | 0.01 | 48 | tolerance | 0.265 | 0.63 | – | 915 | −2107 | −3109 | +535 | +580 | −426 | +1066 | −473 | 1.14 |
| Hα | 10 | 0.1 | 152 | tolerance | 0.829 | 2.24 | – | 1605 | +7137 | −1943 | −2050 | −1860 | −1814 | +1034 | −307 | 1.20 |
| Hα | 10 | 1 | 62 | tolerance | 3.00 | 7.61 | – | 1254 | +5121 | −266 | −1503 | −1941 | −893 | +1269 | −308 | 0.00 |
| Ca 8542 | 10 | 0.1 | 113 | tolerance | – | – | 5.39 | 2227 | +14961 | +8986 | −618 | +450 | −151 | +14 | −289 | 2.46 |
| Hα + Ca | 10 | 0.1 | 122 | tolerance | 4.43 | 10.9 | 0.41 | 83 | +8779 | +265 | −201 | +58 | +5 | −44 | +40 | 3.20 |
| **Hα + Ca, Hα core ×3** | 10 | 0.1 | 224 | tolerance | **0.539** | **1.31** | 1.25 | **79** | +7477 | −102 | +18 | +104 | −23 | −14 | −25 | 3.11 |

"line search": stopped on a failed line search; "tolerance": Δχ² below 10⁻⁵·max(χ², 1) (10⁻³ for the 0.01 and 1
runs). Run directories (`outputs/<case>`): `stic_rh_cool_v2`, `stic10_rh_cool`, `stic10_reg001_rh_cool`,
`stic10_reg01_rh_tol5`, `stic10_reg_rh_cool`, `stic10_reg01_ca`, `stic10_reg01_haca`, `stic10_reg01_haca_core3`.

## 1 · Which lines

![Hα alone, Ca 8542 alone, both, both with the Hα core ×3](fig3_lines.png)

![Temperature error against depth](fig4_temperature_error.png)

**Hα alone.** At regularization 0.1, Hα fits RH to χ² 0.83, but the atmosphere has a 2 kK-too-cold plateau from log τ
−5 to −2, a +1 kK bump at −1 and its transition region at −5.5. The Hα core forms over a wide height range, so a colder
middle chromosphere and a hotter photosphere can produce the same profile.

**Ca II 8542 alone.** Ca anchors the photosphere and lower chromosphere: from log τ −3 to 0 the error is under about
300 K, and −2 to −1 is within 150 K. Above that it fails: the transition region sits at log τ ≈ −4.7 with a cold pit to
3900 K at −4 under it, and the two small emission peaks in the 8542 core are not reproduced (χ² 5.4). This matches the
earlier 6-node Ca test (photosphere within ~100 K, chromosphere +3.5–5.5 kK at −5).

**Both lines.** Together the lines pin T from log τ −5 to 0 to within 265 K (rms 83 K), including the 4500 K minimum.
Hα also helps Ca: the joint fit reproduces the 8542 core peaks and reaches Ca χ² 0.41, better than Ca alone (5.4).

**Weighting the Hα core.** The joint fit left the Hα core too shallow (core χ² 10.9). Weighting 6562.80 ± 0.5 Å by 3
(×9 in χ²) brought the core to 1.3 and the whole line to 0.54, at a modest cost in Ca (0.41 → 1.25). Every level from
log τ −5 to 0 is then within about 100 K of FALC.

## 2 · Regularization

![Hα alone at regularize 0, 0.01, 0.1, 1](fig2_ha_regularization.png)

- **It does not cure the Hα degeneracy.** T rms over log τ −5…0: 658 K (0), 915 K (0.01), 1605 K (0.1), 1254 K (1).
  Each strength finds a different smooth atmosphere that fits Hα, none of them FALC.
- **It trades fit for smoothness.** Data χ² rises from 0.13 (0) to 0.27, 0.83 and 3.0; the Hα residual reaches ±4σ at 1.
- **It tames the velocities.** At 0.01, vz swings to ±1.3 km/s around log τ −3 to −2; at 0.1 it stays within ±0.26 km/s.
- **It removes the start's transition region.** `start_cool.h5` has 53.6 kK at the −8 node (initial regularization
  676); every regularized run removed or moved that feature first.
- **It biases vturb low.** The vturb slot uses type 3 (deviation from zero), which pulls vturb toward 0. No run
  recovers FALC's 5–8 km/s above log τ −5, and the regularized runs reach 0.03–0.06 km/s at log τ −1 (FALC ≈ 1 km/s).
- The joint runs all used regularize 0.1; no joint run without regularization was done, so this test cannot say how
  much the joint result depends on it.

## 3 · Code changes that mattered

![Hα alone, no regularization: 6/6/4 vs 10 nodes](fig1_nodes.png)

- **10 nodes per variable.** χ² 2.96 (6 nodes for T and vz, 4 for vturb) → 0.125, and the 2500 K floor at log τ −4
  disappeared.
- **Cubic column↔mesh interpolation.** Linear interpolation kinked the objective wherever a column point crossed a mesh
  height (mesh point 397 ↔ column point 63), which stalled L-BFGS; natural cubic splines with an exact adjoint removed it.
- **Fixed population mesh.** The adaptive mesh, rebuilt for every trial, made the objective jump (adjoint vs
  finite-difference gradient cosine 0.20, against 0.999997 on the fixed mesh).
- **ε-active set and the bound clamp.** A node a fraction of a kelvin above its bound blocked every step.
- **Non-finite trials rejected** (PR #75). A trial with NaN/Inf FFNO inputs crashed the first regularize 0.1 run.
- **Stopping rule.** A relative tolerance of 10⁻³ stopped runs after one slow iteration (the first Hα reg 0.1 run at
  iteration 22 with χ² 146; the first joint run at iteration 34). The runs above use 10⁻⁵.

## Caveats

- **Forward model vs RH.** Our forward model applied to FALC itself gives χ² ≈ 115 against RH in Hα and ≈ 108 in Ca,
  so a fit near χ² 1 needs an atmosphere that differs from FALC somewhere.
- **The transition region sits too low in every run** (log τ ≈ −5.5 instead of −7.5, hence +7 to +15 kK at −6): with
  nodes 1 dex apart a FALC-sharp rise cannot be represented between −8 and −6.
- **One column, one start.** Horizontally homogeneous 1-column tests from a single cool start; Bifrost has 63 504 columns.
- **Different start from the Bifrost runs.** `start_cool.h5` keeps FALC's transition region inside the column (53.6 kK
  at −8); the Bifrost FALC start is cut at log τ −8 (9.8 kK). The population mesh adds a transition region and 1 MK
  corona above every column in both cases.

## What this means for Bifrost

Hα alone should not be expected to recover the Bifrost atmosphere, however well it fits. The joint Hα + Ca II 8542
inversion is the configuration that recovered FALC, and weighting the Hα core helps further. Bifrost en024048 385 runs
(Hα, Ca 8542, joint; regularize 0.1, from FALC) were submitted on Olivia as jobs 3220517, 3220531 and 3220533; the
Hα-only job stopped at iteration 15 with χ² 84.
