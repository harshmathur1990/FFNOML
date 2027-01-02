# Known limitations

## Populations

* The networks were trained on Bifrost simulations solved with MULTI3D (H I and Ca II, six levels each). Atmospheres far
  outside the training range (temperatures, densities, heights) are extrapolation.
* Only Hα and Ca II 8542 have been compared with RH or MULTI3D. Other lines of the two atoms use the same populations
  without such a comparison; resonance lines (Lyman, Ca II H and K) need PRD, which is not implemented.

## Synthesis and inversion

* Non-PRD synthesis only. Full Stokes covers the Zeeman effect of the lines in LS coupling, with field-free populations:
  no Hanle effect, atomic polarization or Paschen-Back effect.
* The equilibrium is HSEMHS column hydrostatic equilibrium; the MHS modes are not yet available in the inversion.
* An inversion runs the networks on the fixed population mesh, never on the columns' own heights. Those heights move
  with the equilibrium at every trial, and the adjoint would then need the network's derivative with respect to height,
  which costs about three times the GPU memory of a VJP; on the fixed mesh the heights are constant and that derivative
  is not needed. The adaptive mesh is not used either: it changes with every trial atmosphere and breaks the gradient.
* Reverse mode needs more host memory than forward prediction: size a crop first.
* Hα alone does not determine the atmosphere: on FAL-C, Hα-only fits reached χ² 0.13–3 with T off by 1–3 kK; Hα with
  Ca II 8542 recovered log τ₅₀₀ −5 … 0 to about 250 K.
* bf16 in the services is for forward runs only; its derivatives are not validated for inversions.
* A service of several ranks streams a map that does not fit its GPUs more slowly than one process with the same GPUs:
  its ranks exchange the 2D FFTs' transposes. On one machine, run it as one process (the default).
* With a prescribed nₑ (the density backend, in development), four inputs still use the EOS's electron density at
  (T, P): the hydrogen ionisation, neutral-H broadening, the LTE Kurucz populations of the LTE EOS and the population
  mesh's extensions (`[electron_density] source = "eos"` has one nₑ throughout). See [What a run computes](physics.md#prescribed-density-and-electron-density-in-development).
* The density backend (in development) on log τ and log m: the default total-pressure alignment assumes lateral
  balance of P + B²/(2μ₀) at one height for the column offsets (not for ρ); its derivative kinks where the reference's
  crossing moves to another level, and columns whose bottom lies below the reference are placed by a hydrostatic
  extrapolation. P_ref and m₁ are those of the initial atmosphere for the whole run. Only temperature and magnetic
  controls enter it, and the density correction q (ρ = ρ_ref 10^q, nₑ prescribed or the EOS's); column mass and τ off the
  τ axis reach no spectrum yet. The density regularization acts on the native coordinate surfaces only; regularization at
  common geometrical heights is not implemented. With an HSE or MHS reference the correction's response (P, nₑ, χ₅₀₀, z)
  comes from the density pipelines' conventions (trapezoids in z, the frozen anchors), applied to HSEMHS's state as a
  ratio or difference; the column mass written out is the corrected pipeline's.
* Inclined views sample the columns on one fixed ray height mesh, with constant values outside a column's height range.
* Output files of a run are overwritten; use a new run directory per experiment.

## Python pipeline

* Dataset, solving-set, prediction and checkpoint outputs are never overwritten; delete them to rebuild.
* `--train`, `--predict` and `--fsdppredict` run in float32; bf16 exists only in the inversion services, for inference.
* Grouped patch datasets keep each snapshot's native depth, so `BATCH_SIZE` must be 1.
* Some output names still contain historical strings such as `s5`; they are only names.

