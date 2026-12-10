# Known limitations

## Populations

* The networks were trained on Bifrost simulations solved with MULTI3D (H I and Ca II, six levels each). Atmospheres far
  outside the training range (temperatures, densities, heights) are extrapolation. FFNOInversion therefore predicts on a
  height mesh inside the training range and extends columns above and below it.
* Only Hα and Ca II 8542 have been compared with RH or MULTI3D. Other lines of the two atoms use the same populations
  without such a comparison; resonance lines (Lyman, Ca II H and K) need PRD, which is not implemented.

## Synthesis and inversion

* Stokes I and non-PRD synthesis only.
* The equilibrium is HSEMHS column hydrostatic equilibrium; the MHS modes are not yet available in the inversion.
* An inversion runs the networks on the fixed population mesh: the adaptive mesh changes with every trial atmosphere and
  breaks the gradient.
* Reverse mode needs more host memory than forward prediction: size a crop first.
* Output files of a run are overwritten; use a new run directory per experiment.

## Python pipeline

* Dataset, solving-set, prediction and checkpoint outputs are never overwritten; delete them to rebuild.
* `--train`, `--predict` and `--fsdppredict` run in float32; bf16 exists only in the inversion services, for inference.
* Grouped patch datasets keep each snapshot's native depth, so `BATCH_SIZE` must be 1.
* Some output names still contain historical strings such as `s5`; they are only names.

The package's own list, in more detail: [Known limitations of FFNOInversion](inversion-reference.md#known-limitations).
