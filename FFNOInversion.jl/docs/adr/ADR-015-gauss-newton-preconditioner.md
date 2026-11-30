# ADR-015: Diagonal Gauss-Newton preconditioner for L-BFGS

Current solver scope (30 November 2026): L-BFGS remains available alongside
[globally coupled analytic LM](../matrix-free-lm.md). The latter uses dense adjoint rows for
tiny problems or matrix-free Krylov JVP/VJP for maps, with one global acceptance decision.
It is distinct from the discarded per-column finite-difference LM approach and from the
L-BFGS diagonal preconditioner described here. Both solvers can use the
[batched AD service](../hyades-batched-lm.md); changing solvers requires a fresh checkpoint.

## Status

Accepted (PR #80, 30 November 2026). Off by default (`preconditioner = "none"`).

## Context

L-BFGS starts its two-loop recursion from one scalar, sᵀy/yᵀy, for all controls. The controls' curvatures differ by orders
of magnitude: on FALC photospheric T at log τ −1 had log10 curvature 3.4 while most chromospheric nodes, velocities and
vturb had −0.2 or less. On Bifrost en024048 385 (252² columns, 50 nodes each, 3.2 M controls) the chromosphere, vz and
vturb had hardly moved from the start after 100 iterations, while the photosphere converged.

## Decision

Start the recursion from D⁻¹ (scaled by sᵀy/yᵀD⁻¹y), D = diag(2/N JᵀJ) + diag(H_reg):

- the data part by Hutchinson's estimator, E[(Jᵀz)²] over Rademacher probes z in data space. Each Jᵀz is one forward
  model and one adjoint, with the residual input replaced by w z/σ and the regularization left out
  (`objective_gradient!(...; probe = k)`). Signs come from SplitMix64 of (probe, rank, index); the low bit of Base.hash
  of a tuple was not random (probes 1 and 2 identical, 3 their negation);
- the regularization part from the difference of two regularization gradients (`regularization_curvature`),
  with no forward model. This is a local finite-difference approximation: Hermite controls and full-field clamps
  make the composition nonquadratic in the controls;
- probes are drawn one at a time until the relative standard error is at most `preconditioner_tolerance` (2 … 32);
- `grouping = "node"` averages over the columns per variable and node; `"parameter"` keeps each control's own;
- the floor, a fraction of the largest entry, bounds inverse-diagonal ratios. The separate `preconditioner_max_step`
  scales the entire direction to cap the initial trial displacement; the floor does not bound physical step ratios.
  History resets retain the diagonal, and probe loops respect evaluation budgets and soft stops.

`preconditioner = "adaptive"` starts without it and escalates at each stall (the patience stop, or a line search that
fails along the gradient): none → node → parameter; a stall at parameter ends the run. Each switch clears the history.
The stage is kept beside the checkpoint so a resume continues at it.

## Alternatives considered

Per-column Levenberg-Marquardt with colored finite-difference response functions (as STiC) was implemented and dropped:
its per-column accept/reject drove λ to its maximum on the coupled FFNO forward model. Per-column line searches have the
same coupling problem.

## Consequences

Measured so far: FALC joint Hα + Ca 8542 data χ² 1.30 at iteration 115 against 2.42 for the plain run's end, with T at log τ
−5 +605 K off FALC against +265 K. A first version without the regularization's curvature let weakly constrained controls
take runaway steps (vy spread 1.4 km/s, T at log τ 1.5 spread 2 kK) and fell behind plain L-BFGS on a 21 × 21 Bifrost crop;
with it, on from the start, the crop was still behind plain (data χ² 34.0 against 25.0 at iteration 110). The adaptive mode
is the intended use: it costs nothing until plain L-BFGS stalls. Being diagonal, it does not capture the trade-off between
neighbouring nodes.
