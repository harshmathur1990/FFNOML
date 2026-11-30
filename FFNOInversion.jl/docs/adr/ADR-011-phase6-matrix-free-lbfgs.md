# ADR-011: Matrix-free gradients and bounded L-BFGS

Current solver scope (30 November 2026): L-BFGS remains available alongside
[globally coupled analytic LM](../matrix-free-lm.md). The latter uses dense adjoint rows for
tiny problems or matrix-free Krylov JVP/VJP for maps, with one global acceptance decision.
It is distinct from the discarded per-column finite-difference LM approach and from the
L-BFGS diagonal preconditioner described here. Both solvers can use the
[batched AD service](../hyades-batched-lm.md); changing solvers requires a fresh checkpoint.

## Status

Accepted locally. The production pullback chain and bounded L-BFGS implementation are complete. Olivia job 2072078 passed the target solver, recovery, layout-memory and CUDA/NCCL infrastructure gates. The corrected multi-GPU FSDP checkpoint/VJP and persistent Julia-to-FSDP service cases remain target-hardware acceptance gates.

## Decision

Gradient implementations extend `AbstractObjectiveGradient` and return the objective, a gradient in dimensionless scaled-control coordinates, and the number of complete forward evaluations consumed. This contract does not expose or allocate a dense spectral Jacobian. Module linearizations expose only JVP and VJP actions and are validated with dot products and Taylor remainders.

The control-map adjoint reverses the exact trilinear interpolation used by `expand_nodes`. Every MPI rank accumulates cotangents from its owned atmospheric tile and an all-reduction produces the replicated coarse-control gradient. The physical-to-scaled control factor is part of this pullback.

The scalable reference optimizer is bounded limited-memory BFGS. Rank 0 constructs and broadcasts the search direction and accepts or rejects Armijo trials. All ranks execute the same distributed objective and gradient route. Active-bound projected gradients define convergence. Rejected line-search sequences explicitly reevaluate the last accepted controls before checkpointing or returning.

L-BFGS checkpoints contain only coarse controls, scaled gradients, limited-memory vector pairs, convergence records, and capability/layout metadata. They contain no tile-owned atmosphere, population, or spectrum arrays and can restart with another compatible MPI/thread topology.

## Validation boundary

The exact-model test supplies a hand-derived VJP for the deterministic intensity fixture. It validates the gradient contract, distributed control-map adjoint, Taylor behavior, synchronized optimizer, rejection recovery, restart, and forward-call efficiency. `FiniteDifferenceObjectiveGradient` is retained for tests and debugging, not as the production large-control gradient.

The enabled chain now includes persistent multi-GPU FSDP FFNO VJPs,
distributed observation and node adjoints, scalar transfer, FFNO/Kurucz line
physics, Muspel/Wittmann local fallbacks, and a force-balance/regularization
composite action. The FFNO path combines FSDP parameter sharding with
distributed H-slab activations and activation checkpointing in eval-mode VJPs.
The complete mixed objective is tested against the centered oracle and by
Taylor remainder. GPU checkpoint behavior remains guarded by the bounded Olivia
production-FSDP directional regression and the end-to-end persistent-service
probe.

## Later changes (November 2026)

- Physical bounds are applied to the full field: points carried past a bound are held at it and their cotangent masked
  (the run had stalled on one point at a bound). The direction uses Bertsekas' ε-active set (`active_set_tolerance`).
- A failed line search clears the history and retries along the projected gradient before the run ends
  (`reset_history`).
- A trial whose FFNO input is non-finite is infeasible (objective Inf), like a non-converged equilibrium.
- Stopping on `objective_tolerance` needs `objective_patience` consecutive small iterations; the count is rebuilt
  from the checkpoint's history on resume. This and `step_tolerance` are stagnation stops (`converged = false`);
  only the projected-gradient tolerance marks convergence.
- The node model is STiC's (ADR-014). The two-loop recursion can start from a diagonal Gauss-Newton preconditioner,
  fixed or adaptive (ADR-015).
- Soft stops (stop file, job deadline) end at an iteration boundary with the outputs written; `resume` continues from
  the checkpoint.
