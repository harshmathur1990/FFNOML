# Plan: remove repeated forward evaluations in the matrix-free LM

Status: fixes 1 (batched service), 2, 3 and 4 implemented on branch reuse-forward-evaluations (3 Dec 2026);
fix 1 for the FSDP service (Olivia) not yet. Findings while implementing:

- Fix 3 applies only to runs whose controls are corrections to the reference atmosphere. With
  `node_model = "value"` (the production runs) the factory predicts the raw starting atmosphere and iteration 0 the
  atmosphere rebuilt from the node values, a different atmosphere: not a repeat.
- Fix 1 keeps the boundaries only in host RAM (`FFNO_BATCHED_VJP_CACHE`, default on); with
  `FFNO_BATCHED_CHECKPOINT_DIR` the files are still removed after every request.
- The workspace cache (fixes 2, 4) is cleared by every `apply_control_maps!` on the problem, the one entry point that
  changes the controls (objective, gradient trial points, regularization curvature); derivative products only read the
  workspace.

The matrix-free LM evaluates the same atmosphere more than once. Four places repeat work; they are listed by expected
saving. Each fix must give results identical to the current code (same objective, gradient, steps and outputs, to the
last bit where the arithmetic is unchanged), so every fix is tested against the current path.

## Measurements to collect first

Run `ffnoml_data/analysis/hyades_eagle9_lm_haca_hacore3_20261203` (joint Hα + Ca II 8542, Bifrost en024048 252 × 252,
fixed 452-height mesh, 16 hyades ranks × 32 threads, batched service on eagle9's 2 × MI100, batch caps 32 depth planes /
16 rows). From its run log and `diagnostics/ffno-fsdp-service-*.log`:

| Quantity | Value |
| --- | --- |
| PREDICT per species (steady) | ~155 s |
| One forward evaluation (equilibrium + Ca + H + synthesis) | ~5.5 min |
| PREDICT per species, eagle7 (4 × T4, batch caps 16/8, boundaries in RAM) | ~123 s |
| VJP per species, eagle7 | 620 s (Ca, iteration 1 gradient; ~5 × a prediction); service RSS ~108 GB |
| VJP per species, eagle7, 5 × T4, forward pass reused (fix 1) | 541 s Ca, 634 s H (probes; 566 s and 664 s for the gradient VJPs without reuse): the reverse pass dominates, fix 1 saves ~4–5 % |
| JVP per species | pending |
| CG iterations in iteration 1, total iteration 1 time | pending |
| eagle9 peak host RAM during VJP / JVP | VJP: did not fit. The service reached 116 GB resident (123 of 124 GB used, swapping, GPUs idle) before the first reverse block finished, with the four block boundaries already on disk (41 GB); run stopped 3 Dec 2026 19:18 |

The reverse pass of one block keeps every intermediate field of that block on its tape (spectral, vertical and fusion
branches, five normalizations, activations, residual sums, pointwise and MLP layers: of order 15 fields of 10.3 GiB at
252² × 452), so a full-map batched VJP needs well over 124 GB of host RAM regardless of where the boundaries are kept.
This bounds fix 1 too: a host for the full map needs either more RAM (eagle7: 502 GB) or finer recomputation inside a
block.

The share of an iteration spent in VJPs decides how much fix 1 is worth; the iteration time decides whether fixes 2–4
matter at all.

## Fix 1: every VJP recomputes the FFNO forward pass (service side)

**What repeats.** The FFNO services keep no state between calls. In one LM iteration the gradient VJP, the curvature
probe VJPs, the VJP of every CG step and the JVPs (every CG step and the predicted reduction) are all taken at the same
atmosphere. The batched VJP (`ffno_batched_derivatives.vjp_si`) first runs the whole forward pass to save the four block
boundaries, then recomputes one block at a time for the reverse pass. The forward pass is the same for every VJP of the
iteration: about 23 per species with 20 CG steps (1 gradient + 2 probes + 20 CG). The FSDP service
(`ffno_fsdp_runtime.vjp_local`) has the same pattern.

**Fix.** Keep the block-boundary checkpoints of the current linearization point between calls.

- Key: model name plus a hash of the request inputs (features, heights, dx, dy). A request with another key replaces the
  cache, so at most one linearization point per model is held. A new `FORGET` command (or the key change itself) frees
  it.
- VJP with a cached key skips its forward pass and starts from the stored boundaries. JVP keeps computing its primal:
  each local operation produces value and tangent together (`torch.func.jvp`), so a stored boundary does not remove the
  per-operation primal work.
- Memory: one boundary is width × depth × nx × ny × 4 B = 10.3 GiB at 96 × 452 × 252²; four per species, 41 GiB, 82 GiB
  for H and Ca. That does not fit next to the working set in eagle9's 124 GB RAM. Options, in order:
  1. rank 0's host (hyades2 has ~950 GB free): the service sends the boundaries once per linearization point
     (~35 s per species at 10 Gb/s) and fetches them per VJP, or rank 0 keeps them and streams them back with each VJP
     request;
  2. a scratch file system on the service host (no fast local disk on eagle9: /tmp is 20 GB);
  3. on Olivia (FSDP), each rank keeps its own slab's boundaries in host or GPU memory, which needs no transfer.
- Expected saving: about one forward pass per VJP, roughly a third of each VJP; on eagle9 of order
  23 × 2 × 155 s ≈ 2 h per iteration (to be confirmed by the measured VJP time).

**Tests.** Cached and uncached VJPs give identical feature cotangents (CPU and GPU, both batch shapes); a changed input
invalidates the cache; the cache is released on `FORGET` and on shutdown; peak memory of a cached VJP is below an
uncached one. Service protocol test for the new command.

## Fix 2: every LM iteration evaluates the current atmosphere again

**What repeats.** `matrix_free_lm_invert!` starts each iteration with `coupled_residual_linearization`
(`MatrixFreeLM.jl:241`), which calls `evaluate_objective!` (`MatrixFreeResiduals.jl:136`). The atmosphere is always the
one evaluated last: iteration 0's evaluation, or the accepted trial step of the previous iteration. Equilibrium recording
is switched on for the whole LM (`MatrixFreeLM.jl:205`), so the workspace already holds everything the derivatives need.

**Fix.** Record in the problem which control vector the workspace was last evaluated at, and with which record setting
(`evaluate_objective!` sets it; anything else that changes the workspace clears it). `coupled_residual_linearization`
reuses the stored evaluation when the parameters are identical and recording was on, and evaluates otherwise.

- Before relying on it: confirm that nothing between the trial evaluation and the next linearization changes the
  workspace (the predicted-reduction JVP, `log_memory`, `_lm_checkpoint`), and that `residual_jvp`/`residual_vjp` leave
  the primal state untouched.
- A rejected trial overwrites the workspace, so the linearization after it (`dirty`) must still evaluate; the cache key
  makes that automatic.
- Expected saving: one forward evaluation per iteration (~5.5 min on eagle9).

**Tests.** With a counting stub population model: the number of PREDICT calls per accepted iteration drops by one; the LM
history (objective, damping, ratios, steps) is bit-identical with and without the reuse, for accepted and rejected
trials and on restart.

## Fix 3: the factory's prediction is repeated by LM iteration 0

**What repeats.** The model factory predicts the populations of the starting atmosphere; LM iteration 0 evaluates the same
atmosphere again. The reuse path exists (`prepared_initial_available`, `forward!(...; reuse_prepared=true)`), but the LM
turns it off (`MatrixFreeLM.jl:206`) because the factory's equilibrium was reconstructed without recording.

**Fix.** At LM start, redo only the equilibrium with recording on (seconds), check that its outputs (heights, nₑ, ρ, the
FFNO features) are identical to the prepared ones, and if so reuse the prepared populations; otherwise predict as now.

- Expected saving: one forward evaluation per run.

**Tests.** PREDICT count at start-up drops by one; iteration 0's objective is identical; a deliberately different
starting atmosphere still predicts.

## Fix 4: the final evaluation for the outputs

**What repeats.** After the solver, `Execution.jl:402` evaluates the final parameters again to write the outputs. The LM
leaves the workspace at that state (the accepted trial, or the re-evaluation after exhausted damping trials).

**Fix.** Use the same cache as fix 2: skip the evaluation when the workspace already holds the final parameters.

- Expected saving: one forward evaluation per run.

**Tests.** Outputs (synthesis, atmosphere, populations, provenance) are identical with and without the reuse.

## Fix 5 (nice to have, not scheduled): the factory's prediction in value-node inversions

**What is wasted.** The model factory reconstructs the equilibrium of the starting atmosphere file and predicts its
populations (Ca + H: ~3.7 min on 5 × T4, seconds on Olivia), then builds the synthesis setup. The setup needs only the
population arrays (level counts, references; every forward run overwrites their values). With `node_model = "value"`
iteration 0 evaluates the atmosphere rebuilt from the node values, not the file's, so the factory's prediction never
enters the objective: it only checks early that the FFNO service starts and returns finite populations. Forward-only
runs and correction-mapped inversions do use it (`reuse_prepared`, fix 3).

**Fix (either).**

- Build the model on the node-rebuilt atmosphere: apply the initial control maps before the factory runs, so its
  prediction is iteration 0's and fix 3's reuse covers it.
- Or skip the prediction in the factory for value-node inversions and only allocate the population arrays (a cheap
  service health check, e.g. a small PREDICT, keeps the early failure).

Either needs a change to the factory template (`model_factory.jl` in the run directories) and to the problem set-up in
`Execution.jl`. Saving: one forward evaluation per run.

## Not repeated (keep)

- The linearization after a rejected trial: the trial overwrote the workspace. Avoiding it would need a full copy of the
  workspace state (populations, equilibrium tape, synthesis caches).
- The re-evaluation on restart: a deliberate consistency check against the saved objective.

## Order

1. Collect the measurements above from the eagle9 run.
2. Fixes 2–4 together (Julia only, one cache, small): full FFNOInversion test suite.
3. Fix 1, if the measured VJP share justifies it: first in the batched service (eagle9), then the FSDP service (Olivia);
   full Python and Julia suites, then a short eagle9 run comparing iteration times and results with the current code.
