# Solvers, checkpoints and run logs

The solver fits one atmosphere cube to all selected spectra. FFNO populations, observation transforms and horizontal
regularisation couple columns; MPI distributes the work, while acceptance uses the global objective. Choose the solver
in `[solver]` of the run's TOML file. Defaults below are from the current source, not the example files, which sometimes
override them.

## Choose a solver

| `method` | Use | Derivatives and linear algebra |
|---|---|---|
| `"lbfgs"` (default; `"bounded_lbfgs"` is an alias) | bounded optimisation with a short history of gradient differences | matrix-free adjoint gradients; no inner CG solve |
| `"lm"` | bounded Levenberg–Marquardt with global trial acceptance | analytic residual derivatives; dense or matrix-free linear solve |
| `"prototype_pattern_search"` | small validation problems | derivative-free reference solver |

Both production solvers use MPI and Julia threads and can use the FSDP or batched GPU service. LM usually makes more
GPU derivative requests per outer iteration: each Krylov step applies a JVP and a VJP through the complete model.
Compare time and objective decrease, rather than iteration counts alone.

L-BFGS settings, its Armijo search and its optional diagonal Gauss–Newton preconditioner are [below](#l-bfgs).
LM's `preconditioner` values are separate from L-BFGS's.

## A matrix-free LM configuration

Replace the existing `[solver]` table with this one; keep the run's inputs, controls, equilibrium, population mesh and
observation settings. These are illustrative explicit settings, not an accuracy or performance prescription.

```toml
[solver]
method = "lm"
jacobian = "analytic"
linear_solver = "krylov"
max_iterations = 40
cg_max_iterations = 20
cg_relative_tolerance = 0.1
initial_damping = 0.01
damping_policy = "legacy"
maximum_scaled_step = 1.0
step_limit_policy = "line_search"
line_search_min_step = 0.015625
line_search_max_step = 8.0
line_search_min_gain = 0.01
preconditioner = "block_diagonal"
preconditioner_block_shape = [7, 7, 7]
preconditioner_block_size = 2048
preconditioner_shrinkage = 0.5
curvature_probes = 2
checkpoint_path = "outputs/inversion.checkpoint"
checkpoint_every = 1
stop_file = "outputs/STOP"
resume = false
```

`step_limit_policy` defaults to `"fixed"`; line search is an explicit choice. The
[inversion example](../examples/inversion/inversion.toml) supplies a complete run configuration.

### Dense or Krylov

| Key | Default | Meaning |
|---|---|---|
| `jacobian` | `"analytic"` | the only value: every derivative is analytic, there is no finite-difference fallback |
| `linear_solver` | `"auto"` | `"dense"` builds JᵀJ and solves exactly: exact steps, but memory and one adjoint per data point, so only for a few hundred controls (tests, single columns). `"krylov"` solves with conjugate gradients using only J v and Jᵀ w products: any size. `"auto"` picks dense up to `maximum_parameters` |
| `maximum_parameters` | 256 | the `auto` switch point, and the largest dense problem |
| `maximum_jacobian_bytes` | 1000000000 | dense LM refuses a Jacobian larger than this |
| `cg_max_iterations` | 20 | CG steps per linear solve. Each costs one JVP and one VJP per species through the whole model, so it sets most of an iteration's time. A capped solve can still give a good step (the outer test judges it); raise it when steps are poor and `relative_residual` stays high, lower it when steps are accepted with ratios near 1 anyway |
| `cg_relative_tolerance` | 0.1 | CG stops when the residual of the linear system has fallen by this factor. 0.1 is an inexact Newton step, usually enough far from the solution; tighter (0.01) near the end of a fit, at more CG steps |

Dense LM assembles analytic adjoint rows and is a small-problem reference. Krylov applies `Jv` and `Jᵀw` without storing
the Jacobian or normal matrix. With scaled controls `x` and the data plus regularisation residual vector `r`, it solves

```text
(2 JᵀJ + λD) δ = −2 Jᵀr
```

Here `D` is the estimated, floored curvature diagonal. The block preconditioner accelerates this solve; it does not
replace the global operator with independent blocks. A 252 × 252 map with ten nodes in each of five parameters has
3,175,200 controls, so use Krylov.

An inner solve that reaches its iteration cap can still propose a useful outer step. The outer test requires positive
predicted and actual decrease in the **total** objective and an actual/predicted ratio greater than `acceptance_ratio`.
The damping penalty is excluded from that physical objective. Increasing the CG cap costs more JVP/VJP calls and does
not guarantee fewer outer iterations. The CG tolerance is not automatically tightened.

### Supported analytic paths

Krylov requires recorded HSEMHS column-HSE tangents on `log10tau500` or `log10m`, a fixed population mesh and analytic
derivatives for every synthesis contributor. Native-z HSE tangents are not yet supported by Krylov. Production Muspel
H/Ca synthesis and production Kurucz LTE opacities have analytic derivatives, including the supported Wittmann EOS
states. The Kurucz path compiles native AD code from the pinned dependency with `CXX` (default `g++`); a compiler and
the corrected pinned Wittmann sources are required. Unsupported custom backends are rejected. NLTE hydrogen
derivatives require states inside its EOS table.

## Damping and step length

| Key | Default | Meaning |
|---|---|---|
| `initial_damping` | 0.01 | λ at a fresh start. Large λ gives short, gradient-like steps; small λ, Gauss–Newton steps. It adapts by itself (halved after good steps, ×4 after rejected ones), so the start matters only for the first iterations; raise it if the first steps are rejected |
| `minimum_damping`, `maximum_damping` | 1e-12, 1e12 | bounds on λ; a resume starts from the checkpoint's λ moved into them. `initial_damping` must lie within them also on a resume, where it is not used: a config that changes only the bounds so that they exclude it is rejected before the checkpoint is read, so move `initial_damping` with them |
| `damping_floor_rule` | `"median"` | Krylov LM: D, the curvature diagonal that scales the damping and the preconditioner, is floored at its median over the free controls. `"max"` floors it at `damping_floor` × its largest entry: one control with a huge curvature (a zig-zag column) then floors almost every entry, the preconditioner becomes nearly the identity and CG stalls. Keep `"median"` |
| `damping_floor` | 0.001 | with `"max"`, and in dense LM: the floor as a fraction of the largest entry |
| `damping_policy` | `"legacy"` | how λ changes after an accepted step. `"legacy"` halves it when the gain ratio exceeds 0.75. `"cg_aware"` halves it only if CG also met its tolerance (a high ratio after a capped solve says the model fits along the step, not that the system was solved), holds it for ratios 0.25–0.75 and doubles it below 0.25. Try `"cg_aware"` when λ falls to `minimum_damping` while CG keeps hitting its cap. `"continuous"` scales λ by max(1/3, 1 − (2ρ − 1)³) after every accepted step (×1.5 at ρ = 0.1, unchanged at 0.5, ÷3 at 1), never lowering it after a capped CG solve or a step the line search shortened; use it, with `minimum_damping`/`maximum_damping` as the band, when the ratios stay in a narrow range and the other two drift to one extreme |
| `acceptance_ratio` | 0.001 | a trial is accepted when the objective falls and actual/predicted decrease exceeds this. Small values accept any real improvement |
| `maximum_damping_trials` | 12 | trials per iteration (rejections, shorter retries, line-search steps); when they run out without an accepted step the run ends |
| `maximum_scaled_step` | 1.0 | the largest change of any control in one step, in units of its `scale` (1000 K, 1000 m/s in the examples). The whole step is shortened uniformly to fit. Smaller values are safer far from the solution (FFNO populations respond nonlinearly), larger ones faster near it; `step_limit_policy` can adapt it |
| `step_limit_policy` | `"fixed"` | `"fixed"`: `maximum_scaled_step` every trial. `"adaptive"`: a radius that grows after good steps and shrinks after bad ones. `"line_search"` (Krylov): start at `maximum_scaled_step` and double along the direction while that pays (one forward run per doubling, no new CG). On a 21 × 21 crop, line search gained 54 % more in six iterations than the fixed radius |
| `minimum_step_radius`, `maximum_step_radius` | 0.01, 4.0 | adaptive: bounds of the radius |
| `step_contractions` | 2 | adaptive: shorter retries of a rejected direction before λ rises and a new CG solve starts |
| `line_search_min_step`, `line_search_max_step` | 0.015625, 8.0 | line search: the shortest and longest step, in units of `maximum_scaled_step` (never beyond the raw CG step) |
| `line_search_min_gain` | 0.01 | line search: a doubling is kept only if it adds this fraction of the gain so far |

A radius of 1 means no component changes by more than its configured control `scale` before bounds are applied. The
whole direction is scaled uniformly, then projected onto parameter bounds. It is not a cap in kelvin or m/s common to
all parameters.

* **Fixed:** use `maximum_scaled_step` for every trial.
* **Adaptive:** grow the radius by 1.5 after an accepted ratio above 0.75 only if the radius set the final step length;
  hold it for intermediate ratios, and halve it below 0.25 or after rejection, within the configured bounds. A rejected
  direction can be retried shorter before recomputing CG. This scales the CG direction; it does not solve a trust-region
  subproblem.
* **Line search:** each new CG direction starts at `maximum_scaled_step`. After an accepted initial trial, try successive
  doublings while they add sufficient actual objective decrease, up to `line_search_max_step` times the initial cap and
  never beyond the raw CG step. These expansions use forward evaluations, not new CG solves or JVPs. Keep the best
  qualifying step; stop expanding at the first failed improvement. Expansions are judged by this actual-gain test,
  rather than a new actual/predicted-ratio test. If the initial trial is rejected, halve the step at the same damping
  down to `line_search_min_step`; if shorter retries fail or exhaust the trial budget, the run may terminate.

For a rejected direction that cannot be retried shorter, λ increases by 4 before a new solve, subject to the trial
budget. After acceptance, `legacy` halves λ for a ratio above 0.75 and otherwise holds it. `cg_aware` halves it above
0.75 only if CG met its tolerance, holds it after an unsolved high-ratio step or a ratio from 0.25 to 0.75, and doubles
it below 0.25. `continuous` multiplies it by max(1/3, 1 − (2ρ − 1)³), a factor without thresholds that rises below a
ratio of 0.5 and falls above it, and never lowers it unless CG converged and the step was accepted at its full length
(no shorter retry). These policies are independent of the step-limit policy.

## Spatial block preconditioning

| Key | Default | Meaning |
|---|---|---|
| `preconditioner` | `"block_diagonal"` | `"block_diagonal"`: blocks of neighbouring columns × depth nodes × variables, estimated from the probes ([below](#how-the-block-preconditioner-is-built)); `"diagonal"`: Jacobi, D alone. Krylov only |
| `curvature_probes` | 2 | VJP probes per iteration for D and the blocks. More probes give a better D and blocks (fewer CG steps), each at the cost of one VJP per species; 0 uses the identity |
| `preconditioner_block_shape` | `[7, 7, 7]` | the largest block in x columns, y columns and depth node planes; 0 in depth means all planes. Larger blocks capture more coupling but are estimated from the same few probes. `[1, 1, 0]`: one block per column |
| `preconditioner_block_size` | 2048 | the most controls in a block; a shape that exceeds it is refused at start-up |
| `preconditioner_shrinkage` | 0.5 | how much of the sketched off-diagonal coupling the blocks keep, in [0, 1): 0 is Jacobi, near 1 trusts the noisy sketch fully ([below](#how-the-block-preconditioner-is-built)) |

These blocks **couple neighbouring columns, variables and depth nodes inside each tile**. The depth axis is the native
inversion coordinate, so log-tau nodes form depth planes in a log-tau inversion. There are no preconditioner entries
between tiles; the full JVP/VJP operator still includes cross-tile coupling.

Tiles are balanced within the maximum shape. Ten node planes with a depth extent of 7 become 5 + 5, so five variables
on matching ten-node grids give `7 × 7 × 5 × 5 = 1225` controls per block, not 50 or 343. The actual sizes and block
count are printed at startup. Different control grids form separate families; differing node lists use their sorted
union. `[1,1,0]` restores whole-column grouping and its legacy size-cap splitting.

The blocks are probe estimates, not exact local Jacobians. Compact Woodbury factors avoid storing dense block
matrices. The same probes supply the diagonal and block correlations; blocks add no derivative requests beyond those
probes. Zero probes select identity curvature and scalar preconditioning. Dense LM ignores the Krylov preconditioner
settings.

### How the block preconditioner is built

Every iteration draws `curvature_probes` = K random sign vectors zₖ in residual space and computes one VJP each,
sₖ = √(2/K) Jᵀzₖ. The columns sₖ form the sketch S (controls × K); on average S Sᵀ = 2JᵀJ, the Gauss–Newton
curvature, and the diagonal of S Sᵀ (floored by `damping_floor_rule`) is D, the scaling of the damping term. CG then
solves (2JᵀJ + λD) δ = −2Jᵀr with, on each block B of `preconditioner_block_shape`, the approximation

```text
M_B = (1 + λ − ρ) D_B + ρ S_B S_Bᵀ,      ρ = preconditioner_shrinkage
```

and nothing between blocks. Since diag(S Sᵀ) ≈ D, the diagonal of M_B is about (1 + λ) D whatever ρ is; ρ only sets
how much of the sketched off-diagonal curvature (correlations between neighbouring columns, depth nodes and
variables) the preconditioner believes:

| `preconditioner_shrinkage` | Effect |
|---|---|
| 0 | Jacobi: M = (1 + λ) D, no coupling (the same as `preconditioner = "diagonal"`) |
| 0.5 (default) | half of the sketched coupling; safe with the default two probes |
| towards 1 | trusts the sketch fully. With K = 2 the sketch has rank 2 per block and its off-diagonal entries are noisy, so the preconditioner can point CG the wrong way; raise `curvature_probes` before raising ρ |

Values must lie in [0, 1): the (1 + λ − ρ) D part keeps every block positive definite. Each extra probe costs one VJP
per iteration and sharpens both D and the off-diagonal estimate. Signs that the preconditioner helps: fewer CG
iterations for the same `cg_relative_tolerance` (`LM cg_iterations=... relative_residual=...` in the log).

## L-BFGS

`method = "lbfgs"`: a bounded (projected) L-BFGS with a backtracking Armijo line search. Rank 0 forms the direction
and decides on each trial; every rank runs every forward model and adjoint gradient. The gradient is exact and
matrix-free (the adjoint of the whole model, including the equilibrium), and costs about two forward evaluations.

| Key | Default | Meaning |
|---|---|---|
| `max_iterations` | 50 | iterations of this run (a resumed run counts on from its checkpoint) |
| `history_length` | 10 | pairs (step, gradient change) kept to approximate the inverse Hessian |
| `gradient_tolerance` | 1e-6 | converged when the largest entry of the projected gradient is below it |
| `step_tolerance` | 1e-10 | stop when the accepted step (scaled controls) is below it; not convergence |
| `objective_tolerance` | 1e-12 | an accepted step that changes the objective by at most this × max(\|objective\|, 1) counts as stagnating; 1e-5 is about Δχ² < 10⁻³ at χ² ≈ 100 |
| `objective_patience` | 1 | stop after this many stagnating iterations in a row (a failed line search resets the count) |
| `initial_step` | 1.0 | first trial length along the direction |
| `backtracking_factor` | 0.5 | shrink factor of each further trial |
| `armijo_coefficient` | 1e-4 | sufficient-decrease constant: accept when the objective falls by at least this × the predicted decrease |
| `maximum_line_search_trials` | 20 | trials per iteration |
| `reset_history` | true | a line search that fails clears the history and retries once along the projected gradient; only a second failure ends the run |
| `active_set_tolerance` | 1e-3 | ε-active set: a control within this scaled distance of a bound, with the gradient pushing it out, is held at the bound when the direction is formed, so one control at its bound does not shrink every step; 0 is the plain projection |
| `curvature_tolerance` | 1e-10 | smallest sᵀy accepted into the history |
| `maximum_forward_evaluations` | unlimited | evaluation budget |

The plain recursion scales every parameter alike, but curvatures differ by orders of magnitude (photospheric
temperature against chromospheric nodes, velocities, vturb), so poorly determined parameters barely move. The
**diagonal Gauss–Newton preconditioner** starts the recursion from D⁻¹, D = diag(2/N JᵀJ) + the regularization's
curvature, estimated with random probes (one adjoint each):

| Key | Default | Meaning |
|---|---|---|
| `preconditioner` | `"none"` | `"gauss_newton_diagonal"`: from the start; `"adaptive"`: plain until the run stalls (the patience stop, or a failed line search), then per node, and at the next stall per parameter. Use `"adaptive"` with `objective_patience = 1` |
| `preconditioner_grouping` | `"node"` | `"node"`: one curvature per variable and node, the mean over the columns; `"parameter"`: one per control |
| `preconditioner_min_probes`, `preconditioner_max_probes` | 2, 32 | probes are drawn one at a time between these |
| `preconditioner_tolerance` | 0.2 | ... until the relative standard error of the curvature is below it (node: the largest over the groups; parameter: the 90th percentile) |
| `preconditioner_floor` | 1e-3 | smallest curvature as a fraction of the largest; bounds the ratio of inverse-diagonal entries |
| `preconditioner_max_step` | 1.0 | cap on the first trial displacement in scaled controls; `inf` turns it off |
| `preconditioner_refresh` | 0 | iterations between new estimates; 0: only when the stage starts |

The stage reached is stored beside the checkpoint (`<checkpoint_path>.preconditioner`), so a resumed run continues in
it. On FAL-C (Hα + Ca II 8542) the preconditioned run reached data χ² 1.30 against 2.42 without it; on a 21 × 21 Bifrost
crop with the preconditioner on from the start, plain L-BFGS was better.

## Outer stopping and checkpoints

| Key | Default | Meaning |
|---|---|---|
| `max_iterations` | 20 | iterations of this run; a resumed run counts on from its checkpoint. The usual stop for large maps, where the gradient test is rarely met |
| `gradient_tolerance` | 1e-6 | converged when the largest entry of the projected gradient (scaled controls) is below it. The only test that sets `converged = true` |
| `step_tolerance` | 1e-10 | stop when the accepted step is below it in scaled controls: no further progress, not convergence |
| `objective_tolerance` | 1e-12 | an accepted step that lowers the objective by less than this × max(\|objective\|, 1) counts as stagnating. 1e-5 is about Δχ² < 10⁻³ at χ² ≈ 100, a sensible stop for real fits; the default practically never stops |
| `objective_patience` | 1 | stop after this many stagnating iterations in a row. 1 stops at the first slow iteration, which can be early; 2–3 is more robust |
| `maximum_forward_evaluations` | unlimited | a budget on forward evaluations, trials included |
| `checkpoint_every` | 1 | write the checkpoint every this many iterations (and at the end). It holds the accepted controls and the solver state |
| `checkpoint_path` | `""` | the checkpoint file; empty: none. Needed for resuming, for `restart_file` and for `--finish` |
| `resume` | `false` | `true`: continue from `checkpoint_path` (it must exist); `"if_present"`: continue if it exists, else start afresh: the setting for jobs that are simply resubmitted. A checkpoint from a different configuration, or from the other solver or backend, is refused |
| `stop_file` | `""` | when this file exists, the run stops after the current iteration, writes the checkpoint and both outputs. `touch outputs/STOP` ends a run cleanly |
| `restart_file` | `""` | LM: when this file exists, the run ends after the iteration's checkpoint with `termination = restart_requested`, for a batch script to start a fresh run from it with new code ([below](#restart-with-new-code-in-the-same-job)) |
| `deadline` | none | Unix time by which the outputs must be written; `FFNO_JOB_END_EPOCH` sets it (the Slurm examples do, from the job's end time) |
| `walltime_margin` | 1.5 | stop when less than this × the longest iteration so far is left before the deadline ... |
| `walltime_reserve_seconds` | 600 | ... plus this reserve for writing the outputs |
| `debug_dump` | `""` | Krylov LM: a directory for per-iteration diagnostics, `iteration_NNNN.h5` (the base point, each CG solve, and for every trial the predicted and actual decrease split per column and per wavelength). About four control vectors per file; for finding why steps are rejected. `FFNOInversion.jl/scripts/lm_debug_dump_summary.py DIR` summarises them |

Only `gradient_tolerance` marks solver convergence. Iteration limits, small changes, evaluation budgets and walltime
stops are distinct termination reasons. Setting `max_iterations = 0` selects forward-only execution in the config
loader, not a zero-iteration LM restart; use `--finish` to write checkpoint outputs without iterating.

### Which atmosphere starts the run?

| Start mode | Controls | Other state |
|---|---|---|
| Fresh run, no checkpoint input | sampled from `initial_atmosphere_file` | new LM history, damping and radius |
| Fresh run with `[inputs] initial_controls_checkpoint` | accepted controls from that LM checkpoint | new LM history, damping, radius and iteration count |
| Resume from `[solver] checkpoint_path` | saved controls | saved solver state, subject to compatibility checks |

`initial_atmosphere_file` is still required when starting from controls: it defines the grid, reference and control
representation, and supplies fields outside the fitted controls. Its reference and the control layout must match the
checkpoint. A resume takes precedence over `initial_controls_checkpoint` and logs that the latter was ignored.
Dense/Krylov and LM/L-BFGS checkpoints cannot be resumed interchangeably.

To **change spectral weights** and start from an existing inverted state, use a new run directory, new noise
and a fresh start from controls:

```toml
[inputs]
initial_atmosphere_file = "inputs/initial_atmosphere.h5"
initial_controls_checkpoint = "../previous_run/outputs/inversion.checkpoint"

[[observations]]                 # as before, but
noise_at = [{angstrom = [6562.6, 6563.0], noise = 0.001}]

# In this run's existing [solver] table:
# resume = false
# checkpoint_path = "outputs/inversion.checkpoint"
```

Preserve the original reference atmosphere and control configuration. A normal resume checks the saved objective
against the current problem; it is not the route for changing the objective. The noise divides the residuals:
a quarter of it at the core counts there 16 times in χ². The logged `regularization` term is already
weighted, so `total = data + regularization`; do not multiply its strength again. Compare fits with the same unweighted
line/core/wing diagnostics when weights differ between runs.

### Restart with new code in the same job

With `restart_file` set (and a `checkpoint_path`), creating that file makes the run end after the current iteration's
checkpoint with `termination = restart_requested`. A batch script can then start a fresh run from that checkpoint in
the same allocation, with code or settings updated in the meantime: copy the checkpoint, set
`FFNO_INITIAL_CONTROLS_CHECKPOINT` to the copy (as `[inputs] initial_controls_checkpoint`; damping, step radius and
iteration count start afresh) and run `invert.jl` again. The grid, reference atmosphere and control layout must stay
the same. A stop file ends the run instead.

## Read an LM log

```text
Matrix-free LM iteration 6
LM cg_iterations=20 relative_residual=0.16 tolerance=0.1 reason=maximum_iterations damping=0.01
LM backend=krylov trial=1 total=380.03 data=372.33 regularization=7.70 ratio=0.037 accepted=true
LM step raw=4.80 limited=1.0 projected=1.0 clipped_controls=402 predicted=18.47 actual=0.68 ...
LM line_search step=2.0 total=380.12 gain=0.60 kept=false
LM iteration=6 seconds=1613.7 alloc=1890.0GiB gc=536.0s
```

This illustrative solve hit the CG cap but accepted its outer trial. The doubled step was worse and was discarded.
After a `kept=true` expansion, the earlier `trial=... data=... regularization=...` line describes the shorter trial;
its components are not the final expanded step's components. The next iteration's `objective` reflects the kept step.
An iteration header establishes that work started; an accepted trial and completed iteration establish progress.
Count accepted iterations separately per segment: numbering resets after a fresh segment.

`raw_step` lists the largest change and per-variable percentiles. `clipped_controls` counts bound projection,
whereas `above_radius` counts components of the raw solve beyond the radius. `alpha` is the uniform shortening factor;
`damping_share` compares damping curvature to Gauss–Newton curvature along the trial step. `alloc` is cumulative
allocation churn during the iteration, not resident RAM; inspect the separate `memory node=...` lines for CPU/GPU
memory. The [runtime page](runtime.md#reading-the-timings) explains individual GPU calls.
