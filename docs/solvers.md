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

L-BFGS settings, its Armijo search and its optional diagonal Gauss–Newton preconditioner are in the
[solver reference](inversion-reference.md#solver). LM's `preconditioner` values below are separate from L-BFGS's.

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
[portable LM template](../examples/inversion_run/inversion_lm.toml) supplies a complete run configuration.

### Dense or Krylov

| Key | Default | Meaning |
|---|---|---|
| `jacobian` | `"analytic"` | only supported value; no finite-difference fallback |
| `linear_solver` | `"auto"` | `"dense"`, `"krylov"`, or automatic selection by control count |
| `maximum_parameters` | 256 | `auto` uses dense at or below this count; also the dense control limit |
| `maximum_jacobian_bytes` | 1000000000 | dense Jacobian memory guard, in bytes |
| `cg_max_iterations` | 20 | maximum inner CG steps per linear solve |
| `cg_relative_tolerance` | 0.1 | inner relative residual target; not an outer fit tolerance |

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
derivatives require states inside its EOS table. See the [full LM reference](inversion-reference.md#analytic-lm-including-full-maps).

## Damping and step length

| Key | Default | Meaning |
|---|---|---|
| `initial_damping` | 0.01 | λ at a fresh start |
| `minimum_damping`, `maximum_damping` | 1e-12, 1e12 | positive bounds on λ |
| `damping_floor` | 0.001 | dense LM, and Krylov LM with `damping_floor_rule = "max"`: curvature floor as a fraction of the largest estimated diagonal entry |
| `damping_floor_rule` | `"median"` | Krylov LM: `"median"` floors the estimated diagonal at its median over the free controls; `"max"` at `damping_floor` times its largest entry |
| `damping_policy` | `"legacy"` | accepted-step damping update; `"cg_aware"` also uses CG convergence |
| `acceptance_ratio` | 0.001 | minimum actual/predicted decrease ratio for the initial trial test |
| `maximum_damping_trials` | 12 | trial-loop budget per outer iteration; shorter retries also use this budget |
| `maximum_scaled_step` | 1.0 | initial scaled infinity-norm step cap |
| `step_limit_policy` | `"fixed"` | `"fixed"`, `"adaptive"`, or Krylov-only `"line_search"` |
| `minimum_step_radius`, `maximum_step_radius` | 0.01, 4.0 | adaptive radius bounds |
| `step_contractions` | 2 | adaptive shorter retries before a new damped solve |
| `line_search_min_step`, `line_search_max_step` | 0.015625, 8.0 | line-search bounds as multiples of `maximum_scaled_step` |
| `line_search_min_gain` | 0.01 | additional gain required to keep a doubled step, relative to the gain already achieved |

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
it below 0.25. These policies are independent of the step-limit policy.

## Spatial block preconditioning

| Key | Default | Meaning |
|---|---|---|
| `preconditioner` | `"block_diagonal"` | spatial/depth block sketch, or `"diagonal"` for Jacobi; Krylov only |
| `curvature_probes` | 2 | residual-space probes for the diagonal and block correlations; each costs a VJP |
| `preconditioner_block_shape` | `[7, 7, 7]` | maximum tile extent in x, y and native-depth node planes; depth 0 means all planes |
| `preconditioner_block_size` | 2048 | maximum controls per block; oversized spatial tiles are rejected |
| `preconditioner_shrinkage` | 0.5 | off-diagonal sketch weight in `[0,1)`; positive diagonal shrinkage keeps blocks SPD |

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
settings. See the [operator and preconditioner details](../FFNOInversion.jl/docs/matrix-free-lm.md).

## Outer stopping and checkpoints

| Key | Default | Meaning |
|---|---|---|
| `max_iterations` | 20 | outer iteration limit; examples often set 40 |
| `gradient_tolerance` | 1e-6 | projected-gradient infinity-norm threshold; marks convergence |
| `step_tolerance` | 1e-10 | tiny projected step stop; does not certify convergence |
| `objective_tolerance` | 1e-12 | relative objective-change threshold, using `max(abs(previous),1)` |
| `objective_patience` | 1 | consecutive small accepted changes before stopping |
| `maximum_forward_evaluations` | effectively unlimited (`typemax(Int)`) | forward-evaluation budget, including extra trial evaluations |
| `checkpoint_every` | 1 | checkpoint interval in outer iterations; also saved at termination |
| `checkpoint_path` | `""` | output checkpoint path; empty disables checkpoint writing |
| `stop_file` | `""` | file requesting a soft stop |
| `restart_file` | `""` | LM restart signal; requires a checkpoint path |
| `debug_dump` | `""` | Krylov LM only: directory for per-iteration diagnostics `iteration_NNNN.h5` (base point, CG steps, per-trial model terms with per-column and per-wavelength data splits); see the FFNOInversion.jl README |
| `deadline` | infinity | Unix time by which outputs must be written; Olivia supplies the job deadline if unset |
| `walltime_margin` | 1.5 | multiple of longest iteration reserved before the deadline |
| `walltime_reserve_seconds` | 600 | additional reserve for writing outputs |
| `resume` | `false` | `true` requires a checkpoint; `"if_present"` resumes it if it exists |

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

To **change spectral weights** and start from an existing inverted state, use a new run directory, a new observations
file and a fresh start from controls:

```toml
[inputs]
initial_atmosphere_file = "inputs/initial_atmosphere.h5"
observation_file = "data/observations_reweighted.h5"
initial_controls_checkpoint = "../previous_run/outputs/inversion.checkpoint"

# In this run's existing [solver] table:
# resume = false
# checkpoint_path = "outputs/inversion.checkpoint"
```

Preserve the original reference atmosphere and control configuration. A normal resume checks the saved objective
against the current problem; it is not the route for changing the objective. Spectral weights multiply residuals:
core weights 4 and 3 contribute factors 16 and 9 to squared residuals. The logged `regularization` term is already
weighted, so `total = data + regularization`; do not multiply its strength again. Compare fits with the same unweighted
line/core/wing diagnostics when weights differ between runs.

### Restart inside an Olivia allocation

The batch runner supports a fresh LM segment within the existing allocation. When an intentionally updated checkout
or configuration is ready, request it with:

```bash
touch "$run/outputs/RESTART"
```

This is an explicit action, not a monitoring command. The current segment ends at an iteration boundary and saves
its accepted state. The batch runner copies the checkpoint to `restart/inversion_<job>_segment<n>.checkpoint`, prepares
the Julia project again, and starts a fresh segment from those controls. `FFNO_INITIAL_CONTROLS_CHECKPOINT` overrides
the checkpoint input and forces `resume = false`; `FFNO_RESTART_FILE` sets the signal path (default shown above).
This does not allocate more walltime. Preserve grid/reference/layout compatibility. A stop file ends the run instead
of starting another segment. Outside this batch runner, `restart_file` signals termination; it does not itself launch
a replacement process.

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
memory. The [service log guide](service.md#timings-and-population-exchange) explains individual GPU calls.
