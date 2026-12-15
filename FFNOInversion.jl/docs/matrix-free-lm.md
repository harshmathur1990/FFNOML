# Matrix-free LM for large coupled inversion maps

For runnable settings and launch commands, see the [solver reference](../README.md#analytic-lm-including-full-maps),
[portable LM example](../../examples/inversion_run/inversion_lm.toml), and
[Hyades CPU MPI / Eagle7 batched AD guide](hyades-batched-lm.md). Batched FFNO supplies analytic
JVP/VJP and supports both LM and L-BFGS; it is no longer restricted to prediction.
The [validation report](reports/matrix-free-lm-validation-2026-11-30.md) records what was actually run.
The [block-preconditioner validation](reports/lm-block-preconditioner-validation-2026-12-01.md)
records inverse, MPI/restart and full-map storage checks for the default preconditioner.
The [spatial-block validation](reports/lm-spatial-block-validation-2026-12-01.md)
extends those checks to tiles spanning different columns and native-depth node planes.

## Status and purpose

`method = "lm", linear_solver = "krylov"` selects the implemented matrix-free analytic LM backend.
`linear_solver = "auto"` selects it when the control count exceeds the dense limit (256 by default).
Dense analytic LM remains available as a small-problem reference. Neither production backend uses
finite differences to assemble or apply its Jacobian.

The full-map configuration is [bifrost_252_matrix_free_lm.toml](../configs/bifrost_252_matrix_free_lm.toml).
The following describes the implementation, its validation gates and remaining limitations.

Matrix-free refers to storage and linear algebra, not removal of spatial coupling. Every
trial still updates one global atmosphere and receives one total-objective acceptance decision.
Independent column acceptance is invalid when the FFNO or observation operator couples columns.

For 252 × 252 columns with 50 controls each, n = 3,175,200. With 202 spectral samples per
column, the data alone give m = 12,827,808 residuals. Float64 storage for the data Jacobian
would require about 326 TB, and its dense normal matrix about 80.7 TB, before regularization
or working storage. A control vector uses about 25.4 MB and a data residual vector 102.6 MB.
An explicit Jacobian is therefore unsuitable regardless of how its entries are obtained.

## One residual operator and its derivatives

Use scaled controls x and the exact residual vector used by dense LM:

```
r(x) = [ w (I(x) - Iobs) / (sigma sqrt(Nactive)); individual regularization residuals ]
Phi(x) = ||r(x)||^2
```

`coupled_residual_linearization` records one accepted state. `residual_jvp(linearization, dx)`
and `residual_vjp(linearization, dr_bar)` apply its complete distributed residual derivative and
transpose. Both include the same spectral normalization, individual regularization residuals,
bound/clamp branches, geometry, PSFs and fixed network state.

Implemented chain:

1. Linear or STiC Hermite node expansion, horizontal bilinear controls, scaled control units,
   vlos geometry and full-field clamps. The Hermite tangent and pullback select identical branches.
2. HSEMHS `tangent_embedded!` on recorded log-tau/column-mass column HSE: top closure, both Heun
   stages, state-dependent step lengths under recorded branch choices, thermodynamic fields,
   pressure alignment with global median/tie weights and the global height gauge. It runs in
   work proportional to recorded substeps; it does not emulate a tangent with output-basis adjoints.
3. Population-mesh tangent with moving column heights, differentiated spline-knot systems,
   interpolation brackets and back-map queries. Deep/corona extension tangents and pullbacks
   share forward AD with analytic EOS-table derivatives. The Cartesian population mesh remains fixed.
4. FFNO's forward AD on its feature inputs at the fixed mesh heights and its reverse AD for the
   transpose. MPI root gathers/scatters through the existing GPU service, preserving spatial coupling.
5. Analytic/AD opacity, continuum/hydrogen and broadening preparation, population caps and scalar
   formal solution, including native-axis weights and geometric path lengths. No full atmosphere or
   cell scalar is perturbed by the solver. Native hydrogen AD lives in WittBifrostEOS.
6. Distributed spectral/spatial PSFs and individual vertical/horizontal regularization derivatives.
   Horizontal terms use uniquely owned forward differences, global normalization and matching halo transposes.

Current explicit restrictions: column HSE tangents on native z are not implemented; adaptive population meshes and opaque numerical opacity backends are rejected. NLTE hydrogen
analytic derivatives require states inside its table. The requested Bifrost configuration uses LTE,
column HSE on log tau and a fixed cubic population mesh, which are covered by this implementation.

At flat Hermite profiles, global median ties and other nonsmooth switches, AD provides a selected branch
linearization. It is not a classical derivative in every joint direction. This limitation remains visible
in independent directional tests and must not be hidden by a successful transpose pairing or accepted step.

## Global damped solve

For consistency with the current objective convention:

```
g = 2 J' r
A(v) = 2 J' (J v) + lambda D v
A(delta) = -g
```

D is a positive scaling diagonal, with an explicit floor. Restrict the inner solve to one
fixed free-control subspace, using the same bound test throughout that solve. The current implementation uses
preconditioned conjugate gradients. Each operator application costs one complete JVP and VJP;
it never forms J or J'J. A later alternative is LSMR/LSQR on the augmented residual operator
`[J; sqrt(lambda D / 2)]`, which avoids explicitly squaring its condition number.

After the linear solve, apply the global step cap and project to the box. With the **actual**
projected displacement s, recompute:

```
predicted = -g' s - ||J s||^2
actual = Phi(x) - Phi(x + s)
ratio = actual / predicted
```

Require predicted > 0, actual > 0 and a sufficient ratio. The damping penalty is not part of
the physical objective or its predicted decrease. Rejected trials increase lambda and retain the scaling diagonal. After an accepted trial, `damping_policy = "legacy"` halves lambda above ratio 0.75;
`"cg_aware"` halves it only if CG also reached its tolerance, holds it after a capped solve or a ratio of 0.25–0.75,
and doubles it below 0.25. Each trial logs the raw, step-limited and projected step norms, the number of controls the
bounds clipped, predicted and actual decrease, the next damping with the reason, and `damping_share =
lambda s'Ds / (2 ||Js||^2)`, the damping relative to the Gauss–Newton curvature along the trial step (no extra
products: J s is the JVP already used for the predicted decrease). `debug_dump = "<dir>"` writes these numbers per iteration to
`<dir>/iteration_NNNN.h5` on rank 0, with the data parts of -g's, |Js|^2 and the actual decrease split per column and
per (wavelength, Stokes) (gathered and summed over the ranks), from the same JVP and the trial's forward run; it adds
no product and leaves the iterates unchanged. `step_limit_policy = "adaptive"` adapts the
radius of the step cap between trials, grows it only when the radius set an accepted high-ratio step, retries a
rejected direction shorter before a new solve, and saves the radius in the checkpoint (see the README).
`step_limit_policy = "line_search"` starts every direction at `maximum_scaled_step`, doubles an accepted step while
the doubling still adds `line_search_min_gain` of the gain (up to `line_search_max_step` radii, never past the raw
step) and halves a rejected one at the same damping down to `line_search_min_step` radii. A trial forward
overwrites the workspace the linearization reads, so after one the base point is linearized again before any new
product. A shorter retry with no clipping is the exception: its J s is the last trial's product rescaled. If a trial forward changed
mutable workspaces, rebuild the accepted-state linearization before further products. Never accept columns independently. Treat an infeasible atmosphere
as a rejected global trial and restore the accepted state before checkpointing or returning.

The implementation uses inexact inner solves with the configured `cg_relative_tolerance`
(0.1 by default) and `cg_max_iterations`; it does not automatically tighten the tolerance.
Tightening it near a stationary solution is a possible future improvement. Bound inner iterations and total derivative work.
Record residual norms, JVP/VJP counts, time, damping, ratio and step size. A tiny inner step,
maximum CG iterations or large damping is not proof of outer convergence. Nonpositive p'Ap
or failed transpose tests should trigger a diagnostic; do not conceal derivative inconsistency
behind a successful convergence flag.

## Preconditioning and resource controls

The damping diagonal D is estimated from fixed Rademacher residual seeds:
`D = max((2/K) sum_k (J' z_k).^2, floor)`, using `diag(J'J) = E[(J' z).^2]`.
Include regularization-residual curvature, not the
possibly indefinite Hessian of a nonlinear aggregate penalty. The existing L-BFGS curvature
estimator provides infrastructure, but its regularization-Hessian approximation is not
automatically the correct Gauss–Newton diagonal. Keep the diagonal across damping retries.
Use the new step cap to prevent very weak directions from taking uncontrolled steps.

Krylov defaults to `preconditioner = "block_diagonal"` and
`preconditioner_block_shape = [7,7,7]`, ordered as x, y and native-depth node planes.
Each non-overlapping tile groups all variables on those planes, so its inverse couples
different columns as well as depth nodes and parameters. Five variables on matching
ten node planes give 1225-by-1225 blocks. The dimensions count control-grid locations, not
metres: a log-tau inversion tiles log-tau node planes, while a native-z inversion would
tile z node planes if its tangent backend is supported.

Different `(kind, control_nx, control_ny)` grids form separate families. Within a family,
the sorted union of actual native node coordinates defines depth planes; node index 2
of one variable is not assumed colocated with node index 2 of another. A dimension the
shape does not divide is balanced: it uses the fewest tiles within the shape, with sizes
differing by at most one, so ten planes at depth 7 form 5+5 rather than 7+3. Preflight rejects a requested tile exceeding `preconditioner_block_size`
(default 2048), preserving its requested geometry. `[1,1,0]` restores the previous
whole-column mode (0 depth selects all planes), including its legacy flat size-cap splitting.
To group all ten planes across 2-by-2 columns, use `[2,2,0]` and a cap of at least 200
for five variables. Couplings between different tiles remain in the exact normal operator.
Let `V[:,k] = sqrt(2/K) J' z_k`, using the same K curvature probes:

```
M_b = (1 + lambda - rho) D_b + rho V_b V_b'
rho = preconditioner_shrinkage       # default 0.5; 0 <= rho < 1
```

The diagonal floor and positive diagonal contribution make each block SPD even when K is
much smaller than its number of controls. This is a shrinkage estimate of the block Gram
matrix, not an exactly assembled block Jacobian. It includes regularization residuals.
Active-bound rows are removed from each block inverse, so they cannot re-enter the CG search.
Setup and application are threaded over disjoint blocks on each rank; replicated-control
dot products still count once. No new communication or GPU requests are added by block setup.

Woodbury inversion stores `V` plus a K-by-K inverse per block, with storage
`O(n K + n + nblocks K^2)` including block indices. With 3,175,200 controls and K=2,
the sketch is 50.8 MB. With ten shared node planes on 252-by-252 maps, the default shape
produces 2,592 blocks of 1225 controls; small inverses take 0.08 MB per rank, rather than
31.1 GB for dense 1225-by-1225 blocks. Inverse-diagonal and index storage add about 50.8 MB
plus metadata. Since control vectors are replicated, tiles can cross MPI atmosphere
partition boundaries without adding preconditioner communication.
Factors are rebuilt when damping changes; probes are reused through rejected trials.
The normal equation, objective and acceptance rule are unchanged. Two probes give a noisy
low-rank estimate; reduced CG work on physical inversions must be measured, not assumed.
Use `preconditioner = "diagonal"` for the previous Jacobi path. With zero probes, both
modes use identity curvature and scalar preconditioning. Dense LM ignores these Krylov settings.

Cap probes and inner iterations explicitly. Check stop files and deadlines between derivative
actions and damping trials, reserving time for restoration and final outputs. Checkpoints need
accepted controls, damping, patience state, backend and layout/capability provenance. The scaling
diagonal and linearization are rebuilt; Krylov vectors are not serialized.

Keep atmospheric and residual payloads distributed. The current replicated control vector is
about 25.4 MB in the example; several Krylov vectors are plausible per rank, unlike dense J.
If controls later become distributed, use global reductions for dot products and norms. Until
then, do not allreduce replicated-vector dot products as though each rank owned a disjoint
piece. Only the MPI-initializing thread performs collectives; Julia worker threads operate on
local kernels. All ranks issue service calls and control decisions in the same order.

The two GPU actions use fixed checkpoints and input normalization for one linearization.
The final model uses whole-volume normalization in both FSDP and batched routes, preserving the
operator across GPU counts up to floating-point reduction differences. Historical paper-model
checkpoints had slab-dependent statistics; do not generalize final-model parity to those networks.
Record CPU/GPU topologies and checkpoint identities for reproducibility.

## Acceptance gates and rollout

1. Compare each module's JVP/VJP transpose pairing and its independent directional checks,
   including temperature, weak velocities, microturbulence and height perturbations. Test
   several step sizes in the oracle, branches and bounds; finite differences belong only
   in validation, not in solver products.
2. On manufactured coupled fixtures, compare Jv and J'w with the new full analytic matrix.
   Verify regularization normalization, missing/zero spectral weights and spatial cross terms.
3. With identical damping, free set and a tight inner tolerance, match the dense LM step,
   predicted decrease, global acceptance and restart on a small model.
4. Repeat using real H/Ca networks, first with a bounded active-residual subset and then all
   spectra. Check adjoint precision per variable; a temperature-dominated cosine is insufficient.
5. Test one/four CPU-MPI ranks, Julia threads, checkpoint restart and fixed GPU topology.
   Verify interrupted inner solves return the accepted state and checkpoint without deadlock.
6. Benchmark a 21 × 21 Bifrost crop with L-BFGS and matrix-free LM at equal wall-time and
   derivative-call budgets. Include parameter recovery and line-core/wing behavior, not only
   total objective. Measure peak CPU/GPU memory and communication.
7. Keep `linear_solver = "dense"` as the small-problem oracle. Extend native-z tangent support
   independently before enabling that configuration for Krylov.
8. Production-scale Olivia validation requires explicit user approval, recorded before access
   in the required approval/access log. No Olivia access is authorized by this design.
