# Review of the 28–30 November inversion-solver experiments

Date: 30 November 2026.

Reviewed the external solver brief, the FALC experiment report, and solver/gradient code at commit `88d37d3` (PR #80). The current checked-out main is `b8761d1`; the newer commit was inspected with `git show`, without changing branches. No inversion was rerun. The individual Olivia job logs and scientific outputs were not independently reanalysed, so their numerical results below remain evidence reported by the brief. ADR-014 and ADR-015 named in the brief were not found at the referenced commit and should be supplied or their references corrected.

## Recommendation

Keep bounded L-BFGS as the production baseline. First repair the preconditioner/recovery mechanics, verify directional derivatives at the stalled states, and distinguish convergence from stagnation. Test global damped Gauss–Newton/LM on the small problem before deciding whether a complete residual JVP and a production Krylov solver justify their implementation cost. No evidence here establishes that any optimizer can recover the poorly identified atmospheric directions from these spectra alone.

## Conclusions in the brief that need correction

1. **Chi-square at the true atmosphere is not the minimum achievable chi-square.** A value near 115 against RH demonstrates forward-model discrepancy at that atmosphere. It is neither a lower bound on the fit nor proof that the residual is large at the optimizer's solution. The reported H-alpha fit near 0.125 already demonstrates this distinction. Small spectral residual and atmospheric accuracy are different acceptance criteria.

2. **Large residuals do not disqualify LM/Gauss–Newton.** For f = ||r||²/N + R, the exact Hessian is

   H = (2/N) [JᵀJ + sum_i r_i Hessian(r_i)] + Hessian(R).

   Whether the omitted term matters depends on residuals and their second derivatives, not only the scalar chi-square. Damped GN can still make useful globally accepted steps. Conversely, L-BFGS is affected by large-residual curvature, noisy gradients, nonsmooth branches and poor identifiability; positive-definite limited-memory updates do not recover arbitrary negative curvature.

3. **The discarded LM implementation is not a test of global LM.** Per-column accept/reject is inconsistent with the globally coupled objective. Finite-difference coloring needs an actual sparsity pattern; globally mixing Fourier layers generally invalidate exact finite-radius coloring. The forward-only regularization-free per-column experiment cannot decide the value of a global, bounded, regularized LM step.

4. **Floored grouped curvature is not a proof of zero physical sensitivity.** The logged diagonal includes regularization, variable scaling and global 1/N normalization. Grouping hides spatial outliers and the floor hides the raw values. Being below 1e-3 of a photospheric diagonal entry means relative weakness in these coordinates, not no useful line response. Report separate data and regularization contributions, raw quantiles, and line/core/wing contributions.

5. **The floor limits inverse-diagonal ratios, not actual parameter-step ratios.** Gradients differ across variables and locations. A 1000-fold inverse-diagonal ratio does not imply an identical 1000-fold physical step amplification for all weak controls. Increasing the floor is a reasonable experiment, not a universal cure or a way to add missing information.

## Specific implementation findings at 88d37d3

### First preconditioned direction has no scalar normalization

`_lbfgs_direction` computes r = Dinv .* q. Its secant-based scalar factor is applied only when history is nonempty. Adaptive stage changes clear history, so the first proposed direction is exactly -Dinv .* g, rather than a direction with a separately controlled physical step size. A locally diagonal GN approximation can propose an unsuitable nonlinear displacement even when its entries are estimated accurately.

Normalize the whole direction with a single scalar based on configurable scaled-variable step budgets, or use a bounded trust-region step. Apply normalization before backtracking and evaluate descent using the actual projected displacement. Record proposed and accepted physical changes by variable and node. Any numerical budgets for temperature and velocity should first be calibrated on FALC and the crop, not treated as universal physical constants.

### Recovery repeats the same scaling and can repeat expensive probes

After history failure, `precondition()` is called again. The subsequent empty-history direction still uses Dinv; the non-descent fallback is also -(Dinv .* projected_gradient). Thus the advertised gradient recovery is a preconditioned-gradient recovery, not an independent unscaled fallback.

Keep a validated diagonal across a history reset at the same accepted state. Try a bounded, normalized fallback before reprobe/escalation, and make refreshes explicit and budgeted. Invalidate/recompute curvature when the objective, scaling, control layout, mapping or active branches change materially. A cached diagonal/checkpoint needs the corresponding provenance, rather than just a stage sidecar.

### Check the actual projected step for descent

The code tests dot(projected_gradient, proposed) < 0 before box projection. Armijo later uses dot(full_gradient, delta), where delta is the clipped candidate displacement. These can differ. Require a negative directional prediction for the actual delta; otherwise a positive Armijo right-hand increment could permit an increase. Consider stronger bound-aware machinery if active-set pathologies persist. The current solver is projected L-BFGS, not automatically the complete L-BFGS-B algorithm.

### Regularization curvature needs additional validation

`regularization_curvature` estimates diagonal curvature from central differences of `_regularization_gradient`. The latter directly pulls regularization back through controls but does not apply the full-field clamp mask that the production objective gradient applies when `control_reference` is present. Verify/fix that inconsistency for clamped configurations.

The penalties are quadratic in atmospheric fields, but the STiC Hermite node map is nonlinear in node values: harmonic-mean slopes and extrema branches depend on them. The composition is therefore not generally quadratic in controls. Its finite-difference Hessian need not be a positive-semidefinite GN matrix. Blindly clipping estimated negative entries to zero hides curvature/noise. Prefer a regularization residual JVP/VJP and its positive-semidefinite GN approximation where feasible; otherwise validate the chosen approximation on the small explicit problem and report branch crossings.

### The normalized-gradient stopping test can change with domain/control size

Current convergence uses the infinity norm of the scaled-control gradient. With a mean-over-residuals objective and independent per-column controls, individual gradient/diagonal entries can shrink as the number of columns grows. Shared one-column controls do not have the same normalization behavior. An identical absolute threshold can therefore mean different stationarity on FALC and the 252² inversion.

Log a bound-aware gradient mapping, for example x - P(x - M*g), using a declared positive bounded metric M, plus raw and per-variable gradient statistics. Validate its behavior under replicated-domain and control-grid-refinement tests. Do not correct this by multiplying by a pixel count without accounting for the support of each coarse control and nonlocal coupling.

## Make weakly constrained directions interpretable before boosting them

- At mu=1, begin with T, vz and vturb. Hold vx/vy fixed in the baseline, then release only if their indirect population responses provide demonstrable independent information. H-alpha/Ca intensity does not directly Doppler-constrain transverse components.
- The vturb-to-zero penalty explicitly opposes recovery of nonzero microturbulence. Compare its gradient with the data gradient. Adjust that prior only as a stated scientific choice, rather than treating low vturb as an optimizer failure by itself.
- Analyse the whitened residual Jacobian in the small problem with SVD. Identify near-null combinations involving T, LOS velocity, vturb and node depth. Compare data-only and regularized curvature. A diagonal cannot remove off-diagonal degeneracy.
- Use fewer vertical nodes initially, with locations informed by measured response functions, and refine after the coarse objective stabilizes. Coarse horizontal control maps on the same full atmosphere can reduce control dimension; cropping the atmosphere changes the FFNO problem and is a separate approximation.
- Test a mean-profile inversion for initial layer means and data-derived LOS shifts for velocity starts, using both lines where possible. Treat these as initialization estimates, with documented wavelength/sign conventions; line-core shifts do not directly specify a depth-resolved velocity field.
- Core weighting changes the objective and effective noise model. Publish unweighted and weighted metrics separately; multiplying the residual weight by three multiplies its quadratic contribution by nine. Consider line-wise/core-wing balancing only as an explicit scientific objective, fixed within an optimization stage.
- Evaluate model discrepancy independently: truth-derived and node-projected atmospheres, HSE consistency, supplied versus reconstructed ne/rho, prescribed MULTI3D populations versus FFNO populations, continuum/synthesis settings and artificial upper/deep extensions. Change one component at a time. Optimizer bias and forward-model discrepancy cannot be diagnosed from final temperature correlation alone.

## Probe cost and floor policy

The 4445 s probe batch costs about 52 nominal 85 s H-alpha iterations, before other costs. Demand measurable amortization before deploying it repeatedly. The diagonal estimator based on E[(Jᵀz)²] is mathematically valid and needs a residual VJP, not a residual JVP. Its statistical validity does not imply that its inverse is a good nonlinear search metric.

On FALC, compare the stochastic estimate against an explicit whitened Jacobian diagonal at the same parameters, including scaling, weights, regularization and active masks. Report per-group data/regularization curvature and uncertainty before flooring. A worst-group relative-error target can be expensive for nearly invisible directions and says little about the quality of the resulting search direction.

Benchmark a small fixed budget of probes first, then allow additional probes only if they change the useful metric or improve accepted progress. Reuse forward/linearization tapes across output-cotangent probes at one accepted state where the existing runtime permits it. A reliable freshness/ownership contract is necessary for that reuse. Enforce evaluation and walltime budgets inside the probe loop, not just between iterations.

Compare max-based floors of 1e-3 and 1e-2 as controlled cases, but combine them with step normalization, cache reuse and raw diagnostics. Variable-specific safeguards may be more useful than one global floor; validate their physical scale dependence. Do not spend 74 minutes estimating values that the floor immediately replaces.

## Solver experiments in priority order

### Experiment 1: validated reachable synthetic problem

Generate observations from an exact target control vector using the identical forward model, fixed mesh, node parameterization, reference atmosphere and observation operator. Set R=0 initially and evaluate the target vector to demonstrate its residual is at numerical precision. Merely using the code's synthesis from an arbitrary full atmosphere does not establish reachability through a restricted node/HSE parameterization.

At both the initial and stalled states, sweep finite-difference steps for localized and coherent T, vz and vturb directions, with vx/vy checked separately. Compare objective derivatives with g dot v; use one-sided tests at bounds and report branch crossings. Repeatability of values and gradients and the float32 perturbation plateau define meaningful tolerances. A full-gradient cosine can hide errors in weak variable blocks.

### Experiment 2: small global regularized LM versus L-BFGS

For roughly 50 controls, form a global residual Jacobian using validated central differences or residual adjoints; include every output influenced by a perturbation and avoid column coloring. This is a reference experiment, not a production implementation. Whiten consistently and include regularization as residuals or its explicitly validated local model.

Use one global accept/reject, bounds, and damping/trust-region adjustment from actual versus predicted reduction. Compare objective, KKT diagnostics, spectra, atmospheric error and total wall time against plain and corrected preconditioned L-BFGS. Negative or unreliable predicted reduction should trigger contraction/recovery, not a convergence declaration.

### Experiment 3: stalled Bifrost crop/checkpoint

Compare plain L-BFGS, cached step-limited diagonal L-BFGS, and reduced-control/coarse-to-fine L-BFGS at equal forward/VJP budgets. Include a fixed-vx/vy baseline and record data/prior gradient conflicts. Use the same starts and objective. A representative crop is a useful development problem but not an exact stand-in for full-domain Fourier coupling.

### Experiment 4: production matrix-free GN/LM, conditional on the small test

Build a full residual JVP: node expansion, HSE tangent, column/mesh interpolation and extensions, FFNO JVP, populations, formal synthesis, PSF, weights and sigma. A population-only JVP is not sufficient. Validate JVP/VJP pairing and directional finite differences end-to-end.

Solve the free-variable damped GN subproblem approximately with Krylov iterations and one global bounded acceptance test. Include regularization and retain full global JVP/VJP actions even if a column/depth block approximation is used as a preconditioner. Keep inner tolerances loose initially and compare total forward-equivalent cost. A richer depth/variable block captures correlations that a diagonal misses; a spatial/coarse component may also be needed for global modes.

Exact Newton-CG is a later option only if residual second-derivative effects demonstrably limit GN and a reliable Hessian-vector product exists. It is not the first response to a failed diagonal scaling. Likewise a structured quasi-Newton correction to GN should follow a working GN baseline, not precede it.

## Stopping and logging changes

Keep objective patience as a stall detector. Small objective decrease or small accepted steps with a large projected gradient should be reported as stagnation, not automatically scientific convergence. Preserve distinct reasons for KKT convergence, numerical resolution, line-search failure, objective stagnation and resource limits.

Log total/data/regularization objective; per-line core/wing residuals; per-variable gradient mapping; proposed and accepted physical step statistics; active/clamped fractions; g dot delta; Armijo required/actual decrease; accepted/rejected curvature pairs and s dot y; trial count; and forward/VJP/probe walltime. Label core/wing windows and weight conventions explicitly.

Armijo-only backtracking with checked/skipped or damped secant updates is a practical baseline for expensive objectives. Do not switch blindly to Wolfe conditions through projection and piecewise branches. First use failed searches as diagnostics: bad direction, projected non-descent, infeasibility, derivative mismatch or numerical decrease below resolution. Re-evaluate the last accepted state before checkpointing or returning from any rejected path.

## Documentation references

Global trust-region LM and bounded least-squares acceptance are described in the [Ceres solver documentation](https://ceres-solver.readthedocs.io/latest/nnls_solving.html). Existing bounded limited-memory and bounded Newton-Krylov algorithm families are described in the [PETSc/TAO manual](https://petsc.org/main/manual/tao/). These support the algorithm choices; they do not establish performance for this particular forward model.
