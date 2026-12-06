# Review: LM step limits after the damping comparison

This reviews `lm_step_limit_brief.md`, the implementation in the `lm-damping-policy` worktree, and the comparison logs under `data/ffnoml/runtime/lm_damping_comparison_20261206`. It recommends an experiment; it does not authorize stopping existing runs or submitting new production jobs.

## Findings

The comparison changes the priority. The fixed global step limit is now the strongest candidate for improvement. Keeping damping larger with `cg_aware` did not improve this crop, and increasing the CG cap from 20 to 40 cost substantially more without compensating progress.

The inspected logs show objective 46.9685 for legacy CG20 after iteration 10, versus 47.3559 for CG-aware CG20. The two CG-aware cases match exactly because the minimum damping floor never binds. CG40 reached 72.3382 after six iterations. These are intermediate results, not a comparison of final converged solutions.

The code confirms that `_limit_direction!` uniformly scales the entire CG step to satisfy `maximum_scaled_step`. Thus one large component can reduce all other controls' movement. Predicted reduction is correctly computed for the limited, bound-projected displacement.

One conclusion in the brief needs qualification: high gain ratios establish accuracy of the local model at the tested limited steps. They do not establish accuracy beyond those steps. Longer steps are a promising experiment, not a demonstrated improvement.

Likewise, a small damping share measures damping relative to curvature along the tested displacement. It does not establish that damping has no influence in other directions or on the Krylov trajectory.

## Recommended first change: optional adaptive step limit

Retain the existing scaled infinity norm initially. Introduce an optional adaptive policy with the fixed policy remaining the default. Do not simultaneously change the metric, introduce independent column clipping, and change damping defaults.

For the first controlled crop experiment:

- Initial radius: 1.
- Maximum radius: 4.
- Accepted trial with ratio above 0.75 and a step actually shortened by the radius: multiply the next radius by 1.5.
- Accepted trial with ratio from 0.25 through 0.75: hold the radius.
- Accepted trial with ratio below 0.25: halve the next radius.
- Rejected trial: halve the radius and consider a shorter displacement along the same raw CG direction before recomputing CG.

The growth factor and cap are experimental settings, not universally safe values. Radius 4 permits a control change of up to 4000 K or 4 km/s for the stated scales. Preserve physical bounds and feasibility checks. Make a finite positive minimum radius configurable, and define a distinct termination or fallback when contractions cannot produce a useful step. Do not repeatedly evaluate identical candidates at the minimum radius or after projection.

Grow only when the radius is the effective limiter. If bound projection removes much of the displacement, hold the radius initially and log that event rather than treating it as evidence for growth. The precise bound-interference criterion should be explicit and tested; do not silently invent a new tuning threshold.

Call this an adaptive step limit. Uniformly rescaling a CG direction is not a full trust-region subproblem solve and does not inherit its guarantees merely by adapting a radius.

## Reuse the raw direction on contraction

Preserve the raw CG direction p without mutation. For a fixed base point x, construct

\[
\alpha = \min(1,\Delta/\|p\|_\infty),\qquad
x_{\mathrm{trial}}=\operatorname{clamp}(x+\alpha p,l,u),\qquad
\delta=x_{\mathrm{trial}}-x.
\]

Handle a zero or nonfinite raw direction explicitly. Always compute acceptance against the same base objective and the predicted reduction for the actual displacement delta.

Initially allow at most two same-direction contractions after a rejection, within the existing overall trial and forward-evaluation budgets. If those fail, increase damping using the existing rejection rule and compute a new CG direction. Keep damping fixed while testing different lengths of one direction. Apply the accepted damping update only once, after selecting the candidate.

A small contracted step after failed trials must not be mistaken for successful convergence while the projected gradient remains large. Preserve a meaningful termination reason and diagnostic.

### Workspace correctness is essential

Trial forward evaluations overwrite the atmosphere, synthesis workspace, and possibly derivative recording state. A saved linearisation object is not necessarily an immutable recording of the base point.

Before implementing direction reuse, establish which arrays and backend records are owned by the base linearisation and which alias mutable workspace. Either preserve the necessary base state correctly or explicitly restore it before derivative products. Count and log every restoration, forward evaluation and derivative call. Do not promise a forward-only retry unless that is true for the actual backend.

When the displacement remains proportional to p, caching Jp allows predicted reduction to be evaluated from

\[
\operatorname{pred}(\alpha)=-\alpha g^\mathsf{T}p-\alpha^2\|Jp\|^2.
\]

This requires one valid base-point JVP and the base gradient. It avoids another JVP for each scalar length. Once projection changes the displacement nonuniformly, generally J delta is not alpha Jp. Compute the correct product or use a separately justified equivalent calculation; do not approximate it silently.

## Defer speculative expansion until the first comparison

First grow the radius across accepted outer iterations. This introduces no speculative forward after acceptance.

A later optional experiment can try one longer candidate after a strongly accepted, radius-limited step. Start with a factor of 1.5, cap alpha at 1, and keep the original accepted candidate if expansion fails. Do not extrapolate beyond the raw CG step in the first implementation.

Both candidates must be evaluated against the same base objective. Require the expanded candidate to satisfy acceptance and improve on the shorter accepted candidate. Preserve the shorter candidate's parameters and objective components. Restore the chosen candidate's workspace before continuing, checkpointing, or writing output. Charge restoration costs to the expansion experiment.

An expansion failure must not erase an already accepted improvement. Update persistent radius and damping once, with explicitly defined behavior when the shorter candidate wins after a failed expansion; a conservative choice is to retain that accepted radius rather than grow it.

## Interaction with damping

Keep `legacy` as the default damping policy. The crop comparison provides no performance evidence for promoting `cg_aware`, although keeping it as an optional tested policy is reasonable.

Larger CG residuals on the full map alone do not establish that CG-aware damping will improve it. Do not infer a benefit without a comparison. The minimum-damping experiment also did not measure the floor's effect, because it never became active.

Use legacy damping in the first adaptive-limit comparison. Include CG-aware damping as a separate comparison case. Do not introduce diagonal memory in this experiment.

During same-direction trials, hold damping fixed. Once a direction is abandoned, apply the rejection damping update and rebuild the operator and preconditioner consistently for the new solve. Radius changes alone do not require rebuilding CG's operator.

## Diagnostics needed

For the largest absolute raw control change, report its variable, native node coordinate and index, control-grid x/y indices, sign, scaled change, and physical-unit change. Use deterministic tie breaking. Distinguish control-grid coordinates from atmospheric grid indices when the grids differ.

Also report:

- Per-variable absolute raw-step median, p90, p99 and maximum.
- Fraction of controls exceeding the radius.
- Raw norm, radius, scalar alpha, limited norm and actual projected norm.
- Number and fraction of controls changed by bounds, with a measure of how much projection changes the displacement.
- Radius used, next radius and update reason.
- Whether the candidate reused a direction, required a new JVP, restored the base point, or recomputed CG.
- Predicted and actual reduction, gain ratio, and data objective separately from already-weighted regularisation.
- Timings and derivative/forward counts, including restores and discarded trial candidates.

Compute diagnostics once on the replicated control vector and broadcast decisions as appropriate; do not MPI-sum replicated controls. Avoid large unnecessary diagnostic allocations or sorting on every rank.

For core-weighted spectra, label the weighted data objective distinctly from unweighted spectral chi-square.

## Alternatives not recommended as the first change

A D-scaled 2-norm changes the metric and introduces sensitivity to the two-probe curvature estimate. It also needs a deliberate normalization across map sizes. It should be evaluated separately rather than assumed superior.

Independent variable, column or node limits may address an outlier suppressing global progress, but they change the direction of the coupled step. They require valid predicted reductions, descent checks and dedicated tests. First establish from diagnostics which controls dominate the limit.

Removing the limit and relying on the present damping rule is not supported by the comparison: the longer displacements have not been tested, and the present damping is weak along the tested directions.

## Next four-case comparison

| Case | Step limit | Damping |
| --- | --- | --- |
| A | Fixed radius 1 | Legacy |
| B | Fixed radius 2 | Legacy |
| C | Adaptive radius, initial 1 and maximum 4 | Legacy |
| D | Same adaptive policy as C | CG-aware |

Keep CG20, tolerance, probes, preconditioner, inputs, weights, regularisation, hardware, and stopping budgets identical. Start each case from identical parameters. Use the same contraction implementation in C and D. Do not mix speculative accepted-step expansion into this first comparison.

Save existing comparison results before repurposing resources. Stopping or launching runs is a separate operational action, not performed by this review.

Evaluate objective versus elapsed time and derivative-call budget, time to reach common objective thresholds, rejected-trial/restoration overhead, line-specific unweighted spectral errors, Halpha-core errors, atmospheric artifacts and termination behavior. Include time beyond the last accepted step in equal-time comparisons. Preserve checkpoints so final atmospheric comparisons can use a common stage or objective threshold rather than only iteration count.

A crop win is evidence for a subsequent larger-map test, not proof that the same benefit will hold at 252 by 252. The global maximum and distribution of weakly constrained controls can change with map size.

## Compatibility and tests

Keep the fixed-limit default and its numerical path unchanged. Persist an adaptive radius with an explicit checkpoint schema and policy. Existing Julia serialized state types need deliberate compatibility handling; adding a field is not automatically backward compatible. For old checkpoints, define how the initial adaptive radius is supplied and log that initialization. Reject or explicitly log policy changes on resume.

Required tests include:

1. Radius update thresholds, finite bounds, zero/nonfinite directions and unchanged legacy behavior.
2. A coupled ill-conditioned problem where the limit actually shortens the step.
3. Direction preservation and rescaling from the original raw step, never from a previously shortened copy.
4. Correct predicted reduction with and without bound projection.
5. Rejected-forward workspace mutation followed by a valid base-point product and retry, including a backend or fixture that exposes aliasing bugs.
6. Bounded retry counts, duplicate candidates, infeasible trials, minimum-radius handling, stop requests and forward-evaluation limits.
7. If expansion is later added, restoration of the shorter accepted candidate after a worse or infeasible expansion.
8. Uninterrupted versus resumed runs, old-checkpoint migration, and persistence of the chosen radius and policy.
9. MPI-consistent selection, diagnostics and acceptance; exact derivative/forward accounting.
10. The complete FFNOInversion.jl test suite before implementation changes are committed.

## Reference

[Ceres nonlinear least-squares documentation](https://ceres-solver.readthedocs.io/latest/nnls_solving.html) distinguishes a true constrained trust-region solve from a line search along a chosen direction. The proposed adaptive limit is a practical step-length experiment using the existing expensive Krylov direction.
