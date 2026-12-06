# Advice on damping for work-limited matrix-free LM

This responds to `lm_damping_advice_brief.md`. It is a recommendation for implementation and controlled evaluation, not a claim that a new damping policy has already improved an inversion.

## Recommendation

Keep gain-ratio acceptance, but make damping reduction conditional on the accuracy of the Krylov solve. Implement this behind an option, preserving the existing policy as the default for reproducibility. Do not implement a full STiC-style search over damping values as the first change.

The reported twelve solves all reach the 20-step CG cap without attaining the requested relative tolerance of 0.1. Nevertheless, the present rule halves damping after each accepted high-ratio step. A high gain ratio establishes agreement between predicted and actual reduction along the proposed step; it does not establish that the linear system was solved accurately.

The objective continues to decrease. These observations alone do not prove that larger damping, more CG steps, or a different preconditioner would improve reduction per hour.

## First policy to implement

Add an explicitly named option such as `damping_policy = "cg_aware"`; retain `"legacy"` as the default. Use a shared update helper to avoid inconsistent rules between solver paths.

| Outcome | Damping for the next solve |
| --- | --- |
| Accepted, gain ratio > 0.75, CG reached its requested tolerance | Multiply by 0.5 |
| Accepted, gain ratio > 0.75, CG stopped at its iteration cap | Hold unchanged |
| Accepted, gain ratio from 0.25 through 0.75 | Hold unchanged |
| Accepted, gain ratio below 0.25 | Provisionally multiply by 2 for the next outer iteration |
| Rejected, or CG reports nonpositive curvature/nonfinite arithmetic | Retain the existing factor of 4 and retry safeguards |

Apply configured minimum and maximum damping bounds to every update. Keep the existing acceptance criterion. Increasing damping after an accepted low-ratio trial must not undo that acceptance or trigger another solve at the old atmosphere.

For the dense path, successful factorization is the counterpart of a completed linear solve; there is no CG work-cap condition. Retain existing handling of stop requests and walltime exits. This is a practical policy to evaluate, not an optimality or convergence guarantee for the bounded, clipped, inexact solver.

This change adds no derivative requests or trial forward evaluations. It prevents automatic damping collapse while the linear solve is demonstrably work limited. It does not guarantee that holding damping at its starting value will make CG attain tolerance.

Do not initially add automatic damping increases solely because CG hits its cap: first evaluate the simpler hold rule. Repeated cap hits do not establish that increasing damping is the most cost-effective response.

## Damping scale and floor

The current system is

\[
H = 2J^\mathsf{T}J,\qquad (H+\lambda D)\delta=-g.
\]

In coordinates scaled by the positive diagonal D, the operator is

\[
D^{-1/2}HD^{-1/2}+\lambda I.
\]

Therefore damping already acts relative to the estimated curvature scale. Do not multiply a damping floor by `max(D)` again.

`minimum_damping = 1e-4` is a reasonable experimental safeguard, not a calibrated optimum. Its effect depends on the spectrum of the scaled normal matrix. The current `damping_floor` option floors entries of D; it is distinct from `minimum_damping`.

Keep algorithmic damping distinct from the user-selected atmospheric regularisation. Increasing damping changes trial steps; it does not change the specified residual objective or replace physical regularisation.

## Diagnostics to add

Record per trial:

- Damping used and proposed next damping, with the reason for the update.
- CG termination reason, iterations, requested tolerance, and achieved relative residual.
- Predicted reduction, actual reduction, and gain ratio.
- Raw CG step norm, step-limiting factor, actual projected step norm, and number of controls changed by bound projection.
- Time and derivative-call counts for probes, CG, trial-step JVP, and trial forward evaluation.
- Data objective and already-weighted regularisation separately.

Using the actual projected trial step, also compute

\[
q_\lambda = \frac{\lambda\,\delta^\mathsf{T}D\delta}{2\|J\delta\|^2}.
\]

The trial-step JVP is already computed for predicted reduction. This diagnostic therefore needs no extra JVP or VJP. Handle a zero denominator explicitly. It measures damping relative to Gauss–Newton curvature along this step, not the condition number of the full operator.

Frequent step limiting or bound projection matters: the accepted step can differ substantially from the raw CG solution. Preserve the current practice of evaluating predicted reduction using the actual trial step.

## Controlled comparison before a large run

Start each case from the same parameters, observation, weights, regularisation, probe configuration, and hardware:

1. Legacy policy, 20 CG steps.
2. CG-aware policy, 20 CG steps.
3. Legacy policy, 40 CG steps.
4. If resources permit, CG-aware policy with a minimum damping of 1e-4.

Use a spatially structured small 3D problem that exercises cross-column coupling and regularly hits the CG cap. Uniform FALC and an eight-control fixture alone cannot establish behavior for the full-map problem.

Compare objective reduction at equal elapsed time and derivative-call budget, accepted/rejected trials, CG convergence, line-specific unweighted spectral errors, and recovered atmosphere. For core-weighted runs, distinguish the weighted data objective from ordinary unweighted spectral chi-square.

Choose based on progress per hour. More CG iterations may produce a better step but cost too much; larger damping may make the linear solve easier while shrinking outer progress. Neither wins by assumption.

## Diagonal memory: separate follow-up

Test the STiC-inspired componentwise rule separately:

\[
D_k = \max(\widehat D_k,\;0.4D_{k-1}),
\]

with finite, positive diagonal safeguards. This requires one control-sized history vector and no extra derivative calls. It can stabilize changes in estimated curvature, but can also retain overestimates and suppress useful movement.

The current probe signs are deterministic and reused across iterations. Describe the issue as error in a two-probe estimate as the Jacobian changes, rather than fresh independent random noise every iteration.

If memory is implemented, explicitly define how its diagonal enters damping and preconditioning, and retain the SPD construction. Persist it in checkpoints. Define an initialization for older checkpoints that lack the field; do not promise identical trajectories across that migration. Changing Julia serialized state structures requires deliberate compatibility handling.

Do not combine diagonal memory and the new damping rule in the first comparison, because their effects would be difficult to separate.

## Alternatives to defer

- Nielsen's accepted-step update also reduces damping at high gain ratios. It does not by itself address a capped, insufficiently converged CG solve.
- A full STiC damping search can require several expensive Krylov solves per outer iteration. Even a single additional candidate can approximately double the solve cost.
- A true scaled trust-region implementation deserves separate design and testing; clipping the existing step is not equivalent to solving that trust-region subproblem.
- There may eventually be value in searching damping within a retained Krylov subspace, but that is a different implementation with extra storage and numerical safeguards. Do not assume it requires, or provides, a fresh full solve for every candidate.

## Required tests

1. Unit-test every update branch, threshold equality, damping bounds, and unchanged legacy behavior.
2. Use an ill-conditioned coupled problem where capped CG genuinely misses tolerance; verify that high-ratio acceptance holds damping under the new policy.
3. Confirm that a converged high-ratio solve permits damping reduction.
4. Verify low-ratio acceptance remains accepted while increasing next-iteration damping, and rejected trials retain their retry behavior.
5. Compare dense and tightly converged matrix-free solves on the same small residual problem.
6. Exercise active bounds and shortened steps; verify predicted reduction corresponds to the actual projected step.
7. Check uninterrupted versus resumed execution for both policies, including damping, accepted parameters, and any new persistent state. Define what happens when restarting with a different configured policy and log that choice.
8. Verify MPI-consistent decisions and assert that policy and diagnostic changes introduce no additional derivative calls.
9. Run the complete FFNOInversion.jl suite before committing implementation changes.

## References

- [Ceres: nonlinear least squares and inexact Levenberg–Marquardt](https://ceres-solver.readthedocs.io/latest/nnls_solving.html).
- [Madsen, Nielsen and Tingleff: Methods for Non-Linear Least Squares Problems](https://www2.imm.dtu.dk/pubdb/edoc/imm3215.pdf).

The immediate deliverable should be the optional CG-aware policy, diagnostics, tests, and a controlled comparison. No production run or change to the default is justified by the brief alone.
