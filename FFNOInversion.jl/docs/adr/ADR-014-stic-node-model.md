# ADR-014: STiC node model

## Status

Accepted (PR #74, 29 November 2026). Default for every inversion.

## Context

The first inversions carried corrections at the nodes, linear in depth, added to the start atmosphere. The start's
structure between the nodes survived every iteration, kinks in the start (a FALC transition region inside the column)
stayed, and the nodes could not reshape a layer the start had wrong.

## Decision

`[inversion] node_model = "value"` (default) follows STiC's `depth_model = 0`: the node values are the atmosphere. The
start atmosphere is sampled linearly at the nodes once, for the initial values, and nothing else of it is kept. Between
the nodes the profile is STiC's monotone cubic Hermite (`hermpol`, `depth_interpolation = 2`; `node_interpolation =
"hermite"`), with slope 0 at the first two and the last node, and constant beyond the end nodes; `"linear"` is the
alternative. `node_model = "correction"` keeps the earlier behaviour.

Above the top node the column holds the top value; the population mesh adds the transition region and the corona above
the column top (`corona_temperature_k`, `corona_transition_m`), so the top node also sets where the transition region
starts. Regularization acts on the column, not on the mesh.

The column-to-mesh interpolation must be smooth for this to converge: with linear interpolation the objective had a kink
where a column point crossed a mesh height, and L-BFGS stalled there; natural cubic splines (`[population.mesh]
interpolation = "cubic"`, exact adjoint including the knot heights) remove it.

## Consequences

The number and placement of nodes is now the main modelling choice. On FALC (RH Hα) 10 nodes per variable at log τ500 =
−8, −7, −6, −5, −4, −3, −2, −1, 0, 1.5 fitted to χ² 0.125, where 6 nodes for T and vz and 4 for vturb stopped at 2.96. A
transition region inside the column can only be as sharp as one node interval.
