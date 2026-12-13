{% include-markdown "../examples/inversion_run/START_HERE.md" rewrite-relative-urls=false %}

## Solver settings and restarting a running allocation

For current LM damping and step-length policies, spatial block preconditioning, checkpoint precedence and the
`outputs/RESTART` mechanism, see the
[solver guide](../../docs/solvers.md). A fresh segment reuses accepted controls but resets damping, radius and iteration
history; it keeps the same allocation and its original deadline. The guide also explains changing spectral weights
between runs and reading the per-call GPU timings.
