# GPU radiative transfer and 3D NLTE: gated plan

Status: plan, nothing implemented. Started 11 December 2026.

## Objective

A GPU-native, globally coupled, multilevel 3D NLTE solver (Newton–Krylov) for hydrogen and Ca II, accelerated by
physical (Fourier) and learned (FFNO) approximate inverse operators. Hydrogen is a target from the start, not an
extension: every design choice must hold for the H atom (Lyman lines, Lyman continuum, hydrogen as the main electron
donor). The first payoff on the way is GPU spectral synthesis for the existing FFNOML inversions.

Every phase ends at a gate: the next phase starts only when the gate is met, and the decision is written down with its
numbers.

## Scope

Excluded:

| Excluded | Reason |
| --- | --- |
| Separate 1D or 1.5D NLTE code | The objective is global 3D coupling; homogeneous and stratified tests use the 3D code |
| ALI or MALI solver | MULTI3D is the external reference and its converged populations are the truth |
| New inversion code | FFNOInversion.jl exists |
| FFNO trained on the analytical homogeneous inverse as a milestone | The exact inverse is known; it is a unit test at most |
| PRD, polarisation | After H and Ca II work; see "Later". `atom.h6_tiago2` gives Lyα and Lyβ Doppler profiles, the MULTI3D approximation the truth was computed with |
| Multi-GPU before Phase 5 | Phases 1–4 fit on one 32 GB GPU |
| GPU HSEMHS as a prerequisite | Independent track |

## Language and location

All GPU code is Python (PyTorch), in this folder (`gpu_rt/`), separate from `ffno/`.

- FFNO populations stay on the GPU in the same process as the synthesis and transport: no inter-process GPU sharing.
- One code runs on CUDA (eagle7, eagle8) and ROCm (eagle9) through the existing torch environments.
- `torch.fft` for the Fourier preconditioner; the FFNO training code for the neural preconditioner.
- Tangents (JVP) and adjoints (VJP) are written by hand. Autograd is a cross-check only, never the production path
  (its tape would hold every intermediate field).
- Sweeps loop over planes in Python; each step is a batched tensor operation over (x, y, frequency, direction). A
  custom kernel (Triton) only where profiling shows the loop overhead matters.

Julia keeps the CPU reference synthesis (Forward.jl, FFNOInversion.jl), the equilibrium (HSEMHS) and the inversion.

## Machines

Only hyades, hyades2–21 and eagle7–9.

| Host | Hardware | Use |
| --- | --- | --- |
| eagle8 | 2× V100S 32 GB, fast FP64 | FP64 verification, main benchmarks (`NCCL_P2P_DISABLE=1`) |
| eagle9 | 2× MI100 32 GB, fast FP64, 124 GB RAM | ROCm cross-check, FP64 verification |
| eagle7 | 6× T4 16 GB, FP64 at 1/32 rate, 502 GB RAM | FP32 runs, FFNO training, Phase 5 multi-GPU |
| hyades2–21 | CPU, InfiniBand | Julia CPU reference, MULTI3D reference runs, regression |

FP64 tangent and finite-difference tests never run on the T4s.

## Verification rules (all phases)

- Tangents: relative error E(h) = ‖Jp − (G(u+hp) − G(u−hp))/2h‖ / ‖Jp‖ over a sweep of h, in FP64. The error must
  fall as h² until round-off. Cosine similarity is reported as well but is not sufficient: it ignores magnitude.
- Adjoints: dot-product test ⟨Jv, w⟩ = ⟨v, Jᵀw⟩.
- GPU against the CPU reference in FP64 first; FP32 against FP64 sets the precision budget.
- Before any commit, push or pull request: `./run_regression.sh OUTPUT_DIR`, every part reported.

## Phase 0: GPU synthesis

The existing synthesis, forward, JVP and VJP, on the GPU next to the FFNO.

0.1. Re-profile one LM iteration on the current code (spherical-speed fixes included), with the end-to-end stand-ins in
`data/ffnoml/analysis/e2e_profile_20261209` (inversion_proxy252, inversion_cart48) on hyades and eagle7/8. Split the
Julia time into synthesis, equilibrium, EOS and transfers. The earlier 58 % Julia share predates those fixes.

Gate 0a: if synthesis is a small share of the iteration (under about 20 %), skip the rest of Phase 0 and go to Phase 1.

0.2. Interface design: the FFNO service returns spectra and their tangents instead of populations. Julia sends the
atmosphere, receives spectra; synthesis VJP and FFNO VJP chain on the GPU. Spectra are smaller than populations, so
transfers shrink.

0.3. Port, each against the Julia CPU code:

1. Opacity and emissivity (line profiles, Planck function, continuum)
2. Short-characteristic formal solution along the existing views
3. JVP (E(h) test, FP64, eagle8)
4. VJP (dot-product test)

0.4. End-to-end LM iteration on eagle7/8 + hyades, with the proxy and the real FFNO; regression.

Gate 0b: lower end-to-end iteration time, identical results within tolerance, regression passes.

## Phase 1: 3D transport with tangents

Ω·∇I = η − χI with χ = χ(ν, Ω) from the start, so Doppler shifts are only input data.

1.1. Design note before code: upwind interpolation scheme (smooth, so the discrete operator is differentiable),
angular quadrature, vertical boundaries (no incoming radiation at the top, thermalised bottom), frequency batching,
the operators `transport(state) -> rates` and `transport_jvp(state, perturbation) -> d_rates`, memory layout.

1.2. Grids 16³ then 32³, periodic horizontally. J accumulated during the sweep; no array of size
points × frequencies × directions is ever stored.

1.3. Fourier response of a sinusoidal source perturbation, in three steps so each discretisation error is seen alone:

1. Continuous transport: Λ̂(k) = arctan(k/χ) / (k/χ)
2. Discrete quadrature: Λ̂_Q(k) = Σ_m w_m χ / (χ + i Ω_m·k)
3. The discrete short-characteristic solver under grid refinement

1.4. Other tests: constant source and extinction (exponential attenuation), a horizontally localised source reaching
neighbouring columns, grid refinement.

1.5. Tangent: E(h) and cosine on an inhomogeneous cube with velocity gradients (FP64, eagle8 and eagle9).

Gate 1: analytical tests pass, the tangent passes, horizontal coupling shown in an inhomogeneous moving cube.

## Phase 2: two-level atom and Fourier preconditioning

A S = b with A = I − (1 − ε)Λ, solved matrix-free with GMRES (orthogonalisation in FP64).

2.1. Preconditioners:

| Preconditioner | Role |
| --- | --- |
| None | Reference |
| Local: [1 − (1 − ε)Λ*]⁻¹, Λ* the diagonal of the discrete operator, accumulated in the sweep | Cheap classical baseline (a preconditioner, not an ALI solver) |
| Fourier diffusion: horizontal FFT, batched vertical tridiagonal solves, discretised consistently with the transport | Main idea |
| Rational Fourier, 1, 2, 4, 8 terms | More accurate transport approximation |

2.2. Test grid on eagle8, eagle9 as cross-check:

| Parameter | Values |
| --- | --- |
| Grid | 16³, 32³, 64³ |
| ε | 1e-2, 1e-4, 1e-6, 1e-8 (Lyman-like scattering) |
| Opacity | Homogeneous, stratified, inhomogeneous |
| Velocity | Static, smooth flow, strong gradients |

2.3. Record per run: wall time, Krylov iterations, peak VRAM, the smallest restart length that still converges, and
how iterations grow with grid size and with 1/ε.

Gate 2: a reproducible advantage of the Fourier preconditioner over the local one in wall time, or in its scaling with
grid size or ε, or in memory. No fixed speed-up threshold. The two-level atom is a laboratory; a moderate result here
does not by itself rule the method out for H or Ca II.

## Phase 3: FFNO preconditioner

3.1. Training pairs from the Phase 2 operator on many atmospheric cubes: draw p, compute r = Ap. Targets: p, and
p − M_F⁻¹r if the Fourier preconditioner survived Phase 2. Data in `data/ffnoml/analysis/`.

3.2. Train with the existing FFNO code on eagle7. A conditionally linear architecture only if this works.

3.3. Evaluate on atmospheres not seen in training: ‖r − A N(r)‖, GMRES iterations, wall time including inference.

Gate 3: lower wall time than the best classical preconditioner, or a clear scaling or memory advantage. Otherwise
parked.

## Phase 4: multilevel H and Ca II with Newton–Krylov

One code for both atoms, the repository's `inputs/atoms/atom.h6_tiago2.yaml` (5 H I levels + H II) and
`atom.ca2.yaml` (Ca II levels + Ca III). Hydrogen is the primary target; Ca II runs through the same code from the
first day.

4.1. Matched references first. The en024048 truth was computed at 504²; the 252² cube is a stride-2 subsample and a
crop is not periodic, so neither is a like-for-like reference. Run MULTI3D on hyades on a degraded, periodic en024048
cube (63², then 126²), for H and for Ca II, with the atom, background opacity and nₑ recorded, and record its
core-hours.

4.2. Residual G_i(n) = Σ_{j≠i} (n_j P_ji − n_i P_ij) with one logarithmic variable per level less one, conserving the
element's total. Bound-bound and bound-free transitions, collisions, complete redistribution, nₑ prescribed as in the
reference, fixed grid. Matrix-free Jacobian from the Phase 1 tangent transport, checked with E(h). Hydrogen-specific:

- The active H atom replaces the background tables of its own opacities (H I bound-free, and the H I populations
  entering H⁻ and Rayleigh scattering), so nothing is counted twice and the background responds to the populations.
- Lyman lines and the Lyman continuum are the most optically thick transitions and set the hardest preconditioning
  case; Lyα and Lyβ use the atom file's Doppler profiles.
- Collisional rates of H depend strongly on nₑ, which is fixed in this step.

4.3. Stopping rule from the solver's own equations: the dimensionless residual
𝓔_i = |Σ_{j≠i}(n_j P_ji − n_i P_ij)| / (Σ_{j≠i}(n_j P_ji + n_i P_ij) + f), the population change and the conservation
error. MULTI3D populations are for validation only.

4.4. Configurations, as far as the preconditioners survive:

| Start | Preconditioner |
| --- | --- |
| LTE | Local |
| FFNO (zaug) | Local |
| LTE | Fourier |
| FFNO | Fourier |
| FFNO | Neural |
| FFNO | Hybrid |

4.5. Report against the matched MULTI3D run: population error by level and height, line-profile error, residual,
number of transport evaluations (the cost measure, more than Newton steps), GPU-hours against MULTI3D core-hours, wall
time, peak memory.

Gate 4: H and Ca II populations converged by the solver's own criterion that agree with MULTI3D, at a clearly lower
cost on documented hardware.

## Phase 4b: hydrogen charge conservation

4b.1. nₑ becomes an unknown at every point, with one more equation: nₑ = n_p + electrons from the other elements
(from the EOS at fixed T and ρ). It joins the Newton vector, and the Jacobian gains the nₑ dependence of the collisional
rates, of the background opacities and of the Ca II ionisation.

4b.2. Validation: charge balance and the statistical-equilibrium residual to the same tolerance as Phase 4; with nₑ
fixed to the reference values the Phase 4 solution is recovered exactly. Comparison with the FFNO-H
charge-conservation branches on the same cubes. MULTI3D with prescribed nₑ is no longer a like-for-like reference here,
so differences are reported, not gated on.

Gate 4b: converged, charge-conserving H populations with a documented change from the fixed-nₑ solution, at a
cost comparable to Phase 4.

## Phase 5: scaling and integration

Only after Gate 4 (Gate 4b may run alongside).

5.1. 126² and 252² on one or two GPUs (eagle8, eagle9). Full 504² × 496 only with domain decomposition over the six
T4s of eagle7: one Krylov vector is about 2.5 GB there, so memory limits the restart length.

5.2. Mixed precision, distributed FFTs and a coarse-grid neural preconditioner only where profiling shows the need.

5.3. Optional population backend in FFNOML.

## Later

PRD for the Lyman lines (instead of the Doppler-profile approximation) and polarisation. Time-dependent hydrogen
ionisation needs the MHD history and is outside a post-processing solver.

## First actions

1. Item 0.1: re-profile on the current code.
2. Check torch with CUDA on eagle7/8 and ROCm on eagle9 in FP64, and the cost of a plane-sweep loop at 252² × 496.
3. Inventory for item 4.1: which MULTI3D en024048 H and Ca II runs exist (grid, atom, nₑ, how H was read) and
   whether MULTI3D builds on hyades for a degraded cube.
