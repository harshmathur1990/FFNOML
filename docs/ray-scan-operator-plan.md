# Ray-scan neural operator: plan

Written 2026-12-04. Branch `ray-scan-operator` (from main 962c4e7).

## Summary

A new population model, `RayOperator3D` in `models/ray_operator.py`, in which the global coupling between grid points
is a learned radiative transfer along MULTI3D's 24 rays, instead of the FFNO's Fourier mixing. Everything else stays
as it is: the training data, normalisation, patches and height augmentation, the loss, the multi-GPU training, the
inputs (T, v, nₑ, ρ, z_scale, dx, dy) and the output, the level-fraction head with MULTI3D's LTE prior
(`FFNO3D.head_output`). One scheme for H and Ca II.

- **Why.** Populations depend on distant gas only through the radiation field, and along a ray that obeys
  dI/ds = −κ I + η with κ and η set by the local gas. A recurrence of this form reaches the whole cube at full
  resolution, with no truncated modes, and the coupling depends on the atmosphere: an opaque layer blocks, a thin one
  passes. The FFNO's Fourier kernel is the same for every atmosphere and has to build this from many modes (1001 in
  height).
- **What it should buy.** Prediction and derivatives that sweep the cube level by level, so that GPU memory no longer
  grows with the cube (Phase 5). Training still runs on full patches and pays the full price.
- **What it does not buy.** Compute: 24 rays × channels × blocks per grid point can cost more operations than the
  FFTs.
- **Decision points.** After Phase 2 (does it learn at all on a small set), after Phase 4 (does it reach zaug's
  validation loss and line-core scores). If it does not, the branch stays an experiment.

## The angle set

MULTI3D's runs use `anglequad = 'set_a4'` (`multi3d/run/multi3d.input`; `src/mgeometry.f90`, `set_ang`). It has
3 rays per octant, with (μx, μy) = (0.8819, 0.3333), (0.3333, 0.8819) and (0.3333, 0.3333), so μz = 0.3333, 0.3333 and
0.8819, and equal weights. Reflections in x and y give 12 directions with μz > 0, and each is swept upward and downward:
24 rays. The model takes these directions and weights as constants. To check before Phase 4: that the training
cubes' MULTI3D runs used `set_a4` too (their `multi3d.input` on Olivia/Betzy).

## Architecture

```
inputs x [B, 6, D, H, W] (normalised), z_scale [B, D, H, W] (Mm), dx, dy (m)
  │
  lift: as FFNO3D (1×1×1 conv, depth-weighted GroupNorm, GELU)  → features u, width C
  │
  n_blocks × RayBlock:
  │   1. local step (pointwise MLP of u and the ray's projected velocity v·n_r):
  │        κ[c, r] = softplus(…) > 0  "opacity",   η[c, r]  "emission",   c = 1..C_ray channels, r = 1..24 rays
  │   2. sweeps along z (12 directions down, 12 up), one level at a time:
  │        h_r(level i+1) = exp(−κ Δs) · Shift_r(h_r(level i)) + (1 − exp(−κ Δs)) · η/κ
  │        Δs = Δz / μz;  Shift_r moves the previous plane by Δz·(μx, μy)/μz horizontally, periodic
  │   3. mean intensity J[c] = Σ_r w_r h_r at every point (the A4 weights); also its anisotropy (Σ_r w_r μ_r h_r)
  │   4. update: u ← u + MLP([u, J, anisotropy]) with a depth-weighted GroupNorm, as the FFNO blocks
  │
  head: proj1, proj2 and head_output exactly as FFNO3D (log10 level fractions, LTE prior, total correction)
```

- **Sweeps along z only.** Every A4 ray has μz ≥ 0.333, so each ray crosses every level, and a sweep is a loop over
  the D levels with a whole horizontal plane at each step (well parallel on a GPU). Horizontal periodicity is handled
  by the shift, so there is no ring problem.
- **The shift.** A uniform displacement per (level, ray, sample) in cells: integer part with `torch.roll`, fractional
  part by linear interpolation of neighbours (short characteristics in MULTI3D interpolate too). At μz = 0.333 a level
  50 km thick shifts a ray by 2.6 dx at 48 km; any size is handled. Units: z_scale is in Mm, dx and dy in metres
  (as `SpectralConv2dFull`).
- **The update form** `h ← e^{−κΔs} h + (1 − e^{−κΔs}) S`, S = η/κ, is the exact solution for a constant source over
  the step. It is stable for any κΔs, and converges to the right limit when a level is refined (it depends on the
  physical Δs, not on the number of levels), which the height augmentation tests.
- **Boundaries.** Downward rays enter at the top with h = 0 (no incident radiation; a learned constant is an option).
  Upward rays start at the bottom with h = S, the thermalised value, as MULTI3D's lower boundary.
- **Velocity.** Line opacity depends on the Doppler shift along the ray, so κ and η for ray r take the projected
  velocity v·n_r (inputs 1–3) besides u. This is the one place where rays differ in the local step.
- **Repeated blocks** play the part of Λ-iteration: scattering and the coupling of radiation and populations are
  learned across blocks, not built in.
- **Sizes to start with (Phase 2):** width C = 96 (as zaug), C_ray = 16, n_blocks = 4. These are the knobs of
  Phase 4.

## Memory and speed in training

The sweep state per level is [B, C_ray, 24, H, W]. Keeping it at every level for the backward pass costs, for a
96 × 96 patch with D = 452 and C_ray = 16, about 96²·452·24·16·4 B ≈ 6.4 GB per block and sample. So:

1. Phase 1: checkpoint the sweep in segments of about √D levels (store the state at segment boundaries, recompute
   inside). Memory about 2√D planes instead of D.
2. Phase 3, if needed: a custom autograd function whose backward pass is the adjoint sweep (the same recurrence run in
   the opposite direction, with the transposed shift). It stores only the segment states. The same code later gives
   the inversions' VJP.

Speed: D sequential steps × 2 sweeps × n_blocks, each a few kernels on a [B, C_ray·12, H, W] plane, so about 3600
small steps per forward pass. `torch.compile` of the step, or a fused kernel, if this dominates.

## Integration (everything else unchanged)

- `models/ray_operator.py`: `RayOperator3D` and `RayBlock`. Imports from `models/ffno_model.py` what it shares
  (`_wgn`, `depth_weights`, `multi3d_lte_tables`, `multi3d_lte_log_weights`, `PointwiseMLP`) and reuses the head
  unchanged. `models/ffno_model.py` is not modified.
- `config.py`: `MODEL` from `FFNOML_MODEL` (default `FFNO3D`), and a `RAY_MODEL_CONFIG` used when it is
  `RayOperator3D`, overridable by `FFNOML_MODEL_CONFIG` as now. The FFNO's fixed switches apply only to FFNO3D.
- `model_builder.py`: `RayOperator3D` → model class, `RayBlock` as the FSDP wrap unit.
- `train_gpu.sh`: the training directory name follows `MODEL` (now hard-coded `training_FFNO3D_…`).
- Not in the first phases: `ffno_fsdp_runtime.py`, `distributed_inference.py`, the batched and FSDP services, the
  inversion. They assume the FFNO; the ray model gets its own prediction and derivative paths in Phase 5.

## Phases

| Phase | What | Where | Exit |
|---|---|---|---|
| 0 | This plan | — | Agreed |
| 1 | `models/ray_operator.py` and unit tests | CPU (hyades), eagle7 | Tests below pass |
| 2 | Wiring (config, builder, train script); short training on a small subset (one simulation, few patches) | eagle7 | Loss falls clearly below the LTE prior's; memory and time per epoch measured |
| 3 | Memory and speed: segment checkpointing, then the adjoint sweep if needed | eagle7 / eagle9 | 96² patches with full depth fit on one H200 at batch ≥ 1 with margin |
| 4 | Full training, H then Ca II, zaug's data and recipe | Olivia (each submission approved) | Validation loss and line-core NMAE vs MULTI3D compared with zaug |
| 5 | Level-by-level prediction and VJP for whole cubes on one GPU; service integration | eagle9, then Olivia | Whole en024048 cube on one MI100; adjoint vs finite differences |

### Unit tests (Phase 1)

- Shapes and output dtype; the head gives LTE populations when its logits are zero (as for FFNO3D).
- **Uniform medium:** constant κ, η: deep inside, every ray gives h = η/κ, so J = S; near the top, the downward rays
  follow 1 − e^{−τ/μz}.
- **Shift:** integer shifts equal `torch.roll`; a horizontal roll of the input rolls the output (translation
  equivariance, with periodic boundaries).
- **Refinement:** the same smooth atmosphere sampled on D and 2D levels gives nearly the same output from a random model
  (the update depends on Δs, not on the level count).
- **Symmetry:** an atmosphere mirrored in x gives the mirrored output (the A4 set is symmetric).
- Segment checkpointing gives the same values and gradients as the plain loop; gradients are finite.
- The FFNO tests stay green (full suite before any commit).

## Open questions

1. Did the training data's MULTI3D runs use `set_a4`? (The angle set is a constant of the model, not learned.)
2. Start sizes: C_ray = 16, 4 blocks, width 96. Larger C_ray means more "frequencies" per block and linear cost.
3. Keep anything of the FFNO (for example a cheap vertical operator) in the blocks, or rays only? This plan: rays only.
4. Top boundary: h = 0 or a learned constant per channel.
5. Bilinear shift (diffusive, like short characteristics) or a sharper interpolation, if the tests show smearing.
