# Implementation: spherical solar geometry for the formal solution

Branch `spherical-geometry`, based on main `56060e8`. The requirements are in [feature-request.md](feature-request.md),
and the figures in [figures/](figures/).
- A phase is complete only when its gates pass.
- Before any commit, push or pull request, the complete regression (`./run_regression.sh OUTPUT_DIR`) must also pass.

Status: Phases 1–3 implemented, Phase 4 (runtime, forward runs), Phase 5 (planner, initialisation) and Phase 6
(comparing the geometries) implemented (8 Dec 2026), Phases 7 (inversions) and 8 (demonstration) implemented (9 Dec
2026); the design was
revised after two reviews.

**Approved, and unchanged by this revision:**
- the fixed population mesh;
- the STG projection;
- unwrapped spherical geometry with periodic sampling of the atmosphere;
- reuse of the existing formal solver through equivalent vertical ray atmospheres.

**What the review changed:**
- **Integration range:** the full mesh first; the log τ500 window becomes a later optimisation (§13).
- **Ray classes:** an on-disc ray that misses the bottom shell is still on-disc, and it is solved (§4.2).
- **Memory:** a streaming, matrix-free design (§6, §7). Nothing is stored per sample, there is no padding, and
  constants are stored per ray.
- **Tests:** the validation tests were corrected, and exact equalities were replaced by convergence tests where
  interpolation or discretisation is involved (§12).
- **Clarified:**
  - the STG centre and exact polar centres (§3);
  - mixed runs (§9);
  - PSF interaction with masked pixels (§8);
  - MPI and thread reproducibility (§7).

**Second review (8 Dec 2026): Phase 1 approved, with these refinements:**
- **Decomposition:** strips are not assumed to be optimal for every geometry. Near disc centre the horizontal part of
  the line of sight vanishes, so the decomposition is chosen from the rays' actual horizontal travel, and halos set a
  floor on the memory per rank (§7).
- **Derivatives:** the chain-rule factors of log-interpolated fields are written out (§6.1).
- **Ray sampling resolution:** validated at max_step = h, h/2 and h/4 rather than assumed (§4.3, §12).
- **PSF:** truncation, normalisation and mask semantics are defined (§8).
- **Box:** dx and dy are set independently. The planner reports memory, the computational dimensions and the number of
  inversion parameters (§10).
- **Inversions:** columns that only provide coverage for the rays get a defined treatment (§10).
- **Validation corrected:** a smaller field of view does not remove the curvature along inclined rays. The comparisons
  between the geometries therefore account for the mesh thickness and the ray length (§12).
- **New tests:** basis handedness, and STG WCS with unequal dx and dy under rotation (§3, §12).

## 1. Overview

```
 setup (once)                                          every state
 ─────────────────────────────────────────────         ──────────────────────────────────────────────────────────────
 FITS WCS / TOML → detector subpixel rays (Tx, Ty)      controls (log τ500 nodes)
 observer (HGS), box centre + rotation, dx, dy         → column HSE / MHS                     (unchanged)
 fixed population mesh                                 → fixed mesh + corona + deep extension  (MeshPopulationModel)
   │                                                   → FFNO populations on the mesh          (unchanged)
   ▼                                                   → mesh atmosphere (every synthesis field)
 per-ray constants only: d̂, b, class, sample count    → redistributed to LOS-aligned strips (per view)
 LOS-aligned strip decomposition, masks, memory model  → per ray, streamed: recompute samples → sample the mesh
                                                         → existing formal solver → spectral response
                                                       → PSF + subpixel average → detector → residuals
```

Derivatives follow the same streamed path. The JVP samples the tangents; the VJP scatters the cotangents into the
mesh in a fixed order. Nothing per sample is stored between calls.

![Figure 1: observer, Sun and box. Rays are straight lines from the observer, one per detector subpixel. Rays reaching the bottom shell end there (I = S); on-disc rays that miss it (grazing) are solved over the whole chord; off-limb rays are masked. Not to scale.](figures/fig1_observer_sun_box.png)

## 2. Coordinate frames

The frames follow SunPy (checked in SunPy 7.0.2, `sunpy/coordinates/_transformations.py`).

| Frame | Definition | Used for |
| --- | --- | --- |
| HGS (heliographic Stonyhurst) | Sun centre. +Z is the north pole. +X is the projection of the Sun–Earth line onto the equator. (lon, lat, r) | The observer, the box centre, positions on the Sun |
| HCC (heliocentric Cartesian) | Sun centre. +Z points to the observer, +Y is projected north, +X is west. | Ray tracing |
| HPC (helioprojective) | The observer. Tx is west +, Ty north +. Tx = atan2(x, D − z), Ty = asin(y/d) | Detector pixels |
| Local box frame | x̂, ŷ are the box axes (`rotation_deg` from local west), r̂ is radial | vx, vy, vz and Bx, By, Bz |

- **HGS → HCC:** HCC = (R_z(−L_obs) R_y(B_obs) A)ᵀ · HGS, with SunPy's axis permutation A.
- **HCC → HPC:** shift the origin to the observer and take the angles above.
- **R:** 695 700 km (SunPy's `rsun`), configurable.
- **No ephemeris in Julia.** The observer comes from the FITS header (`HGLN_OBS`, `HGLT_OBS`, `DSUN_OBS`) or from the
  TOML. `tools/observer.py` (SunPy) converts other header frames.
- **Constant along a ray:** a ray's HPC coordinates (Tx, Ty) and its direction n̂ (in HCC) are the same for every
  sample. They are stored once per ray, or recomputed from the pixel index, never per sample.

![Figure 5: the coordinate frames and the transformations between them.](figures/fig5_coordinate_frames.png)

## 3. Placing the box: stereographic projection (STG)

**The local frame at the box centre.** The centre is given as HGS (lon_c, lat_c), or as HPC (Tx, Ty), which is mapped
onto r = R by SunPy's near root. With ĉ = (cos lat_c cos lon_c, cos lat_c sin lon_c, sin lat_c) and
ϱ = `rotation_deg`:

    ê_w = (−sin lon_c, cos lon_c, 0)              local west (increasing longitude), from lon_c
    ê_n = ĉ × ê_w                                  local north
    x̂_c =  cos ϱ ê_w + sin ϱ ê_n,   ŷ_c = −sin ϱ ê_w + cos ϱ ê_n

**Exact polar centres.** This ê_w equals ẑ_⊙ × ĉ / |ẑ_⊙ × ĉ| wherever that is defined. It stays defined at
lat_c = ±90°, where "west" is taken along the meridian lon_c. A polar box therefore needs its centre in HGS, with
lon_c fixing the orientation. An HPC-given centre that maps to within 10⁻⁹ rad of a pole is refused, because its
longitude, and with it the box orientation, would be arbitrary. The refusal names the HGS form.

**Forward map, with no singularity at the centre.** With t² = (x² + y²)/(4R²):

    r̂(x, y) = [ (1 − t²) ĉ + (x x̂_c + y ŷ_c)/R ] / (1 + t²),     P = (R + z) r̂

This is the stereographic map rewritten so that it never divides by √(x² + y²). At the centre it gives r̂ = ĉ, with
continuous derivatives.

**Inverse map.** It is singular only at the antipode, which is never visible together with the box:

    x = 2R (r̂·x̂_c)/(1 + r̂·ĉ),   y = 2R (r̂·ŷ_c)/(1 + r̂·ĉ),   z = |P| − R

**Local basis and spacing.**
- ∂r̂/∂x and ∂r̂/∂y are evaluated analytically from the forward map, again with no division by ρ.
- They are orthogonal, and |∂r̂/∂x| = |∂r̂/∂y| = 1/(R(1 + t²)). So dx_phys = dx (1 + z/R)/(1 + t²), and the same for dy.
- The distortion is 1 − 1/(1 + t²). It is evaluated over the full extent of every ray, unwrapped, with a warning
  above 1% and a strong warning above 5%.
- **Handedness:** (x̂, ŷ, r̂) is right-handed, x̂ × ŷ = r̂, for every rotation and at the poles. vz is positive
  outward. At disc centre, with μ = 1, v_los equals the Cartesian code's vz with the same sign.
- **Standards check:** FITS WCS `HGLN-STG / HGLT-STG` with `CRVAL` = (lon_c, lat_c), compared with `astropy.wcs`.
  - The pixel-to-plane map is a CD matrix, CD = (180/π)/R · Rot(ϱ) · diag(dx, dy) in degrees: the cells are scaled
    first, then rotated.
  - The alternative form, `CDELT` = (dx, dy)/R with a PC matrix of ϱ, scales after rotating. With dx ≠ dy and ϱ ≠ 0
    it would shear the cells, so it is not used. Headers that carry it are read as FITS defines them, and the
    agreement check compares the resulting maps, not the keywords.

**Periodicity.**
- Only the lookup of atmospheric values wraps: (x mod Lx, y mod Ly).
- Positions, r̂, x̂, ŷ, μ and path lengths always use the unwrapped (x, y) and the true P.

![Figure 3: the stereographic projection about the box centre, and box cells drawn at their physical size (box exaggerated to ±0.8 R), with the 1% and 5% warning levels.](figures/fig3_stereographic_box.png)

![Figure 4: periodic boundary. The atmosphere is looked up at the wrapped position; the geometry uses the true, unwrapped position.](figures/fig4_periodic_boundary.png)

## 4. Rays

### 4.1 Launching and crossings

**Launching.** One ray per detector subpixel, at its HPC (Tx, Ty), from the full FITS TAN WCS. In HCC:
O = (0, 0, D) and d̂ = (cos Ty sin Tx, sin Ty, −cos Ty cos Tx).

**Closest approach.** Written about the closest approach, so that no precision is lost when D ≫ R:
P_ca = O − (O·d̂) d̂ and b = |P_ca|. A point on the ray is P(s) = P_ca − s d̂, where s is the distance toward the
observer from the closest approach. Shell r is crossed at s = ±√(r² − b²).

**Relations exact to round-off,** used by the tests:
- n̂ = −d̂ along the whole ray;
- μ(s) = n̂·r̂ = s/|P(s)| (negative on the far half of a chord);
- the path lengths are Δs.

![Figure 2: inside the box. Concentric shells and radial columns that spread with height; samples where the ray crosses each shell; μ = cos θ changes along the ray because r̂ turns. Curvature exaggerated.](figures/fig2_inside_box.png)

### 4.2 Ray classes

r_b, R and r_t are the bottom shell, the photosphere and the top shell.

| Class | Condition | Path | Boundary |
| --- | --- | --- | --- |
| `miss` | b ≥ r_t | none | masked |
| `deep` (on-disc) | b < r_b | s from √(r_t² − b²) down to √(r_b² − b²) | I = S at the bottom-shell crossing, as for columns |
| `grazing` (on-disc) | r_b ≤ b < R | the whole chord: s from +√(r_t² − b²) through the tangent point (s = 0) to −√(r_t² − b²) | I = 0 incident at the far exit (exact) |
| `off_limb` | R ≤ b < r_t | none (out of scope) | masked |

- **Grazing rays are on-disc.** They reach the photosphere, but the mesh's bottom shell lies below their tangent
  point. With r_b = R − 1 Mm, they fill an annulus about 1.4″ wide just inside the limb.
- **Why the whole chord with I = 0 is right.** Their near half crosses so much photospheric gas that the far half
  hardly contributes. Integrating it anyway costs little and is exact, whereas a boundary at the tangent point would
  be an approximation.
- **One small solver change:** the formal solver gains an explicit incident intensity, either `:source` (today's
  I = S at the far point, the default) or a given value (0). A constant incident intensity has no derivative, so its
  JVP and VJP terms vanish.

### 4.3 Samples, without padding

- **Which samples.** A ray's samples are its crossings of every mesh shell, plus the tangent point for grazing rays,
  plus subdivisions so that the horizontal displacement between consecutive samples (the great-circle distance at
  z = 0) does not exceed `max_step_m`.
  - A ray lies in a plane through Sun centre, where the polar angle of P(s) is ψ = atan(s, b). The subdivisions are
    uniform in ψ (s = b tan ψ), so each step is exactly R Δψ.
  - The default, h = min(dx, dy), is a starting value, not an assumption that one sample per cell is enough. Between
    samples the solver treats the atmosphere as linear along the ray, while the bilinear interpolant has kinks at cell
    faces.
  - The gates of §12 run h, h/2 and h/4 and report the spectral change. The default is lowered if the change at h
    exceeds the gate.
- **Strictly ordered.** Coincident crossings are merged: crossings closer than 10⁻⁶ m, or a tangent point at a shell.
  Consecutive samples therefore always have Δs > 0.
- **Recomputed, not stored.** All of this is a pure function of the ray constants (d̂, b, class) and the fixed mesh.
  The forward, JVP and VJP call the same function, so they see bit-identical geometry.
- **No padding.** Each ray is solved on views of length n_ray into per-thread workspaces sized for the longest ray.
  The zero-length-step question therefore never arises. The solver's weights at Δτ = 0 are (1, 0, 0): the intensity
  passes through unchanged and the derivatives through the step vanish. A unit test asserts this in case a future
  change introduces such steps.

## 5. The mesh atmosphere

Today `MeshPopulationModel` builds the fixed mesh only as FFNO input: T, v, log ne and log ρ, with the corona and the
deep extension. It then interpolates the populations back to the native columns, where the synthesis runs.
Spherical rays sample the mesh itself.

- **New** (`SphericalMesh.jl`, `spherical_mesh_atmosphere`): every synthesis field on one height grid shared by all
  columns.
  - **HSE columns** (log τ500, or columns with their own heights) use the fixed population mesh.
    - T, v, nₑ and ρ are the FFNO features, with the corona and the deep extension as today.
    - vturb and B are interpolated like the velocities, linear or cubic, and held above and below a column.
    - P = P_EOS(T, ρ) from the same HSEMHS table everywhere. Both extensions already use this rule, and inside the
      columns HSE ties P and ρ by the same table, so it agrees to the Newton tolerance. Its derivatives are
      ∂ln P/∂ln T = −ρ_T/ρ_P and ∂ln P/∂ln ρ = 1/ρ_P, from the table's own derivatives.
  - **A native height grid shared by every column** (for example MULTI3D or IRIS files) is used as it is. Nothing is
    extended, so given hydrogen fields (`h_neutral`, `h_proton`) are simply interpolated in their log.
  - **Refused:** given hydrogen on columns with their own heights. The mesh extends each column above and below, and
    there is no rule for given hydrogen there. The given backend allows this combination (any axis, or
    `column_z_dataset`), so the refusal is a real guard. The message names the alternatives.
- **The populations stay on the mesh** for spherical views. The normal view keeps its back-interpolation.
- **JVP and VJP** (`spherical_mesh_jvp`, `spherical_mesh_vjp`): column tangents of the FFNO features, the heights,
  vturb and B map to the tangents of every mesh field. The populations go through the FFNO's own JVP and VJP on the
  mesh. The Cartesian maps in `PopulationMesh.jl` and `MeshTangents.jl` are untouched.
- **A fixed mesh is required.** An adaptive mesh is rejected in spherical mode, because it changes per state and
  breaks the gradient.

## 6. Sampling, projections and the formal solution (streamed, matrix-free)

For each ray, in a fixed order within its work unit (§7):

1. **Generate** the samples (§4.3) and, per sample, the wrapped box position, the vertical bracket and the eight
   interpolation weights (four columns × two levels). A sample at a shell crossing has vertical weight 1.
2. **Sample the mesh** into the thread's ray workspace:
   - velocities and populations linearly;
   - positive fields linearly in their log (log-mesh copies are made once per state).
3. **Project:** v_los = n_x vx + n_y vy + n_z vz goes into the workspace's `vz`, and B_los = n·B into the outputs.
   (n_x, n_y, n_z) are n̂ in the sample's local basis.
4. **Solve:** call the existing synthesis kernel on the ray as an equivalent vertical column (z = path coordinate,
   μ = 1). Use `deep` → I = S at the far point, or `grazing` → I = 0 incident.
5. **Apply the spectral response** of every dataset that sees the ray, and keep only the measured samples. That is
   about 30 per ray for CRISP or CHROMIS, instead of several hundred intrinsic wavelengths.

**JVP:** the same steps, with the tangents. Step 2 applies the same weights to the mesh tangents.

**VJP:** the steps run in reverse for each ray. The ray's cotangents are scattered into the mesh cotangent with the
same weights, in the fixed order of §7. There is no stored sparse matrix and no transpose copy.

### 6.1 Chain-rule factors

**The weights are constant.** The geometry and the mesh are fixed for the run, so the interpolation weights w_k (the
eight per sample) and the projection components (n_x, n_y, n_z) do not depend on the state. They contribute no
derivative terms.

| Field at a sample | Forward | JVP | VJP (added to the mesh cotangent) |
| --- | --- | --- | --- |
| Linear (vx, vy, vz, vturb, B) | f = Σ w_k f_k | δf = Σ w_k δf_k | f̄_k += w_k f̄ |
| Positive, interpolated in its log (T, ρ, pgas, ne, populations, hydrogen) | f = exp(Σ w_k log f_k) | δf = f Σ w_k δf_k / f_k | f̄_k += w_k f f̄ / f_k |
| Already stored as a log on the mesh (for example log ne) | ℓ = Σ w_k ℓ_k, f = e^ℓ | δℓ = Σ w_k δℓ_k | ℓ̄_k += w_k ℓ̄, with ℓ̄ = f f̄ |
| Line-of-sight velocity | v_los = n_x vx + n_y vy + n_z vz | δv_los = Σ n_i δv_i | v̄_i += n_i v̄_los |

- **The second row.** The factor f/f_k uses the interpolated value at the sample and the mesh value at the node. Both
  come from the forward pass. The VJP recomputes f from the same log-mesh copy, so nothing per sample is stored.
- **One rule per field.** Each field has exactly one of these forms. It is the same form the mesh model already uses
  for it, so the chain into `MeshTangents.jl` adds no second log or exp. The JVP and VJP dot-product gate of Phase 2
  covers every row of the table.
- **Positivity.** f_k > 0 is required on the mesh, as for today's log-mesh fields. vturb can be zero, so it is
  linear. Populations are log-interpolated, as in today's mesh-to-column back-map.

## 7. Memory, parallel decomposition and reproducibility

**Why per-sample storage is out.** A full-resolution CRISP2 or CHROMIS map, for example a 2048 × 2048 detector with
2 × 2 subpixels, has about 17 million rays. With about 400 mesh levels that is about 7 × 10⁹ samples. Storing the
geometry per sample (both frames, the weights, n̂) costs about 200 B per sample, which is 1.4 TB. Storing ray
atmospheres would add about 2 TB, and a CSR plus CSC operator would double the weights. None of that is kept.

**What is kept:**

| Item | Size | Example |
| --- | --- | --- |
| Per-ray constants (d̂, b, class, n_samples, dataset links) | about 48 B per ray | 0.8 GB for 17 M rays, divided over the ranks |
| Per-ray measured spectra and their cotangents (after the spectral response) | n_measured × 8 B × 2 | 8 GB for 17 M rays and 30 samples, divided over the ranks |
| Per-thread workspaces (one ray: fields, opacities, spectra) | about n_ray × (n_fields + n_λ) × 8 B | ≈ 10–20 MB per thread |
| The mesh atmosphere, its log copies and its cotangent, with a halo | n_x n_y n_z × n_fields × 8 B × 3 / n_ranks + halo | the term that dominates; the same order as the existing Cartesian inversion |

The setup logs this model and refuses above `max_ray_memory_gib`, naming the settings that reduce it.

**Choosing the decomposition.** Slanted rays travel far horizontally: (z_top − z_bot)·tan θ, which is about 48 Mm at
μ = 0.3 over a 15 Mm mesh. With square tiles the halo would then approach the whole box. Strips parallel to the
horizontal projection of n̂ avoid that. But strips are not always the best choice: near disc centre the horizontal
part of n̂ vanishes, so the strip direction is undefined and tiles are better. The setup therefore chooses from the
actual rays:
- It traces every ray once, at setup, and records each ray's horizontal footprint: the set of (x, y) cells its
  samples touch, including the bilinear stencil.
- It evaluates two candidates with the memory model below:
  - **Tiles:** square tiles, each with a halo of the largest footprint radius.
  - **Strips:** strips along the mean horizontal direction of the rays, weighted by footprint length, with the
    lateral halo measured from the rays (the stencil, the azimuth spread across the field of view, and the
    curvature).
  The candidate with more work units is used: a unit runs on one thread, so a candidate of one unit serialises the
  view. That happens to tiles when the rays' reach exceeds half the box (en024048 at μ = 0.5: rays travel about 255 of
  its 252 columns through 14 Mm, and tiles gave one unit). Between equal counts, the one whose units hold fewer bytes
  together is used. The choice and both estimates are logged.
- At or near disc centre, with footprints under a few cells, tiles win automatically. A direction is never derived
  from a vanishing vector.

**In either case:**
- Rays belong to the work unit (tile or strip) that contains their entry point.
- Once per state, the mesh atmosphere is redistributed into the view's work units.
  - On a native height grid this is one all-to-all exchange from the equilibrium tiles: each rank packs its own
    columns, as rays read them (logs, heights ascending), for every rank whose units read them, on all threads, and
    all messages go at once. No global mesh is built unless the per-sample outputs ask for it.
  - On the population mesh the populations are the root's (the FFNO runs there), so the root packs every unit on all
    threads and sends them at once; the cotangents come back the same way.

**Halos set a floor on the memory per rank.** Each rank holds its owned area plus a halo. The owned part falls as
1/n_ranks, but the halo does not: for strips, the halo is a fixed lateral width times the strip length. The memory per
rank therefore approaches a floor, and the redistribution volume grows with the total halo area.
- The memory model reports owned and halo memory separately, and the halo fraction, for the requested rank count.
- It warns when the halo exceeds the owned area, because more ranks then help little.
- The ceiling `max_ray_memory_gib` is checked per rank, including the halo.

**Fixed, deterministic order.** The decomposition is fixed by the geometry and does not depend on the number of
ranks or threads.
- **Every core works, whatever the units.** Each unit's rays are split into a fixed number of contiguous pieces (16,
  or fewer when the unit has fewer rays). Ranks own contiguous groups of pieces, balanced by their samples, so ranks
  share a unit when there are fewer units than ranks (en024048 at μ = 0.5: 32 strips, 512 pieces, 48 ranks).
- A rank holds its own copy of the mesh columns of every unit it has pieces of; the root sends a unit's columns to
  each of them.
- The synthesis and the JVP split each piece's rays into items of a few rays, and every thread of the rank pulls the
  next item. Each ray's spectrum is its own, so the split changes nothing.
- The pullback: each piece adds its rays, in index order, into its own cotangent, and threads pull pieces. A unit's
  pieces are then summed in piece order along the ranks holding them: the first starts from zero and adds its pieces,
  passes the sum to the next, and the last sends it to the root. The root folds the units' sums into the mesh cotangent
  in unit order. The pieces depend only on the unit, so every sum has the same order on any number of ranks and
  threads; the traffic is about one unit's cotangent per unit and per rank that shares it. The memory model counts
  each piece's cotangent. (Threads writing in colours into one shared buffer per rank would group each cell's sum
  differently for different rank counts, so it would not be bit-identical across ranks.)
- Work units are at least twice the rays' reach wide (`work_unit_cells` sets their least width).
- The choice between tiles and strips uses the number of units and the bytes of all units together, neither of which
  depends on the number of ranks; the peak per rank for the requested ranks is logged and checked against `max_ray_memory_gib`.
- Every floating-point sum therefore has the same order for any number of ranks and threads. Gate: spherical-view
  spectra, JVP and VJP are bit-identical for 1, 2 and 3 ranks and for 1 and 8 threads. The whole inversion stays
  within the existing 1e-10 tolerance across rank counts.

## 8. Detectors, PSF and masks

- **Rays per subpixel.** Each detector subpixel has its own ray, so there is no resampling between grids. The
  spatial operator is the PSF on the subpixel grid followed by the subpixel average.

**PSF truncation and normalisation.** These are the same as for today's camera datasets (`camera_psf`,
`CameraDatasets.jl`), so that the two geometries use one PSF:
- **Truncation:** Gaussian kernels at 4σ of the larger FWHM; Airy kernels at `airy_radius_lambdad` (default 4 λ/D);
  file kernels at their stored size.
- **Normalisation:** the truncated kernel is normalised to unit sum on the subpixel grid. The weight lost outside the
  truncation radius is reported at setup.
- **The detector edge:** the existing edge normalisation (dividing by the kernel weight inside the grid) applies only
  at the detector's own edges, as today.
- **Masked rays are not renormalised away.** Dividing by the valid weight would bias pixels next to the limb toward
  their valid neighbours.
- **The PSF is given in angle** (`fwhm_arcsec`, `fwhm_x_arcsec`, `fwhm_y_arcsec`; Airy from `aperture_m` and
  `wavelength_m`; or a kernel file). Angles are converted to metres at the observer distance D and passed to
  `camera_psf`, so for the same configuration the kernel is the Cartesian path's own, bit for bit.

**Mask semantics.**
- **Invalid rays:** the classes `miss` and `off_limb`, and rays that wrapped unless `include_periodic_fill = true`.
  Invalid rays are not solved.
- **Validity of a detector pixel:** the weight of valid rays, under the truncated PSF and the subpixel average,
  divided by the total weight. A pixel is valid only when its validity is 1 to within 10⁻¹², that is, when every ray
  inside its truncated PSF support is valid.
- **Masked pixels:** they get zero weight in the objective and are written as NaN in forward outputs, together with a
  validity map.
- **The PSF widens the masked border** by the truncation radius, near the limb and around wrapped regions. The setup
  reports how many pixels this masks.
- **No derivative terms.** Masks are fixed per run because the geometry is fixed. Masked pixels have zero residual
  weight, so no cotangent reaches an invalid ray.

## 9. Configuration and mixed runs

```toml
geometry = "spherical"                 # default for listed views; "cartesian" (default) keeps today's code

[spherical]
rsun_m = 6.957e8
max_step_m = 48000.0                   # default min(dx, dy)
max_ray_memory_gib = 64.0
work_unit_cells = 32                   # tile side / strip width of a work unit, in cells (§7)

[spherical.box]                        # optional when the atmosphere file records the box; must agree with it
center_hgs_deg = [12.0, -20.0]         # or center_hpc_arcsec = [Tx, Ty] with center_view (not at a pole)
rotation_deg = 0.0                     # box +x from local west toward local north
nx = 240                               # optional: the atmosphere's columns (the planner writes them)
ny = 180

[[views]]
name = "sst"
geometry = "spherical"
observer_hgs = {lon_deg = 0.0, lat_deg = -1.2, distance_au = 0.9853}   # or distance_m; optional when the FITS header has it

[[datasets]]
name = "sst_halpha"
view = "sst"
include_periodic_fill = false          # default: rays that wrap through the periodic box are masked
spatial = {wcs_fits = "inputs/sst_halpha_wcs.fits", integration_subpixels = 2, psf = "airy",
           aperture_m = 0.97, wavelength_m = 6.563e-7}

[outputs]
spherical_samples = false              # every ray sample's geometry and atmosphere (§10)
max_sample_output_gib = 1.0
```

**Keys.** Unknown keys are refused in `[spherical]`, `[spherical.box]`, spherical `[[views]]` (`name`, `geometry`,
`observer_hgs`: μ and azimuth follow from the observer and the box) and in a spherical dataset's `spatial`:
- the pointing: `wcs_fits` with `wcs_hdu` (default 1), or a `wcs` table of FITS keys (it fills keys the header lacks);
- the detector shape: `nx`, `ny`, the FITS image (`NAXIS1`, `NAXIS2`) or the observation; every source given must
  agree;
- `integration_subpixels`, and the PSF in angle (§8): `psf`, `fwhm_arcsec`, `fwhm_x_arcsec`, `fwhm_y_arcsec`,
  `psf_angle_deg`, `aperture_m`, `wavelength_m`, `airy_radius_lambdad`, `psf_file`, `storage_order`.

**Inversions** (Phase 7). The objective's JVP and VJP route through the spherical views:
- **JVP:** every rank carries its columns' tangent onto the mesh, as the forward builds the mesh: the FFNO features with
  the heights' tangent, vturb held, and δ ln P = ∂ln P/∂ln T δ ln T + ∂ln P/∂ln ρ δ ln ρ from the EOS. The root gathers
  them, the rays carry them (§6.1), and the detector images follow.
- **The populations.** The mesh populations' tangent is the one the population JVP of the same direction computed on
  the mesh (`MeshPopulationModel` keeps it for the spherical views). Their cotangent is handed to the population model,
  which adds it to its own before the FFNO's VJP. So the FFNO's JVP and VJP run once per product for every view, as
  in a Cartesian run.
- **VJP:** the rays' cotangents are folded on the root (§7), the populations' share goes to the population model, and
  the fields' share is distributed and carried down every rank's columns.
- Spherical inversions need the population mesh, as every inversion does. A native height grid's mesh atmosphere has no
  derivatives.

**Mixed runs.** Geometry is set per view. The top-level `geometry` is the default, and `[[views]] geometry =
"spherical" | "inclined"` overrides it.
- A spherical view samples the mesh atmosphere.
- A Cartesian inclined view samples the native columns through today's route. Its μ and azimuth are given explicitly
  and are not derived from the box's place on the Sun.
- The normal view is always the native vertical columns.
- In an inversion, the cotangents of both kinds reach the same equilibrium:
  - Cartesian views: through the native columns;
  - spherical views: through the mesh atmosphere's VJP and then the mesh model's VJP.
- The checkpoint signature includes every view's geometry.
- Spherical views need a fixed mesh and the box. Cartesian views need neither.
  - **The box** is recorded in the HDF5 initial atmosphere (group `spherical_box`, written by `tools/map_to_box.jl`
    and by every spherical run's atmosphere output). A file without it is refused for spherical views.
  - `[spherical.box]` may repeat it and must agree: centre and axes to 1e-9 (unit vectors, about 0.7 m on the Sun), R,
    dx and dy to 1e-9 relative, nx and ny exactly. The file's box must have the run's grid.
  - A snapshot directory (IRIS, MULTI3D: a simulation with no place on the Sun) is placed by `[spherical.box]` alone.

**FITS.** FITSIO.jl (a new dependency) reads headers only. The header is used first, and the TOML must agree with it
where both give a value. The tolerances are:
- `CRVAL`: 1e-3″;
- `CRPIX`: 1e-6 pixel;
- `CDELT` and D: 1e-9 relative;
- angles: 1e-6°.

A header with only Carrington observer keys is refused, with a pointer to `tools/observer.py`. That tool (SunPy) writes
`HGLN_OBS`, `HGLT_OBS` and `DSUN_OBS` at `DATE-OBS`, from the header's Carrington observer or from a given place (the
Earth's centre, SST, or longitude, latitude and height); it prints them, or writes them with `--write`. Its Carrington
to HGS round trip agrees to 6e-14°.

## 10. Box planning, initial atmospheres and outputs

**Box planner** (`tools/plan_spherical_box.jl`).
- It traces every detector ray with the same geometry functions and proposes the smallest box (in the chosen
  orientation) that holds every sample, plus the PSF support and a margin.
- **dx and dy are independent**, as `[grid] dx_m` and `dy_m` are today.
  - The planner proposes each one separately, from the finest pixel footprint along that box axis.
  - Either can be overridden. Near the limb the footprint is much longer across the radial direction than along it,
    so unequal spacings are often the economical choice.
- **It reports:**
  - the footprints, the ray classes, the wrapped rays, the masked pixels and the distortion;
  - the computational dimensions: n_x × n_y × n_z, the number of rays, the samples per ray (mean and maximum) and the
    total samples per state;
  - the memory model of §7 for the requested ranks: owned and halo memory, and the chosen decomposition;
  - the inversion size: the controls (columns × nodes × variables), the residuals (valid pixels × measured samples),
    and the size of the LM vectors.
- It writes the `[spherical.box]` TOML and the `[grid]` spacings.
- **As implemented** (`src/SphericalPlanning.jl`):
  - The footprint of a pixel along x is |a_x| + |b_x|, where a and b are the box displacements between the
    photosphere points of the middles of the pixel's opposite sides; dx is the minimum over every pixel, and dy
    likewise.
  - Without a given rotation the box is aligned with the detector's x axis at its centre, so that this extent is the
    pixel's own footprint. Without a given centre, the centre moves to the middle of the samples' extent until it stays
    there (to 1e-6 of a cell).
  - nx = ⌊2 max|x| / dx⌋ + 2 + 2 × margin: every sample's bilinear stencil strictly inside the box (a sample on the last
    cell centre would read one column beyond it). The default margin is 2 cells.
  - The report and the counts are computed with the run's own functions: `trace_rays`, `decompose_rays`, and the masks
    of `SphericalDetectorImage`.
  - Options: the view, margin, dx and dy, ranks, threads, the population levels (0: not counted in the memory), and the
    thresholds of weak coverage.

**Columns that only provide coverage.** Slanted rays cross columns whose own emergent radiation is not observed, for
example in the upper layers of the box margins on the side facing the observer. The planner computes a coverage map:
for each column and height, the number of valid-pixel ray samples that touch it.
- **Columns touched by no valid sample** are not controls. They keep the initial atmosphere and are reported.
- **Weakly constrained columns** are seen only through high layers, or by few rays. They are controls, held by the
  existing horizontal regularisation (`[regularization] horizontal`, order 1 or 2). It ties them to their
  well-observed neighbours.
  - The planner reports the weakly constrained fraction.
  - It warns when the configured horizontal weights are zero while that fraction is above 5%.
- **As implemented:**
  - A sample touches a mesh node when its interpolation weight there is nonzero.
  - The rays counted are those of valid pixels: solved, and inside the truncated PSF support of an unmasked pixel.
  - A column is weakly constrained when fewer rays than one pixel's (integration²) touch it, or when it is touched
    only above z = 0. Both thresholds are options.
  - A control node on a coarser control grid is a control when a covered column lies within one control spacing of it
    (its hat function).
  - The planner's control count leaves out the untouched nodes.
  - The inversion holds them at their start (`hold_uncovered_controls`). The layout marks them, and their tangent and
    gradient are zero, so neither LM nor L-BFGS moves them, even with horizontal regularisation. This applies when every
    dataset is spherical: a Cartesian camera sees every column, so a run with one holds nothing. The run logs how many
    controls are held.
- **No new kind of regularisation.** Phase 7 measures, on the synthetic recovery, whether the margins are recovered or
  only regularised, and reports both.

**Initial atmospheres** (`tools/map_to_box.jl`).
- **The box in the file:** the atmosphere file records its box (centre, rotation, R, dx, dy) and the STG WCS header.
  Files without it are accepted in Cartesian mode only.
- **Sources:** a 1-D prior replicated over the box, or observer-frame maps carried into the box through the same
  geometry.
  - Each column takes the value seen where its radial line crosses a reference height (configured, or the τ = 1
    height of a 1.5-D model), interpolated bilinearly in (Tx, Ty).
  - The tool records the reference height used and states that this is an approximation for slanted rays.
  - Velocities follow `velocity_projection = "los"` (the default) or `"radial"`.
- Nothing from the truth is used.
- **As implemented:**
  - The tool takes the box from the run configuration ([spherical.box] with its centre, rotation, nx and ny, and [grid]
    dx_m and dy_m, as the planner writes them). It writes the datasets named in [atmosphere.datasets], in their storage
    order, with x_m and y_m at the cell centres.
  - `--prior`: one column of every field, the same in every column.
  - `--maps`: observer-frame columns (z, y, x) on detector pixels, such as a 1.5-D inversion's atmosphere. Their
    pointing is a FITS header; by default it is that of the view's first dataset.
    - Columns whose crossing lies outside the maps take the nearest edge value, and they are counted in the file.
    - The maps' vz is the line-of-sight velocity, in the run's vz_positive sign; their vx and vy are not used.
    - `radial` is refused where μ < 0.1.
    - A magnetic field and given hydrogen populations are not carried.
  - The reference height is a fixed option (default 0 m). Taking the τ = 1 height of the 1.5-D model is left for later.

**Outputs.**
- **Per ray, always:** Tx, Ty, the class, μ at entry, μ at the deepest point, `wrapped`, and HGS at entry and at the
  deepest point.
- **Per sample, on request:** `[outputs] spherical_samples = true` writes the geometry and the sampled atmosphere of
  every sample. Because of their size this is refused above `max_sample_output_gib` (default 1 GiB), which limits it
  to small debugging fields of view.
- **Datasets** keep their detector images, validity and masks.
- **Implemented:**
  - The per-ray outputs and the datasets (Phase 4): intensity with masked pixels NaN, Tx and Ty of the pixel centres,
    validity and mask.
  - The per-sample outputs (Phase 5), in `datasets/<name>/samples`, for every sample of the solved rays:
    - the geometry: s, the unwrapped box x and y, z and μ;
    - the sampled atmosphere of the written state: T, v_los positive toward the observer, vturb, P, ρ and nₑ;
    - `ray_start` and `ray_count` per ray.

    The size limit is checked at setup.
  - The atmosphere output records the box, so it can start the next run.

## 11. Code changes

| File | Change |
| --- | --- |
| `src/SolarGeometry.jl` (new) | Frames; STG (forward, inverse, basis, distortion); observer; FITS TAN WCS; ray constants and classes; sample generator |
| `src/SphericalRays.jl` (new) | Streamed per-ray sampling and projections with their JVP and VJP (Phase 2); re-indexing to a work unit's columns (Phase 4); the planar reference rays on the same weights (Phase 6) |
| `src/SphericalViews.jl` (new) | Detectors and subpixel rays, the ray table, work units (tiles or strips), the memory model, the engine with its streamed forward, JVP and VJP, detector images with PSF and masks (Phase 4) |
| `src/SphericalRuntime.jl` (new) | `[spherical]` configuration, FITS pointing and its agreement with the TOML, the PSF in angle, the mesh atmosphere of each state, the spherical synthesizer and datasets, outputs (Phase 4); the synthesizer's JVP and VJP through the mesh atmosphere (Phase 7) |
| `src/ForwardTangents.jl` | The per-column mixed JVP factored out, with the incident intensity, so a ray reuses it |
| `src/SphericalSynthesis.jl` (new) | A ray as an equivalent one-column vertical atmosphere (z = path s, vz = n̂·v), contributors re-bound to the ray's populations, the solve with the class's incident intensity; masked rays NaN (Phase 3); the planar reference synthesis and `geometry_difference` (Phase 6) |
| `src/Synthesis.jl`, `src/ProductionGradients.jl` | Incident-intensity option of `formal_solve!` and its VJP (`incident = nothing`, the default, is today's I = S); the Dual JVP takes it unchanged |
| `src/SphericalMesh.jl` (new) | The mesh atmosphere with every synthesis field, its tangents and cotangents; populations kept on the mesh (`PopulationMesh.jl` and `MeshTangents.jl` unchanged) |
| `src/Types.jl` | View geometry `:spherical`; `SolarObserver`, `SphericalBox` |
| `src/MultiCameraRuntime.jl` | Top-level and per-view geometry, spherical views and datasets, their planes in the intrinsic cube, outputs, checkpoint signature; the mesh of the written state for the per-sample outputs (Phase 5) |
| `src/SphericalPlanning.jl` (new) | The planner (pixel footprints, the box, the summary and report with the memory model), the coverage of the columns and the control mask, carrying maps and velocities into the box, `map_to_box` (Phase 5); the controls no valid sample reaches held (Phase 7) |
| `src/Execution.jl` | The atmosphere output of a spherical run records its box (Phase 5); the held controls in the run's layout (Phase 7) |
| `src/PopulationMesh.jl` | The mesh-population tangent kept for spherical views, and their population cotangent added before the FFNO's VJP (Phase 7; off by default) |
| `src/Solvers.jl`, `src/ForwardTangents.jl`, `src/Gradients.jl` | Held controls in the layout: zero tangent and gradient (Phase 7; none by default) |
| `src/CameraDatasets.jl` | `AbstractCameraDataset`, so an observation holds both kinds; `SphericalConfig`, `SphericalViewConfig` |
| `src/IO.jl` | Spherical views default to the fixed population mesh and refuse an adaptive one; the box of the initial atmosphere file (Phase 5) |
| `Project.toml` | FITSIO.jl (headers only) |
| `tools/observer.py` (new) | Observer keys from Carrington or a place (SunPy) |
| `tools/plan_spherical_box.jl`, `tools/map_to_box.jl` (new, Phase 5) | The planner and the initial atmosphere in the box, from a run configuration |
| `scripts/spherical_memory_check.jl` (new) | The memory gate: the model against measured buffers on a CRISP-sized field |
| `test/solar_geometry.jl`, `test/spherical_sampling.jl`, `test/spherical_mesh_atmosphere.jl`, `test/spherical_synthesis.jl`, `test/spherical_views.jl`, `test/spherical_view_fixtures.jl`, `test/spherical_planning.jl`, `test/spherical_geometry_comparison.jl`, `test/spherical_comparison_fixtures.jl`, `test/spherical_inversion.jl`, `test/spherical_inversion_fixtures.jl`, `test/population_mesh_fixtures.jl`, `test/mpi_spherical_worker.jl`, `test/mpi_spherical_compare.jl`, `test/mpi_spherical_inversion_worker.jl`, `test/mpi_spherical_inversion_compare.jl` (new) | Gates below; the MPI pairs run in `run_regression.sh` on 1, 2 and 3 ranks with 1, 2 and 8 threads |
| `test/scripts/make_geometry_fixtures.py`, `test/data/*.h5` (new) | SunPy and `astropy.wcs` fixtures |
| `test/scripts/geometry_difference_table.jl` (new, Phase 6) | The table of the spherical-planar difference against L, H and μ |
| `configs/example_spherical_views.toml` (new, Phase 8), `README.md` | A spherical view at μ = 0.5 beside its Cartesian view; the README's spherical-view sections |
| `test/scripts/profile_allocations.jl` (new, Phase 8) | Allocations and GC of every stage, and the lines that allocate most |
| `src/DistributedForward.jl`, `src/MatrixFreeLM.jl`, `src/LevenbergMarquardt.jl`, `src/AnalyticJacobian.jl` | Allocations and GC seconds per forward stage and per LM iteration in the run log; the dense LM's regularization rows reuse their buffers (Phase 8) |

## 12. Validation gates

**What the tolerances mean.**
- **Exact or round-off tolerances** (1e-12 relative, or bit-identical) apply only where no interpolation or
  discretisation is involved: coordinate transformations, analytic geometry, operator adjointness, and determinism.
- **Convergence tests** apply wherever interpolation or discretisation is involved. They check the observed order
  under refinement, and an error bound at the production resolution.

**Phase 1: geometry**
- **SunPy fixture:** HGS → HCC → HPC and HPC → photosphere for observers with B0 = ±7.25°, observer longitudes ≠ 0,
  D = 1 AU and 0.3 AU. Agreement to 1e-9″ and 1e-3 m.
  - HPC → photosphere is checked to 1e-5 m against a 256-bit reference. SunPy's near root solves the quadratic in D,
    which cancels for D ≫ R. It carries up to 2 cm of round-off itself (measured), so it is compared at 5 cm.
- **`astropy.wcs` fixtures:**
  - the TAN detector WCS (`PCi_j` and `CROTA2`) to 1e-9″;
  - STG against `HGLN-STG / HGLT-STG` to 1e-9°. This covers centres at disc centre, near the limb, near the poles and
    exactly at a pole (HGS form), rotations, points beyond the box, and the exact centre (x = y = 0).
  - **Unequal dx and dy under rotation:** dx ≠ dy (ratios 1:2 and 3:1) at ϱ = 0°, 30°, 90° and −135°.
    - The CD-matrix header agrees with `astropy.wcs` to 1e-9°.
    - Cell edges stay orthogonal at the centre to round-off.
    - A header in the CDELT + PC form, which shears these cells, is read as FITS defines it. When it disagrees with
      the box, the agreement check reports the mismatch.
- **Round-off identities:**
  - round trips;
  - orthonormal bases;
  - **handedness:** x̂ × ŷ = r̂ for every rotation, near the limb, and at both poles; the HCC and HPC sign conventions
    (west +Tx, north +Ty);
  - **velocity sign:** a pure outward vz gives v_los = vz at disc centre (μ = 1), and v_los = μ vz elsewhere. A pure
    westward vx at rotation 0 moves toward the observer on the east half of the disc and away from it on the west
    half, with the Doppler sign the Cartesian code uses;
  - x̂ west at rotation 0;
  - |∂r̂/∂x| = 1/(R(1 + t²)), checked at the centre and away from it;
  - μ(s) = s/|P|;
  - chords √(r_t² − b²) − √(r_b² − b²) for `deep` rays and 2√(r_t² − b²) for `grazing` rays;
  - the class boundaries at b = r_b, R and r_t;
  - Δs > 0 for every pair of consecutive samples;
  - a ray through a periodic copy has the same geometry as in a box twice as large. This is pure geometry, with no
    interpolation.
- **Planar limit, as a convergence test.** R = 10⁹ … 10¹⁴ m, with the observer at D = 2R (so D − R = R ≫ box), and the
  box, mesh and the observer's angle above the box fixed. Sample positions and μ converge to the planar reference
  geometry at first order, as C (L + ℓ)/R, where ℓ = H tan θ is the horizontal travel of the rays.
  - The test fits the slope (expected 1.0 ± 0.1).
  - It requires the coefficient C to have converged to 1% between the last two R, with C < 10 (measured: C ≈ 3.4 at
    μ ≈ 0.35, with ℓ ≈ 39 Mm).
  - It requires an error below 10⁻⁵ at R = 10¹⁴ m.

**Phase 2: mesh atmosphere and sampling**
- **Fields:** the mesh atmosphere holds every synthesis field.
  - T, v, nₑ, ρ and the populations equal the mesh features and the mesh prediction.
  - P_EOS(T, ρ) reproduces ρ to 10⁻¹⁰ in ln.
  - vturb and B are held above and below the columns.
  - It works with and without B, and on a shared native height grid, with given hydrogen there.
  - The refusals: an adaptive mesh, and given hydrogen on per-column heights.
- **Mesh-atmosphere derivatives**, for linear and cubic interpolation: the JVP matches central differences to 10⁻⁵ of
  every field, and the VJP is its transpose to 10⁻¹⁰.
  - The test heights are moved 3.7 m off the 20 km mesh heights. Where a column point sits exactly on a mesh height,
    linear interpolation has a kink, and a central difference averages the two one-sided slopes.
- **Linear fields are reproduced exactly.** Fields linear in (x, y, z) on the mesh are reproduced to round-off by the
  bilinear and linear interpolation (log-linear for positive fields that are exponential in z).
- **Smooth fields converge at second order.** For smooth analytic fields, the error converges at second order as dx,
  dy and the mesh spacing are halved: the fitted order is 2.0 ± 0.2.
- **Ray sampling resolution:** `max_step_m` = h, h/2 and h/4, with h = min(dx, dy). The test uses a smooth field and
  an en024048 crop, at μ = 1, 0.5 and 0.2.
  - Smooth field, ray integrals ∫ f ds: the change from the h/64 reference is below 10⁻³ relative at h and falls at
    order ≥ 1 through h/2 and h/4. Measured: 4–7 × 10⁻⁵ at h, orders 1.4–1.7, not 2. The bilinear interpolant has
    kinks at the cell faces, and these fall between samples.
  - Reported on en024048: the maximum change of the sampled fields and of the emergent spectra between h and h/4.
  - The default h is kept only if its spectral change is below 10⁻³ of the line depth. Otherwise the default is
    lowered.
- **Derivatives:** JVP/VJP dot products to 1e-12, covering every row of the chain-rule table (§6.1): linear fields,
  log-interpolated fields, stored logs, and v_los. Finite differences from the controls to the ray samples, away from
  interpolation knots.
- **Resources:** no allocations after the first call.

**Phase 3: formal solution on rays**
- **A linear source function, with the incident intensity included.** Take constant χ and S = a + bτ along a ray of
  total optical depth T = χL, where L is the analytic chord.
  - `deep` (incident I = S(T)): I(0) = a + b(1 − e^(−T)).
  - `grazing` (incident 0): I(0) = a(1 − e^(−T)) + b(1 − (1 + T)e^(−T)).
  - The linear short characteristic is exact for linear S, so both hold to 1e-12. Because the chord L enters through
    T, this checks the path lengths too.
  - Both hold on the shell crossings (every Δτ > 0.01, the closed-form weights) and on finely subdivided chords
    (every Δτ < 0.01, the series weights). The solver's weights and their derivatives match 256-bit closed forms to
    10⁻¹³ at every Δτ from 10⁻⁸ to 40. Before this was gated, the series for Δτ < 0.01 stopped at Δτ² and was off by
    up to 7.5 × 10⁻⁵ in the derivative weights; it now carries terms to Δτ⁸, and the closed forms use `expm1`. This
    changes Cartesian emergent intensities by 1–2 × 10⁻⁸ relative (measured on 0.1 and 0.02 dex log τ grids and a
    20 km height mesh), because the thin steps lie high in the atmosphere.
- **The ray pipeline on a uniform atmosphere:** deep rays give I = S, grazing rays S(1 − e^(−κρL)) over the whole chord
  (10⁻¹², on the crossings and subdivided), vz = μ(s)v₀, masked rays NaN.
- **Convergence:** for an exponential atmosphere (μ ≈ 0.5), the emergent intensity converges as box, mesh and step are
  refined together: order 2 without horizontal structure (1.97, 1.99 measured). With it, the bilinear kinks at cell
  faces make one ray's error non-monotone (2.27, 1.57), so the mean order per ray is gated (1.8–2.2), with 1.4 for
  every step. With `max_step_m` at h, h/2 and h/4 on a mesh whose crossings are coarser than h, the change at h is
  below 10⁻³ and the order at least 1 (1.68 measured).
- **Zero-length steps:** the solver's weights at Δτ = 0 are (1, 0, 0), with zero derivative contributions. This is a
  unit test.
- **Incident intensity:** the option leaves today's default bit-identical, and its JVP/VJP dot products and finite
  differences pass.

**Phase 4: runtime**
- **Configuration and FITS:** header and TOML agreement and disagreement, mixed per-view geometries, and an adaptive
  mesh refused.
- **PSF and masks:**
  - The truncated kernel sums to 1 on the subpixel grid. It is the same kernel as the Cartesian camera path for the
    same configuration.
  - A ray masked inside a PSF support masks exactly the pixels whose truncated support contains it.
  - Masked pixels are NaN in outputs and have zero weight in the objective. Valid pixels next to them are not
    renormalised.
- **Decomposition:**
  - Tiles are chosen at disc centre, and no direction is derived from a vanishing horizontal n̂.
  - Strips are chosen at μ = 0.3.
  - Both estimates are logged.
- **Reproducibility:** bit-identical for 1/2/3 ranks and 1/8 threads, with both tiles and strips.
- **Memory:**
  - The logged model, owned and halo parts, is within 10% of the measured peak on a CRISP-sized test field.
  - Measured at 2, 4 and 8 ranks, the halo floor appears as predicted.
- **Default unchanged:** the Cartesian default is bit-identical to main (crop21).
- **The full regression passes.**

Results (8 Dec 2026):
- **Configuration, PSF and masks:** every check passes. The PSF kernels equal the Cartesian ones bit for bit; a masked
  ray masks exactly the pixels whose support holds it; valid pixels are not renormalised.
- **The engine:** its forward equals the plain ray synthesis bit for bit, and the view-level JVP/VJP dot product holds
  to 1e-11. A TOML forward run with normal, inclined and spherical views gives the spherical image of an independent
  ray-by-ray computation, bit for bit.
- **Decomposition:** tiles at disc centre, strips at μ = 0.3. The choice uses the total memory of the units, so it does
  not depend on the rank count.
- **Reproducibility:** spectra, JVP and VJP bit-identical for 1, 2 and 3 ranks and 1, 2 and 8 threads, with tiles and
  with strips.
- **Memory** (1000² detector, about 1 M rays, strips, 32 units): measured buffers over the model 1.0006–1.0019 at 2, 4
  and 8 ranks; 2.76, 1.42 and 0.73 GiB per rank, approaching the floor of the largest unit (0.18 GiB). Root holds
  7 GiB more. At 8 ranks: setup 34 s, forward 8 s, VJP 18 s.
- **Allocation:** about 64–96 B per ray, from dispatch over the contributors, independent of the ray length.
- **Default unchanged:** crop21 (two L-BFGS iterations with the zaug models) against 57fee20 is bit-identical: every
  dataset of `synthesis.h5` (6) and `inverted_atmosphere.h5` (16), and their attributes.

**Phase 5: planner and initialisation**
- The planned box contains every sample and the PSF support, and the resolution rule holds for dx and dy separately.
- A disc-centre plan reproduces today's box.
- The reported dimensions, memory and parameter counts match those of the run that uses the plan.
- **Coverage map:**
  - Columns touched by no valid sample are excluded from the controls.
  - The weakly constrained fraction is reported, with the warning when the horizontal regularisation is zero.
- A map carried into the box and re-imaged with a uniform atmosphere gives back its footprint, at μ = 1 and 0.3, as a
  convergence test in the pixel scale.

Results (8 Dec 2026, `test/spherical_planning.jl`):
- **The planned box holds every sample** of every ray, halo included: none wraps, at μ = 1, μ ≈ 0.3, and with both
  axes inclined. It is the smallest such box: with one column fewer along either axis, a sample reads beyond it.
  - dx and dy equal the minimum footprints along each axis, and the box's own footprints reproduce them to 1e-12.
  - At μ ≈ 0.3, dx/dy = 1/μ to 5%: foreshortened across the limb, not along it.
  - Given dx, dy, centre and rotation are kept, and each margin cell adds a column on both sides.
- **Disc centre.** An N × N detector with no PSF and no margin gives dx = dy equal to the exact footprint of the
  central pixel: to 1e-12 against a 256-bit computation. That is (D − R)p, the plane-parallel value, to 1.7e-8.
  - The box is centred on disc centre and unrotated, to 1e-12.
  - It has N + 1 columns: today's N, plus one for the edge rays' lean (the rays tilt by about X/R from the radial
    columns, which moves them less than half a cell here).
- **The plan matches the run.** A run planned from its own configuration, with its atmosphere written by `map_to_box`,
  has:
  - the planned box, mesh and ray step;
  - the same ray table (classes, samples, wrapped, solved), bit for bit;
  - the same total samples, masked pixels and residuals, and the same decomposition and peak memory per rank.

  The control counts of an inversion are checked against an independent count over the coverage; the run's own
  control layout holds the same nodes (Phase 7).
- **Coverage.** The coverage equals an independent ray-by-ray count over every stencil: samples per node, rays per
  column, and the lowest height. A ray that is not solved masks exactly the pixels whose support holds it, and the
  rays of the other pixels are those counted.
  - The margins hold untouched columns.
  - The control count leaves them out (3 × covered columns + 2, against 3 × all + 2).
  - The warning appears at 18% weakly constrained with no horizontal weights. It does not appear when the
    temperature has a horizontal weight, when nothing is weak, or in a forward run.
- **Maps.** A 6″ wave carried into the box at z = 0 and seen again by the pixel-centre rays converges at second order.
  Measured from 6 to 48 pixels per wavelength:
  - μ = 1: orders 1.53, 1.90 and 1.97, with errors from 0.36 down to 0.0085;
  - μ ≈ 0.3: orders 1.79, 1.70 and 2.03, with errors from 0.35 down to 0.0078.

  The test runs 12 to 96 pixels per wavelength. It gates the last two orders at 1.8–2.2 and the finest error below
  3e-3.

  Velocities: along the line of sight |v| = |v_los| and vz = μ v_los; radially vz = v_los/μ, refused at μ < 0.1.
- **The box in the file** round-trips (centre and rotation to 1e-15 rad, with the STG header). A file without it, a
  missing file, a box that differs from [spherical.box] (1e-6° in latitude, 0.001° in rotation, one column) and a box
  on another grid are refused.
- **Per-sample outputs** equal the rays' own sampling of the state's mesh atmosphere: s, μ, T and v_los of a ray bit
  for bit, and the counts per ray equal the ray table's.
- **The tools** ran from the command line on a 20 × 16 detector at (35°, −10°): a plan of 80 × 44 × 177, then the
  atmosphere from a prior and from 1.5-D maps; `load_config` and the reader take the result.

**Phase 6: comparing the geometries (the user's check)**
- **The comparison is against the planar reference geometry.** Both run on the same mesh, with the same sampler and
  solver, so only the curvature differs.
- **What controls the difference.** Shrinking the field of view does not remove curvature along an inclined ray. A
  ray crosses the mesh of thickness H over a horizontal distance ℓ ≈ H tan θ, whatever the box size L. Over that
  distance r̂ turns by about ℓ/R, so μ changes along the ray, and the shells depart from planes by about ℓ²/(2R).
  - At μ = 0.5 with H = 15 Mm, ℓ ≈ 26 Mm, so μ changes by about 0.03 along the ray, even in a 1 Mm box.
  - The difference is therefore governed by ε = max(L, ℓ, H)/R, not by L/R. It vanishes only when all three are small.
    Near disc centre ℓ → 0, which is why a small box agrees there (R8.1).
- **Small boxes at disc centre:** 1–4 Mm boxes, with the real R and D. The difference converges as the box shrinks.
  The test fits the order and requires an error below 10⁻⁵ at 1 Mm.
- **Inclined views, by the ray length:** at μ = 0.5 and 0.2, the difference against box size L levels off at a floor
  set by ℓ. The floor is measured with mesh tops of 2, 4, 8 and 15 Mm on an exponential atmosphere, so that ℓ scales
  with H. The test checks that the floor converges as O(ℓ/R) as H decreases (fitted order 1.0 ± 0.15), and that it
  does not depend on L once L is below ℓ.
- **The full planar limit:** the Phase 1 test with R → ∞ at fixed L, H and viewing angle sends all three ratios to
  zero together, and the spectra must converge to the planar reference at first order.
- **Growth of the difference:** a table of the difference against box size (1–24 Mm), mesh thickness (2–15 Mm) and
  μ (1 down to 0.1).
- **The normal view separately:** the difference from the normal view is a discretisation difference (native log τ
  against mesh). It is reported separately, and its convergence under mesh refinement is shown.

Results (8 Dec 2026, `test/spherical_geometry_comparison.jl`):
- **The planar reference** (`PlanarRay`, `planar_ray_geometry!`, `synthesize_planar_ray!`) samples the same box columns
  and mesh shells with the same weights as a spherical ray, and is solved by the same solver.
  - A planar ray crosses z = 0 at (x₀, y₀) along a fixed direction n, like every ray of a Cartesian view.
  - Its samples are every shell crossing, with each interval subdivided so that the horizontal step is at most
    `max_step_m` (the rule of `ray_samples!`). Every planar ray enters with I = S at the bottom.
  - `planar_ray(box, ray)` is the counterpart of a spherical ray. It passes through the spherical ray's photosphere
    crossing, along that ray's direction in the box frame at the box centre.
  - Checks: a vertical ray samples exactly the shells; a slanted ray stays on its line, with the step bounded; fields
    linear in (x, y, z) are reproduced to 1e-12. On a horizontally uniform atmosphere the spectrum equals the column
    solved on the path z/μ (1e-13: the direction is normalised).
- **The test atmosphere.** A continuum (τ = 1 at z = 0 at μ = 1) and one Doppler-shifted line forming near 0.86 H.
  - ρ has scale height H/8; T rises and vz grows with height. Every height scales with the mesh top H.
  - Optional horizontal structure in T, ρ and v.
  - The difference is the largest |I_sph − I_pl| / I_pl over 14 wavelengths and 9 rays through the box (its centre,
    and ±0.4 L along each axis), on a 16 × 16 box.
- **Small boxes at disc centre** (real R and D). The central ray is the same ray in both geometries.
  - **Horizontally uniform:** only the rays' tilt from the local vertical remains, so the difference is second order
    in L. The fitted orders are 2.000 ± 10⁻⁴ from 4 to 0.5 Mm. The difference is 2.9 × 10⁻⁸ at 1 Mm, with H = 2 and
    8 Mm alike.
  - **With horizontal structure** (period 4 Mm), an off-centre ray drifts across the radial columns by z x/R, so the
    difference is first order.
    - At 1 Mm it is 8 × 10⁻⁵ (H = 2 Mm) and 2.6 × 10⁻⁴ (H = 8 Mm), above the planned 10⁻⁵. That bound holds for the
      curvature of a uniform atmosphere, not for structure seen across tilted columns.
    - From 4 Mm down to 62 km the orders climb from 0.5–0.7 to 0.99, once L ≪ the structure's period.
  - The test gates the uniform orders at 2 ± 0.01, the difference below 10⁻⁵ at 1 Mm, and the structured last
    order at 1 ± 0.05.
- **Inclined views: the floor set by ℓ** (horizontally uniform, so that only the curvature along the ray counts).
  - The floor is the difference extrapolated to L → 0, from 1 and 0.5 Mm (the box term is first order in L).
  - μ = 0.5: the floor falls with H at orders 0.95, 0.97, 0.99, 0.99 (15 → 1 Mm), with a fitted order of 0.97 over
    2–15 Mm. C = floor · R/ℓ = 0.081 … 0.087.
  - μ = 0.2: orders 0.79, 0.87, 0.92, 0.98, with a fitted order of 0.86 over 2–15 Mm. They approach 1 as ℓ/R falls
    from 0.1, and C = 0.15 … 0.20.
  - The box adds at most L/ℓ of the floor: at H = 15 Mm, 1.9–15% for L = 1–8 Mm at μ = 0.5 (L/ℓ = 3.8–31%), and
    0.6–4.8% at μ = 0.2.
  - The test gates the fitted order at 1 ± 0.15, the orders rising to 0.9–1.05 at 1 Mm, and the box term ≤ L/ℓ.
- **The full planar limit** (Phase 1's case: L = 4 Mm, H = 15 Mm, the box at (40°, 10°), rotation 25°, D = 2R, with
  horizontal structure). R runs from 10⁹ to 10¹³ m.
  - Orders 0.83, 1.02, 0.94 and 1.000; d · R converges to 1.44 × 10⁷ m, to 0.07% between the last two R.
  - The difference is 1.4 × 10⁻⁶ at R = 10¹³ m.
- **Growth of the difference** (`test/scripts/geometry_difference_table.jl`, uniform atmosphere, 7 s on 16 threads):

  | μ | H [Mm] | ℓ [Mm] | L = 1 Mm | 2 | 4 | 8 | 16 | 24 |
  | --- | --- | --- | --- | --- | --- | --- | --- | --- |
  | 1.0 | 2–15 | 0 | 2.9e-8 | 1.2e-7 | 4.6e-7 | 1.8e-6 | 7.4e-6 | 1.7e-5 |
  | 0.5 | 2 | 3.5 | 4.9e-4 | 5.6e-4 | 6.9e-4 | 9.7e-4 | 1.6e-3 | 2.1e-3 |
  | 0.5 | 4 | 6.9 | 9.1e-4 | 9.8e-4 | 1.1e-3 | 1.4e-3 | 1.9e-3 | 2.5e-3 |
  | 0.5 | 8 | 13.9 | 1.7e-3 | 1.8e-3 | 1.9e-3 | 2.2e-3 | 2.7e-3 | 3.2e-3 |
  | 0.5 | 15 | 26.0 | 3.1e-3 | 3.1e-3 | 3.3e-3 | 3.5e-3 | 4.0e-3 | 4.4e-3 |
  | 0.3 | 2 | 6.4 | 1.4e-3 | 1.5e-3 | 1.7e-3 | 2.2e-3 | 3.1e-3 | 4.0e-3 |
  | 0.3 | 4 | 12.7 | 2.6e-3 | 2.7e-3 | 2.9e-3 | 3.3e-3 | 4.2e-3 | 5.1e-3 |
  | 0.3 | 8 | 25.4 | 4.8e-3 | 4.9e-3 | 5.1e-3 | 5.5e-3 | 6.3e-3 | 7.1e-3 |
  | 0.3 | 15 | 47.7 | 8.2e-3 | 8.3e-3 | 8.5e-3 | 8.9e-3 | 9.6e-3 | 9.9e-3 |
  | 0.2 | 2 | 9.8 | 3.0e-3 | 3.1e-3 | 3.4e-3 | 4.0e-3 | 5.3e-3 | 6.4e-3 |
  | 0.2 | 4 | 19.6 | 5.5e-3 | 5.6e-3 | 5.9e-3 | 6.5e-3 | 7.6e-3 | 8.7e-3 |
  | 0.2 | 8 | 39.2 | 9.9e-3 | 1.0e-2 | 1.0e-2 | 1.1e-2 | 1.2e-2 | 1.3e-2 |
  | 0.2 | 15 | 73.5 | 1.6e-2 | 1.6e-2 | 1.7e-2 | 1.7e-2 | 1.8e-2 | 1.8e-2 |
  | 0.1 | 2 | 19.9 | 9.9e-3 | 1.0e-2 | 1.1e-2 | 1.1e-2 | 1.3e-2 | 1.5e-2 |
  | 0.1 | 4 | 39.8 | 1.7e-2 | 1.7e-2 | 1.7e-2 | 1.8e-2 | 1.9e-2 | 2.0e-2 |
  | 0.1 | 8 | 79.6 | 2.7e-2 | 2.7e-2 | 2.7e-2 | 2.7e-2 | 2.8e-2 | 2.9e-2 |
  | 0.1 | 15 | 149.2 | 3.8e-2 | 3.8e-2 | 3.8e-2 | 3.8e-2 | 3.9e-2 | 4.0e-2 |

  - At μ = 1 the difference grows as L² and does not depend on H.
  - Off disc centre it is set by ℓ, and L adds to it only once L is comparable with ℓ.
  - At μ ≤ 0.3 with a chromosphere-deep mesh (8–15 Mm) it is 0.5–4% of the intensity. That is above typical noise,
    so the planar geometry is not adequate there.
- **The normal view** (horizontally uniform, H = 4 Mm): the column on its native log τ500 axis, as `synthesize!`
  makes it, against the central ray of a disc-centre box on the mesh. Both are compared with the native axis at
  0.1/64 dex.
  - The mesh converges at second order: errors from 3.2 × 10⁻³ (21 shells) to 1.3 × 10⁻⁵ (321 shells), orders
    2.06, 2.03, 2.02 and 2.02.
  - The native axis converges at second order: errors from 2.7 × 10⁻³ (0.2 dex) to 4.3 × 10⁻⁵ (0.025 dex), orders
    1.92, 2.03 and 2.00.
  - Against the 0.1 dex normal view, the finest mesh differs by 6.9 × 10⁻⁴, the normal view's own error (7.0 × 10⁻⁴).
    The difference from the normal view is discretisation, not geometry.

**Phase 7: inversion**
- Full-residual JVP/VJP dot products and finite differences with spherical datasets.
- Matrix-free LM on a synthetic recovery whose truth comes from a spherical synthesis and whose start is planned from
  the synthetic observations.
- Recovery is reported separately for well-covered and for weakly constrained (margin) columns, with the horizontal
  regularisation on and off.
- A mixed spherical and Cartesian run.
- Rank independence within 1e-10.
- The full regression passes.

Results (`test/spherical_inversion.jl`, `test/mpi_spherical_inversion_worker.jl`; the test model: an analytic
equilibrium, smooth mesh populations, a gray continuum and one line):
- **Derivatives.** The JVP and VJP of the full residual agree to 1e-10 (dot product), with a spherical dataset alone and
  mixed with a Cartesian dataset on an inclined view. The JVP agrees with central differences of the residuals to
  2.2 × 10⁻¹⁰ and 2.9 × 10⁻¹⁰, and 2 Jᵀr with the objective's difference to 10⁻⁶.
- **Held controls.** On a 12 × 10 control grid that a 6 × 4 pixel detector partly sees, the held nodes are those of the
  unreached columns, for every variable and vertical node. Their tangent and cotangent are zero with horizontal
  regularisation coupling them to the others. An LM step moves the free nodes by up to 156 K and the held ones by
  4.5 × 10⁻¹³ (round-off of the scaling).
- **Rank independence.** The objective, its gradient and the Gauss-Newton product Jᵀ J v, spherical and mixed, agree to
  3.1 × 10⁻¹⁶ over 1, 2 and 3 ranks and 2 and 8 threads.
- **Synthetic recovery.** The truth is the start moved by node corrections: T ± 150 K at the three nodes (log τ500 = −5,
  −2.5, 0), vz ± 600 m/s at the top node. It is observed only through an 8 × 6 pixel detector of 0.03″ at 7 wavelengths.
  - What the data determine. The toy line is opaque over ±0.2 Å, so an image within it sees only the top node
    (the deeper nodes' effect is exactly zero, also by finite differences); out to ±3 Å the wings see every temperature
    node. The deeper vz nodes have no Doppler signal anywhere, so they are not perturbed.
  - The detector sees about 170 km of the 576 km box. The inclined rays still touch 109 of the 120 columns high up,
    so a touched column is not a determined one. The data Jacobian has 15 singular values above 1% of the largest, for
    48 perturbed controls.
  - The gate is therefore the error in the determined combinations (the right singular vectors above 1%), and it falls
    from 0.693 to 4.7 × 10⁻⁴ (horizontal weight 0) and to 8.0 × 10⁻⁴ (10⁷), in six LM iterations. The start is the
    test atmosphere through the value nodes, with no truth in it.
  - The rms errors per coverage class (start → final), horizontal weight 0 and then 10⁷:

    | columns | number | T [K], 0 | vz [m/s], 0 | T [K], 10⁷ | vz [m/s], 10⁷ |
    | --- | --- | --- | --- | --- | --- |
    | well covered | 96 | 37.8 → 32.8 | 75.6 → 34.1 | 37.8 → 33.6 | 75.6 → 70.9 |
    | weak (margin) | 13 | 75.5 → 57.1 | 136 → 72.8 | 75.5 → 54.7 | 136 → 95.0 |
    | unreached | 11 | 72.5 → 52.9 | 162 → 37.1 | 72.5 → 55.8 | 162 → 76.9 |

  - The margins are reached through the control nodes they share with seen columns (4 × 3 control nodes on 12 × 10
    columns), so nothing is held here and they move with those nodes. The horizontal regularisation smooths the
    structured truth and costs vz most.
  - With a detector of 0.06″ that sees the whole box, every control column sees all three temperature nodes and the
    top vz node. The determined error falls from 0.765 to 4.5 × 10⁻⁴, vz from 94.8 to 18.9 m/s and T from 47.3 to
    30.3 K: three temperature nodes that respond alike stay partly undetermined. There the objective falls from 5.1 to
    3 × 10⁻⁴ in four iterations.

**Phase 8: demonstration and documentation**
- en024048 Hα at μ = 1, 0.3, 0.2 and 0.1, including grazing rays near the limb, in both geometries, with a report.
- A README section and an example configuration.

Results (9 Dec 2026). The README has a section on spherical views; `configs/example_spherical_views.toml` is a
μ = 0.5 run beside its Cartesian view, and a test checks its sections and that its central pixel's ray meets the box
centre at μ = 0.5.

- **The run.** en024048 385 (252 × 252 × 467 on z from −1.02 to 14.37 Mm), the saved FFNO H and Ca populations, Hα
  (241 wavelengths), 0.059″ pixels, no PSF, one run with every view: Cartesian at μ = 1 (the normal view), 0.3, 0.2,
  0.1 (azimuth 0), and spherical at μ = 1, 0.3, 0.2, 0.1 and 0.03. One box at HGS (0°, 0°); each spherical view's
  observer sits at 1 AU on the equator west of it, at the longitude that puts the box centre at that μ exactly
  (0°, 72.29°, 78.20°, 84.00°, 88.01°), and its detector's central pixel looks there (the computed μ agrees to
  round-off). Detectors: 561 pixels tall, 561, 169, 113, 57 and 41 wide (the box's projection). 48 ranks × 16 threads
  on three nodes; 7.4 min with startup; the synthesis stage 110 s, of which the Cartesian views take 62 s and the five
  spherical views 3–10 s each.
- **Ray classes.** Every ray is deep down to μ = 0.1. At μ = 0.03: 13 392 grazing (between the bottom shell and the
  photosphere: a grazing ray needs μ ≲ 0.054 with this atmosphere's bottom), 1 800 deep, and 7 809 off the limb
  (masked: the detector's limb side looks past it). The curvature is seen along each ray: at μ = 0.1 the rays meet
  the mesh top at μ = 0.21–0.23.
- **The geometries.** The mean profiles of the valid pixels agree in the continuum to 0.1–0.5% at every μ; the
  largest difference sits in the line core's flanks and grows as μ falls: 0.72% (μ = 1), 1.2% (0.3), 2.4% (0.2), 5.5%
  (0.1). The core's rms contrast: 0.160 and 0.160 (μ = 1), 0.132 and 0.137 (0.3), 0.113 and 0.118 (0.2), 0.088 and
  0.084 (0.1), Cartesian and spherical.

  ![Mean profiles](figures/phase8_mean_profiles.png)

  ![Core and wing maps](figures/phase8_maps.png)

- **μ = 1 decomposed.** With pixels of one column (spherical dx/(D − R), Cartesian dx/D) centred on the columns, the
  Cartesian camera bins one column per pixel and every spherical ray crosses a column centre at z = 0: sampling no
  longer differs. What remains grows from the box centre to its edge, as the rays' tilt from the radial columns does
  (about 1° at the edge, 240 km over 14 Mm): the pixels' median relative difference is 1.4 × 10⁻⁵ within 5 columns
  of the centre, 1.2 × 10⁻⁴ at 20–60, 2.8 × 10⁻⁴ at 100–130 and 3.4 × 10⁻⁴ at the corners; the mean profiles differ by
  at most 0.36%. Half the 0.72% at 0.059″ is this geometry, half the sampling (rays interpolate between columns, the
  camera bins whole columns).

  ![mu = 0.03](figures/phase8_mu003.png)

- **Allocations and garbage collection.** Every forward stage and every LM iteration now logs the bytes allocated and
  the GC seconds, the largest over the ranks; `test/scripts/profile_allocations.jl` measures each stage after
  compilation and ranks the package's lines by the bytes they allocate. A boxed loop offset in the pullback's piece
  sum (captured by a threaded loop while it changed) allocated at every element; a function barrier removed it. The
  dense LM's regularization rows reuse their cotangent buffers and seeds, and each block's pullback writes into its
  own buffers; the spherical tangent and pullback reuse the state's mesh features; the population mesh's column VJP
  (linear and cubic, the spherical pullback's too) runs on one scratch per task, the splines on their work arrays.
  Every product is bit-identical to before (the population VJP, linear and cubic, with and without the corona; the
  residual VJP and JVP; the dense Jacobian). On the profile's mixed problem: the residual VJP from 0.23 s, 488 MiB and
  46% GC to 0.04 s, 7.7 MiB and none; the spherical engine's VJP from 1.4 s, 2.7 GiB and 53% to 0.13 s, 9.5 MiB and
  none; a dense LM iteration from 101 s, 208 GB (7.1 × 10⁹ allocations) and 49% to 25 s, 3.2 GB (1.8 × 10⁷) and 6%.
  What remains are buffers of each product (one array of the box per VJP), not per column, row or sample. The forward, the JVPs and the spherical forward and
  JVP allocated little before and are unchanged. At full scale (en024048 at μ = 1, 48 ranks) a forward allocates
  2.1 GiB per rank at most, with 0.6 s of GC in 14 s.

## 13. Later

- **The log τ500 integration window.** Integrate each ray only where −8 ≤ log τ500 (accumulated along the ray from the
  observer) ≤ +1, for every μ; at μ = 1 that is the column's own log τ500 range. It is deferred for two reasons:
  - Continuum optical depth does not guarantee that line opacity outside the window is negligible. A line-aware
    criterion, or a fixed per-run window with a margin, are alternatives to evaluate.
  - Window ends that move with the state need extra derivative terms.

  It will come with its own gates: windowed and full-mesh spectra agree, and the derivatives stay continuous.
- **Off-limb rays and prominences:** long chords, the boundary I = 0 behind, the tangent point, and the periodic box
  seen many times along one chord.
- **Other:** Float32 storage of the read-only strip copies, WCS distortion keywords, and polarisation.
