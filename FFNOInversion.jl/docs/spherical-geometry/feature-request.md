# Feature request: spherical solar geometry for the formal solution

Status: final (8 Dec 2026; revised the same day after two design reviews). The implementation is described in [implementation.md](implementation.md); the
figures are in [figures/](figures/).

## 1. Purpose

Forward syntheses and inversions must be accurate from disc centre to the limb. In the Cartesian formal solution
every ray sees a plane-parallel world: the same μ everywhere, flat constant-height surfaces, and parallel rays.
Towards the limb, the Sun's curvature changes the paths of the rays through the atmosphere, their lengths, the
viewing angle, and the projections of velocity and magnetic field. This request adds a spherical geometry to the
formal solution and leaves everything that produces the atmosphere unchanged.

## 2. Scope

A ray is **on-disc** when it reaches the photosphere (impact parameter b < R). An on-disc ray may miss the bottom
shell of the mesh, just inside the limb. It is still on-disc, and it is solved, not masked. A ray is **off-limb**
only when it misses the photosphere.

**In scope:**
- on-disc observations at any position on the disc, including near the limb and the poles;
- any field of view, spatial resolution and orientation;
- forward synthesis and JFNK-LM inversion.

**Out of scope for now:**
- off-limb observations (prominences): they need more thought, and they are masked until then;
- Stokes Q, U, V: the synthesis remains Stokes I, as today.

## 3. Requirements

### R1. Mode and compatibility
- R1.1 `geometry = "spherical"` is a mode. The default, `geometry = "cartesian"`, is bit-identical to the code
  before this feature.
- R1.2 The Cartesian formal solution stays available for comparison, validation and backward compatibility.

### R2. What does not change
- R2.1 The FFNO, HSE and MHS calculations are unchanged and keep their Cartesian physical approximations. In
  particular, NLTE populations are computed with Cartesian radiative coupling.
- R2.2 The heights are derived as today:
  - the controls are on log τ500;
  - column HSE gives each column's heights;
  - the columns are projected onto the fixed height mesh (for example −1 Mm to 14 Mm), with the corona built where a
    column does not reach the mesh top.
- R2.3 The only change is the meaning of the mesh. A constant height z is a concentric spherical shell r = R + z,
  not a plane. The top of the mesh is the top boundary. It is set by the configuration and is not a fixed number.

### R3. Geometry of the atmosphere on the Sun
- R3.1 All atmospheric columns are radial.
- R3.2 dx and dy are defined at the photospheric reference radius, z = 0, with R = 695 700 km. The physical
  horizontal spacing increases with height, as radial columns imply. dx and dy are set independently.
- R3.3 The box is placed on the sphere with the stereographic projection (FITS WCS `STG`), centred on the box
  centre and oriented by `rotation_deg`. The nominal dx and dy are exact at the projection centre at z = 0;
  elsewhere the physical spacing is

      dx_physical = dx · (1 + z/R) / (1 + (x² + y²)/(4R²)),

  and the same for dy. Being conformal, the projection keeps local orthogonality, angles and the horizontal aspect
  ratio of cells, which is the most consistent choice with the Cartesian FFNO, HSE and MHS.
- R3.4 The same projection is used for every box size. The maximum geometric distortion is reported, with a warning
  above 1% and a strong warning above 5%. The diagnostics include the full extent of the rays, not only the box.
- R3.5 All on-disc geometries are supported, with no angle limit.
- R3.6 Periodic boundaries repeat only the atmospheric quantities. The spherical geometry, the local basis vectors,
  μ and the vector transformations always use the actual, unwrapped coordinates along the ray.

### R4. Formal solution
- R4.1 It accounts for the solar curvature: radial columns and concentric shells.
- R4.2 μ varies naturally across the field of view and along each ray.
- R4.3 It accounts for:
  - the ray trajectories through the atmospheric grid;
  - the physical path lengths;
  - foreshortening;
  - the projections of the velocity and magnetic-field vectors onto the line of sight.
- R4.4 The observer is at a finite distance, so the rays diverge from the observer.
- R4.5 The first implementation integrates each on-disc ray over the full fixed mesh: from where it enters the top
  shell to where it leaves the atmosphere. A state-dependent log τ500 window is a later optimisation (§5).
- R4.6 The design must scale to full-resolution CRISP2 and CHROMIS observations, at detector resolution with
  subpixels. Per-sample tables, duplicated operators and padding every ray to the longest are therefore excluded.
- R4.7 The approach in order: a correct, differentiable, scalable spherical formal solution first, and optimisations
  afterwards.

### R5. Coordinates and standards
- R5.1 The coordinate systems are consistent with SunPy's: heliographic Stonyhurst (HGS), heliocentric Cartesian
  (HCC) and helioprojective (HPC). The box placement uses FITS WCS `STG`.
- R5.2 A single geometry module computes the geometry once, at the start of the run. Each ray sample has both
  descriptions: helioprojective for the observer, and heliographic plus the box position for the Sun.
- R5.3 Nothing is interpolated twice.
- R5.4 The box planner, the initialisation from observational maps, the formal solution and the output coordinate
  transformations all use the same geometry.

### R6. Observations
- R6.1 The detector pointing (WCS) and the observer come from FITS headers first, and from the TOML otherwise. When
  both give a value, they must agree.
- R6.2 No one-to-one correspondence between atmospheric columns and observed pixels is assumed, particularly near
  the limb (and later off the limb).

### R7. Inversions
- R7.1 It is consistent with the JFNK-LM inversion: analytic JVP and VJP, with no numerical derivatives.
- R7.2 The initial atmosphere is defined in the solar frame, in km on the Sun. The observations are in arcsec in the
  observer's frame, and one arcsec corresponds to different distances on the Sun depending on the geometry. The
  software therefore provides:
  - a way to plan the box from the observations, which reports its memory, the computational dimensions and the
    number of inversion parameters;
  - a way to carry observer-frame maps into the box.
- R7.4 Columns that slanted rays cross, but whose own emergent radiation is not observed, have a defined treatment in
  inversions. They are either excluded from the controls or held by regularisation, and they are reported.
- R7.3 Initial atmospheres come from observations, priors and earlier inversions only, never from the truth.

### R8. Validation
- R8.1 For sufficiently small boxes near disc centre, both geometries give the same result.
  - The difference is governed by the box size, the mesh thickness and the horizontal length of the rays, all
    relative to R.
  - Away from disc centre a small box does not remove the curvature along an inclined ray. There the comparison is
    made as a function of the ray length.
- R8.2 The coordinate transformations match SunPy and `astropy.wcs`. This includes basis handedness, and unequal dx
  and dy under rotation.
- R8.3 Discretisation choices, such as the sampling step along rays, are validated by refinement, not assumed.

## 4. Decisions

| Question | Decision |
| --- | --- |
| Mode | `geometry = "spherical"`; default `"cartesian"` |
| Top boundary | the top of the fixed mesh (configurable); a height is a shell |
| Atmosphere above a column's top | the corona as built today (the mesh is complete); vacuum only outside the top shell |
| Height of dx, dy | z = 0, R = 695 700 km; columns radial |
| Box projection | stereographic (WCS `STG`), centred on the box, `rotation_deg` from local west |
| Distortion warnings | 1% (warning), 5% (strong warning), evaluated over the full ray extent |
| Box size and position | any on-disc position and any size; no angle limit |
| Box centre | HGS (lon, lat), or HPC (Tx, Ty) with the observer |
| Outside the box | periodic in the atmosphere only; the geometry is unwrapped; pixels whose rays wrap are flagged and masked by default |
| Observer | finite distance (default 1 AU) |
| Detector pointing | FITS header first, then the TOML; both must agree |
| Integration range | the full fixed mesh along each on-disc ray; the log τ500 window comes later |
| Ray classes | misses the atmosphere (masked); on-disc, crossing the bottom shell (I = S there); on-disc, missing the bottom shell (whole chord, I = 0 incident); off-limb (masked) |
| Mixed geometries | per-view: spherical views sample the mesh, Cartesian inclined views the native columns, in the same run |
| Off-limb | out of scope for now; masked |
| Process | design reviewed before code |

## 5. Later

- **The log τ500 integration window:** integrate each ray only where −8 ≤ log τ500 (along the ray) ≤ +1. It is
  deferred for two reasons. Continuum optical depth does not guarantee that line opacity outside the window is
  negligible. And window ends that move with the state need extra derivative terms.

- **Off-limb observations and prominences:** the long chords, the boundary I = 0 at the far end, the tangent point,
  and the periodic box seen many times along one chord.
- **FITS WCS distortion keywords** beyond TAN (SIP, `PVi_m`).
- **Polarisation:** B_los is computed and written for the outputs now, but not used by the synthesis.
