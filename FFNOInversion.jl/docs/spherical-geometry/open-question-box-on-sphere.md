# Open question: placing the Cartesian box on the sphere

Status: **decided 8 Dec 2026** (see [Decision](#decision)). [implementation.md](implementation.md) follows it.
Requirements are in [feature-request.md](feature-request.md).

## Context

FFNOML is adding `geometry = "spherical"` for the formal solution. Everything up to the populations stays as it is:
- column HSE on log τ500 gives each column's heights;
- the columns are projected onto the fixed population mesh (for example −1 Mm to 14 Mm), with the corona built above
  each column's top;
- the FFNO computes populations on that mesh with Cartesian radiative coupling.

Only the meaning of the box changes:
- the box sits on the Sun at a heliographic position, rotated by `rotation_deg` from local west;
- every column (x, y) is radial;
- a mesh height z is the shell r = R + z (R = 695 700 km, SunPy's default);
- rays from the observer are traced through those shells.

To trace a ray, every column (x, y) needs a point on the sphere: a map from the flat grid to the sphere. Each
sample's local unit vectors (x̂, ŷ, r̂) are then used to project (vx, vy, vz) and (Bx, By, Bz) onto the line of sight.
Outside the box, the box repeats periodically.

**The user's requirement:** dx and dy are distances on the Sun.

No grid on a sphere can have every cell exactly dx × dy; Gaussian curvature forbids it. Two decisions follow.

## Question 1: at which height are dx and dy distances on the Sun?

Columns are radial, so two neighbouring columns are farther apart higher up. Their separation at height z is
dx·(R + z)/R:

| z | spacing / spacing at z = 0 |
| --- | --- |
| −1 Mm | 0.9986 |
| 2 Mm | 1.0029 |
| 14 Mm | 1.0201 |

Options:

- **A. At z = 0 (the photosphere, the zero of HSEMHS heights).** The columns are exactly radial, and the spacing grows
  with height as above.
- **B. The same at every height.** The columns are then not radial: they stay parallel to the radius through the box
  centre. That contradicts "columns are radial", and the error grows with distance from the box centre.
- **C. At another reference height,** for example the mean formation height of the fitted lines, or the mesh top.
  The columns are radial; the reference height is a configuration value.

Points to weigh:
- **Which surface the HSE, MHS and FFNO grid lives on.** All three treat the box as flat, so dx is the same at every
  height. Option A is equally right at every height in that sense, and equally wrong.
- **Which spacing the rays see.** At the heights where Hα and Ca II 8542 form (about 1–3 Mm), the spacing differs
  from the z = 0 spacing by 0.1–0.4%.
- **Planning a box from detector pixels.** In arcsec, the pixel footprint is defined on the surface where the line
  forms, not necessarily at z = 0.

## Question 2: which map from the flat grid to the sphere?

Let the box centre be c, with local west, north and up (ê_w, ê_n, r̂_c). After `rotation_deg`, these are the box axes
(x̂_c, ŷ_c). Candidate maps, with s = 1/R for distances measured at the reference radius R:

1. **Rotated latitude–longitude (equirectangular about the box's x axis).** Take a frame whose equator is the great
   circle through c along x̂_c. Then y = R·latitude′ and x = R·longitude′.
   - The grid lines (meridians′ and parallels′) are orthogonal everywhere.
   - y is an exact surface distance everywhere.
   - x is exact on the line y = 0 and short by cos(y/R) elsewhere: 1.5·10⁻⁴ at 12 Mm, 5·10⁻³ at 70 Mm.
   - It is not symmetric in x and y.
2. **Stereographic (conformal) about c.** Cells stay square and the axes orthogonal, but every distance is scaled by
   1/cos²(α/2), where α is the angular distance from c: 1 + 7·10⁻⁵ at 12 Mm, 2.5·10⁻³ at 70 Mm.
   - dx and dy are exact only at the centre.
   - It is symmetric in x and y.
3. **Azimuthal equidistant about c.** Distances from c are exact. Distances perpendicular to the radius from c are
   stretched by α/sin α, so off the axes the grid lines are not orthogonal: shear of order α²/6.
   - The local (x̂, ŷ) basis needs orthonormalisation, which slightly rotates what vx and vy mean.
4. **Spread the error symmetrically.** For example, a map whose x and y errors are both of order (x² + y²)/(4R²).
   Its grid lines are slightly non-orthogonal away from the axes.

Constraints:
- **Any on-disc position and orientation**, including near the limb and the poles, and fields of view of any size.
  For large boxes the errors above stop being negligible: a 200 Mm box reaches 100 Mm from c.
- **Periodic tiling:** a ray that leaves the box continues in a periodic copy. The map must define continuous (x, y)
  coordinates beyond the box: for map 1, extended latitude–longitude; for maps 2 and 3, extended plane coordinates.
- **Unambiguous velocities and fields:** (vx, vy, vz) and (Bx, By, Bz) must become 3-D vectors without ambiguity.
  Orthogonal grid lines give that for free; otherwise an orthonormalisation convention is needed.
- **Consistency with the inverse:** the same map is used to place observer-frame maps (for example 1.5-D inversion
  results per pixel) into the box when building initial atmospheres. It is also used by the box planner, which turns
  detector pixels (arcsec) into dx, dy and the box extent.
- **Standards:** the coordinate frames otherwise follow SunPy (HGS, HCC, HPC).
  - The box planner should ideally match an existing standard projection: FITS WCS CAR (plate carrée) for map 1,
    STG for map 2, ARC for map 3. Data products can then be checked in standard tools.
  - HMI SHARP CEA cut-outs use cylindrical equal-area. This is relevant if box-frame inputs will come from
    magnetograms.
- **The other approximations:** the populations already use Cartesian radiative coupling, and the HSE/MHS columns
  are flat. The map's error only needs to be small compared with those, unless there is a reason to be stricter.

## What is wanted back

- A recommendation for Question 1 (A, B or C, with a reference height for C) and for Question 2 (one of the maps, or
  a better one), with the reasoning.
- If the answer depends on the box size, the size at which to switch, or a warning threshold.
- Any standard (FITS WCS projection, SunPy or Astropy convention) that the choice should follow, and anything in the
  plan that the choice changes.

## Decision

The user decided on 8 Dec 2026.

- **Question 1: option A.** dx and dy are defined at the photospheric reference radius, z = 0, with R = 695 700 km.
  All columns are radial. The physical horizontal spacing increases with height. Nothing changes for the FFNO.
- **Question 2: the stereographic projection (FITS WCS `STG`).** It is centred on the box centre and oriented by
  `rotation_deg`. Being conformal, it keeps local orthogonality, angles and horizontal cell aspect ratios, which is
  the choice most consistent with the Cartesian FFNO, HSE and MHS approximations.
  - The nominal dx and dy are exact at the projection centre at z = 0. Elsewhere
    dx_physical = dx · (1 + z/R) / (1 + (x² + y²)/(4R²)), and the same for dy.
  - **The same projection for every box size.** The maximum geometric distortion is reported, with a warning above 1%
    and a strong warning above 5%.
- **Periodic boundaries.** Only the atmospheric quantities repeat. The spherical geometry, local basis vectors, μ and
  vector transformations always use the actual, unwrapped coordinates along the ray. The distortion diagnostics
  include the full ray extent.
- **Standards.** FITS WCS `STG`, consistent with SunPy's HGS, HCC and HPC conventions.
- **One geometry for everything.** The box planner, the initialisation from observational maps, the formal solution
  and the output coordinate transformations all use the same geometry.
- **No one-to-one correspondence** is assumed between atmospheric columns and observed pixels, particularly for
  near-limb and off-limb observations.
- **FFNO, HSE and MHS stay unchanged,** accepting their Cartesian physical approximations.
