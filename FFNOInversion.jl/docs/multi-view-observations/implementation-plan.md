# Phased implementation: camera observations and multiple views

Branch: `multi-camera-observations`, based on main `75fccb2`. Requirements are in
[feature-request.md](feature-request.md). This document describes implementation
and validation gates; a phase is complete only after its checks pass.

## Scientific contract

The atmospheric grid is Cartesian. Optical-depth controls describe vertical
columns; the equilibrium produces each column's geometrical heights. Instrument
pixels remain square in the sky plane. Pixel scale, projection, inclined rays,
spatial PSF, spectral transmission and uncertainty are separate concepts.

SST and HMI Fe I 6173 use the existing Kurucz LTE source; SST Halpha and Ca II
8542 use FFNO populations. Lines are independent of instruments. Only Stokes I
is supported. HMI data mean intensity filtergrams, not derived magnetograms.

Every state uses one equilibrium reconstruction and one prediction per species.
Every JVP uses one population tangent per species; view cotangents sum before
one population VJP and one equilibrium adjoint. No numerical derivatives are
introduced. Fixed population and ray meshes keep geometric derivatives defined.

## Phase 1: single-view camera projection

Implement square sky pixels, arbitrary azimuth and roll, pointing offsets,
reflection and explicit or automatic field of view. Integrate exact polygon
intersections of projected piecewise constant footprint pixels. Preserve
intensity (surface brightness), and conserve area-weighted integrals on matching
footprints. A bounding rectangle can contain pixels outside a rotated box:
record their coverage and exclude periodic fill from default inversion masks.
Do not claim unweighted means over unequal fields of view are conserved.

Gates: disk-centre identity; 252 cells at mu=0.3 project onto 76 pixels at the
same metre pixel scale; constants; exact area checks; rotated/flipped geometry;
transpose dot products; no changes to legacy output.

## Phase 2: instrument operators

Implement nonuniform measured wavelengths, Gaussian response, analytic or
measured FPI transmission, and tabulated HMI filter profiles. Integrate
transmission with wavelength quadrature and normalise each response row.
Apply per-frequency unit conversion before spectral integration. Responses must
not mix disjoint synthesis windows. Tabulated responses carry their own axes.
Spatial PSFs operate on an optional finer sky grid before detector pixel
integration. Support nonseparable measured kernels, rotated Gaussians and a finite Airy kernel.
Add native analytic Wittmann/Kurucz opacity JVP/VJP (EOS closure, partition
functions, populations, continuum, broadening and Voigt) so mixed 6173/FFNO
datasets support LM without a numerical opacity fallback.

Gates: constant spectra and images, independent quadrature checks, asymmetric
PSF transpose tests, finite aperture integration, nonuniform wavelength samples.
No assumption that a dataset's pixel sampling equals its optical resolution.

## Phase 3: single-view inversion and derivatives

Add named lines/views/datasets, allow each dataset its native detector shape,
noise and masks, and stack residuals into the existing distributed solver.
Internal transport padding carries zero weights and is not exposed as spectral
data. Record each dataset's unweighted chi-square and weighted contribution.
Continue supporting L-BFGS and analytic matrix-free LM. Include camera and
spectral specifications in restart compatibility checks.

Gates: camera JVP/VJP dot products; complete objective gradients against central
differences on small fixtures; masked/padded data contribute exactly zero;
dataset shape, calibration and coordinate metadata round trips; old configs
and outputs remain on their existing execution path.

## Phase 4: inclined synthesis and moving heights

Sample rays through the Cartesian atmosphere onto a fixed top-first height mesh.
Native-z uses its own mesh; vertical logtau/logm columns use equilibrium z.
Interpolate positive thermodynamic fields in log and velocities/populations
linearly. Differentiate interpolation weights with respect to source heights.
Constant endpoint extension is explicit and reported; production configurations
should specify a ray mesh with adequate top and bottom atmospheric support.
Ray origins use the same z reference as the camera projection.

Gates: analytical linear-field rays; native-z identity; height JVP and transpose
checks away from interpolation knots; full residual Jacobian dot products at
mu=0.9, 0.7 and 0.3; velocity sign; periodic wrap diagnostics; finite-difference
validation only in tests. Fail clearly if an equilibrium/population backend
cannot supply the requested analytic derivatives.

## Phase 5: multiple instruments and viewpoints

Synthesize once per view on shared intrinsic line grids. Apply independent
instrument operators to the resulting spectra. Build the atmosphere at a
user-selected resolution at least as fine as the finest observation's projected
sampling; never silently upsample an existing atmospheric file. Reject `vlos`
controls in the multi-camera route: use Cartesian velocity components.

Root stages geometry and image operators initially; MPI distributes ray columns,
threaded formal synthesis and native controls. RAM only. No separate population
services, nested MPI launches or per-dataset FFNO predictions. Measure root
memory before scaling; distribute image operators later if necessary.

Gates: duplicate datasets give predictable weighting; two-view products and
objective gradients; synthesis/population-call counters; multi-rank agreement;
6173 Kurucz and Halpha/Ca FFNO mixed-source execution; objective decrease using
both solver options; dataset-specific output images and metrics.

## Validation and production readiness

Run focused CPU geometry and derivative tests first, then existing Julia tests
and MPI regression. The Python service is unchanged; run its existing regression
if adapter behaviour affects its call contract. Do not occupy active production
GPUs or access Olivia for implementation tests.

Use synthetic noisy observations of a known atmosphere for an end-to-end
recovery experiment. Compare one Earth instrument, several Earth instruments,
and two distinct viewpoints at matched noise and controls. Recovery of all
velocity components is not guaranteed by two views: their directions span at
most two independent combinations at a point. Report uncertainties and weakly
constrained directions rather than require an unjustified recovery guarantee.

A large MULTI3D-backed instrument benchmark is a separate measured acceptance
experiment, not something inferred from operator unit tests. Do not label the
feature production validated until full solver, MPI and physical-line tests
have passed. Stokes Q/U/V, temporal evolution, fitted pointing/calibration and
curved-surface ray tracing remain separate extensions.

## Status (7 December 2026)

Gates with their tests (`test/camera_observations.jl`, `test/camera_gates.jl`, `test/kurucz_analytic.jl`,
`test/mpi_camera_worker.jl`):

| Phase | Gate | Status |
| --- | --- | --- |
| 1 | identity at μ = 1; 76 × 252 at μ = 0.3; constants; exact areas; rotated and flipped transposes | passed |
| 1 | legacy forward with `[outputs.camera]`: the footprint image at μ = 1 | passed; `[outputs.camera]` since removed |
| — | unified views: the normal view always computed and bit-identical to the vertical synthesis; `[view]`, `[outputs.camera]` and `view_mu` ≠ 1 inputs rejected; `[outputs] normal_view`; `views/<name>/` outputs (`test/view_angle.jl`, `test/camera_gates.jl`); crop21 L-BFGS bit-identical to main | passed (8 Dec 2026, `run_regression.sh`) |
| 2 | Gaussian, FPI and asymmetric tabulated responses against independent quadrature (uniform and nonuniform grids, at least second order); Airy kernel against 2 J1(x)/x; asymmetric PSF transpose | passed |
| 2 | analytic Kurucz JVP/VJP (LTE and NLTE EOS, with and without continuum) against finite differences | passed |
| 3 | camera JVP/VJP dot products; objective gradients against central differences; padding and masks contribute zero | passed |
| 3 | TOML-driven forward products read back as observations: shapes, orientation, wavelengths, masks, metrics | passed |
| 4 | rays exact for fields linear in z and in x; identity for vertical rays on the native mesh; n·v on rays; height JVP/VJP against finite differences; residual Jacobian at μ = 0.3, 0.7 and 0.9 | passed |
| 5 | two-view products and gradients; one population call per state; duplicate datasets weigh predictably; Kurucz 6173 with FFNO lines; objective decrease with LM and L-BFGS | passed |
| 5 | 1 and 2 MPI ranks agree (objective, J′J v, two LM iterations) | passed |
| — | allocations: the analytic Kurucz kernel allocates nothing; the camera route's per-evaluation allocations are fixed (task setup, ~0.1 MB), not growing with the problem | passed |
| — | synthetic recovery experiment (one instrument, several, two viewpoints) and the MULTI3D-backed benchmark | open |

The route is not production validated until the recovery experiment and a full-size run have been done.

**Memory.** The multi-view synthesizer allocates its buffers once, at the first forward evaluation, and logs their size
(`CAMERA multi-view buffers`): on the root, the gathered source fields, their logs and populations, and per view the
ray fields and populations (about (fields + population levels) × rays × columns × 8 bytes per view), plus tangent and
cotangent scratch; on every rank the local ray atmospheres. The camera operator logs its buffers the same way
(`CAMERA operator buffers`). JVPs and VJPs reuse the rays of the forward evaluation at the same state (a collective
fingerprint check), so a CG iteration gathers only the tangent.
