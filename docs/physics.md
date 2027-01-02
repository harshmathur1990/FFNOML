# What a run computes

Every evaluation (a forward run, or one trial of an inversion) goes through the same steps on every rank:

```text
control nodes (inversion)   node values in depth, cubic Hermite, on each rank's columns
   ▼
equilibrium                 P, ρ, nₑ, heights or τ₅₀₀, χ₅₀₀: HSEMHS, or a given atmosphere (forward)
   ▼
population mesh             columns onto a training-like height mesh, extended above and below
   ▼
FFNO populations            the population service, one network per species
   ▼
synthesis                   FFNO NLTE lines + Kurucz LTE lines + continuum, per window, per column
   ▼
views                       inclined views sampled along rays from the vertical columns
   ▼
observation model           each instrument's pixels, PSF and spectral response
   ▼
objective (inversion)       weighted χ² + vertical and horizontal regularization
```

The cube is one problem: the columns are coupled through the networks' Fourier layers, the spatial PSF and the
horizontal regularization, and an inversion accepts or rejects a step for the whole cube.

## Equilibrium

HSEMHS (in the same process, on the run's MPI communicator) computes pressure, density, electron density, the derived
vertical coordinate and χ₅₀₀ from T and B by hydrostatic balance and the EOS table, every evaluation, without touching
T, B or the velocities. A failure (outside the table, a column that folds) stops the run with the reason. The inversion's gradient includes the adjoint of the equilibrium; its cost does
not depend on the number of controls. With `align = "ptot"` the columns are shifted so that one total pressure is at one
height; the reference is fixed at the start (`align_reference = "initial"`) so that the heights stay differentiable.

### Prescribed density and electron density (in development)

`DensityCorrectionBackend` (`src/DensityBackend.jl`; selected by `[density]`,
[Configuration](configuration.md#density-electron_density-densitygeometry)) keeps the input's ρ
fixed while T changes, and nₑ either fixed too (`[electron_density] source = "prescribed"`) or the EOS's (`"eos"`). On
every evaluation it computes:

- P(T, ρ), by inverting the EOS table;
- with `source = "eos"`, nₑ = nₑ(T, P) from the same table (its ln nₑ, the interpolant HSEMHS's equilibrium uses);
- χ₅₀₀, from Muspel's continuum at 500 nm with that nₑ;
- the coordinates z, τ₅₀₀ and m along the native axis, with an anchor fixed at the start.

With `[density] correction = "delta_logrho"` the density is ρ = ρ_ref 10^q, where q = log₁₀(ρ/ρ_ref) is an inversion
control (`delta_logrho`, nodes on the native axis like any other) and ρ_ref the input's density, never overwritten: every
evaluation builds ρ from ρ_ref and the current q, so corrections do not accumulate across trials. P(T, ρ), nₑ, χ₅₀₀ and
the coordinates follow, and the population network and the opacities take the corrected ρ. On a column-mass axis z then
moves with ρ; on log τ and z the axis stays as it is. Derivatives: δρ = ρ ln 10 δq, δP = (∂P/∂T)_ρ δT + (∂P/∂ρ)_T δρ, and
q̄ += ρ ln 10 ρ̄, with ρ̄ from the spectrum, the pressure and the coordinates.

With `[density] reference = "hse"` or `"mhs"` (`ReferenceDensityBackend`, `src/ReferenceDensity.jl`) the reference is
HSEMHS's column HSE or MHS state, recomputed from T (and B) at every evaluation and never from the corrected density, so
the correction stays independent of it. Two density pipelines then take ρ_ref: one with ρ_ref 10^q, one with ρ_ref, and
the state is the reference corrected by their difference: ρ = ρ_ref 10^q, P, nₑ, χ₅₀₀ = the reference's times the
corrected over the uncorrected value, z (and log τ) = the reference's plus the corrected minus the uncorrected. At q = 0
the ratios are exactly 1 and the differences exactly 0: the state, the spectra and the derivatives are those of the HSE
(MHS) inversion, whatever the pipelines' own quadrature, anchors and χ₅₀₀; they contribute only the response to q. The
derivatives chain through HSEMHS's tangent and adjoint: δρ = 10^q δρ_ref + ρ ln 10 δq, with δρ_ref HSEMHS's.

Its tangent and adjoint are exact. With the EOS's nₑ they carry δnₑ = (∂nₑ/∂T)_P δT + (∂nₑ/∂P)_T δP, δP = (∂P/∂T)_ρ δT,
into χ₅₀₀ (through the continuum's nₑ dependence), the network input log₁₀ nₑ and the spectral opacities; the pressure
dependence is counted once.

#### Coordinates on the native axis and the anchors

The coordinate the axis does not give is integrated along each column by trapezoids in z (`src/VerticalReconstruction.jl`).
τ₅₀₀ and m are line-of-sight quantities, along the columns, whose direction makes the angle arccos μ with the vertical
(μ of the main view; μ = 1 on z grids and for vertical columns); z is always vertical height. So dτ = χ₅₀₀ |dz|/μ and
dm = ρ |dz|/μ:

| Native axis | z | τ₅₀₀ | m |
|---|---|---|---|
| log τ₅₀₀ | z_k = z_{k−1} − 2μ Δτ_k/(χ_k + χ_{k−1}), plus the anchor's shift | the axis (bitwise) | trapezoid of ρ from m₁ |
| log m | z_k = z_{k−1} − 2μ Δm_k/(ρ_k + ρ_{k−1}), plus the anchor's shift | trapezoid of χ₅₀₀ from τ₁ = (χ₁/ρ₁) m₁ | the axis |
| z | the grid (or each column's heights), never changed | trapezoid from τ₁ = χ₁ L/μ (L half the top cell) | trapezoid of ρ from m₁ |

Slanted columns (an inclined main view with columns along its rays, x = ξ + t z) are integrated along the ray, with the
same formulas; the ray's horizontal displacement does not enter.

The recurrences fix a column's spacing; one constant per column, its absolute height, is the anchor's:

- **Total pressure** (default without `z_reference_m`): HSEMHS's `align_ptot!` with a fixed reference. P_tot =
  P(T, ρ) + B²/(2μ₀) is followed up from the bottom level while it stays at or above P_ref; the column is shifted so that
  the crossing, linear in ln P_tot between the two levels around it, is at z = 0. With several crossings this is the
  deepest; when even the bottom is below P_ref the height is extrapolated below the column with the bottom's gas scale
  height, z_r = z_n − (ln P_ref − ln P_tot,n) P_n/(g ρ_n), and when the whole column is at or above P_ref its top level is
  put at zero, as in HSEMHS (whose implementation the tests compare with). On slanted columns the height is that of the
  point where the ray reaches P_ref, with vertical gravity, as HSEMHS does for its inclined τ and m columns. Then all
  columns are shifted by one gauge, the initial mean height of τ₅₀₀ = 1 (HSEMHS's `gauge!`, here fixed). P_ref (the
  median over all columns of the initial bottom P_tot) and the gauge are fixed at the start and kept in the checkpoints:
  never recomputed from a trial or from a restarted atmosphere. The shift depends on T (through P(T, ρ)) and on B, and its
  tangent and adjoint include both, so a magnetic control gets the heights' share of its derivative. It kinks where the
  crossing changes level, as the τ = 1 anchor does.
- **Native level** (default with `z_reference_m`): z at one native level, interpolated in τ or m between its two
  levels, held at its reference height. On log m with a prescribed ρ, z then depends on ρ alone: δz = 0 for any change
  of T. With the total-pressure anchor on log m, a change of T translates each column, δ(z_k − z_{k−1}) = 0.
- **τ = 1** and **top**: z(τ₅₀₀ = 1) = 0 in each column, or the top level at the reference heights.

The total-pressure alignment is a mechanical-equilibrium assumption on the column offsets only: it supposes lateral
balance of total pressure at one height. It does not change ρ, which stays the input's, nor the spacing within a
column. A test that must keep the input's exact geometry should run on z, or give `z_reference_m`.

m₁, the column mass above the top level (log τ and z), is fixed once at the start: the `top_column_mass` dataset, else
P₁/(μ g) of the initial state, hydrostatic material above the top along the column. It is never recomputed from a
trial's pressure, so it introduces no hydrostatic constraint into the inversion, and δm₁ = 0. m enters no spectrum in
this version (the log m formal solution integrates in m with weight m/ρ).

A prescribed nₑ does not reach every quantity. The rest of the forward model still uses the EOS's own electron
density at (T, P), here with P = P(T, ρ). With `source = "eos"` the "prescribed nₑ" of every row is that EOS nₑ, so all
rows agree (the LTE hydrogen ionisation and Kurucz populations come from the Wittmann library itself, the nₑ from the
table's interpolant of it: they differ at the table's accuracy, as in an HSEMHS run):

| Quantity | Electron density used | Code |
|---|---|---|
| χ₅₀₀ (default) | prescribed nₑ (`α_cont(T, nₑ, n_HI, n_p)`) | `ext/FFNOInversionMuspelExt.jl` `_chi500_point` |
| χ₅₀₀, EOS table (experimental flag only) | EOS nₑ (the table's χ₅₀₀(T, P)) | `src/Thermodynamics.jl` `chi500_table!` |
| Muspel spectral continuum | prescribed nₑ | `ext/FFNOInversionMuspelExt.jl` `add_opacity_emissivity!` (`atmosphere.ne`) |
| Wittmann LTE continuum | EOS nₑ (Wittmann's Pₑ at T, P); not used by the default synthesis (`include_continuum = false`) | `src/ContinuumOpacity.jl`, `src/LinePhysics.jl` `continuum_state` |
| Hydrogen ionisation n_HI, n_p (no given populations) | EOS at (T, P): Wittmann-Kurucz, or the NLTE table with `eos_model = "nlte"`; nₑ is not an input | `src/LinePhysics.jl` `eos_neutral_hydrogen!`, `eos_protons`; `src/NativeEOSDerivatives.jl` |
| Stark (electron) broadening, FFNO and Kurucz lines | prescribed nₑ | `ext/FFNOInversionMuspelExt.jl` (`calc_broadening(γ, T, nₑ, n_HI)`, `gstark · atmosphere.ne`); `src/LinePhysics.jl` |
| Neutral-H (van der Waals, Barklem) broadening | EOS n_HI at (T, P) | `ext/FFNOInversionMuspelExt.jl` `_line_neutral`; `src/LinePhysics.jl` |
| Kurucz LTE lower-level populations, LTE EOS | **EOS nₑ**: Wittmann's own Pₑ at (T, P) (`witt_kurucz_populations` takes no nₑ) | `src/LinePhysics.jl` `_kurucz_line_lower!` |
| Kurucz LTE lower-level populations, NLTE EOS | prescribed nₑ (`witt_kurucz_populations_given_ne`) | `src/LinePhysics.jl` `_kurucz_line_lower!` |
| FFNO input feature 5, log₁₀ nₑ | prescribed nₑ (`atmosphere.ne`) | `src/PopulationModels.jl`, `src/PopulationMesh.jl` |
| Population mesh, deep and corona extensions | EOS table nₑ at (T, P(T, ρ)) beyond the column's ends | `src/PopulationMesh.jl` `_mesh_deep!`, `_mesh_corona!` |

Kurucz LTE lines with the LTE EOS and a prescribed nₑ would therefore mix two electron densities: a `[density]`
configuration refuses them, and allows them with `eos_model = "nlte"`, whose entry takes the given nₑ, or with
`source = "eos"`. The Wittmann LTE continuum is never
enabled by a configuration. The hydrogen ionisation stays the EOS's at (T, P), so
the prescribed nₑ enters χ₅₀₀ and the continuum only through the continuum's own nₑ dependence, not through n_HI or
n_p.

## Population mesh

The networks were trained on simulation grids: one set of heights for every column, 12–30 km spacing through the
photosphere and chromosphere, from 1–2.5 Mm below the surface to 14 Mm. A log τ column has spacing from 30 km to
several Mm and different heights in every column; given to the network directly, H n₂ in the chromosphere is off by
about 100×. The populations are therefore predicted on a height mesh:

- **inside a column:** ln T, log nₑ and log ρ interpolated in height (linear, or natural cubic splines with
  `interpolation = "cubic"`), velocities linearly;
- **above its top:** a corona: T rises to `corona_temperature_k` (1 MK) over `corona_transition_m` (240 km), the
  pressure is integrated hydrostatically up from the top, ρ and nₑ come from the EOS table, the velocities are held;
- **below its bottom:** a hydrostatic extension with d ln T / d ln P = `nabla` (0.13);
- **back:** the populations are interpolated onto the column's own heights. Synthesis uses only the column's levels.

The extensions matter because the network is not local in height. For FAL-C, which stops at 2.16 Mm, holding the top
values up to 14 Mm made the photospheric hydrogen populations up to 15× too high; lowering the corona from 1 MK to
0.5 MK doubled them at 250 km. Columns that reach the mesh top never use it.

The **adaptive mesh** (the forward default) keeps only the levels the atmosphere needs: per interval, the spacing that
keeps each step's change of ln T, log nₑ, log ρ and the velocities within the `*_step` limits, the smallest over all
columns. For FAL-C, Hα and Ca II 8542 against a 1401-level reference:

| Mesh | Levels | rms vs reference, H / Ca |
|---|---|---|
| FAL-C's own grid (`enabled = false`) | 82 | 8.4 / 8.4 % |
| adaptive, `extend = false` | 58–342 | ≈ 8 / 5–9 % |
| fixed | 452 | 0.13 / 0.19 % |
| adaptive (default) | 204 | 0.09 / 0.19 % |

The extent of the mesh decides the lines, not its resolution. An inversion uses the **fixed** mesh: an adaptive mesh
changes with every trial atmosphere, so the objective jumps and the gradient (which holds the mesh fixed) disagrees
with finite differences. Use `interpolation = "cubic"` there as well: linear interpolation puts kinks into the
objective where a column point crosses a mesh height. On the fixed mesh the network's derivatives need no height
cotangent, which keeps the GPU memory of a VJP about three times lower.

## Synthesis

All line physics is prepared once per run: the atoms (Muspel), continuum and Voigt tables, Kurucz line selections and
partition functions. Per window, the sources share one formal solution, so blends (Fe I 6569 in the Hα wing, Si I
8536 near Ca II 8542) add their opacity to the FFNO line's. A Kurucz line of the FFNO transition itself is dropped.

- **Continuum:** one per window, at its central wavelength, from T, nₑ and the EOS's hydrogen (the given atmosphere's,
  when given). The network's populations never enter it.
- **Formal solution:** short characteristics with the source function linear in τ, from the bottom (I = S) up. On a
  log τ axis the optical depth is integrated in ln τ₅₀₀ with χ₅₀₀, not in height, so a step through the transition
  region does not give the cool point's opacity to hot gas. Steps where ln χ or ln η change by more than 1 are split.
- **Line centres:** `line_center = "air"` (the default) puts Hα at 6562.80 Å and Ca II 8542 at 8542.09 Å (air);
  `"atom"` uses the atom file's level energies (+0.16 Å and −0.03 Å from those). Air converts to vacuum with RH's
  formula; synthesis runs in vacuum.
- **Voigt profile:** H and the Faraday-Voigt F (Re and Im of erfcx(a − iv)) from one shared table, cubic Hermite in v and a
  with the exact slopes at its nodes: 5 × 10⁻⁵ accurate, smooth gradients (the linear table before was up to 1 % off in
  line cores and 23 % in the profile's slope, which a weak-field Stokes V follows). Outside the table, the exact value.
- **Broadening:** Doppler widths include vturb in quadrature (vturb is not a network input). Van der Waals
  broadening of Kurucz lines follows RH: ABO with σ and α from the list or the Barklem tables, the list's γ, then
  Unsöld. Linear Stark broadening of hydrogen (`Stark_linear_Sutton`) is Sutton's (1978) half-width converted to
  γ = 4π · 0.425 · a₁ · 0.6 (n_u² − n_l²) nₑ^(2/3) (nₑ in cm⁻³), as in Muspel and MULTI3D; RH's `StarkLinear` leaves out
  the factor 4π · 0.425 = 5.34, which halves its photospheric Hα damping against ours.
- **Resonance lines** (Lyman, Ca II H and K) need partial redistribution, which is not implemented: their cores are
  not reliable. Only Hα and Ca II 8542 have been compared with RH and MULTI3D.

## Zeeman patterns and the hydrogen fine-structure atom

Full-Stokes synthesis and inversion: `stokes` of the observations (or `[physics] stokes`) and `[physics] formal_solver`
([Configuration](configuration.md#physics)); flat and spherical views. The Q/U frames of the views are in
[Views](views.md#polarization-reference-frames).

- **Landé factors** of each line's levels: an atom level's `lande` entry, else LS coupling from the term in its label
  (`2PO` in "CA II 3P6 4P 2PO 3/2", J from g); for Kurucz lines the list's Landé columns (145–154, × 1000), else LS from
  the labels. `zeeman_pattern(line)` gives the π and σ components (strengths, shifts g_u M_u − g_l M_l in units of the
  Larmor shift) in the weak-field Zeeman regime; Paschen–Back is not modelled.
- **Hydrogen** has no LS terms on its n levels. `inputs/atoms/atom.h_fs_tiago2.yaml` splits every n ≤ 5 level of
  `atom.h6_tiago2.yaml` (the FFNO's atom) into its n l j sublevels: energies the parent's plus the NIST fine-structure
  offset, each line's f shared out by the exact hydrogenic component strengths (so Σ g f is the parent's), broadening,
  profiles and wavelengths the parent line's. `FFNOInversion.jl/scripts/build_hydrogen_fine_structure_atom.jl` builds it.
- **Populations:** a sublevel holds g / 2n² of its parent n level's FFNO population (`parent` of each level,
  `parent_atom` of the file), in the opacity, its tangent and its adjoint, before the population limits. Its reference
  centre is the parent line's plus the component's own offset, so `line_center` keeps the fine-structure splitting.
  With every component at the parent's centre the components add up to the parent line. Use the file as the H atom
  of a run (`atom_files`) to synthesize the components.
- **Polarized opacity** (`add_polarized_opacity!`, `zeeman_line`): for FFNO lines and Kurucz LTE lines, the propagation
  matrix terms η_I, η_Q, η_U, η_V, ρ_Q, ρ_U, ρ_V and the emissivities ε_I, ε_Q, ε_U, ε_V, from each component's Voigt and
  Faraday-Voigt profiles and the field's strength, inclination to the ray and azimuth in the Q/U frame (`RayField`,
  Landi Degl'Innocenti & Landolfi 2004, Muspel's convention: V = (φ_r − φ_b) cos γ / 2). At B = 0 η_I and ε_I are the
  scalar χ and η. The continuum stays scalar. A Kurucz line without Landé factors is not split.
- **Polarized formal solution** (`formal_solve_stokes!`, `DELOLinearSolver`, by name `stokes_solver("delo-linear")`):
  DELO-linear (Rees, Murphy & Durrant 1989), the effective source function S − K′I linear in τ, with the scalar
  solver's weights and sub-steps (χ_I and ε_I log-linear, the reduced terms K/χ_I and ε/χ_I linear in between). The
  bottom point enters with the solution for an infinitely deep medium, (1 + K′)⁻¹ ε/χ_I. Without polarization every
  step is the scalar one operation for operation, so Stokes I is the scalar solver's bit for bit; a run without a
  magnetic field gives today's Stokes I exactly and Q = U = V = 0. A `MixedIntensitySynthesizer` with this solver
  synthesizes columns, views and spherical rays (whose mesh carries B as `magnetic`); Zeeman lines (`zeeman_line`)
  are polarized where the atmosphere has a field. Cameras turn the result to their axes with `camera_stokes!`. Nothing
  is allocated per column or ray.
- **DELO-Bezier** (`DELOBezierSolver`, `stokes_solver("delo-bezier")`; de la Cruz Rodríguez & Piskunov 2013, as RH and
  STiC): S − K′I a cubic Bezier in τ over each step, its control points from the derivative at each end, dI/dτ there
  from the transfer equation itself, so that each step solves one 4 × 4 system. The derivatives of K′ and S in τ, and of
  χ_I along the path (whose cubic Bezier gives Δτ), are Steffen's (1990) monotone ones at interior points and one-sided
  at the two ends; there are no sub-steps. The bottom point enters as for DELO-linear. On smooth columns it converges at
  fourth order to the same solution as DELO-linear (second order). Each control point takes its own end's derivative:
  RH's code (bezier_1D.c) pairs the source derivatives with the other end and flips the sign of K̇′₀, which makes it
  first order where K′ varies. Steffen's limiter acts on every term of K′ and S on its own, so a turn of the Q/U frame
  turns the emergent Q/U exactly only up to the limiter (10⁻³ of Q and U in the tests).
- **Derivatives of the Stokes synthesis** (`synthesis_jvp!`, `synthesis_vjp!`, `ray_jvp!`, `ray_vjp!` with a Stokes
  solver). The tangent runs the polarized solver in dual numbers; the pullback is a hand-written adjoint of DELO-linear:
  a forward pass keeps the Stokes vector entering each step, the reverse pass recomputes each step's sub-points and
  solves the transposed 4 × 4 systems (1 + w₃K′)ᵀ. The polarized line terms of FFNO and Kurucz lines are differentiated
  in dual numbers, as their scalar opacities are, with the field's components along the ray's Q/U frame and the ray
  among the variables; their cotangent goes to (Bx, By, Bz) of the columns, or of the spherical mesh (scattered from the
  samples). The tangents agree with finite differences (to 10⁻⁹ for Kurucz lines on rays; FFNO lines are computed in
  Float32, 10⁻⁴), and ⟨ȳ, J v⟩ = ⟨Jᵀȳ, v⟩ to 10⁻¹⁰. At B = 0 the profiles are smooth in the field's components (V
  linear in B∥, Q, U and the change of I quadratic), and the derivatives there are those limits: V has a gradient in
  B∥, so an inversion can start without a field. Nothing is allocated per column or ray.
  DELO-Bezier has its own hand-written pullback: a forward pass keeps each point's χ_I, its path derivative, Δτ and the
  derivatives of K′ and S, and the reverse pass goes back through the steps, then Steffen's derivatives (on the branch
  the forward took), the Δτ's and the path lengths. Steffen's derivative switches branch where one slope crosses
  another, so the synthesis has kinks there: its derivatives are exact between them (finite differences that do not
  straddle one agree to 10⁻⁹), and an inversion meets them as it meets any piecewise-smooth objective. At B = 0 every
  polarized term is zero at every point, a kink of the limiter: V is not linear in the field there. Its tangent and
  pullback take the branch of zero derivatives, a few per cent from the directional derivative; V still has a gradient
  in B∥, and away from B = 0 it is exact. DELO-linear has neither kink.
- **Checked against RH** (the 1.5D Stokes of Mathur et al. 2025, ApJL 987, L39, on a Bifrost enhanced-network
  snapshot): from the same atmosphere, populations and atomic data, Hα and Ca II 8542 I agree to 0.6 % and 2 % (rms)
  and their V amplitudes to 2 % and 1 %. With the default data the Hα wings differ by a few per cent (the linear Stark
  constant above), and the fine-structure atom differs from the paper's 10-level atom by 2 % in the wings (van der
  Waals) and by under 1 % in the core and the polarization. With FFNO populations the weak-field B∥ maps of Hα and
  Ca II 8542 correlate with RH's at 0.995 and 0.984.

## Population limits

Far outside its training data the network can predict impossible populations, e.g. far more hydrogen than ρ holds
in hot dense gas, or an inverted Hα. Thin gas then emits without absorbing. Before each FFNO line's opacity, for H and
Ca II:

- if the total of a species' levels exceeds `ffno_population_limit` × what ρ holds, all levels are scaled down to it
  (MULTI3D solutions reach 1.086 for H and 1.031 for Ca II);
- with `ffno_no_inversion`, the upper level is capped where the line opacity would become negative.

The gradients follow both; the atmosphere file keeps the populations as predicted.

## Observation model and objective

The synthesized spectra are carried onto each instrument's detector: the camera map (flat views) or one ray per subpixel
(spherical geometry), the PSF, the integration over the pixel, and the spectral response at the observed wavelengths
([Views](views.md)). The data term is a χ² over the observations, each with its noise, mask and weight, normalised by the number of active points. The vertical
regularization penalises, per variable, a derivative or a deviation (`types`), the horizontal one differences between
neighbouring columns; both are reported separately.

## Inversion

The parameters are node values on control maps (`control_nx` × `control_ny`, interpolated horizontally to the grid).
With `node_model = "value"` the atmosphere of a trial is the nodes interpolated in depth (monotone cubic Hermite,
constant beyond the end nodes); the start atmosphere only gives the initial node values. With `"correction"` the
nodes carry linear corrections to the start. Points of the full field beyond a bound are held at it. A trial whose
equilibrium fails, or whose network input is not finite, is rejected.

The derivatives are analytic throughout: the formal solution, the line and continuum opacities, the Kurucz LTE
populations and EOS, the population mesh and its extensions, the network (JVP and VJP from the service), the
equilibrium (HSEMHS's tangent and adjoint), the PSF and the regularization. LM applies J v and Jᵀ w without forming
J; L-BFGS uses the gradient. [Solvers, checkpoints and run logs](solvers.md) describes both.

What worked on FAL-C (RH Hα and Ca II 8542 as the observations): the fixed cubic mesh, 10 nodes per variable at
log τ₅₀₀ = −8, −7, −6, −5, −4, −3, −2, −1, 0, 1.5 with T up to 150 kK at the top, both lines together (Hα alone fits
many atmospheres), and a relative `objective_tolerance` of 10⁻⁵ (Δχ² < 10⁻³ at χ² ≈ 100).
