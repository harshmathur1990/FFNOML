"""
The formal solution of spherical views along rays (docs/views.md).

A ray, sampled on the mesh atmosphere (`SphericalRays.jl`), becomes an equivalent one-column vertical atmosphere: index
1 is the sample nearest the observer, the height axis is the path coordinate s (descending, so top first, as the
columns are) and vz is the line-of-sight velocity n̂·v. The existing opacity models and `formal_solve!` then run on it
unchanged, and so do their tangents and pullbacks (`_mixed_synthesis_column_jvp!`, `_mixed_synthesis_column_vjp!`).
Deep rays enter with I = S at the bottom-shell crossing, as columns do; grazing rays cross the whole atmosphere and
enter with I = 0 at the far exit. Masked rays (miss, off-limb) give NaN.

Every buffer of one ray lives in a `RayColumnWorkspace`, one per task and reused across rays (§7).
"""

"""
    ray_atmosphere(mesh, w) -> (atmosphere, populations)

The ray of workspace `w` (after `ray_geometry!`) as a new one-column vertical `Atmosphere3D`, and its populations
(n, 1, 1, levels), a Dict of them, or `nothing`. Positive fields are interpolated in their log, velocities linearly
(§6.1); vx = vy = 0 and vz = n̂·v, positive toward the observer. For inspection; the synthesis uses
`RayColumnWorkspace`, which allocates nothing per ray.
"""
function ray_atmosphere(m, w::RayWorkspace)
    n = length(w); n >= 2 || throw(ArgumentError("a ray needs at least two samples"))
    column() = zeros(n, 1, 1)
    logfield(f) = f === nothing ? nothing : (out = column(); sample_log!(vec(out), f, w); out)
    vturb = column(); sample_linear!(vec(vturb), m.vturb, w)
    vlos = column(); sample_los_velocity!(vec(vlos), m.vx, m.vy, m.vz, w)
    s = copy(w.samples.s)
    grid = Grid3D(VerticalAxis(:z_m, s), [0.0], [0.0])
    a = Atmosphere3D(grid, logfield(m.log_temperature), column(), column(), vlos, vturb; pgas=logfield(m.log_pgas),
        rho=logfield(m.log_rho), ne=logfield(m.log_ne), z=reshape(s, n, 1, 1), h_neutral=logfield(m.log_h_neutral),
        h_proton=logfield(m.log_h_proton))
    sample(logp) = (p = zeros(n, 1, 1, size(logp, 4));
        for l in axes(p, 4); sample_log!(@view(p[:, 1, 1, l]), logp, w, l); end; p)
    a, _map_populations(sample, m.log_populations)
end

"""Incident intensity of a ray class: the source function at the bottom shell (deep), or 0 (grazing)."""
_ray_incident(class::Symbol) = class === :grazing ? 0.0 : nothing

"""
Tangents or cotangents of the mesh atmosphere's fields in the form rays sample them (§6.1): for the positive fields
δ ln f (tangent) or (ln f)‾ (cotangent), for the velocities, vturb and the magnetic field δf or f̄. Arrays as the mesh's:
(nz, nx, ny), and (nz, nx, ny, levels) per population species; `magnetic` is (Bx, By, Bz), or nothing for a mesh
without a field.
"""
struct SphericalMeshDual{P,M}
    log_temperature::Array{Float64,3}
    vx::Array{Float64,3}
    vy::Array{Float64,3}
    vz::Array{Float64,3}
    vturb::Array{Float64,3}
    log_pgas::Array{Float64,3}
    log_rho::Array{Float64,3}
    log_ne::Array{Float64,3}
    log_populations::P
    magnetic::M
end
SphericalMeshDual(T, vx, vy, vz, vturb, pgas, rho, ne, populations) =
    SphericalMeshDual(T, vx, vy, vz, vturb, pgas, rho, ne, populations, nothing)
"""A zero dual shaped as the mesh `m`."""
function SphericalMeshDual(m)
    z() = zeros(size(m.vx))
    SphericalMeshDual(z(), z(), z(), z(), z(), z(), z(), z(), _map_populations(zero, m.log_populations),
        _mesh_magnetic(m) === nothing ? nothing : (z(), z(), z()))
end
function Base.fill!(d::SphericalMeshDual, v)
    for f in (:log_temperature, :vx, :vy, :vz, :vturb, :log_pgas, :log_rho, :log_ne); fill!(getfield(d, f), v); end
    _map_populations(p -> fill!(p, v), d.log_populations)
    d.magnetic === nothing || foreach(b -> fill!(b, v), d.magnetic)
    d
end

"""
Every buffer one ray needs in synthesis, tangent and pullback, reused across rays (one per task): its samples and
weights, the ray as a one-column atmosphere with its tangent or cotangent and populations, the opacities, the duals and
the opacity kernels' column workspace. The backing vectors are resized to the ray's sample count, which keeps their
capacity, so nothing is allocated once the longest ray and the widest window have been seen; the one-column arrays are
re-wrapped only when the count or the window changes. The atmosphere's grid fixes only the height coordinate and the
vertical view (v_los = vz): the kernels read the ray's path from `z`, never the grid's levels.
"""
mutable struct RayColumnWorkspace
    geometry::RayWorkspace
    n::Int
    nλ::Int
    store::Dict{Symbol,Vector{Float64}}             # backing vectors of the column fields (and :bar_*), opacities, seed
    pstore::Dict{Symbol,Vector{Float64}}            # population backing per species (:_single for one array), and :bar_*
    dual::Vector{Vector{Differential{1}}}           # cj, ej (n × nλ), zj (n), ij (nλ)
    column::ColumnWorkspace{Float64}
    atmosphere::Any                                  # the wrapped one-column Atmosphere3D
    bar::Any                                         # AtmosphereCotangent: the column tangent (JVP) or cotangent (VJP)
    populations::Any                                 # nothing, (n, 1, 1, L) or a Dict of them
    population_bar::Any
    levels::Any                                      # nothing, L, or Dict species => L: the populations' layout
    hydrogen::Bool                                   # the mesh gives neutral hydrogen and protons
    matrices::NTuple{4,Matrix{Float64}}              # χ, η, χ̄ (or χ̇), η̄ (or η̇)
    duals::Tuple{Matrix{Differential{1}},Matrix{Differential{1}},Vector{Differential{1}},Vector{Differential{1}}}
    seed::Array{Float64,4}                           # (nλ, 1, 1, 1): the spectrum's cotangent
    model::Any                                       # the synthesizer given, its population reference, and it re-bound
    model_old::Any
    bound::Any
    bound_to::Any
    contributors::Any                                # Stokes rays: the bound synthesizer's contributors as a tuple, and it
    contributors_of::Any
end
const _RAY_COLUMN_FIELDS = (:temperature, :vx, :vy, :vz, :vturb, :pgas, :rho, :ne, :z, :h_neutral, :h_proton)
const _RAY_BAR_FIELDS = (:temperature, :vx, :vy, :vz, :vturb, :pgas, :rho, :ne, :z, :chi500)
function RayColumnWorkspace()
    D = Differential{1}; e = zeros(0, 0)
    RayColumnWorkspace(RayWorkspace(), 0, 0, Dict{Symbol,Vector{Float64}}(), Dict{Symbol,Vector{Float64}}(),
        [D[] for _ in 1:4], ColumnWorkspace(Float64, 2, 0), nothing, nothing, nothing, nothing, nothing, false, (e, e, e, e),
        (Matrix{D}(undef, 0, 0), Matrix{D}(undef, 0, 0), D[], D[]), zeros(0, 1, 1, 1), nothing, nothing, nothing, nothing,
        (), nothing)
end

_vector!(store, key, n) = resize!(get!(() -> Float64[], store, key), n)
_population_levels(::Nothing) = nothing
_population_levels(p::AbstractArray) = size(p, 4)
_population_levels(p::AbstractDict) = Dict(k => size(v, 4) for (k, v) in p)

# The column workspace's per-level vectors (the opacity kernels' EOS scratch, the pullback's z̄ and intensities).
const _COLUMN_LEVEL_VECTORS = (:weight, :coordinate, :path, :wd, :weight_bar, :z_bar, :intensity_before, :temp, :pgas,
    :ne, :neutral, :protons, :lower, :rho, :xna, :xne)
function _fit_column!(w::ColumnWorkspace, partials::Vector{Float64}, n)
    for f in _COLUMN_LEVEL_VECTORS; resize!(getfield(w, f), n); end
    resize!(w.zj, n); w.partials = reshape(resize!(partials, 17n), 17, n); w.nz = n
    w
end

"""Sizes and wraps the workspace for a ray of `n` samples, `nλ` wavelengths and the populations and hydrogen of the
mesh `m`."""
function _fit!(rw::RayColumnWorkspace, n, nλ, m)
    levels = _population_levels(m.log_populations); hydrogen = m.log_h_neutral !== nothing
    n == rw.n && nλ == rw.nλ && levels == rw.levels && hydrogen == rw.hydrogen && return rw
    s = rw.store; col(key) = reshape(_vector!(s, key, n), n, 1, 1)
    for f in (:vx, :vy); fill!(_vector!(s, f, n), 0.0); end
    T, vx, vy, vz, vturb, pgas, rho, ne, z, hn, hp = (col(f) for f in _RAY_COLUMN_FIELDS)
    rw.atmosphere = Atmosphere3D{Float64,Array{Float64,3},Nothing}(Grid3D(VerticalAxis(:z_m, [1.0, 0.0]), [0.0], [0.0]),
        T, vx, vy, vz, vturb, nothing, pgas, rho, ne, z, nothing, nothing, hydrogen ? hn : nothing, hydrogen ? hp : nothing,
        false, nothing)
    rw.bar = AtmosphereCotangent((col(Symbol(:bar_, f)) for f in _RAY_BAR_FIELDS)..., nothing)
    wrap(key, L) = reshape(_vector!(rw.pstore, key, n * L), n, 1, 1, L)
    rw.populations, rw.population_bar = if levels === nothing
        nothing, nothing
    elseif levels isa Integer
        wrap(:_single, levels), wrap(:bar__single, levels)
    else
        Dict(k => wrap(k, L) for (k, L) in levels), Dict(k => wrap(Symbol(:bar_, k), L) for (k, L) in levels)
    end
    matrix(key) = reshape(_vector!(s, key, n * nλ), n, nλ)
    rw.matrices = (matrix(:chi), matrix(:eta), matrix(:chi_bar), matrix(:eta_bar))
    D = Differential{1}; d = rw.dual
    rw.duals = (reshape(resize!(d[1], n * nλ), n, nλ), reshape(resize!(d[2], n * nλ), n, nλ), resize!(d[3], n),
        resize!(d[4], nλ))
    rw.seed = reshape(_vector!(s, :seed, nλ), nλ, 1, 1, 1)
    _fit_column!(rw.column, _vector!(s, :partials, 17n), n)
    rw.n = n; rw.nλ = nλ; rw.levels = levels; rw.hydrogen = hydrogen; rw.bound = nothing
    rw
end

"""The synthesizer `model`, built on the population reference `old`, re-bound to the workspace's populations."""
function _bound_model(rw::RayColumnWorkspace, model, old)
    (rw.bound === nothing || rw.model !== model || rw.model_old !== old || rw.bound_to !== rw.populations) || return rw.bound
    rw.model = model; rw.model_old = old; rw.bound_to = rw.populations
    rw.bound = old === nothing ? model : _rebind_synthesizer(model, old, rw.populations)
end

"""The mesh `m` (a `SphericalMeshAtmosphere`, or any mesh with its log and linear fields) at the workspace's samples."""
function _sample_ray!(rw::RayColumnWorkspace, m)
    w = rw.geometry; s = rw.store
    sample_log!(s[:temperature], m.log_temperature, w); sample_log!(s[:pgas], m.log_pgas, w)
    sample_log!(s[:rho], m.log_rho, w); sample_log!(s[:ne], m.log_ne, w)
    sample_los_velocity!(s[:vz], m.vx, m.vy, m.vz, w); sample_linear!(s[:vturb], m.vturb, w)
    copyto!(s[:z], w.samples.s)
    if rw.hydrogen
        sample_log!(s[:h_neutral], m.log_h_neutral, w); sample_log!(s[:h_proton], m.log_h_proton, w)
    end
    _sample_populations!(rw, m.log_populations)
    rw
end
_sample_populations!(rw, ::Nothing) = nothing
_sample_populations!(rw, logp::AbstractArray) = _sample_levels!(rw.pstore[:_single], logp, rw.geometry)
function _sample_populations!(rw, logp::AbstractDict)
    for (k, v) in logp; _sample_levels!(rw.pstore[k], v, rw.geometry); end
end
function _sample_levels!(out, logp, w)
    n = length(w)
    for l in axes(logp, 4); sample_log!(view(out, (l-1)*n+1:l*n), logp, w, l); end
end

"""Opacity, emissivity and formal solution of the sampled ray at `wavelength` into `out`."""
function _ray_intensity!(out, rw::RayColumnWorkspace, model::MixedIntensitySynthesizer, wavelength, incident)
    χ, η = rw.matrices; fill!(χ, 0.0); fill!(η, 0.0); a = rw.atmosphere
    for c in model.contributors
        _add_opacity!(χ, η, c.model, wavelength, a, 1, 1, c.populations === nothing ? rw.populations : c.populations,
            rw.column)
    end
    formal_solve!(out, model.solver, χ, η, rw.store[:z]; incident)
end

"""
    ray_trace!(rw, mesh, box, ray, z; max_step_m, radii) -> incident or :masked

The samples of `ray` into the workspace and the incident intensity of its class; `:masked` for miss and off-limb.
"""
function ray_trace!(rw::RayColumnWorkspace, box::SphericalBox, r::SolarRay, z::AbstractVector; max_step_m::Real,
                    radii::AbstractVector=shell_radii(z, box.rsun_m))
    w = ray_geometry!(rw.geometry, box, r, z; max_step_m, radii)
    length(w) == 0 && return :masked
    _ray_incident(ray_class(r.b, radii[1], box.rsun_m, radii[end]))
end

"""
    ray_forward!(out, rw, model, mesh, wavelength, incident; populations=nothing)

Stokes I of the ray traced into `rw` (`ray_trace!`, `localize_ray!` for a work unit's mesh) into `out`, for one
`MixedIntensitySynthesizer` on its vacuum `wavelength`. `populations` is the reference its contributors were built with.
"""
function ray_forward!(out, rw::RayColumnWorkspace, model::MixedIntensitySynthesizer, m, wavelength, incident;
                      populations=nothing)
    _fit!(rw, length(rw.geometry), length(wavelength), m)
    _sample_ray!(rw, m)
    _ray_intensity!(out, rw, _bound_model(rw, model, populations), wavelength, incident)
end

"""
    ray_jvp!(out, rw, model, mesh, tangent, wavelength, incident; populations=nothing)

Tangent of the traced ray's spectrum for the mesh tangent `tangent` (a `SphericalMeshDual` of δ ln f and δf): the
samples' tangents (§6.1 table) through the column tangent of the synthesis. The geometry is fixed: no path tangent.
"""
function ray_jvp!(out, rw::RayColumnWorkspace, model::MixedIntensitySynthesizer, m, t::SphericalMeshDual, wavelength,
                  incident; populations=nothing)
    model.solver isa ScalarFormalSolver || throw(ArgumentError("spherical views need the scalar formal-solver tangent"))
    _fit!(rw, length(rw.geometry), length(wavelength), m); _sample_ray!(rw, m)
    _ray_tangent_samples!(rw, t); d = rw.bar
    p = rw.populations; pd = rw.population_bar; lookup(source) = p === nothing ? nothing : _population_lookup(p, pd, source)
    c, e, cd, ed = rw.matrices; cj, ej, zj, ij = rw.duals
    _mixed_synthesis_column_jvp!(out, _bound_model(rw, model, populations), wavelength, rw.atmosphere, p, d, pd, lookup,
        1, 1, c, e, cd, ed, cj, ej, zj, ij, rw.column; incident)
end
"""The samples' tangents for the mesh tangent `t` into the workspace's column tangent (`rw.bar`) and population tangent."""
function _ray_tangent_samples!(rw::RayColumnWorkspace, t::SphericalMeshDual)
    w = rw.geometry; s = rw.store; _zero_cotangent!(rw.bar)
    sample_log_jvp!(s[:bar_temperature], s[:temperature], t.log_temperature, w)
    sample_log_jvp!(s[:bar_pgas], s[:pgas], t.log_pgas, w); sample_log_jvp!(s[:bar_rho], s[:rho], t.log_rho, w)
    sample_log_jvp!(s[:bar_ne], s[:ne], t.log_ne, w)
    sample_los_velocity_jvp!(s[:bar_vz], t.vx, t.vy, t.vz, w); sample_linear_jvp!(s[:bar_vturb], t.vturb, w)
    _population_jvp!(rw, t.log_populations)
    rw
end
_population_jvp!(rw, ::Nothing) = nothing
_population_jvp!(rw, t::AbstractArray) = _levels_jvp!(rw.pstore[:bar__single], rw.pstore[:_single], t, rw.geometry)
function _population_jvp!(rw, t::AbstractDict)
    for (k, v) in t; _levels_jvp!(rw.pstore[Symbol(:bar_, k)], rw.pstore[k], v, rw.geometry); end
end
function _levels_jvp!(out, values, t, w)
    n = length(w)
    for l in axes(t, 4); r = (l-1)*n+1:l*n; sample_log_jvp!(view(out, r), view(values, r), t, w, l); end
end

"""
    ray_vjp!(bar, rw, model, mesh, seed, wavelength, incident; populations=nothing)

Adds the pullback of the traced ray's spectrum, for its cotangent `seed`, to the mesh cotangent `bar` (a
`SphericalMeshDual` of (ln f)‾ and f̄, indexed as the mesh `m`): the column's pullback, then the samples' cotangents
scattered with the same weights, in sample order (§6.1).
"""
function ray_vjp!(bar::SphericalMeshDual, rw::RayColumnWorkspace, model::MixedIntensitySynthesizer, m, seed, wavelength,
                  incident; populations=nothing)
    model.solver isa ScalarFormalSolver || throw(ArgumentError("spherical views need the scalar formal-solver pullback"))
    _fit!(rw, length(rw.geometry), length(wavelength), m); _sample_ray!(rw, m)
    copyto!(rw.seed, seed)
    ab = rw.bar; _zero_cotangent!(ab); pb = rw.population_bar; pb === nothing || _zero_populations!(pb)
    p = rw.populations; lookup(source) = p === nothing ? nothing : _population_lookup(p, pb, source)
    χ, η, χb, ηb = rw.matrices
    _mixed_synthesis_column_vjp!(ab, pb, lookup, χ, η, χb, ηb, rw.column.z_bar, _bound_model(rw, model, populations),
        rw.atmosphere, p, wavelength, rw.seed, 1, 1, rw.column; incident)
    _ray_cotangent_samples!(bar, rw)
end
"""The samples' cotangents (the workspace's column and population cotangents) scattered into the mesh cotangent `bar`."""
function _ray_cotangent_samples!(bar::SphericalMeshDual, rw::RayColumnWorkspace)
    w = rw.geometry; s = rw.store
    sample_log_vjp!(bar.log_temperature, s[:temperature], s[:bar_temperature], w)
    sample_log_vjp!(bar.log_pgas, s[:pgas], s[:bar_pgas], w); sample_log_vjp!(bar.log_rho, s[:rho], s[:bar_rho], w)
    sample_log_vjp!(bar.log_ne, s[:ne], s[:bar_ne], w)
    sample_los_velocity_vjp!(bar.vx, bar.vy, bar.vz, s[:bar_vz], w); sample_linear_vjp!(bar.vturb, s[:bar_vturb], w)
    _population_vjp!(bar.log_populations, rw)
    bar
end
_population_vjp!(::Nothing, rw) = nothing
_population_vjp!(b::AbstractArray, rw) = _levels_vjp!(b, rw.pstore[:_single], rw.pstore[:bar__single], rw.geometry)
function _population_vjp!(b::AbstractDict, rw)
    for (k, v) in b; _levels_vjp!(v, rw.pstore[k], rw.pstore[Symbol(:bar_, k)], rw.geometry); end
end
function _levels_vjp!(b, values, g, w)
    n = length(w)
    for l in axes(b, 4); r = (l-1)*n+1:l*n; sample_log_vjp!(b, view(values, r), view(g, r), w, l); end
end

"""
    synthesize_ray!(out, model, mesh, box, ray, wavelength; max_step_m, populations=nothing, workspace=RayColumnWorkspace())

Stokes I of `ray` into `out`, or (I, Q, U, V) into an nλ x 4 `out` for a Stokes solver (`ray_forward!`). `model` is a
`MixedIntensitySynthesizer` (then `wavelength` [m] is in vacuum) or the region setups of `build_synthesis_setup` (then it
is the cube's grid, which each region's vacuum grid replaces, as in `synthesize!`); `populations` is the population
reference its contributors were built with (the mesh's), re-bound to the ray's. Masked rays give NaN.
"""
function synthesize_ray!(out::AbstractVecOrMat, model, m::SphericalMeshAtmosphere, box::SphericalBox, r::SolarRay,
                         wavelength::AbstractVector; max_step_m::Real, populations=nothing,
                         workspace::RayColumnWorkspace=RayColumnWorkspace())
    size(out, 1) == length(wavelength) || throw(DimensionMismatch("output and wavelength lengths differ"))
    incident = ray_trace!(workspace, box, r, m.z; max_step_m)
    incident === :masked && return fill!(out, NaN)
    _synthesize_ray_regions!(out, model, workspace, m, wavelength, incident, populations)
end

"""
    synthesize_planar_ray!(out, model, mesh, box, ray::PlanarRay, wavelength; max_step_m, populations=nothing,
                           workspace=RayColumnWorkspace())

`synthesize_ray!` in the planar reference geometry (Phase 6, §12): the same mesh, sampler and solver along the straight
`ray`, which enters with I = S at the bottom, as columns do.
"""
function synthesize_planar_ray!(out::AbstractVecOrMat, model, m::SphericalMeshAtmosphere, box::SphericalBox,
                                p::PlanarRay, wavelength::AbstractVector; max_step_m::Real, populations=nothing,
                                workspace::RayColumnWorkspace=RayColumnWorkspace())
    size(out, 1) == length(wavelength) || throw(DimensionMismatch("output and wavelength lengths differ"))
    planar_ray_geometry!(workspace.geometry, box, p, m.z; max_step_m)
    _synthesize_ray_regions!(out, model, workspace, m, wavelength, nothing, populations)
end
"""
    geometry_difference(model, mesh, box, rays, wavelength; max_step_m, populations=nothing)
        -> (; difference, spherical, planar)

Every ray of `rays` (on-disc `SolarRay`s) synthesised in the spherical geometry and in the planar reference geometry
(`planar_ray`) on the same mesh: the spectra (nλ, nrays) and `difference`, the largest |I_spherical − I_planar| /
|I_planar| over the rays and wavelengths.
"""
function geometry_difference(model, m::SphericalMeshAtmosphere, box::SphericalBox, rays::AbstractVector{SolarRay},
                             wavelength::AbstractVector; max_step_m::Real, populations=nothing)
    nλ = length(wavelength); spherical = zeros(nλ, length(rays)); planar = zeros(nλ, length(rays))
    workspace = RayColumnWorkspace()
    for (i, r) in enumerate(rays)
        synthesize_ray!(view(spherical, :, i), model, m, box, r, wavelength; max_step_m, populations, workspace)
        synthesize_planar_ray!(view(planar, :, i), model, m, box, planar_ray(box, r), wavelength; max_step_m,
            populations, workspace)
    end
    all(isfinite, spherical) || throw(ArgumentError("a ray is masked: compare on-disc rays only"))
    (; difference=maximum(abs.(spherical .- planar) ./ abs.(planar)), spherical, planar)
end

_synthesize_ray_regions!(out, model::MixedIntensitySynthesizer, rw, m, wavelength, incident, old) =
    ray_forward!(out, rw, model, m, wavelength, incident; populations=old)
function _synthesize_ray_regions!(out, setups::AbstractVector{<:RegionSynthesisSetup}, rw, m, wavelength, incident, old)
    for (setup, range) in zip(setups, _region_ranges(wavelength, setups))
        ray_forward!(_region_rows(out, range), rw, setup.synthesizer, m, setup.wavelength_vacuum_m, incident;
            populations=old)
    end
    out
end
_region_rows(out::AbstractVector, range) = @view(out[range])
_region_rows(out::AbstractMatrix, range) = @view(out[range, :])

# Stokes rays: the polarized line terms on the ray's samples, with the field sampled linearly in the frame of each
# sample (`sample_ray_field!`), and `formal_solve_stokes!`; the polarized terms, the field and the derivatives' Stokes
# buffers are the column workspace's (`StokesColumnWork`).

"""The mesh's magnetic field (Bx, By, Bz) in the local box basis, or `nothing`."""
_mesh_magnetic(m) = hasproperty(m, :magnetic) ? m.magnetic : nothing

"""The Stokes buffers of the ray's `n` samples and `nλ` wavelengths."""
_fit_stokes!(rw::RayColumnWorkspace) = _stokes_work!(rw.column.stokes, rw.n, rw.nλ)

"""
    ray_forward!(out::AbstractMatrix, rw, model, mesh, wavelength, incident; populations=nothing)

(I, Q, U, V) of the ray traced into `rw` into `out` (nλ x 4), for a `MixedIntensitySynthesizer` with a Stokes solver.
The Zeeman lines are polarized where the mesh has a magnetic field (`magnetic`, in the local box basis), field-free
otherwise; Q and U are in the ray's frame (the observer's +Tx, +Ty; `stokes_frame`). Allocates nothing for a ray of the
last ray's length.
"""
function ray_forward!(out::AbstractMatrix, rw::RayColumnWorkspace, model::MixedIntensitySynthesizer{<:AbstractStokesSolver},
                      m, wavelength, incident; populations=nothing)
    size(out, 1) == length(wavelength) && size(out, 2) == 4 || throw(DimensionMismatch("Stokes output is not nλ × 4"))
    _fit!(rw, length(rw.geometry), length(wavelength), m)
    _sample_ray!(rw, m)
    s = _fit_stokes!(rw)
    B = _mesh_magnetic(m)
    B === nothing || sample_ray_field!(s.field, B[1], B[2], B[3], rw.geometry)
    _ray_stokes!(out, rw, _bound_model(rw, model, populations), wavelength, incident, B !== nothing)
end
"""The bound synthesizer's contributors as a tuple (`_stokes_column!`), made once per bound synthesizer."""
function _ray_contributors(rw::RayColumnWorkspace, model)
    rw.contributors_of === model || (rw.contributors = Tuple(model.contributors); rw.contributors_of = model)
    rw.contributors
end
_ray_stokes!(out, rw::RayColumnWorkspace, model, wavelength, incident, magnetic) =
    _ray_stokes!(out, rw, model.solver, _ray_contributors(rw, model), rw.matrices[1], rw.matrices[2], rw.column.stokes.P,
        rw.atmosphere, rw.populations, wavelength, incident, magnetic)
function _ray_stokes!(out, rw, solver, contributors::Tuple, χ, η, P, a, populations, wavelength, incident, magnetic)
    fill!(χ, 0.0); fill!(η, 0.0); fill!(P, 0.0)
    _add_stokes_opacities!(χ, η, P, contributors, magnetic, wavelength, a, 1, 1, populations, rw.column.stokes.field,
        rw.column)
    formal_solve_stokes!(out, solver, χ, η, P, rw.store[:z]; incident)
end

function _ray_stokes_vjp!(rw, bound, contributors::Tuple, a, p, ab, pb, wavelength, seed, incident, magnetic)
    χ, η, χb, ηb = rw.matrices
    _stokes_column_vjp!(ab, pb, _PopulationLookup(p, pb), χ, η, χb, ηb, rw.column.z_bar, bound.solver, contributors, a, p,
        wavelength, seed, 1, 1, magnetic, rw.column; incident)
end

"""The field components at the ray's samples along each sample's frame (as `sample_ray_field!` projects them) into
`s.b` and their `RayField`s into `s.field`; with the mesh field's tangent `Bd` ((Bx, By, Bz) or nothing), their tangent
into `s.bd`."""
function _sampled_field!(s::StokesColumnWork, B, Bd, w::RayWorkspace)
    @inbounds for i in 1:length(w)
        e1 = w.e1[i]; e2 = w.e2[i]; n = w.n[i]
        bx = _sample(B[1], w, i); by = _sample(B[2], w, i); bz = _sample(B[3], w, i)
        s.b[1, i] = _component(e1, bx, by, bz); s.b[2, i] = _component(e2, bx, by, bz); s.b[3, i] = _component(n, bx, by, bz)
        if Bd === nothing
            s.bd[1, i] = s.bd[2, i] = s.bd[3, i] = 0.0
        else
            dx = _sample(Bd[1], w, i); dy = _sample(Bd[2], w, i); dz = _sample(Bd[3], w, i)
            s.bd[1, i] = _component(e1, dx, dy, dz); s.bd[2, i] = _component(e2, dx, dy, dz); s.bd[3, i] = _component(n, dx, dy, dz)
        end
    end
    _ray_fields!(s)
end
"""The field components' cotangent `s.bd` at the samples, scattered into the mesh field's cotangent `Bbar`."""
function _sampled_field_vjp!(Bbar, s::StokesColumnWork, w::RayWorkspace)
    @inbounds for i in 1:length(w)
        e1 = w.e1[i]; e2 = w.e2[i]; n = w.n[i]; g1 = s.bd[1, i]; g2 = s.bd[2, i]; g3 = s.bd[3, i]
        for j in 1:3; _scatter!(Bbar[j], w, i, e1[j] * g1 + e2[j] * g2 + n[j] * g3); end
    end
    Bbar
end

"""
    ray_jvp!(out::AbstractMatrix, rw, model, mesh, tangent, wavelength, incident; populations=nothing)

Tangent (nλ × 4) of the traced ray's (I, Q, U, V) for the mesh tangent `tangent`, for a Stokes solver: the samples'
tangents, the field's among them, through the column's Stokes tangent (`_stokes_column_jvp!`).
"""
function ray_jvp!(out::AbstractMatrix, rw::RayColumnWorkspace, model::MixedIntensitySynthesizer{<:AbstractStokesSolver}, m,
                  t::SphericalMeshDual, wavelength, incident; populations=nothing)
    size(out, 1) == length(wavelength) && size(out, 2) == 4 || throw(DimensionMismatch("Stokes output is not nλ × 4"))
    _fit!(rw, length(rw.geometry), length(wavelength), m); _sample_ray!(rw, m); s = _fit_stokes!(rw)
    _ray_tangent_samples!(rw, t)
    B = _mesh_magnetic(m); B === nothing || _sampled_field!(s, B, t.magnetic, rw.geometry)
    bound = _bound_model(rw, model, populations)
    _ray_stokes_jvp!(out, rw, bound, _ray_contributors(rw, bound), rw.atmosphere, rw.populations, rw.bar,
        rw.population_bar, wavelength, incident, B !== nothing)
end
# function barriers: the workspace's atmosphere, (co)tangents and bound synthesizer are untyped
function _ray_stokes_jvp!(out, rw, bound, contributors::Tuple, a, p, d, pd, wavelength, incident, magnetic)
    c, e, cd, ed = rw.matrices; cj, ej, zj, _ = rw.duals
    _stokes_column_jvp!(out, bound.solver, contributors, wavelength, a, p, d, pd, _PopulationLookup(p, pd), 1, 1, c, e, cd,
        ed, cj, ej, zj, magnetic, rw.column; incident)
end

"""
    ray_vjp!(bar, rw, model, mesh, seed::AbstractMatrix, wavelength, incident; populations=nothing)

Adds the pullback of the traced ray's (I, Q, U, V), for its cotangent `seed` (nλ × 4), to the mesh cotangent `bar`, for
a Stokes solver: the column's Stokes pullback (`_stokes_column_vjp!`), then the samples' cotangents, the field's into
`bar.magnetic`.
"""
function ray_vjp!(bar::SphericalMeshDual, rw::RayColumnWorkspace, model::MixedIntensitySynthesizer{<:AbstractStokesSolver},
                  m, seed::AbstractMatrix, wavelength, incident; populations=nothing)
    size(seed, 1) == length(wavelength) && size(seed, 2) == 4 || throw(DimensionMismatch("Stokes cotangent is not nλ × 4"))
    _fit!(rw, length(rw.geometry), length(wavelength), m); _sample_ray!(rw, m); s = _fit_stokes!(rw)
    B = _mesh_magnetic(m); B === nothing || _sampled_field!(s, B, nothing, rw.geometry)
    copyto!(s.out, seed)
    _zero_cotangent!(rw.bar); rw.population_bar === nothing || _zero_populations!(rw.population_bar)
    bound = _bound_model(rw, model, populations)
    _ray_stokes_vjp!(rw, bound, _ray_contributors(rw, bound), rw.atmosphere, rw.populations, rw.bar,
        rw.population_bar, wavelength, s.out, incident, B !== nothing)
    _ray_cotangent_samples!(bar, rw)
    B === nothing || _sampled_field_vjp!(bar.magnetic, s, rw.geometry)
    bar
end
