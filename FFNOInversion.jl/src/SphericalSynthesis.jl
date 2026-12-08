"""
The formal solution of spherical views along rays (docs/spherical-geometry/implementation.md §4.2, §6).

A ray, sampled on the mesh atmosphere (`SphericalRays.jl`), becomes an equivalent one-column vertical atmosphere: index
1 is the sample nearest the observer, the height axis is the path coordinate s (descending, so top first, as the
columns are) and vz is the line-of-sight velocity n̂·v. The existing opacity models and `formal_solve!` then run on it
unchanged. Deep rays enter with I = S at the bottom-shell crossing, as columns do; grazing rays cross the whole
atmosphere and enter with I = 0 at the far exit. Masked rays (miss, off-limb) give NaN.
"""

"""
    ray_atmosphere(mesh, w) -> (atmosphere, populations)

The ray of workspace `w` (after `ray_geometry!`) as a one-column vertical `Atmosphere3D`, and its populations
(n, 1, 1, levels), or `nothing`. Positive fields are interpolated in their log, velocities linearly (§6.1); vx = vy = 0
and vz = n̂·v, positive toward the observer.
"""
function ray_atmosphere(m::SphericalMeshAtmosphere, w::RayWorkspace)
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
    m.populations === nothing && return a, nothing
    p = zeros(n, 1, 1, size(m.populations, 4))
    for l in axes(p, 4); sample_log!(@view(p[:, 1, 1, l]), m.log_populations, w, l); end
    a, p
end

"""Incident intensity of a ray class: the source function at the bottom shell (deep), or 0 (grazing)."""
_ray_incident(class::Symbol) = class === :grazing ? 0.0 : nothing

"""Opacity, emissivity and formal solution of one ray atmosphere at `wavelength`. `old` is the population reference
the synthesizer's contributors were built with; it is re-bound to the ray's `p`."""
function _synthesize_ray_column!(out, model::MixedIntensitySynthesizer, a, p, wavelength, incident, old)
    model = old === nothing ? model : _rebind_synthesizer(model, old, p)
    n = nlevels(a.grid); nλ = length(wavelength)
    χ = zeros(n, nλ); η = zeros(n, nλ); work = ColumnWorkspace(Float64, n, nλ)
    for c in model.contributors
        _add_opacity!(χ, η, c.model, wavelength, a, 1, 1, c.populations === nothing ? p : c.populations, work)
    end
    formal_solve!(out, model.solver, χ, η, native_depth(a.grid); incident)
end

"""
    synthesize_ray!(out, model, mesh, box, ray, wavelength; max_step_m, populations=nothing, workspace=RayWorkspace())

Stokes I of `ray` into `out`. `model` is a `MixedIntensitySynthesizer` (then `wavelength` [m] is in vacuum) or the
region setups of `build_synthesis_setup` (then it is the cube's grid, which each region's vacuum grid replaces, as in
`synthesize!`); `populations` is the population reference its contributors were built with (the
mesh's), re-bound to the ray's. Masked rays give NaN.
"""
function synthesize_ray!(out::AbstractVector, model, m::SphericalMeshAtmosphere, box::SphericalBox, r::SolarRay,
                         wavelength::AbstractVector; max_step_m::Real, populations=nothing,
                         workspace::RayWorkspace=RayWorkspace())
    length(out) == length(wavelength) || throw(DimensionMismatch("output and wavelength lengths differ"))
    radii = shell_radii(m.z, box.rsun_m)
    w = ray_geometry!(workspace, box, r, m.z; max_step_m, radii)
    length(w) == 0 && return fill!(out, NaN)
    incident = _ray_incident(ray_class(r.b, radii[1], box.rsun_m, radii[end]))
    a, p = ray_atmosphere(m, w)
    _synthesize_ray_regions!(out, model, a, p, wavelength, incident, populations)
end
_synthesize_ray_regions!(out, model::MixedIntensitySynthesizer, a, p, wavelength, incident, old) =
    _synthesize_ray_column!(out, model, a, p, wavelength, incident, old)
function _synthesize_ray_regions!(out, setups::AbstractVector{<:RegionSynthesisSetup}, a, p, wavelength, incident, old)
    for (setup, range) in zip(setups, _region_ranges(wavelength, setups))
        _synthesize_ray_column!(@view(out[range]), setup.synthesizer, a, p, setup.wavelength_vacuum_m, incident, old)
    end
    out
end
