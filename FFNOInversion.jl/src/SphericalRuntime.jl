"""
Spherical views in a run (docs/views.md): their configuration and FITS pointing, the
mesh atmosphere of every state, the synthesis of their rays as extra intrinsic planes, and their datasets' detector
images, masks and per-ray outputs.

A spherical view is seen only through its datasets' detectors: each detector subpixel launches a ray (§8), and a
dataset's rays carry only its own spectral window. Their measured spectra (after the spectral response) are packed, in
dataset order, into intrinsic planes after the Cartesian views' spectra, on the atmosphere's MPI tiling (a transport
layout, as the camera route's packed output); the observation reads them back as detector images.
"""

# ---------------------------------------------------------------------------------------------------------------------
# Configuration (§9)
# ---------------------------------------------------------------------------------------------------------------------

const _SPHERICAL_KEYS = ("rsun_m", "max_step_m", "max_ray_memory_gib", "work_unit_cells", "box", "reference")
const _SPHERICAL_BOX_KEYS = ("center_hgs_deg", "center_hpc_arcsec", "center_view", "rotation_deg", "nx", "ny")
const _SPHERICAL_VIEW_KEYS = ("name", "geometry", "observer_hgs")
const _SPHERICAL_SPATIAL_KEYS = ("wcs_fits", "wcs_hdu", "wcs", "nx", "ny", "integration_subpixels", "psf", "fwhm_arcsec",
    "fwhm_x_arcsec", "fwhm_y_arcsec", "psf_angle_deg", "aperture_m", "wavelength_m", "airy_radius_lambdad", "psf_file",
    "storage_order")

function _spherical_view(raw)
    unknown = setdiff(collect(keys(raw)), collect(_SPHERICAL_VIEW_KEYS))
    isempty(unknown) || throw(ArgumentError("unknown key(s) in spherical [[views]] $(get(raw, "name", "")): " *
        "$(join(sort(unknown), ", ")) (mu and azimuth follow from the observer and the box)"))
    haskey(raw, "observer_hgs") || return SphericalViewConfig(nothing)
    o = raw["observer_hgs"]; unknown = setdiff(collect(keys(o)), ["lon_deg", "lat_deg", "distance_au", "distance_m"])
    isempty(unknown) || throw(ArgumentError("unknown key(s) in observer_hgs: $(join(sort(unknown), ", "))"))
    haskey(o, "distance_au") == haskey(o, "distance_m") && throw(ArgumentError(
        "observer_hgs needs exactly one of distance_au and distance_m"))
    d = haskey(o, "distance_m") ? Float64(o["distance_m"]) : Float64(o["distance_au"]) * ASTRONOMICAL_UNIT_M
    SphericalViewConfig((Float64(_required(o, "lon_deg")), Float64(_required(o, "lat_deg")), d))
end

"""
`[spherical]` with its optional `[spherical.box]` (the box may come from the initial atmosphere file instead, which
`load_config` reads into `file_box`), and the `[outputs]` keys of the per-sample outputs.
"""
function _spherical_config(raw, spherical_names, outputs=Dict{String,Any}())
    unknown = setdiff(collect(keys(raw)), collect(_SPHERICAL_KEYS))
    isempty(unknown) || throw(ArgumentError("unknown key(s) in [spherical]: $(join(sort(unknown), ", "))"))
    box = get(raw, "box", Dict{String,Any}())
    unknown = setdiff(collect(keys(box)), collect(_SPHERICAL_BOX_KEYS))
    isempty(unknown) || throw(ArgumentError("unknown key(s) in [spherical.box]: $(join(sort(unknown), ", "))"))
    frame, c, view = if isempty(box)
        nothing, (0.0, 0.0), nothing
    else
        haskey(box, "center_hgs_deg") == haskey(box, "center_hpc_arcsec") && throw(ArgumentError(
            "[spherical.box] needs exactly one of center_hgs_deg and center_hpc_arcsec"))
        f = haskey(box, "center_hgs_deg") ? :hgs : :hpc
        x = Float64.(box[f === :hgs ? "center_hgs_deg" : "center_hpc_arcsec"]); length(x) == 2 ||
            throw(ArgumentError("the box centre is two numbers"))
        v = f === :hpc ? String(get(box, "center_view", length(spherical_names) == 1 ? only(spherical_names) : "")) : nothing
        v === nothing || v in spherical_names || throw(ArgumentError(
            "[spherical.box] center_hpc_arcsec is seen from a spherical view: set center_view to one of $(join(spherical_names, ", "))"))
        f, (x[1], x[2]), v
    end
    reference = get(raw, "reference", nothing); reference === nothing || reference in spherical_names || throw(ArgumentError(
        "[spherical] reference = \"$reference\" is not a spherical view ($(join(spherical_names, ", ")))"))
    n(key) = haskey(box, key) ? (Int(box[key]) >= 1 ? Int(box[key]) : throw(ArgumentError("[spherical.box] $key >= 1"))) : nothing
    step = get(raw, "max_step_m", nothing); step === nothing || Float64(step) > 0 || throw(ArgumentError(
        "[spherical] max_step_m must be positive"))
    cells = Int(get(raw, "work_unit_cells", 32)); cells >= 1 || throw(ArgumentError("[spherical] work_unit_cells >= 1"))
    samples = get(outputs, "spherical_samples", false); samples isa Bool || throw(ArgumentError(
        "[outputs] spherical_samples must be true or false"))
    limit = Float64(get(outputs, "max_sample_output_gib", 1.0)); limit > 0 || throw(ArgumentError(
        "[outputs] max_sample_output_gib must be positive"))
    SphericalConfig(Float64(get(raw, "rsun_m", SOLAR_RADIUS_M)), step === nothing ? nothing : Float64(step),
        Float64(get(raw, "max_ray_memory_gib", 64.0)), cells, frame, c, view, Float64(get(box, "rotation_deg", 0.0)),
        n("nx"), n("ny"), nothing, samples, limit, reference)
end

"""The spherical configuration with the box its initial atmosphere file records (§10)."""
_with_file_box(s::SphericalConfig, box) = SphericalConfig(s.rsun_m, s.max_step_m, s.max_ray_memory_gib, s.work_unit_cells,
    s.center_frame, s.center, s.center_view, s.rotation_deg, s.nx, s.ny, box, s.samples, s.max_sample_output_gib, s.reference)

"""
The box of a spherical run's initial atmosphere (§10): an HDF5 file must record it (`spherical_box`, written by
tools/map_to_box.jl and by every spherical run's atmosphere output); a snapshot directory (IRIS, MULTI3D) is placed by
`[spherical.box]` alone. A file without its box is accepted in Cartesian runs only.
"""
function _spherical_file_box(s::SphericalConfig, model_format::Symbol, path::AbstractString)
    if model_format === :hdf5
        isfile(path) || throw(ArgumentError("initial atmosphere file not found: $path"))
        box = read_spherical_box(path)
        box === nothing && throw(ArgumentError("spherical views: the initial atmosphere $path does not record its box " *
            "(group spherical_box); write the atmosphere into the box with tools/map_to_box.jl, which records it"))
        return _with_file_box(s, box)
    end
    s.center_frame === nothing && throw(ArgumentError("spherical views need [spherical.box] (center_hgs_deg or " *
        "center_hpc_arcsec, rotation_deg): a $model_format snapshot does not say where on the Sun it stands"))
    s
end

"""Writes the box into an atmosphere file: the group `spherical_box`, with its centre, rotation, R, dx, dy, nx, ny and
its STG WCS header (§3, §10)."""
function write_spherical_box!(file, box::SphericalBox)
    a = attributes(create_group(file, "spherical_box"))
    a["center_hgs_deg"] = [rad2deg(box.lon), rad2deg(box.lat)]; a["rotation_deg"] = rad2deg(box.rotation)
    a["rsun_m"] = box.rsun_m; a["dx_m"] = box.dx_m; a["dy_m"] = box.dy_m; a["nx"] = box.nx; a["ny"] = box.ny
    for (k, v) in box_wcs_header(box); a[k] = v; end
    a["note"] = "the atmosphere box on the Sun: radial columns on the STG grid of this header"
    file
end
"""The box an atmosphere file records, or nothing."""
function read_spherical_box(file)
    haskey(file, "spherical_box") || return nothing
    a = attributes(file["spherical_box"]); r(k) = read(a[k]); c = r("center_hgs_deg")
    SphericalBox(deg2rad(c[1]), deg2rad(c[2]); rotation=deg2rad(r("rotation_deg")), rsun_m=r("rsun_m"), dx_m=r("dx_m"),
        dy_m=r("dy_m"), nx=r("nx"), ny=r("ny"))
end
read_spherical_box(path::AbstractString) = h5open(read_spherical_box, path, "r")

"""Refuses two descriptions of the box that differ: the centres and axes by more than 1e-9 (unit vectors, about 0.7 m on
the Sun), R, dx and dy by more than 1e-9 relative, nx and ny at all."""
function _check_same_box(a::SphericalBox, b::SphericalBox, what)
    close(x, y) = abs(x - y) <= 1e-9 * max(abs(x), abs(y))
    _norm(_sub(a.c, b.c)) <= 1e-9 && _norm(_sub(a.xc, b.xc)) <= 1e-9 && close(a.rsun_m, b.rsun_m) &&
        close(a.dx_m, b.dx_m) && close(a.dy_m, b.dy_m) && (a.nx, a.ny) == (b.nx, b.ny) || throw(ArgumentError(
        "spherical views: $what differ: centre (lon, lat) = ($(rad2deg(a.lon)), $(rad2deg(a.lat)))° and " *
        "($(rad2deg(b.lon)), $(rad2deg(b.lat)))°, rotation $(rad2deg(a.rotation))° and $(rad2deg(b.rotation))°, " *
        "R $(a.rsun_m) and $(b.rsun_m), dx $(a.dx_m) and $(b.dx_m), dy $(a.dy_m) and $(b.dy_m), " *
        "nx × ny $(a.nx) × $(a.ny) and $(b.nx) × $(b.ny)"))
    a
end

"""Checks a spherical dataset's `spatial` keys (the pointing is a FITS WCS, the PSF in angle)."""
function _check_spherical_dataset(d)
    spatial = get(d, "spatial", Dict{String,Any}())
    unknown = setdiff(collect(keys(spatial)), collect(_SPHERICAL_SPATIAL_KEYS))
    isempty(unknown) || throw(ArgumentError("dataset $(d["name"]) is on a spherical view: unknown spatial key(s) " *
        "$(join(sort(unknown), ", ")) (its pointing is a FITS WCS, wcs_fits or wcs, and its PSF is given in angle)"))
    haskey(spatial, "wcs_fits") || haskey(spatial, "wcs") || throw(ArgumentError(
        "dataset $(d["name"]) is on a spherical view: give its pointing as spatial.wcs_fits (a FITS header) or spatial.wcs"))
    nothing
end

# ---------------------------------------------------------------------------------------------------------------------
# FITS pointing and the observer (§9)
# ---------------------------------------------------------------------------------------------------------------------

"""The header of HDU `hdu` of a FITS file as a Dict (keys upper case); only the header is read."""
function _fits_header(path::AbstractString, hdu::Integer)
    FITSIO.FITS(path, "r") do f
        1 <= hdu <= length(f) || throw(ArgumentError("$path has $(length(f)) HDUs; wcs_hdu = $hdu"))
        h = FITSIO.read_header(f[hdu])
        Dict{String,Any}(uppercase(String(k)) => h[k] for k in keys(h) if !isempty(strip(String(k))) &&
            !(uppercase(String(k)) in ("COMMENT", "HISTORY")))
    end
end

# Tolerances of the agreement between a FITS header and the TOML (§9)
const _WCS_TOLERANCES = Dict("CRVAL" => (:absolute_arcsec, 1e-3), "CRPIX" => (:absolute, 1e-6),
    "CDELT" => (:relative, 1e-9), "CD" => (:relative, 1e-9), "PC" => (:absolute, 1e-9), "CROTA" => (:absolute, 1e-6))

function _agree(key, a, b, unit)
    family = replace(key, r"[0-9_]+$" => "")
    kind, tolerance = get(_WCS_TOLERANCES, family, (:exact, 0.0))
    kind === :exact && return string(a) == string(b)
    x = Float64(a); y = Float64(b)
    kind === :absolute_arcsec ? abs(x - y) * unit / ARCSEC <= tolerance :
        kind === :relative ? abs(x - y) <= tolerance * max(abs(x), abs(y)) : abs(x - y) <= tolerance
end

"""
The pointing header of a spherical dataset: the FITS header (`spatial.wcs_fits`, HDU `wcs_hdu`, default 1) first; the
TOML table `spatial.wcs` fills keys the header lacks and must agree where both give one (CRVAL to 1e-3″, CRPIX to 1e-6
pixel, CDELT and CD to 1e-9 relative, CROTA to 1e-6°, any other key exactly).
"""
function _spherical_pointing(d)
    spatial = get(d, "spatial", Dict{String,Any}()); name = d["name"]
    header = haskey(spatial, "wcs_fits") ? _fits_header(spatial["wcs_fits"], Int(get(spatial, "wcs_hdu", 1))) :
        Dict{String,Any}()
    toml = Dict{String,Any}(uppercase(k) => v for (k, v) in get(spatial, "wcs", Dict{String,Any}()))
    for (k, v) in toml
        if haskey(header, k)
            unit = startswith(k, "CRVAL") ? _header_unit(merge(toml, header), k[end] == '1' ? 1 : 2) : 1.0
            _agree(k, header[k], v, unit) || throw(ArgumentError("dataset $name: the TOML gives $k = $v, its FITS " *
                "header $(header[k]) (beyond the tolerance of §9)"))
        else
            header[k] = v
        end
    end
    header
end

"""
The observer of a spherical view: the TOML's `observer_hgs`, and every dataset header's HGLN_OBS, HGLT_OBS [deg] and
DSUN_OBS [m]; where both give one they must agree (angles to 1e-6°, D to 1e-9 relative). A header with only Carrington
keys (CRLN_OBS, CRLT_OBS) is refused: convert it with tools/observer.py.
"""
function _spherical_observer(name, view::SphericalViewConfig, headers)
    observer = view.observer
    for (dataset, h) in headers
        has = haskey(h, "HGLN_OBS") || haskey(h, "HGLT_OBS") || haskey(h, "DSUN_OBS")
        if !has
            (haskey(h, "CRLN_OBS") || haskey(h, "CRLT_OBS")) && throw(ArgumentError("dataset $dataset: its header gives " *
                "the observer in Carrington coordinates only (CRLN_OBS, CRLT_OBS); write HGLN_OBS, HGLT_OBS and DSUN_OBS " *
                "with tools/observer.py, or give observer_hgs in the view"))
            continue
        end
        all(k -> haskey(h, k), ("HGLN_OBS", "HGLT_OBS", "DSUN_OBS")) || throw(ArgumentError(
            "dataset $dataset: its header gives the observer partly; it needs HGLN_OBS, HGLT_OBS and DSUN_OBS"))
        o = (Float64(h["HGLN_OBS"]), Float64(h["HGLT_OBS"]), Float64(h["DSUN_OBS"]))
        if observer === nothing
            observer = o
        else
            abs(observer[1] - o[1]) <= 1e-6 && abs(observer[2] - o[2]) <= 1e-6 &&
                abs(observer[3] - o[3]) <= 1e-9 * o[3] || throw(ArgumentError("view $name: the observer $(observer) " *
                "(lon_deg, lat_deg, distance_m) differs from dataset $dataset's header $o (beyond 1e-6° or 1e-9 of D)"))
        end
    end
    observer === nothing && throw(ArgumentError("view $name: no observer; give observer_hgs or HGLN_OBS, HGLT_OBS and " *
        "DSUN_OBS in its datasets' FITS headers"))
    SolarObserver(lon_deg=observer[1], lat_deg=observer[2], distance_m=observer[3])
end

"""The detector shape: the TOML's nx, ny, the header's NAXIS1, NAXIS2 (an image HDU) and the observation, which agree."""
function _detector_shape(d, header, observed)
    spatial = get(d, "spatial", Dict{String,Any}()); found = Dict{String,NTuple{2,Int}}()
    haskey(spatial, "nx") && haskey(spatial, "ny") && (found["TOML"] = (Int(spatial["nx"]), Int(spatial["ny"])))
    get(header, "NAXIS", 0) == 2 && (found["FITS"] = (Int(header["NAXIS1"]), Int(header["NAXIS2"])))
    observed === nothing || (found["observation"] = observed)
    isempty(found) && throw(ArgumentError("dataset $(d["name"]): no detector shape (spatial nx, ny, an image HDU, or the observation)"))
    length(unique(values(found))) == 1 || throw(DimensionMismatch("dataset $(d["name"]): detector shapes differ: $found"))
    first(values(found))
end

"""
The PSF of a spherical dataset on its subpixel grid, through `camera_psf` (§8): angles are carried to metres at the
observer distance D, where `camera_psf` sees the same kernel as a Cartesian dataset of pixel_arcsec at that distance.
"""
function _spherical_psf(d, pixel_rad, k, D)
    spatial = get(d, "spatial", Dict{String,Any}()); typ = String(get(spatial, "psf", "none"))
    m(x) = Float64(x) * ARCSEC * D
    raw = Dict{String,Any}("psf" => typ)
    if typ == "gaussian"
        haskey(spatial, "fwhm_arcsec") && (raw["fwhm_m"] = m(spatial["fwhm_arcsec"]))
        haskey(spatial, "fwhm_x_arcsec") && (raw["fwhm_x_m"] = m(spatial["fwhm_x_arcsec"]))
        haskey(spatial, "fwhm_y_arcsec") && (raw["fwhm_y_m"] = m(spatial["fwhm_y_arcsec"]))
        haskey(spatial, "psf_angle_deg") && (raw["psf_angle_deg"] = spatial["psf_angle_deg"])
    elseif typ == "airy"
        for key in ("aperture_m", "wavelength_m", "airy_radius_lambdad"); haskey(spatial, key) && (raw[key] = spatial[key]); end
        raw["observer_distance_m"] = D
    elseif typ == "file"
        raw["psf_file"] = spatial["psf_file"]; raw["storage_order"] = get(spatial, "storage_order", "python")
    end
    camera_psf(raw, pixel_rad * D / k)
end

# ---------------------------------------------------------------------------------------------------------------------
# The mesh atmosphere of a state (§5)
# ---------------------------------------------------------------------------------------------------------------------

"""This rank's columns of a native height grid (`LocalColumns`), checked positive where rays read logs on every rank
alike (collective)."""
function _local_columns(m, a, p)
    a.pgas === nothing || a.rho === nothing || a.ne === nothing ? throw(ArgumentError(
        "spherical views need the atmosphere's pgas, rho and ne")) : nothing
    cols = LocalColumns(a, p, m.distributed.tile)
    bad = any(lg && !all(>(0), f) for (f, lg) in cols.fields)
    allreduce_max(bad ? 1 : 0, m.context) == 0 || throw(ArgumentError(
        "spherical views: temperature, pgas, rho, ne, hydrogen and populations must be positive for log interpolation"))
    cols
end

"""The (species, distributed model) pairs of a population backend, in species order."""
_population_backends(b::CompositeDistributedPopulationModel) = [(k, b.models[k]) for k in sort!(collect(keys(b.models)); by=string)]
_population_backends(b) = [(nothing, b)]

"""The population mesh of every species' model (all share one mesh), or nothing when the populations are on the native
grid (a shared height grid without [population.mesh])."""
function _spherical_mesh_model(backend)
    meshes = [b isa RootDistributedPopulationModel ? b.mesh : nothing for (_, b) in _population_backends(backend)]
    all(isnothing, meshes) && return nothing
    any(isnothing, meshes) && throw(ArgumentError("spherical views: every species' populations must come from the " *
        "population mesh (given populations on columns are not supported)"))
    m = first(meshes)
    all(x -> x.mesh == m.mesh, meshes) || throw(ArgumentError("spherical views: the species' population meshes differ"))
    m.adaptive === nothing || throw(ArgumentError("spherical views need a fixed population mesh ([population.mesh] " *
        "refinement = \"fixed\"); an adaptive mesh changes with the state"))
    m
end

"""The spherical views' mesh: the population models' (`_spherical_mesh_model`), or, when no species is predicted (no
FFNO line), the configured `[population.mesh]` itself, built for its features alone."""
function _spherical_mesh(config, backend)
    isempty(_population_backends(backend)) || return _spherical_mesh_model(backend)
    options = population_mesh_options(config)
    options === nothing && return nothing
    m = wrap_population_mesh(MeshFeaturesOnly(), options; log=false)
    m.adaptive === nothing || throw(ArgumentError("spherical views need a fixed population mesh ([population.mesh] " *
        "refinement = \"fixed\"); an adaptive mesh changes with the state"))
    m
end

"""
The global mesh atmosphere of the current state on the root (collective; `nothing` elsewhere). With the population mesh
every rank builds its own columns' mesh fields (the FFNO features, vturb held, P from the EOS), the root gathers them,
checks them against the features the populations were predicted from, and takes those mesh populations. On a shared
native height grid without the mesh, the atmosphere and populations are gathered as they are.
"""
function _spherical_state_mesh!(s, a, p)
    ctx = s.context; tile = s.distributed.tile; root = isroot(ctx); model = s.mesh_model
    if model === nothing
        ga = gather_atmosphere(s.distributed, ctx); gp = _gather_populations(p, s.distributed, ctx)
        return root ? spherical_mesh_atmosphere(ga, gp) : nothing
    end
    a.h_neutral === nothing && a.h_proton === nothing || throw(ArgumentError(_SPHERICAL_HYDROGEN_REFUSAL))
    f = s.features = _mesh_features(model, a); held = _mesh_held(model, a); nm = length(model.mesh); _, lx, ly = size(a.temperature)
    local_fields = s.local_fields; outside = Threads.Atomic{Int}(0)
    Threads.@threads for I in CartesianIndices((lx, ly))
        x, y = Tuple(I)
        for k in 1:nm
            for c in 1:6; local_fields[c, k, x, y] = f[c, k, x, y]; end
            local_fields[7, k, x, y] = held[1, k, x, y]
            local_fields[8, k, x, y] = try
                exp(_mesh_pressure(model.eos, log(f[1, k, x, y]), f[6, k, x, y] * _LN10)[1])
            catch e
                e isa NonFiniteFeaturesError || rethrow()
                Threads.atomic_add!(outside, 1); NaN
            end
            for c in 2:size(held, 1); local_fields[7+c, k, x, y] = held[c, k, x, y]; end     # Bx, By, Bz
        end
    end
    # an infeasible trial, decided identically on every rank; no mesh atmosphere is left for the state
    n = allreduce_sum(outside[], ctx)
    n > 0 && (s.fingerprint = NaN; throw(NonFiniteFeaturesError("spherical mesh: $n mesh points outside the EOS table")))
    gather_field!(s.global_fields, local_fields, tile, ctx, s.scratch; tag=2201)
    root || return nothing
    g = s.global_fields; nx = size(g, 3); ny = size(g, 4)
    pops = Dict{Symbol,Array{Float64,4}}()
    for (species, b) in _population_backends(s.populations)
        rm = b.root_model
        rm.last_features !== nothing && size(rm.last_features) == (6, nm, nx, ny) &&
            all(rm.last_features[c, k, x, y] == g[c, k, x, y] for c in 1:6, k in 1:nm, x in 1:nx, y in 1:ny) ||
            throw(ArgumentError("spherical views: the mesh populations were predicted from other features than this " *
                "state's (the population stage must run before the synthesis)"))
        pops[species === nothing ? :_single : species] = _ascending(Float64.(rm.last_populations))
    end
    up(c) = reverse(g[c, :, :, :]; dims=1)
    populations = p isa AbstractDict ? pops : only(values(pops))
    SphericalMeshAtmosphere(reverse(Float64.(model.mesh)), up(1), up(2), up(3), up(4), up(7), up(8), exp10.(up(6)),
        exp10.(up(5)); magnetic=size(g, 1) > 8 ? (up(9), up(10), up(11)) : nothing, populations)
end

# ---------------------------------------------------------------------------------------------------------------------
# The synthesizer: Cartesian views, then the spherical views' rays as packed intrinsic planes
# ---------------------------------------------------------------------------------------------------------------------

"""
The run's synthesis with spherical views: `inner` (the Cartesian views: the base synthesizer or a
`MultiViewSynthesizer`) fills the first `planes` intrinsic planes, then every spherical view's engine synthesises its
rays on the mesh atmosphere of the state, and their measured spectra are packed into the remaining planes (dataset
order, each dataset's (measured, rays) column-major; `offsets[k][d]` is where engine k's detector d starts).
"""
mutable struct SphericalViewsSynthesizer{S} <: AbstractSynthesizer
    inner::S
    planes::Int
    engines::Vector{SphericalViewEngine}
    offsets::Vector{Vector{Int}}
    total::Int
    populations::Any
    mesh_model::Any
    distributed::Any
    context::ParallelContext
    measured::Vector{Vector{Matrix{Float64}}}   # root: per engine, per detector
    packed::Array{Float64,4}                    # root: the global packed planes (P, Stokes, nx, ny)
    local_packed::Array{Float64,4}              # this rank's tile of them
    local_fields::Array{Float64,4}              # (8, nmesh, lx, ly): T, vx, vy, vz, log10 nₑ, log10 ρ, vturb, P; and B (11)
    global_fields::Array{Float64,4}             # root: the same on the whole box
    scratch::Vector{Float64}
    inner_cube::Any
    mesh::Any                                    # root: the mesh atmosphere of the last synthesis
    fingerprint::Float64                         # of the state `mesh` belongs to (`_ray_fingerprint`)
    features::Any                                # this rank's mesh features of that state (population mesh), reused by
                                                 # its tangent and pullback
    duals::Any                                   # root: two `SphericalMeshDual`s of the box (made on first use)
    spectra_dot::Any                             # root: the rays' spectra tangents or cotangents, shaped as `measured`
    tangent_count::Dict{Any,Int}                 # root: per species, the population JVP whose mesh tangent was used
end
supports_analytic_derivatives(m::SphericalViewsSynthesizer) = m.mesh_model !== nothing &&
    supports_analytic_derivatives(m.inner) && all(supports_analytic_derivatives(ds.model) for e in m.engines for ds in e.datasets)

"""Plane, Stokes position, x and y of value q (1-based) of packed planes (P, S, nx, ny), column-major."""
@inline function _packed_index(q, P, S, nx)
    i = q - 1; (i % P + 1, (i ÷ P) % S + 1, (i ÷ (P * S)) % nx + 1, i ÷ (P * S * nx) + 1)
end

function synthesize!(cube::SpectralCube, m::SphericalViewsSynthesizer, redistribution, a, p, cache=nothing)
    if m.inner_cube === nothing || parent(m.inner_cube.data) !== cube.data
        m.inner_cube = SpectralCube(view(cube.data, 1:m.planes, :, :, :), cube.wavelength_m[1:m.planes], cube.stokes)
    end
    t_inner = @elapsed synthesize!(m.inner_cube, m.inner, redistribution, a, p, cache)
    # on a native height grid each rank's own columns go straight to the ranks whose units read them; the root's mesh
    # atmosphere is built only when something asks for it (`_state_mesh!`, the per-sample outputs)
    t_mesh = @elapsed (source = if m.mesh_model === nothing
        m.mesh = nothing; m.fingerprint = NaN; _local_columns(m, a, p)
    else
        m.mesh = _spherical_state_mesh!(m, a, p); m.fingerprint = _ray_fingerprint(m, a, p); m.mesh
    end)
    for (k, e) in enumerate(m.engines); spherical_forward!(m.measured[k], e, source, p); end
    t_write = @elapsed _write_packed!(view(cube.data, m.planes+1:size(cube.data, 1), :, :, :), m, m.measured; tag=2202)
    # the stages' seconds: on the root, and the rays' slowest and mean rank (their spread is the load balance)
    rays = [e.timing[:rays] for e in m.engines]; ctx = m.context
    slowest = [allreduce_max(r, ctx) for r in rays]; mean = [allreduce_sum(r, ctx) / ctx.size for r in rays]
    _log_line(ctx, "SPHERICAL timing seconds: normal view $(round(t_inner; digits=2)), mesh $(round(t_mesh; digits=2)), " *
        join(("view $k send $(round(e.timing[:send]; digits=2)) rays (root $(round(rays[k]; digits=2)), slowest " *
              "$(round(slowest[k]; digits=2)), mean $(round(mean[k]; digits=2))) gather $(round(e.timing[:gather]; digits=2))"
              for (k, e) in enumerate(m.engines)), ", ") * ", packed $(round(t_write; digits=2))")
    cube
end

"""Every engine's spectra (root: per engine, per detector) packed into the planes, and this rank's tile of them into
`out` (collective)."""
function _write_packed!(out, m::SphericalViewsSynthesizer, spectra; tag::Int)
    root = isroot(m.context)
    if root
        P, S, nx = size(m.packed, 1), size(m.packed, 2), size(m.packed, 3); fill!(m.packed, 0.0)
        for (k, s) in enumerate(spectra), (d, x) in enumerate(s)
            o = m.offsets[k][d]
            Threads.@threads for j in eachindex(x)
                l, c, i, jj = _packed_index(o + j, P, S, nx); @inbounds m.packed[l, c, i, jj] = x[j]
            end
        end
    end
    distribute_field!(m.local_packed, root ? m.packed : nothing, m.distributed.tile, m.context, m.scratch; tag)
    out .= m.local_packed
end

"""The transpose of `_write_packed!`: this rank's tile `seed` of the planes gathered, and unpacked on the root into
`spectra` (per engine, per detector) (collective)."""
function _read_packed!(spectra, m::SphericalViewsSynthesizer, seed; tag::Int)
    root = isroot(m.context); m.local_packed .= seed
    gather_field!(root ? m.packed : m.local_packed, m.local_packed, m.distributed.tile, m.context, m.scratch; tag)
    root || return spectra
    P, S, nx = size(m.packed, 1), size(m.packed, 2), size(m.packed, 3)
    for (k, s) in enumerate(spectra), (d, x) in enumerate(s)
        o = m.offsets[k][d]
        for j in eachindex(x); l, c, i, jj = _packed_index(o + j, P, S, nx); x[j] = m.packed[l, c, i, jj]; end
    end
    spectra
end

# ---------------------------------------------------------------------------------------------------------------------
# Derivatives (Phase 7): the column tangent onto the mesh atmosphere, through the rays, and back
# ---------------------------------------------------------------------------------------------------------------------

const _SPHERICAL_NATIVE_DERIVATIVES = "inversions with spherical views need the population mesh: the derivatives of a " *
    "native height grid's mesh atmosphere are not implemented (inversions run FFNO on the fixed population mesh)"

"""The mesh atmosphere of the state (a, p): the last synthesis's, or built again when the state has changed since."""
function _state_mesh!(m::SphericalViewsSynthesizer, a, p)
    f = _ray_fingerprint(m, a, p)
    f == m.fingerprint || (m.mesh = _spherical_state_mesh!(m, a, p); m.fingerprint = f)
    m.mesh
end

"""The root's derivative buffers: two duals of the box's mesh and the rays' spectra tangents (made on first use)."""
function _derivative_buffers!(m::SphericalViewsSynthesizer)
    if m.duals === nothing
        m.duals = (SphericalMeshDual(m.mesh), SphericalMeshDual(m.mesh))
        m.spectra_dot = [[zero(x) for x in s] for s in m.measured]
    end
    m.duals
end

"""The columns of this rank: (x, y) for every column of the local tile, one task each."""
_local_columns(a) = CartesianIndices((size(a.temperature, 2), size(a.temperature, 3)))

const _DUAL_ROWS = (:log_temperature, :vx, :vy, :vz, :log_ne, :log_rho, :vturb, :log_pgas)

"""
The tangent of the state's mesh atmosphere for the column tangent `d` (collective; on the root a `SphericalMeshDual` of
δ ln f and δf, `nothing` elsewhere). Every rank carries its columns' tangents onto the mesh as the forward builds the
mesh: the FFNO features with the heights' tangent, vturb held, δ ln P = ∂ln P/∂ln T δ ln T + ∂ln P/∂ln ρ δ ln ρ from
the EOS. The root gathers them and takes the mesh populations' tangent that the population JVP of this direction kept
(`MeshPopulationModel.mesh_tangent`), so that the FFNO's JVP runs once for every view.
"""
function _spherical_mesh_tangent!(m::SphericalViewsSynthesizer, a, d)
    model = m.mesh_model; ctx = m.context; root = isroot(ctx)
    model === nothing && throw(ArgumentError(_SPHERICAL_NATIVE_DERIVATIVES))
    f = m.features; fd = _feature_tangent(a, d); nm = length(model.mesh); out = m.local_fields   # (`_state_mesh!` first)
    Threads.@threads for I in _local_columns(a)
        x, y = Tuple(I); zd = Float64.(@view d.z[:, x, y]); fm = zeros(6, nm)
        _mesh_column_geometry_jvp!(fm, model, a, x, y, @view(f[:, :, x, y]), @view(fd[:, :, x, y]), zd)
        v = _held_column_variables(a, x, y); vd = zeros(size(v)); vd[1, :] .= @view d.vturb[:, x, y]
        if size(v, 1) == 4      # held B: its tangent (none when the direction has no field component)
            B = d.magnetic_field
            B === nothing || (vd[2, :] .= @view(B.Bx[:, x, y]); vd[3, :] .= @view(B.By[:, x, y]); vd[4, :] .= @view(B.Bz[:, x, y]))
        end
        held = zeros(size(v, 1), nm); _mesh_column_held_jvp!(held, model, Float64.(@view a.z[:, x, y]), v, vd, zd)
        for k in 1:nm
            _, pT, pr = _mesh_pressure(model.eos, log(f[1, k, x, y]), f[6, k, x, y] * _LN10)
            lnT = fm[1, k] / f[1, k, x, y]; lnrho = _LN10 * fm[6, k]
            out[1, k, x, y] = lnT; out[2, k, x, y] = fm[2, k]; out[3, k, x, y] = fm[3, k]; out[4, k, x, y] = fm[4, k]
            out[5, k, x, y] = _LN10 * fm[5, k]; out[6, k, x, y] = lnrho; out[7, k, x, y] = held[1, k]
            out[8, k, x, y] = pT * lnT + pr * lnrho
            for i in 2:size(held, 1); out[7+i, k, x, y] = held[i, k]; end         # rows 9-11: B
        end
    end
    gather_field!(m.global_fields, out, m.distributed.tile, ctx, m.scratch; tag=2203)
    root || return nothing
    t = first(_derivative_buffers!(m)); g = m.global_fields
    for (c, name) in enumerate(_DUAL_ROWS); getfield(t, name) .= reverse(view(g, c, :, :, :); dims=1); end
    t.magnetic === nothing || for i in 1:3; t.magnetic[i] .= reverse(view(g, 8 + i, :, :, :); dims=1); end
    for (species, b) in _population_backends(m.populations)
        rm = b.root_model
        rm.mesh_tangent_count > get(m.tangent_count, species, 0) || throw(ArgumentError("spherical views: the mesh " *
            "populations have no tangent for this direction (the population JVP must run before the synthesis JVP)"))
        m.tangent_count[species] = rm.mesh_tangent_count
        dst = t.log_populations isa AbstractDict ? t.log_populations[species] : t.log_populations
        dst .= _ascending(rm.mesh_tangent ./ rm.last_populations)
    end
    t
end

"""
The pullback of `_spherical_mesh_tangent!` (collective): the cotangent `bar` of the mesh atmosphere (root, (ln f)‾ and
f̄) onto the columns, added to the column cotangent `cb`. The mesh populations' share goes to the population model
(`MeshPopulationModel.mesh_population_bar`), whose VJP adds it to its own before the FFNO's, so that the FFNO's VJP runs
once for every view; the fields' share is distributed and carried down every rank's columns.
"""
function _spherical_mesh_pullback!(cb::AtmosphereCotangent, m::SphericalViewsSynthesizer, a, bar)
    model = m.mesh_model; ctx = m.context; root = isroot(ctx)
    model === nothing && throw(ArgumentError(_SPHERICAL_NATIVE_DERIVATIVES))
    if root
        for (species, b) in _population_backends(m.populations)
            rm = b.root_model; lp = bar.log_populations isa AbstractDict ? bar.log_populations[species] : bar.log_populations
            # the request key of the state's features (the population VJP of this same product checks it)
            rm.mesh_population_bar = (rm.last_version, _ascending(lp) ./ rm.last_populations)
        end
        g = m.global_fields
        for (c, name) in enumerate(_DUAL_ROWS); g[c, :, :, :] .= reverse(getfield(bar, name); dims=1); end
        bar.magnetic === nothing || for i in 1:3; g[8+i, :, :, :] .= reverse(bar.magnetic[i]; dims=1); end
    end
    distribute_field!(m.local_fields, root ? m.global_fields : nothing, m.distributed.tile, ctx, m.scratch; tag=2205)
    r = m.local_fields; f = m.features; nm = length(model.mesh)                                   # (`_state_mesh!` first)
    feature_bar = zeros(6, size(a.temperature)...); z_bar = zeros(size(a.temperature)); vturb_bar = zero(z_bar)
    nz, lx, ly = size(a.temperature); C = a.magnetic_field === nothing ? 1 : 4     # held: vturb (and B)
    # one scratch per task, reused across its columns: the held cotangent, vturb's and B's
    _each_index(lx * ly, () -> (col=ColumnVJPScratch(model, nz), fb=zeros(6, nm), v=zeros(C, nz), hb=zeros(C, nm),
                                vb=zeros(C, nz), zc=zeros(nz)); chunk=1) do s, i
        x = mod1(i, lx); y = cld(i, lx); fb = s.fb
        for k in 1:nm
            _, pT, pr = _mesh_pressure(model.eos, log(f[1, k, x, y]), f[6, k, x, y] * _LN10)
            lnT = r[1, k, x, y] + pT * r[8, k, x, y]; lnrho = r[6, k, x, y] + pr * r[8, k, x, y]
            fb[1, k] = lnT / f[1, k, x, y]; fb[2, k] = r[2, k, x, y]; fb[3, k] = r[3, k, x, y]; fb[4, k] = r[4, k, x, y]
            fb[5, k] = _LN10 * r[5, k, x, y]; fb[6, k] = _LN10 * lnrho
        end
        _mesh_column_vjp!(@view(feature_bar[:, :, x, y]), @view(z_bar[:, x, y]), model, a, x, y, @view(f[:, :, x, y]), fb,
            s.col)
        v = _held_column_variables!(s.v, a, x, y); hb = s.hb; hb[1, :] .= @view r[7, :, x, y]
        for i in 2:C; hb[i, :] .= @view r[7+i, :, x, y]; end
        vb = fill!(s.vb, 0.0); zc = s.zc; zc .= @view a.z[:, x, y]
        _mesh_column_held_vjp!(vb, @view(z_bar[:, x, y]), model, zc, v, hb)
        vturb_bar[:, x, y] .= @view vb[1, :]
        if C == 4       # each column its own cells of the field's cotangent
            cb.magnetic_field.Bx[:, x, y] .+= @view vb[2, :]; cb.magnetic_field.By[:, x, y] .+= @view vb[3, :]
            cb.magnetic_field.Bz[:, x, y] .+= @view vb[4, :]
        end
    end
    _features_to_atmosphere_vjp!(cb, feature_bar, z_bar, a); cb.vturb .+= vturb_bar
    cb
end

function synthesis_jvp!(output, m::SphericalViewsSynthesizer, a, p, d, pd, wavelength; stokes=nothing)
    P = m.planes
    synthesis_jvp!(view(output, 1:P, :, :, :), m.inner, a, p, d, pd, wavelength[1:P]; stokes)
    mesh = _state_mesh!(m, a, p); t = _spherical_mesh_tangent!(m, a, d)
    spectra = isroot(m.context) ? m.spectra_dot : [Matrix{Float64}[] for _ in m.engines]
    for (k, e) in enumerate(m.engines); spherical_jvp!(spectra[k], e, mesh, t, p); end
    _write_packed!(view(output, P+1:size(output, 1), :, :, :), m, spectra; tag=2206)
    output
end

function synthesis_vjp!(bar::AtmosphereCotangent, m::SphericalViewsSynthesizer, redistribution, a, p, intrinsic, seed,
                        cache=nothing; population_bar=_population_bar(p))
    P = m.planes; root = isroot(m.context)
    inner = SpectralCube(view(intrinsic.data, 1:P, :, :, :), intrinsic.wavelength_m[1:P], intrinsic.stokes)
    population_bar = synthesis_vjp!(bar, m.inner, redistribution, a, p, inner, view(seed, 1:P, :, :, :), cache;
        population_bar)
    mesh = _state_mesh!(m, a, p)
    total, scratch = root ? _derivative_buffers!(m) : (nothing, nothing)
    spectra = root ? m.spectra_dot : [Matrix{Float64}[] for _ in m.engines]
    _read_packed!(spectra, m, view(seed, P+1:size(seed, 1), :, :, :); tag=2207)
    root && fill!(total, 0.0)
    for (k, e) in enumerate(m.engines)
        spherical_vjp!(scratch, e, mesh, spectra[k], p)
        root && _add_dual!(total, scratch)
    end
    _spherical_mesh_pullback!(bar, m, a, total)
    population_bar
end

"""`a .+= b` for two `SphericalMeshDual`s of one mesh."""
function _add_dual!(a::SphericalMeshDual, b::SphericalMeshDual)
    for f in _DUAL_ROWS; getfield(a, f) .+= getfield(b, f); end
    a.magnetic === nothing || foreach((x, y) -> x .+= y, a.magnetic, b.magnetic)
    if a.log_populations isa AbstractDict
        for (k, v) in a.log_populations; v .+= b.log_populations[k]; end
    elseif a.log_populations !== nothing
        a.log_populations .+= b.log_populations
    end
    a
end

# ---------------------------------------------------------------------------------------------------------------------
# Datasets: detector images from the packed planes (§8)
# ---------------------------------------------------------------------------------------------------------------------

"""
A spherical dataset of the camera operator: its rays' measured spectra start at value `offset + 1` of the packed planes
(which begin at intrinsic plane `first_plane`), and `op` makes them a detector image with its masks. `view_index` is
into the run's view names; `tx`, `ty` are the pixel centres' HPC coordinates [rad] (nx × ny).
"""
struct SphericalCameraDataset <: AbstractCameraDataset
    name::String
    view_index::Int
    first_plane::Int
    planes::Int
    offset::Int
    op::SphericalDetectorImage
    measured_m::Vector{Float64}
    spectra::Matrix{Float64}
    view::SphericalView
    detector::Int
    table::RayTable
    stokes::StokesSet
    turn::NTuple{4,Float64}       # Q and U from the rays' axes (+Tx, +Ty) to the detector's (`detector_stokes_matrix`)
    seed::Array{Float64,4}        # the adjoint's detector cotangent, turned back
    spectral::Tuple               # the rays' synthesis wavelengths, spectral response, output scale and Stokes (a checkpoint's)
end
_dataset_shape(d::SphericalCameraDataset) = (length(d.measured_m), size(d.op.image, 1) ÷ length(d.measured_m),
    d.op.detector.nx, d.op.detector.ny)
_detector_coverage(d::SphericalCameraDataset) = d.op.validity
_dataset_valid(d::SphericalCameraDataset) = .!d.op.mask
_dataset_bytes(d::SphericalCameraDataset) = sizeof(d.spectra) + sizeof(d.op.fine) + sizeof(d.op.psf) + sizeof(d.op.image) + sizeof(d.seed)
"""What a checkpoint must match of a spherical dataset: its place in the planes, PSF, wavelengths and spectral response,
pointing, box and the detector's masked pixels."""
_dataset_signature(d::SphericalCameraDataset) = (d.name, d.view_index, d.first_plane, d.planes, d.offset, d.op.kernel,
    d.measured_m, d.op.detector.wcs, d.op.detector.nx, d.op.detector.ny, d.op.detector.integration, d.view.observer,
    d.view.box, d.view.z, d.view.max_step_m, d.spectral, d.op.mask)

"""A spherical dataset away from the root, where the camera operator does not run: its name, view and image shape."""
struct SphericalDatasetShape <: AbstractCameraDataset
    name::String
    view_index::Int
    shape::NTuple{4,Int}
end
_dataset_shape(d::SphericalDatasetShape) = d.shape
_dataset_bytes(d::SphericalDatasetShape) = 0

# Q and U leave the rays on the observer's helioprojective axes and are turned to the detector's after the image
# operator, which acts on each parameter alone.
# the detector image holds every Stokes component's measured samples one after the other along its first axis, as the
# rays' spectra do: (measured × S, 1, nx, ny) is the image (measured, S, nx, ny) in memory
function _dataset_forward!(d::SphericalCameraDataset, input)
    S = size(input, 2); nx = size(input, 3); s = d.spectra
    @inbounds for q in eachindex(s)
        l, c, i, j = _packed_index(d.offset + q, d.planes, S, nx); s[q] = input[d.first_plane-1+l, c, i, j]
    end
    image = detector_image!(d.op, s); _turn_stokes!(reshape(image, _dataset_shape(d)), d.stokes, d.turn); image
end
function _dataset_adjoint!(out, d::SphericalCameraDataset, seed)
    S = size(out, 2); nx = size(out, 3); m = d.turn
    turned = copyto!(d.seed, seed); _turn_stokes!(reshape(turned, _dataset_shape(d)), d.stokes, (m[1], m[3], m[2], m[4]))
    s = detector_image_adjoint!(d.spectra, d.op, turned)
    @inbounds for q in eachindex(s)
        l, c, i, j = _packed_index(d.offset + q, d.planes, S, nx); out[d.first_plane-1+l, c, i, j] += s[q]
    end
    out
end

# ---------------------------------------------------------------------------------------------------------------------
# Setup of a run's spherical views (collective)
# ---------------------------------------------------------------------------------------------------------------------

"""
The run's box (§10): [spherical.box] with [grid] dx, dy and the atmosphere's nx, ny, or the box the initial atmosphere
file records; where both are given they must agree, and the file's box must have the atmosphere's grid.
"""
function _spherical_box(config, observers, nx, ny)
    s = config.multi_camera.spherical; rot = deg2rad(s.rotation_deg)
    for (key, n, value) in (("nx", nx, s.nx), ("ny", ny, s.ny))
        value === nothing || value == n || throw(ArgumentError("[spherical.box] $key = $value, but the atmosphere has $n"))
    end
    kw = (rotation=rot, rsun_m=s.rsun_m, dx_m=config.synthesis.dx_m, dy_m=config.synthesis.dy_m, nx=nx, ny=ny)
    toml = s.center_frame === nothing ? nothing : s.center_frame === :hgs ?
        SphericalBox(deg2rad(s.center[1]), deg2rad(s.center[2]); kw...) :
        spherical_box_from_hpc(observers[s.center_view], s.center[1] * ARCSEC, s.center[2] * ARCSEC; kw...)
    file = s.file_box
    if file !== nothing
        grid = SphericalBox(file.lon, file.lat; kw..., rotation=file.rotation)
        _check_same_box(file, grid, "the box of the atmosphere file and the run's grid ([spherical] rsun_m, [grid] dx_m, " *
            "dy_m, the atmosphere's nx, ny)")
        toml === nothing || _check_same_box(toml, file, "[spherical.box] and the box of the atmosphere file")
    end
    something(toml, file)
end

"""
Builds the run's spherical views (collective): each view's observer and detectors from its datasets' pointing, the
mesh heights, the rays' tracing and decomposition (on the root, logged with the memory model, refused above
`max_ray_memory_gib` per rank), and every spherical dataset of the camera operator in dataset order. Returns the
engines, their packed offsets and total, and per dataset index its `SphericalCameraDataset` (nothing for Cartesian).
"""
function _prepare_spherical_views(config, model, distributed, context, observations, nλ_planes)
    mc = config.multi_camera; ncart = length(mc.views); grid = distributed.global_grid
    nx, ny = length(grid.x), length(grid.y)
    setups = model.synthesizer isa MultiViewSynthesizer ? model.synthesizer.base : model.synthesizer
    setups isa AbstractVector{<:RegionSynthesisSetup} || throw(ArgumentError(
        "spherical views need the region synthesis setups (MixedIntensitySynthesizer) to synthesise along rays"))
    mesh_model = _spherical_mesh(config, model.populations)
    zmesh = mesh_model === nothing ? begin
        vertical_coordinate(grid) === :z_m || throw(ArgumentError("spherical views on a $(vertical_coordinate(grid)) " *
            "grid need [population.mesh] (the fixed population mesh)"))
        sort(Float64.(native_depth(grid)))
    end : reverse(Float64.(mesh_model.mesh))
    starts = cumsum(vcat(0, [r.count for r in config.regions])); S = length(config.stokes.components)
    # per spherical view: its datasets, their pointing headers and the observer
    names = mc.view_names[ncart+1:end]; byview = [Int[] for _ in names]
    for (i, raw) in enumerate(mc.datasets)
        vi = only(findall(==(raw["view"]), mc.view_names)); vi > ncart && push!(byview[vi-ncart], i)
    end
    headers = Dict(i => _spherical_pointing(mc.datasets[i]) for v in byview for i in v)
    observers = Dict(names[v] => _spherical_observer(names[v], mc.spherical_views[v],
        [(mc.datasets[i]["name"], headers[i]) for i in byview[v]]) for v in eachindex(names))
    box = _spherical_box(config, observers, nx, ny)
    s = mc.spherical; step = something(s.max_step_m, min(config.synthesis.dx_m, config.synthesis.dy_m))
    levels = nothing
    hydrogen = mesh_model === nothing && distributed.local_atmosphere.h_neutral !== nothing
    # the populations' layout on the mesh: per species (or one array) as the run's populations
    engines = SphericalViewEngine[]; offsets = Vector{Int}[]; prepared = Dict{Int,Any}(); total = 0
    root = isroot(context)
    for (v, name) in enumerate(names)
        isempty(byview[v]) && throw(ArgumentError("spherical view $name has no dataset: it is seen through its datasets' detectors"))
        observer = observers[name]; detectors = SphericalDetector[]; rays = SphericalRayDataset[]; kernels = Matrix{Float64}[]
        periodic = Bool[]; measured = Vector{Float64}[]
        for i in byview[v]
            raw = mc.datasets[i]; spatial = get(raw, "spatial", Dict{String,Any}())
            line = only(raw["lines"]); li = only(findall(==(line), mc.line_names)); range = starts[li]+1:starts[li+1]
            ob = observations === nothing ? nothing : observations[i]
            wcs = ZenithalWCS(headers[i])
            shape = _detector_shape(raw, headers[i], ob === nothing ? nothing : size(ob.intensity)[3:4])
            k = Int(get(spatial, "integration_subpixels", 1)); k >= 1 || throw(ArgumentError("integration_subpixels >= 1"))
            psf = get(spatial, "psf", "none") == "none"
            kernel = _spherical_psf(raw, psf ? 1.0 : detector_pixel_angle(wcs), k, observer.distance_m)
            push!(detectors, SphericalDetector(wcs, shape...; integration=k, halo=(size(kernel) .- 1) .÷ 2))
            push!(kernels, kernel); push!(periodic, Bool(get(raw, "include_periodic_fill", false)))
            wanted = ob === nothing ? Float64.(_required(raw, "wavelength_angstrom")) .* 1e-10 : ob.wavelength
            R, scale = _dataset_response(config, raw, range, wanted)
            setup = setups[li]; push!(measured, wanted)
            push!(rays, SphericalRayDataset(setup.synthesizer, setup.wavelength_vacuum_m, R, scale,
                [findfirst(==(c), VALID_STOKES) for c in config.stokes.components]))
        end
        view = SphericalView(observer, box, zmesh, detectors; max_step_m=step, periodic)
        if levels === nothing
            levels = _population_levels_of(model, distributed, mesh_model)
        end
        e = SphericalViewEngine(view, rays, context; levels, hydrogen, derivatives=false, size_cells=s.work_unit_cells,
            magnetic=distributed.local_atmosphere.magnetic_field !== nothing)
        peak = mpi_broadcast(root ? peak_bytes(e.decomposition.models[e.decomposition.kind]) : nothing, context)
        peak <= s.max_ray_memory_gib * 2^30 || throw(ArgumentError("spherical view $name needs " *
            "$(round(peak / 2^30; sigdigits=4)) GiB on its largest rank, above [spherical] max_ray_memory_gib = " *
            "$(s.max_ray_memory_gib): use more ranks, a smaller work_unit_cells, coarser detector subpixels " *
            "(integration_subpixels) or a larger max_step_m"))
        if s.samples
            bytes = mpi_broadcast(root ? _sample_output_bytes(e.table) : nothing, context)
            bytes <= s.max_sample_output_gib * 2^30 || throw(ArgumentError("spherical view $name: the per-sample outputs " *
                "would take $(round(bytes / 2^30; sigdigits=4)) GiB, above [outputs] max_sample_output_gib = " *
                "$(s.max_sample_output_gib); they are for small debugging fields of view"))
        end
        push!(engines, e); o = Int[]
        for (d, i) in enumerate(byview[v])
            push!(o, total); n = measured_length(rays[d]) * prod(fine_shape(detectors[d]))
            r = rays[d]
            prepared[i] = (engine=length(engines), detector=d, offset=total, kernel=kernels[d], measured=measured[d],
                shape=(length(measured[d]), S, detectors[d].nx, detectors[d].ny),
                spectral=(r.wavelength_vacuum_m, r.response, r.scale, r.stokes))
            total += n
        end
        push!(offsets, o)
    end
    P = cld(max(total, 1), S * nx * ny)
    # the camera operator's spherical datasets, on the root (where the operator runs)
    datasets = Dict{Int,Any}()
    if root
        for (i, q) in prepared
            e = engines[q.engine]; v = e.view; t = e.table; det = v.detectors[q.detector]
            valid = t.valid[v.offsets[q.detector]+1:v.offsets[q.detector+1]]
            op = SphericalDetectorImage(det, q.kernel, valid, length(q.measured) * S)
            datasets[i] = SphericalCameraDataset(String(mc.datasets[i]["name"]),
                only(findall(==(mc.datasets[i]["view"]), mc.view_names)), nλ_planes + 1, P, q.offset, op, q.measured,
                zeros(length(q.measured) * S, prod(fine_shape(det))), v, q.detector, t, config.stokes, detector_stokes_matrix(det.wcs),
                zeros(size(op.image)), q.spectral)
            _log_line(context, "SPHERICAL dataset=$(mc.datasets[i]["name"]) detector=$(det.nx)x$(det.ny) subpixels=" *
                "$(det.integration) rays=$(prod(fine_shape(det))) solved=$(count(valid)) masked_pixels=$(count(op.mask)) " *
                "psf_lost_weight=0 (normalised on the subpixel grid)")
        end
    end
    (engines=engines, offsets=offsets, total=total, planes=P, datasets=datasets, mesh_model=mesh_model,
     shapes=Dict(i => q.shape for (i, q) in prepared), stokes=S)
end

"""The synthesizer of a run with spherical views around `inner` (the first `planes` intrinsic planes), with its
buffers allocated once: the mesh fields of this rank's columns and, on the root, of the box, and the packed planes."""
function _spherical_synthesizer(inner, planes, spherical, populations, distributed, context)
    root = isroot(context); grid = distributed.global_grid; nx, ny = length(grid.x), length(grid.y)
    tile = distributed.tile; lx, ly = length(tile.xrange), length(tile.yrange); P = spherical.planes
    S = get(spherical, :stokes, 1)          # the packed planes' Stokes axis (Stokes I unless the setup gives it)
    F = distributed.local_atmosphere.magnetic_field === nothing ? 8 : 11                         # mesh-field rows
    nm = spherical.mesh_model === nothing ? 0 : length(spherical.mesh_model.mesh)
    tilemax = maximum(length(t.xrange) * length(t.yrange) for t in (tile_for_rank(nx, ny, r, context.size;
        grid=tile.process_grid) for r in 0:context.size-1))
    measured = root ? [[zeros(measured_length(ds), prod(fine_shape(d))) for (ds, d) in zip(e.datasets, e.view.detectors)]
        for e in spherical.engines] : [Matrix{Float64}[] for _ in spherical.engines]
    m = SphericalViewsSynthesizer(inner, planes, spherical.engines, spherical.offsets, spherical.total, populations,
        spherical.mesh_model, distributed, context, measured, root ? zeros(P, S, nx, ny) : zeros(0, 0, 0, 0),
        zeros(P, S, lx, ly), zeros(F, nm, lx, ly), root ? zeros(F, nm, nx, ny) : zeros(0, 0, 0, 0),
        zeros(max(F * nm, P * S) * tilemax), nothing, nothing, NaN, nothing, nothing, nothing, Dict{Any,Int}())
    if root           # the population JVP keeps its mesh-population tangent for the views (`_spherical_mesh_tangent!`)
        for (_, b) in _population_backends(populations)
            b isa RootDistributedPopulationModel && b.root_model isa MeshPopulationModel && (b.root_model.keep_mesh_tangent = true)
        end
    end
    bytes = sizeof(m.packed) + sizeof(m.local_packed) + sizeof(m.local_fields) + sizeof(m.global_fields) +
        sum(sizeof, Iterators.flatten(measured); init=0)
    _log_line(context, "SPHERICAL buffers (allocated once): $(length(spherical.engines)) views, $(spherical.total) packed " *
        "spectral values in $P planes; root $(round(bytes / 2^20; digits=1)) MiB besides the views' engines")
    m
end

"""A spherical dataset's group of the synthesis file: the detector image (masked pixels NaN), its validity and mask, the
pixel centres in HPC, per ray (on the subpixel grid, halo included) the geometry of `spherical_ray_outputs`, and with
`[outputs] spherical_samples` every sample of `mesh`, the mesh atmosphere of the written state."""
function _write_spherical_dataset(g, config, d::SphericalCameraDataset, image; mesh=nothing)
    image = copy(image); image[:, :, d.op.mask] .= NaN
    g["intensity"] = _with_time_slyx(image)
    g["wavelength_m"] = _output_wavelength(d.measured_m, config.outputs.wavelength_frame)
    det = d.op.detector
    centres = [pixel_to_world(det.wcs, i, j) for i in 1:det.nx, j in 1:det.ny]
    g["tx_arcsec"] = permutedims(first.(centres) ./ ARCSEC); g["ty_arcsec"] = permutedims(last.(centres) ./ ARCSEC)
    g["validity"] = permutedims(d.op.validity); g["mask"] = permutedims(Int.(d.op.mask))
    rays = create_group(g, "rays"); out = spherical_ray_outputs(d); shape = fine_shape(det)
    for (name, value) in pairs(out)
        rays[String(name)] = permutedims(reshape(name === :wrapped ? Int.(value) : value, shape))
    end
    attributes(rays)["class_names"] = join(String.(RAY_CLASSES), ",")
    attributes(rays)["axis_order"] = "y,x of the subpixel grid (integration_subpixels per pixel, the PSF halo around)"
    attributes(g)["view"] = config.multi_camera.view_names[d.view_index]
    attributes(g)["geometry"] = "spherical"
    attributes(g)["integration_subpixels"] = det.integration
    attributes(g)["psf_halo_subpixels"] = collect(det.halo)
    attributes(g)["axis_order"] = "time,stokes,wavelength,y,x"
    attributes(g)["intensity_units"] = String(config.outputs.intensity_units)
    attributes(g)["wavelength_frame"] = String(config.outputs.wavelength_frame)
    o = d.view.observer; b = d.view.box
    attributes(g)["observer_hgs"] = [rad2deg(o.lon), rad2deg(o.lat), o.distance_m]
    attributes(g)["box_center_hgs_deg"] = [rad2deg(b.lon), rad2deg(b.lat)]
    attributes(g)["box_rotation_deg"] = rad2deg(b.rotation)
    attributes(g)["rsun_m"] = b.rsun_m; attributes(g)["max_step_m"] = d.view.max_step_m
    attributes(g)["masked"] = "pixels whose truncated PSF support holds a ray that is not solved (miss, off-limb, or " *
        "wrapped unless include_periodic_fill): NaN here, zero weight in an objective"
    if config.multi_camera.spherical.samples
        mesh === nothing && throw(ArgumentError("the per-sample outputs need the mesh atmosphere of the written state"))
        _write_spherical_samples(g, d, mesh)
    end
    nothing
end

"""The populations' layout (nothing, L, or Dict species => L) the spherical engines sample."""
function _population_levels_of(model, distributed, mesh_model)
    pairs = _population_backends(model.populations)
    length(pairs) == 1 && first(pairs)[1] === nothing ? first(pairs)[2].levels :
        Dict(k => b.levels for (k, b) in pairs)
end

"""
The response of `spectral_response = {type = "sst_fpi"}` for the wavelength grid `wave` [m] of a dataset's line: the SST
instrument, its etalon profile at the middle of the window with the grid's step (`sst_profile`), and the prefilter in
metres. Optional keys: `instrument` (crisp, crisp2, chromis; default from the wavelength and `date`), `date`
(YYYY-MM-DD, for CRISP's filters and CRISP2), `prefilter` = [centre Å, FWHM Å, cavities], `erh`, `erl` (added to the
reflectivities).
"""
function _sst_response(raw, wave)
    response = raw["spectral_response"]; name = raw["name"]
    unknown = setdiff(keys(response), ("type", "instrument", "date", "prefilter", "erh", "erl"))
    isempty(unknown) || throw(ArgumentError("dataset $name: unknown sst_fpi key(s) $(join(sort(collect(unknown)), ", "))"))
    length(wave) >= 2 || throw(ArgumentError("dataset $name: sst_fpi needs a line of more than one wavelength"))
    d = get(response, "date", nothing); date = d === nothing ? nothing : d isa Date ? d : Date(first(string(d), 10))
    lo, hi = first(wave) * 1e10, last(wave) * 1e10; w0 = (lo + hi) / 2
    instrument = Symbol(lowercase(String(get(response, "instrument", sst_instrument(w0, date)))))
    profile, fwhm = sst_profile(instrument, w0, (hi - lo) / (length(wave) - 1); erh=Float64(get(response, "erh", 0.0)),
        erl=Float64(get(response, "erl", 0.0)))
    p = haskey(response, "prefilter") ? Float64.(response["prefilter"]) : collect(sst_prefilter(instrument, lo, hi, date))
    length(p) == 3 || throw(ArgumentError("dataset $name: prefilter is [centre, FWHM, cavities]"))
    (; instrument, fwhm, w0, profile, prefilter=(p[1] * 1e-10, p[2] * 1e-10, p[3]))
end

"""The spectral response of a dataset's window (`range` of the run's wavelengths) at the measured wavelengths, and the
output intensity scale of the window."""
function _dataset_response(config, raw, range, measured)
    wave = config.synthesis.wavelength_m[range]
    response = get(raw, "spectral_response", Dict()); typ = Symbol(get(response, "type", "none"))
    transmission = profile = prefilter = nothing
    if typ === :fpi
        haskey(response, "file") || throw(ArgumentError("dataset $(raw["name"]): spectral_response type = \"fpi\" needs a STiC " *
            "profile file (file = \"8542.nc\")"))
        profile, prefilter = read_stic_profile(response["file"])
    elseif typ === :sst_fpi
        sst = _sst_response(raw, wave); profile, prefilter, typ = sst.profile, sst.prefilter, :fpi
    elseif haskey(response, "file")
        transmission = h5open(response["file"], "r") do f
            axis = vec(Float64.(read(f["wavelength_m"]))); M = Float64.(read(f["transmission"]))
            get(response, "storage_order", "python") == "python" && (M = permutedims(M))
            size(M, 1) == length(measured) && size(M, 2) == length(axis) || throw(DimensionMismatch("response file dimensions differ"))
            haskey(response, "row_order") && (M = M[Int.(response["row_order"]), :])   # the data's wavelength order
            out = zeros(length(measured), length(wave))
            for j in eachindex(wave)
                first(axis) <= wave[j] <= last(axis) || continue
                weights = spectral_response(axis, [wave[j]]); out[:, j] .= M * vec(weights)
            end
            out
        end
    end
    R = spectral_response(wave, measured; type=typ, fwhm_m=Float64(get(response, "fwhm_angstrom", 0.0)) * 1e-10, transmission,
        profile, prefilter)
    R, output_intensity_scale(config.regions, config.outputs.intensity_units)[range]
end

# ---------------------------------------------------------------------------------------------------------------------
# Per-ray outputs (§10)
# ---------------------------------------------------------------------------------------------------------------------

"""Per ray of a spherical dataset (fine grid, column-major): Tx, Ty [arcsec], class, wrapped, μ at entry and at the
deepest point, and HGS longitude and latitude [deg] at both (NaN for masked classes)."""
function spherical_ray_outputs(d::SphericalCameraDataset)
    v = d.view; t = d.table; det = v.detectors[d.detector]; o = v.offsets[d.detector]; n = prod(fine_shape(det))
    out = (tx_arcsec=zeros(n), ty_arcsec=zeros(n), class=zeros(UInt8, n), wrapped=fill(false, n), mu_entry=fill(NaN, n),
        mu_deepest=fill(NaN, n), lon_entry_deg=fill(NaN, n), lat_entry_deg=fill(NaN, n), lon_deepest_deg=fill(NaN, n),
        lat_deepest_deg=fill(NaN, n))
    for i in 1:n
        g = o + i; r = solar_ray(v, g); out.tx_arcsec[i] = r.tx / ARCSEC; out.ty_arcsec[i] = r.ty / ARCSEC
        out.class[i] = t.class[g]; out.wrapped[i] = t.wrapped[g]
        c = RAY_CLASSES[t.class[g]]; c in (:deep, :grazing) || continue
        s_in = chord_half_length(v.radii[end], r.b); s_deep = c === :deep ? chord_half_length(v.radii[1], r.b) : 0.0
        out.mu_entry[i] = ray_mu(r, s_in); out.mu_deepest[i] = ray_mu(r, s_deep)
        lon, lat, _ = hgs_spherical(ray_point(r, s_in)); out.lon_entry_deg[i] = rad2deg(lon); out.lat_entry_deg[i] = rad2deg(lat)
        lon, lat, _ = hgs_spherical(ray_point(r, s_deep)); out.lon_deepest_deg[i] = rad2deg(lon)
        out.lat_deepest_deg[i] = rad2deg(lat)
    end
    out
end

# ---------------------------------------------------------------------------------------------------------------------
# Per-sample outputs (§10): on request, for small debugging fields of view
# ---------------------------------------------------------------------------------------------------------------------

const _SAMPLE_FIELDS = (:s_m, :x_m, :y_m, :z_m, :mu, :temperature, :v_los, :vturb, :pgas, :rho, :ne)
"""Bytes of the per-sample outputs of a view's rays: every field of every sample of a solved ray, and two integers per ray."""
_sample_output_bytes(t::RayTable) = 8length(_SAMPLE_FIELDS) * sum(Int, t.nsamples[t.valid]; init=0) + 16length(t.valid)

"""
Every sample of a spherical dataset's solved rays (§10): the geometry (s along the ray, the unwrapped box coordinates
x, y, z, μ) and the sampled atmosphere of `mesh` (T, v_los positive toward the observer, vturb, P, ρ, nₑ), as the rays
sample them. Ray i (fine grid, column-major) holds samples `start[i] + 1 : start[i] + count[i]` (none when not solved).
"""
function spherical_sample_outputs(d::SphericalCameraDataset, mesh::SphericalMeshAtmosphere)
    v = d.view; t = d.table; box = v.box; o = v.offsets[d.detector]; n = prod(fine_shape(v.detectors[d.detector]))
    count = [t.valid[o+i] ? Int(t.nsamples[o+i]) : 0 for i in 1:n]; start = cumsum([0; count])[1:n]
    out = (; start, count, (f => zeros(sum(count; init=0)) for f in _SAMPLE_FIELDS)...)
    w = RayWorkspace()
    for i in 1:n
        count[i] == 0 && continue
        r = solar_ray(v, o + i); ray_geometry!(w, box, r, v.z; max_step_m=v.max_step_m, radii=v.radii)
        length(w) == count[i] || error("ray $i: $(length(w)) samples, $(count[i]) when traced")
        q = start[i]+1:start[i]+count[i]
        for (j, s) in enumerate(w.samples.s)
            x, y, z = box_coordinates(box, ray_point(r, s)); k = q[j]
            out.s_m[k] = s; out.x_m[k] = x; out.y_m[k] = y; out.z_m[k] = z; out.mu[k] = ray_mu(r, s)
        end
        sample_log!(view(out.temperature, q), mesh.log_temperature, w)
        sample_los_velocity!(view(out.v_los, q), mesh.vx, mesh.vy, mesh.vz, w)
        sample_linear!(view(out.vturb, q), mesh.vturb, w)
        sample_log!(view(out.pgas, q), mesh.log_pgas, w); sample_log!(view(out.rho, q), mesh.log_rho, w)
        sample_log!(view(out.ne, q), mesh.log_ne, w)
    end
    out
end

const _SAMPLE_UNITS = Dict(:s_m => "m, along the ray toward the observer from its closest approach to Sun centre",
    :x_m => "m, box x (unwrapped)", :y_m => "m, box y (unwrapped)", :z_m => "m, height above the photosphere",
    :mu => "cosine between the local vertical and the line of sight", :temperature => "K",
    :v_los => "m/s, positive toward the observer", :vturb => "m/s", :pgas => "Pa", :rho => "kg/m^3", :ne => "m^-3")

"""Writes `spherical_sample_outputs` into the group `samples` of a dataset's group."""
function _write_spherical_samples(g, d::SphericalCameraDataset, mesh)
    out = spherical_sample_outputs(d, mesh); shape = fine_shape(d.view.detectors[d.detector]); s = create_group(g, "samples")
    s["ray_start"] = permutedims(reshape(out.start, shape)); s["ray_count"] = permutedims(reshape(out.count, shape))
    for f in _SAMPLE_FIELDS
        s[String(f)] = getfield(out, f); attributes(s[String(f)])["units"] = _SAMPLE_UNITS[f]
    end
    attributes(s)["layout"] = "ray (y, x) of the subpixel grid holds samples ray_start + 1 : ray_start + ray_count " *
        "(1-based) of every field, from the top of the atmosphere inward; rays that are not solved hold none"
    nothing
end
