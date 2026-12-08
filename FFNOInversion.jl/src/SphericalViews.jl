"""
Spherical views at run time (docs/spherical-geometry/implementation.md §7, §8): detectors and their subpixel rays, the
masks under the PSF, the decomposition of the rays into work units with its memory model, and the streamed synthesis,
tangent and pullback of every ray over ranks and threads.

Reproducibility. The work units are fixed by the geometry, never by the number of ranks or threads. A unit's rays run in
index order on one task, into the unit's own copy of the mesh columns it reads and, for the pullback, its own cotangent.
The root folds the units' cotangents into the mesh cotangent in unit order. Every floating-point sum therefore has the
same order for any number of ranks and threads (the forward and tangent are per ray, with no sums across rays).
"""

# ---------------------------------------------------------------------------------------------------------------------
# Detectors (§8): one ray per subpixel
# ---------------------------------------------------------------------------------------------------------------------

"""
A detector of a spherical dataset: its pointing (`HPLN-TAN / HPLT-TAN` WCS), nx × ny pixels, `integration` subpixels per
pixel along each axis, and the PSF halo in subpixels. Its rays are one per subpixel of the fine grid
(k nx + 2 hx) × (k ny + 2 hy), numbered column-major.
"""
struct SphericalDetector
    wcs::ZenithalWCS
    nx::Int
    ny::Int
    integration::Int
    halo::NTuple{2,Int}
    function SphericalDetector(wcs::ZenithalWCS, nx::Integer, ny::Integer; integration::Integer=1, halo=(0, 0))
        wcs.frame === :hpc && wcs.projection === :TAN || throw(ArgumentError(
            "a detector's WCS is HPLN-TAN / HPLT-TAN (helioprojective, gnomonic)"))
        nx > 0 && ny > 0 || throw(ArgumentError("detector shape must be positive"))
        integration >= 1 && all(>=(0), halo) || throw(ArgumentError("integration_subpixels >= 1 and a nonnegative halo"))
        new(wcs, nx, ny, integration, (Int(halo[1]), Int(halo[2])))
    end
end
"""Shape of the detector's fine (subpixel) grid, halo included."""
fine_shape(d::SphericalDetector) = (d.integration * d.nx + 2d.halo[1], d.integration * d.ny + 2d.halo[2])
"""HPC (Tx, Ty) [rad] of fine subpixel `i` (column-major): pixel p spans [p − 1/2, p + 1/2] in FITS pixel coordinates."""
function subpixel_world(d::SphericalDetector, i::Integer)
    sx = fine_shape(d)[1]; a = mod1(i, sx); b = cld(i, sx); k = d.integration
    pixel_to_world(d.wcs, 0.5 + (a - d.halo[1] - 0.5) / k, 0.5 + (b - d.halo[2] - 0.5) / k)
end
"""The angular size [rad] of a detector pixel; pixels must be square for a PSF given in angle."""
function detector_pixel_angle(w::ZenithalWCS)
    a = hypot(w.cd[1], w.cd[3]); b = hypot(w.cd[2], w.cd[4]); cosine = (w.cd[1] * w.cd[2] + w.cd[3] * w.cd[4]) / (a * b)
    abs(a - b) <= 1e-9 * a && abs(cosine) <= 1e-9 || throw(ArgumentError(
        "detector pixels are not square (CDELT or CD columns differ, or skewed); a PSF needs square pixels"))
    sqrt(abs(w.cd[1] * w.cd[4] - w.cd[2] * w.cd[3]))
end

# ---------------------------------------------------------------------------------------------------------------------
# A view's rays
# ---------------------------------------------------------------------------------------------------------------------

"""
The geometry of a spherical view, fixed for the run: the observer, the box, the ascending mesh heights `z`, the ray step,
the detectors whose subpixels launch its rays (ray g of detector d is subpixel g − offsets[d]), and per detector whether
wrapped rays are valid (`include_periodic_fill`).
"""
struct SphericalView
    observer::SolarObserver
    box::SphericalBox
    z::Vector{Float64}
    radii::Vector{Float64}
    max_step_m::Float64
    detectors::Vector{SphericalDetector}
    periodic::Vector{Bool}
    offsets::Vector{Int}
end
function SphericalView(observer::SolarObserver, box::SphericalBox, z::AbstractVector, detectors::AbstractVector;
                       max_step_m::Real=min(box.dx_m, box.dy_m), periodic=fill(false, length(detectors)))
    isempty(detectors) && throw(ArgumentError("a spherical view needs at least one detector"))
    length(periodic) == length(detectors) || throw(DimensionMismatch("one periodic flag per detector"))
    max_step_m > 0 || throw(ArgumentError("max_step_m must be positive"))
    SphericalView(observer, box, Float64.(z), shell_radii(z, box.rsun_m), Float64(max_step_m),
        collect(SphericalDetector, detectors), collect(Bool, periodic),
        cumsum([0; [prod(fine_shape(d)) for d in detectors]]))
end
ray_count(v::SphericalView) = v.offsets[end]
ray_detector(v::SphericalView, g::Integer) = searchsortedlast(v.offsets, g - 1)
"""The ray of global index `g` (recomputed from the detector: a few trigonometric functions)."""
function solar_ray(v::SphericalView, g::Integer)
    d = ray_detector(v, g)
    SolarRay(v.observer, subpixel_world(v.detectors[d], g - v.offsets[d])...)
end

const RAY_CLASSES = (:miss, :deep, :grazing, :off_limb)

"""
Every ray traced once at setup (§7): its class (an index into `RAY_CLASSES`), sample count, whether it wrapped through
the periodic box, whether it is solved (`valid`: deep or grazing, and not wrapped unless its detector allows it), and
its entry point and horizontal travel in box coordinates [m] (first sample, last minus first), which place it in a
work unit.
"""
struct RayTable
    class::Vector{UInt8}
    nsamples::Vector{Int32}
    wrapped::Vector{Bool}
    valid::Vector{Bool}
    entry::Vector{NTuple{2,Float64}}
    travel::Vector{NTuple{2,Float64}}
end

"""Runs `f(state, i)` for i in 1:n on one task per thread, each with its own `state = make()`, in chunks."""
function _each_index(f, n::Integer, make; chunk::Integer=64)
    n == 0 && return nothing
    next = Threads.Atomic{Int}(1); ntasks = max(1, min(Threads.nthreads(), cld(n, chunk)))
    run() = begin
        state = make()
        while (i0 = Threads.atomic_add!(next, chunk)) <= n
            for i in i0:min(n, i0 + chunk - 1); f(state, i); end
        end
    end
    _wait_all_rethrow([Threads.@spawn(run()) for _ in 1:ntasks])
    nothing
end

function trace_rays(v::SphericalView)
    n = ray_count(v); class = zeros(UInt8, n); nsamples = zeros(Int32, n); wrapped = fill(false, n); valid = fill(false, n)
    entry = fill((NaN, NaN), n); travel = fill((0.0, 0.0), n); box = v.box; radii = v.radii
    _each_index(n, RayWorkspace) do w, g
        r = solar_ray(v, g); c = ray_class(r.b, radii[1], box.rsun_m, radii[end])
        class[g] = findfirst(==(c), RAY_CLASSES)
        c in (:deep, :grazing) || return
        ray_geometry!(w, box, r, v.z; max_step_m=v.max_step_m, radii)
        nsamples[g] = length(w); wrapped[g] = w.wrapped
        valid[g] = !w.wrapped || v.periodic[ray_detector(v, g)]
        x0, y0, _ = box_coordinates(box, ray_point(r, w.samples.s[1]))
        x1, y1, _ = box_coordinates(box, ray_point(r, w.samples.s[end]))
        entry[g] = (x0, y0); travel[g] = (x1 - x0, y1 - y0)
    end
    RayTable(class, nsamples, wrapped, valid, entry, travel)
end

# ---------------------------------------------------------------------------------------------------------------------
# Decomposition and memory model (§7)
# ---------------------------------------------------------------------------------------------------------------------

"""A work unit: its rays (global indices, ascending) and every box column (linear index, ascending) their stencils
touch, of which `owned` lie in the unit's own region (the rest are its halo)."""
struct WorkUnit
    rays::Vector{Int}
    cells::Vector{Int32}
    owned::Int
    samples::Int
end

"""
Bytes of the per-rank buffers of a decomposition (§7): each unit's mesh columns (forward, and the cotangent with
derivatives), each ray's measured spectra (and their tangent or cotangent), and the per-task workspaces.
"""
struct RayMemoryModel
    owned::Vector{Int}          # per rank: mesh-column bytes of the units' own regions
    halo::Vector{Int}           # per rank: mesh-column bytes of their halos
    rays::Vector{Int}           # per rank: measured spectra
    tasks::Vector{Int}          # per rank: the task workspaces
    root::Int                   # the root's extra: the global mesh, its cotangent, the gathered spectra
end
rank_bytes(m::RayMemoryModel) = m.owned .+ m.halo .+ m.rays .+ m.tasks
peak_bytes(m::RayMemoryModel) = maximum(rank_bytes(m))
"""Bytes of every unit's buffers together: the decomposition's own cost, the same for any number of ranks or threads."""
unit_bytes(m::RayMemoryModel) = sum(m.owned) + sum(m.halo) + sum(m.rays)

"""
The rays of a view in work units: `kind` (:tiles or :strips), the units in index order, the units of rank r
(`first_unit[r+1]:first_unit[r+2]-1`), the strip direction (box axes) when strips, the unit size in cells, and the
memory model of both candidates (`nothing` for strips when the rays' horizontal travel vanishes).
"""
struct RayDecomposition
    kind::Symbol
    units::Vector{WorkUnit}
    first_unit::Vector{Int}
    direction::Union{Nothing,NTuple{2,Float64}}
    size_cells::Int
    models::Dict{Symbol,Union{Nothing,RayMemoryModel}}
end
rank_units(d::RayDecomposition, rank::Integer) = d.first_unit[rank+1]:d.first_unit[rank+2]-1

"""Per-level field counts of the buffers: the forward mesh columns, and the cotangent."""
function _mesh_field_counts(levels::Integer, hydrogen::Bool)
    8 + (hydrogen ? 2 : 0) + levels, 8 + levels
end

"""The unit key of each valid ray (0 for the others) and the sorted distinct keys."""
function _unit_keys(v::SphericalView, t::RayTable, kind::Symbol, S::Integer, direction)
    box = v.box; h = min(box.dx_m, box.dy_m); n = ray_count(v)
    cell(x, y) = (x / box.dx_m + (box.nx - 1) / 2, y / box.dy_m + (box.ny - 1) / 2)   # 0-based cell-centre coordinates
    key = fill((0, 0), n)
    for g in 1:n
        t.valid[g] || continue
        x, y = t.entry[g]
        key[g] = if kind === :tiles
            fx, fy = cell(x, y); (floor(Int, fy / S), floor(Int, fx / S))
        else
            (floor(Int, (-x * direction[2] + y * direction[1]) / (S * h)), 0)
        end
    end
    keys = sort!(unique(key[g] for g in 1:n if t.valid[g]))
    index = Dict(k => i for (i, k) in enumerate(keys))
    [t.valid[g] ? index[key[g]] : 0 for g in 1:n], keys
end

"""The units of a candidate: their rays, and the columns they touch (traced again, unit by unit, on all threads)."""
function _candidate_units(v::SphericalView, t::RayTable, kind::Symbol, S::Integer, direction)
    unit, keys = _unit_keys(v, t, kind, S, direction); box = v.box; nx, ny = box.nx, box.ny; h = min(box.dx_m, box.dy_m)
    rays = [Int[] for _ in keys]
    for g in eachindex(unit); unit[g] > 0 && push!(rays[unit[g]], g); end
    units = Vector{WorkUnit}(undef, length(keys))
    region(i, j, k) = if kind === :tiles
        (fld(j - 1, S), fld(i - 1, S)) == k
    else
        x, y = cell_center(box, i, j); floor(Int, (-x * direction[2] + y * direction[1]) / (S * h)) == k[1]
    end
    _each_index(length(keys), () -> (RayWorkspace(), fill(false, nx * ny), Int32[]); chunk=1) do (w, mark, cells), u
        empty!(cells)
        for g in rays[u]
            ray_geometry!(w, box, solar_ray(v, g), v.z; max_step_m=v.max_step_m, radii=v.radii)
            for i in 1:length(w), c in 1:4
                q = w.ix[i][c] + (w.iy[i][c] - 1) * nx
                mark[q] || (mark[q] = true; push!(cells, q))
            end
        end
        for q in cells; mark[q] = false; end
        sorted = sort(cells); owned = count(q -> region(mod1(q, nx), cld(q, nx), keys[u]), sorted)
        units[u] = WorkUnit(rays[u], sorted, owned, sum(Int, @view(t.nsamples[rays[u]]); init=0))
    end
    units
end

"""Contiguous groups of units for `nranks` ranks, balanced by their sample counts: each cut at the unit boundary nearest
to an equal share, and every rank given at least one unit when there are enough."""
function _rank_groups(units::Vector{WorkUnit}, nranks::Integer)
    U = length(units); cost = cumsum([u.samples for u in units]); total = U == 0 ? 0 : cost[end]
    first = ones(Int, nranks + 1); first[end] = U + 1
    for r in 1:nranks-1
        target = total * r / nranks; i = searchsortedfirst(cost, target)            # cost[i] >= target
        cut = i > 1 && i <= U && target - cost[i-1] < cost[i] - target ? i - 1 : min(i, U)
        lo = first[r] + (U >= nranks ? 1 : 0); hi = U >= nranks ? U - (nranks - r) + 1 : U + 1
        first[r+1] = clamp(cut + 1, lo, hi)
    end
    first
end

"""Bytes of one task's ray workspace for rays of up to `n` samples, `nλ` wavelengths and `levels` population levels:
the column fields and their (co)tangents, the EOS scratch, the opacities, the populations and their (co)tangents, the
duals, the samples and their weights, the formal solver's sub-steps, and the arrays' headers (about 80 arrays)."""
_ray_workspace_bytes(n, nλ, levels) = 8n * (length(_RAY_COLUMN_FIELDS) + length(_RAY_BAR_FIELDS) + 17 +
    length(_COLUMN_LEVEL_VECTORS) + 4nλ + 2levels) + 8nλ + 16 * (2n * nλ + 2n + nλ) + 160n + 6 * 8 * (_MAX_SUBSTEPS + 1) +
    64 * 80

"""The memory model of a candidate decomposition for `nranks` ranks and `threads` tasks per rank (§7)."""
function _memory_model(v::SphericalView, t::RayTable, units, first, measured::Vector{Int}; levels::Integer,
                       hydrogen::Bool, derivatives::Bool, threads::Integer, nλ::Integer)
    nz = length(v.z); nf, nb = _mesh_field_counts(levels, hydrogen); per = 8nz * (nf + (derivatives ? nb : 0))
    nr = length(first) - 1; owned = zeros(Int, nr); halo = zeros(Int, nr); rays = zeros(Int, nr)
    for r in 1:nr, u in first[r]:first[r+1]-1
        U = units[u]; owned[r] += per * U.owned; halo[r] += per * (length(U.cells) - U.owned)
        rays[r] += sum(8 * (derivatives ? 2 : 1) * measured[ray_detector(v, g)] for g in U.rays; init=0)
    end
    # the tasks that run: one per thread, at most one per unit of the rank; each sized for the longest ray
    nmax = maximum(t.nsamples; init=Int32(2))
    tasks = [min(threads, first[r+1] - first[r]) * (_ray_workspace_bytes(nmax, nλ, levels) + 4v.box.nx * v.box.ny)
        for r in 1:nr]
    cells = v.box.nx * v.box.ny
    # the global mesh (values and the logs of the positive fields) and its cotangent, and the gathered spectra
    root = 8nz * cells * (12 + 2levels + (hydrogen ? 4 : 0) + (derivatives ? nb : 0)) +
        sum(8 * (derivatives ? 2 : 1) * measured[d] * prod(fine_shape(v.detectors[d])) for d in eachindex(v.detectors))
    RayMemoryModel(owned, halo, rays, tasks, root)
end

"""
    decompose_rays(view, table; nranks, threads, measured, levels, hydrogen, derivatives, nλ, size_cells=32,
                   log=println) -> RayDecomposition

Tiles and strips (§7): units of `size_cells` (at least twice the rays' horizontal reach, so that halos stay at most the
unit's own size), the rays assigned by their entry point, and the candidate whose units hold fewer bytes together chosen.
That total, unlike the peak per rank, does not depend on the number of ranks, so neither does the decomposition, nor
the order of any sum (the peak per rank for `nranks` is logged and checked against the limit).
Strips run along the mean horizontal travel of the rays (weighted by its length); when that travel is under one cell,
as near disc centre, no direction is derived and tiles are used. Both estimates are logged.
"""
function decompose_rays(v::SphericalView, t::RayTable; nranks::Integer, threads::Integer, measured::Vector{Int},
                        levels::Integer, hydrogen::Bool, derivatives::Bool, nλ::Integer, size_cells::Integer=32,
                        log=println)
    size_cells >= 1 || throw(ArgumentError("work-unit size must be at least one cell"))
    box = v.box; h = min(box.dx_m, box.dy_m); valid = findall(t.valid)
    isempty(valid) && throw(ArgumentError("no ray of the spherical view is solved (all masked)"))
    total = reduce((a, b) -> (a[1] + b[1], a[2] + b[2]), (t.travel[g] for g in valid); init=(0.0, 0.0))
    mean = hypot(total...) / length(valid)
    reach = maximum(hypot(t.travel[g]...) for g in valid) / h + 1
    candidates = Dict{Symbol,Any}(:tiles => (max(size_cells, ceil(Int, 2reach)), nothing))
    if mean >= h
        u = (total[1] / hypot(total...), total[2] / hypot(total...))
        lateral = maximum(abs(-t.travel[g][1] * u[2] + t.travel[g][2] * u[1]) for g in valid) / h + 1
        candidates[:strips] = (max(size_cells, ceil(Int, 2lateral)), u)
    end
    models = Dict{Symbol,Union{Nothing,RayMemoryModel}}(:strips => nothing); built = Dict{Symbol,Any}()
    for (kind, (S, direction)) in candidates
        units = _candidate_units(v, t, kind, S, direction); first = _rank_groups(units, nranks)
        models[kind] = _memory_model(v, t, units, first, measured; levels, hydrogen, derivatives, threads, nλ)
        built[kind] = (units, first, S, direction)
    end
    kind = models[:strips] !== nothing && unit_bytes(models[:strips]) < unit_bytes(models[:tiles]) ? :strips : :tiles
    units, first, S, direction = built[kind]
    gib(b) = round(b / 2^30; sigdigits=4)
    for k in (:tiles, :strips)
        m = models[k]
        if m === nothing
            log("SPHERICAL decomposition strips: undefined (mean horizontal travel $(round(mean / h; sigdigits=3)) cells < 1)")
        else
            r = argmax(rank_bytes(m))
            log("SPHERICAL decomposition $k: $(length(built[k][1])) units of $(built[k][3]) cells, all units " *
                "$(gib(unit_bytes(m))) GiB; for $nranks ranks peak rank $(r - 1) " *
                "$(gib(peak_bytes(m))) GiB (owned $(gib(m.owned[r])), halo $(gib(m.halo[r])), rays $(gib(m.rays[r])), " *
                "tasks $(gib(m.tasks[r]))), root extra $(gib(m.root)) GiB" * (k === kind ? "  <- chosen" : ""))
        end
    end
    m = models[kind]; r = argmax(rank_bytes(m))
    m.halo[r] > m.owned[r] && log("SPHERICAL warning: the halo exceeds the owned columns on rank $(r - 1); more ranks " *
        "help little (the memory per rank approaches the largest unit)")
    RayDecomposition(kind, units, first, direction, S, models)
end

# ---------------------------------------------------------------------------------------------------------------------
# The mesh as the rays of one work unit read it
# ---------------------------------------------------------------------------------------------------------------------

"""
The mesh columns a work unit's rays read, as they sample them (§6.1): the logs of the positive fields, the velocities
and vturb, each (nz, ncells, 1) in the order of the unit's cells (populations (nz, ncells, 1, levels), per species).
"""
struct RayMesh{H,P}
    log_temperature::Array{Float64,3}
    vx::Array{Float64,3}
    vy::Array{Float64,3}
    vz::Array{Float64,3}
    vturb::Array{Float64,3}
    log_pgas::Array{Float64,3}
    log_rho::Array{Float64,3}
    log_ne::Array{Float64,3}
    log_h_neutral::H
    log_h_proton::H
    log_populations::P
end
function RayMesh(nz::Integer, ncells::Integer, levels, hydrogen::Bool)
    f() = zeros(nz, ncells, 1); hy() = hydrogen ? f() : nothing
    pops = levels === nothing ? nothing : levels isa Integer ? zeros(nz, ncells, 1, levels) :
        Dict(k => zeros(nz, ncells, 1, L) for (k, L) in levels)
    RayMesh(f(), f(), f(), f(), f(), f(), f(), f(), hy(), hy(), pops)
end

# The arrays of a mesh (or of a unit's), and of a dual, in one fixed order (packing, copying, folding).
_population_arrays(::Nothing) = ()
_population_arrays(p::AbstractArray) = (p,)
_population_arrays(p::AbstractDict) = Tuple(p[k] for k in sort!(collect(keys(p))))
_mesh_arrays(m) = (m.log_temperature, m.vx, m.vy, m.vz, m.vturb, m.log_pgas, m.log_rho, m.log_ne,
    (m.log_h_neutral === nothing ? () : (m.log_h_neutral, m.log_h_proton))..., _population_arrays(m.log_populations)...)
_dual_arrays(d::SphericalMeshDual) = (d.log_temperature, d.vx, d.vy, d.vz, d.vturb, d.log_pgas, d.log_rho, d.log_ne,
    _population_arrays(d.log_populations)...)

_levels_of(a::AbstractArray{<:Any,4}) = size(a, 4)
_levels_of(a::AbstractArray{<:Any,3}) = 1
"""Values per cell of these arrays (levels × layers)."""
_cell_length(arrays) = sum(size(a, 1) * _levels_of(a) for a in arrays)

"""Packs the columns `cells` (linear box indices) of the box arrays `src` into the flat `buffer`."""
function _pack_cells!(buffer, src, cells, nx)
    o = 0
    @inbounds for a in src, l in 1:_levels_of(a), q in cells
        i = mod1(q, nx); j = cld(q, nx)
        for k in axes(a, 1); o += 1; buffer[o] = a[k, i, j, l]; end
    end
    buffer
end
"""Unpacks `_pack_cells!`'s buffer into a unit's arrays (nz, ncells, 1[, levels])."""
function _unpack_cells!(dst, buffer)
    o = 0
    @inbounds for a in dst, l in 1:_levels_of(a), c in axes(a, 2)
        for k in axes(a, 1); o += 1; a[k, c, 1, l] = buffer[o]; end
    end
    dst
end
"""Packs a unit's arrays into a flat buffer (the order `_unpack_cells!` reads)."""
function _pack_unit!(buffer, src)
    o = 0
    @inbounds for a in src, l in 1:_levels_of(a), c in axes(a, 2)
        for k in axes(a, 1); o += 1; buffer[o] = a[k, c, 1, l]; end
    end
    buffer
end
"""Adds a unit's cotangent arrays (nz, ncells, 1[, levels]) into the box arrays `dst` at its `cells`: the fold of §7, in
the order of `_fold_cells!`."""
function _fold_unit!(dst, src, cells, nx)
    @inbounds for (a, b) in zip(dst, src), l in 1:_levels_of(a), (c, q) in enumerate(cells)
        i = mod1(q, nx); j = cld(q, nx)
        for k in axes(a, 1); a[k, i, j, l] += b[k, c, 1, l]; end
    end
    dst
end
"""Adds a unit's packed cotangent `buffer` into the box arrays `dst` at its `cells`: the fold of §7."""
function _fold_cells!(dst, buffer, cells, nx)
    o = 0
    @inbounds for a in dst, l in 1:_levels_of(a), q in cells
        i = mod1(q, nx); j = cld(q, nx)
        for k in axes(a, 1); o += 1; a[k, i, j, l] += buffer[o]; end
    end
    dst
end

# ---------------------------------------------------------------------------------------------------------------------
# The engine
# ---------------------------------------------------------------------------------------------------------------------

"""
What a spherical dataset's rays synthesise: the synthesizer of its spectral window (`MixedIntensitySynthesizer`), the
window's vacuum wavelengths, the spectral response (measured × intrinsic) and the intensity scale of the output units.
A ray's measured spectrum is response × (scale .* intensity), so only the measured samples are kept (§6 step 5).
"""
struct SphericalRayDataset
    model::MixedIntensitySynthesizer
    wavelength_vacuum_m::Vector{Float64}
    response::Matrix{Float64}
    scale::Vector{Float64}
end
measured_length(d::SphericalRayDataset) = size(d.response, 1)

"""One task's buffers: the ray workspace, the unit lookup (box column → unit column) and the intrinsic spectrum."""
struct _RayTask
    ray::RayColumnWorkspace
    lookup::Matrix{Int32}
    intensity::Vector{Float64}
    measured::Vector{Float64}
end
_RayTask(nx, ny) = _RayTask(RayColumnWorkspace(), zeros(Int32, nx, ny), Float64[], Float64[])

"""
The streamed synthesis of a spherical view on this rank: the view, its decomposition, one `SphericalRayDataset` per
detector, and the buffers of this rank's units (their mesh columns, their rays' measured spectra and the tangent or
cotangent of both), allocated once and reused at every state.
"""
mutable struct SphericalViewEngine
    view::SphericalView
    table::Union{Nothing,RayTable}             # root only
    decomposition::RayDecomposition
    datasets::Vector{SphericalRayDataset}
    context::ParallelContext
    units::UnitRange{Int}                       # this rank's units
    meshes::Vector{RayMesh}                     # per local unit
    duals::Vector{SphericalMeshDual}            # per local unit; allocated with the first derivative, as `tangent`
    measured::Vector{Vector{Float64}}           # per local unit: its rays' measured spectra, concatenated
    tangent::Vector{Vector{Float64}}            # per local unit: their tangent (JVP) or cotangent seed (VJP)
    ray_start::Vector{Vector{Int}}              # per local unit: where ray j's spectrum starts
    tasks::Vector{_RayTask}
    buffer::Vector{Float64}                     # one MPI unit buffer
    levels::Any
    hydrogen::Bool
end

function _unit_ray_starts(v::SphericalView, datasets, unit::WorkUnit)
    starts = Vector{Int}(undef, length(unit.rays) + 1); starts[1] = 1
    for (j, g) in enumerate(unit.rays); starts[j+1] = starts[j] + measured_length(datasets[ray_detector(v, g)]); end
    starts
end

"""
    SphericalViewEngine(view, datasets, context; levels, hydrogen, derivatives=false, size_cells=32, table=nothing)

Traces every ray and decomposes them (on the root, broadcast to the ranks), then allocates this rank's buffers.
`levels` is the populations' layout on the mesh (nothing, L, or Dict species => L) and `hydrogen` whether the mesh gives
neutral hydrogen and protons.
"""
function SphericalViewEngine(v::SphericalView, datasets::AbstractVector{SphericalRayDataset}, ctx::ParallelContext;
                             levels, hydrogen::Bool, derivatives::Bool=false, size_cells::Integer=32, table=nothing)
    length(datasets) == length(v.detectors) || throw(DimensionMismatch("one dataset per detector"))
    root = isroot(ctx); measured = [measured_length(d) for d in datasets]
    L = levels === nothing ? 0 : levels isa Integer ? levels : sum(values(levels))
    nλ = maximum(length(d.wavelength_vacuum_m) for d in datasets)
    if root
        table = table === nothing ? trace_rays(v) : table
        decomposition = decompose_rays(v, table; nranks=ctx.size, threads=Threads.nthreads(), measured, levels=L, hydrogen,
            derivatives, nλ, size_cells, log=message -> _log_line(ctx, message))
    else
        decomposition = nothing; table = nothing
    end
    decomposition = mpi_broadcast(decomposition, ctx)
    units = rank_units(decomposition, ctx.rank); nz = length(v.z)
    meshes = RayMesh[RayMesh(nz, length(decomposition.units[u].cells), levels, hydrogen) for u in units]
    starts = [_unit_ray_starts(v, datasets, decomposition.units[u]) for u in units]
    measuredbuf = [zeros(s[end] - 1) for s in starts]
    tasks = [_RayTask(v.box.nx, v.box.ny) for _ in 1:min(Threads.nthreads(), length(units))]
    nf, nb = _mesh_field_counts(L, hydrogen)
    cells = maximum((length(u.cells) for u in decomposition.units); init=0)
    spectra = maximum((sum(measured[ray_detector(v, g)] for g in u.rays; init=0) for u in decomposition.units); init=0)
    buffer = zeros(ctx.enabled ? max(cells * nz * max(nf, nb), spectra) : 0)
    SphericalViewEngine(v, table, decomposition, collect(datasets), ctx, units, meshes, SphericalMeshDual[], measuredbuf,
        Vector{Float64}[], starts, tasks, buffer, levels, hydrogen)
end

"""Bytes this rank holds for the view (the buffers the memory model counts)."""
function engine_bytes(e::SphericalViewEngine)
    arrays(x) = sum(sizeof, _mesh_arrays(x); init=0)
    (columns=sum(arrays, e.meshes; init=0) + sum(d -> sum(sizeof, _dual_arrays(d); init=0), e.duals; init=0),
     rays=sum(sizeof, e.measured; init=0) + sum(sizeof, e.tangent; init=0),
     tasks=sum(_task_bytes, e.tasks; init=0))
end
"""Bytes of a task's own arrays, at their capacity (not what they refer to, such as the synthesizer)."""
function _task_bytes(t::_RayTask)
    held(x) = x isa AbstractArray ? Base.summarysize(x) : 0
    r = t.ray; w = r.geometry; c = r.column
    # the column workspace's `partials` is a store vector's memory, counted there
    sum(held, values(r.store); init=0) + sum(held, values(r.pstore); init=0) + sum(held, r.dual; init=0) +
        sum(f -> f === :partials ? 0 : held(getfield(c, f)), fieldnames(ColumnWorkspace); init=0) +
        sum(held, (w.samples.s, w.samples.lower, w.samples.shell, w.ix, w.iy, w.wh, w.k, w.wz, w.n)) +
        held(t.lookup) + held(t.intensity) + held(t.measured)
end

# Each unit's columns, from the root to the unit's rank (in unit order; the root keeps its own).
function _send_units!(e::SphericalViewEngine, global_arrays, local_arrays::Function; tag::Int)
    ctx = e.context; d = e.decomposition; nx = e.view.box.nx; root = isroot(ctx); first_local = first(e.units)
    for u in eachindex(d.units)
        owner = searchsortedlast(d.first_unit, u) - 1; cells = d.units[u].cells
        if root && owner == ctx.rank
            _copy_cells!(local_arrays(u - first_local + 1), global_arrays, cells, nx)
        elseif root
            buffer = view(e.buffer, 1:length(cells)*_cell_length(global_arrays))
            MPI.Send(_pack_cells!(buffer, global_arrays, cells, nx), ctx.comm; dest=owner, tag)
        elseif owner == ctx.rank
            dst = local_arrays(u - first_local + 1); n = length(cells) * _cell_length(dst)
            buffer = view(e.buffer, 1:n); MPI.Recv!(buffer, ctx.comm; source=ctx.root, tag); _unpack_cells!(dst, buffer)
        end
    end
    nothing
end
"""Copies the columns `cells` of box arrays into a unit's arrays (the root's own units: no buffer)."""
function _copy_cells!(dst, src, cells, nx)
    @inbounds for (a, b) in zip(dst, src), l in 1:_levels_of(a), (c, q) in enumerate(cells)
        i = mod1(q, nx); j = cld(q, nx)
        for k in axes(a, 1); a[k, c, 1, l] = b[k, i, j, l]; end
    end
    dst
end

"""Gathers every unit's measured spectra (or tangents) on the root, into per-detector arrays (measured, rays)."""
function _gather_spectra!(out, e::SphericalViewEngine, local_spectra; tag::Int)
    ctx = e.context; d = e.decomposition; v = e.view; root = isroot(ctx); first_local = first(e.units)
    for u in eachindex(d.units)
        owner = searchsortedlast(d.first_unit, u) - 1; unit = d.units[u]
        n = sum(measured_length(e.datasets[ray_detector(v, g)]) for g in unit.rays; init=0)
        if root
            src = if owner == ctx.rank
                local_spectra[u-first_local+1]
            else
                b = view(e.buffer, 1:n); MPI.Recv!(b, ctx.comm; source=owner, tag); b
            end
            o = 0
            for g in unit.rays
                dd = ray_detector(v, g); m = measured_length(e.datasets[dd]); i = g - v.offsets[dd]
                for q in 1:m; out[dd][q, i] = src[o+q]; end; o += m
            end
        elseif owner == ctx.rank
            MPI.Send(local_spectra[u-first_local+1], ctx.comm; dest=ctx.root, tag)
        end
    end
    out
end

"""Sends each unit's rays' cotangent seeds from the root's per-detector arrays (measured, rays) to the unit's rank."""
function _scatter_spectra!(local_spectra, e::SphericalViewEngine, seeds; tag::Int)
    ctx = e.context; d = e.decomposition; v = e.view; root = isroot(ctx); first_local = first(e.units)
    for u in eachindex(d.units)
        owner = searchsortedlast(d.first_unit, u) - 1; unit = d.units[u]
        if root
            n = sum(measured_length(e.datasets[ray_detector(v, g)]) for g in unit.rays; init=0)
            dst = owner == ctx.rank ? local_spectra[u-first_local+1] : view(e.buffer, 1:n); o = 0
            for g in unit.rays
                dd = ray_detector(v, g); m = measured_length(e.datasets[dd]); i = g - v.offsets[dd]
                for q in 1:m; dst[o+q] = seeds[dd][q, i]; end; o += m
            end
            owner == ctx.rank || MPI.Send(dst, ctx.comm; dest=owner, tag)
        elseif owner == ctx.rank
            MPI.Recv!(local_spectra[u-first_local+1], ctx.comm; source=ctx.root, tag)
        end
    end
    local_spectra
end

"""Runs `f(task, local unit index, unit)` over this rank's units, one task per thread pulling the next unit; each
unit's columns are mapped into the task's lookup for the duration of its call."""
function _each_unit(f, e::SphericalViewEngine)
    d = e.decomposition; nunits = length(e.units); next = Threads.Atomic{Int}(1)
    run(task) = begin
        while (k = Threads.atomic_add!(next, 1)) <= nunits
            unit = d.units[e.units[k]]
            for (c, q) in enumerate(unit.cells); task.lookup[q] = c; end
            try
                f(task, k, unit)
            finally
                for q in unit.cells; task.lookup[q] = 0; end
            end
        end
    end
    _wait_all_rethrow([Threads.@spawn(run(task)) for task in e.tasks])
    nothing
end

"""Traces ray g into the task and maps it onto the unit's columns; the incident intensity of its class."""
function _unit_ray!(task::_RayTask, v::SphericalView, g)
    incident = ray_trace!(task.ray, v.box, solar_ray(v, g), v.z; max_step_m=v.max_step_m, radii=v.radii)
    incident === :masked && throw(ArgumentError("a masked ray was assigned to a work unit"))
    localize_ray!(task.ray.geometry, task.lookup)
    incident
end
function _task_buffers!(task::_RayTask, ds::SphericalRayDataset)
    resize!(task.intensity, length(ds.wavelength_vacuum_m)); resize!(task.measured, measured_length(ds))
    task.intensity, task.measured
end

"""
    spherical_forward!(out, e, mesh, populations) -> out

Every ray's measured spectra (§6): `mesh` is the global `SphericalMeshAtmosphere` on the root (ignored elsewhere),
`populations` the reference the datasets' synthesizers were built with. On the root, `out[d]` (measured, rays of
detector d) receives detector d's spectra; masked rays are 0 (the detector operator masks their pixels).
"""
function spherical_forward!(out, e::SphericalViewEngine, mesh, populations)
    v = e.view; root = isroot(e.context)
    _send_units!(e, root ? _mesh_arrays(mesh) : (), k -> _mesh_arrays(e.meshes[k]); tag=2101)
    _each_unit(e) do task, k, unit
        m = e.meshes[k]; spectra = e.measured[k]; starts = e.ray_start[k]
        for (j, g) in enumerate(unit.rays)
            ds = e.datasets[ray_detector(v, g)]; incident = _unit_ray!(task, v, g); I, M = _task_buffers!(task, ds)
            ray_forward!(I, task.ray, ds.model, m, ds.wavelength_vacuum_m, incident; populations)
            I .*= ds.scale; mul!(M, ds.response, I); copyto!(spectra, starts[j], M, 1, length(M))
        end
    end
    root && foreach(x -> fill!(x, 0.0), out)
    _gather_spectra!(out, e, e.measured; tag=2102)
end

"""The derivative buffers (each unit's mesh tangent or cotangent, and its rays' spectra tangents), made on first use."""
function _unit_duals!(e::SphericalViewEngine)
    if isempty(e.duals) && !isempty(e.meshes)
        append!(e.duals, [SphericalMeshDual(m) for m in e.meshes]); append!(e.tangent, [zero(m) for m in e.measured])
    end
    e.duals
end

"""
    spherical_jvp!(out, e, mesh, tangent, populations) -> out

The tangent of every ray's measured spectra for the mesh tangent `tangent` (a `SphericalMeshDual` on the root, of
δ ln f and δf): as `spherical_forward!`, through `ray_jvp!`.
"""
function spherical_jvp!(out, e::SphericalViewEngine, mesh, tangent, populations)
    v = e.view; root = isroot(e.context); duals = _unit_duals!(e)
    _send_units!(e, root ? _mesh_arrays(mesh) : (), k -> _mesh_arrays(e.meshes[k]); tag=2111)
    _send_units!(e, root ? _dual_arrays(tangent) : (), k -> _dual_arrays(duals[k]); tag=2112)
    _each_unit(e) do task, k, unit
        m = e.meshes[k]; t = duals[k]; spectra = e.tangent[k]; starts = e.ray_start[k]
        for (j, g) in enumerate(unit.rays)
            ds = e.datasets[ray_detector(v, g)]; incident = _unit_ray!(task, v, g); I, M = _task_buffers!(task, ds)
            ray_jvp!(I, task.ray, ds.model, m, t, ds.wavelength_vacuum_m, incident; populations)
            I .*= ds.scale; mul!(M, ds.response, I); copyto!(spectra, starts[j], M, 1, length(M))
        end
    end
    root && foreach(x -> fill!(x, 0.0), out)
    _gather_spectra!(out, e, e.tangent; tag=2113)
end

"""
    spherical_vjp!(bar, e, mesh, seeds, populations) -> bar

The pullback of every ray's measured spectra for their cotangents `seeds` (per detector, (measured, rays), on the root):
each unit's rays in order into the unit's own cotangent, then folded into `bar` (a zeroed `SphericalMeshDual` of the
global mesh on the root, of (ln f)‾ and f̄) in unit order (§7).
"""
function spherical_vjp!(bar, e::SphericalViewEngine, mesh, seeds, populations)
    v = e.view; ctx = e.context; root = isroot(ctx); duals = _unit_duals!(e); d = e.decomposition
    _send_units!(e, root ? _mesh_arrays(mesh) : (), k -> _mesh_arrays(e.meshes[k]); tag=2121)
    _scatter_spectra!(e.tangent, e, seeds; tag=2122)
    _each_unit(e) do task, k, unit
        m = e.meshes[k]; b = duals[k]; fill!(b, 0.0); seed = e.tangent[k]; starts = e.ray_start[k]
        for (j, g) in enumerate(unit.rays)
            ds = e.datasets[ray_detector(v, g)]; incident = _unit_ray!(task, v, g); I, M = _task_buffers!(task, ds)
            copyto!(M, 1, seed, starts[j], length(M)); mul!(I, transpose(ds.response), M); I .*= ds.scale
            ray_vjp!(b, task.ray, ds.model, m, I, ds.wavelength_vacuum_m, incident; populations)
        end
    end
    # the fold: every unit's cotangent into the global one, in unit order (the root's own units are read in place, in the
    # order a received buffer is)
    nx = v.box.nx; first_local = first(e.units); root && fill!(bar, 0.0)
    for u in eachindex(d.units)
        owner = searchsortedlast(d.first_unit, u) - 1; cells = d.units[u].cells
        if root && owner == ctx.rank
            _fold_unit!(_dual_arrays(bar), _dual_arrays(duals[u-first_local+1]), cells, nx)
        elseif root
            buffer = view(e.buffer, 1:length(cells)*_cell_length(_dual_arrays(bar)))
            MPI.Recv!(buffer, ctx.comm; source=owner, tag=2123)
            _fold_cells!(_dual_arrays(bar), buffer, cells, nx)
        elseif owner == ctx.rank
            b = _dual_arrays(duals[u-first_local+1]); n = length(cells) * _cell_length(b); buffer = view(e.buffer, 1:n)
            MPI.Send(_pack_unit!(buffer, b), ctx.comm; dest=ctx.root, tag=2123)
        end
    end
    bar
end

# ---------------------------------------------------------------------------------------------------------------------
# Detector images, PSF and masks (§8)
# ---------------------------------------------------------------------------------------------------------------------

"""
The detector image of a spherical dataset (§8): its rays' measured spectra on the fine grid, the PSF (truncated and
normalised by `camera_psf`, with the Cartesian camera path's normalisation at the detector's own edges), then the
subpixel average. Rays that are not solved hold 0. A pixel is masked when its truncated PSF support (the kernel's
nonzero weights over its subpixels) holds such a ray: it has zero weight in the objective and is NaN in outputs. Valid
pixels are not renormalised; their support holds only valid rays. `validity` is the weight of valid rays under the PSF
and the subpixel average.
"""
struct SphericalDetectorImage
    detector::SphericalDetector
    kernel::Matrix{Float64}
    norm::Matrix{Float64}
    valid::Matrix{Bool}
    mask::Matrix{Bool}
    validity::Matrix{Float64}
    fine::Array{Float64,4}
    psf::Array{Float64,4}
    image::Array{Float64,4}
end
function SphericalDetectorImage(det::SphericalDetector, kernel::AbstractMatrix, valid_rays::AbstractVector{Bool},
                                measured::Integer)
    sx, sy = fine_shape(det); length(valid_rays) == sx * sy || throw(DimensionMismatch("one validity per ray"))
    (size(kernel) .- 1) .÷ 2 == det.halo || throw(ArgumentError("the detector's halo must be the PSF's half size"))
    valid = reshape(collect(Bool, valid_rays), sx, sy); norm = _psf_norm(kernel, sx, sy)
    rx, ry = det.halo; k = det.integration
    support = [(u, w) for u in -rx:rx, w in -ry:ry if kernel[u+rx+1, w+ry+1] > 0]
    reach = [any(1 <= a + u <= sx && 1 <= b + w <= sy && !valid[a+u, b+w] for (u, w) in support) for a in 1:sx, b in 1:sy]
    subpixels(i, j) = (rx + (i - 1) * k + 1:rx + i * k, ry + (j - 1) * k + 1:ry + j * k)
    mask = [any(reach[subpixels(i, j)...]) for i in 1:det.nx, j in 1:det.ny]
    weight = _sky_psf!(zeros(1, 1, sx, sy), reshape(Float64.(valid), 1, 1, sx, sy), kernel, norm)
    validity = [sum(@view(weight[1, 1, subpixels(i, j)...])) / k^2 for i in 1:det.nx, j in 1:det.ny]
    SphericalDetectorImage(det, Matrix{Float64}(kernel), norm, valid, mask, validity, zeros(measured, 1, sx, sy),
        zeros(measured, 1, sx, sy), zeros(measured, 1, det.nx, det.ny))
end

"""The detector image (measured, 1, nx, ny) of the rays' measured spectra (measured, rays), into `op.image`."""
function detector_image!(op::SphericalDetectorImage, spectra::AbstractMatrix)
    copyto!(op.fine, spectra); _sky_psf!(op.psf, op.fine, op.kernel, op.norm)
    k = op.detector.integration; rx, ry = op.detector.halo; out = op.image
    @inbounds for j in axes(out, 4), i in axes(out, 3), l in axes(out, 1)
        acc = 0.0
        for b in ry+(j-1)*k+1:ry+j*k, a in rx+(i-1)*k+1:rx+i*k; acc += op.psf[l, 1, a, b]; end
        out[l, 1, i, j] = acc / k^2
    end
    out
end

"""The transpose of `detector_image!`: the rays' cotangents (measured, rays) of the image cotangent `seed`; rays that are
not solved get 0."""
function detector_image_adjoint!(spectra_bar::AbstractMatrix, op::SphericalDetectorImage, seed::AbstractArray{<:Real,4})
    k = op.detector.integration; rx, ry = op.detector.halo; fill!(op.psf, 0.0)
    @inbounds for j in axes(seed, 4), i in axes(seed, 3), l in axes(seed, 1)
        v = seed[l, 1, i, j] / k^2
        for b in ry+(j-1)*k+1:ry+j*k, a in rx+(i-1)*k+1:rx+i*k; op.psf[l, 1, a, b] = v; end
    end
    _sky_psf!(op.fine, op.psf, op.kernel, op.norm; transpose=true)
    copyto!(spectra_bar, op.fine)
    @inbounds for (i, ok) in enumerate(op.valid); ok || (spectra_bar[:, i] .= 0.0); end
    spectra_bar
end
