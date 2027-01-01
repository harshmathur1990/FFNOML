"""
Spherical views at run time (docs/views.md): detectors and their subpixel rays, the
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

"""Runs `f(state, i)` for i in 1:n on one task per thread, each with its own `state = make()`, in chunks; index 1 first,
alone on the calling task.

The first index alone: it compiles the kernel on one thread before the others start. When several threads compile the
same nested methods at once, Julia may cache a widened inference result for one of them, and the kernel then
dispatches at run time and boxes every value, for good in that process: in the 4-rank crop of the en024048 inversion,
0.2-4 GiB per derivative product on a random rank, none with one thread per rank. The threaded column loops of the
synthesis tangent and pullback do the same."""
function _each_index(f, n::Integer, make; chunk::Integer=64)
    n == 0 && return nothing
    f(make(), 1)
    next = Threads.Atomic{Int}(2); ntasks = max(1, min(Threads.nthreads(), cld(n - 1, chunk)))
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
The rays of a view in work units: `kind` (:tiles or :strips), the units in index order, their pieces (each unit's
cotangent lanes: (unit, range of its rays), in unit and lane order; the pieces of unit u are
`unit_piece[u]:unit_piece[u+1]-1`), the pieces of rank r (`first_piece[r+1]:first_piece[r+2]-1`), the strip direction
(box axes) when strips, the unit size in cells, and the memory model of both candidates (`nothing` for strips when the
rays' horizontal travel vanishes). Ranks share a unit when their pieces do, so every rank works whatever the units.
"""
struct RayDecomposition
    kind::Symbol
    units::Vector{WorkUnit}
    pieces::Vector{Tuple{Int,UnitRange{Int}}}
    unit_piece::Vector{Int}
    first_piece::Vector{Int}
    direction::Union{Nothing,NTuple{2,Float64}}
    size_cells::Int
    models::Dict{Symbol,Union{Nothing,RayMemoryModel}}
end
rank_pieces(d::RayDecomposition, rank::Integer) = d.first_piece[rank+1]:d.first_piece[rank+2]-1
"""The units rank `rank` holds pieces of (contiguous; empty without pieces)."""
function rank_units(d::RayDecomposition, rank::Integer)
    p = rank_pieces(d, rank); isempty(p) ? (1:0) : (d.pieces[first(p)][1]:d.pieces[last(p)][1])
end
"""The ranks holding pieces of unit u (contiguous)."""
unit_ranks(d::RayDecomposition, u::Integer) =
    (searchsortedlast(d.first_piece, d.unit_piece[u]) - 1):(searchsortedlast(d.first_piece, d.unit_piece[u+1] - 1) - 1)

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

# Pieces (cotangent lanes) per unit: a fixed partition of the unit's rays. Ranks own contiguous pieces, so they share a
# unit when there are fewer units than ranks; threads pull pieces' rays (synthesis, JVP) or whole pieces (VJP). Each
# piece adds its rays in order into its own cotangent, and a unit's pieces are summed in piece order along the ranks
# that hold them. None of this depends on the number of threads or ranks, so neither does any sum.
const _VJP_LANES = 16
_lane_count(u::WorkUnit) = clamp(length(u.rays), 1, _VJP_LANES)
"""The ray index ranges of `n` rays in `parts` contiguous parts of equal size (± 1)."""
_parts(n, parts) = [(div((i - 1) * n, parts) + 1):div(i * n, parts) for i in 1:parts]
"""The pieces of `units` in unit and lane order, and where each unit's pieces start."""
function _unit_pieces(units::Vector{WorkUnit})
    pieces = Tuple{Int,UnitRange{Int}}[]; start = Int[]
    for (u, U) in enumerate(units)
        push!(start, length(pieces) + 1)
        for j in _parts(length(U.rays), _lane_count(U)); push!(pieces, (u, j)); end
    end
    pieces, push!(start, length(pieces) + 1)
end

"""Contiguous groups of items of `costs` for `nranks` ranks, balanced by cost: each cut at the item boundary nearest
to an equal share, and every rank given at least one item when there are enough."""
function _rank_groups(costs::Vector{Int}, nranks::Integer)
    U = length(costs); cost = cumsum(costs); total = U == 0 ? 0 : cost[end]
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

"""The memory model of a candidate decomposition (its units and pieces) for `nranks` ranks and `threads` tasks per rank
(§7)."""
function _memory_model(v::SphericalView, t::RayTable, units, pieces, nranks::Integer, measured::Vector{Int};
                       levels::Integer, hydrogen::Bool, derivatives::Bool, threads::Integer, nλ::Integer,
                       weights::Vector{Int})
    nz = length(v.z); nf, nb = _mesh_field_counts(levels, hydrogen)
    # the ranks' shares of the work: samples times the intrinsic wavelengths of each ray's detector
    first = _rank_groups([sum(Int(t.nsamples[g]) * weights[ray_detector(v, g)] for g in units[u].rays[j]; init=0)
        for (u, j) in pieces], nranks)
    nr = nranks; owned = zeros(Int, nr); halo = zeros(Int, nr); rays = zeros(Int, nr)
    for r in 1:nr
        p = first[r]:first[r+1]-1; isempty(p) && continue
        # each unit of the rank: its mesh columns, and with derivatives its tangent
        for u in pieces[Base.first(p)][1]:pieces[last(p)][1]
            U = units[u]; per = 8nz * (nf + (derivatives ? nb : 0))
            owned[r] += per * U.owned; halo[r] += per * (length(U.cells) - U.owned)
        end
        # each piece: its cotangent (a unit's columns) with derivatives, and its rays' measured spectra
        for (u, j) in pieces[p]
            U = units[u]; derivatives && (owned[r] += 8nz * nb * U.owned; halo[r] += 8nz * nb * (length(U.cells) - U.owned))
            rays[r] += sum(8 * (derivatives ? 2 : 1) * measured[ray_detector(v, g)] for g in U.rays[j]; init=0)
        end
    end
    # the tasks that run: one per thread, each sized for the longest ray
    nmax = maximum(t.nsamples; init=Int32(2))
    tasks = [threads * (_ray_workspace_bytes(nmax, nλ, levels) + 4v.box.nx * v.box.ny) for r in 1:nr]
    cells = v.box.nx * v.box.ny
    # the global mesh (values and the logs of the positive fields) and its cotangent, and the gathered spectra
    # and, with several ranks, every unit's columns packed for sending at once
    root = 8nz * cells * (12 + 2levels + (hydrogen ? 4 : 0) + (derivatives ? nb : 0)) +
        sum(8 * (derivatives ? 2 : 1) * measured[d] * prod(fine_shape(v.detectors[d])) for d in eachindex(v.detectors)) +
        (nranks > 1 ? sum(8nz * max(nf, nb) * length(U.cells) for U in units; init=0) : 0)
    RayMemoryModel(owned, halo, rays, tasks, root), first
end

"""
    decompose_rays(view, table; nranks, threads, measured, levels, hydrogen, derivatives, nλ, size_cells=32,
                   weights=ones, log=println) -> RayDecomposition

Tiles and strips (§7): units of `size_cells` (at least twice the rays' horizontal reach, so that halos stay at most the
unit's own size), the rays assigned by their entry point, and the candidate with more units chosen (fewer, larger units
copy fewer columns between ranks but share more; a unit that spans the box, as tiles do when the rays' reach exceeds
half the box, leaves only its pieces to share), between equal counts the one whose units hold fewer bytes together on
one rank. Neither depends on the number of ranks, so neither does the decomposition, nor the order of any sum. The
ranks own contiguous pieces balanced by samples times wavelengths (`weights`, per detector); the peak per rank for `nranks` is logged and checked against the
limit.
Strips run along the mean horizontal travel of the rays (weighted by its length); when that travel is under one cell,
as near disc centre, no direction is derived and tiles are used. Both estimates are logged.
"""
function decompose_rays(v::SphericalView, t::RayTable; nranks::Integer, threads::Integer, measured::Vector{Int},
                        levels::Integer, hydrogen::Bool, derivatives::Bool, nλ::Integer, size_cells::Integer=32,
                        weights::Vector{Int}=ones(Int, length(v.detectors)), log=println)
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
    single = Dict{Symbol,RayMemoryModel}()
    for (kind, (S, direction)) in candidates
        units = _candidate_units(v, t, kind, S, direction); pieces, unit_piece = _unit_pieces(units)
        kw = (; levels, hydrogen, derivatives, threads, nλ, weights)
        models[kind], first = _memory_model(v, t, units, pieces, nranks, measured; kw...)
        single[kind] = _memory_model(v, t, units, pieces, 1, measured; kw...)[1]
        built[kind] = (units, pieces, unit_piece, first, S, direction)
    end
    nunits(k) = length(built[k][1])
    kind = models[:strips] === nothing ? :tiles : nunits(:strips) != nunits(:tiles) ?
        (nunits(:strips) > nunits(:tiles) ? :strips : :tiles) :
        unit_bytes(single[:strips]) < unit_bytes(single[:tiles]) ? :strips : :tiles
    units, pieces, unit_piece, first, S, direction = built[kind]
    gib(b) = round(b / 2^30; sigdigits=4)
    for k in (:tiles, :strips)
        m = models[k]
        if m === nothing
            log("SPHERICAL decomposition strips: undefined (mean horizontal travel $(round(mean / h; sigdigits=3)) cells < 1)")
        else
            r = argmax(rank_bytes(m))
            log("SPHERICAL decomposition $k: $(length(built[k][1])) units of $(built[k][5]) cells in " *
                "$(length(built[k][2])) pieces, all units $(gib(unit_bytes(single[k]))) GiB on one rank; for $nranks " *
                "ranks peak rank $(r - 1) " *
                "$(gib(peak_bytes(m))) GiB (owned $(gib(m.owned[r])), halo $(gib(m.halo[r])), rays $(gib(m.rays[r])), " *
                "tasks $(gib(m.tasks[r]))), root extra $(gib(m.root)) GiB" * (k === kind ? "  <- chosen" : ""))
        end
    end
    m = models[kind]; r = argmax(rank_bytes(m))
    m.halo[r] > m.owned[r] && log("SPHERICAL warning: the halo exceeds the owned columns on rank $(r - 1); more ranks " *
        "help little (the memory per rank approaches the largest unit)")
    RayDecomposition(kind, units, pieces, unit_piece, first, direction, S, models)
end

# ---------------------------------------------------------------------------------------------------------------------
# The mesh as the rays of one work unit read it
# ---------------------------------------------------------------------------------------------------------------------

"""
The mesh columns a work unit's rays read, as they sample them (§6.1): the logs of the positive fields, the velocities
and vturb, each (nz, ncells, 1) in the order of the unit's cells (populations (nz, ncells, 1, levels), per species), and
the magnetic field (Bx, By, Bz) when the mesh has one (else `nothing`).
"""
struct RayMesh{H,P,M}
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
    magnetic::M
end
function RayMesh(nz::Integer, ncells::Integer, levels, hydrogen::Bool; magnetic::Bool=false)
    f() = zeros(nz, ncells, 1); hy() = hydrogen ? f() : nothing
    pops = levels === nothing ? nothing : levels isa Integer ? zeros(nz, ncells, 1, levels) :
        Dict(k => zeros(nz, ncells, 1, L) for (k, L) in levels)
    RayMesh(f(), f(), f(), f(), f(), f(), f(), f(), hy(), hy(), pops, magnetic ? (f(), f(), f()) : nothing)
end

# The arrays of a mesh (or of a unit's), and of a dual, in one fixed order (packing, copying, folding).
_population_arrays(::Nothing) = ()
_population_arrays(p::AbstractArray) = (p,)
_population_arrays(p::AbstractDict) = Tuple(p[k] for k in sort!(collect(keys(p))))
_mesh_arrays(m) = (m.log_temperature, m.vx, m.vy, m.vz, m.vturb, m.log_pgas, m.log_rho, m.log_ne,
    (m.log_h_neutral === nothing ? () : (m.log_h_neutral, m.log_h_proton))..., _population_arrays(m.log_populations)...,
    (_mesh_magnetic(m) === nothing ? () : _mesh_magnetic(m))...)
_dual_arrays(d::SphericalMeshDual) = (d.log_temperature, d.vx, d.vy, d.vz, d.vturb, d.log_pgas, d.log_rho, d.log_ne,
    _population_arrays(d.log_populations)..., (d.magnetic === nothing ? () : d.magnetic)...)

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
window's vacuum wavelengths, the spectral response (measured × intrinsic), the intensity scale of the output units and
the positions in (I, Q, U, V) of its Stokes components (`[1]`: Stokes I). A ray's measured spectrum is response ×
(scale .* intensity) of each component, the components one after the other, so only the measured samples are kept (§6
step 5).
"""
struct SphericalRayDataset
    model::MixedIntensitySynthesizer
    wavelength_vacuum_m::Vector{Float64}
    response::Matrix{Float64}
    scale::Vector{Float64}
    stokes::Vector{Int}
end
SphericalRayDataset(model, wavelength, response, scale) = SphericalRayDataset(model, wavelength, response, scale, [1])
measured_length(d::SphericalRayDataset) = size(d.response, 1) * length(d.stokes)

"""One task's buffers: the ray workspace, the unit lookup (box column → unit column), the intrinsic spectrum and, for a
Stokes solver, the intrinsic (I, Q, U, V) (nλ × 4, re-wrapped only when nλ changes)."""
mutable struct _RayTask
    ray::RayColumnWorkspace
    lookup::Matrix{Int32}
    intensity::Vector{Float64}
    measured::Vector{Float64}
    stokes::Matrix{Float64}
end
_RayTask(nx, ny) = _RayTask(RayColumnWorkspace(), zeros(Int32, nx, ny), Float64[], Float64[], zeros(0, 4))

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
    units::UnitRange{Int}                       # the units of this rank's pieces
    pieces::UnitRange{Int}                      # this rank's pieces
    meshes::Vector{RayMesh}                     # per local unit
    duals::Vector{SphericalMeshDual}            # per local unit; allocated with the first derivative, as `tangent`
    lanes::Vector{SphericalMeshDual}            # per local piece: its cotangent (VJP), allocated with the first VJP
    measured::Vector{Vector{Float64}}           # per local piece: its rays' measured spectra, concatenated
    tangent::Vector{Vector{Float64}}            # per local piece: their tangent (JVP) or cotangent seed (VJP)
    ray_start::Vector{Vector{Int}}              # per local piece: where its ray j's spectrum starts
    tasks::Vector{_RayTask}
    buffer::Vector{Float64}                     # one unit's (or piece's spectra) message, lent to every plan below
    send::Vector{Vector{Float64}}               # root: every unit's columns packed for sending, allocated on first use
    plans::Dict{Symbol,Any}                     # the DistributedBridge plans of the call sites, made at their first use
    cell_lengths::NTuple{2,Int}                 # values per cell: of the mesh columns, and of their cotangent
    timing::Dict{Symbol,Float64}                # seconds of the last call's stages on this rank (send, rays, gather)
    levels::Any
    hydrogen::Bool
end

function _ray_starts(v::SphericalView, datasets, rays)
    starts = Vector{Int}(undef, length(rays) + 1); starts[1] = 1
    for (j, g) in enumerate(rays); starts[j+1] = starts[j] + measured_length(datasets[ray_detector(v, g)]); end
    starts
end

"""
    SphericalViewEngine(view, datasets, context; levels, hydrogen, derivatives=false, size_cells=32, table=nothing)

Traces every ray and decomposes them (on the root, broadcast to the ranks), then allocates this rank's buffers.
`levels` is the populations' layout on the mesh (nothing, L, or Dict species => L) and `hydrogen` whether the mesh gives
neutral hydrogen and protons.
"""
function SphericalViewEngine(v::SphericalView, datasets::AbstractVector{SphericalRayDataset}, ctx::ParallelContext;
                             levels, hydrogen::Bool, derivatives::Bool=false, size_cells::Integer=32, table=nothing,
                             magnetic::Bool=false)
    length(datasets) == length(v.detectors) || throw(DimensionMismatch("one dataset per detector"))
    root = isroot(ctx); measured = [measured_length(d) for d in datasets]
    # the field's three components count as three more per-level fields of the mesh columns and their cotangent
    L = (levels === nothing ? 0 : levels isa Integer ? levels : sum(values(levels))) + (magnetic ? 3 : 0)
    nλ = maximum(length(d.wavelength_vacuum_m) for d in datasets)
    if root
        table = table === nothing ? trace_rays(v) : table
        decomposition = decompose_rays(v, table; nranks=ctx.size, threads=Threads.nthreads(), measured, levels=L, hydrogen,
            derivatives, nλ, size_cells, weights=[length(d.wavelength_vacuum_m) for d in datasets],
            log=message -> _log_line(ctx, message))
    else
        decomposition = nothing; table = nothing
    end
    decomposition = mpi_broadcast(decomposition, ctx)
    units = rank_units(decomposition, ctx.rank); pieces = rank_pieces(decomposition, ctx.rank); nz = length(v.z)
    meshes = RayMesh[RayMesh(nz, length(decomposition.units[u].cells), levels, hydrogen; magnetic) for u in units]
    starts = [_ray_starts(v, datasets, decomposition.units[u].rays[j]) for (u, j) in decomposition.pieces[pieces]]
    measuredbuf = [zeros(s[end] - 1) for s in starts]
    tasks = [_RayTask(v.box.nx, v.box.ny) for _ in 1:Threads.nthreads()]
    nf, nb = _mesh_field_counts(L, hydrogen)
    cells = maximum((length(u.cells) for u in decomposition.units); init=0)
    spectra = maximum((sum(measured[ray_detector(v, g)] for g in decomposition.units[u].rays[j]; init=0)
        for (u, j) in decomposition.pieces); init=0)
    buffer = zeros(ctx.enabled ? max(cells * nz * max(nf, nb), spectra) : 0)
    SphericalViewEngine(v, table, decomposition, collect(datasets), ctx, units, pieces, meshes, SphericalMeshDual[],
        SphericalMeshDual[], measuredbuf, Vector{Float64}[], starts, tasks, buffer, Vector{Float64}[], Dict{Symbol,Any}(),
        (nz * nf, nz * nb), Dict{Symbol,Float64}(), levels, hydrogen)
end

"""Bytes this rank holds for the view (the buffers the memory model counts)."""
function engine_bytes(e::SphericalViewEngine)
    arrays(x) = sum(sizeof, _mesh_arrays(x); init=0)
    duals(d) = sum(sizeof, _dual_arrays(d); init=0)
    (columns=sum(arrays, e.meshes; init=0) + sum(duals, e.duals; init=0) + sum(duals, e.lanes; init=0),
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

# Each unit's columns, from the root to every rank holding pieces of it (the root keeps its own), on the engine's plan of
# the call site `site` (`cell` values per cell). The root packs every unit on all threads, then sends them all at once;
# each rank receives its units in unit order, into the engine's buffer.
function _send_units!(e::SphericalViewEngine, global_arrays, local_arrays::Function, site::Symbol, cell::Int)
    ctx = e.context; d = e.decomposition; nx = e.view.box.nx; root = isroot(ctx); first_local = first(e.units)
    plan = _unit_plan!(e, site, cell, () -> root ? global_arrays : isempty(e.units) ? () : local_arrays(1))
    if root
        sent = [u for u in eachindex(d.units) if any(!=(ctx.rank), unit_ranks(d, u))]
        length(e.send) < length(d.units) && resize!(e.send, length(d.units))
        for u in sent
            n = length(d.units[u].cells) * cell
            isassigned(e.send, u) && length(e.send[u]) >= n || (e.send[u] = Vector{Float64}(undef, n))
        end
        _each_index(length(d.units), () -> nothing; chunk=1) do _, u
            cells = d.units[u].cells
            ctx.rank in unit_ranks(d, u) && _copy_cells!(local_arrays(u - first_local + 1), global_arrays, cells, nx)
            u in sent && _pack_cells!(view(e.send[u], 1:length(cells)*cell), global_arrays, cells, nx)
        end
        DistributedBridge.send_pieces!(plan, e.send)
    else
        for u in e.units
            _unpack_cells!(local_arrays(u - first_local + 1), DistributedBridge.receive_piece!(plan, u))
        end
    end
    nothing
end

# The plan of a call site that sends the units' columns (`cell` values per cell) from the root to their ranks, made at
# its first use: collective, as every rank reaches the call sites in the same order. The arrays `here()` (the root's
# global ones, or a rank's first unit's) must have `cell` values per cell on every rank.
function _unit_plan!(e::SphericalViewEngine, site::Symbol, cell::Int, here)
    plan = get(e.plans, site, nothing)
    plan === nothing || return plan::DistributedBridge.PieceTransferPlan{Float64}
    _check_cell_length(e, cell, here())
    d = e.decomposition
    e.plans[site] = DistributedBridge.PieceTransferPlan(e.context.bridge, Float64,
        [length(u.cells) * cell for u in d.units], [unit_ranks(d, u) for u in eachindex(d.units)]; buffer=e.buffer)
end

# every rank's arrays have `cell` values per cell, or every rank throws (collective)
function _check_cell_length(e::SphericalViewEngine, cell::Int, arrays)
    DistributedBridge.all_ranks(isempty(arrays) || _cell_length(arrays) == cell, e.context.bridge) ||
        throw(DimensionMismatch("the spherical view's arrays do not hold $cell values per cell on every rank"))
    nothing
end

# The plan of a call site that moves every piece's spectra between its rank and the root (`direction` :gather or
# :scatter), made at its first use (collective)
function _spectra_plan!(e::SphericalViewEngine, site::Symbol, direction::Symbol)
    plan = get(e.plans, site, nothing)
    plan === nothing || return plan::DistributedBridge.PieceTransferPlan{Float64}
    d = e.decomposition; v = e.view
    lengths = [sum(measured_length(e.datasets[ray_detector(v, g)]) for g in view(d.units[u].rays, j); init=0)
               for (u, j) in d.pieces]
    owners = [(searchsortedlast(d.first_piece, p) - 1) .+ (0:0) for p in eachindex(d.pieces)]
    e.plans[site] = DistributedBridge.PieceTransferPlan(e.context.bridge, Float64, lengths, owners; direction,
        buffer=e.buffer)
end

"""
This rank's columns of an atmosphere on a native height grid shared by every column, as rays read them: per array of
`_mesh_arrays` (the positive fields and the populations as logs, `log`), the local field (nz, lx, ly[, levels]) on
the rank's `tile`, its heights ascending unless `up` is false (then read top first, reversed). Its columns go straight
to the ranks whose units read them (`_exchange_columns!`), with the values the root's mesh atmosphere would hold.
"""
struct LocalColumns
    fields::Vector{Tuple{Array{Float64},Bool}}
    up::Bool
    nz::Int
    tile::Tile2D
end
function LocalColumns(a::Atmosphere3D, populations, tile::Tile2D)
    vertical_coordinate(a.grid) === :z_m && !a.column_heights || throw(ArgumentError(
        "local columns need a native height grid shared by every column"))
    z = native_depth(a.grid); up = issorted(z)
    hydrogen = a.h_neutral === nothing ? () : ((a.h_neutral, true), (a.h_proton, true))
    B = a.magnetic_field; magnetic = B === nothing ? () : ((B.Bx, false), (B.By, false), (B.Bz, false))
    fields = Tuple{Array{Float64},Bool}[(a.temperature, true), (a.vx, false), (a.vy, false), (a.vz, false),
        (a.vturb, false), (a.pgas, true), (a.rho, true), (a.ne, true), hydrogen...,
        ((p, true) for p in _population_arrays(populations))..., magnetic...]
    LocalColumns(fields, up, length(z), tile)
end
"""Values per column of `cols` (levels × layers)."""
_column_length(cols::LocalColumns) = sum(cols.nz * size(f, 4) for (f, _) in cols.fields)

"""
The exchange lists of a native grid's columns (§7): from each rank r, the (local unit, unit column) pairs this rank
receives (`recv[r+1]`), and the tile columns (i, j) it sends (`send[r+1]`), both in unit and column order, so that each
message is read in the order it was written.
"""
function _column_exchange(e, tile::Tile2D)
    ctx = e.context; d = e.decomposition; nx, ny = e.view.box.nx, e.view.box.ny; me = ctx.rank
    (tile.global_nx, tile.global_ny) == (nx, ny) || throw(DimensionMismatch(
        "the spherical box has $nx × $ny columns, the atmosphere $(tile.global_nx) × $(tile.global_ny)"))
    owner = zeros(Int, nx, ny)
    for r in 0:ctx.size-1
        t = tile_for_rank(nx, ny, r, ctx.size; grid=tile.process_grid); owner[t.xrange, t.yrange] .= r
    end
    recv = [Tuple{Int,Int}[] for _ in 1:ctx.size]; send = [Tuple{Int,Int}[] for _ in 1:ctx.size]
    for (k, u) in enumerate(e.units), (c, q) in enumerate(d.units[u].cells)
        push!(recv[owner[mod1(q, nx), cld(q, nx)]+1], (k, c))
    end
    x0 = first(tile.xrange) - 1; y0 = first(tile.yrange) - 1
    for r in 0:ctx.size-1, u in rank_units(d, r), q in d.units[u].cells
        i = mod1(q, nx); j = cld(q, nx); owner[i, j] == me && push!(send[r+1], (i - x0, j - y0))
    end
    (; recv, send)
end

"""Every unit's columns from the ranks that hold them (collective), on the engine's `IrregularExchangePlan` of the
columns (made at the first call, for `_column_length(cols)` values per column): each rank packs its columns for each rank
whose units read them, on all threads; the messages go at once; each rank unpacks what it received on all threads."""
function _exchange_columns!(e::SphericalViewEngine, cols::LocalColumns)
    ctx = e.context; L = _column_length(cols); nz = cols.nz
    x = get(e.plans, :columns, nothing)
    if x === nothing
        lists = _column_exchange(e, cols.tile)
        plan = DistributedBridge.IrregularExchangePlan(ctx.bridge, Float64, length.(lists.send) .* L, length.(lists.recv) .* L)
        x = e.plans[:columns] = (; lists.recv, lists.send, plan, L)
    end
    # the same fields on every rank, so every rank throws or none
    x.L == L || throw(DimensionMismatch("the columns hold $L values, their exchange was planned for $(x.L)"))
    plan = x.plan
    for r in eachindex(x.send)
        buf = DistributedBridge.send_buffer(plan, r - 1); list = x.send[r]
        Threads.@threads for n in eachindex(list)
            i, j = list[n]; o = (n - 1) * L
            for (f, lg) in cols.fields; o = _pack_column!(buf, o, f, lg, i, j, nz, cols.up); end
        end
    end
    DistributedBridge.exchange!(plan)
    for r in eachindex(x.recv)
        # this rank's own columns are read from what it packed for itself, in the same order
        list = x.recv[r]; buf = DistributedBridge.receive_buffer(plan, r - 1)
        Threads.@threads for n in eachindex(list)
            k, c = list[n]; o = (n - 1) * L
            for a in _mesh_arrays(e.meshes[k]); o = _unpack_column!(a, c, buf, o); end
        end
    end
    nothing
end

"""Packs column (i, j) of `f` (nz, lx, ly[, levels]) at `buffer[o+1:...]`, heights ascending, as logs when `lg`."""
function _pack_column!(buffer, o, f::AbstractArray, lg::Bool, i, j, nz, up::Bool)
    @inbounds for l in 1:size(f, 4), k in 1:nz
        v = f[up ? k : nz + 1 - k, i, j, l]; o += 1; buffer[o] = lg ? log(v) : v
    end
    o
end
"""Unpacks one column of a unit's array `a` (nz, ncells, 1[, levels]) at its column c from `buffer[o+1:...]`."""
function _unpack_column!(a::AbstractArray, c, buffer, o)
    @inbounds for l in 1:_levels_of(a), q in axes(a, 1)
        o += 1; a[q, c, 1, l] = buffer[o]
    end
    o
end

"""Copies the columns `cells` of box arrays into a unit's arrays (the root's own units: no buffer)."""
function _copy_cells!(dst, src, cells, nx)
    @inbounds for (a, b) in zip(dst, src), l in 1:_levels_of(a), (c, q) in enumerate(cells)
        i = mod1(q, nx); j = cld(q, nx)
        for k in axes(a, 1); a[k, c, 1, l] = b[k, i, j, l]; end
    end
    dst
end

"""Gathers every piece's measured spectra (or tangents) on the root, into per-detector arrays (measured, rays), on the
engine's plan of the call site `site`."""
function _gather_spectra!(out, e::SphericalViewEngine, local_spectra, site::Symbol)
    ctx = e.context; d = e.decomposition; v = e.view; root = isroot(ctx); first_local = first(e.pieces)
    plan = _spectra_plan!(e, site, :gather)
    for p in eachindex(d.pieces)
        owner = searchsortedlast(d.first_piece, p) - 1; u, j = d.pieces[p]; rays = view(d.units[u].rays, j)
        if root
            src = owner == ctx.rank ? local_spectra[p-first_local+1] : DistributedBridge.receive_piece!(plan, p)
            o = 0
            for g in rays
                dd = ray_detector(v, g); m = measured_length(e.datasets[dd]); i = g - v.offsets[dd]
                for q in 1:m; out[dd][q, i] = src[o+q]; end; o += m
            end
        elseif owner == ctx.rank
            DistributedBridge.send_piece!(plan, p, local_spectra[p-first_local+1])
        end
    end
    out
end

"""Sends each piece's rays' cotangent seeds from the root's per-detector arrays (measured, rays) to the piece's rank, on
the engine's plan of the call site `site` (the root packs a piece in the engine's buffer)."""
function _scatter_spectra!(local_spectra, e::SphericalViewEngine, seeds, site::Symbol)
    ctx = e.context; d = e.decomposition; v = e.view; root = isroot(ctx); first_local = first(e.pieces)
    plan = _spectra_plan!(e, site, :scatter)
    for p in eachindex(d.pieces)
        owner = searchsortedlast(d.first_piece, p) - 1; u, j = d.pieces[p]; rays = view(d.units[u].rays, j)
        if root
            dst = owner == ctx.rank ? local_spectra[p-first_local+1] : e.buffer; o = 0
            for g in rays
                dd = ray_detector(v, g); m = measured_length(e.datasets[dd]); i = g - v.offsets[dd]
                for q in 1:m; dst[o+q] = seeds[dd][q, i]; end; o += m
            end
            owner == ctx.rank || DistributedBridge.send_piece!(plan, p, e.buffer)
        elseif owner == ctx.rank
            DistributedBridge.receive_piece!(local_spectra[p-first_local+1], plan, p)
        end
    end
    local_spectra
end

# Rays per work item of the synthesis and the JVP: every thread of the rank pulls items of any of its pieces, so a unit
# never runs on one thread alone. Each ray's spectrum is its own, so the split does not change any result.
const _RAYS_PER_ITEM = 4

"""
Runs `f(task, local unit index, unit, j, l)` for every item (local unit, local piece l, ray range j of the unit) of
`items` on one task per thread, each pulling the next item; the item's unit columns are mapped into the task's lookup
(kept while consecutive items share the unit).
"""
function _each_item(f, e::SphericalViewEngine, items::Vector{Tuple{Int,Int,UnitRange{Int}}})
    d = e.decomposition; next = Threads.Atomic{Int}(1)
    run(task) = begin
        current = 0
        try
            while (i = Threads.atomic_add!(next, 1)) <= length(items)
                k, l, j = items[i]; unit = d.units[e.units[k]]
                if k != current
                    current == 0 || for q in d.units[e.units[current]].cells; task.lookup[q] = 0; end
                    for (c, q) in enumerate(unit.cells); task.lookup[q] = c; end
                    current = k
                end
                f(task, k, unit, j, l)
            end
        finally
            current == 0 || for q in d.units[e.units[current]].cells; task.lookup[q] = 0; end
        end
    end
    _wait_all_rethrow([Threads.@spawn(run(task)) for task in e.tasks])
    nothing
end
"""The work items of this rank's pieces: ray ranges of about `_RAYS_PER_ITEM` rays."""
_ray_items(e::SphericalViewEngine) = [(u - first(e.units) + 1, l, first(j) - 1 .+ r)
    for (l, (u, j)) in enumerate(e.decomposition.pieces[e.pieces]) for r in _parts(length(j), cld(length(j), _RAYS_PER_ITEM))]
"""The work items of the VJP: this rank's pieces whole."""
_lane_items(e::SphericalViewEngine) = [(u - first(e.units) + 1, l, j) for (l, (u, j)) in enumerate(e.decomposition.pieces[e.pieces])]
"""Where ray j of the unit of local piece l starts in the piece's spectra."""
_piece_start(e::SphericalViewEngine, l, j) = e.ray_start[l][j-first(e.decomposition.pieces[first(e.pieces)+l-1][2])+1]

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
"""The task's intrinsic (I, Q, U, V) buffer for `nλ` wavelengths: grown, never shrunk, and used through a view of its first rows, so that
datasets of alternating wavelength counts allocate nothing."""
function _task_stokes!(task::_RayTask, nλ)
    size(task.stokes, 1) < nλ && (task.stokes = zeros(nλ, 4))
    view(task.stokes, 1:nλ, :)
end

# A ray's measured spectrum (response × scaled intrinsic spectrum) and its tangent and pullback: Stokes I of the scalar
# solver, or each of the dataset's components of the Stokes solver, one after the other
function _ray_measured!(M, task, ds::SphericalRayDataset, m, incident, populations)
    _ray_measured!(M, task, ds, ds.model.solver, m, incident, populations)
end
function _ray_measured!(M, task, ds, ::ScalarFormalSolver, m, incident, populations)
    I = task.intensity; ray_forward!(I, task.ray, ds.model, m, ds.wavelength_vacuum_m, incident; populations)
    I .*= ds.scale; mul!(M, ds.response, I)
end
function _ray_measured!(M, task, ds, ::AbstractStokesSolver, m, incident, populations)
    S = _task_stokes!(task, length(ds.wavelength_vacuum_m))
    ray_forward!(S, task.ray, ds.model, m, ds.wavelength_vacuum_m, incident; populations)
    _stokes_response!(M, ds, S)
end
function _ray_measured_jvp!(M, task, ds::SphericalRayDataset, m, t, incident, populations)
    _ray_measured_jvp!(M, task, ds, ds.model.solver, m, t, incident, populations)
end
function _ray_measured_jvp!(M, task, ds, ::ScalarFormalSolver, m, t, incident, populations)
    I = task.intensity; ray_jvp!(I, task.ray, ds.model, m, t, ds.wavelength_vacuum_m, incident; populations)
    I .*= ds.scale; mul!(M, ds.response, I)
end
function _ray_measured_jvp!(M, task, ds, ::AbstractStokesSolver, m, t, incident, populations)
    S = _task_stokes!(task, length(ds.wavelength_vacuum_m))
    ray_jvp!(S, task.ray, ds.model, m, t, ds.wavelength_vacuum_m, incident; populations)
    _stokes_response!(M, ds, S)
end
"""M = response × (scale .* S[:, c]) for each of the dataset's components c, one after the other (S is scaled in place)."""
function _stokes_response!(M, ds, S)
    n = size(ds.response, 1)
    for (k, c) in enumerate(ds.stokes)
        column = view(S, :, c); column .*= ds.scale; mul!(view(M, (k-1)*n+1:k*n), ds.response, column)
    end
    M
end
"""The intrinsic cotangent of a ray's measured cotangent `M`: Stokes I's into `task.intensity`, or each component's
into its column of the task's (I, Q, U, V) buffer (the others zero); then the ray's pullback into `b`. False, and
nothing done, when the cotangent is zero."""
function _ray_measured_vjp!(b, task, ds::SphericalRayDataset, M, v, g, m, populations)
    _ray_measured_vjp!(b, task, ds, ds.model.solver, M, v, g, m, populations)
end
function _ray_measured_vjp!(b, task, ds, ::ScalarFormalSolver, M, v, g, m, populations)
    I = task.intensity; mul!(I, transpose(ds.response), M); I .*= ds.scale
    all(iszero, I) && return false          # a ray without cotangent adds only zeros (a dense LM row seeds one pixel)
    incident = _unit_ray!(task, v, g)
    ray_vjp!(b, task.ray, ds.model, m, I, ds.wavelength_vacuum_m, incident; populations)
    true
end
function _ray_measured_vjp!(b, task, ds, ::AbstractStokesSolver, M, v, g, m, populations)
    S = _task_stokes!(task, length(ds.wavelength_vacuum_m)); fill!(S, 0.0); n = size(ds.response, 1)
    for (k, c) in enumerate(ds.stokes)
        column = view(S, :, c); mul!(column, transpose(ds.response), view(M, (k-1)*n+1:k*n)); column .*= ds.scale
    end
    all(iszero, S) && return false
    incident = _unit_ray!(task, v, g)
    ray_vjp!(b, task.ray, ds.model, m, S, ds.wavelength_vacuum_m, incident; populations)
    true
end

"""
    spherical_forward!(out, e, mesh, populations) -> out

Every ray's measured spectra (§6): `mesh` is the global `SphericalMeshAtmosphere` on the root (ignored elsewhere), or
every rank's own `LocalColumns` of a native height grid (sent straight to the ranks that read them),
`populations` the reference the datasets' synthesizers were built with. On the root, `out[d]` (measured, rays of
detector d) receives detector d's spectra; masked rays are 0 (the detector operator masks their pixels).
"""
function spherical_forward!(out, e::SphericalViewEngine, mesh, populations)
    v = e.view; root = isroot(e.context)
    e.timing[:send] = @elapsed if mesh isa LocalColumns
        _exchange_columns!(e, mesh)
    else
        _send_units!(e, root ? _mesh_arrays(mesh) : (), k -> _mesh_arrays(e.meshes[k]), :forward_units, e.cell_lengths[1])
    end
    e.timing[:rays] = @elapsed _each_item(e, _ray_items(e)) do task, k, unit, rays, l
        m = e.meshes[k]; spectra = e.measured[l]
        for j in rays
            g = unit.rays[j]; ds = e.datasets[ray_detector(v, g)]; incident = _unit_ray!(task, v, g); _, M = _task_buffers!(task, ds)
            _ray_measured!(M, task, ds, m, incident, populations); copyto!(spectra, _piece_start(e, l, j), M, 1, length(M))
        end
    end
    root && foreach(x -> fill!(x, 0.0), out)
    e.timing[:gather] = @elapsed _gather_spectra!(out, e, e.measured, :forward_spectra)
    out
end

"""Each local piece's cotangent (VJP), shaped as its unit's columns, made on first use."""
function _unit_lanes!(e::SphericalViewEngine)
    if isempty(e.lanes) && !isempty(e.pieces)
        append!(e.lanes, [SphericalMeshDual(e.meshes[u-first(e.units)+1]) for (u, _) in e.decomposition.pieces[e.pieces]])
    end
    e.lanes
end
"""Adds a piece's cotangent arrays (nz, ncells, 1[, levels]) into the packed `acc` (the order of `_pack_unit!`), element
by element on all threads (each element's sum keeps its order)."""
function _add_packed!(acc, src)
    o = 0
    for a in src; _add_at!(acc, o, a); o += length(a); end
    acc
end
# (the offset is an argument: captured by the threaded loop while it changes outside, it would be boxed, and every
# element access would allocate)
function _add_at!(acc, o, a::AbstractArray)
    Threads.@threads for i in 1:length(a)
        @inbounds acc[o+i] += a[i]
    end
    acc
end

"""The derivative buffers (each unit's mesh tangent, and each piece's rays' spectra tangents), made on first use."""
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
    _send_units!(e, root ? _mesh_arrays(mesh) : (), k -> _mesh_arrays(e.meshes[k]), :jvp_units, e.cell_lengths[1])
    _send_units!(e, root ? _dual_arrays(tangent) : (), k -> _dual_arrays(duals[k]), :jvp_tangent_units, e.cell_lengths[2])
    _each_item(e, _ray_items(e)) do task, k, unit, rays, l
        m = e.meshes[k]; t = duals[k]; spectra = e.tangent[l]
        for j in rays
            g = unit.rays[j]; ds = e.datasets[ray_detector(v, g)]; incident = _unit_ray!(task, v, g); _, M = _task_buffers!(task, ds)
            _ray_measured_jvp!(M, task, ds, m, t, incident, populations); copyto!(spectra, _piece_start(e, l, j), M, 1, length(M))
        end
    end
    root && foreach(x -> fill!(x, 0.0), out)
    _gather_spectra!(out, e, e.tangent, :jvp_spectra)
end

"""
    spherical_vjp!(bar, e, mesh, seeds, populations) -> bar

The pullback of every ray's measured spectra for their cotangents `seeds` (per detector, (measured, rays), on the root):
each piece's rays in order into the piece's own cotangent; each unit's pieces summed in piece order along the ranks
that hold them (the first starts from zero, each adds its pieces and passes the sum on); the sums folded into `bar` (a
zeroed `SphericalMeshDual` of the global mesh on the root, of (ln f)‾ and f̄) in unit order (§7).
"""
function spherical_vjp!(bar, e::SphericalViewEngine, mesh, seeds, populations)
    v = e.view; ctx = e.context; root = isroot(ctx); _unit_duals!(e); d = e.decomposition; me = ctx.rank
    _send_units!(e, root ? _mesh_arrays(mesh) : (), k -> _mesh_arrays(e.meshes[k]), :vjp_units, e.cell_lengths[1])
    _scatter_spectra!(e.tangent, e, seeds, :vjp_seeds)
    lanes = _unit_lanes!(e)
    # a piece whose rays have no cotangent is neither zeroed nor summed: it adds only zeros (a dense LM row seeds one pixel)
    live = fill(true, length(lanes))
    _each_item(e, _lane_items(e)) do task, k, unit, rays, l
        seed = e.tangent[l]; live[l] = !all(iszero, seed); live[l] || return
        m = e.meshes[k]; b = lanes[l]; fill!(b, 0.0)
        for j in rays
            g = unit.rays[j]; ds = e.datasets[ray_detector(v, g)]
            _, M = _task_buffers!(task, ds)
            copyto!(M, 1, seed, _piece_start(e, l, j), length(M))
            _ray_measured_vjp!(b, task, ds, M, v, g, m, populations)
        end
    end
    # each unit's cotangent, its pieces summed in piece order along the ranks holding them, then folded into the global
    # one in unit order (packed as the root reads a received buffer, so its own units fold alike)
    nx = v.box.nx; root && fill!(bar, 0.0)
    plan = _fold_plan!(e, root ? _dual_arrays(bar) : isempty(lanes) ? () : _dual_arrays(lanes[1]))
    for u in DistributedBridge.reduce_segments(plan)
        if me in unit_ranks(d, u)
            acc = DistributedBridge.segment_accumulator!(plan, u)
            for p in intersect(d.unit_piece[u]:d.unit_piece[u+1]-1, e.pieces)
                live[p-first(e.pieces)+1] && _add_packed!(acc, _dual_arrays(lanes[p-first(e.pieces)+1]))
            end
        end
        total = DistributedBridge.ordered_segment_reduce!(plan, u)
        root && _fold_cells!(_dual_arrays(bar), total, d.units[u].cells, nx)
    end
    bar
end

# The plan of the units' cotangents summed along their ranks and delivered to the root, made at its first use
# (collective); `arrays` (the root's cotangent, or a rank's first piece's) hold the cotangent's values per cell
function _fold_plan!(e::SphericalViewEngine, arrays)
    plan = get(e.plans, :vjp_fold, nothing)
    plan === nothing || return plan::DistributedBridge.SegmentReducePlan{Float64}
    cell = e.cell_lengths[2]; _check_cell_length(e, cell, arrays)
    d = e.decomposition
    e.plans[:vjp_fold] = DistributedBridge.SegmentReducePlan(e.context.bridge, Float64,
        [length(u.cells) * cell for u in d.units], [unit_ranks(d, u) for u in eachindex(d.units)]; buffer=e.buffer)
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
