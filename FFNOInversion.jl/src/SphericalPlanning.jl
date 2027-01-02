"""
Planning a spherical run (docs/views.md): the box that holds every ray of its
detectors (dx and dy each from the pixel footprints along that axis), what a run on it holds (rays, samples, memory,
inversion size), the coverage of its columns by the rays of valid pixels, and initial atmospheres carried into it.
Everything traces the rays with the run's own geometry (`SphericalView`, `trace_rays`, `ray_geometry!`).
"""

# ---------------------------------------------------------------------------------------------------------------------
# The box
# ---------------------------------------------------------------------------------------------------------------------

"""Box coordinates (x, y) [m] where the line of sight of detector pixel (p1, p2) meets the photosphere, or nothing."""
function _photosphere_xy(box::SphericalBox, o::SolarObserver, det::SphericalDetector, p1, p2)
    q = hpc_to_hgs_surface(o, pixel_to_world(det.wcs, p1, p2)...; radius_m=box.rsun_m)
    q === nothing ? nothing : box_coordinates(box, q)[1:2]
end

"""
    pixel_footprints(box, observer, detector) -> (fx, fy)

Each detector pixel's footprint on the photosphere along the box axes [m] (§10): with a and b the box displacements
between the photosphere points of the middles of the pixel's opposite sides, the extent along x of the parallelogram
they span is |a_x| + |b_x| (along y, |a_y| + |b_y|). NaN where a side's line of sight misses the photosphere.
"""
function pixel_footprints(box::SphericalBox, o::SolarObserver, det::SphericalDetector)
    fx = fill(NaN, det.nx, det.ny); fy = fill(NaN, det.nx, det.ny)
    Threads.@threads for j in 1:det.ny
        for i in 1:det.nx
            e = (_photosphere_xy(box, o, det, i + 0.5, j), _photosphere_xy(box, o, det, i - 0.5, j),
                 _photosphere_xy(box, o, det, i, j + 0.5), _photosphere_xy(box, o, det, i, j - 0.5))
            any(isnothing, e) && continue
            a = e[1] .- e[2]; b = e[3] .- e[4]
            fx[i, j] = abs(a[1]) + abs(b[1]); fy[i, j] = abs(a[2]) + abs(b[2])
        end
    end
    fx, fy
end

"""The angle [rad] of a detector's +x axis at the box centre, from box +x toward box +y."""
function _detector_angle(box::SphericalBox, o::SolarObserver, det::SphericalDetector)
    tx, ty, _ = hgs_to_hpc(o, box_point(box, 0.0, 0.0, 0.0)); p1, p2 = world_to_pixel(det.wcs, tx, ty)
    a = _photosphere_xy(box, o, det, p1 + 0.5, p2); b = _photosphere_xy(box, o, det, p1 - 0.5, p2)
    (a === nothing || b === nothing) && throw(ArgumentError("the box centre is at the limb, where the detector's axes " *
        "cannot be carried onto the photosphere: give rotation_deg"))
    atan(a[2] - b[2], a[1] - b[1])
end

"""The extent (xmin, xmax, ymin, ymax) [m] of every sample of the on-disc rays of `v` in its box coordinates, and the
largest STG distortion among them (§3)."""
function _sample_extent(v::SphericalView)
    box = v.box; parts = Vector{Vector{Float64}}(); guard = ReentrantLock()
    make() = (e = [Inf, -Inf, Inf, -Inf, 0.0]; lock(() -> push!(parts, e), guard); (RaySamples(), e))
    _each_index(ray_count(v), make) do (w, e), g
        r = solar_ray(v, g)
        ray_class(r.b, v.radii[1], box.rsun_m, v.radii[end]) in (:deep, :grazing) || return
        ray_samples!(w, r, v.radii; rsun=box.rsun_m, max_step_m=v.max_step_m)
        for s in w.s
            x, y, _ = box_coordinates(box, ray_point(r, s))
            e[1] = min(e[1], x); e[2] = max(e[2], x); e[3] = min(e[3], y); e[4] = max(e[4], y)
            e[5] = max(e[5], stg_distortion(box, x, y))
        end
    end
    extent = (minimum(p[1] for p in parts; init=Inf), maximum(p[2] for p in parts; init=-Inf),
        minimum(p[3] for p in parts; init=Inf), maximum(p[4] for p in parts; init=-Inf))
    all(isfinite, extent) || throw(ArgumentError("no ray of the detectors reaches the disc: nothing to plan"))
    extent, maximum(p[5] for p in parts)
end

"""
A planned box (§10) and what it was planned from: the view (observer, box, mesh heights, ray step, detectors with their
PSF halos), the detectors' PSF kernels, the finite footprints of every detector pixel along the box axes [m] (their
minimum sets dx and dy unless they were given), the margin [cells], the extent of every sample in box coordinates [m],
and the largest STG distortion among them.
"""
struct SphericalBoxPlan
    view::SphericalView
    kernels::Vector{Matrix{Float64}}
    footprint_x::Vector{Float64}
    footprint_y::Vector{Float64}
    margin_cells::Int
    extent::NTuple{4,Float64}
    distortion::Float64
end

"""
    plan_spherical_box(observer, detectors, kernels, z; rsun_m, center=nothing, rotation=nothing, dx_m=nothing,
                       dy_m=nothing, max_step_m=nothing, margin_cells=2, periodic) -> SphericalBoxPlan

The smallest box, in its orientation, that holds every sample of every ray of the detectors (§10). The detectors' halo
subpixels launch rays too, so the PSF support is held; `margin_cells` more are added on each side.
- **dx and dy** separately: the finest pixel footprint along each box axis on the photosphere, unless given.
- **The centre**, HGS (lon, lat) [rad]: given, or moved to the middle of the samples' extent until it stays there.
- **The rotation** [rad]: given, or the first detector's +x axis at the box centre.
- **nx and ny**: every sample's bilinear stencil inside the box, |x| < (nx − 1) dx / 2.
The ray step is `max_step_m`, by default min(dx, dy), as in the run.
"""
function plan_spherical_box(o::SolarObserver, detectors::AbstractVector{SphericalDetector}, kernels, z::AbstractVector;
                            rsun_m::Real=SOLAR_RADIUS_M, center=nothing, rotation=nothing, dx_m=nothing, dy_m=nothing,
                            max_step_m=nothing, margin_cells::Integer=2, periodic=fill(false, length(detectors)),
                            iterations::Integer=20)
    margin_cells >= 0 || throw(ArgumentError("margin_cells must not be negative"))
    length(kernels) == length(detectors) || throw(DimensionMismatch("one PSF kernel per detector"))
    first_detector = detectors[1]
    c = if center === nothing
        q = hpc_to_hgs_surface(o, pixel_to_world(first_detector.wcs, (first_detector.nx + 1) / 2,
            (first_detector.ny + 1) / 2)...; radius_m=rsun_m)
        q === nothing && throw(ArgumentError("the detector's centre is off the disc: give the box centre ([spherical.box])"))
        hgs_spherical(q)[1:2]
    else
        (Float64(center[1]), Float64(center[2]))
    end
    rot = rotation === nothing ? 0.0 : Float64(rotation)
    unit(c, rot, dx, dy) = SphericalBox(c...; rotation=rot, rsun_m, dx_m=dx, dy_m=dy, nx=1, ny=1)
    local view, fx, fy, extent, distortion
    for iteration in 1:iterations
        rotation === nothing && (rot += _detector_angle(unit(c, rot, 1.0, 1.0), o, first_detector))
        box = unit(c, rot, 1.0, 1.0); feet = [pixel_footprints(box, o, d) for d in detectors]
        fx = filter(isfinite, reduce(vcat, [vec(f[1]) for f in feet])); fy = filter(isfinite, reduce(vcat, [vec(f[2]) for f in feet]))
        isempty(fx) && throw(ArgumentError("no detector pixel's footprint lies on the photosphere"))
        dx = something(dx_m, minimum(fx)); dy = something(dy_m, minimum(fy))
        view = SphericalView(o, unit(c, rot, dx, dy), z, detectors; max_step_m=something(max_step_m, min(dx, dy)), periodic)
        extent, distortion = _sample_extent(view)
        center === nothing || break
        mid = ((extent[1] + extent[2]) / 2, (extent[3] + extent[4]) / 2)
        abs(mid[1]) <= 1e-6dx && abs(mid[2]) <= 1e-6dy && break
        iteration == iterations && throw(ArgumentError("the box centre did not settle in $iterations iterations"))
        c = hgs_spherical(box_point(view.box, mid..., 0.0))[1:2]
    end
    b = view.box; half = (max(-extent[1], extent[2]), max(-extent[3], extent[4]))
    # the strict inequality: a sample on the last cell centre would read one column beyond it
    nx = floor(Int, 2half[1] / b.dx_m) + 2 + 2margin_cells; ny = floor(Int, 2half[2] / b.dy_m) + 2 + 2margin_cells
    box = SphericalBox(b.lon, b.lat; rotation=b.rotation, rsun_m, dx_m=b.dx_m, dy_m=b.dy_m, nx, ny)
    SphericalBoxPlan(SphericalView(o, box, z, detectors; max_step_m=view.max_step_m, periodic),
        collect(Matrix{Float64}, kernels), fx, fy, margin_cells, extent, distortion)
end

"""The planned box as run configuration (§10): [spherical.box] (the centre in HGS, rotation, nx, ny) and [grid] dx_m,
dy_m."""
function spherical_plan_toml(plan::SphericalBoxPlan)
    b = plan.view.box
    Dict{String,Any}("spherical" => Dict{String,Any}("box" => Dict{String,Any}("center_hgs_deg" => [rad2deg(b.lon),
        rad2deg(b.lat)], "rotation_deg" => rad2deg(b.rotation), "nx" => b.nx, "ny" => b.ny)),
        "grid" => Dict{String,Any}("dx_m" => b.dx_m, "dy_m" => b.dy_m))
end

# ---------------------------------------------------------------------------------------------------------------------
# Coverage of the columns (§10)
# ---------------------------------------------------------------------------------------------------------------------

"""
    pixel_rays(view, table, kernels) -> Vector{Bool}

The solved rays that reach a valid pixel (§8): per detector, the subpixels in the truncated PSF support of a pixel that
is not masked. A ray that reaches only masked pixels constrains nothing.
"""
function pixel_rays(v::SphericalView, t::RayTable, kernels)
    used = fill(false, ray_count(v))
    for (d, det) in enumerate(v.detectors)
        o = v.offsets[d]; sx, sy = fine_shape(det); K = kernels[d]; rx, ry = det.halo; k = det.integration
        mask = SphericalDetectorImage(det, K, t.valid[o+1:o+sx*sy], 1).mask
        support = [(u, w) for u in -rx:rx, w in -ry:ry if K[u+rx+1, w+ry+1] > 0]
        for j in 1:det.ny, i in 1:det.nx
            mask[i, j] && continue
            for b in ry+(j-1)*k+1:ry+j*k, a in rx+(i-1)*k+1:rx+i*k, (u, w) in support
                1 <= a + u <= sx && 1 <= b + w <= sy && (used[o+a+u+(b+w-1)*sx] = true)
            end
        end
    end
    used .& t.valid
end

"""
The coverage of the box by the rays of valid pixels (§10): per mesh node (nz, nx, ny), the samples whose interpolation
stencil gives it a nonzero weight; per column, the rays that touch it and the lowest height at which one does (NaN
when none). `covered`: touched by some sample. `weak`: covered, but by fewer than `weak_rays` rays or only above
`weak_height_m`, its lower atmosphere unseen.
"""
struct SphericalCoverage
    samples::Array{Int32,3}
    rays::Matrix{Int32}
    deepest_m::Matrix{Float64}
    covered::Matrix{Bool}
    weak::Matrix{Bool}
    weak_rays::Int
    weak_height_m::Float64
end
"""The fraction of the covered columns that are weakly constrained."""
weak_fraction(c::SphericalCoverage) = count(c.weak) / max(count(c.covered), 1)

"""
    spherical_coverage(view, used; weak_rays, weak_height_m=0.0) -> SphericalCoverage

The coverage of the view's box by the rays `used` (`pixel_rays`), traced on all threads (integer counts, so their sum is
independent of the order).
"""
function spherical_coverage(v::SphericalView, used::AbstractVector{Bool}; weak_rays::Integer, weak_height_m::Real=0.0)
    box = v.box; nz = length(v.z); nx, ny = box.nx, box.ny; index = findall(used)
    samples = zeros(Int32, nz, nx, ny); rays = zeros(Int32, nx, ny); deepest = fill(Inf, nx, ny); guard = ReentrantLock()
    _each_index(length(index), () -> (RayWorkspace(), fill(false, nx * ny), Int[], Int[])) do (w, mark, columns, nodes), q
        ray_geometry!(w, box, solar_ray(v, index[q]), v.z; max_step_m=v.max_step_m, radii=v.radii)
        empty!(columns); empty!(nodes)
        for i in 1:length(w)
            k = w.k[i]; a = 1 - w.wz[i]; b = w.wz[i]; ix = w.ix[i]; iy = w.iy[i]; wh = w.wh[i]
            for c in 1:4
                wh[c] > 0 || continue
                column = ix[c] + (iy[c] - 1) * nx
                a > 0 && push!(nodes, k + (column - 1) * nz); b > 0 && push!(nodes, k + 1 + (column - 1) * nz)
                mark[column] || (mark[column] = true; push!(columns, column))
            end
        end
        lock(guard) do
            for node in nodes
                samples[node] += 1; column = cld(node, nz); deepest[column] = min(deepest[column], v.z[node-(column-1)*nz])
            end
            for column in columns; rays[column] += 1; end
        end
        for column in columns; mark[column] = false; end
    end
    covered = rays .> 0; deepest[.!covered] .= NaN
    weak = covered .& ((rays .< weak_rays) .| (deepest .> weak_height_m))
    SphericalCoverage(samples, rays, deepest, covered, weak, Int(weak_rays), Float64(weak_height_m))
end

"""
    control_columns(coverage, control_nx, control_ny) -> Matrix{Bool}

The nodes of a control variable on a control_nx × control_ny grid that are controls (§10): a node moves the box columns
within one control spacing of it (its hat function on the uniform control grid over the box; every column for a grid of
one), and it is a control only when one of them is covered. Columns touched by no valid sample keep the initial
atmosphere.
"""
function control_columns(c::SphericalCoverage, cnx::Integer, cny::Integer)
    nx, ny = size(c.covered)
    (cnx, cny) == (nx, ny) && return copy(c.covered)
    near(i, n, a, cn) = cn == 1 || n == 1 || abs((i - 1) / (n - 1) - (a - 1) / (cn - 1)) < 1 / (cn - 1)
    [any(c.covered[i, j] for i in 1:nx, j in 1:ny if near(i, nx, a, cnx) && near(j, ny, b, cny))
     for a in 1:cnx, b in 1:cny]
end

# ---------------------------------------------------------------------------------------------------------------------
# What a run on the planned box holds (§10)
# ---------------------------------------------------------------------------------------------------------------------

"""
    spherical_plan_summary(plan; measured, nλ, nranks=1, threads=Threads.nthreads(), levels=0, hydrogen=false,
                           derivatives=true, controls=nothing, horizontal=Dict(), size_cells=32, weak_rays=nothing,
                           weak_height_m=0.0, log=println) -> NamedTuple

What a run on the planned box holds (§10), computed as the run computes it:
- the rays (per class, wrapped, solved), the samples per solved ray (mean, maximum, total per state), the detector
  pixels and the masked ones;
- the decomposition and memory model of §7 for `nranks` ranks of `threads` tasks (`measured` samples per detector,
  `nλ` wavelengths of the longest window, `levels` population levels on the mesh);
- the coverage by the rays of valid pixels (`weak_rays` defaults to the rays of one pixel, integration²);
- for an inversion (`controls`, the [[inversion.controls]]): the controls, leaving out nodes no valid sample reaches,
  the residuals (valid pixels × measured samples), and `warning` when more than 5% of the covered columns are weakly
  constrained while the horizontal regularisation (`horizontal`, [regularization] horizontal) is zero for every
  controlled variable.
"""
function spherical_plan_summary(plan::SphericalBoxPlan; measured::AbstractVector{<:Integer}, nλ::Integer, nranks::Integer=1,
                                threads::Integer=Threads.nthreads(), levels::Integer=0, hydrogen::Bool=false,
                                derivatives::Bool=true, controls=nothing, horizontal=Dict{Symbol,Float64}(),
                                size_cells::Integer=32, weak_rays=nothing, weak_height_m::Real=0.0, log=println)
    v = plan.view; t = trace_rays(v)
    masks = [SphericalDetectorImage(det, plan.kernels[d], t.valid[v.offsets[d]+1:v.offsets[d+1]], 1).mask
        for (d, det) in enumerate(v.detectors)]
    coverage = spherical_coverage(v, pixel_rays(v, t, plan.kernels);
        weak_rays=something(weak_rays, maximum(d.integration^2 for d in v.detectors)), weak_height_m)
    decomposition = decompose_rays(v, t; nranks, threads, measured=collect(Int, measured), levels, hydrogen, derivatives,
        nλ, size_cells, log)
    solved = t.nsamples[t.valid]
    residuals = sum(count(.!m) * measured[d] for (d, m) in enumerate(masks))
    parameters = controls === nothing ? nothing :
        sum(length(c.nodes) * count(control_columns(coverage, c.control_nx, c.control_ny)) for c in controls)
    uncovered = controls === nothing ? nothing : sum(length(c.nodes) * c.control_nx * c.control_ny for c in controls)
    regularised = controls !== nothing && any(get(horizontal, c.variable, 0.0) > 0 for c in controls)
    (; box=v.box, nz=length(v.z), rays=length(t.valid),
       classes=[c => count(==(UInt8(i)), t.class) for (i, c) in enumerate(RAY_CLASSES)], wrapped=count(t.wrapped),
       solved=count(t.valid), samples_mean=isempty(solved) ? 0.0 : sum(Int, solved) / length(solved),
       samples_max=Int(maximum(solved; init=0)), samples_total=sum(Int, solved; init=0), pixels=sum(length, masks),
       masked=sum(count, masks), decomposition, memory=decomposition.models[decomposition.kind], coverage,
       untouched=count(.!coverage.covered), weak=count(coverage.weak), weak_fraction=weak_fraction(coverage), residuals,
       parameters, parameters_all_columns=uncovered,
       warning=controls !== nothing && weak_fraction(coverage) > 0.05 && !regularised)
end

"""The planner's report (§10), one line per item."""
function spherical_plan_report(plan::SphericalBoxPlan, s)
    b = s.box; km(x) = round(x / 1e3; sigdigits=5); gib(x) = round(x / 2^30; sigdigits=4); pct(x) = round(100x; sigdigits=3)
    q(f) = (km(minimum(f)), km(sort(f)[cld(length(f), 2)]), km(maximum(f)))
    m = s.memory; r = argmax(rank_bytes(m)); nr = length(m.owned)
    lines = ["SPHERICAL plan box: centre (lon, lat) = ($(rad2deg(b.lon)), $(rad2deg(b.lat)))°, rotation " *
        "$(rad2deg(b.rotation))°, dx $(km(b.dx_m)) km, dy $(km(b.dy_m)) km; nx × ny × nz = $(b.nx) × $(b.ny) × $(s.nz) " *
        "($(b.nx * b.ny * s.nz) mesh nodes), margin $(plan.margin_cells) cells",
        "SPHERICAL plan pixel footprints on the photosphere [km], min / median / max: along x $(q(plan.footprint_x)), " *
        "along y $(q(plan.footprint_y))",
        "SPHERICAL plan rays: $(s.rays) ($(join(["$(c) $(n)" for (c, n) in s.classes], ", "))), wrapped $(s.wrapped), " *
        "solved $(s.solved); samples per solved ray mean $(round(s.samples_mean; sigdigits=4)), maximum $(s.samples_max); " *
        "$(s.samples_total) samples per state",
        "SPHERICAL plan pixels: $(s.pixels), masked $(s.masked); STG distortion over every sample " *
        "$(pct(plan.distortion))%",
        "SPHERICAL plan memory: $(s.decomposition.kind), $(length(s.decomposition.units)) units; for $nr ranks the " *
        "largest (rank $(r - 1)) holds $(gib(peak_bytes(m))) GiB (owned $(gib(m.owned[r])), halo $(gib(m.halo[r])), rays " *
        "$(gib(m.rays[r])), tasks $(gib(m.tasks[r]))); the root $(gib(m.root)) GiB more",
        "SPHERICAL plan coverage: $(count(s.coverage.covered)) of $(b.nx * b.ny) columns covered, $(s.untouched) touched " *
        "by no valid sample (not controls), $(s.weak) weakly constrained ($(pct(s.weak_fraction))% of the covered: fewer " *
        "than $(s.coverage.weak_rays) rays, or seen only above $(km(s.coverage.weak_height_m)) km)"]
    if s.parameters !== nothing
        push!(lines, "SPHERICAL plan inversion: $(s.parameters) controls ($(s.parameters_all_columns) without the " *
            "coverage), $(s.residuals) residuals; LM vectors of $(s.parameters) and $(s.residuals) values " *
            "($(gib(8s.parameters)) and $(gib(8s.residuals)) GiB each)")
        s.warning && push!(lines, "SPHERICAL plan WARNING: $(pct(s.weak_fraction))% of the covered columns are weakly " *
            "constrained, and [regularization] horizontal is zero for every controlled variable: they are held by nothing")
    else
        push!(lines, "SPHERICAL plan residuals: $(s.residuals) (valid pixels × measured samples)")
    end
    lines
end

# ---------------------------------------------------------------------------------------------------------------------
# Initial atmospheres in the box (§10)
# ---------------------------------------------------------------------------------------------------------------------

"""
    column_crossings(box, observer, z_ref) -> (tx, ty, mu)

Where each column's radial line crosses the height z_ref, as the observer sees it: HPC (Tx, Ty) [rad] and μ there
(the cosine between the vertical and the direction to the observer), each (nx, ny).
"""
function column_crossings(box::SphericalBox, o::SolarObserver, z_ref::Real)
    eye = hgs_cartesian(o.lon, o.lat, o.distance_m); tx = zeros(box.nx, box.ny); ty = zeros(box.nx, box.ny); mu = zeros(box.nx, box.ny)
    for j in 1:box.ny, i in 1:box.nx
        x, y = cell_center(box, i, j); p = box_point(box, x, y, z_ref); d = _sub(eye, p)
        tx[i, j], ty[i, j], _ = hgs_to_hpc(o, p); mu[i, j] = _dot(d, box_direction(box, x, y)) / _norm(d)
    end
    tx, ty, mu
end

_bracket_pixel(p, n) = n == 1 ? (1, 0.0) : (i0 = clamp(floor(Int, p), 1, n - 1); (i0, clamp(p - i0, 0.0, 1.0)))

"""
    map_to_columns(maps, wcs, box, observer, z_ref) -> (columns, outside)

Observer-frame maps (..., n1, n2) on the pixels of the detector WCS `wcs` carried into the box (§10): every column
takes the maps' values where its radial line crosses the height z_ref, bilinear in the detector's pixel coordinates.
A crossing outside the maps takes the value at their nearest edge; `outside` counts those columns. A column whose
crossing faces away from the observer (μ ≤ 0) is refused.
"""
function map_to_columns(maps::AbstractArray, wcs::ZenithalWCS, box::SphericalBox, o::SolarObserver, z_ref::Real)
    n1, n2 = size(maps)[end-1:end]; lead = size(maps)[1:end-2]; src = reshape(maps, :, n1, n2)
    out = zeros(size(src, 1), box.nx, box.ny); tx, ty, mu = column_crossings(box, o, z_ref)
    all(>(0), mu) || throw(ArgumentError("$(count(<=(0), mu)) box columns cross z = $(z_ref) m beyond the limb, unseen"))
    outside = 0
    for j in 1:box.ny, i in 1:box.nx
        p1, p2 = world_to_pixel(wcs, tx[i, j], ty[i, j])
        1 <= p1 <= n1 && 1 <= p2 <= n2 || (outside += 1)
        i0, a = _bracket_pixel(p1, n1); j0, b = _bracket_pixel(p2, n2); i1 = min(i0 + 1, n1); j1 = min(j0 + 1, n2)
        for l in axes(src, 1)
            out[l, i, j] = (1 - a) * (1 - b) * src[l, i0, j0] + a * (1 - b) * src[l, i1, j0] +
                (1 - a) * b * src[l, i0, j1] + a * b * src[l, i1, j1]
        end
    end
    reshape(out, lead..., box.nx, box.ny), outside
end

"""
    project_velocity(vlos, box, observer, z_ref; projection=:los) -> (vx, vy, vz)

Box velocities (..., nx, ny) from line-of-sight velocities `vlos` [m/s, positive toward the observer] carried into the
columns (§10): `:los` puts the whole velocity along the line of sight at the column's crossing of z_ref, v = v_los n̂ in
the local box basis; `:radial` along the vertical, vz = v_los / μ (refused where μ < 0.1, which would amplify the noise
more than tenfold).
"""
function project_velocity(vlos::AbstractArray, box::SphericalBox, o::SolarObserver, z_ref::Real; projection::Symbol=:los)
    projection in (:los, :radial) || throw(ArgumentError("velocity_projection must be \"los\" or \"radial\""))
    eye = hgs_cartesian(o.lon, o.lat, o.distance_m); V = reshape(vlos, :, box.nx, box.ny)
    vx = zeros(size(V)); vy = zeros(size(V)); vz = zeros(size(V))
    for j in 1:box.ny, i in 1:box.nx
        x, y = cell_center(box, i, j); p = box_point(box, x, y, z_ref); d = _sub(eye, p); d = _scale(1 / _norm(d), d)
        xh, yh, rh = box_basis(box, x, y); n = (_dot(d, xh), _dot(d, yh), _dot(d, rh))
        if projection === :los
            @views vx[:, i, j] .= n[1] .* V[:, i, j]; @views vy[:, i, j] .= n[2] .* V[:, i, j]
            @views vz[:, i, j] .= n[3] .* V[:, i, j]
        else
            n[3] >= 0.1 || throw(ArgumentError("velocity_projection = \"radial\" at μ = $(round(n[3]; sigdigits=3)) < " *
                "0.1 (column $i, $j): v_los/μ amplifies the noise more than tenfold; use \"los\""))
            @views vz[:, i, j] .= V[:, i, j] ./ n[3]
        end
    end
    shape = size(vlos); reshape(vx, shape), reshape(vy, shape), reshape(vz, shape)
end

"""
    image_columns(field, box, observer, detector, z_ref) -> (nx_d, ny_d)

A column field (nx, ny) as the detector's pixel-centre rays see it where they cross the height z_ref: bilinear in box
coordinates over the cell centres, periodic as the rays sample the mesh. The way back of `map_to_columns`, to check
that a map carried into the box returns its footprint (§12). NaN where a ray misses that height.
"""
function image_columns(field::AbstractMatrix, box::SphericalBox, o::SolarObserver, det::SphericalDetector, z_ref::Real)
    out = fill(NaN, det.nx, det.ny)
    for j in 1:det.ny, i in 1:det.nx
        q = hpc_to_hgs_surface(o, pixel_to_world(det.wcs, i, j)...; radius_m=box.rsun_m + z_ref); q === nothing && continue
        x, y, _ = box_coordinates(box, q); fx = x / box.dx_m + (box.nx + 1) / 2; fy = y / box.dy_m + (box.ny + 1) / 2
        i0 = floor(Int, fx); j0 = floor(Int, fy); a = fx - i0; b = fy - j0
        i1 = mod1(i0 + 1, box.nx); j1 = mod1(j0 + 1, box.ny); i0 = mod1(i0, box.nx); j0 = mod1(j0, box.ny)
        out[i, j] = (1 - a) * (1 - b) * field[i0, j0] + a * (1 - b) * field[i1, j0] + (1 - a) * b * field[i0, j1] +
            a * b * field[i1, j1]
    end
    out
end

# ---------------------------------------------------------------------------------------------------------------------
# From a run configuration (tools/plan_spherical_box.jl, tools/map_to_box.jl)
# ---------------------------------------------------------------------------------------------------------------------

"""The native vertical coordinate [atmosphere] vertical_coordinate names (log10tau500 without it)."""
function _configured_vertical(atmos)
    name = lowercase(String(get(atmos, "vertical_coordinate", "log10tau500")))
    name in ("z", "z_m") ? :z_m : name in ("log10tau500", "logtau500") ? :log10tau500 : name == "log10m" ? :log10m :
        throw(ArgumentError("atmosphere.vertical_coordinate must be \"z\", \"log10tau500\" or \"log10m\""))
end

"""
A spherical view of a run configuration, before any atmosphere exists: the camera configuration, the view's name and
dataset indices, their pointing headers, the observer, and the observers of every spherical view (for an HPC box
centre seen from another view).
"""
function _spherical_run_view(cfg, base, view)
    mc = _multi_camera_config!(deepcopy(cfg), base; forward_only=true)
    has_spherical_views(mc) || throw(ArgumentError("the configuration has no spherical view"))
    ncart = length(mc.views); names = mc.view_names[ncart+1:end]
    name = view === nothing ? (length(names) == 1 ? only(names) : throw(ArgumentError("the configuration has spherical " *
        "views $(join(names, ", ")): name the one to use"))) : String(view)
    name in names || throw(ArgumentError("no spherical view $name (spherical views: $(join(names, ", ")))"))
    byview = Dict(n => [i for (i, d) in enumerate(mc.datasets) if d["view"] == n] for n in names)
    headers = Dict(i => _spherical_pointing(mc.datasets[i]) for n in names for i in byview[n])
    observers = Dict(n => _spherical_observer(n, mc.spherical_views[findfirst(==(n), names)],
        [(mc.datasets[i]["name"], headers[i]) for i in byview[n]]) for n in names)
    (; mc, name, datasets=byview[name], headers, observer=observers[name], observers)
end

"""The box centre (HGS lon, lat [rad]) [spherical.box] gives, or nothing."""
function _configured_center(s::SphericalConfig, observers)
    s.center_frame === nothing && return nothing
    s.center_frame === :hgs && return (deg2rad(s.center[1]), deg2rad(s.center[2]))
    q = hpc_to_hgs_surface(observers[s.center_view], s.center[1] * ARCSEC, s.center[2] * ARCSEC; radius_m=s.rsun_m)
    q === nothing && throw(ArgumentError("[spherical.box] center_hpc_arcsec is off the disc"))
    hgs_spherical(q)[1:2]
end

"""The measured samples of a spherical dataset: its wavelength_angstrom, or the wavelengths of its observation file."""
function _measured_count(raw)
    haskey(raw, "wavelength_angstrom") && return length(raw["wavelength_angstrom"])
    haskey(raw, "file") || throw(ArgumentError("dataset $(raw["name"]): no wavelength_angstrom and no observation file"))
    h5open(f -> length(read(f[get(raw, "wavelength_dataset", "wavelength_m")])), raw["file"], "r")
end

"""
    plan_spherical_run(path; view=nothing, margin_cells=2, dx_m=nothing, dy_m=nothing, nranks=1,
                       threads=Threads.nthreads(), levels=0, weak_rays=nothing, weak_height_m=0.0, log=println)
        -> (plan, summary)

Plans the box of a run configuration (tools/plan_spherical_box.jl): from its spherical view and datasets (pointing,
PSF, measured samples), [spherical] (R, the ray step, the work-unit size, and the box centre and rotation where
[spherical.box] gives them), the fixed population mesh, and for an inversion its [[inversion.controls]] and
[regularization] horizontal. No atmosphere is needed: the plan says what it must be. The report is logged with `log`.
"""
function plan_spherical_run(path::AbstractString; view=nothing, margin_cells::Integer=2, dx_m=nothing, dy_m=nothing,
                            nranks::Integer=1, threads::Integer=Threads.nthreads(), levels::Integer=0, weak_rays=nothing,
                            weak_height_m::Real=0.0, log=println, expanded::Bool=false)
    cfg, _ = _read_run_toml(path; expanded); base = dirname(abspath(path)); r = _spherical_run_view(cfg, base, view)
    mc = r.mc; s = mc.spherical; observer = r.observer
    lines = Dict(String(l["name"]) => l for l in get(cfg, "lines", Any[]))
    detectors = SphericalDetector[]; kernels = Matrix{Float64}[]; measured = Int[]; nλ = 0; periodic = Bool[]
    for i in r.datasets
        raw = mc.datasets[i]; spatial = get(raw, "spatial", Dict{String,Any}()); wcs = ZenithalWCS(r.headers[i])
        observed = haskey(raw, "file") ? h5open(f -> size(_from_atmosphere_storage(read(f[get(raw, "intensity_dataset",
            "intensity")]), Symbol(get(raw, "storage_order", "python"))))[end-1:end], raw["file"], "r") : nothing
        shape = _detector_shape(raw, r.headers[i], observed)
        k = Int(get(spatial, "integration_subpixels", 1)); psf = get(spatial, "psf", "none") == "none"
        kernel = _spherical_psf(raw, psf ? 1.0 : detector_pixel_angle(wcs), k, observer.distance_m)
        push!(detectors, SphericalDetector(wcs, shape...; integration=k, halo=(size(kernel) .- 1) .÷ 2))
        push!(kernels, kernel); push!(measured, _measured_count(raw)); push!(periodic, Bool(get(raw, "include_periodic_fill", false)))
        nλ = max(nλ, Int(_required(lines[only(raw["lines"])], "count")))
    end
    inversion = String(get(cfg, "mode", "inversion")) != "forward" && get(get(cfg, "solver", Dict()), "max_iterations", 1) != 0
    kind = _configured_vertical(get(cfg, "atmosphere", Dict{String,Any}()))
    mesh = _population_mesh(get(cfg, "population", Dict{String,Any}()), kind; spherical=true)
    mesh === nothing && throw(ArgumentError("spherical views need the fixed population mesh ([population.mesh])"))
    z = reverse(Float64.(population_mesh(mesh)))
    rotation = haskey(get(get(cfg, "spherical", Dict()), "box", Dict()), "rotation_deg") ? deg2rad(s.rotation_deg) : nothing
    plan = plan_spherical_box(observer, detectors, kernels, z; rsun_m=s.rsun_m, center=_configured_center(s, r.observers),
        rotation, dx_m, dy_m, max_step_m=s.max_step_m, margin_cells, periodic)
    controls = inversion && haskey(cfg, "inversion") ? _controls(cfg["inversion"], kind) : nothing
    horizontal = _regularization(get(cfg, "regularization", Dict{String,Any}())).horizontal
    summary = spherical_plan_summary(plan; measured, nλ, nranks, threads, levels, derivatives=inversion, controls,
        horizontal, size_cells=s.work_unit_cells, weak_rays, weak_height_m, log)
    foreach(log, spherical_plan_report(plan, summary))
    (plan=plan, summary=summary)
end

"""Logical (z, y, x) of an atmosphere array in the file's storage order, written back (the reverse of the reader)."""
_to_atmosphere_storage(value, storage_order::Symbol) = _from_atmosphere_storage(value, storage_order)

"""
    map_to_box(path, out; prior=nothing, maps=nothing, maps_wcs=nothing, maps_hdu=1, reference_height_m=0.0,
               velocity_projection=:los, view=nothing) -> out

Writes the initial atmosphere of a spherical run into its box, and records the box (group `spherical_box`; §10;
tools/map_to_box.jl). The box comes from the run configuration `path`: [spherical.box] with its centre, rotation, nx
and ny, and [grid] dx_m and dy_m, as the planner writes them; with [[observations]] it is planned here from their
footprints unless [spherical.box] gives it. The datasets are those [atmosphere.datasets] names, in its
storage order, the columns (z, y, x), and x_m, y_m the cell centres in box coordinates. Exactly one source:
- `prior`: an HDF5 file of one column (the vertical axis and every field, 1-D), the same in every column;
- `maps`: an HDF5 file of observer-frame columns (z, y, x) on the detector pixels of `maps_wcs` (a FITS header; by
  default the view's first dataset's pointing), such as a 1.5-D inversion's atmosphere. Every box column takes the
  column seen where its radial line crosses `reference_height_m`, an approximation for slanted rays. The maps' vz is the
  line-of-sight velocity (in the run's vz_positive sign), carried into the box by `velocity_projection` (`:los` or
  `:radial`); their vx and vy are not used, nor is a local magnetic field.
Where [atmosphere.datasets] names them in the observer's frame (vlos, vx_sky, vy_sky; Blos, Bhor, azi) the box file holds
them in the run's own ([frame] reference): a prior's are taken to be in it, a map's are in the frame of the maps'
observer and image and are turned into it. The depth axis is copied as it is, the columns' own.
Nothing else is read: no truth enters.
"""
function map_to_box(path::AbstractString, out::AbstractString; prior=nothing, maps=nothing, maps_wcs=nothing,
                    maps_hdu::Integer=1, reference_height_m::Real=0.0, velocity_projection::Symbol=:los, view=nothing,
                    expanded::Bool=false)
    (prior === nothing) == (maps === nothing) && throw(ArgumentError("give exactly one source: prior or maps"))
    cfg, observed = _read_run_toml(path; expanded); base = dirname(abspath(path)); atmos = _required(cfg, "atmosphere")
    if observed && lowercase(String(get(cfg, "geometry", "spherical"))) == "cartesian"
        prior === nothing && throw(ArgumentError("a Cartesian run's columns are the reference observation's pixels: give their " *
            "atmosphere directly as initial_atmosphere_file, or a prior here"))
        return _prior_to_flat_grid(cfg, out, prior)
    end
    if observed                             # the box from the observations' footprints, the maps on the first one's pixels
        _plan_observation_box!(cfg, base); view = something(view, cfg["views"][1]["name"])
    end
    datasets = _required(atmos, "datasets"); order = Symbol(lowercase(String(get(atmos, "storage_order", "julia"))))
    sign = _vz_positive(atmos) === :down ? -1.0 : 1.0
    r = _spherical_run_view(cfg, base, view); s = r.mc.spherical; grid = _required(cfg, "grid")
    c = _configured_center(s, r.observers)
    (c === nothing || s.nx === nothing || s.ny === nothing) && throw(ArgumentError("map_to_box needs [spherical.box] " *
        "with the centre, nx and ny (tools/plan_spherical_box.jl writes them)"))
    box = SphericalBox(c...; rotation=deg2rad(s.rotation_deg), rsun_m=s.rsun_m, dx_m=Float64(_required(grid, "dx_m")),
        dy_m=Float64(_required(grid, "dy_m")), nx=s.nx, ny=s.ny)
    vertical = only(k for k in ("logtau500", "z_m", "log10m") if haskey(datasets, k))
    scalars = [k for k in ("temperature", "vturb", "ne", "rho", "pgas") if haskey(datasets, k)]
    _vector_datasets(datasets)              # one frame each, complete
    observer_v = haskey(datasets, "vlos"); observer_b = haskey(datasets, "Blos")
    velocity = observer_v ? [k for k in ("vlos", "vx_sky", "vy_sky") if haskey(datasets, k)] : ["vx", "vy", "vz"]
    magnetic = observer_b ? ["Blos", "Bhor", "azi"] : [k for k in ("Bx", "By", "Bz") if haskey(datasets, k)]
    haskey(datasets, "hydrogen_populations") && throw(ArgumentError("map_to_box does not carry hydrogen populations"))
    fields = Dict{String,Array{Float64,3}}(); note = ""; axis = Float64[]
    if prior !== nothing
        h5open(prior, "r") do f
            axis = vec(Float64.(read(f[datasets[vertical]]))); nz = length(axis)
            for k in [scalars; velocity; magnetic]
                v = vec(Float64.(read(f[datasets[k]]))); length(v) == nz || throw(DimensionMismatch("prior $k has " *
                    "$(length(v)) points, the vertical axis $nz"))
                fields[k] = repeat(reshape(v, nz, 1, 1), 1, box.nx, box.ny)
            end
        end
        observer_v || (fields["vz"] .*= sign)   # vz positive up, as the maps' projection gives it
        note = "prior: $(abspath(prior)), one column replicated over the box"
    else
        isempty(magnetic) || observer_b || throw(ArgumentError("map_to_box carries a magnetic field from maps in the " *
            "observer's frame only: name Blos, Bhor and azi in [atmosphere.datasets]"))
        (observer_v || observer_b) && velocity_projection !== :los && throw(ArgumentError("velocity_projection is for maps of vz"))
        wcs = ZenithalWCS(maps_wcs === nothing ? r.headers[first(r.datasets)] : _fits_header(maps_wcs, Int(maps_hdu)))
        outside = 0; vectors = Dict{String,Array{Float64,3}}()
        h5open(maps, "r") do f
            axis = vec(Float64.(read(f[datasets[vertical]])))
            read_zxy(k) = _zyx_to_zxy(Float64.(_time_slice(_from_atmosphere_storage(read(f[datasets[k]]), order), 1, 3, k)))
            for k in (observer_v ? scalars : [scalars; "vz"])
                v, n = map_to_columns(read_zxy(k), wcs, box, r.observer, reference_height_m); outside = max(outside, n)
                size(v, 1) == length(axis) || throw(DimensionMismatch("maps $k have $(size(v, 1)) heights, the axis $(length(axis))"))
                fields[k] = v
            end
            onto(v) = first(map_to_columns(v, wcs, box, r.observer, reference_height_m))
            observer_v && for k in velocity; vectors[k] = onto(read_zxy(k)); end
            if observer_b                   # the azimuth through the transverse field's two components
                h, az = read_zxy("Bhor"), read_zxy("azi"); vectors["Blos"] = onto(read_zxy("Blos"))
                vectors["B1"] = onto(h .* cos.(az)); vectors["B2"] = onto(h .* sin.(az))
            end
        end
        if observer_v || observer_b
            from = observer_axes(column_frame(box, r.observer, first(image_axes(wcs)), "maps"))
            to = observer_axes(s.reference === nothing ? ViewGeometry() :
                column_frame(box, _view_observer(r.mc, s.reference)..., s.reference))
            none = zeros(length(axis), box.nx, box.ny)
        end
        if observer_v
            v = _change_axes((vectors["vlos"], get(vectors, "vx_sky", none), get(vectors, "vy_sky", none)), from, to)
            for (k, x) in zip(("vlos", "vx_sky", "vy_sky"), v)
                haskey(datasets, k) ? (fields[k] = x) : maximum(abs, x) > 1e-6 * max(1.0, maximum(abs, v[1])) && throw(ArgumentError(
                    "the maps' velocity has a component $k in the run's frame: name $k in [atmosphere.datasets]"))
            end
        end
        if observer_b
            b = _change_axes((vectors["Blos"], vectors["B1"], vectors["B2"]), from, to)
            fields["Blos"] = b[1]; fields["Bhor"] = hypot.(b[2], b[3]); fields["azi"] = atan.(b[3], b[2])
        end
        if !observer_v
            vx, vy, vz = project_velocity(sign .* fields["vz"], box, r.observer, reference_height_m; projection=velocity_projection)
            fields["vx"] = vx; fields["vy"] = vy; fields["vz"] = vz
        end
        note = "maps: $(abspath(maps)), each column the observer-frame column seen where its radial line crosses " *
            "z = $(reference_height_m) m (an approximation for slanted rays); velocities: line of sight projected " *
            "$(velocity_projection); $outside columns outside the maps took their nearest edge"
    end
    observer_v || (fields["vz"] = sign .* fields["vz"])     # back to the file's vz sign
    mkpath(dirname(abspath(out)))
    h5open(out, "w") do f
        f[datasets[vertical]] = axis
        for (k, v) in fields
            f[datasets[k]] = _to_atmosphere_storage(permutedims(v, (1, 3, 2)), order)
        end
        haskey(datasets, "x_m") && (f[datasets["x_m"]] = [cell_center(box, i, 1)[1] for i in 1:box.nx])
        haskey(datasets, "y_m") && (f[datasets["y_m"]] = [cell_center(box, 1, j)[2] for j in 1:box.ny])
        write_spherical_box!(f, box)
        attributes(f)["initial_atmosphere_source"] = note
        attributes(f)["reference_height_m"] = Float64(reference_height_m)
        attributes(f)["velocity_projection"] = String(velocity_projection)
    end
    out
end

# ---------------------------------------------------------------------------------------------------------------------
# The inversion's controls (Phase 7): those no valid sample reaches are held
# ---------------------------------------------------------------------------------------------------------------------

"""
    hold_uncovered_controls(layout, model, context) -> layout

The control layout of a run whose datasets are all spherical, with the controls that no valid sample reaches held at
their start (§10): a control node is held when no column a valid pixel's rays touch lies within one control spacing of
it (`control_columns`), at every vertical node of every variable. Computed on the root (the others return `layout`);
a run with a Cartesian dataset is returned unchanged (a Cartesian camera sees every column). Logs what it holds.
"""
function hold_uncovered_controls(layout::ControlMapLayout, model, context)
    o = model.observation
    isroot(context) && o isa CameraObservation && !isempty(o.datasets) &&
        all(d -> d isa SphericalCameraDataset, o.datasets) || return layout
    covered = nothing
    for v in unique(objectid, [d.view for d in o.datasets])
        ds = [d for d in o.datasets if d.view === v]
        kernels = [only(d.op.kernel for d in ds if d.detector == k) for k in eachindex(v.detectors)]
        c = spherical_coverage(v, pixel_rays(v, first(ds).table, kernels); weak_rays=1).covered
        covered = covered === nothing ? c : covered .| c
    end
    held = isempty(layout.held) ? fill(false, layout.parameter_count) : copy(layout.held)   # fixed nodes stay held
    for (spec, range) in zip(layout.specs, layout.ranges)
        n, cnx, cny = size(spec.initial)
        reached = control_columns(SphericalCoverage(zeros(Int32, 0, 0, 0), zeros(Int32, 0, 0), zeros(0, 0), covered,
            fill(false, size(covered)), 1, 0.0), cnx, cny)
        for b in 1:cny, a in 1:cnx, node in 1:n
            held[range[node+(a-1)*n+(b-1)*n*cnx]] |= !reached[a, b]
        end
    end
    _log_line(context, "SPHERICAL controls held at their start (no valid sample reaches them): $(count(held)) of " *
        "$(length(held)); columns reached $(count(covered)) of $(length(covered))")
    hold_controls(layout, held)
end
