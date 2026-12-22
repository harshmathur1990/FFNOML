# The observer's frame of a spherical run (docs/views.md, "The observer's frame"): its axes at every column of the box, and
# the atmosphere as each instrument sees it.

"""The angle [rad] of a detector's +x axis from the helioprojective +Tx axis toward +Ty, and whether its y axis is
mirrored (a left-handed image)."""
image_axes(w::ZenithalWCS) = atan(w.cd[3], w.cd[1]), w.cd[1] * w.cd[4] - w.cd[2] * w.cd[3] < 0

"""The matrix taking (Q, U) from the observer's helioprojective axes (+Tx, +Ty) to the detector's (`_turn_stokes!`): a turn
by twice the angle of its +x axis, and U negated when the image is mirrored."""
function detector_stokes_matrix(w::ZenithalWCS)
    α, mirrored = image_axes(w); s, c = sincos(2α); f = mirrored ? -1.0 : 1.0
    (c, s, -f * s, f * c)
end

"""(n, e1, e2) in the local box basis at the HGS point `p` with box coordinates (x, y), for the observer `o`: n toward the
observer, e1 the direction at the angle `α` from +Tx toward +Ty on the sky (an image's +x axis), e2 = n × e1."""
function _axes_at_point(box::SphericalBox, o::SolarObserver, p::Vec3, x, y, α)
    r = SolarRay(o, hgs_to_hpc(o, p)[1:2]...); s, c = sincos(α); b = box_basis(box, x, y)
    f1 = _add(_scale(c, r.e1), _scale(s, r.e2)); f2 = _cross(r.n, f1); in_box(u) = (_dot(u, b[1]), _dot(u, b[2]), _dot(u, b[3]))
    in_box(r.n), in_box(f1), in_box(f2)
end

"""
    column_frame(box, observer, α, reference) -> ColumnFrame

The frame of `observer` at every column of the box, taken where the column crosses the photosphere (z = 0): one frame per
column, although the rays through its other heights differ by the angle those heights subtend. `α` is the angle of the
image's +x axis from solar west (+Tx) toward north (+Ty). The depth shift log₁₀ μ stops at μ = `NODE_MU_FLOOR`: columns
nearer the limb, or beyond it, which only slanted rays through their upper layers see, keep that shift.
"""
function column_frame(box::SphericalBox, o::SolarObserver, α::Real, reference::AbstractString)
    new() = zeros(1, box.nx, box.ny); three() = (new(), new(), new()); n, e1, e2 = three(), three(), three()
    log10mu = zeros(box.nx, box.ny)
    for j in 1:box.ny, i in 1:box.nx
        x, y = cell_center(box, i, j); a = _axes_at_point(box, o, box_point(box, x, y, 0.0), x, y, α)
        for (field, u) in zip((n, e1, e2), a), k in 1:3; field[k][1, i, j] = u[k]; end
        log10mu[i, j] = log10(max(a[1][3], NODE_MU_FLOOR))
    end
    ColumnFrame(n, e1, e2, log10mu, String(reference))
end

"""Columns' vectors (nz, nx, ny) given by their components along the axes `from` as components along the axes `to`
(both `observer_axes`, in the same local basis)."""
function _change_axes(components, from, to)
    v = ntuple(k -> sum(from[a][k] .* components[a] for a in 1:3), 3)
    ntuple(a -> to[a][1] .* v[1] .+ to[a][2] .* v[2] .+ to[a][3] .* v[3], 3)
end

"""The observer and the image angle of spherical view `name` (its first dataset's pointing)."""
function _view_observer(mc::MultiCameraConfig, name)
    v = findfirst(==(name), mc.view_names) - length(mc.views); sets = [d for d in mc.datasets if d["view"] == name]
    headers = [(d["name"], _spherical_pointing(d)) for d in sets]
    _spherical_observer(name, mc.spherical_views[v], headers), first(image_axes(ZenithalWCS(headers[1][2])))
end

"""The observer's frame of the run's nx × ny atmosphere: that of `[spherical] reference` (`[frame] reference` with
`[[observations]]`) on every column; in a Cartesian run that of the reference observation's detector; else the main view's."""
function _reference_frame(config, nx, ny)
    mc = config.multi_camera
    has_spherical_views(mc) && mc.spherical.reference !== nothing || return _flat_reference_frame(mc, nx, ny)
    observers = Dict(name => first(_view_observer(mc, name)) for name in mc.view_names[length(mc.views)+1:end])
    o, α = _view_observer(mc, mc.spherical.reference)
    column_frame(_spherical_box(config, observers, nx, ny), o, α, mc.spherical.reference)
end

"""
The frame of a Cartesian run whose reference observation's detector is turned on the sky: the main view's n, with e1 the
sky direction of the detector's +x axis (the horizontal displacement its camera map takes to +x, less its part along n)
and e2 = n × e1, the same on every column (no node shift: the columns run along n). The main view itself when the detector
is aligned with the image of the box's x axis, or without a reference observation.
"""
function _flat_reference_frame(mc, nx, ny)
    v = primary_view(mc); mc === nothing && return v
    i = findfirst(d -> get(d, "frame_reference", false) === true, mc.datasets)
    i === nothing && return v
    d = mc.datasets[i]; d["view"] == mc.view_names[1] || return v
    n, f1, f2 = _detector_axes(v, _camera_geometry(d["spatial"]))
    maximum(abs.(f1 .- observer_axes(v)[2])) <= 1e-12 && return v
    uniform(u) = ntuple(k -> fill(u[k], 1, nx, ny), 3)
    ColumnFrame(uniform(n), uniform(f1), uniform(f2), zeros(nx, ny), String(d["name"]))
end

"""(n, e1, e2) of view `v` with e1 the sky direction of the +x axis of a detector with camera `geom`: the horizontal
displacement the camera map takes to +x, less its part along n; e2 = n × e1."""
function _detector_axes(v::ViewGeometry, geom)
    h = _camera_matrix(v, geom) \ [1.0, 0.0]; n = observer_axes(v)[1]; q = (h[1], h[2], 0.0)
    f1 = _unit(_sub(q, _scale(_dot(q, n), n))); (n, f1, _cross(n, f1))
end

"""Attributes and axes of a frame that varies over the columns: the group `observer_axes` with `mu` and n, e1, e2
(component, y, x) in the local basis (x, y of the box, up)."""
function _write_column_frame(group, f::ColumnFrame)
    attributes(group)["observer_frame_reference"] = f.reference
    attributes(group)["observer_frame"] = "vlos, Blos along n (toward the observer of $(f.reference)); vx_sky, vy_sky and azi " *
        "(radians, from e1 toward e2) on the sky, e1 the +x axis of its image and e2 = n x e1; one frame per column, at z = 0 " *
        "(group observer_axes: mu, and n, e1, e2 in the box's local x, y, up)"
    g = create_group(group, "observer_axes"); g["mu"] = permutedims(f.n[3][1, :, :])
    for (name, u) in (("n", f.n), ("e1", f.e1), ("e2", f.e2)); g[name] = permutedims(cat(u...; dims=1), (3, 2, 1)); end
    attributes(g)["node_mu_floor"] = NODE_MU_FLOOR
    nothing
end

"""
The atmosphere on the pixels of spherical dataset `d`, in the group `g` (`detector/<name>` of the atmosphere file): every
pixel takes the column of the box its line of sight (the pixel centre's) meets at the photosphere z = 0, bilinear between
the four columns around it (positive quantities in log), on the atmosphere's own vertical axis. These are radial columns,
not the values along the slanted line of sight; `mu` converts their optical depth to that along it (τ/μ). Velocity and
field are in this instrument's own frame at that point. NaN where the line of sight misses the Sun.
"""
function _write_instrument_atmosphere!(g, atmosphere::Atmosphere3D, d::SphericalCameraDataset)
    det = d.op.detector; box = d.view.box; o = d.view.observer; nz = nlevels(atmosphere.grid); α = first(image_axes(det.wcs))
    corners = Matrix{Any}(nothing, det.nx, det.ny); axes_ = similar(corners); mu = fill(NaN, det.nx, det.ny)
    for j in 1:det.ny, i in 1:det.nx
        p = hpc_to_hgs_surface(o, pixel_to_world(det.wcs, i, j)...; radius_m=box.rsun_m); p === nothing && continue
        x, y, _ = box_coordinates(box, p); fx = x / box.dx_m + (box.nx + 1) / 2; fy = y / box.dy_m + (box.ny + 1) / 2
        i0 = floor(Int, fx); j0 = floor(Int, fy); a = fx - i0; b = fy - j0
        ia, ib, ja, jb = mod1(i0, box.nx), mod1(i0 + 1, box.nx), mod1(j0, box.ny), mod1(j0 + 1, box.ny)
        corners[i, j] = ((ia, ja, (1 - a) * (1 - b)), (ib, ja, a * (1 - b)), (ia, jb, (1 - a) * b), (ib, jb, a * b))
        axes_[i, j] = _axes_at_point(box, o, p, x, y, α); mu[i, j] = axes_[i, j][1][3]
    end
    function on_pixels(v)
        logarithmic = all(>(0), v); out = fill(NaN, nz, det.nx, det.ny)
        for j in 1:det.ny, i in 1:det.nx
            corners[i, j] === nothing && continue
            for k in 1:nz
                s = sum(w * (logarithmic ? log(v[k, ix, iy]) : v[k, ix, iy]) for (ix, iy, w) in corners[i, j])
                out[k, i, j] = logarithmic ? exp(s) : s
            end
        end
        out
    end
    g[_native_axis_dataset(vertical_coordinate(atmosphere.grid))] = native_depth(atmosphere.grid)
    for name in (:temperature, :vturb, :pgas, :rho, :ne, :z, :logtau500)
        v = getfield(atmosphere, name); v === nothing || (g[String(name)] = _with_time_zyx(on_pixels(v)))
    end
    vectors = Any[(("vlos", "vx_sky", "vy_sky"), (atmosphere.vx, atmosphere.vy, atmosphere.vz))]
    B = atmosphere.magnetic_field; B === nothing || push!(vectors, (("Blos", "Bhor", "azi"), (B.Bx, B.By, B.Bz)))
    for (names, fields) in vectors
        v = map(f -> _linear_on_pixels(f, corners, nz), fields); out = map(_ -> fill(NaN, nz, det.nx, det.ny), 1:3)
        for j in 1:det.ny, i in 1:det.nx
            corners[i, j] === nothing && continue
            for k in 1:nz
                l, s1, s2 = map(u -> _along(u, v[1][k, i, j], v[2][k, i, j], v[3][k, i, j]), axes_[i, j])
                out[1][k, i, j], out[2][k, i, j], out[3][k, i, j] = names[1] == "Blos" ? (l, hypot(s1, s2), atan(s2, s1)) : (l, s1, s2)
            end
        end
        for (name, field) in zip(names, out); g[name] = _with_time_zyx(field); end
    end
    g["mu"] = permutedims(mu)
    attributes(g)["axis_order"] = "time,z,y,x"
    attributes(g)["note"] = "each pixel holds the radial column its line of sight meets at z = 0 (bilinear between columns), on " *
        "the column's own vertical axis; divide tau by mu for the optical depth along the line of sight"
    attributes(g)["observer_frame"] = "vlos, Blos toward this observer; vx_sky, vy_sky and azi (radians) from the detector's +x " *
        "axis e1 toward e2 = n x e1"
    nothing
end
function _linear_on_pixels(v, corners, nz)
    out = zeros(nz, size(corners)...)
    for j in axes(corners, 2), i in axes(corners, 1)
        corners[i, j] === nothing && continue
        for (ix, iy, w) in corners[i, j], k in 1:nz; out[k, i, j] += w * v[k, ix, iy]; end
    end
    out
end
