using Test, FFNOInversion, LinearAlgebra, Random, HDF5
import FFNOInversion as SG

# The observer's frame of a spherical run (src/SphericalFrame.jl): its axes on every column, control nodes along the line
# of sight, the derivatives with velocity and field controls in it, Q and U on the detector's axes, and its inputs and outputs.
isdefined(Main, :_atmosphere_on) || include("spherical_planning.jl")
isdefined(Main, :_inversion_document) || include("spherical_inversion_fixtures.jl")

_frame_vectors(f, i, j) = map(u -> [u[k][1, i, j] for k in 1:3], SG.observer_axes(f))

@testset "spherical frame: axes, and the plane-parallel frame of a small box" begin
    box = SG.SphericalBox(deg2rad(35), deg2rad(12); rotation=deg2rad(25), dx_m=4e5, dy_m=6e5, nx=9, ny=7)
    f = SG.column_frame(box, _VIEW_OBSERVER, deg2rad(40), "a")
    for j in (1, 4, 7), i in (1, 5, 9)
        n, e1, e2 = _frame_vectors(f, i, j); x, y = SG.cell_center(box, i, j); p = SG.box_point(box, x, y, 0.0)
        @test hcat(n, e1, e2)' * hcat(n, e1, e2) ≈ I(3) atol = 1e-13
        @test cross(n, e1) ≈ e2 atol = 1e-13
        eye = SG.hgs_cartesian(_VIEW_OBSERVER.lon, _VIEW_OBSERVER.lat, _VIEW_OBSERVER.distance_m); b = SG.box_basis(box, x, y)
        d = collect(eye .- p); @test sum(n[k] .* collect(b[k]) for k in 1:3) ≈ d ./ norm(d) atol = 1e-12
        # e1 is where the image's +x axis points: a step along it moves the point on the sky at 40° from +Tx
        step = Tuple(collect(p) .+ 1e4 .* sum(e1[k] .* collect(b[k]) for k in 1:3))
        t0 = SG.hgs_to_hpc(_VIEW_OBSERVER, p); t1 = SG.hgs_to_hpc(_VIEW_OBSERVER, step)
        @test atan((t1[2] - t0[2]), (t1[1] - t0[1]) * cos(t0[2])) ≈ deg2rad(40) atol = 1e-6
        @test f.log10mu[i, j] == log10(n[3])
    end
    # a far observer in the equatorial plane, a small box: the Cartesian view's axes
    far = SG.SolarObserver(lon_deg=0.0, lat_deg=0.0, distance_m=1e15); flat = SG.SphericalBox(deg2rad(40), 0.0; dx_m=1e3, dy_m=1e3, nx=3, ny=3)
    axes_ = _frame_vectors(SG.column_frame(flat, far, 0.0, "a"), 1, 3)
    @test all(isapprox(a, collect(b); atol=1e-5) for (a, b) in zip(axes_, observer_axes(ViewGeometry(cosd(40), 180.0, :inclined))))
    limb = SG.column_frame(SG.SphericalBox(deg2rad(89), 0.0; dx_m=1e6, dy_m=1e6, nx=3, ny=1), _VIEW_OBSERVER, 0.0, "a")
    @test all(==(-1.0), limb.log10mu)                       # the floor μ = 0.1
end

@testset "spherical frame: nodes along the line of sight ($interpolation)" for interpolation in (:linear, :hermite)
    box = SG.SphericalBox(deg2rad(55), 0.0; dx_m=3e6, dy_m=3e6, nx=4, ny=3); f = SG.column_frame(box, _VIEW_OBSERVER, 0.0, "a")
    lt = collect(-6.0:0.1:1.0); nodes = [-5.0, -3.0, -1.0, 0.5]; x = collect(0.0:3) .* 3e6; y = collect(0.0:2) .* 3e6
    axis = SG.VerticalAxis(:log10tau500, lt); grid = SG.Grid3D(axis, x, y, ViewGeometry(), f); own = SG.Grid3D(axis, x, y)
    rng = MersenneTwister(2); values = 5000 .+ 800 .* randn(rng, 4, 4, 3); field = SG.NodeField(values, nodes, :log10tau500, interpolation)
    # each column is the unshifted expansion of its own nodes displaced by log10 μ
    out = SG.expand_nodes(field, grid)
    for j in 1:3, i in 1:4
        shifted = SG.NodeField(repeat(values[:, i:i, j:j], 1, 4, 3), nodes .+ f.log10mu[i, j], :log10tau500, interpolation)
        @test out[:, i, j] ≈ SG.expand_nodes(shifted, own)[:, i, j] rtol = 1e-13
    end
    tile = SG.tile_for_rank(4, 3, 1, 2)
    @test SG.expand_nodes(field, grid, tile) == out[:, tile.xrange, tile.yrange]
    # the pullback is the transpose of the expansion's derivative
    spec = SG.ControlMapSpec(:temperature, field; lower=1000, upper=1e5, scale=1.0); whole = SG.local_tile(SG.serial_context(), 4, 3)
    w = randn(rng, size(out)); v = randn(rng, size(values)); g = SG.node_expansion_vjp(w, spec, grid, whole, SG.serial_context(); values=vec(values))
    h = 1e-3; fd = (SG.expand_nodes(SG.NodeField(values .+ h .* v, nodes, :log10tau500, interpolation), grid) .-
        SG.expand_nodes(SG.NodeField(values .- h .* v, nodes, :log10tau500, interpolation), grid)) ./ 2h
    @test dot(g, v) ≈ dot(w, fd) rtol = 1e-7
    # sampling an atmosphere that is a function of the line-of-sight depth gives that function at the nodes
    T = [6000 + 300 * (d - f.log10mu[i, j]) for d in lt, i in 1:4, j in 1:3]; z = zero(T)
    a = SG.Atmosphere3D(grid, T, z, z, z, z)
    config = SG.ControlMapConfig(:temperature, nodes[1:3], :log10tau500, 3, 2, 1000.0, 1e5, 1.0)
    @test SG._sample_control_field(a, config).values ≈ [6000 + 300q for q in nodes[1:3], _ in 1:3, _ in 1:2] rtol = 1e-12
end

@testset "spherical frame: the full residual with velocity and field controls in it" begin
    mktempdir() do dir
        f = _spherical_inversion_problem(dir; atmosphere=_framed_atmosphere(), edit! = _framed_document!)
        a = f.problem.distributed.local_atmosphere; @test a.grid.frame isa SG.ColumnFrame && f.layout.parameter_count == 5 * 36
        p = SG.initial_parameters(f.layout); x = SG.scaled_parameters(f.layout, p); rng = MersenneTwister(8)
        lin = SG.coupled_residual_linearization(f.problem, f.layout, p, f.context); v = randn(rng, length(p)); w = randn(rng, length(lin.residual))
        jv = SG.residual_jvp(lin, v); jtw = SG.residual_vjp(lin, w); @test dot(jv, w) ≈ dot(v, jtw) rtol = 1e-10
        n = lin.data_length; h = 1e-5
        for (spec, range) in zip(f.layout.specs, f.layout.ranges)         # every control kind on its own
            u = zeros(length(p)); u[range] = v[range]
            fd = (_data_residual(f, x .+ h .* u) .- _data_residual(f, x .- h .* u)) ./ 2h
            lin = SG.coupled_residual_linearization(f.problem, f.layout, p, f.context); ju = SG.residual_jvp(lin, u)[1:n]
            @test norm(ju) > 0; @test norm(ju .- fd) <= 1e-5 * norm(ju)
        end
        # regularization included: the objective along v against 2 Jᵀr · v
        at(s) = SG.evaluate_objective!(f.problem, f.layout, SG._physical_from_scaled(f.layout, x .+ s .* v), f.context).components.total
        fd = (at(h) - at(-h)) / 2h; lin = SG.coupled_residual_linearization(f.problem, f.layout, p, f.context)
        @test dot(2SG.residual_vjp(lin, lin.residual), v) ≈ fd rtol = 1e-5
        # the controls set the frame's components and nothing else: vlos nodes of 700 m/s leave vx_sky and vy_sky
        q = copy(p); q[f.layout.ranges[2]] .= 700.0; before = SG.observer_velocity(a, :vx_sky)
        SG.apply_control_maps!(f.problem, f.layout, q)
        @test all(v -> isapprox(v, 700.0; rtol=1e-12), SG.observer_velocity(a, :vlos)) && SG.observer_velocity(a, :vx_sky) ≈ before
        # a control step (velocity along each column's own line of sight, and the field) holds no field-sized arrays
        @test (@allocated SG.apply_control_maps!(f.problem, f.layout, q)) < sizeof(a.temperature)
        # node_model = "value" keeps the field's state too: at Bhor = 0 the derivatives take the controlled azimuth, not that
        # of the zero field, and the tangent holds no field-sized arrays
        z = copy(p); z[f.layout.ranges[4]] .= 0.0; z[f.layout.ranges[5]] .= 1.0; SG.apply_control_maps!(f.problem, f.layout, z)
        @test all(v -> isapprox(v, 1.0; atol=1e-12), f.problem.control_reference[:azi_state])
        @test all(iszero, f.problem.control_reference[:Bhor_state])
        t = SG.AtmosphereCotangent(a); SG.controls_tangent(f.problem, f.layout, z, v; result=t)
        @test (@allocated SG.controls_tangent(f.problem, f.layout, z, v; result=t)) < sizeof(a.temperature)
        # the frame's own operations allocate nothing that grows with the columns
        g = zero(a.temperature); axes_ = SG.observer_axes(a.grid.frame); B = a.magnetic_field; b = SG.AtmosphereCotangent(a).magnetic_field
        calls() = (SG._observer_field_component!(g, axes_, B.Bx, B.By, B.Bz, :azi); SG._field_control_bar!(g, axes_, :azi, g, g, B.Bx, B.By, B.Bz);
            SG._add_field_tangent!(b.Bx, b.By, b.Bz, axes_, :Bhor, g, g, g); SG._add_field_cotangent!(b.Bx, b.By, b.Bz, axes_, B.Bx, B.By, B.Bz, :inc, g))
        calls(); @test (@allocated calls()) <= 2048
    end
end

@testset "spherical frame: Q and U on the detector's axes" begin
    wcs(roll, sx, sy) = SG.ZenithalWCS(merge(_detector_header((0.0, 0.0), 4, 4; pixel=1.0, rotation=roll), Dict("CDELT1" => sx, "CDELT2" => sy)))
    @test all(SG.detector_stokes_matrix(wcs(0.0, 1.0, 1.0)) .== (1, 0, 0, 1))
    # light polarized along the image's +x axis is Q = 1 there, whatever the roll; a mirrored image only changes U's sign
    for roll in (20.0, -75.0, 160.0), (sx, sy) in ((1.0, 1.0), (1.0, -1.0), (-1.0, 1.0))
        w = wcs(roll, sx, sy); α, mirrored = SG.image_axes(w); m = SG.detector_stokes_matrix(w)
        q, u = cos(2α), sin(2α); @test [m[1] * q + m[2] * u, m[3] * q + m[4] * u] ≈ [1, 0] atol = 1e-14
        β = α + deg2rad(45); q, u = cos(2β), sin(2β); @test [m[1] * q + m[2] * u, m[3] * q + m[4] * u] ≈ [0, mirrored ? -1 : 1] atol = 1e-14
        @test mirrored == (sx * sy < 0)
    end
    context = SG.serial_context(options=SG.ParallelOptions(threads_per_rank=Threads.nthreads()))
    mktempdir() do dir
        c = SG.hgs_to_hpc(_VIEW_OBSERVER, SG.box_point(_DOCUMENT_BOX, 0.0, 0.0, 0.0))[1:2] ./ SG.ARCSEC
        # one pixel at the same place, rolled: the same rays, Q and U turned
        function image(roll)
            sub = mkpath(joinpath(dir, "r$roll"))
            fits = _write_fits(joinpath(sub, "w.fits"), _detector_header(c, 1, 1; pixel=0.02, rotation=roll), 1, 1)
            doc = _framed_document!(_inversion_document(sub, fits, ""; mode="forward")); spatial = doc["datasets"][1]["spatial"]
            foreach(k -> delete!(spatial, k), ("psf", "fwhm_arcsec")); spatial["integration_subpixels"] = 1
            config = SG.load_expanded_config(_write_document(sub, "r.toml", doc)); m, ws, dist, _ = _prepared_run(config, _framed_atmosphere(), nothing, context)
            SG.forward!(ws, m, dist, context); copy(reshape(ws.output.data[only(m.observation.ranges)], 3, 4)), m.observation
        end
        s0, _ = image(0.0); s, o = image(30.0); k, r = sincosd(60.0)
        @test s[:, [1, 4]] ≈ s0[:, [1, 4]] && s[:, 2] ≈ r .* s0[:, 2] .+ k .* s0[:, 3] && s[:, 3] ≈ -k .* s0[:, 2] .+ r .* s0[:, 3]
        @test maximum(abs, s0[:, 2:3]) > 0
        # the operator and its transpose
        d = only(o.datasets); rng = MersenneTwister(1); u = randn(rng, o.input_shape); w = randn(rng, SG._dataset_shape(d)); keep = copy(w)
        @test sum(w .* reshape(SG._dataset_forward!(d, u), size(w))) ≈ sum(u .* SG._dataset_adjoint!(zero(u), d, w)) rtol = 1e-12
        @test w == keep
    end
end

@testset "spherical frame: [frame] reference, the box file, and the outputs" begin
    context = SG.serial_context(options=SG.ParallelOptions(threads_per_rank=Threads.nthreads())); wave = [6562.6, 6562.75, 6562.9] .* 1e-10
    mktempdir() do dir
        c = SG.hgs_to_hpc(_VIEW_OBSERVER, SG.box_point(_DOCUMENT_BOX, 0.0, 0.0, 0.0))[1:2] ./ SG.ARCSEC
        function data(name, header)
            h5open(joinpath(dir, name), "w") do f
                f["intensity"] = fill(1.0, 8, 6, 3, 1, 1); f["wavelength_m"] = wave; attributes(f)["BUNIT"] = "I_CONT"
                for (k, v) in header; attributes(f)[k] = v; end
            end
        end
        data("a.h5", _detector_header(c, 8, 6; pixel=0.1, rotation=15.0))
        o2 = SG.SolarObserver(lon_deg=40.0, lat_deg=-3.0, distance_m=1e11); c2 = SG.hgs_to_hpc(o2, SG.box_point(_DOCUMENT_BOX, 0.0, 0.0, 0.0))[1:2] ./ SG.ARCSEC
        data("b.h5", _detector_header(c2, 8, 6; pixel=0.15, observer=(40.0, -3.0, 1e11)))
        doc = _inversion_document(dir, "", ""; mode="forward"); foreach(k -> delete!(doc, k), ("views", "datasets", "spherical", "observation", "grid"))
        delete!(doc["outputs"], "normal_view"); delete!(doc["inputs"], "observation_file"); doc["lines"] = [Dict{String,Any}("name" => "ha", "normalization" => 1.0)]
        doc["observations"] = [Dict{String,Any}("name" => n, "file" => "$n.h5", "line" => "ha", "spectral_response" => "none", "psf" => "none") for n in ("a", "b")]
        # an observer-frame prior: vlos and the field as the reference sees them
        for k in ("vx", "vy", "vz"); delete!(doc["atmosphere"]["datasets"], k); end
        merge!(doc["atmosphere"]["datasets"], Dict(k => k for k in ("vlos", "vx_sky", "Blos", "Bhor", "azi")))
        prior = joinpath(dir, "prior.h5"); lt = collect(range(-6.0, 1.4; length=38))
        h5open(prior, "w") do f
            f["logtau_500"] = lt; f["temperature"] = 4300 .+ 1700 .* exp10.(lt) .^ 0.25
            for (k, v) in (("vlos", 800.0), ("vx_sky", -300.0), ("Blos", 0.05), ("Bhor", 0.02), ("azi", 0.4)); f[k] = fill(v, 38); end
        end
        for reference in (nothing, "b", "sun")
            r = something(reference, "a"); d = deepcopy(doc); reference === nothing || (d["frame"] = Dict("reference" => reference))
            d["inputs"]["initial_atmosphere_file"] = SG.map_to_box(_write_document(dir, "box_$r.toml", d), joinpath(dir, "box_$r.h5"); prior)
            config = SG.load_config(_write_document(dir, "run_$r.toml", d)); a = SG.read_inversion_inputs(config).atmosphere; f = a.grid.frame
            box = SG.read_spherical_box(d["inputs"]["initial_atmosphere_file"])
            @test config.multi_camera.spherical.reference == (r == "sun" ? nothing : r)
            if r == "sun"
                @test f == ViewGeometry() && all(a.vz .≈ 800.0) && all(a.vx .≈ -300.0) && all(a.magnetic_field.Bz .≈ 0.05)
            else
                expected = SG.column_frame(box, r == "a" ? _VIEW_OBSERVER : o2, r == "a" ? deg2rad(15.0) : 0.0, r)
                @test f isa SG.ColumnFrame && all(x ≈ y for (u, w) in zip(SG.observer_axes(f), SG.observer_axes(expected)) for (x, y) in zip(u, w))
                @test all(isapprox.(SG.observer_velocity(a, :vlos), 800.0; rtol=1e-12)) && all(isapprox.(SG.observer_velocity(a, :vx_sky), -300.0; rtol=1e-12))
                @test all(isapprox.(SG.observer_field_component(a, :azi), 0.4; rtol=1e-10)) && !all(a.vz .≈ 800.0)
            end
            r == "b" || continue
            # the outputs of a run on it
            g = _atmosphere_on(12, 10, box.dx_m, box.dy_m); i = mod1.(1:box.nx, 12); j = mod1.(1:box.ny, 10); tile(x) = x[:, i, j]
            a = SG.Atmosphere3D(SG.Grid3D(a.grid.vertical, a.grid.x, a.grid.y, ViewGeometry(), f), tile(g.temperature), a.vx, a.vy, a.vz, tile(g.vturb);
                magnetic_field=a.magnetic_field, rho=tile(g.rho), ne=tile(g.ne), z=tile(g.z), logtau500=tile(g.logtau500))
            eos = SG.WittBifrostEOS.load_table(MESH_EOS_TABLE); server = Ref{Any}()
            result = SG.run_inversion!(config, SG.InversionInputBundle(a, nothing), _planning_factory(eos, 1 / (3e-4 * 1.2e5), server), context); wait(server[])
            SG.write_inversion_outputs(config, result)
            h5open(config.outputs.atmosphere_file) do h
                @test all(isapprox.(read(h["vlos"]), 800.0; rtol=1e-10)) && read(attributes(h)["observer_frame_reference"]) == "b"
                @test read(h["observer_axes/mu"]) ≈ permutedims(f.n[3][1, :, :]) && size(read(h["observer_axes/e1"])) == (box.ny, box.nx, 3)
                # on b's own pixels the same frame (its axes at the pixel, not at the column); on a's another line of sight
                vb = read(h["detector/b/vlos"]); @test size(vb) == (1, 38, 6, 8) && all(isapprox.(vb, 800.0; rtol=1e-3))
                @test all(isapprox.(read(h["detector/b/Blos"]), 0.05; rtol=1e-3)) && all(isapprox.(read(h["detector/b/azi"]), 0.4; atol=2e-3))
                va = read(h["detector/a/vlos"]); p = SG.hpc_to_hgs_surface(_VIEW_OBSERVER, (c .* SG.ARCSEC)...); x, y, _ = SG.box_coordinates(box, p)
                na = SG._axes_at_point(box, _VIEW_OBSERVER, p, x, y, 0.0)[1]; nb = SG._axes_at_point(box, o2, p, x, y, 0.0)
                @test va[1, 1, 3, 4] ≈ 800dot(na, nb[1]) - 300dot(na, nb[2]) rtol = 1e-3
                # a field of the columns seen on the pixels, as `image_columns` samples it
                det = only(q for q in result.views.observation.datasets if q.name == "b").op.detector
                T = log.(result.atmosphere.temperature[5, :, :]); @test read(h["detector/b/temperature"])[1, 5, :, :] ≈
                    permutedims(exp.(SG.image_columns(T, box, o2, det, 0.0))) rtol = 1e-12
            end
        end
        # maps made in a's frame go into b's as the same local vectors
        maps = joinpath(dir, "maps.h5"); h5open(maps, "w") do f
            f["logtau_500"] = lt; f["temperature"] = fill(6000.0, 38, 6, 8)
            for (k, v) in (("vlos", 800.0), ("vx_sky", 0.0), ("Blos", 0.05), ("Bhor", 0.02), ("azi", 0.4)); f[k] = fill(v, 38, 6, 8); end
        end
        d = deepcopy(doc); d["frame"] = Dict("reference" => "b"); file = _write_document(dir, "maps.toml", d)
        @test_throws "vy_sky" SG.map_to_box(file, joinpath(dir, "m.h5"); maps)
        d["atmosphere"]["datasets"]["vy_sky"] = "vy_sky"; out = joinpath(dir, "m.h5")
        h5open(f -> (f["vy_sky"] = zeros(38, 6, 8)), maps, "r+"); d["inputs"]["initial_atmosphere_file"] = out
        SG.map_to_box(_write_document(dir, "maps.toml", d), out; maps); a = SG.read_inversion_inputs(SG.load_config(file)).atmosphere
        fa = SG.observer_axes(SG.column_frame(SG.read_spherical_box(out), _VIEW_OBSERVER, deg2rad(15.0), "a"))
        @test a.vz ≈ 800 .* repeat(fa[1][3], 38) rtol = 1e-10
        @test a.magnetic_field.Bx ≈ repeat(0.05 .* fa[1][1] .+ 0.02 .* (cos(0.4) .* fa[2][1] .+ sin(0.4) .* fa[3][1]), 38) rtol = 1e-10
        d["frame"] = Dict("reference" => "c"); bad = _write_document(dir, "bad.toml", d); @test_throws "is not an observation" SG.load_config(bad)
    end
end
