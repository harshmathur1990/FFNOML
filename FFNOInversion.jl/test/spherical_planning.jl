using Test
using FFNOInversion
import FFNOInversion as SG

# Spherical geometry, Phase 5 (docs/views.md): the box planner, the coverage of the
# columns, initial atmospheres carried into the box, the box in the atmosphere file, and the per-sample outputs.
isdefined(Main, :_spherical_document) || include("spherical_views.jl")

const _PLAN_Z = collect(range(-5e5, 2.5e6; length=31))

"""A detector of `n1` × `n2` pixels of `pixel` arcsec pointed at HGS (lon, lat) [deg] on the photosphere, with its
Gaussian PSF kernel of `fwhm` arcsec (none when 0)."""
function _plan_detector(lon, lat, n1, n2; pixel=0.5, integration=2, fwhm=0.0, rotation=0.0)
    p = SG.hgs_cartesian(deg2rad(lon), deg2rad(lat), SG.SOLAR_RADIUS_M)
    c = SG.hgs_to_hpc(_VIEW_OBSERVER, p)[1:2] ./ SG.ARCSEC
    wcs = SG.ZenithalWCS(_detector_header(c, n1, n2; pixel, rotation))
    raw = Dict("spatial" => fwhm > 0 ? Dict("psf" => "gaussian", "fwhm_arcsec" => fwhm) : Dict("psf" => "none"))
    kernel = SG._spherical_psf(raw, fwhm > 0 ? SG.detector_pixel_angle(wcs) : 1.0, integration, SG.ASTRONOMICAL_UNIT_M)
    SG.SphericalDetector(wcs, n1, n2; integration, halo=(size(kernel) .- 1) .÷ 2), kernel
end

"""Whether some on-disc ray of the view (halo included) reads a column outside its box."""
_any_wrapped(v) = any(SG.trace_rays(v).wrapped)

@testset "spherical planning: the box holds every sample and the PSF support; dx and dy from the footprints" begin
    for (lon, lat) in ((0.0, 0.0), (72.5, 0.0), (40.0, -25.0))           # μ = 1, about 0.3, and both axes inclined
        det, kernel = _plan_detector(lon, lat, 16, 12; fwhm=1.0)
        plan = SG.plan_spherical_box(_VIEW_OBSERVER, [det], [kernel], _PLAN_Z; margin_cells=0)
        v = plan.view; box = v.box; t = SG.trace_rays(v)
        @test all(t.valid .== (t.class .∈ Ref(UInt8.((2, 3)))))         # every on-disc ray, halo included, is solved
        @test !any(t.wrapped)
        # the smallest such box: one column fewer along either axis, and some sample reads beyond it
        for (nx, ny) in ((box.nx - 1, box.ny), (box.nx, box.ny - 1))
            smaller = SG.SphericalBox(box.lon, box.lat; rotation=box.rotation, dx_m=box.dx_m, dy_m=box.dy_m, nx, ny)
            @test _any_wrapped(SG.SphericalView(_VIEW_OBSERVER, smaller, _PLAN_Z, [det]; max_step_m=v.max_step_m))
        end
        # dx and dy: the finest footprint along each axis, which the box's own footprints reproduce
        fx, fy = SG.pixel_footprints(box, _VIEW_OBSERVER, det)
        @test box.dx_m == minimum(plan.footprint_x) && box.dy_m == minimum(plan.footprint_y)
        @test box.dx_m ≈ minimum(filter(isfinite, fx)) rtol = 1e-12
        @test box.dy_m ≈ minimum(filter(isfinite, fy)) rtol = 1e-12
        # the box is aligned with the detector, and the extent is centred
        @test abs(SG._detector_angle(box, _VIEW_OBSERVER, det)) < 1e-9
        @test abs(plan.extent[1] + plan.extent[2]) <= 1e-6box.dx_m && abs(plan.extent[3] + plan.extent[4]) <= 1e-6box.dy_m
        μ = SG._dot(box.c, _VIEW_OBSERVER.z)                                  # at the box centre (D ≫ R)
        lon == 72.5 && @test box.dx_m / box.dy_m ≈ 1 / μ rtol = 0.05        # foreshortened across the limb, not along it
    end
    # given dx, dy, centre and rotation are kept, and the margin adds columns on each side
    det, kernel = _plan_detector(30.0, 10.0, 10, 8)
    a = SG.plan_spherical_box(_VIEW_OBSERVER, [det], [kernel], _PLAN_Z; margin_cells=0, dx_m=3e5, dy_m=2e5,
        center=(deg2rad(30.0), deg2rad(10.0)), rotation=deg2rad(15.0))
    b = SG.plan_spherical_box(_VIEW_OBSERVER, [det], [kernel], _PLAN_Z; margin_cells=3, dx_m=3e5, dy_m=2e5,
        center=(deg2rad(30.0), deg2rad(10.0)), rotation=deg2rad(15.0))
    @test (a.view.box.dx_m, a.view.box.dy_m, a.view.box.lon, a.view.box.rotation) == (3e5, 2e5, deg2rad(30.0), deg2rad(15.0))
    @test (b.view.box.nx, b.view.box.ny) == (a.view.box.nx + 6, a.view.box.ny + 6)
    toml = SG.spherical_plan_toml(b)
    @test toml["spherical"]["box"]["nx"] == b.view.box.nx && toml["grid"]["dy_m"] == 2e5
    @test toml["spherical"]["box"]["center_hgs_deg"] ≈ [30.0, 10.0] && toml["spherical"]["box"]["rotation_deg"] ≈ 15.0
end

@testset "spherical planning: a plan at disc centre gives today's box" begin
    # an N × N detector at disc centre, no PSF, no margin: dx = dy = the pixel's footprint (D − R) p, centred at disc
    # centre and unrotated; N columns as the Cartesian box of μ = 1, plus one for the rays' lean at the field's edge
    N = 15; p = 0.5; D = SG.ASTRONOMICAL_UNIT_M; R = SG.SOLAR_RADIUS_M
    det, kernel = _plan_detector(0.0, 0.0, N, N; pixel=p, integration=1)
    plan = SG.plan_spherical_box(_VIEW_OBSERVER, [det], [kernel], _PLAN_Z; margin_cells=0); box = plan.view.box
    # the footprint between the hits of the pixel's edge rays on the sphere, in STG x (256-bit), and its plane-parallel
    # value (D − R) p, which the sphere's curvature changes by 1.7e-8
    exact = let D = big(D), R = big(R), θ = big(p) * big(pi) / (180 * 3600) / 2
        x(t) = (L = (D * cos(t) - sqrt(R^2 - D^2 * sin(t)^2)) * sin(t); 2R * tan(asin(L / R) / 2))
        Float64(x(θ) - x(-θ))
    end
    @test box.dx_m ≈ exact rtol = 1e-12
    @test box.dx_m ≈ (D - R) * p * SG.ARCSEC rtol = 3e-8
    @test box.dy_m ≈ box.dx_m rtol = 1e-12
    @test abs(box.lon) < 1e-12 && abs(box.lat) < 1e-12 && abs(box.rotation) < 1e-12
    lean = plan.extent[2] - (N - 1) / 2 * box.dx_m                         # the edge rays' horizontal travel
    @test 0 < 2lean < box.dx_m
    @test box.nx == box.ny == N + 1
end

@testset "spherical planning: the coverage of the columns, the controls and the warning" begin
    det, kernel = _plan_detector(60.0, 0.0, 12, 10; fwhm=1.0)
    plan = SG.plan_spherical_box(_VIEW_OBSERVER, [det], [kernel], _PLAN_Z; margin_cells=3)
    v = plan.view; box = v.box; nz = length(_PLAN_Z); t = SG.trace_rays(v)
    # a ray that is not solved masks the pixels whose PSF support holds it; the rays used are those of the other pixels
    g0 = v.offsets[1] + 13 + 20 * SG.fine_shape(det)[1]; t.valid[g0] = false
    used = SG.pixel_rays(v, t, [kernel]); mask = SG.SphericalDetectorImage(det, kernel, t.valid, 1).mask
    @test any(mask) && !all(mask)
    sx = SG.fine_shape(det)[1]; rx, ry = det.halo; k = det.integration
    expected = fill(false, length(t.valid))
    for j in 1:det.ny, i in 1:det.nx
        mask[i, j] && continue
        for b in (j-1)*k+1:j*k+2ry, a in (i-1)*k+1:i*k+2rx; expected[a+(b-1)*sx] = true; end   # the Gaussian is nowhere 0
    end
    @test used == (expected .& t.valid) && !used[g0]
    # the coverage against every stencil of every used ray, one by one
    c = SG.spherical_coverage(v, used; weak_rays=4, weak_height_m=0.0)
    samples = zeros(Int32, nz, box.nx, box.ny); rays = zeros(Int32, box.nx, box.ny); deepest = fill(Inf, box.nx, box.ny)
    w = SG.RayWorkspace()
    for g in findall(used)
        SG.ray_geometry!(w, box, SG.solar_ray(v, g), v.z; max_step_m=v.max_step_m, radii=v.radii); seen = Set{Int}()
        for i in 1:length(w), q in 1:4, (kk, wk) in ((w.k[i], 1 - w.wz[i]), (w.k[i] + 1, w.wz[i]))
            w.wh[i][q] * wk > 0 || continue
            x, y = w.ix[i][q], w.iy[i][q]; samples[kk, x, y] += 1; deepest[x, y] = min(deepest[x, y], v.z[kk])
            push!(seen, x + (y - 1) * box.nx)
        end
        for s in seen; rays[s] += 1; end
    end
    covered = rays .> 0; deepest[.!covered] .= NaN
    @test c.samples == samples && c.rays == rays && isequal(c.deepest_m, deepest) && c.covered == covered
    @test c.weak == (covered .& ((rays .< 4) .| (deepest .> 0)))
    @test count(.!covered) > 0                                             # the margins: touched by no valid sample
    # controls: on the box grid exactly the covered columns, on a grid of one the whole box
    @test SG.control_columns(c, box.nx, box.ny) == covered && SG.control_columns(c, 1, 1) == fill(true, 1, 1)
    coarse = SG.control_columns(c, 4, 3)
    @test size(coarse) == (4, 3) && any(coarse)
    # the summary's controls leave out the untouched nodes; the warning needs weak columns and no horizontal weights
    controls = [SG.ControlMapConfig(:temperature, [-4.0, -2.0, 0.0], :log10tau500, box.nx, box.ny, 3000.0, 1e4, 100.0),
        SG.ControlMapConfig(:vz, [-4.0, 0.0], :log10tau500, 1, 1, -1e4, 1e4, 1e3)]
    quiet = _ -> nothing
    s = SG.spherical_plan_summary(plan; measured=[3], nλ=5, controls, log=quiet)
    @test s.parameters == 3count(s.coverage.covered) + 2 && s.parameters_all_columns == 3box.nx * box.ny + 2
    @test s.residuals == 3det.nx * det.ny && s.masked == 0 && s.solved == count(SG.trace_rays(v).valid)
    @test s.weak_fraction > 0.05 && s.warning                             # the margins' upper layers, seen only high up
    @test !SG.spherical_plan_summary(plan; measured=[3], nλ=5, controls, horizontal=Dict(:temperature => 1.0),
        log=quiet).warning
    none = SG.spherical_plan_summary(plan; measured=[3], nλ=5, controls, weak_rays=1, weak_height_m=1e9, log=quiet)
    @test none.weak_fraction == 0 && !none.warning
    @test !SG.spherical_plan_summary(plan; measured=[3], nλ=5, log=quiet).warning          # a forward run
    @test length(SG.spherical_plan_report(plan, s)) == 8 && occursin("WARNING", last(SG.spherical_plan_report(plan, s)))
end

@testset "spherical planning: a map carried into the box returns its footprint (μ = 1 and 0.3)" begin
    # a smooth map on the detector pixels, carried into the box where each column crosses z = 0 and seen again by the
    # pixel-centre rays there: the difference converges at second order in the pixel scale, the box planned with it
    for lon in (0.0, 72.5)
        errors = Float64[]
        for (n, p) in ((24, 0.5), (48, 0.25), (96, 0.125), (192, 0.0625))
            det, kernel = _plan_detector(lon, 0.0, n, n; pixel=p, integration=1)
            plan = SG.plan_spherical_box(_VIEW_OBSERVER, [det], [kernel], _PLAN_Z; margin_cells=2); box = plan.view.box
            c = SG.pixel_to_world(det.wcs, (n + 1) / 2, (n + 1) / 2); Λ = 6.0 * SG.ARCSEC
            f(tx, ty) = sin(2pi * (tx - c[1]) / Λ + 0.3) * cos(2pi * (ty - c[2]) / Λ)
            maps = [f(SG.pixel_to_world(det.wcs, i, j)...) for i in 1:n, j in 1:n]
            columns, outside = SG.map_to_columns(maps, det.wcs, box, _VIEW_OBSERVER, 0.0)
            back = SG.image_columns(columns, box, _VIEW_OBSERVER, det, 0.0)
            inner = [abs(i - (n + 1) / 2) * p <= 4 && abs(j - (n + 1) / 2) * p <= 4 for i in 1:n, j in 1:n]
            push!(errors, maximum(abs.(back .- maps)[inner]))
        end
        order = log2.(errors[1:end-1] ./ errors[2:end])               # 6" waves: 12 to 96 pixels per wavelength
        @test all(1.8 .<= order[end-1:end] .<= 2.2)
        @test errors[end] < 3e-3
    end
    # velocities: along the line of sight their projection is v_los again; radially, μ vz
    box = SG.SphericalBox(deg2rad(50.0), deg2rad(10.0); rotation=deg2rad(20), dx_m=1e5, dy_m=1e5, nx=4, ny=3)
    vlos = fill(1.0, 2, 4, 3); vx, vy, vz = SG.project_velocity(vlos, box, _VIEW_OBSERVER, 0.0)
    _, _, μ = SG.column_crossings(box, _VIEW_OBSERVER, 0.0)
    @test all(abs.(vx .^ 2 .+ vy .^ 2 .+ vz .^ 2 .- 1) .< 1e-12) && all(abs.(vz[1, :, :] .- μ) .< 1e-12)
    _, _, vr = SG.project_velocity(vlos, box, _VIEW_OBSERVER, 0.0; projection=:radial)
    @test all(abs.(vr[1, :, :] .* μ .- 1) .< 1e-12)
    edge = SG.SphericalBox(deg2rad(88.0), 0.0; dx_m=1e5, dy_m=1e5, nx=2, ny=2)
    @test_throws ArgumentError SG.project_velocity(fill(1.0, 1, 2, 2), edge, _VIEW_OBSERVER, 0.0; projection=:radial)
end

@testset "spherical planning: the box in the atmosphere file" begin
    mktempdir() do dir
        box = SG.SphericalBox(deg2rad(-35.0), deg2rad(12.0); rotation=deg2rad(33.0), dx_m=3.1e4, dy_m=4.7e4, nx=7, ny=5)
        path = _box_file(joinpath(dir, "a.h5"), box); back = SG.read_spherical_box(path)
        @test SG._check_same_box(back, box, "") === back
        @test abs(back.lon - box.lon) <= 1e-15 && abs(back.rotation - box.rotation) <= 1e-15 && (back.nx, back.ny) == (7, 5)
        header = SG.HDF5.h5open(f -> Dict(k => read(SG.HDF5.attributes(f["spherical_box"])[k]) for k in ("CTYPE1", "CRVAL2", "CD1_2")), path)
        @test header["CTYPE1"] == "HGLN-STG" && header["CRVAL2"] ≈ 12.0 && header["CD1_2"] == SG.box_wcs_header(box)["CD1_2"]
        @test SG.HDF5.h5open(SG.read_spherical_box, _box_file(joinpath(dir, "b.h5"), box)) isa SG.SphericalBox
        SG.HDF5.h5open(f -> f["x"] = [1.0], joinpath(dir, "none.h5"), "w")
        @test SG.read_spherical_box(joinpath(dir, "none.h5")) === nothing
    end
end

"""The forward model of the runtime tests (a gray opacity and a line of equal level populations), with its fake FSDP
service; `server[]` is the service's task."""
function _planning_factory(eos, κ, server)
    SG.InversionModelFactory(2, (cfg, dist, ws, ctx) -> begin
        backend, task = fake_fsdp_population_backend(levels=2, value=1f14, temperature_scaled=true); server[] = task
        mesh = MeshPopulationModel(backend.root_model, cfg.population_mesh, eos, 274.0; log=false)
        line = SG.FFNOTransition(:H, 656.28e-9, 1, 2, 0.64, 1.67e-27, 0.0)
        model = SG.MixedIntensitySynthesizer([SG.OpacityContributor(_GrayViewOpacity(κ)), SG.OpacityContributor(line)])
        λ = cfg.synthesis.wavelength_m
        SG.HybridForwardModel(SG.RootDistributedPopulationModel(mesh, 2, mesh), SG.NonPRD(),
            [SG.RegionSynthesisSetup(λ, λ, model)], SG.IdentityObservation(), _GivenStateEquilibrium(), SG.CapabilityManifest())
    end)
end

"""`mesh_test_atmosphere` on another horizontal grid (spacings dx, dy)."""
function _atmosphere_on(nx, ny, dx, dy)
    a = mesh_test_atmosphere(; nx, ny); a.vturb .= 1.5e3
    grid = SG.Grid3D(a.grid.vertical, collect(0.0:nx-1) .* dx, collect(0.0:ny-1) .* dy)
    SG.Atmosphere3D(grid, a.temperature, a.vx, a.vy, a.vz, a.vturb; rho=a.rho, ne=a.ne, z=a.z, logtau500=a.logtau500)
end

@testset "spherical planning: the plan of a run, its atmosphere, and the run on it" begin
    context = SG.serial_context(options=SG.ParallelOptions(threads_per_rank=Threads.nthreads()))
    eos = SG.WittBifrostEOS.load_table(MESH_EOS_TABLE); κ = 1 / (3e-4 * 1.2e5)
    mktempdir() do dir
        c = SG.hgs_to_hpc(_VIEW_OBSERVER, SG.box_point(_DOCUMENT_BOX, 0.0, 0.0, 0.0))[1:2] ./ SG.ARCSEC
        fits = _write_fits(joinpath(dir, "wcs.fits"), _detector_header(c, 8, 6; pixel=0.1), 8, 6)
        doc = _spherical_document(dir, fits); delete!(doc["spherical"], "box")    # centre and rotation from the plan
        quiet = _ -> nothing
        planned = SG.plan_spherical_run(_write_document(dir, "plan.toml", doc); levels=2, margin_cells=1, log=quiet, expanded=true)
        plan = planned.plan; s = planned.summary; pbox = plan.view.box
        @test s.parameters === nothing && s.warning == false                     # a forward run: no controls
        # the plan into the configuration, and a prior replicated into the box
        toml = SG.spherical_plan_toml(plan); doc["spherical"]["box"] = toml["spherical"]["box"]; doc["grid"] = toml["grid"]
        prior = joinpath(dir, "prior.h5"); lt = collect(range(-6.0, 1.4; length=38))
        SG.HDF5.h5open(prior, "w") do f
            f["logtau_500"] = lt; f["temperature"] = 4300 .+ 1700 .* exp10.(lt) .^ 0.25
            f["vx"] = fill(100.0, 38); f["vy"] = fill(-50.0, 38); f["vz"] = fill(300.0, 38)
        end
        written = SG.map_to_box(_write_document(dir, "box.toml", doc), joinpath(dir, "atmosphere.h5"); prior, expanded=true)
        SG.HDF5.h5open(written) do f
            T = read(f["temperature"]); @test size(T) == (38, pbox.ny, pbox.nx) && all(T[:, 3, 5] .== T[:, 1, 1])
            @test read(f["vz"])[:, 2, 2] == fill(300.0, 38) && read(f["logtau_500"]) == lt
            @test SG._check_same_box(SG.read_spherical_box(f), pbox, "") isa SG.SphericalBox
        end
        doc["inputs"]["initial_atmosphere_file"] = written; doc["outputs"]["spherical_samples"] = true
        config = SG.load_expanded_config(_write_document(dir, "run.toml", doc))
        atmosphere = _atmosphere_on(pbox.nx, pbox.ny, pbox.dx_m, pbox.dy_m); server = Ref{Any}()
        result = SG.run_inversion!(config, SG.InversionInputBundle(atmosphere, nothing), _planning_factory(eos, κ, server),
            context); wait(server[])
        SG.write_inversion_outputs(config, result)
        d = only(x for x in result.views.observation.datasets if x isa SG.SphericalCameraDataset); v = d.view; t = d.table
        # what the plan said: the box, the rays and samples, the pixels and residuals, and the memory model
        @test SG._check_same_box(v.box, pbox, "") === v.box && v.z == plan.view.z && v.max_step_m == plan.view.max_step_m
        planned_table = SG.trace_rays(plan.view)
        @test all(getfield(t, f) == getfield(planned_table, f) for f in (:class, :nsamples, :wrapped, :valid))
        @test s.rays == length(t.valid) && s.solved == count(t.valid) && s.samples_total == sum(Int, t.nsamples[t.valid])
        @test s.residuals == 3count(.!d.op.mask) && s.masked == count(d.op.mask)
        run_model = SG.decompose_rays(v, t; nranks=1, threads=Threads.nthreads(), measured=[3], levels=2, hydrogen=false,
            derivatives=false, nλ=5, size_cells=32, log=quiet)
        @test run_model.kind == s.decomposition.kind && SG.peak_bytes(run_model.models[run_model.kind]) == SG.peak_bytes(s.memory)
        # the outputs: the atmosphere records the box; every sample of every solved ray, as the rays sample the mesh
        @test SG._check_same_box(SG.read_spherical_box(config.outputs.atmosphere_file), pbox, "") isa SG.SphericalBox
        reference = SG.spherical_mesh_atmosphere(MeshPopulationModel(SmoothMeshTestPopulations(zeros(2, 6), zeros(2)),
            config.population_mesh, eos, 274.0; log=false), atmosphere; levels=2)
        SG.HDF5.h5open(config.outputs.synthesis_file) do f
            g = f["datasets"]["disk"]["samples"]; count = permutedims(read(g["ray_count"])); start = permutedims(read(g["ray_start"]))
            n = prod(SG.fine_shape(v.detectors[1]))
            @test vec(count) == [t.valid[i] ? Int(t.nsamples[i]) : 0 for i in 1:n] && length(read(g["temperature"])) == s.samples_total
            i = findfirst(t.valid); q = start[i]+1:start[i]+count[i]; w = SG.RayWorkspace(); r = SG.solar_ray(v, i)
            SG.ray_geometry!(w, v.box, r, v.z; max_step_m=v.max_step_m, radii=v.radii)
            T = zeros(length(w)); SG.sample_log!(T, reference.log_temperature, w)
            vlos = zeros(length(w)); SG.sample_los_velocity!(vlos, reference.vx, reference.vy, reference.vz, w)
            @test read(g["temperature"])[q] == T && read(g["v_los"])[q] == vlos && read(g["s_m"])[q] == w.samples.s
            @test all(abs.(read(g["mu"])[q] .- [SG.ray_mu(r, x) for x in w.samples.s]) .== 0)
        end
        @test SG._sample_output_bytes(t) == 88s.samples_total + 16length(t.valid)
    end
end
