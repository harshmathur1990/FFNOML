using Test
using Random
using FFNOInversion
import FFNOInversion as SG

# Spherical geometry, Phase 4 (docs/spherical-geometry/implementation.md §6–§9, §12): the runtime of spherical views.
# Rays through the per-task workspace (tangents and pullbacks), the engine over work units and tasks, detectors and their
# masks under the PSF, and the decomposition with its memory model. Ranks: test/mpi_spherical_worker.jl.
include("spherical_view_fixtures.jl")

@testset "spherical views: ray tangent and pullback ($class)" for class in (:deep, :grazing)
    rng = MersenneTwister(3)
    # deep: the box at 60° from disc centre (μ ≈ 0.5); grazing: at the limb, a ray 0.25 Mm below the photosphere's rim
    # and above the bottom shell (its chord wraps through the periodic box)
    lon = class === :deep ? deg2rad(60) : deg2rad(89.6)
    box = SG.SphericalBox(lon, 0.0; dx_m=4e5, dy_m=4e5, nx=24, ny=24)
    z = collect(range(-5e5, 2.5e6; length=31)); f = _view_fields(box, z); m = _view_mesh(z, f)
    line = SG.FFNOTransition(:H, 656.28e-9, 1, 2, 0.64, 1.67e-27, 0.0)
    model = SG.MixedIntensitySynthesizer([SG.OpacityContributor(_GrayViewOpacity(1 / (1e-4 * 1.5e5))),
        SG.OpacityContributor(line)])
    r = class === :deep ? _box_ray(box, 1e6, -5e5) : SG.SolarRay(_VIEW_OBSERVER, asin((_VR - 2.5e5) / _VIEW_OBSERVER.distance_m), 0.0)
    rw = SG.RayColumnWorkspace(); λ = collect(range(656.2e-9, 656.36e-9; length=7))
    incident = SG.ray_trace!(rw, box, r, z; max_step_m=box.dx_m)
    @test incident === (class === :deep ? nothing : 0.0)
    I = SG.ray_forward!(zeros(7), rw, model, m, λ, incident; populations=f.populations)
    @test all(isfinite, I) && I[4] != I[1]
    # the same ray again allocates only the contributors' dynamic dispatch (the models boxed out of the abstractly typed
    # contributor vector, as for every column of the Cartesian synthesis): a few bytes, whatever the ray's length
    @test _forward_allocations(I, rw, model, m, λ, incident, f.populations) < 256
    # JVP against central differences of the forward, VJP as its transpose
    t = _random_dual(m, rng); jvp = SG.ray_jvp!(zeros(7), rw, model, m, t, λ, incident; populations=f.populations)
    ε = 1e-6
    F(e) = (w = SG.RayColumnWorkspace(); SG.ray_trace!(w, box, r, z; max_step_m=box.dx_m);
        SG.ray_forward!(zeros(7), w, model, _moved_mesh(z, f, t, e), λ, incident; populations=f.populations))
    fd = (F(ε) .- F(-ε)) ./ 2ε
    @test maximum(abs.(fd .- jvp)) <= 1e-6 * maximum(abs.(jvp))
    g = randn(rng, 7); bar = SG.SphericalMeshDual(m)
    SG.ray_vjp!(bar, rw, model, m, g, λ, incident; populations=f.populations)
    @test isapprox(sum(g .* jvp), _dot(bar, t); rtol=1e-11)
    # rays on their own geometry from the workspace: geometry fixed, so the forward is unchanged by the JVP/VJP calls
    @test SG.ray_forward!(zeros(7), rw, model, m, λ, incident; populations=f.populations) == I
end


@testset "spherical views: the engine (forward, tangent, pullback, tasks)" begin
    t = _test_view(); e = t.e; v = t.v; nray = SG.ray_count(v)
    out = SG.spherical_forward!(_measured_arrays(t), e, t.m, t.f.populations)
    # each ray's spectra are those of the plain ray synthesis on the global mesh, to the bit
    rw = SG.RayColumnWorkspace(); I = zeros(5); valid = e.table.valid
    @test count(valid) > nray ÷ 2
    same = all(1:nray) do g
        valid[g] || return out[1][:, g] == zeros(3)
        incident = SG.ray_trace!(rw, v.box, SG.solar_ray(v, g), v.z; max_step_m=v.max_step_m)
        SG.ray_forward!(I, rw, t.ds.model, t.m, t.ds.wavelength_vacuum_m, incident; populations=t.f.populations)
        out[1][:, g] == t.ds.response * (t.ds.scale .* I)
    end
    @test same
    # the view's tangent and pullback are transposes
    rng = MersenneTwister(11); tangent = _random_dual(t.m, rng)
    jvp = SG.spherical_jvp!(_measured_arrays(t), e, t.m, tangent, t.f.populations)
    seed = [randn(rng, size(x)) .* reshape(valid, 1, :) for x in jvp]
    bar = SG.SphericalMeshDual(t.m); SG.spherical_vjp!(bar, e, t.m, seed, t.f.populations)
    @test isapprox(sum(sum(a .* b) for (a, b) in zip(seed, jvp)), _dot(bar, tangent); rtol=1e-11)
    # one task gives the same bits as all threads (a task per thread, at most one per unit)
    @test length(e.tasks) == min(Threads.nthreads(), length(e.units)) > 1
    one = _test_view().e; resize!(one.tasks, 1)
    @test SG.spherical_forward!(_measured_arrays(t), one, t.m, t.f.populations) == out
    @test SG.spherical_jvp!(_measured_arrays(t), one, t.m, tangent, t.f.populations) == jvp
    bar1 = SG.SphericalMeshDual(t.m); SG.spherical_vjp!(bar1, one, t.m, seed, t.f.populations)
    @test all(getfield(bar1, f) == getfield(bar, f) for f in fieldnames(SG.SphericalMeshDual))
    # the memory model (serial: one rank) counts exactly the buffers the engine allocated
    model = e.decomposition.models[e.decomposition.kind]; held = SG.engine_bytes(e)
    @test held.columns == model.owned[1] + model.halo[1]
    @test held.rays == model.rays[1]
    @test isapprox(held.tasks, model.tasks[1]; rtol=0.1)
end

@testset "spherical views: decomposition (tiles at disc centre, strips at μ = 0.3)" begin
    for (lon, expected) in ((0.0, :tiles), (72.5, :strips))
        t = _test_view(; lon_deg=lon, derivatives=false); table = SG.trace_rays(t.v); lines = String[]
        d = SG.decompose_rays(t.v, table; nranks=4, threads=2, measured=[3], levels=2, hydrogen=false,
            derivatives=true, nλ=5, size_cells=4, log=l -> push!(lines, l))
        @test d.kind === expected
        # both estimates are logged; at disc centre no strip direction is derived from the vanishing travel
        @test any(occursin("decomposition tiles", l) for l in lines) && any(occursin("decomposition strips", l) for l in lines)
        if expected === :tiles
            @test d.models[:strips] === nothing && d.direction === nothing && any(occursin("undefined", l) for l in lines)
        else
            @test d.models[:strips] !== nothing && d.direction !== nothing
            @test SG.unit_bytes(d.models[:strips]) < SG.unit_bytes(d.models[:tiles])
        end
        # every solved ray is in exactly one unit; the ranks own contiguous groups
        @test sort!(reduce(vcat, [u.rays for u in d.units])) == findall(table.valid)
        @test issorted(d.first_unit) && d.first_unit[1] == 1 && d.first_unit[end] == length(d.units) + 1
    end
end

@testset "spherical views: detector image, PSF and masks" begin
    rng = MersenneTwister(2); box = SG.SphericalBox(0.0, 0.0; dx_m=4e5, dy_m=4e5, nx=8, ny=8)
    kernel = SG.camera_psf(Dict("psf" => "gaussian", "fwhm_m" => 9e5), 3e5)     # 2.4 subpixels FWHM
    halo = (size(kernel) .- 1) .÷ 2; det = _detector_at(box, 16, 14; integration=2, halo)
    sx, sy = SG.fine_shape(det); valid = fill(true, sx, sy); bad = (halo[1] + 5, halo[2] + 7); valid[bad...] = false
    op = SG.SphericalDetectorImage(det, kernel, vec(valid), 2)
    @test sum(kernel) ≈ 1 atol = 1e-15
    # a ray masked inside a support masks exactly the pixels whose truncated support holds it
    k = det.integration; rx, ry = halo
    holds(i, j) = any(kernel[bad[1]-a+rx+1, bad[2]-b+ry+1] > 0 for a in rx+(i-1)*k+1:rx+i*k, b in ry+(j-1)*k+1:ry+j*k
        if abs(bad[1] - a) <= rx && abs(bad[2] - b) <= ry)
    @test op.mask == [holds(i, j) for i in 1:det.nx, j in 1:det.ny]
    @test any(op.mask) && !all(op.mask)
    @test all(op.validity[.!op.mask] .== 1) && all(op.validity[op.mask] .< 1)
    # valid pixels see no masked ray: they do not change with its value, and are not renormalised
    x = randn(rng, 2, sx * sy); y = copy(x); y[:, LinearIndices(valid)[bad...]] .= 1e6
    a = copy(SG.detector_image!(op, x)); b = copy(SG.detector_image!(op, y))
    @test a[:, :, .!op.mask] == b[:, :, .!op.mask] && a[:, :, op.mask] != b[:, :, op.mask]
    # the adjoint
    x[:, .!vec(valid)] .= 0; s = randn(rng, 2, 1, det.nx, det.ny)
    xb = SG.detector_image_adjoint!(zeros(2, sx * sy), op, s)
    @test isapprox(sum(s .* SG.detector_image!(op, x)), sum(xb .* x); rtol=1e-13)
    @test all(xb[:, .!vec(valid)] .== 0)
end

# ---------------------------------------------------------------------------------------------------------------------
# The runtime: configuration, FITS pointing, the mesh atmosphere of a state, and a run from TOML
# ---------------------------------------------------------------------------------------------------------------------

isdefined(Main, :SmoothMeshTestPopulations) || include(joinpath(@__DIR__, "population_mesh.jl"))
isdefined(Main, :fake_fsdp_population_backend) || include(joinpath(@__DIR__, "fake_fsdp_backend.jl"))

"""A detector header of `nx` × `ny` pixels of `pixel` arcsec at HPC `center` [arcsec], with the observer."""
_detector_header(center, nx, ny; pixel=0.03, rotation=0.0, observer=(0.0, 0.0, SG.ASTRONOMICAL_UNIT_M)) =
    Dict{String,Any}("CTYPE1" => "HPLN-TAN", "CTYPE2" => "HPLT-TAN", "CUNIT1" => "arcsec", "CUNIT2" => "arcsec",
        "CRPIX1" => (nx + 1) / 2, "CRPIX2" => (ny + 1) / 2, "CRVAL1" => center[1], "CRVAL2" => center[2],
        "CDELT1" => pixel, "CDELT2" => pixel, "CROTA2" => rotation, "HGLN_OBS" => observer[1],
        "HGLT_OBS" => observer[2], "DSUN_OBS" => observer[3])
"""Writes a FITS image HDU of `nx` × `ny` with the header `h` (keys absent from h are not written)."""
function _write_fits(path, h, nx, ny)
    keys = collect(Base.keys(h)); SG.FITSIO.FITS(path, "w") do f
        write(f, zeros(Float32, nx, ny); header=SG.FITSIO.FITSHeader(keys, [h[k] for k in keys], fill("", length(keys))))
    end
    path
end

@testset "spherical views: FITS pointing, the observer, and the PSF of the Cartesian path" begin
    mktempdir() do dir
        h = _detector_header((300.0, -150.0), 16, 12); fits = _write_fits(joinpath(dir, "wcs.fits"), h, 16, 12)
        d(spatial) = Dict{String,Any}("name" => "sst", "spatial" => merge(Dict{String,Any}("wcs_fits" => fits), spatial))
        @test SG._spherical_pointing(d(Dict()))["CRVAL1"] == 300.0
        # the TOML may repeat a header key within its tolerance, and adds keys the header lacks
        ok = SG._spherical_pointing(d(Dict("wcs" => Dict("CRVAL1" => 300.0 + 0.5e-3, "CRPIX2" => 6.5 + 5e-7,
            "CDELT1" => 0.03 * (1 + 5e-10), "CROTA2" => 5e-7, "LONPOLE" => 180.0))))
        @test ok["CRVAL1"] == 300.0 && ok["LONPOLE"] == 180.0
        for (k, v) in (("CRVAL1", 300.0 + 2e-3), ("CRPIX2", 6.5 + 2e-6), ("CDELT1", 0.03 * (1 + 2e-9)), ("CROTA2", 2e-6),
                       ("CTYPE1", "HPLN-STG"))
            @test_throws ArgumentError SG._spherical_pointing(d(Dict("wcs" => Dict(k => v))))
        end
        # the observer: the view's TOML and the headers agree, or the run is refused
        view(o) = SG.SphericalViewConfig(o)
        o = SG._spherical_observer("v", view(nothing), [("sst", h)])
        @test o.distance_m == SG.ASTRONOMICAL_UNIT_M && o.lon == 0 && o.lat == 0
        @test SG._spherical_observer("v", view((1e-7, 0.0, SG.ASTRONOMICAL_UNIT_M)), [("sst", h)]).lon == deg2rad(1e-7)
        @test_throws ArgumentError SG._spherical_observer("v", view((1e-5, 0.0, SG.ASTRONOMICAL_UNIT_M)), [("sst", h)])
        @test_throws ArgumentError SG._spherical_observer("v", view((0.0, 0.0, 1.0000001 * SG.ASTRONOMICAL_UNIT_M)), [("sst", h)])
        carrington = Dict{String,Any}(k => v for (k, v) in h if !(k in ("HGLN_OBS", "HGLT_OBS", "DSUN_OBS")))
        carrington["CRLN_OBS"] = 120.0; carrington["CRLT_OBS"] = 1.2
        e = try SG._spherical_observer("v", view(nothing), [("sst", carrington)]); nothing catch x; x end
        @test e isa ArgumentError && occursin("tools/observer.py", e.msg)
        @test_throws ArgumentError SG._spherical_observer("v", view(nothing), [("sst", delete!(copy(carrington), "CRLN_OBS"))])
        # the detector shape: the image HDU, the TOML and the observation agree
        header = SG._spherical_pointing(d(Dict()))
        @test SG._detector_shape(d(Dict()), header, nothing) == (16, 12)
        @test SG._detector_shape(d(Dict("nx" => 16, "ny" => 12)), header, (16, 12)) == (16, 12)
        @test_throws DimensionMismatch SG._detector_shape(d(Dict("nx" => 12, "ny" => 16)), header, nothing)
    end
    # the PSF: the same kernel as a Cartesian dataset of the same pixels, seen from the same distance
    D = 1.48e11; p = 0.059; k = 2
    for (spherical, cartesian) in ((Dict("psf" => "gaussian", "fwhm_arcsec" => 0.13),
                                    Dict("psf" => "gaussian", "fwhm_m" => 0.13 * SG.ARCSEC * D)),
                                   (Dict("psf" => "airy", "aperture_m" => 0.97, "wavelength_m" => 656.3e-9),
                                    Dict("psf" => "airy", "aperture_m" => 0.97, "wavelength_m" => 656.3e-9, "observer_distance_m" => D)))
        a = SG._spherical_psf(Dict("spatial" => spherical), p * SG.ARCSEC, k, D)
        geometry = SG._camera_geometry(Dict("pixel_arcsec" => p, "observer_distance_m" => D))
        @test a == SG.camera_psf(cartesian, geometry.pixel_m / k)
        @test sum(a) ≈ 1 atol = 1e-15
    end
end

"""An initial atmosphere file that records only its box (what `load_config` reads; the tests pass the atmosphere)."""
_box_file(path, box) = (SG.HDF5.h5open(f -> SG.write_spherical_box!(f, box), path, "w"); path)
const _DOCUMENT_BOX = SG.SphericalBox(deg2rad(20), deg2rad(5); rotation=deg2rad(10), dx_m=4.8e4, dy_m=4.8e4, nx=12, ny=10)

"""A spherical run's TOML document (forward, normal + an inclined Cartesian view + a spherical view), as a Dict; its
initial atmosphere file records the box of [spherical.box], with 12 × 10 columns."""
function _spherical_document(dir, fits)
    doc = SG.TOML.parsefile(joinpath(@__DIR__, "..", "configs", "example_intensity_nonprd.toml"))
    foreach(k -> delete!(doc, k), ("regions", "view"))
    doc["inputs"]["initial_atmosphere_file"] = _box_file(joinpath(dir, "box_atmosphere.h5"), _DOCUMENT_BOX)
    doc["mode"] = "forward"; doc["observation"] = Dict("stokes" => ["I"]); doc["grid"] = Dict("dx_m" => 4.8e4, "dy_m" => 4.8e4)
    doc["equilibrium"]["eos_table_file"] = MESH_EOS_TABLE
    doc["lines"] = [Dict("name" => "ha", "start_angstrom" => 6562.6, "step_angstrom" => 0.05, "count" => 5,
        "normalization" => 1.0, "sources" => [Dict("mode" => "ffno")])]
    doc["views"] = [Dict{String,Any}("name" => "incl", "mu" => 0.8, "azimuth_deg" => 30.0),
        Dict{String,Any}("name" => "sun", "geometry" => "spherical")]
    doc["spherical"] = Dict("box" => Dict("center_hgs_deg" => [20.0, 5.0], "rotation_deg" => 10.0))
    doc["datasets"] = [Dict{String,Any}("name" => "disk", "view" => "sun", "lines" => ["ha"], "include_periodic_fill" => true,
        "wavelength_angstrom" => [6562.65, 6562.7, 6562.75], "spatial" => Dict{String,Any}("wcs_fits" => fits,
        "integration_subpixels" => 2, "psf" => "gaussian", "fwhm_arcsec" => 0.05))]
    doc["population"] = Dict{String,Any}("mesh" => Dict{String,Any}("bottom_m" => -1e6, "top_m" => 3e6, "spacing_m" => 2e4, "uniform_top_m" => 2e6,
        "stretch" => 1.05, "max_spacing_m" => 5e4))
    doc["parallel"] = Dict("enabled" => false, "threads_per_rank" => Threads.nthreads())
    doc["outputs"] = Dict{String,Any}("synthesis_file" => joinpath(dir, "out", "synthesis.h5"),
        "atmosphere_file" => joinpath(dir, "out", "atmosphere.h5"), "normal_view" => true)
    doc
end
_write_document(dir, name, doc) = (path = joinpath(dir, name); open(io -> SG.TOML.print(io, doc), path, "w"); path)

@testset "spherical views: mixed per-view geometries, and what is refused" begin
    mktempdir() do dir
        box = SG.SphericalBox(deg2rad(20), deg2rad(5); dx_m=4.8e4, dy_m=4.8e4, nx=1, ny=1)
        c = SG.hgs_to_hpc(_VIEW_OBSERVER, SG.box_point(box, 0.0, 0.0, 0.0))[1:2] ./ SG.ARCSEC
        fits = _write_fits(joinpath(dir, "wcs.fits"), _detector_header(c, 8, 6), 8, 6)
        doc = _spherical_document(dir, fits)
        config = SG.load_config(_write_document(dir, "run.toml", doc)); mc = config.multi_camera
        @test mc.view_names == ["normal", "incl", "sun"] && length(mc.views) == 2 && length(mc.spherical_views) == 1
        @test SG.has_inclined_views(mc) && SG.has_spherical_views(mc) && mc.spherical.center == (20.0, 5.0)
        @test config.population_mesh !== nothing && !config.population_mesh.adaptive        # fixed by default
        # the top-level default: every view spherical unless it says otherwise
        top = deepcopy(doc); top["geometry"] = "spherical"; top["views"] = [Dict("name" => "incl", "mu" => 0.8,
            "geometry" => "inclined"), Dict("name" => "sun")]
        @test SG.load_config(_write_document(dir, "top.toml", top)).multi_camera.view_names == ["normal", "incl", "sun"]
        refused(f) = (bad = deepcopy(doc); f(bad); @test_throws ArgumentError SG.load_config(_write_document(dir, "bad.toml", bad)))
        refused(b -> b["population"]["mesh"]["refinement"] = "adaptive")                       # an adaptive mesh
        refused(b -> b["datasets"][1]["spatial"]["pixel_m"] = 4e4)                               # a Cartesian camera key
        refused(b -> delete!(b["datasets"][1]["spatial"], "wcs_fits"))                           # no pointing
        # the box: the file records it, and [spherical.box] may only repeat it
        nobox = _box_file(joinpath(dir, "nobox.h5"), _DOCUMENT_BOX); SG.HDF5.h5open(f -> SG.HDF5.delete_object(f, "spherical_box"), nobox, "r+")
        refused(b -> (b["inputs"]["initial_atmosphere_file"] = nobox))                          # a file without its box
        refused(b -> (b["inputs"]["initial_atmosphere_file"] = joinpath(dir, "absent.h5")))     # no file
        filebox = deepcopy(doc); delete!(filebox, "spherical")
        fromfile = SG.load_config(_write_document(dir, "filebox.toml", filebox))
        @test SG._spherical_box(fromfile, Dict(), 12, 10) === fromfile.multi_camera.spherical.file_box
        @test SG._spherical_box(config, Dict(), 12, 10).lon == deg2rad(20)                       # TOML and file agree
        @test_throws ArgumentError SG._spherical_box(config, Dict(), 13, 10)                    # not the atmosphere's grid
        for (key, value) in (("center_hgs_deg", [20.0, 5.0 + 1e-6]), ("rotation_deg", 10.001), ("nx", 13))
            moved = deepcopy(doc); moved["spherical"]["box"][key] = value
            @test_throws ArgumentError SG._spherical_box(SG.load_config(_write_document(dir, "moved.toml", moved)), Dict(), 12, 10)
        end
        refused(b -> (b["outputs"]["spherical_samples"] = "yes"))                                # per-sample outputs: a Bool
        refused(b -> (b["views"] = b["views"][1:1]; delete!(b, "spherical"); delete!(b, "datasets");
            b["outputs"]["spherical_samples"] = true))                                             # without spherical views
        refused(b -> (b["views"] = b["views"][1:1]))                                             # [spherical] without the view
        refused(b -> (push!(b["views"], Dict("name" => "far", "geometry" => "spherical"))))      # a view without dataset
        refused(b -> (b["mode"] = "inversion"))                                                  # derivatives: Phase 7
        refused(b -> (b["views"][2]["mu"] = 0.5))                                                # μ comes from the geometry
    end
end

"""The equilibrium of an input that already holds ρ, nₑ, z and log τ500: nothing to do."""
struct _GivenStateEquilibrium <: SG.AbstractEquilibriumBackend end
SG.reconstruct_equilibrium!(::_GivenStateEquilibrium, distributed, context) =
    SG.EquilibriumOutcome(true, :converged, :column_hse, :given_state, 0, 0.0, String[], nothing)

@testset "spherical views: the mesh atmosphere of a run's state" begin
    context = SG.serial_context(); eos = SG.WittBifrostEOS.load_table(MESH_EOS_TABLE)
    config = PopulationMeshConfig(bottom_m=-1e6, top_m=3e6, spacing_m=2e4, uniform_top_m=2e6, stretch=1.05, max_spacing_m=5e4)
    model = MeshPopulationModel(SmoothMeshTestPopulations([0.8 0.1 -0.2 0.3 1.1 0.9; -0.5 0.2 0.1 -0.4 0.7 1.3], [0.4, -0.6]),
        config, eos, 274.0; log=false)
    a = mesh_test_atmosphere(nx=5, ny=4); a.vturb .= 1.2e3
    backend = SG.RootDistributedPopulationModel(model, 2, model)
    dist = SG.distribute_atmosphere(Float64, a, context); p = zeros(size(a.temperature)..., 2)
    SG.predict_distributed_populations!(p, backend, dist, context)
    spherical = (engines=SG.SphericalViewEngine[], offsets=Vector{Int}[], total=0, planes=1, mesh_model=model)
    s = SG._spherical_synthesizer(nothing, 0, spherical, backend, dist, context)
    m = SG._spherical_state_mesh!(s, dist.local_atmosphere, p)
    reference = SG.spherical_mesh_atmosphere(model, a; levels=2)
    @test all(getfield(m, f) == getfield(reference, f) for f in (:z, :temperature, :vx, :vy, :vz, :vturb, :pgas, :rho, :ne,
        :populations, :log_temperature, :log_pgas, :log_rho, :log_ne, :log_populations))
    # populations predicted from another state are refused
    dist.local_atmosphere.temperature .*= 1.01
    @test_throws ArgumentError SG._spherical_state_mesh!(s, dist.local_atmosphere, p)
    # an adaptive mesh is refused
    adaptive = MeshPopulationModel(model.inner, PopulationMeshConfig(adaptive=true), eos, 274.0; log=false)
    @test_throws ArgumentError SG._spherical_mesh_model(SG.RootDistributedPopulationModel(adaptive, 2, adaptive))
end

@testset "spherical views: a forward run from TOML (normal, inclined and spherical views)" begin
    context = SG.serial_context(options=SG.ParallelOptions(threads_per_rank=Threads.nthreads()))
    eos = SG.WittBifrostEOS.load_table(MESH_EOS_TABLE); κ = 1 / (3e-4 * 1.2e5)
    gray = SG.MixedIntensitySynthesizer([SG.OpacityContributor(_GrayViewOpacity(κ))])
    mktempdir() do dir
        box0 = SG.SphericalBox(deg2rad(20), deg2rad(5); rotation=deg2rad(10), dx_m=4.8e4, dy_m=4.8e4, nx=12, ny=10)
        c = SG.hgs_to_hpc(_VIEW_OBSERVER, SG.box_point(box0, 0.0, 0.0, 0.0))[1:2] ./ SG.ARCSEC
        fits = _write_fits(joinpath(dir, "wcs.fits"), _detector_header(c, 8, 6), 8, 6)
        config = SG.load_config(_write_document(dir, "run.toml", _spherical_document(dir, fits)))
        atmosphere = mesh_test_atmosphere(nx=12, ny=10); atmosphere.vturb .= 1.5e3
        server = Ref{Any}()
        factory = SG.InversionModelFactory(2, (cfg, dist, ws, ctx) -> begin
            backend, task = fake_fsdp_population_backend(levels=2, value=1f14, temperature_scaled=true); server[] = task
            mesh = MeshPopulationModel(backend.root_model, cfg.population_mesh, eos, 274.0; log=false)
            line = SG.FFNOTransition(:H, 656.28e-9, 1, 2, 0.64, 1.67e-27, 0.0)       # equal level populations: χ = 0
            model = SG.MixedIntensitySynthesizer([SG.OpacityContributor(_GrayViewOpacity(κ)), SG.OpacityContributor(line)])
            λ = cfg.synthesis.wavelength_m
            SG.HybridForwardModel(SG.RootDistributedPopulationModel(mesh, 2, mesh), SG.NonPRD(),
                [SG.RegionSynthesisSetup(λ, λ, model)], SG.IdentityObservation(), _GivenStateEquilibrium(), SG.CapabilityManifest())
        end)
        result = SG.run_inversion!(config, SG.InversionInputBundle(atmosphere, nothing), factory, context); wait(server[])
        SG.write_inversion_outputs(config, result)
        image, rays = SG.HDF5.h5open(config.outputs.synthesis_file, "r") do f
            @test haskey(f, "intensity") && haskey(f["views"], "incl")                     # the normal and inclined views
            g = f["datasets"]["disk"]
            @test read(SG.HDF5.attributes(g)["geometry"]) == "spherical" && read(SG.HDF5.attributes(g)["view"]) == "sun"
            # every ray solved (wrapped rays are valid here): validity 1 to round-off, nothing masked
            @test size(read(g["tx_arcsec"])) == (6, 8) && all(abs.(read(g["validity"]) .- 1) .<= 1e-12) &&
                all(read(g["mask"]) .== 0)
            read(g["intensity"]), Dict(k => read(g["rays"][k]) for k in keys(g["rays"]))
        end
        @test size(image) == (1, 1, 3, 6, 8) && all(isfinite, image) && all(>(0), image)
        @test all(0 .< rays["mu_entry"] .<= 1) && all(rays["mu_deepest"] .<= rays["mu_entry"] .+ 1e-12)
        @test all(rays["class"] .== 2)                                                     # deep
        # the image again, independently: the Phase 2 mesh atmosphere, every ray on its own, the PSF and subpixels
        reference = SG.spherical_mesh_atmosphere(MeshPopulationModel(SmoothMeshTestPopulations(zeros(2, 6), zeros(2)),
            config.population_mesh, eos, 274.0; log=false), atmosphere; levels=2)
        header = SG._spherical_pointing(config.multi_camera.datasets[1]); wcs = SG.ZenithalWCS(header)
        kernel = SG._spherical_psf(config.multi_camera.datasets[1], SG.detector_pixel_angle(wcs), 2, SG.ASTRONOMICAL_UNIT_M)
        det = SG.SphericalDetector(wcs, 8, 6; integration=2, halo=(size(kernel) .- 1) .÷ 2)
        view = SG.SphericalView(_VIEW_OBSERVER, box0, reference.z, [det]; periodic=[true])
        λ = config.synthesis.wavelength_m; R = SG.spectral_response(λ, [6562.65, 6562.7, 6562.75] .* 1e-10)
        scale = SG.output_intensity_scale(config.regions, config.outputs.intensity_units)
        spectra = zeros(3, prod(SG.fine_shape(det))); rw = SG.RayColumnWorkspace(); I = zeros(5)
        for g in axes(spectra, 2)
            SG.synthesize_ray!(I, gray, reference, box0, SG.solar_ray(view, g), λ; max_step_m=4.8e4, workspace=rw)
            spectra[:, g] = R * (scale .* I)
        end
        op = SG.SphericalDetectorImage(det, kernel, fill(true, size(spectra, 2)), 3)
        @test image == SG._with_time_slyx(SG.detector_image!(op, spectra))
    end
end
