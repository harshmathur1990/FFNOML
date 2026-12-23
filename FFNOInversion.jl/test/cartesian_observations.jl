using Test, FFNOInversion, HDF5
import FFNOInversion as SG

# `[[observations]]` in Cartesian geometry, without a file, with masks, and `[outputs] views` (CartesianObservations.jl).
isdefined(Main, :_observation_file) || include("observation_config.jl")

_hpc_of(lon, lat, o) = SG.hgs_to_hpc(o, SG.hgs_cartesian(deg2rad(lon), deg2rad(lat), SG.SOLAR_RADIUS_M))[1:2] ./ SG.ARCSEC

@testset "Cartesian observations: detectors on the flat box, against the curved Sun" begin
    # over a few pixels the plane is the sphere: every corner of turned, mirrored and other observers' detectors must fall on
    # the pixel the curved Sun puts it on (the drift), whatever the reference
    earth = (0.0, 5.0, SG.ASTRONOMICAL_UNIT_M); orbiter = (35.0, -4.0, 7.5e10); observer(o) = SG.SolarObserver(; lon_deg=o[1], lat_deg=o[2], distance_m=o[3])
    p(o) = _hpc_of(40.0, 18.0, observer(o)); wcs(o; kw...) = SG.ZenithalWCS(_detector_header(p(o), 8, 6; observer=o, kw...))
    mirrored = _detector_header(p(earth), 8, 6; pixel=0.05, observer=earth); mirrored["CDELT2"] *= -1
    ws = [wcs(earth; pixel=0.05), wcs(earth; pixel=0.05, rotation=28.0), wcs(orbiter; pixel=0.1, rotation=-115.0), SG.ZenithalWCS(mirrored)]
    os = observer.([earth, earth, orbiter, earth]); shapes = fill((8, 6), 4)
    for reference in 1:4
        f = SG._flat_from_pointing(["a", "b", "c", "d"], ws, shapes, os, reference)
        @test all(x -> x.drift_pixels < 2e-3, f)
        g = SG.pointing_geometry(p(earth), 0.0, earth[3])                       # μ does not depend on the box
        @test all(isapprox(f[i].view.mu, g.mu; atol=1e-6) for i in (1, 2, 4)) && f[4].flip === :y && f[1].flip === :none
        # the reference's tilt within 45° of a box axis, as near as it can be
        φ = f[reference].view.azimuth_deg; @test abs(φ - 90round(φ / 90)) < 1e-6
    end
    # a wide field: the log says how far the plane is off
    wide = SG._flat_from_pointing(["w"], [SG.ZenithalWCS(_detector_header(p(earth), 1000, 1000; pixel=0.1, observer=earth))], [(1000, 1000)], os[1:1], 1)
    @test wide[1].drift_pixels > 1
    # disc centre: the normal view, the box axes along the image's
    centre = SG._flat_from_pointing(["n"], [SG.ZenithalWCS(_detector_header((0.0, 0.0), 8, 6; pixel=0.05, rotation=20.0))], [(8, 6)],
        [observer((0.0, 0.0, SG.ASTRONOMICAL_UNIT_M))], 1)[1]
    @test is_vertical(centre.view) && abs(centre.roll_deg) < 1e-6 && centre.drift_pixels < 2e-3
    # an image along the box axes: one column per pixel
    for φ in (0.0, 90.0, 180.0, 270.0)
        v = SG._flat_view(0.5, φ); A = SG._camera_matrix(v, SG.CameraGeometry(; pixel_m=1.0, roll_deg=SG._box_aligned_roll(v)))
        @test A ≈ (φ in (0.0, 180.0) ? [0.5 0; 0 1] : [1 0; 0 0.5]) atol = 1e-12
        f = SG.FlatObservation(v, SG._box_aligned_roll(v), :none, 1e5, 1.0, (4.5, 3.5), (0.0, 0.0), nothing)
        g = SG._plan_flat_grid([f], [(8, 6)], [(0, 0)], 1)
        @test (g.nx, g.ny) == (8, 6) && (g.dx_m, g.dy_m) == (φ in (0.0, 180.0) ? (2e5, 1e5) : (1e5, 2e5))
        h = SG._plan_flat_grid([f], [(8, 6)], [(1.5, 1.5)], 1); @test (h.nx, h.ny) == (12, 10)
    end
end

@testset "Cartesian observations: the frame on the reference detector's axes" begin
    # e1 is the sky direction whose image is the detector's +x axis: a point s e1 on the sky, carried along n to the
    # photosphere, lands on +x of the detector; e2 = n × e1 completes it; an aligned detector keeps the view's own axes
    for (mu, φ) in ((1.0, 0.0), (0.6, 30.0), (0.35, 200.0)), roll in (0.0, 28.0, -115.0), flip in (:none, :y)
        v = SG._flat_view(mu, φ); g = SG.CameraGeometry(; pixel_m=1.0, roll_deg=SG._box_aligned_roll(v) - roll, flip)
        n, e1, e2 = SG._detector_axes(v, g)
        @test abs(SG._dot(e1, n)) < 1e-12 && abs(SG._dot(e1, e1) - 1) < 1e-12 && all(isapprox.(e2, SG._cross(n, e1); atol=1e-12))
        foot = SG._sub(e1, SG._scale(e1[3] / n[3], n)); image = SG._camera_matrix(v, g) * [foot[1], foot[2]]
        @test image[1] > 0 && abs(image[2]) < 1e-12 * image[1]
        roll == 0 && flip === :none && @test all(isapprox.(e1, SG.observer_axes(v)[2]; atol=1e-12))
    end
end

@testset "Cartesian observations: the grid is planned from the reference's detector" begin
    # two detectors on one view, of other parities: the columns follow the one [frame] reference names
    set(nx, ny, reference) = Dict{String,Any}("view" => SG.NORMAL_VIEW, "frame_reference" => reference, "spatial" => Dict{String,Any}(
        "roll_deg" => 0.0, "flip" => "none", "pixel_m" => 1e5, "nx" => nx, "ny" => ny, "center_pixel" => [(nx + 1) / 2, (ny + 1) / 2],
        "offset_m" => [0.0, 0.0], "integration_subpixels" => 1, "psf" => "none"))
    cfg(r) = Dict{String,Any}("views" => Any[], "observation" => Dict{String,Any}("view" => SG.NORMAL_VIEW),
        "datasets" => [set(8, 6, r == 1), set(7, 5, r == 2)])
    @test isodd(SG._planned_flat_grid(cfg(2)).nx) && iseven(SG._planned_flat_grid(cfg(1)).nx)
end

@testset "HDF5 observations: Stokes names in one string, vacuum wavelengths, responses in the data's order" begin
    # as FFNOInversion writes its synthesis: datasets/<name>/ with the axes as HDF5.jl shows them
    mktempdir() do dir
        path = joinpath(dir, "s.h5"); air = [6564.0, 6564.5, 6565.0] .* 1e-10; w = SG._air_to_vacuum_nm.(air .* 1e9) .* 1e-9
        h5open(path, "w") do f
            g = create_group(create_group(f, "datasets"), "ha"); g["intensity"] = ones(4, 3, 5, 6); g["wavelength_m"] = w
            attributes(g)["stokes"] = "I,Q,U,V"; attributes(g)["wavelength_frame"] = "vacuum"
        end
        o = SG.open_observation(path; group="datasets/ha", storage_order="julia")
        # back on the air grid the synthesis was written for, to round-off
        @test o.stokes == [:I, :Q, :U, :V] && o.dims == (6, 5, 3, 4, 1) && maximum(abs.(o.wavelength_m ./ air .- 1)) < 1e-14
    end
    r = Dict{String,Any}("type" => "file", "file" => "t.h5")
    @test SG._sorted_response(r, [3.0, 1.0, 2.0])["row_order"] == [2, 3, 1] && SG._sorted_response(r, [1.0, 2.0]) === r
    # a given grid is checked against each Gaussian response at the ends of its own data
    line() = Dict{String,Any}("name" => "ha", "start_angstrom" => 6561.0, "step_angstrom" => 0.02, "count" => 181)
    core = (wavelength_m=[6562.7, 6562.8, 6562.9] .* 1e-10,); wide = (wavelength_m=collect(6561.0:0.1:6564.6) .* 1e-10,)
    g = (Dict{String,Any}("type" => "gaussian"), 0.15, 0.1); none = (Dict{String,Any}("type" => "none"), 0.0, Inf)
    @test SG._line_grid!(line(), [core, wide], [g, none])["count"] == 181
    @test_throws "cuts off" SG._line_grid!(line(), [core, wide], [none, g])
    # without nx and ny an offset would move nothing
    @test_throws "offset_m" SG._flat_from_view(Dict{String,Any}("name" => "o", "view" => Dict{String,Any}("pixel_m" => 1e5, "offset_m" => [1e5, 0.0])), nothing)
end

@testset "PR review: FITS wavelength frames, the ray fingerprint, masked continua, noise_at limits, sigma, checkpoints" begin
    mktempdir() do dir
        # WAVE is vacuum and AWAV air (FITS standard): the same air wavelengths from both
        F = SG.FITSIO; air = 6173.334e-10 .+ [0.0, 0.01e-10, 0.02e-10]; vac = SG._air_to_vacuum_nm.(air .* 1e9) .* 10
        cube(name, ctype, w) = (path = joinpath(dir, name); F.FITS(path, "w") do f
            keys_ = ["CTYPE1", "CTYPE2", "CTYPE3", "CUNIT1", "CUNIT2", "CUNIT3", "CRPIX3", "CRVAL3", "CDELT3", "TELESCOP", "DATE-OBS"]
            write(f, ones(Float32, 4, 3, 3); header=F.FITSHeader(keys_, Any["HPLN-TAN", "HPLT-TAN", ctype, "arcsec", "arcsec", "Angstrom",
                1.0, w[1], (w[3] - w[1]) / 2, "SDO", "2022-03-08T00:00:00"], fill("", 11)))
        end; path)
        a = SG.open_observation(cube("air.fits", "AWAV", air .* 1e10)).wavelength_m; v = SG.open_observation(cube("vac.fits", "WAVE", vac)).wavelength_m
        @test maximum(abs.(a ./ air .- 1)) < 1e-14 && maximum(abs.(v ./ air .- 1)) < 1e-12
        # the rays' fingerprint sees the magnetic field and values moved between points, whatever their sum
        at = mesh_test_atmosphere(nx=4, ny=3); g(f) = [f(k, i, j) for k in axes(at.temperature, 1), i in 1:4, j in 1:3]
        B() = SG.MagneticField3D(g((k, i, j) -> 0.01i), g((k, i, j) -> 0.02j), g((k, i, j) -> 0.05))
        make() = SG.Atmosphere3D(at.grid, copy(at.temperature), at.vx, at.vy, at.vz, at.vturb; rho=at.rho, ne=at.ne, z=at.z, magnetic_field=B())
        m = (context=SG.serial_context(),); p = ones(size(at.temperature)..., 2); a0 = make(); f0 = SG._ray_fingerprint(m, a0, p)
        @test SG._ray_fingerprint(m, make(), p) == f0
        a1 = make(); a1.magnetic_field.Bz[3, 2, 2] += 1e-6; @test SG._ray_fingerprint(m, a1, p) != f0
        a2 = make(); a2.temperature[[1, 2]] .= a2.temperature[[2, 1]]; @test SG._ray_fingerprint(m, a2, p) != f0
        # signs reversed in pairs, and neutral hydrogen alone
        a3 = make(); a3.magnetic_field.Bx[1:2] .*= -1; @test SG._ray_fingerprint(m, a3, p) != f0
        a4 = make(); a4.h_neutral = ones(size(a4.temperature)); f4 = SG._ray_fingerprint(m, a4, p); a4.h_neutral[7] = 2.0
        @test f4 != f0 && SG._ray_fingerprint(m, a4, p) != f4
        # the tile seeds the hash: the same values on another tile give another one
        tile(x) = (context=SG.serial_context(), distributed=(tile=(xrange=x, yrange=1:3),))
        @test SG._ray_fingerprint(tile(1:4), a0, p) != SG._ray_fingerprint(tile(5:8), a0, p)
        # the continuum outside the mask: a masked hot pixel does not raise it
        wave = [6562.6, 6562.7, 6562.8] .* 1e-10; I = ones(10, 10, 3, 1); I[5, 5, :, 1] .= 100.0; path = joinpath(dir, "c.h5")
        _observation_file(path, _detector_header((0.0, 0.0), 10, 10), wave, I); keep = ones(10, 10); keep[5, 5] = 0
        h5open(f -> (f["keep"] = keep), path, "r+"); o = SG.open_observation(path)
        @test SG._observed_continuum(o, 1:10, 1:10, 1.0; mask="keep") ≈ 1.0 && SG._observed_continuum(o, 1:10, 1:10, 1.0) ≈ 1.99
        # noise_at limits hold the sample on them, to the round-off of metres to Å
        e = Dict{String,Any}("file" => path, "scan" => 1, "group" => "", "storage_order" => "python", "x" => [1, 10], "y" => [1, 10],
            "scale" => 1.0, "noise" => [0.01], "noise_at" => [Dict{String,Any}("angstrom" => [6562.5, 6562.7], "noise" => [0.002])])
        σ = SG._read_observation_dataset(Dict{String,Any}("name" => "c", "observation" => e), SG.StokesSet(:I)).sigma
        @test σ[1:2, 1, 1, 1] == [0.002, 0.002] && σ[3, 1, 1, 1] == 0.01
        # an upper limit whose sample comes back from metres above it (6173.3 Å → 6173.300000000001)
        @test 1e10 * (6173.3 * 1e-10) > 6173.3
        path2 = joinpath(dir, "c2.h5"); _observation_file(path2, _detector_header((0.0, 0.0), 10, 10), [6173.1, 6173.2, 6173.3] .* 1e-10, ones(10, 10, 3, 1))
        e2 = merge(e, Dict{String,Any}("file" => path2, "noise_at" => [Dict{String,Any}("angstrom" => [6173.2, 6173.3], "noise" => [0.002])]))
        σ2 = SG._read_observation_dataset(Dict{String,Any}("name" => "c2", "observation" => e2), SG.StokesSet(:I)).sigma
        @test σ2[:, 1, 1, 1] == [0.01, 0.002, 0.002]
        # a sigma of another shape than the intensity is refused when the file is opened
        h5open(f -> (f["sigma"] = ones(1, 3, 10, 10)), path, "r+"); @test_throws "sigma has size" SG.open_observation(path)
    end
    # a checkpoint's identity holds the observed data whatever the views; a fresh start from its controls may change them
    model(data) = (synthesizer=nothing, observation=SG.CameraObservation(SG.AbstractCameraDataset[], (1, 1, 2, 2); data_signature=data))
    problem(data) = (model=model(data), correction_signature="absolute-v1", reference_id="r")
    saved = (control_mapping=SG._checkpoint_mapping(problem("a")),)
    @test SG._check_checkpoint_mapping(saved, problem("a"))
    @test_throws "observed data differ" SG._check_checkpoint_mapping(saved, problem("b"))
    @test SG._check_checkpoint_mapping(saved, problem("b"); observations=false)
    # a camera checkpoint of before the operator's own signature is refused for a fresh start, with the reason
    old = (control_mapping=Base.structdiff(saved.control_mapping, NamedTuple{(:camera_operator,)}),)
    @test_throws "written before" SG._check_checkpoint_mapping(old, problem("a"); observations=false)
end

@testset "observation masks" begin
    mktempdir() do dir
        F = SG.FITSIO; path = joinpath(dir, "m.h5"); wave = [6562.6, 6562.7, 6562.8] .* 1e-10
        _observation_file(path, _detector_header((0.0, 0.0), 5, 4), wave, ones(5, 4, 3, 2))
        image = ones(5, 4); image[2, 3] = 0; cube = ones(5, 4, 3, 2, 1); cube[4, 1, 2, 2, 1] = 0
        h5open(path, "r+") do f; f["image"] = image; f["cube"] = cube; f["bad"] = ones(3, 3); end
        o = SG.open_observation(path); a = SG.read_observation_mask(o, "image"; x=2:4, y=2:4); b = SG.read_observation_mask(o, "cube")
        @test size(a) == (3, 3, 3, 2) && all(iszero, a[1, 2, :, :]) && count(iszero, a) == 6 && findall(iszero, b) == [CartesianIndex(4, 1, 2, 2)]
        @test_throws "size" SG.read_observation_mask(o, "bad"); @test_throws "no mask dataset" SG.read_observation_mask(o, "none")
        fits = joinpath(dir, "m.fits"); keys_ = ["CTYPE1", "CTYPE2", "CTYPE3", "CUNIT1", "CUNIT2", "CUNIT3", "CRPIX3", "CRVAL3", "CDELT3", "TELESCOP", "DATE-OBS"]
        F.FITS(fits, "w") do f
            write(f, ones(Float32, 5, 4, 3); header=F.FITSHeader(keys_, Any["HPLN-TAN", "HPLT-TAN", "AWAV", "arcsec", "arcsec", "Angstrom", 1.0, 6562.6, 0.1,
                "SST", "2022-06-24T09:00:00"], fill("", 11)))
            write(f, Float32.(image); name="IMAGE_MASK"); write(f, Float32.(cube[:, :, :, 1, 1]); name="CUBE_MASK")
        end
        o = SG.open_observation(fits); a = SG.read_observation_mask(o, "IMAGE_MASK"); @test size(a) == (5, 4, 3, 1) && all(iszero, a[2, 3, :, :]) && count(iszero, a) == 3
        @test all(isone, SG.read_observation_mask(o, "CUBE_MASK")); @test_throws "no mask extension" SG.read_observation_mask(o, "NONE")
        # an observation in a group, without a time axis, with attributes of the file and its own
        h5open(path, "w") do f
            attributes(f)["BUNIT"] = "I_CONT"; g = SG.HDF5.create_group(f, "ha"); g["wavelength_m"] = wave; g["intensity"] = reshape(collect(1.0:60), 5, 4, 3, 1)
            g["sigma"] = fill(0.1, 5, 4, 3, 1); g["keep"] = image; attributes(g)["DATE-OBS"] = "2022-06-24T09:00:00"
        end
        o = SG.open_observation(path; group="ha"); @test o.dims == (5, 4, 3, 1, 1) && o.unit == "I_CONT" && o.has_sigma && o.date !== nothing
        @test SG.read_observation(o; x=2:3, y=1:1)[:, 1, 2, 1] == [22.0, 23.0] && count(iszero, SG.read_observation_mask(o, "keep")) == 3
        # the same with the axes as FFNOInversion writes its outputs
        reversed(a) = permutedims(a, ndims(a):-1:1); julia = joinpath(dir, "julia.h5")
        h5open(julia, "w") do f; f["wavelength_m"] = wave; f["intensity"] = reversed(reshape(collect(1.0:60), 5, 4, 3, 1, 1)); f["keep"] = reversed(image); end
        q = SG.open_observation(julia; storage_order="julia"); @test q.dims == o.dims && SG.read_observation(q; x=2:4, y=2:3) == SG.read_observation(o; x=2:4, y=2:3)
        @test SG.read_observation_mask(q, "keep") == SG.read_observation_mask(o, "keep")
        @test_throws "no group" SG.open_observation(path; group="hb"); @test_throws "groups" SG.open_observation(fits; group="ha")
    end
end

@testset "the keys a user no longer writes" begin
    plain() = Dict{String,Any}("mode" => "forward", "inputs" => Dict{String,Any}(), "outputs" => Dict{String,Any}(), "atmosphere" => Dict{String,Any}(),
        "lines" => [Dict{String,Any}("name" => "ha")])
    for (change, replacement) in ((d -> d["regions"] = [], "[[lines]]"), (d -> d["datasets"] = [], "[[observations]]"), (d -> d["views"] = [], "[outputs] views"),
            (d -> d["inputs"]["observation_file"] = "o.h5", "[[observations]]"), (d -> d["observation"] = Dict("stokes" => ["I"]), "[physics] stokes"),
            (d -> d["observation"] = Dict("gaussian_psf" => Dict()), "psf"), (d -> d["observation"] = Dict("view" => "limb"), "[frame] reference"),
            (d -> d["observation"] = Dict("rotation" => "ffno"), "[[observations]]"), (d -> d["atmosphere"]["columns"] = "normal", "[frame] reference"),
            (d -> d["outputs"]["normal_view"] = true, "[outputs] views"))
        d = plain(); @test SG._refuse_removed_keys(d) === d; change(d)
        e = try SG._refuse_removed_keys(d); "" catch err; sprint(showerror, err) end
        @test occursin("was removed", e) && occursin(replacement, e)
    end
    # the entry points refuse them; the internal form keeps its own
    internal = joinpath(@__DIR__, "configs", "example_intensity_nonprd.toml")
    @test_throws "was removed" SG.load_config(internal); @test SG.load_expanded_config(internal) isa SG.RunConfig
    @test_throws "was removed" SG.map_to_box(internal, "unused.h5"; prior="unused.h5"); @test_throws "was removed" SG.plan_spherical_run(internal)
    # a run without observations: the lines' defaults, the Stokes set, and nothing to fit
    d = plain(); d["physics"] = Dict{String,Any}("stokes" => ["I", "V"]); SG._plain_run!(d)
    @test d["observation"]["stokes"] == ["I", "V"] && isempty(d["physics"]) && only(d["lines"])["sources"] == [Dict("mode" => "ffno")]
    @test_throws "there are none" SG._plain_run!(merge(plain(), Dict("mode" => "inversion"))); @test_throws "there are none" SG._plain_run!(merge(plain(), Dict("frame" => Dict())))
end

@testset "Cartesian and file-less observations: the runs they describe" begin
    context = SG.serial_context(options=SG.ParallelOptions(threads_per_rank=Threads.nthreads())); wave = [6562.65, 6562.7, 6562.75]
    mktempdir() do dir
        c = SG.hgs_to_hpc(_VIEW_OBSERVER, SG.box_point(_DOCUMENT_BOX, 0.0, 0.0, 0.0))[1:2] ./ SG.ARCSEC
        fits = _write_fits(joinpath(dir, "wcs.fits"), _detector_header(c, 8, 6), 8, 6)
        base = _inversion_document(dir, fits, ""; mode="forward"); line = base["lines"][1]
        image(doc, a) = (config = (haskey(doc, "observations") ? SG.load_config : SG.load_expanded_config)(_write_document(dir, "x.toml", doc)); r = _prepared_run(config, a, nothing, context);
            SG.forward!(r[2], r[1], r[3], context); (config, r[1], [copy(reshape(r[2].output.data[q], SG._dataset_shape(d)))
            for (d, q) in zip(r[1].observation.datasets, r[1].observation.ranges)]))
        psf = Dict("type" => "gaussian", "fwhm_arcsec" => 0.05); none = Dict("type" => "none")
        # spherical, without a file: the run its views and datasets describe
        _, _, I = image(base, _atmosphere_on(12, 10, 4.8e4, 4.8e4))
        doc = deepcopy(base); foreach(k -> delete!(doc, k), ("views", "datasets", "observation")); doc["outputs"]["views"] = ["normal"]; delete!(doc["outputs"], "normal_view"); delete!(doc["inputs"], "observation_file")
        doc["observations"] = [Dict{String,Any}("name" => "disk", "line" => "ha", "wavelength_angstrom" => wave, "nx" => 8, "ny" => 6,
            "pointing" => Dict{String,Any}("center_hpc_arcsec" => collect(c), "pixel_arcsec" => 0.03, "roll_deg" => 0.0, "observer_hgs" =>
            Dict("lon_deg" => 0.0, "lat_deg" => 0.0, "distance_au" => 1.0)), "spectral_response" => "none", "psf" => psf,
            "integration_subpixels" => 2, "include_periodic_fill" => true)]
        _, _, J = image(doc, _atmosphere_on(12, 10, 4.8e4, 4.8e4)); @test only(I) ≈ only(J) rtol = 1e-12
        inversion = deepcopy(doc); inversion["mode"] = "inversion"; file = _write_document(dir, "nofile.toml", inversion)
        @test_throws "only a forward run" SG.load_config(file)
        # Cartesian: two views given by mu and azimuth, against [[views]] and [[datasets]]
        flat(reference) = begin
            d = deepcopy(base); foreach(k -> delete!(d, k), ("views", "datasets", "observation", "spherical"))
            d["geometry"] = "cartesian"; d["frame"] = Dict("reference" => reference)
            entry(name, view) = Dict{String,Any}("name" => name, "line" => "ha", "wavelength_angstrom" => wave, "nx" => 6, "ny" => 5, "view" => view,
                "spectral_response" => "none", "psf" => Dict("type" => "gaussian", "fwhm_m" => 6e4))
            d["observations"] = [entry("slant", Dict("mu" => 0.8, "azimuth_deg" => 180.0, "pixel_m" => 5e4)),
                entry("side", Dict("mu" => 0.6, "azimuth_deg" => 30.0, "pixel_m" => 7e4, "roll_deg" => 10.0))]
            d["outputs"]["views"] = Any["normal", Dict("name" => "extra", "mu" => 0.7, "azimuth_deg" => 45.0)]; delete!(d["outputs"], "normal_view"); delete!(d["inputs"], "observation_file"); d
        end
        hand(main) = begin
            d = deepcopy(base); foreach(k -> delete!(d, k), ("spherical",)); d["observation"] = Dict{String,Any}("stokes" => ["I"])
            main && (d["observation"]["view"] = "slant")
            view(n, m, a) = Dict{String,Any}("name" => n, "mu" => m, "azimuth_deg" => a); d["views"] = [view("slant", 0.8, 180.0), view("side", 0.6, 30.0), view("extra", 0.7, 45.0)]
            # the detectors centred on the box: its centre in each camera's plane, less half the detector
            X, Y = 5.5 * 4.8e4, 4.5 * 4.8e4; roll = atand(0.5, 0.6 * cosd(30)) - 10; s = [0.6cosd(30) 0.6sind(30); -sind(30) cosd(30)] * [X, Y]
            u = [cosd(roll) -sind(roll); sind(roll) cosd(roll)] * s
            set(n, spatial) = Dict{String,Any}("name" => n, "view" => n, "lines" => ["ha"], "wavelength_angstrom" => wave, "spectral_response" => none,
                "spatial" => merge(Dict{String,Any}("nx" => 6, "ny" => 5, "psf" => "gaussian", "fwhm_m" => 6e4), spatial))
            d["datasets"] = [set("slant", Dict("pixel_m" => 5e4, "roll_deg" => 180.0, "origin_m" => [0.8X - 1.5e5, Y - 1.25e5])),
                set("side", Dict("pixel_m" => 7e4, "roll_deg" => roll, "origin_m" => u .- [2.1e5, 1.75e5]))]
            d["outputs"]["normal_view"] = true; d
        end
        for (reference, main) in (("sun", false), ("slant", true))
            columns = main ? ViewGeometry(0.8, 180.0, :inclined) : ViewGeometry(); a0 = _atmosphere_on(12, 10, 4.8e4, 4.8e4)
            grid = SG.Grid3D(a0.grid.vertical, a0.grid.x, a0.grid.y, columns)
            a = SG.Atmosphere3D(grid, a0.temperature, a0.vx, a0.vy, a0.vz, a0.vturb; rho=a0.rho, ne=a0.ne, z=a0.z, logtau500=a0.logtau500)
            config, model, I = image(flat(reference), a); handmade, _, J = image(hand(main), a)
            @test primary_view(config.multi_camera) == columns && Set(config.multi_camera.view_names) == Set(["normal", "slant", "side", "extra"])
            @test config.multi_camera.view_names == handmade.multi_camera.view_names
            @test all(isapprox.(I, J; rtol=1e-10)) && !(I[1] ≈ I[2]) && length(I) == 2
        end
        # without nx and ny a detector bounds the whole box
        whole = flat("sun"); foreach(e -> (delete!(e, "nx"); delete!(e, "ny")), whole["observations"])
        config, _, I = image(whole, _atmosphere_on(12, 10, 4.8e4, 4.8e4))
        @test all(d -> d["spatial"]["nx"] == 0 && !haskey(d["spatial"], "center_pixel"), config.multi_camera.datasets)
        # the box's image on each detector, 5.76 x 4.8 Mm seen at mu 0.8 on 50 km pixels and at mu 0.6 on 70 km pixels
        for (i, d) in zip(I, config.multi_camera.datasets)
            corners = [[x, y] for x in (0.0, 12 * 4.8e4), y in (0.0, 10 * 4.8e4)]; g = SG._camera_geometry(d["spatial"])
            A = SG._camera_matrix(config.multi_camera.views[findfirst(==(d["view"]), config.multi_camera.view_names)], g)
            p = reduce(hcat, (A * c for c in corners)) ./ d["spatial"]["pixel_m"]
            @test all(isfinite, i) && size(i)[3:4] == Tuple(ceil.(Int, vec(maximum(p; dims=2) .- minimum(p; dims=2)) .- 1e-10))
        end
        bad = flat("nobody"); file = _write_document(dir, "bad.toml", bad); @test_throws "is not an observation" SG.load_config(file)
        bad = flat("sun"); bad["geometry"] = "spherical"; delete!(bad, "frame"); file = _write_document(dir, "bad.toml", bad)
        @test_throws "flat view" SG.load_config(file)
        # from a file's pointing: the grid is planned from the detector, every pixel is seen, the data come back
        path = joinpath(dir, "camera.h5"); o = (0.0, 0.0, SG.ASTRONOMICAL_UNIT_M); header = _detector_header(_hpc_of(40.0, 2.0, SG.SolarObserver()), 9, 7; pixel=0.1, rotation=12.0, observer=o)
        mask = ones(9, 7); mask[3, 4] = 0; _observation_file(path, header, wave .* 1e-10, fill(0.7, 9, 7, 3, 1); unit="I_CONT"); h5open(f -> (f["keep"] = mask), path, "r+")
        d = flat("slant"); delete!(d, "frame"); delete!(d["outputs"], "views"); delete!(d, "grid")
        d["observations"] = [Dict{String,Any}("name" => "camera", "file" => "camera.h5", "line" => "ha", "noise" => 0.01, "mask" => "keep", "spectral_response" => "none", "psf" => psf)]
        prior = joinpath(dir, "prior.h5"); lt = collect(range(-6.0, 1.4; length=38))
        h5open(prior, "w") do f; f["logtau_500"] = lt; f["temperature"] = 4300 .+ 1700 .* exp10.(lt) .^ 0.25; for v in ("vx", "vy", "vz"); f[v] = zeros(38); end; end
        out = SG.map_to_box(_write_document(dir, "plan.toml", d), joinpath(dir, "flat.h5"); prior); d["inputs"]["initial_atmosphere_file"] = out
        inverted = _inversion_document(dir, "", ""); for k in ("inversion", "solver", "regularization"); d[k] = inverted[k]; end
        config = SG.load_config((d["mode"] = "inversion"; _write_document(dir, "run.toml", d))); ob = only(SG._read_camera_observations(config))
        @test all(ob.intensity .≈ 0.7) && findall(iszero, ob.mask[1, 1, :, :]) == [CartesianIndex(3, 4)] && all(==(0.01), ob.sigma)
        inputs = SG.read_inversion_inputs(config); g = inputs.atmosphere.grid; μ = primary_view(config.multi_camera).mu
        @test g.view == primary_view(config.multi_camera) && !is_vertical(g.view) && maximum((config.synthesis.dx_m, config.synthesis.dy_m)) ≈
            minimum((config.synthesis.dx_m, config.synthesis.dy_m)) / μ
        operator = SG._build_camera_operator(config, g, [ob]); @test all(SG._dataset_valid(only(operator.datasets)))
        flatimage = ones(length(config.synthesis.wavelength_m), 1, length(g.x), length(g.y))
        @test all(isapprox.(SG._dataset_forward(only(operator.datasets), flatimage) ./ only(operator.datasets).scale[3], 1; rtol=0.05))
    end
end
