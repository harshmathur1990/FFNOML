using Test, FFNOInversion, HDF5
import FFNOInversion as SG

# `[[observations]]` (src/ObservationConfig.jl): a run described by its data file is the run its views and datasets describe.
isdefined(Main, :_atmosphere_on) || include("spherical_planning.jl")
isdefined(Main, :_inversion_document) || include("spherical_inversion_fixtures.jl")

"""An observation file of `intensity` (x, y, wavelength, Stokes) with its pointing and observer."""
function _observation_file(path, wcs, wave, intensity; unit="erg s^-1 cm^-2 Hz^-1 sr^-1")
    h5open(path, "w") do f
        f["intensity"] = reshape(intensity, size(intensity)..., 1); f["wavelength_m"] = wave
        for (k, v) in wcs; attributes(f)[k] = v; end
        attributes(f)["BUNIT"] = unit
    end
    path
end

@testset "[[observations]]: the grid of a line, units, and what is refused" begin
    file(wave) = SG.ObservationFile("x", :hdf5, (4, 4, length(wave), 1, 1), 1, wave .* 1e-10, [:I], Dict{String,Any}(), nothing, nothing,
        nothing, nothing, nothing, "", false, nothing)
    grid(line) = line["start_angstrom"] .+ (0:line["count"]-1) .* line["step_angstrom"]
    # a third of the observed step, 4 points beyond the data without a response; every sample on the grid
    line = SG._line_grid!(Dict{String,Any}("name" => "a"), [file([6562.0, 6562.3, 6562.9])], [(Dict("type" => "none"), 0.0, Inf)])
    @test line["step_angstrom"] ≈ 0.1 && line["start_angstrom"] ≈ 6561.6 && line["count"] == 18
    # a response narrower than the observed step sets the step; samples stay on it
    o = file(collect(6561.0:0.2:6564.0)); r = SG._entry_response(Dict("name" => "o", "spectral_response" => Dict("type" => "sst_fpi")), o)
    line = SG._line_grid!(Dict{String,Any}("name" => "a"), [o], [r]); g = grid(line)
    @test line["step_angstrom"] ≈ 0.02 && line["step_angstrom"] <= r[3] / 3 && 6561 - first(g) >= r[2] && last(g) - 6564 >= r[2]
    @test all(minimum(abs.(g .- 1e10w)) < 1e-6 for w in o.wavelength_m)
    gaussian = (Dict("type" => "gaussian"), 0.15, 0.1); given = Dict{String,Any}("name" => "a", "start_angstrom" => 6560.9,
        "step_angstrom" => 0.1, "count" => 33)
    @test_throws "cuts off" SG._line_grid!(given, [o], [gaussian])
    @test_throws "the grid it was made for" SG._line_grid!(Dict{String,Any}("name" => "a"), [o], [(Dict("type" => "fpi"), nothing, nothing)])
    @test SG._si_per_unit("W m^-2 Hz^-1 sr^-1") == SG._si_per_unit("J s-1 m-2 Hz-1 sr-1") == 1 && SG._si_per_unit("I_CONT") === nothing
    @test SG._si_per_unit("erg s^-1 cm^-2 Hz^-1 sr^-1") == 1e-3 && SG._si_per_unit("DN/s") === nothing
end

"""The fixtures' 12 × 10 atmosphere repeated over a box (their temperature grows with the column's index)."""
function _tiled_atmosphere(box)
    a = _atmosphere_on(12, 10, box.dx_m, box.dy_m); i = mod1.(1:box.nx, 12); j = mod1.(1:box.ny, 10); t(f) = f[:, i, j]
    grid = SG.Grid3D(a.grid.vertical, collect(0.0:box.nx-1) .* box.dx_m, collect(0.0:box.ny-1) .* box.dy_m)
    SG.Atmosphere3D(grid, t(a.temperature), t(a.vx), t(a.vy), t(a.vz), t(a.vturb); rho=t(a.rho), ne=t(a.ne), z=t(a.z), logtau500=t(a.logtau500))
end

@testset "[[observations]]: the run they describe" begin
    context = SG.serial_context(options=SG.ParallelOptions(threads_per_rank=Threads.nthreads())); wave = [6562.6, 6562.75, 6562.9]
    mktempdir() do dir
        c = SG.hgs_to_hpc(_VIEW_OBSERVER, SG.box_point(_DOCUMENT_BOX, 0.0, 0.0, 0.0))[1:2] ./ SG.ARCSEC
        header = _detector_header(c .- (0.4, -0.3), 10, 9; pixel=0.1); path = joinpath(dir, "camera.h5")
        _observation_file(path, header, reverse(wave) .* 1e-10, fill(2e-5, 10, 9, 3, 1))           # wavelengths decreasing
        doc = _inversion_document(dir, "", ""; mode="forward")
        foreach(k -> delete!(doc, k), ("views", "datasets", "spherical", "observation", "grid"))
        doc["outputs"]["intensity_units"] = "cgs"; delete!(doc["outputs"], "normal_view")
        delete!(doc["inputs"], "observation_file")
        doc["lines"] = [Dict{String,Any}("name" => "ha")]
        entry = Dict{String,Any}("name" => "camera", "file" => "camera.h5", "line" => "ha", "crop" => Dict("x" => [2, 9], "y" => [3, 8]),
            "offset_arcsec" => [0.4, -0.3], "spectral_response" => Dict("type" => "gaussian", "fwhm_angstrom" => 0.1),
            "psf" => Dict("type" => "gaussian", "fwhm_arcsec" => 0.15), "integration_subpixels" => 2)
        doc["observations"] = [entry]
        prior = joinpath(dir, "prior.h5"); lt = collect(range(-6.0, 1.4; length=38))
        h5open(prior, "w") do f
            f["logtau_500"] = lt; f["temperature"] = 4300 .+ 1700 .* exp10.(lt) .^ 0.25
            for v in ("vx", "vy", "vz"); f[v] = zeros(38); end
        end
        # the box is planned from the file's pointing; the run takes it, and its spacing, from the atmosphere file
        doc["inputs"]["initial_atmosphere_file"] = SG.map_to_box(_write_document(dir, "box.toml", doc), joinpath(dir, "atmosphere.h5"); prior)
        box = SG.read_spherical_box(joinpath(dir, "atmosphere.h5"))
        config = SG.load_config(_write_document(dir, "run.toml", doc))
        @test config.synthesis.dx_m == box.dx_m && config.regions[1].normalization ≈ 2e-5
        # the same run written by hand
        hand = deepcopy(doc); delete!(hand, "observations"); hand["grid"] = Dict("dx_m" => box.dx_m, "dy_m" => box.dy_m)
        hand["observation"] = Dict("stokes" => ["I"]); hand["views"] = [Dict{String,Any}("name" => "camera", "geometry" => "spherical")]
        wcs = _detector_header(c, 10, 9; pixel=0.1); wcs["CRPIX1"] -= 1; wcs["CRPIX2"] -= 2
        fits = _write_fits(joinpath(dir, "crop.fits"), wcs, 8, 6)
        hand["lines"] = [Dict{String,Any}("name" => "ha", "start_angstrom" => 6562.6 - 9 * 0.03, "step_angstrom" => 0.03, "count" => 29,
            "normalization" => 2e-5, "sources" => [Dict("mode" => "ffno")])]
        hand["datasets"] = [Dict{String,Any}("name" => "camera", "view" => "camera", "lines" => ["ha"], "wavelength_angstrom" => wave,
            "spectral_response" => entry["spectral_response"], "spatial" => Dict{String,Any}("wcs_fits" => fits, "psf" => "gaussian",
            "fwhm_arcsec" => 0.15, "integration_subpixels" => 2))]
        atmosphere = _tiled_atmosphere(box)
        image(config) = (r = _prepared_run(config, atmosphere, nothing, context); SG.forward!(r[2], r[1], r[3], context);
            d = only(r[1].observation.datasets); (d, copy(reshape(r[2].output.data[only(r[1].observation.ranges)], SG._dataset_shape(d)))))
        d, I = image(config); _, J = image(SG.load_expanded_config(_write_document(dir, "hand.toml", hand)))
        @test size(I) == (3, 1, 8, 6) && !any(d.op.mask) && all(>(0), I) && isapprox(I, J; rtol=1e-6)      # the planned box holds every ray
        # what the instrument would record of it, read back: the same numbers, with the stated noise, no sample lost but the NaN
        full = fill(NaN, 10, 9, 3, 1); full[2:9, 3:8, :, 1] .= permutedims(I[end:-1:1, 1, :, :], (2, 3, 1)) .* 2e-5; full[4, 5, 1, 1] = NaN
        _observation_file(path, header, reverse(wave) .* 1e-10, full); doc["lines"][1]["normalization"] = 2e-5
        inverted = _inversion_document(dir, "", ""); for k in ("inversion", "solver", "regularization"); doc[k] = inverted[k]; end
        doc["mode"] = "inversion"; path_ = _write_document(dir, "nonoise.toml", doc)
        @test_throws "how noisy" SG.load_config(path_)
        entry["noise"] = 0.005; entry["noise_at"] = [Dict("angstrom" => [6562.7, 6562.8], "noise" => 0.002)]
        config = SG.load_config(_write_document(dir, "invert.toml", doc)); ob = only(SG._read_camera_observations(config))
        good = ob.mask .== 1; @test count(.!good) == 1 && !good[3, 1, 3, 3] && ob.intensity[good] ≈ I[good]
        @test ob.wavelength ≈ wave .* 1e-10 && ob.sigma[1, 1, 1, 1] == 0.005 && ob.sigma[2, 1, 1, 1] == 0.002
        _, ws, _, inputs = _prepared_run(config, atmosphere, [ob], context)
        @test size(inputs.observation.spectrum.data) == size(ws.output.data)
        for (key, value, message) in (("noise", -1.0, "positive"), ("psf", nothing, "give its psf"), ("spectral_response", nothing, "give its spectral_response"),
                ("pointing", Dict("roll_deg" => 0.0), "correct it with offset_arcsec"), ("line", "hb", "not in [[lines]]"),
                ("stokes", ["I", "V"], "its file has"), ("typo", 1, "unknown key"))
            bad = deepcopy(doc); e = bad["observations"][1]; value === nothing ? delete!(e, key) : (e[key] = value)
            file = _write_document(dir, "bad.toml", bad); @test_throws message SG.load_config(file)
        end
        # relative data need the line's continuum, and data in counts their own
        _observation_file(path, header, reverse(wave) .* 1e-10, full ./ 2e-5; unit="I_CONT")
        @test only(SG._read_camera_observations(SG.load_config(_write_document(dir, "relative.toml", doc)))).intensity[good] ≈ I[good]
        delete!(doc["lines"][1], "normalization"); relative = _write_document(dir, "relative2.toml", doc)
        @test_throws "give normalization" SG.load_config(relative)
        # two observations: the box holds both
        doc["lines"][1]["normalization"] = 2e-5
        _observation_file(joinpath(dir, "b.h5"), _detector_header(c .+ (1.0, 0.5), 8, 6; pixel=0.2, observer=(20.0, 0.0, 1e11)), wave .* 1e-10, ones(8, 6, 3, 1); unit="I_CONT")
        second = merge(deepcopy(entry), Dict("name" => "b", "file" => "b.h5")); delete!(second, "crop"); delete!(second, "offset_arcsec")
        doc["observations"] = [entry, second]
        doc["inputs"]["initial_atmosphere_file"] = SG.map_to_box(_write_document(dir, "both.toml", doc), joinpath(dir, "both.h5"); prior)
        both = SG.read_spherical_box(joinpath(dir, "both.h5")); config = SG.load_config(_write_document(dir, "both_run.toml", doc))
        obs = SG._read_camera_observations(config)
        model, = _prepared_run(config, _tiled_atmosphere(both), obs, context)
        @test length(model.observation.datasets) == 2 && !any(any(d.op.mask) for d in model.observation.datasets) && both.nx > box.nx
    end
end
