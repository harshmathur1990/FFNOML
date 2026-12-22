# Fixtures of the spherical inversion tests (spherical_inversion.jl, mpi_spherical_inversion_worker.jl): an analytic
# equilibrium with its tangent and adjoint, and a spherical inversion problem built from TOML as run_inversion! builds
# it, on any number of ranks.
using LinearAlgebra
import FFNOInversion as SG
isdefined(Main, :_spherical_document) || include(joinpath(@__DIR__, "spherical_view_fixtures.jl"))
isdefined(Main, :_ZeemanViewLine) || include(joinpath(@__DIR__, "zeeman_view_line.jl"))

SG.supports_analytic_derivatives(::_GrayViewOpacity) = true
SG.supports_analytic_derivatives(::SmoothMeshTestPopulations) = true

"""
An analytic equilibrium with its tangent and adjoint, of a log τ500 atmosphere: from T alone, at each point,
ρ = 3e-4 τ^0.45 (5000/T)^½, nₑ = 10¹⁹ τ^0.6 (T/5000)², P = ρ R T/1.3 and z = −1.2 × 10⁵ ln τ + 30 (T − 5000) m, so that
the heights move with the state and the mesh atmosphere follows them.
"""
struct _SphericalTestEquilibrium <: SG.AbstractEquilibriumBackend end
SG.supports_equilibrium_adjoint(::_SphericalTestEquilibrium) = true
SG.supports_equilibrium_tangent(::_SphericalTestEquilibrium) = true
_test_tau(a) = exp10.(reshape(SG.native_depth(a.grid), :, 1, 1))
function SG.reconstruct_equilibrium!(::_SphericalTestEquilibrium, distributed, context)
    a = distributed.local_atmosphere; τ = _test_tau(a); T = a.temperature
    a.rho = 3e-4 .* τ .^ 0.45 .* sqrt.(5000 ./ T); a.ne = 1e19 .* τ .^ 0.6 .* (T ./ 5000) .^ 2
    a.pgas = a.rho .* 8314.46 .* T ./ 1.3; a.z = -1.2e5 .* log.(τ) .+ 30 .* (T .- 5000)
    a.logtau500 = repeat(log10.(τ), 1, size(T, 2), size(T, 3))
    SG.EquilibriumOutcome(true, :converged, :column_hse, :spherical_test, 0, 0.0, String[], nothing)
end
function SG.equilibrium_jvp!(d, ::_SphericalTestEquilibrium, distributed, context)
    a = distributed.local_atmosphere; r = d.temperature ./ a.temperature
    d.rho .= -0.5 .* a.rho .* r; d.ne .= 2 .* a.ne .* r; d.pgas .= 0.5 .* a.pgas .* r; d.z .= 30 .* d.temperature
    fill!(d.chi500, 0); d
end
function SG.equilibrium_vjp!(bar, ::_SphericalTestEquilibrium, distributed, context)
    a = distributed.local_atmosphere; T = a.temperature
    bar.temperature .+= (-0.5 .* a.rho .* bar.rho .+ 2 .* a.ne .* bar.ne .+ 0.5 .* a.pgas .* bar.pgas) ./ T .+ 30 .* bar.z
    :exact
end

"""
The run's TOML document: `_spherical_document`'s spherical view, with the normal and inclined views and a Cartesian
dataset on the inclined view when `mixed` (that one alone when `cartesian_only`), measured at `measured` from the line's grid `line` (start and step in Å,
count); the mesh inside the columns (their tops are near 1.64 Mm), so that no corona
extension is built, which the smooth test populations (exponential in T) would make opaque. In inversion mode the
datasets read `file`, with temperature and vlos controls (vz at μ = 1) and LM.
"""
function _inversion_document(dir, fits, file; mixed=false, cartesian_only=false, horizontal=0.0, mode="inversion",
                             iterations=1, controls=(6, 5), measured=[6562.65, 6562.7, 6562.75], line=(6562.6, 0.05, 5))
    doc = _spherical_document(dir, fits); doc["mode"] = mode; doc["datasets"][1]["wavelength_angstrom"] = measured
    merge!(doc["lines"][1], Dict("start_angstrom" => line[1], "step_angstrom" => line[2], "count" => line[3]))
    merge!(doc["population"]["mesh"], Dict("top_m" => 1.5e6, "uniform_top_m" => 1.2e6))
    if mixed || cartesian_only
        push!(doc["datasets"], Dict{String,Any}("name" => "slant", "view" => "incl", "lines" => ["ha"],
            "spectral_response" => Dict("type" => "none"), "spatial" => Dict("pixel_m" => 4.8e4),
            "wavelength_angstrom" => measured))
        # Cartesian only: the inclined dataset alone, no spherical view
        cartesian_only && (doc["datasets"] = doc["datasets"][2:2]; doc["views"] = doc["views"][1:1]; delete!(doc, "spherical"))
    else
        doc["views"] = doc["views"][2:2]
    end
    mode == "inversion" || return doc
    for d in doc["datasets"]
        n = d["name"]
        merge!(d, Dict("file" => file, "storage_order" => "julia", "intensity_dataset" => "$n/intensity",
            "sigma_dataset" => "$n/sigma", "wavelength_dataset" => "$n/wavelength_m")); delete!(d, "wavelength_angstrom")
    end
    control(variable, lower, upper) = Dict{String,Any}("variable" => variable, "log_tau_nodes" => [-5.0, -2.5, 0.0],
        "control_nx" => controls[1], "control_ny" => controls[2], "lower" => lower, "upper" => upper, "scale" => 1000.0)
    doc["inversion"] = Dict{String,Any}("controls" => [control("temperature", 3000.0, 9000.0), control("vlos", -1e4, 1e4)])
    doc["regularization"] = Dict{String,Any}("horizontal_order" => 1,
        "vertical" => Dict("types" => [1, 1, 0, 0, 0, 0, 0], "regularize" => 1e-3, "weights" => ones(7)),
        "horizontal" => Dict("temperature" => horizontal, "vlos" => horizontal),
        "scales" => Dict("temperature" => 1000.0, "vlos" => 1000.0, "vturb" => 1000.0, "B" => 0.1, "inc" => 1.0,
            "azi" => 1.0, "pgas_boundary" => 0.1))
    doc["solver"] = Dict{String,Any}("method" => "lm", "max_iterations" => iterations,
        "checkpoint_path" => joinpath(dir, "lm.checkpoint"))
    doc
end

"""The model of the test runs: the analytic equilibrium, the smooth mesh populations on the fixed mesh (through the root
model, as the FFNO runs; level populations near 10¹⁶ and 10¹⁴ m⁻³ through log10 nₑ/20 ≈ 0.95, so that the line is
seen) and a gray continuum with an FFNO line."""
function _spherical_test_model(config, context)
    eos = SG.WittBifrostEOS.load_table(MESH_EOS_TABLE); κ = 1 / (3e-4 * 1.2e5)
    mesh = SG.MeshPopulationModel(SmoothMeshTestPopulations([0.8 0.1 -0.2 0.3 40.0 0.9; -0.5 0.2 0.1 -0.4 36.0 1.3],
        [0.4, -0.6]), config.population_mesh, eos, 274.0; log=false)
    features = SG.isroot(context) ? mesh : SG.MeshPopulationModel(SG.MeshFeaturesOnly(), config.population_mesh, eos, 274.0;
        log=false)
    line = SG.FFNOTransition(:H, 656.28e-9, 1, 2, 0.64, 1.67e-27, 0.0)
    # with several Stokes parameters, a Zeeman line in the FFNO line's place: these populations make that one so opaque (τ of
    # 10¹⁰ in a step) that rounding in the Stokes solver, not its derivatives, would set the transpose test
    synthesizer = length(config.stokes.components) == 1 ?
        SG.MixedIntensitySynthesizer([SG.OpacityContributor(_GrayViewOpacity(κ)), SG.OpacityContributor(line)]) :
        SG.MixedIntensitySynthesizer([SG.OpacityContributor(_GrayViewOpacity(κ)), SG.OpacityContributor(SG.ZeemanLine(_ZeemanViewLine(656.28e-9, 6e-12, 3e3), _VIEW_PATTERN))], SG.DELOLinearSolver())
    λ = config.synthesis.wavelength_m
    SG.HybridForwardModel(SG.RootDistributedPopulationModel(SG.isroot(context) ? mesh : nothing, 2, features), SG.NonPRD(),
        [SG.RegionSynthesisSetup(λ, λ, synthesizer)], SG.IdentityObservation(), _SphericalTestEquilibrium(),
        SG.CapabilityManifest(stokes=config.stokes.components))
end

"""The run of `config` on `atmosphere` as `run_inversion!` builds it: (model, workspace, distributed, inputs)."""
function _prepared_run(config, atmosphere, observations, context)
    root = SG.isroot(context)
    dist = SG.distribute_atmosphere(Float64, root ? atmosphere : nothing, context)
    ws = SG.HybridForwardWorkspace(Float64, dist, config.synthesis.wavelength_m, config.stokes, 2)
    model, ws, inputs = SG._prepare_multi_camera(config, _spherical_test_model(config, context), ws, dist,
        root ? SG.InversionInputBundle(atmosphere, observations) : nothing, context)
    model, ws, dist, inputs
end

"""
A spherical inversion problem, built from TOML as `run_inversion!` builds it (collective; the files are written by the
root into `dir`, which every rank sees). The observations are the
datasets' images of `truth` when given (σ = 1% of them), otherwise 1% brighter than the start. Returns (problem,
layout, context, config). `edit!(document)` changes the TOML documents before they are written; the atmosphere's
vectors are then in the frame of `[spherical] reference` where it names one.
"""
function _spherical_inversion_problem(dir; mixed=false, cartesian_only=false, horizontal=0.0, atmosphere=mesh_test_atmosphere(nx=12, ny=10),
                                      truth=nothing, hold=false, iterations=1, pixel=0.03, detector=(8, 6), controls=(6, 5),
                                      measured=[6562.65, 6562.7, 6562.75], line=(6562.6, 0.05, 5), edit! = identity,
                                      context=SG.serial_context(options=SG.ParallelOptions(threads_per_rank=Threads.nthreads())))
    root = SG.isroot(context)
    c = SG.hgs_to_hpc(_VIEW_OBSERVER, SG.box_point(_DOCUMENT_BOX, 0.0, 0.0, 0.0))[1:2] ./ SG.ARCSEC
    fits = joinpath(dir, "wcs.fits"); root && _write_fits(fits, _detector_header(c, detector...; pixel), detector...)
    file = joinpath(dir, "observed.h5"); λ = measured .* 1e-10
    with_vturb(a) = (b = deepcopy(a); b.vturb .= 1.5e3; b)
    # the datasets' images: of the truth, or of the start (the shapes)
    # the documents (and the box atmosphere they write) are made by the root alone
    document(make, name) = (path = joinpath(dir, name); root && _write_document(dir, name, (d = make(); edit!(d); d)); SG.barrier(context); path)
    forward = SG.load_expanded_config(document(() -> _inversion_document(dir, fits, file; mixed, cartesian_only, mode="forward", measured, line),
        "forward.toml"))
    framed(a, config) = (g = a.grid; a.grid = SG.Grid3D(g.vertical, g.x, g.y, g.view,
        SG._reference_frame(config, length(g.x), length(g.y))); a)
    m0, ws0, dist0, _ = _prepared_run(forward, framed(with_vturb(something(truth, atmosphere)), forward), nothing, context)
    SG.forward!(ws0, m0, dist0, context)
    images = SG.gather_spectrum(ws0.output, dist0, context)
    root && SG.HDF5.h5open(file, "w") do f
        for (d, r) in zip(m0.observation.datasets, m0.observation.ranges)
            image = reshape(images.data[r], SG._dataset_shape(d))
            f["$(d.name)/intensity"] = SG._with_time_slyx(image)
            f["$(d.name)/sigma"] = SG._with_time_slyx(0.01 .* abs.(image[:, 1:1, :, :]) .* ones(size(image)) .+ 1e-30)    # of Stokes I
            f["$(d.name)/wavelength_m"] = λ
        end
    end
    config = SG.load_expanded_config(document(() -> _inversion_document(dir, fits, file; mixed, cartesian_only, horizontal, iterations,
        controls, measured, line), "inversion.toml"))
    a = framed(with_vturb(atmosphere), config)
    model, ws, dist, inputs = _prepared_run(config, a, root ? SG._read_camera_observations(config) : nothing, context)
    obs = SG.distribute_observation(Float64, root ? inputs.observation : nothing, model.observation.packed_shape,
        ws.output.wavelength_m, config.stokes, context)
    SG.forward!(ws, model, dist, context)               # the equilibrium fields the problem keeps as its trial reference
    truth === nothing && (obs.spectrum.data .= 1.01 .* ws.output.data)
    layout = SG.mpi_broadcast(root ? (l = SG.build_control_layout(a, config.controls);
        hold ? SG.hold_uncovered_controls(l, model, context) : l) : nothing, context)
    problem = SG.DistributedInversionProblem(model, ws, dist, obs, config.regularization, config.synthesis.dx_m,
        config.synthesis.dy_m, context)
    (; problem, layout, context, config)
end

"""The data residuals of the problem at scaled controls `x`."""
function _data_residual(f, x)
    SG.evaluate_objective!(f.problem, f.layout, SG._physical_from_scaled(f.layout, x), f.context)
    obs = f.problem.observation
    vec(obs.inversion_weights .* (f.problem.workspace.output.data .- obs.spectrum.data) ./ obs.sigma ./
        sqrt(f.problem.active_residual_count))
end

"""RMS over the columns of `columns` of the field `f` against `g` (both (nz, nx, ny)), at every level."""
_column_rms(f, g, columns) = count(columns) == 0 ? NaN :
    sqrt(sum(abs2, (f .- g)[:, columns]) / (size(f, 1) * count(columns)))

"""The fixtures' atmosphere with a field, and the spherical document with Stokes parameters, observer-frame controls and
regularization in the frame of its view; the detector is rolled."""
function _framed_atmosphere()
    a = mesh_test_atmosphere(nx=12, ny=10); g(f) = [f(k, i, j) for k in axes(a.temperature, 1), i in 1:12, j in 1:10]
    a.magnetic_field === nothing || return a
    SG.Atmosphere3D(a.grid, a.temperature, a.vx, a.vy, a.vz, a.vturb; rho=a.rho, ne=a.ne, z=a.z, logtau500=a.logtau500,
        magnetic_field=SG.MagneticField3D(g((k, i, j) -> 0.05 + 0.01sin(i / 3)), g((k, i, j) -> -0.03 + 0.01cos(j / 2)), g((k, i, j) -> 0.08 + 5e-4k)))
end
function _framed_document!(doc)
    doc["observation"]["stokes"] = ["I", "Q", "U", "V"]; doc["spherical"] = Dict{String,Any}(doc["spherical"]..., "reference" => "sun")
    doc["atmosphere"]["datasets"]["Bx"] = "Bx"; doc["atmosphere"]["datasets"]["By"] = "By"; doc["atmosphere"]["datasets"]["Bz"] = "Bz"
    haskey(doc, "inversion") || return doc
    control(v, lo, hi, s) = Dict{String,Any}("variable" => v, "log_tau_nodes" => [-4.5, -2.5, -0.5], "control_nx" => 4, "control_ny" => 3,
        "lower" => lo, "upper" => hi, "scale" => s)
    doc["inversion"]["controls"] = [control("temperature", 3000.0, 9000.0, 1000.0), control("vlos", -1e4, 1e4, 1000.0),
        control("Blos", -1.0, 1.0, 0.1), control("Bhor", 0.0, 1.0, 0.1), control("azi", -10.0, 10.0, 1.0)]
    doc["regularization"]["vertical"] = Dict("types" => [1, 1, 0, 1, 1, 1, 0], "regularize" => 1e-3, "weights" => ones(7))
    doc["regularization"]["horizontal"] = Dict("temperature" => 1e4, "vlos" => 1e4, "Blos" => 1e4, "Bhor" => 1e4, "azi" => 1e4)
    doc
end
