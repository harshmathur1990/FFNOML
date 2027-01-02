"""Initial-atmosphere input. `vertical_coordinate` is the native axis (`:z_m`
or `:log10tau500`) and `vertical_dataset` the dataset holding it. `x_dataset`
and `y_dataset` name explicit horizontal axes in metres (required for native
z, optional for log tau, where `[grid] dx_m/dy_m` otherwise define x and y)."""
struct AtmosphereInputConfig{T<:AbstractFloat}
    file::String
    storage_order::Symbol
    vertical_coordinate::Symbol
    vertical_dataset::String
    x_dataset::Union{Nothing,String}
    y_dataset::Union{Nothing,String}
    temperature_dataset::String
    vx_dataset::String
    vy_dataset::String
    vz_dataset::String
    magnetic_datasets::Union{Nothing,NTuple{3,String}}
    vturb_dataset::Union{Nothing,String}
    ne_dataset::Union{Nothing,String}      # the truth, in a forward run; the atmosphere is then given, no HSEMHS (GivenAtmosphereBackend), as for the next three
    hydrogen_populations_dataset::Union{Nothing,String}
    rho_dataset::Union{Nothing,String}
    pgas_dataset::Union{Nothing,String}
    model_format::Symbol                   # :hdf5; :iris, FITS cubes in the directory `file` (IrisAtmosphere.jl); or :multi3d, mesh and atm3d in the directory `file` (Multi3dAtmosphere.jl); the last two forward only
    temperature_floor_k::T                 # :iris, :multi3d: colder cells are raised to this; 0 keeps the file's temperatures
    column_z_dataset::Union{Nothing,String}
    # the velocity and the field in the observer's frame (ObserverFrame.jl): vz_dataset is vlos, vx_dataset and
    # vy_dataset vx_sky and vy_sky ("" for zero); magnetic_datasets are Blos, Bhor, azi
    observer_velocity::Bool
    observer_field::Bool
    delta_logrho_dataset::Union{Nothing,String}   # [density] correction = "delta_logrho": the start's q (zero when absent)
end
AtmosphereInputConfig{T}(args::Vararg{Any,18}) where {T<:AbstractFloat} = AtmosphereInputConfig{T}(args...,nothing)
AtmosphereInputConfig{T}(args::Vararg{Any,19}) where {T<:AbstractFloat} = AtmosphereInputConfig{T}(args...,false,false)
AtmosphereInputConfig{T}(args::Vararg{Any,21}) where {T<:AbstractFloat} = AtmosphereInputConfig{T}(args...,nothing)

"""The velocity and field datasets of `[atmosphere.datasets]`: the local vx, vy, vz and Bx, By, Bz, or the observer's
vlos (with vx_sky, vy_sky, zero when absent) and Blos, Bhor, azi [radians from the image's +x axis]. Returns the three
velocity names, the field names or `nothing`, and whether each set is in the observer's frame."""
function _vector_datasets(datasets)
    observer_v=haskey(datasets,"vlos"); local_v=any(k->haskey(datasets,k),("vx","vy","vz"))
    observer_v && local_v && throw(ArgumentError("give the velocity as vx, vy, vz or as vlos (vx_sky, vy_sky), not both"))
    !observer_v && any(k->haskey(datasets,k),("vx_sky","vy_sky")) && throw(ArgumentError("vx_sky and vy_sky need vlos"))
    velocity=observer_v ? (String(get(datasets,"vx_sky","")),String(get(datasets,"vy_sky","")),String(datasets["vlos"])) :
        (String(_required(datasets,"vx")),String(_required(datasets,"vy")),String(_required(datasets,"vz")))
    observer_b=any(k->haskey(datasets,k),("Blos","Bhor","azi")); local_b=any(k->haskey(datasets,k),("Bx","By","Bz"))
    observer_b && local_b && throw(ArgumentError("give the field as Bx, By, Bz or as Blos, Bhor, azi, not both"))
    field=if observer_b
        all(k->haskey(datasets,k),("Blos","Bhor","azi")) || throw(ArgumentError("provide all Blos, Bhor and azi datasets or none"))
        (String(datasets["Blos"]),String(datasets["Bhor"]),String(datasets["azi"]))
    elseif local_b
        all(k->haskey(datasets,k),("Bx","By","Bz")) || throw(ArgumentError("provide all Bx, By and Bz datasets or none"))
        (String(datasets["Bx"]),String(datasets["By"]),String(datasets["Bz"]))
    else
        nothing
    end
    velocity,field,observer_v,observer_b
end

struct ObservedDataConfig
    file::String
    intensity_dataset::String
    sigma_dataset::String
end

"""Datasets containing full-grid weights. Zero values exclude points from chi-square."""
struct WeightInputConfig
    wavelength_dataset::String
    spatial_dataset::String
end

"""The two scientific products written by one inversion run. `intensity_units` (:si or :cgs) is the per-frequency unit of the written spectra, before each region's
`normalization` divides them (see `output_intensity_scale`)."""
struct OutputConfig
    synthesis_file::String
    atmosphere_file::String
    intensity_units::Symbol
    wavelength_frame::Symbol   # :air or :vacuum, the frame of the written wavelength_m; the synthesis itself is always on the vacuum grid
end
OutputConfig(synthesis_file,atmosphere_file)=OutputConfig(synthesis_file,atmosphere_file,:si,:air)

struct SynthesisGridConfig{T<:AbstractFloat}
    wavelength_m::Vector{T}
    dx_m::T
    dy_m::T
end

"""One opacity source in a region. `:ffno`: the atoms' lines on the region's grid (`ffno_region_lines`); `:kurucz_lte` names a cached line list."""
struct SpectralSourceConfig
    mode::Symbol
    linelist_file::Union{Nothing,String}
end

"""One simultaneously inverted spectral window and its instrumental profile."""
struct SpectralRegionConfig{T<:AbstractFloat}
    start_m::T
    step_m::T
    count::Int
    normalization::T
    psf_type::Symbol
    psf_file::Union{Nothing,String}
    sources::Vector{SpectralSourceConfig}
end

"""Configuration for one optimized coarse atmospheric control map. `nodes` are
vertical positions on the native coordinate `kind` (metres or dex)."""
struct ControlMapConfig{T<:AbstractFloat}
    variable::Symbol
    nodes::Vector{T}
    kind::Symbol
    control_nx::Int
    control_ny::Int
    lower::T
    upper::T
    scale::T
    model::Symbol             # [inversion] node_model: :value (STiC's depth_model = 0) or :correction (SIR/NICOLE)
    interpolation::Symbol     # [inversion] node_interpolation: :hermite (STiC's depth_interpolation = 2) or :linear
    fixed_nodes::Vector{T}    # nodes held at their start (`fixed_nodes`, in the nodes' unit): no step moves them
end
ControlMapConfig(variable::Symbol,nodes::Vector{T},kind::Symbol,control_nx::Int,control_ny::Int,lower::T,upper::T,scale::T,
    model::Symbol,interpolation::Symbol) where {T<:AbstractFloat}=
    ControlMapConfig(variable,nodes,kind,control_nx,control_ny,lower,upper,scale,model,interpolation,T[])

"""Positional form without the node model: corrections, linear in depth (the code's behaviour before STiC's model)."""
ControlMapConfig(variable::Symbol,nodes::Vector{T},kind::Symbol,control_nx::Int,control_ny::Int,lower::T,upper::T,scale::T) where {T<:AbstractFloat} =
    ControlMapConfig(variable,nodes,kind,control_nx,control_ny,lower,upper,scale,:correction,:linear)

"""Legacy positional form: nodes on log10tau500."""
ControlMapConfig(variable::Symbol,nodes::Vector{T},control_nx::Int,control_ny::Int,lower::T,upper::T,scale::T) where {T<:AbstractFloat} =
    ControlMapConfig(variable,nodes,:log10tau500,control_nx,control_ny,lower,upper,scale)

function wavelengths(region::SpectralRegionConfig{T}) where T
    region.start_m .+ T.(0:region.count-1) .* region.step_m
end

struct RunConfig{T<:AbstractFloat}
    atmosphere::AtmosphereInputConfig{T}
    mode::Symbol
    observed::Union{Nothing,ObservedDataConfig}
    weights::Union{Nothing,WeightInputConfig}
    outputs::OutputConfig
    synthesis::SynthesisGridConfig{T}
    regions::Vector{SpectralRegionConfig{T}}
    observation_model::GaussianPSFObservation{T}
    stokes::StokesSet
    formal_solver::AbstractFormalSolver                        # `[physics] formal_solver` (`_formal_solver`)
    redistribution::Symbol
    regularization::RegularizationSpec{T}
    parallel::ParallelOptions
    controls::Vector{ControlMapConfig{T}}
    solver::Union{PrototypeSolverOptions,LBFGSSolverOptions,LMSolverOptions}
    time_index::Int
    equilibrium::EquilibriumConfig
    population_mesh::Union{Nothing,PopulationMeshConfig{T}}
    vz_positive::Symbol
    continuum_populations::Symbol
    line_center::Symbol
    ffno_population_limit::Float64
    ffno_no_inversion::Bool
    given_populations::Union{Nothing,GivenPopulationsConfig}   # `[population.given]`, forward only (GivenPopulations.jl)
    multi_camera::Union{Nothing,MultiCameraConfig}
    initial_controls_checkpoint::Union{Nothing,String}         # `[inputs]`: LM start controls from another run's checkpoint
    observation_geometry::Union{Nothing,ObservationGeometry}   # `[observation]` pixels and rotation (`_main_view_geometry`)
    models::ModelConfig                                        # `[ffno.<species>]` networks and `[synthesis_eos]` (ModelConfig.jl)
end

"""
`[atmosphere] vz_positive`: what a positive `vz` means in the input files. `"up"` (default) is the code's own sign, as in
the Bifrost/MULTI3D files the FFNO was trained on; `"down"` negates `vz` on input and on output, and mirrors `vz` control
bounds. Only that sign changes: z is positive upward and tau increases downward in every run, and `vx`, `vy`, B, the
grid, the `[view]` azimuth, observations and `vlos` (n·v, positive toward the observer) are untouched.
"""
function _vz_positive(atmos)
    haskey(atmos,"frame") && throw(ArgumentError(
        "atmosphere.frame has been removed: z is always positive upward; use atmosphere.vz_positive = \"up\" or \"down\""))
    value=Symbol(lowercase(String(get(atmos,"vz_positive","up"))))
    value in (:up,:down) || throw(ArgumentError("atmosphere.vz_positive must be \"up\" or \"down\", got \"$value\""))
    value
end

"""`[physics] continuum_populations`: only `"eos"`, the default. The continuum is Muspel's with hydrogen from the EOS (or a given
atmosphere's own); FFNO populations never enter it, so `"ffno"` is refused."""
function _continuum_populations(physics)
    value=Symbol(lowercase(String(get(physics,"continuum_populations","eos"))))
    value===:eos || throw(ArgumentError("physics.continuum_populations must be \"eos\", got \"$value\": FFNO populations never enter the continuum"))
    value
end

"""`[physics] ffno_population_limit`: the largest total of a species' FFNO levels, as a multiple of what ρ holds at the mass per H and abundance of the
EOS and atom. Above it all the levels are scaled down, for synthesis only. It applies at every temperature. MULTI3D reaches 1.086 in 23 of 25 H outputs. 0 turns it off."""
function _ffno_population_limit(physics)
    value=Float64(get(physics,"ffno_population_limit",1.09))
    isfinite(value) && value>=0 || throw(ArgumentError("physics.ffno_population_limit must be finite and not negative"))
    value
end

"""`[physics] line_center`: where the profile of an FFNO line is centred. `"air"` (default): the line's laboratory wavelength,
in air above 200 nm (`FFNO_REFERENCE_NM`, `build_synthesis_setup`); `"reference"`, its former name, means the same. `"atom"`: the
atom file's own, from its level energies, as RH with unmodified atoms. Kurucz lines keep their list's."""
function _line_center(physics)
    value=Symbol(lowercase(String(get(physics,"line_center","air"))))
    value===:reference && return :air
    value in (:air,:atom) || throw(ArgumentError("physics.line_center must be \"air\" or \"atom\", got \"$value\""))
    value
end

"""Controls with `vz` bounds in the code's sign (`vz_positive = "down"` mirrors them); everything else is unchanged."""
function _controls_in_code_sign(controls,vz_positive)
    vz_positive===:up && return controls
    map(controls) do c
        c.variable===:vz || return c
        ControlMapConfig(c.variable,c.nodes,c.kind,c.control_nx,c.control_ny,-c.upper,-c.lower,c.scale,c.model,c.interpolation,c.fixed_nodes)
    end
end

"""One `[[views]]` entry: mu, azimuth_deg, geometry."""
function _view(raw)
    unknown=setdiff(collect(keys(raw)),["mu","azimuth_deg","geometry"])
    isempty(unknown) || throw(ArgumentError("unknown key(s) in [[views]]: $(join(sort(unknown),", "))"))
    ViewGeometry(Float64(get(raw,"mu",1.0)),Float64(get(raw,"azimuth_deg",0.0)),
        Symbol(lowercase(String(get(raw,"geometry","plane_parallel")))))
end


function _regions(cfg)
    raw_regions = _required(cfg,"regions")
    isempty(raw_regions) && throw(ArgumentError("at least one [[regions]] entry is required"))
    regions = SpectralRegionConfig{Float64}[]
    for (i,raw) in enumerate(raw_regions)
        start = Float64(_required(raw,"start_angstrom")) * 1e-10
        step = Float64(_required(raw,"step_angstrom")) * 1e-10
        count = Int(_required(raw,"count"))
        normalization = Float64(_required(raw,"normalization"))
        psf_type = Symbol(lowercase(String(_required(raw,"psf_type"))))
        psf_file_raw = get(raw,"psf_file",nothing)
        psf_file = psf_file_raw === nothing ? nothing : String(psf_file_raw)
        sources = SpectralSourceConfig[]
        for (j,source) in enumerate(get(raw,"sources",Any[]))
            mode = Symbol(lowercase(String(_required(source,"mode"))))
            mode in (:ffno,:kurucz_lte) || throw(ArgumentError("regions[$i].sources[$j].mode must be ffno or kurucz_lte"))
            (haskey(source,"species") || haskey(source,"line")) &&
                @warn "regions.sources: species and line are ignored; FFNO lines follow from the region's wavelengths and the atom files" maxlog=1
            list = haskey(source,"linelist_file") ? String(source["linelist_file"]) : nothing
            mode == :kurucz_lte && (list === nothing || isempty(list)) && throw(ArgumentError("Kurucz LTE source requires linelist_file"))
            push!(sources,SpectralSourceConfig(mode,list))
        end
        start > 0 || throw(ArgumentError("regions[$i].start_angstrom must be positive"))
        step > 0 || throw(ArgumentError("regions[$i].step_angstrom must be positive"))
        count > 0 || throw(ArgumentError("regions[$i].count must be positive"))
        normalization > 0 || throw(ArgumentError("regions[$i].normalization must be positive"))
        psf_type in (:none,:fpi,:file) || throw(ArgumentError("regions[$i].psf_type must be none, fpi, or file"))
        psf_type == :none && psf_file !== nothing && throw(ArgumentError("regions[$i] cannot specify psf_file with psf_type=none"))
        psf_type != :none && (psf_file === nothing || isempty(psf_file)) &&
            throw(ArgumentError("regions[$i].psf_file is required for psf_type=$psf_type"))
        push!(regions,SpectralRegionConfig(start,step,count,normalization,psf_type,psf_file,sources))
    end
    # a wavelength has one unit: overlapping regions give the same normalization (stated in each)
    for i in eachindex(regions),j in i+1:length(regions)
        a,b=regions[i],regions[j]
        last_a=a.start_m+(a.count-1)*a.step_m; last_b=b.start_m+(b.count-1)*b.step_m
        a.start_m<=last_b && b.start_m<=last_a && a.normalization!=b.normalization && throw(ArgumentError(
            "regions[$i] and regions[$j] overlap but have normalizations $(a.normalization) and $(b.normalization)"))
    end
    regions
end

function _required(section,key)
    haskey(section,key) || throw(ArgumentError("missing required configuration key '$key'"))
    section[key]
end

# [regularization.vertical] defaults, for keys the TOML does not give: full regularization at the strength of the FALC
# H-alpha + Ca II 8542 tests (30 Nov 2026). Slots (Temp, Vlos, vturb, B, inc, azi, pgas_boundary): second derivative of T,
# first derivative of vlos, vturb towards zero, pgas_boundary first derivative; B/inc/azi weighted 0.1. On a z grid the
# derivatives are per length_scale_m, 100 km by default (the native-z example's value), so that a z-grid TOML without
# [regularization] still loads.
const DEFAULT_REGULARIZATION_TYPES = [4,1,3,0,0,0,1]
const DEFAULT_REGULARIZE = 0.1
const DEFAULT_REGULARIZATION_WEIGHTS = [1.0,1.0,1.0,0.1,0.1,0.1,1.0]
const DEFAULT_LENGTH_SCALE_M = 1.0e5

function _regularization(section)
    vertical_raw = get(section,"vertical",Dict{String,Any}())
    length_scale_m = Float64(get(vertical_raw,"length_scale_m",DEFAULT_LENGTH_SCALE_M))
    vertical = VerticalRegularizationSpec(Int.(get(vertical_raw,"types",DEFAULT_REGULARIZATION_TYPES)),
        Float64(get(vertical_raw,"regularize",DEFAULT_REGULARIZE)),Float64.(get(vertical_raw,"weights",DEFAULT_REGULARIZATION_WEIGHTS));
        length_scale_m=length_scale_m,length_scale_dex=Float64(get(vertical_raw,"length_scale_dex",1.0)))
    horizontal = Dict{Symbol,Float64}(Symbol(k)=>Float64(v) for (k,v) in
        get(section,"horizontal",Dict{String,Any}()))
    scales = Dict{Symbol,Float64}(Symbol(k)=>Float64(v) for (k,v) in
        get(section,"scales",Dict{String,Any}()))
    # [regularization.delta_logrho]: the density correction's own block (zero, vertical; horizontal joins the others)
    density=get(section,"delta_logrho",Dict{String,Any}())
    density isa AbstractDict || throw(ArgumentError("[regularization.delta_logrho] must be a table"))
    unknown=setdiff(collect(keys(density)),["zero","vertical","horizontal"])
    isempty(unknown) || throw(ArgumentError("unknown key(s) in [regularization.delta_logrho]: $(join(sort(unknown),", ")) "*
        "(zero, vertical, horizontal)"))
    haskey(density,"horizontal") && haskey(horizontal,:delta_logrho) && throw(ArgumentError(
        "the horizontal weight of delta_logrho is given twice: [regularization.delta_logrho] horizontal and [regularization.horizontal]"))
    haskey(density,"horizontal") && (horizontal[:delta_logrho]=Float64(density["horizontal"]))
    RegularizationSpec(vertical=vertical,horizontal=horizontal,scales=scales,
        horizontal_order=Int(get(section,"horizontal_order",1)),density_zero=Float64(get(density,"zero",0.0)),
        density_vertical=Float64(get(density,"vertical",0.0)))
end

"""The density correction's pieces belong together: a `delta_logrho` control, a `[regularization.delta_logrho]` weight and a
`delta_logrho` dataset need `[density] correction = "delta_logrho"`, and an inversion with that correction needs the
control (without it q stays at its start)."""
function _check_density_correction(equilibrium,controls,regularization,datasets;forward_only::Bool)
    corrected=equilibrium.backend=="density" && equilibrium.density.correction===:delta_logrho
    has_control=any(c->c.variable===:delta_logrho,controls)
    weighted=regularization.density_zero>0 || regularization.density_vertical>0 || get(regularization.horizontal,:delta_logrho,0.0)>0
    corrected || !has_control || throw(ArgumentError("inversion.controls variable = \"delta_logrho\" needs [density] correction = \"delta_logrho\""))
    corrected || !weighted || throw(ArgumentError("[regularization.delta_logrho] needs [density] correction = \"delta_logrho\""))
    corrected || !haskey(datasets,"delta_logrho") || throw(ArgumentError("datasets.delta_logrho needs [density] correction = \"delta_logrho\""))
    corrected && !forward_only && !has_control && throw(ArgumentError("[density] correction = \"delta_logrho\" in an inversion needs "*
        "a [[inversion.controls]] entry with variable = \"delta_logrho\""))
    nothing
end

const _CONTROL_NAMES=Dict("bx"=>:Bx,"by"=>:By,"bz"=>:Bz,"blos"=>:Blos,"bhor"=>:Bhor,"azi"=>:azi,"vlos"=>:vlos,
    "vx_sky"=>:vx_sky,"vy_sky"=>:vy_sky)
const _NODE_KEYS = Dict(:z_m=>"z_nodes_m",:log10tau500=>"log_tau_nodes",:log10m=>"log_m_nodes")

# [inversion] node_model / node_interpolation. The default is STiC's: the node values are the model (depth_model = 0),
# a cubic Hermite in depth (depth_interpolation = 2), nothing of the start atmosphere kept but the initial node values.
const _NODE_MODELS = Dict("value"=>:value,"correction"=>:correction)

function _controls(section,vertical_coordinate::Symbol=:log10tau500)
    key=_NODE_KEYS[vertical_coordinate]
    model_name=lowercase(String(get(section,"node_model","value")))
    haskey(_NODE_MODELS,model_name) || throw(ArgumentError("inversion.node_model must be \"value\" or \"correction\""))
    model=_NODE_MODELS[model_name]
    interpolation=Symbol(lowercase(String(get(section,"node_interpolation",model===:value ? "hermite" : "linear"))))
    interpolation in NODE_INTERPOLATIONS || throw(ArgumentError(
        "inversion.node_interpolation must be one of $(join(NODE_INTERPOLATIONS,", "))"))
    model===:correction && interpolation!==:linear && throw(ArgumentError(
        "inversion.node_model = \"correction\" supports node_interpolation = \"linear\" only"))
    raw_controls=get(section,"controls",Any[])
    isempty(raw_controls) && throw(ArgumentError("at least one [[inversion.controls]] entry is required"))
    controls=ControlMapConfig{Float64}[]
    for (i,raw) in enumerate(raw_controls)
        normalized=lowercase(String(_required(raw,"variable")))
        variable=get(_CONTROL_NAMES,normalized,Symbol(normalized))
        # the user works in the observer's frame: velocity and field nodes along the main view's line of sight and sky
        variable in (:vx,:vy,:vz) && throw(ArgumentError("inversion.controls[$i].variable = \"$normalized\": velocity "*
            "nodes are in the observer's frame, vlos (along the main view's line of sight, positive toward the observer), "*
            "vx_sky and vy_sky (along the image axes)"))
        variable in (:Bx,:By,:Bz) && throw(ArgumentError("inversion.controls[$i].variable = \"$normalized\": field "*
            "nodes are in the observer's frame, Blos (along the line of sight), Bhor (transverse strength) and azi "*
            "(its azimuth on the sky from the image's +x axis, radians)"))
        variable in PROTOTYPE_CONTROL_VARIABLES || throw(ArgumentError(
            "inversion.controls[$i].variable=$variable is unsupported"))
        for other in values(_NODE_KEYS)
            other!=key && haskey(raw,other) && throw(ArgumentError(
                "inversion.controls[$i].$other is not valid for vertical_coordinate=$(vertical_coordinate); use $key [$(vertical_unit(vertical_coordinate))]"))
        end
        haskey(raw,key) || throw(ArgumentError(
            "inversion.controls[$i] needs $key [$(vertical_unit(vertical_coordinate))] for vertical_coordinate=$(vertical_coordinate)"))
        nodes=Float64.(raw[key])
        length(nodes)>=2 || throw(ArgumentError("inversion.controls[$i] needs at least two $key"))
        all(isfinite,nodes) || throw(ArgumentError("inversion.controls[$i].$key must be finite"))
        d=diff(nodes); (all(>(0),d)||all(<(0),d)) || throw(ArgumentError(
            "inversion.controls[$i].$key must be strictly monotonic"))
        nx=Int(get(raw,"control_nx",1)); ny=Int(get(raw,"control_ny",1))
        nx>0 && ny>0 || throw(ArgumentError("inversion control dimensions must be positive"))
        lower=Float64(_required(raw,"lower")); upper=Float64(_required(raw,"upper"))
        scale=Float64(_required(raw,"scale"))
        lower<upper || throw(ArgumentError("inversion.controls[$i] lower must be less than upper"))
        scale>0 || throw(ArgumentError("inversion.controls[$i] scale must be positive"))
        variable===:temperature && lower<=0 && throw(ArgumentError("temperature lower bound must be positive"))
        variable===:vturb && lower<0 && throw(ArgumentError("vturb lower bound must be non-negative"))
        variable===:Bhor && lower<0 && throw(ArgumentError("Bhor lower bound must be non-negative"))
        # fixed_nodes: nodes of this control held at their start (the density correction at 0 in the deep photosphere)
        fixed=Float64.(get(raw,"fixed_nodes",Float64[]))
        all(f->f in nodes,fixed) || throw(ArgumentError("inversion.controls[$i].fixed_nodes must be among its $key"))
        length(unique(fixed))<length(nodes) || throw(ArgumentError("inversion.controls[$i].fixed_nodes holds every node: remove the control"))
        push!(controls,ControlMapConfig(variable,nodes,vertical_coordinate,nx,ny,lower,upper,scale,model,interpolation,fixed))
    end
    variables=getfield.(controls,:variable)
    length(unique(variables))==length(variables) || throw(ArgumentError("inversion control variables must be unique"))
    _check_velocity_controls(variables)
    controls
end

function _prototype_solver(section)
    PrototypeSolverOptions(
        max_iterations=Int(get(section,"max_iterations",20)),
        initial_step=Float64(get(section,"initial_step",0.25)),
        step_shrink=Float64(get(section,"step_shrink",0.5)),
        minimum_step=Float64(get(section,"minimum_step",1e-3)),
        improvement_tolerance=Float64(get(section,"improvement_tolerance",1e-8)),
        maximum_evaluations=Int(get(section,"maximum_evaluations",typemax(Int))),
        checkpoint_every=Int(get(section,"checkpoint_every",1)),
        checkpoint_path=String(get(section,"checkpoint_path",""))) |> _validate
end

function _lbfgs_solver(section)
    LBFGSSolverOptions(
        max_iterations=Int(get(section,"max_iterations",50)),
        history_length=Int(get(section,"history_length",10)),
        gradient_tolerance=Float64(get(section,"gradient_tolerance",1e-6)),
        step_tolerance=Float64(get(section,"step_tolerance",1e-10)),
        objective_tolerance=Float64(get(section,"objective_tolerance",1e-12)),
        objective_patience=Int(get(section,"objective_patience",1)),
        initial_step=Float64(get(section,"initial_step",1.0)),
        backtracking_factor=Float64(get(section,"backtracking_factor",0.5)),
        armijo_coefficient=Float64(get(section,"armijo_coefficient",1e-4)),
        maximum_line_search_trials=Int(get(section,"maximum_line_search_trials",20)),
        reset_history=Bool(get(section,"reset_history",true)),
        active_set_tolerance=Float64(get(section,"active_set_tolerance",1e-3)),
        maximum_forward_evaluations=Int(get(section,"maximum_forward_evaluations",typemax(Int))),
        curvature_tolerance=Float64(get(section,"curvature_tolerance",1e-10)),
        checkpoint_every=Int(get(section,"checkpoint_every",1)),
        checkpoint_path=String(get(section,"checkpoint_path","")),
        stop_file=String(get(section,"stop_file","")),
        deadline=Float64(get(section,"deadline",Inf)),
        walltime_margin=Float64(get(section,"walltime_margin",1.5)),
        walltime_reserve_seconds=Float64(get(section,"walltime_reserve_seconds",600.0)),
        resume=_resume_mode(get(section,"resume",false)),
        preconditioner=Symbol(get(section,"preconditioner","none")),
        preconditioner_min_probes=Int(get(section,"preconditioner_min_probes",2)),
        preconditioner_max_probes=Int(get(section,"preconditioner_max_probes",32)),
        preconditioner_tolerance=Float64(get(section,"preconditioner_tolerance",0.2)),
        preconditioner_grouping=Symbol(get(section,"preconditioner_grouping","node")),
        preconditioner_floor=Float64(get(section,"preconditioner_floor",1e-3)),
        preconditioner_refresh=Int(get(section,"preconditioner_refresh",0)),
        preconditioner_max_step=Float64(get(section,"preconditioner_max_step",1.0))) |> _validate
end

# solver.resume: false/"never", true/"always", or "if_present" (resume when the checkpoint exists)
function _resume_mode(value)
    value isa Bool && return value ? :always : :never
    mode=Symbol(lowercase(String(value)))
    mode in (:never,:always,:if_present) || throw(ArgumentError("solver.resume must be true, false or \"if_present\""))
    mode
end

function _lm_solver(section)
    get(section,"jacobian","analytic")=="analytic" || throw(ArgumentError("LM requires jacobian = \"analytic\"; finite differences are not supported"))
    defaults=LMSolverOptions()
    options=Pair{Symbol,Any}[]
    for name in fieldnames(LMSolverOptions)
        raw=get(section,string(name),getfield(defaults,name))
        value=name===:resume ? _resume_mode(raw) : name in (:linear_solver,:preconditioner,:damping_policy,:damping_floor_rule,:step_limit_policy) ? Symbol(raw) :
            name===:preconditioner_block_shape ? _lm_block_shape(raw) : convert(fieldtype(LMSolverOptions,name),raw)
        push!(options,name=>value)
    end
    _validate(LMSolverOptions(;options...))
end

function _solver(section)
    method=Symbol(lowercase(String(get(section,"method","lbfgs"))))
    method in (:lbfgs,:bounded_lbfgs) && return _lbfgs_solver(section)
    method===:lm && return _lm_solver(section)
    method in (:prototype,:prototype_pattern_search) && return _prototype_solver(section)
    throw(ArgumentError("solver.method must be lbfgs, lm or prototype_pattern_search"))
end

function _sample_control_field(atmosphere::Atmosphere3D{T},config::ControlMapConfig{T}) where T
    config.kind===vertical_coordinate(atmosphere.grid) || throw(ArgumentError(
        "control nodes for $(config.variable) are on :$(config.kind) but the atmosphere's native coordinate is :$(vertical_coordinate(atmosphere.grid))"))
    source=_control_values(atmosphere,config.variable); depth=native_depth(atmosphere.grid)
    xsource=length(atmosphere.grid.x)==1 ? T[0] : collect(range(zero(T),one(T),length=length(atmosphere.grid.x)))
    ysource=length(atmosphere.grid.y)==1 ? T[0] : collect(range(zero(T),one(T),length=length(atmosphere.grid.y)))
    xtarget=config.control_nx==1 ? T[0] : collect(range(zero(T),one(T),length=config.control_nx))
    ytarget=config.control_ny==1 ? T[0] : collect(range(zero(T),one(T),length=config.control_ny))
    values=Array{T}(undef,length(config.nodes),config.control_nx,config.control_ny)
    shift=_node_shift(atmosphere.grid)
    for (k,node) in enumerate(config.nodes),(i,x) in enumerate(xtarget),(j,y) in enumerate(ytarget)
        x0,x1,wx=length(xsource)==1 ? (1,1,zero(T)) : _bracket(xsource,x)
        y0,y1,wy=length(ysource)==1 ? (1,1,zero(T)) : _bracket(ysource,y)
        if shift===nothing
            z0,z1,wz=_bracket(depth,node)
            v0=(1-wx)*((1-wy)*source[z0,x0,y0]+wy*source[z0,x0,y1])+
                wx*((1-wy)*source[z0,x1,y0]+wy*source[z0,x1,y1])
            v1=(1-wx)*((1-wy)*source[z1,x0,y0]+wy*source[z1,x0,y1])+
                wx*((1-wy)*source[z1,x1,y0]+wy*source[z1,x1,y1])
            values[k,i,j]=(1-wz)*v0+wz*v1
        else                                            # each column at the node's place on its own axis
            at(ix,iy)=((lo,hi,w)=_bracket(depth,node+T(shift[ix,iy]));(1-w)*source[lo,ix,iy]+w*source[hi,ix,iy])
            values[k,i,j]=(1-wx)*((1-wy)*at(x0,y0)+wy*at(x0,y1))+wx*((1-wy)*at(x1,y0)+wy*at(x1,y1))
        end
    end
    NodeField(values,config.nodes,config.kind)
end

"""Initialize configured control maps by sampling the input atmosphere; the nodes of each control's `fixed_nodes` held
at their start (`hold_controls`)."""
function build_control_layout(atmosphere::Atmosphere3D{T},configs::AbstractVector{ControlMapConfig{T}}) where T
    specs=ControlMapSpec{T}[]
    for config in configs
        f=_sample_control_field(atmosphere,config)      # STiC's compress: the start sampled linearly at the nodes
        field=NodeField(f.values,f.nodes,f.kind,config.interpolation)
        push!(specs,ControlMapSpec(config.variable,field;lower=config.lower,upper=config.upper,scale=config.scale))
    end
    layout=ControlMapLayout(specs)
    any(c->!isempty(c.fixed_nodes),configs) || return layout
    held=fill(false,layout.parameter_count)
    for (config,range) in zip(configs,layout.ranges)
        n=length(config.nodes)
        for (k,node) in enumerate(config.nodes)
            node in config.fixed_nodes || continue
            for c in 0:(config.control_nx*config.control_ny-1); held[range[k+c*n]]=true; end
        end
    end
    hold_controls(layout,held)
end

"""Native vertical coordinate, its dataset and the explicit x/y datasets.

`vertical_coordinate = "z"` requires `datasets.z_m`, `x_m` and `y_m` and forbids
`logtau500` and `log10m`; `"log10tau500"` requires `logtau500` and forbids `z_m` and
`log10m`; `"log10m"` requires `log10m` and forbids `z_m` and `logtau500`. Without the
key, a `logtau500` dataset and no `z_m` mean the legacy log-tau input."""
function _vertical_input(atmos,datasets)
    raw=get(atmos,"vertical_coordinate",nothing)
    has_z=haskey(datasets,"z_m"); has_tau=haskey(datasets,"logtau500"); has_mass=haskey(datasets,"log10m")
    kind=if raw===nothing
        has_tau && !has_z && !has_mass || throw(ArgumentError(
            "atmosphere.vertical_coordinate is required unless the legacy datasets.logtau500 (and no z_m) is given"))
        :log10tau500
    else
        name=lowercase(String(raw))
        name in ("z","z_m") ? :z_m : name in ("log10tau500","logtau500") ? :log10tau500 : name=="log10m" ? :log10m :
            throw(ArgumentError("atmosphere.vertical_coordinate must be \"z\", \"log10tau500\" or \"log10m\", got \"$raw\""))
    end
    if kind===:z_m
        has_tau && throw(ArgumentError("datasets.logtau500 is not allowed with vertical_coordinate=z (native height input needs no optical depth)"))
        has_mass && throw(ArgumentError("datasets.log10m is not allowed with vertical_coordinate=z"))
        has_z || throw(ArgumentError("vertical_coordinate=z requires datasets.z_m [m]"))
        haskey(datasets,"x_m") && haskey(datasets,"y_m") || throw(ArgumentError(
            "vertical_coordinate=z requires explicit datasets.x_m and datasets.y_m [m]"))
    else
        has_z && throw(ArgumentError("datasets.z_m is not allowed with vertical_coordinate=$kind"))
        kind===:log10m && has_tau && throw(ArgumentError("datasets.logtau500 is not allowed with vertical_coordinate=log10m (the equilibrium derives log10 tau500)"))
        kind===:log10tau500 && has_mass && throw(ArgumentError("datasets.log10m is not allowed with vertical_coordinate=log10tau500"))
        kind===:log10m && !has_mass && throw(ArgumentError("vertical_coordinate=log10m requires datasets.log10m [log10 of kg m^-2]"))
        kind===:log10tau500 && !has_tau && throw(ArgumentError("vertical_coordinate=log10tau500 requires datasets.logtau500"))
        haskey(datasets,"x_m") == haskey(datasets,"y_m") || throw(ArgumentError("give both datasets.x_m and datasets.y_m or neither"))
    end
    vertical=String(datasets[kind===:z_m ? "z_m" : kind===:log10m ? "log10m" : "logtau500"])
    x=haskey(datasets,"x_m") ? String(datasets["x_m"]) : nothing
    y=haskey(datasets,"y_m") ? String(datasets["y_m"]) : nothing
    kind,vertical,x,y
end

"""Uniform spacing of a strictly increasing axis; non-uniform axes are rejected
because the FSDP population payload and the PSF kernels need one spacing."""
function _uniform_axis_spacing(values,name)
    length(values)==1 && return nothing
    all(isfinite,values) || throw(ArgumentError("$name must be finite"))
    d=diff(Float64.(values)); all(>(0),d) || throw(ArgumentError(
        "$name must be strictly increasing; decreasing horizontal axes are not normalized"))
    maximum(abs.(d.-d[1]))<=1e-9*abs(d[1]) || throw(ArgumentError(
        "$name must be uniformly spaced: the FSDP population service and the PSF kernels need one spacing"))
    d[1]
end

"""Pixel spacings: `[grid] dx_m/dy_m`, the spacing of explicit x/y datasets, or
both (which must agree to 1e-9)."""
function _horizontal_spacing(grid,file,x_dataset,y_dataset;derived=nothing)
    configured=(haskey(grid,"dx_m") ? Float64(grid["dx_m"]) : nothing,haskey(grid,"dy_m") ? Float64(grid["dy_m"]) : nothing)
    # the footprints of the observed pixels ([observation] pixel_arcsec or pixel_m) give the spacing
    if derived!==nothing
        for (name,c,d) in zip(("dx_m","dy_m"),configured,derived)
            c===nothing || abs(c-d)<=1e-6*d || throw(ArgumentError("grid.$name = $c differs from the footprint spacing $d of the "*
                "observed pixels ([observation] pixel size, the main view's mu): leave it out"))
        end
        configured=derived
    end
    for value in configured
        value===nothing || value>0 || throw(ArgumentError("dx_m and dy_m must be positive"))
    end
    explicit=if x_dataset===nothing
        (nothing,nothing)
    else
        isfile(file) || throw(ArgumentError("initial atmosphere file not found: $file"))
        h5open(file,"r") do f
            for name in (x_dataset,y_dataset)
                haskey(f,name) || throw(ArgumentError("HDF5 dataset not found: $name"))
            end
            (_uniform_axis_spacing(vec(read(f[x_dataset])),x_dataset),_uniform_axis_spacing(vec(read(f[y_dataset])),y_dataset))
        end
    end
    spacing=map(zip(("dx_m","dy_m"),configured,explicit)) do (name,c,e)
        c===nothing && e===nothing && throw(ArgumentError("grid.$name is required without explicit x_m/y_m datasets"))
        c!==nothing && e!==nothing && abs(c-e)>1e-9*abs(e) && throw(ArgumentError(
            "grid.$name=$c differs from the spacing $e of the explicit coordinate dataset"))
        something(c,e)
    end
    Float64(spacing[1]),Float64(spacing[2])
end

"""
    load_config(path) -> RunConfig

The run configuration of a TOML file (docs/configuration.md).
"""
load_config(path::AbstractString)=_load_run_config(path,_read_run_toml(path)...)
"""
    load_expanded_config(path) -> RunConfig

Internal: a TOML file in the form `[[observations]]` and `[outputs] views` expand into (`[[views]]`, `[[datasets]]`,
`[[regions]]`, `[observation]`, ...), which `load_config` refuses from a user. The tests of the parts behind it use it.
"""
load_expanded_config(path::AbstractString)=_load_run_config(path,_read_run_toml(path;expanded=true)...)

function _load_run_config(path,cfg,observed_files)
    observed_files && _observation_grid!(cfg)
    requested_mode=Symbol(get(cfg,"mode","inversion"))
    requested_mode in (:forward,:inversion) || throw(ArgumentError("mode must be forward or inversion"))
    solver_raw=get(cfg,"solver",Dict{String,Any}())
    forward_only=requested_mode===:forward || get(solver_raw,"max_iterations",nothing)==0
    multi_camera = _multi_camera_config!(cfg,dirname(abspath(path));forward_only)
    inputs = _required(cfg,"inputs"); outputs_raw = _required(cfg,"outputs")
    atmos = _required(cfg,"atmosphere"); grid = get(cfg,"grid",Dict{String,Any}())
    mode=forward_only ? :forward : :inversion
    solver=forward_only ? LBFGSSolverOptions(max_iterations=0) : _solver(solver_raw)
    obs = get(cfg,"observation",Dict{String,Any}())
    physics = _required(cfg,"physics")
    model_format=Symbol(lowercase(String(get(atmos,"atmos_model_format","hdf5"))))
    model_format in (:hdf5,:iris,:multi3d) || throw(ArgumentError("atmosphere.atmos_model_format must be \"hdf5\", \"iris\" or \"multi3d\", got \"$model_format\""))
    iris=model_format===:iris; multi3d=model_format===:multi3d; snapshot=iris || multi3d
    snapshot && !forward_only && throw(ArgumentError("atmosphere.atmos_model_format = \"$model_format\" is for forward synthesis only"))
    !snapshot && haskey(atmos,"temperature_floor_k") && throw(ArgumentError("atmosphere.temperature_floor_k is for atmos_model_format = \"iris\" or \"multi3d\""))
    # MULTI3D ran on the temperatures of its atm3d, so they are kept unless a floor is asked for
    temperature_floor_k=Float64(get(atmos,"temperature_floor_k",multi3d ? 0.0 : 3250.0))
    isfinite(temperature_floor_k) && temperature_floor_k>=0 || throw(ArgumentError("atmosphere.temperature_floor_k must be finite and not negative"))
    # IRIS cubes (T, velocities, rho, P) and MULTI3D files (nₑ, T, velocities, rho, perhaps hydrogen) are on heights, so they are a given atmosphere on a native z grid
    atmosphere_source=snapshot ? String(_required(atmos,"atmos_directory")) : String(_required(inputs,"initial_atmosphere_file"))
    # spherical views: where on the Sun the atmosphere's columns stand, from its file and/or [spherical.box]
    has_spherical_views(multi_camera) && (multi_camera=_with_spherical(multi_camera,
        _spherical_file_box(multi_camera.spherical,model_format,atmosphere_source)))
    datasets = iris ? copy(IRIS_DATASETS) : multi3d ? _multi3d_datasets(atmosphere_source) : _required(atmos,"datasets")
    iris && (grid=_iris_grid(atmosphere_source,grid))
    multi3d && (grid=_multi3d_grid(atmosphere_source,grid))
    storage_order=Symbol(lowercase(String(get(atmos,"storage_order","julia"))))
    storage_order in (:julia,:python) || throw(ArgumentError(
        "atmosphere.storage_order must be julia or python"))
    snapshot && get(atmos,"vertical_coordinate","z")!="z" && throw(ArgumentError("atmosphere.atmos_model_format = \"$model_format\" is on heights: vertical_coordinate must be \"z\""))
    vertical_coordinate,vertical_dataset,x_dataset,y_dataset=iris ? (:z_m,"z-coordinate",nothing,nothing) : multi3d ? (:z_m,"mesh",nothing,nothing) : _vertical_input(atmos,datasets)
    observation_geometry=multi_camera===nothing ? last(_main_view_geometry(Dict{String,Any}[],NORMAL_VIEW,get(cfg,"observation",Dict{String,Any}()))) :
        multi_camera.geometry
    dx_m,dy_m = _horizontal_spacing(grid,atmosphere_source,x_dataset,y_dataset;
        derived=observation_geometry===nothing ? nothing : footprint_spacing(observation_geometry))
    regions = _regions(cfg)
    wavelength_m = reduce(vcat,wavelengths.(regions))
    !isempty(wavelength_m) && all(>(0),wavelength_m) || throw(ArgumentError("wavelength grid must be positive and non-empty"))
    length(unique(wavelength_m)) == length(wavelength_m) || throw(ArgumentError("spectral regions must not contain duplicate wavelengths"))

    velocity,magnetic,observer_velocity,observer_field=_vector_datasets(datasets)
    for key in ("pressure_top_pa","pressure_top_dataset")
        haskey(atmos,key) && throw(ArgumentError(
            "atmosphere.$key is no longer accepted: the pressure boundary is set by HSEMHS; configure [equilibrium.column_z] anchor/P_ref_pa (native z) or nothing (native log tau, log m)"))
    end
    # Forward only: ne, rho, pgas and hydrogen_populations in any combination. Any of them spares HSEMHS: what they don't fix comes from the
    # synthesis Wittmann EOS (set_given_inputs!, GivenAtmosphereBackend). HSEMHS solves only when none is given, and for every inversion.
    # [density] instead selects the prescribed-density backend (DensityCorrectionBackend), in inversions too: rho and ne as given.
    has_populations=haskey(datasets,"hydrogen_populations")
    density=haskey(cfg,"density")
    density || !haskey(cfg,"electron_density") || throw(ArgumentError("[electron_density] needs [density] (the prescribed-density backend)"))
    for key in ("z_reference_m","top_column_mass","delta_logrho")
        density || !haskey(datasets,key) || throw(ArgumentError("datasets.$key needs [density] (the prescribed-density backend)"))
    end
    density && snapshot && throw(ArgumentError("[density] needs an HDF5 atmosphere (atmos_model_format = \"hdf5\"), not \"$model_format\""))
    given=!density && any(k->haskey(datasets,k),("ne","rho","pgas","hydrogen_populations"))
    given || density || haskey(cfg,"equilibrium") || throw(ArgumentError("missing required configuration section [equilibrium] (backend = \"HSEMHS\", model, eos_table_file, ...)"))
    equilibrium = density ? _density_equilibrium_config(cfg,datasets,vertical_coordinate,dirname(abspath(path));file=atmosphere_source,
            storage_order,time_index=Int(get(inputs,"time_index",1))) :
        given ? _given_equilibrium_config(get(cfg,"equilibrium",Dict{String,Any}()),vertical_coordinate,dirname(abspath(path))) :
        _equilibrium_config(cfg["equilibrium"],vertical_coordinate,dirname(abspath(path)))
    if haskey(datasets,"z_columns_m")
        density && equilibrium.density.reference in (:hse,:mhs) && throw(ArgumentError("datasets.z_columns_m is not supported with "*
            "[density] reference = \"$(equilibrium.density.reference)\" (HSEMHS solves on the common height axis)"))
        (forward_only && given || density) && vertical_coordinate===:z_m || throw(ArgumentError(
            "datasets.z_columns_m requires a run on z with a given atmosphere (forward) or [density]"))
    end
    atmosphere = AtmosphereInputConfig{Float64}(atmosphere_source,storage_order,
        vertical_coordinate,vertical_dataset,x_dataset,y_dataset,
        String(_required(datasets,"temperature")),velocity...,magnetic,
        haskey(datasets,"vturb") ? String(datasets["vturb"]) : nothing,
        haskey(datasets,"ne") ? String(datasets["ne"]) : nothing,
        haskey(datasets,"hydrogen_populations") ? String(datasets["hydrogen_populations"]) : nothing,
        haskey(datasets,"rho") ? String(datasets["rho"]) : nothing,
        haskey(datasets,"pgas") ? String(datasets["pgas"]) : nothing,
        model_format,temperature_floor_k,haskey(datasets,"z_columns_m") ? String(datasets["z_columns_m"]) : nothing,
        observer_velocity,observer_field,haskey(datasets,"delta_logrho") ? String(datasets["delta_logrho"]) : nothing)

    density_kurucz_lte_conflict(equilibrium,regions;lte_hydrogen=equilibrium.eos_model=="lte") &&
        throw(ArgumentError(_DENSITY_KURUCZ_LTE_REFUSAL))
    # with [density] the datasets were checked by _density_equilibrium_config
    density || forward_only || !has_populations || throw(ArgumentError(
        "atmosphere.datasets.hydrogen_populations is for forward synthesis only: an inversion always takes the density from the EOS"))
    density || forward_only || !haskey(datasets,"ne") || throw(ArgumentError(
        "atmosphere.datasets.ne is for forward synthesis only: an inversion always takes the electron density from the EOS"))
    density || forward_only || !haskey(datasets,"rho") || throw(ArgumentError(
        "atmosphere.datasets.rho is for forward synthesis only: an inversion always takes the density from the EOS"))
    density || forward_only || !haskey(datasets,"pgas") || throw(ArgumentError(
        "atmosphere.datasets.pgas is for forward synthesis only: an inversion always takes the pressure from the equilibrium"))
    density || forward_only || !given || throw(ArgumentError(
        "atmosphere.datasets.$(haskey(datasets,"rho") ? "rho" : "hydrogen_populations") is for forward synthesis only: an inversion always takes the density from the EOS"))
    observed=nothing; weights=nothing
    if !forward_only && !has_datasets(multi_camera)
        data = _required(obs,"datasets")
        observed = ObservedDataConfig(String(_required(inputs,"observation_file")),String(_required(data,"intensity")),String(_required(data,"sigma")))
        weights = WeightInputConfig(String(_required(data,"wavelength_weights")),String(_required(data,"spatial_weights")))
    end
    intensity_units = Symbol(get(outputs_raw,"intensity_units","si"))
    haskey(INTENSITY_UNITS,intensity_units) || throw(ArgumentError("outputs.intensity_units must be \"si\" or \"cgs\""))
    wavelength_frame = Symbol(lowercase(String(get(outputs_raw,"wavelength_frame","air"))))
    wavelength_frame in (:air,:vacuum) || throw(ArgumentError("outputs.wavelength_frame must be \"air\" or \"vacuum\", got \"$wavelength_frame\""))
    outputs = OutputConfig(String(_required(outputs_raw,"synthesis_file")),String(_required(outputs_raw,"atmosphere_file")),
                           intensity_units,wavelength_frame)
    outputs.synthesis_file == outputs.atmosphere_file && throw(ArgumentError("synthesis_file and atmosphere_file must differ"))

    stokes = StokesSet(Tuple(Symbol.(get(obs,"stokes",["I"]))))
    formal_solver = _formal_solver(physics,stokes)
    # the derivatives an inversion linearizes: DELO-Bezier's limiter has a kink where a term's slopes change sign, at
    # zero field for every polarized term (StokesSynthesis.jl); DELO-linear has none
    !forward_only && formal_solver isa DELOBezierSolver && @warn "[physics] formal_solver = \"delo-bezier\" in an "*
        "inversion: its Steffen limiter has a kink where a term's slopes change sign (at zero field for every polarized "*
        "term), where the derivative is the limiter's zero branch rather than the directional one; DELO-linear (the "*
        "default) has exact derivatives" maxlog=1
    redistribution = Symbol(get(physics,"redistribution","non_prd"))
    redistribution == :non_prd || throw(ArgumentError("Release 1 supports redistribution=non_prd only"))
    vz_positive = _vz_positive(atmos)
    psf = get(obs,"gaussian_psf",Dict{String,Any}())
    observation_model = GaussianPSFObservation(Float64(get(psf,"spectral_fwhm_nm",0.0))*1e-9,
        Float64(get(psf,"spatial_fwhm_x_m",0.0)),Float64(get(psf,"spatial_fwhm_y_m",0.0)),dx_m,dy_m)
    regularization = forward_only ? _regularization(Dict{String,Any}("vertical"=>Dict{String,Any}("types"=>fill(0,7)))) : _regularization(get(cfg,"regularization",Dict{String,Any}()))
    controls=forward_only ? ControlMapConfig{Float64}[] : _controls(_required(cfg,"inversion"),vertical_coordinate)
    controls=_controls_in_code_sign(controls,vz_positive)
    _check_density_correction(equilibrium,controls,regularization,datasets;forward_only)
    _check_main_view(multi_camera,vertical_coordinate,controls,population_raw=get(get(cfg,"population",Dict{String,Any}()),"mesh",Dict{String,Any}()))
    if solver isa LMSolverOptions && solver.preconditioner===:block_diagonal && solver.curvature_probes>0 &&
            (solver.linear_solver===:krylov || (solver.linear_solver===:auto &&
             sum(length(c.nodes)*c.control_nx*c.control_ny for c in controls)>solver.maximum_parameters))
        metadata=[(kind=c.kind,nx=c.control_nx,ny=c.control_ny,nodes=c.nodes) for c in controls]
        _lm_block_families(metadata,solver.preconditioner_block_shape,solver.preconditioner_block_size)
    end
    parallel_raw = get(cfg,"parallel",Dict{String,Any}())
    decomposition = Symbol(lowercase(String(get(parallel_raw,"decomposition","cartesian_2d"))))
    decomposition in (:cartesian_2d,:x_slabs) || throw(ArgumentError("parallel.decomposition must be cartesian_2d or x_slabs"))
    min_columns_per_rank = Int(get(parallel_raw,"min_columns_per_rank",2))
    min_columns_per_rank >= 1 || throw(ArgumentError("parallel.min_columns_per_rank must be positive"))
    configured_threads = Int(get(parallel_raw,"threads_per_rank",Threads.nthreads()))
    runtime_threads = get(ENV,"FFNO_THREADS_PER_RANK","")
    threads_per_rank = if isempty(runtime_threads)
        configured_threads
    else
        try
            parse(Int,runtime_threads)
        catch
            throw(ArgumentError("FFNO_THREADS_PER_RANK must be a positive integer, got $(repr(runtime_threads))"))
        end
    end
    threads_per_rank > 0 || throw(ArgumentError("parallel.threads_per_rank must be positive"))
    gpu_launcher_rank = Int(get(parallel_raw,"gpu_launcher_rank",0))
    gpu_launcher_rank >= 0 || throw(ArgumentError("parallel.gpu_launcher_rank must be non-negative"))
    gpu_connect_timeout_seconds=Float64(get(parallel_raw,"gpu_connect_timeout_seconds",30.0))
    gpu_status_timeout_seconds=Float64(get(parallel_raw,"gpu_status_timeout_seconds",0.0))
    gpu_diagnostic_interval_seconds=Float64(get(parallel_raw,"gpu_diagnostic_interval_seconds",30.0))
    all(>=(0),(gpu_connect_timeout_seconds,gpu_status_timeout_seconds,gpu_diagnostic_interval_seconds)) ||
        throw(ArgumentError("parallel GPU timeout/diagnostic intervals must be non-negative"))
    gpu_diagnostics_directory=String(get(parallel_raw,"gpu_diagnostics_directory",""))
    parallel = ParallelOptions(enabled=Bool(get(parallel_raw,"enabled",false)),decomposition=decomposition,
        min_columns_per_rank=min_columns_per_rank,
        threads_per_rank=threads_per_rank,gpu_launcher_rank=gpu_launcher_rank,
        gpu_connect_timeout_seconds=gpu_connect_timeout_seconds,
        gpu_status_timeout_seconds=gpu_status_timeout_seconds,
        gpu_diagnostic_interval_seconds=gpu_diagnostic_interval_seconds,
        gpu_diagnostics_directory=gpu_diagnostics_directory)
    time_index=Int(get(inputs,"time_index",1)); time_index>0 || throw(ArgumentError(
        "inputs.time_index must be positive"))
    initial_controls_checkpoint=_initial_controls_checkpoint(inputs,solver,forward_only)
    parallel.enabled && parallel.decomposition!==:x_slabs && throw(ArgumentError(
        "the HSEMHS equilibrium solves on x slabs: set parallel.decomposition = \"x_slabs\" (got $(parallel.decomposition))"))
    RunConfig(atmosphere,mode,observed,weights,outputs,SynthesisGridConfig(wavelength_m,dx_m,dy_m),regions,
        observation_model,stokes,formal_solver,redistribution,regularization,parallel,controls,solver,time_index,equilibrium,
        _population_mesh(get(cfg,"population",Dict{String,Any}()),vertical_coordinate,!isempty(equilibrium.eos_table_file);
            inversion=!forward_only,spherical=has_spherical_views(multi_camera)),vz_positive,_continuum_populations(physics),_line_center(physics),
        _ffno_population_limit(physics),Bool(get(physics,"ffno_no_inversion",true)),
        _given_populations(get(get(cfg,"population",Dict{String,Any}()),"given",nothing),forward_only,dirname(abspath(path))),
        multi_camera,initial_controls_checkpoint,observation_geometry,_model_config(cfg,dirname(abspath(path))))
end

_formal_solver_name(::ScalarFormalSolver)="scalar"
_formal_solver_name(s::AbstractStokesSolver)=only(k for (k,v) in STOKES_SOLVERS if v===s)

"""`[physics] formal_solver`: "scalar" (`ScalarFormalSolver`, Stokes I without polarization) or a Stokes solver by its
name (`STOKES_SOLVERS`: "delo-linear"). By default the Stokes solver when `stokes` asks for Q, U or V, the scalar one for
Stokes I alone, so that a run without them gives the scalar Stokes I as before; a Stokes solver for Stokes I alone gives
the Zeeman-split I of the field (to fit B from Stokes I)."""
function _formal_solver(physics,stokes::StokesSet)
    polarized=stokes.components!=(:I,)
    name=lowercase(strip(String(get(physics,"formal_solver",polarized ? "delo-linear" : "scalar"))))
    if name=="scalar"
        polarized && throw(ArgumentError("physics.formal_solver = \"scalar\" gives Stokes I only, but stokes = "*
            "$(collect(string.(stokes.components))): use a Stokes solver ($(join(sort!(collect(keys(STOKES_SOLVERS))),", ")))"))
        return ScalarFormalSolver()
    end
    haskey(STOKES_SOLVERS,name) || throw(ArgumentError("unknown physics.formal_solver \"$name\"; known: scalar, "*
        join(sort!(collect(keys(STOKES_SOLVERS))),", ")))
    STOKES_SOLVERS[name]
end

"""`[inputs] initial_controls_checkpoint`: a fresh LM run starts its controls from this LM checkpoint, a path relative to the
run directory like the other inputs. Only the accepted control values are taken; damping, step radius and history start
afresh. The initial atmosphere still sets the grid and the control representation, which must match the checkpoint's."""
function _initial_controls_checkpoint(inputs,solver,forward_only)
    haskey(inputs,"initial_controls_checkpoint") || return nothing
    raw=inputs["initial_controls_checkpoint"]
    raw isa AbstractString && !isempty(strip(raw)) || throw(ArgumentError("inputs.initial_controls_checkpoint must be a non-empty path"))
    !forward_only && solver isa LMSolverOptions || throw(ArgumentError("inputs.initial_controls_checkpoint needs an LM inversion (solver.method = \"lm\")"))
    String(raw)
end

const _POPULATION_MESH_KEYS=("enabled","bottom_m","top_m","spacing_m","uniform_top_m","stretch","max_spacing_m","nabla","corona_temperature_k","corona_transition_m",
    "heights_m","refinement","min_spacing_m","growth","lnT_step","log_ne_step","log_rho_step","velocity_step_m_s","extend","interpolation")

"""What an inclined main view (`[observation] view`) needs. Columns along its lines of sight (a log τ₅₀₀ or log m axis,
`[atmosphere] columns = "main"`) need the population mesh (its levels are moved to vertical columns and back) and no
spherical views (they read the mesh as vertical columns)."""
function _check_main_view(mc,vertical_coordinate,controls;population_raw=Dict{String,Any}())
    main=primary_view(mc); is_vertical(main) && return nothing
    name=mc.view_names[1]
    if !is_vertical(column_view(mc,vertical_coordinate))
        Bool(get(population_raw,"enabled",true)) || throw(ArgumentError("[observation] view = \"$name\": the columns run "*
            "along its lines of sight, so the FFNO needs the population mesh ([population.mesh] enabled = true)"))
        has_spherical_views(mc) && throw(ArgumentError("[observation] view = \"$name\" with columns along its lines of sight "*
            "and spherical views: spherical views need vertical columns ([atmosphere] columns = \"normal\", or a z axis)"))
    end
    nothing
end

"""`[population.mesh]`: the height mesh FFNO runs on, on every axis and in both modes, unless `enabled = false` feeds FFNO the native grid.
`refinement = "adaptive"` (the forward default) builds it from each atmosphere (`adaptive_population_mesh`; `extend = false` keeps it
within the columns' own heights); `"fixed"` is the generated mesh, or `heights_m` when given (then fixed is the default).
`interpolation = "cubic"` maps column <-> mesh with natural cubic splines in z (default `"linear"`).
An inversion runs FFNO only on a mesh that stays fixed (`refinement = "fixed"`, its default there): the FFNO VJP then
needs no height cotangent, whose per-column quadrature triples the GPU memory, and an adaptive mesh rebuilt for every
trial makes the objective jump. `enabled = false` and `"adaptive"` are for forward syntheses only. Spherical views sample
the mesh along their rays, so with them the mesh is fixed too (docs/views.md)."""
function _population_mesh(raw,vertical_coordinate,has_table=true;inversion::Bool=false,spherical::Bool=false)
    unknown=setdiff(collect(keys(raw)),["mesh","given"])
    isempty(unknown) || throw(ArgumentError("unknown key(s) in [population]: $(join(sort(unknown),", "))"))
    mesh=get(raw,"mesh",Dict{String,Any}())
    unknown=setdiff(collect(keys(mesh)),collect(_POPULATION_MESH_KEYS))
    isempty(unknown) || throw(ArgumentError("unknown key(s) in [population.mesh]: $(join(sort(unknown),", "))"))
    # always on, whatever the axis and mode, unless the configuration turns it off
    if !Bool(get(mesh,"enabled",true))
        inversion && throw(ArgumentError("[population.mesh] enabled = false is for forward syntheses only: an inversion runs "*
            "FFNO on the fixed population mesh"))
        return nothing
    end
    has_table || throw(ArgumentError("[population.mesh] extends the columns through the EOS table: set [equilibrium] eos_table_file, or [population.mesh] enabled = false"))
    refinement=String(get(mesh,"refinement",inversion || spherical || haskey(mesh,"heights_m") ? "fixed" : "adaptive"))
    refinement in ("fixed","adaptive") || throw(ArgumentError("[population.mesh] refinement must be \"fixed\" or \"adaptive\", got \"$refinement\""))
    spherical && refinement=="adaptive" && throw(ArgumentError("[population.mesh] refinement = \"adaptive\": spherical views "*
        "sample the population mesh along their rays and need it fixed (refinement = \"fixed\"); an adaptive mesh "*
        "changes with the state"))
    inversion && refinement=="adaptive" && throw(ArgumentError("[population.mesh] refinement = \"adaptive\" is for forward "*
        "syntheses only: an inversion runs FFNO on a mesh that stays fixed (refinement = \"fixed\")"))
    interpolation=String(get(mesh,"interpolation","linear"))
    interpolation in ("linear","cubic") || throw(ArgumentError("[population.mesh] interpolation must be \"linear\" or \"cubic\", got \"$interpolation\""))
    PopulationMeshConfig(;corona_temperature_k=1.0e6,adaptive=refinement=="adaptive",
        heights_m=Float64.(get(mesh,"heights_m",Float64[])),
        extend=Bool(get(mesh,"extend",true)),interpolation=Symbol(interpolation),
        # adaptive: up to 200 km where every column is smooth (FALC: 204 heights, the 452-height fixed mesh's accuracy)
        max_spacing_m=Float64(get(mesh,"max_spacing_m",refinement=="adaptive" ? 2.0e5 : 1.0e5)),
        (Symbol(k)=>Float64(v) for (k,v) in mesh if !(k in ("enabled","refinement","heights_m","extend","max_spacing_m","interpolation")))...)
end

function dry_run_summary(config::RunConfig)
    nlambda = length(config.synthesis.wavelength_m)
    vertical_vars = Symbol[VERTICAL_PARAMETER_ORDER[i] for i in 1:7 if config.regularization.vertical.types[i] != 0]
    (config.regularization.density_zero>0 || config.regularization.density_vertical>0) && push!(vertical_vars,:delta_logrho)
    regvars = sort!(collect(union(vertical_vars,keys(config.regularization.horizontal))))
    nsources=sum(length(r.sources) for r in config.regions)
    controlvars=join(getfield.(config.controls,:variable),',')
    solver_name=config.solver isa LBFGSSolverOptions ? "bounded_lbfgs" : config.solver isa LMSolverOptions ? "lm" : "prototype_pattern_search"
    "mode=$(config.mode) observation_input=$(config.observed===nothing ? "none" : config.observed.file) atmosphere_input=$(config.atmosphere.file)$(config.initial_controls_checkpoint===nothing ? "" : " initial_controls_checkpoint=$(config.initial_controls_checkpoint)") atmosphere_storage_order=$(config.atmosphere.storage_order) synthesis_output=$(config.outputs.synthesis_file) intensity_units=$(config.outputs.intensity_units) wavelength_frame=$(config.outputs.wavelength_frame) atmosphere_output=$(config.outputs.atmosphere_file) time_index=$(config.time_index) vertical_coordinate=$(config.atmosphere.vertical_coordinate) vertical_dataset=$(config.atmosphere.vertical_dataset) nodes_unit=$(vertical_unit(config.atmosphere.vertical_coordinate)) dx_m=$(config.synthesis.dx_m) dy_m=$(config.synthesis.dy_m) spectral_regions=$(length(config.regions)) spectral_sources=$nsources synthesis_wavelengths=$nlambda full_grid_psf=true zero_weight_exclusion=true stokes=$(join(config.stokes.components,',')) formal_solver=$(_formal_solver_name(config.formal_solver)) redistribution=$(config.redistribution) continuum_populations=$(config.continuum_populations) line_center=$(config.line_center) equilibrium=$(config.equilibrium.backend=="density" ? "density" : "HSEMHS"):$(hsemhs_mode_name(config.equilibrium.mode)) eos_table=$(config.equilibrium.eos_table_file) eos_model=$(config.equilibrium.eos_model) controls=$controlvars solver=$solver_name max_iterations=$(config.solver.max_iterations) checkpoint=$(config.solver.checkpoint_path) regularized=$(join(regvars,',')) mpi=$(config.parallel.enabled) decomposition=$(config.parallel.decomposition) threads_per_rank=$(config.parallel.threads_per_rank) gpu_launcher_rank=$(config.parallel.gpu_launcher_rank) gpu_connect_timeout_seconds=$(config.parallel.gpu_connect_timeout_seconds) gpu_status_timeout_seconds=$(config.parallel.gpu_status_timeout_seconds) gpu_diagnostic_interval_seconds=$(config.parallel.gpu_diagnostic_interval_seconds)"*
        (has_inclined_views(config.multi_camera) ? " views=$(join(config.multi_camera.view_names,','))" : "")*
        _density_summary(config.equilibrium)*
        (config.given_populations===nothing ? "" : " given_populations=$(join(sort!(string.(collect(keys(config.given_populations.files)))),',')) given_format=$(config.given_populations.format) given_orientation=$(config.given_populations.orientation)")
end

_density_summary(eq)=eq.backend=="density" ? (d=eq.density; " density_reference=$(d.reference) density_correction=$(d.correction) "*
    "electron_density=$(d.electron_density) anchor=$(d.anchor) anchor_value=$(something(d.anchor_value,"default")) "*
    "reference_heights=$(d.reference_heights) chi500=$(d.chi500) top_column_mass=$(d.top_column_mass)") : ""

function checkpoint!(path::AbstractString,state;manifest::CapabilityManifest=CapabilityManifest())
    destination=abspath(path); mkpath(dirname(destination))
    temporary,io=mktemp(dirname(destination))
    try
        serialize(io,(manifest=manifest,state=state)); flush(io); close(io)
        mv(temporary,destination;force=true)
    finally
        isopen(io) && close(io)
        isfile(temporary) && rm(temporary)
    end
    path
end

function restore_checkpoint(path::AbstractString;expected::Union{Nothing,CapabilityManifest}=nothing)
    payload = open(deserialize,path)
    expected !== nothing && payload.manifest != expected && throw(ArgumentError("checkpoint capability manifest differs from requested physics"))
    payload
end
