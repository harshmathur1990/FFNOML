using FFNOInversion
using HDF5
using Libdl

function _required_file(label::AbstractString,path::AbstractString)
    isfile(path) || throw(ArgumentError("missing $label: $path"))
    open(path,"r") do _ end
    path
end

_run_path(run_dir,path) = isabspath(path) ? normpath(path) : normpath(joinpath(run_dir,path))

function _dataset_shape(file,name::AbstractString,label::AbstractString)
    haskey(file,name) || throw(ArgumentError("$label dataset '$name' is missing"))
    Tuple(size(file[name]))
end

function _atmosphere_shape(shape::Tuple,storage_order::Symbol)
    storage_order===:julia && return shape
    storage_order===:python && return Tuple(reverse(shape))
    throw(ArgumentError("unsupported atmosphere storage order: $storage_order"))
end

function _selected_shape(shape::Tuple,time_index::Int,plain_ndims::Int,label::AbstractString)
    if length(shape)==plain_ndims
        return shape
    elseif length(shape)==plain_ndims+1
        1 <= time_index <= shape[1] || throw(ArgumentError(
            "$label time_index=$time_index is outside 1:$(shape[1])"))
        return Base.tail(shape)
    end
    throw(DimensionMismatch("$label must have $plain_ndims dimensions, optionally preceded by time; got $shape"))
end

function _validate_hdf5_inputs(config,run_dir)
    if config.atmosphere.model_format===:iris
        directory=_run_path(run_dir,config.atmosphere.file); snapshot=FFNOInversion._iris_snapshot(directory)
        shapes=map(values(FFNOInversion.IRIS_DATASETS)) do quantity
            path=_required_file("IRIS cube",FFNOInversion._iris_path(directory,snapshot,quantity))
            FFNOInversion._fits_axes(open(stream->FFNOInversion._read_fits_header(stream,path),path,"r"))
        end
        allequal(shapes) || throw(DimensionMismatch("IRIS cubes in $directory differ in shape: $shapes"))
        nx,ny,nz=first(shapes)
        return directory,nothing,(nz,ny,nx)
    end
    if config.atmosphere.model_format===:multi3d
        directory=_run_path(run_dir,config.atmosphere.file); snapshot=FFNOInversion._multi3d_snapshot(directory)
        return directory,nothing,(length(snapshot.z),length(snapshot.y),length(snapshot.x))
    end
    atmosphere_path=_required_file("initial atmosphere",_run_path(run_dir,config.atmosphere.file))
    atmosphere_shape=h5open(atmosphere_path,"r") do file
        storage_order=config.atmosphere.storage_order
        vertical_name=string(config.atmosphere.vertical_dataset)
        vertical_shape=_selected_shape(_atmosphere_shape(
            _dataset_shape(file,config.atmosphere.vertical_dataset,vertical_name),storage_order),
            config.time_index,1,vertical_name)
        fields=(
            temperature=config.atmosphere.temperature_dataset,
            vx=config.atmosphere.vx_dataset,
            vy=config.atmosphere.vy_dataset,
            vz=config.atmosphere.vz_dataset,
        )
        selected=Dict(name=>_selected_shape(_atmosphere_shape(
            _dataset_shape(file,dataset,string(name)),storage_order),
            config.time_index,3,string(name)) for (name,dataset) in pairs(fields))
        all(==(selected[:temperature]),values(selected)) || throw(DimensionMismatch(
            "atmosphere temperature/vx/vy/vz shapes differ: $selected"))
        vertical_shape[1]==selected[:temperature][1] || throw(DimensionMismatch(
            "$vertical_name depth $(vertical_shape[1]) differs from atmosphere depth $(selected[:temperature][1])"))
        for name in (config.atmosphere.x_dataset,config.atmosphere.y_dataset)
            name===nothing && continue
            _dataset_shape(file,name,name)
        end
        if config.atmosphere.vturb_dataset!==nothing
            vturb_shape=_selected_shape(_atmosphere_shape(
                _dataset_shape(file,config.atmosphere.vturb_dataset,"vturb"),storage_order),
                config.time_index,3,"vturb")
            vturb_shape==selected[:temperature] || throw(DimensionMismatch("vturb shape differs from temperature"))
        end
        if config.atmosphere.magnetic_datasets!==nothing
            for name in config.atmosphere.magnetic_datasets
                magnetic_shape=_selected_shape(_atmosphere_shape(
                    _dataset_shape(file,name,"magnetic field"),storage_order),
                    config.time_index,3,"magnetic field")
                magnetic_shape==selected[:temperature] || throw(DimensionMismatch(
                    "magnetic field '$name' shape differs from temperature"))
            end
        end
        selected[:temperature]
    end

    # [density]: the checks read_inversion_inputs makes of its datasets, by the same function
    FFNOInversion.check_density_inputs(config,atmosphere_path)
    _required_file(config.equilibrium.backend=="density" ? "EOS table" : "HSEMHS EOS table",config.equilibrium.eos_table_file)
    config.mode===:forward && return atmosphere_path,nothing,atmosphere_shape
    # [[observations]]: loading the configuration has opened every file and checked what it holds
    FFNOInversion.has_datasets(config.multi_camera) && return atmosphere_path,join(unique(d["observation"]["file"] for d in config.multi_camera.datasets
        if haskey(d,"observation")),", "),atmosphere_shape

    observation_path=_required_file("observations",_run_path(run_dir,config.observed.file))
    h5open(observation_path,"r") do file
        intensity_shape=_selected_shape(_dataset_shape(file,config.observed.intensity_dataset,"intensity"),
            config.time_index,4,"intensity")
        sigma_shape=_selected_shape(_dataset_shape(file,config.observed.sigma_dataset,"sigma"),
            config.time_index,4,"sigma")
        intensity_shape==sigma_shape || throw(DimensionMismatch("observation intensity and sigma shapes differ"))
        expected=(length(config.stokes.components),length(config.synthesis.wavelength_m),
            atmosphere_shape[2],atmosphere_shape[3])
        intensity_shape==expected || throw(DimensionMismatch(
            "observation shape $intensity_shape does not match expected $expected (Stokes,wavelength,y,x)"))
        wavelength_shape=_selected_shape(_dataset_shape(file,config.weights.wavelength_dataset,"wavelength weights"),
            config.time_index,2,"wavelength weights")
        wavelength_shape==(expected[2],expected[1]) || throw(DimensionMismatch(
            "wavelength weight shape $wavelength_shape does not match expected $((expected[2],expected[1]))"))
        spatial_shape=_selected_shape(_dataset_shape(file,config.weights.spatial_dataset,"spatial weights"),
            config.time_index,2,"spatial weights")
        spatial_shape==expected[3:4] || throw(DimensionMismatch(
            "spatial weight shape $spatial_shape does not match expected $(expected[3:4])"))
    end
    atmosphere_path,observation_path,atmosphere_shape
end

"""The job's layout: the batch script's #SBATCH defaults, replaced by the `--key=value` sbatch options given to
submit_slurm.sh (`arguments`, from FFNO_SBATCH_ARGUMENTS), as sbatch itself does. No --gpus-per-node: no GPUs (`gpus` 0)."""
function _batch_resources(batch_script;arguments=split(get(ENV,"FFNO_SBATCH_ARGUMENTS","")))
    values=Dict{String,String}()
    for line in eachline(batch_script)
        matched=match(r"^#SBATCH --([^=]+)=(.+)$",line)
        isnothing(matched) || (values[matched.captures[1]]=matched.captures[2])
    end
    for argument in arguments
        matched=match(r"^--([^=]+)=(.+)$",argument)
        isnothing(matched) || (values[matched.captures[1]]=matched.captures[2])
    end
    for key in ("nodes","ntasks","ntasks-per-node","cpus-per-task")
        haskey(values,key) || throw(ArgumentError("batch script is missing #SBATCH --$key"))
    end
    nodes=parse(Int,values["nodes"])
    tasks=parse(Int,values["ntasks"])
    tasks_per_node=parse(Int,values["ntasks-per-node"])
    nodes*tasks_per_node==tasks || throw(ArgumentError(
        "invalid batch topology: nodes=$nodes × ntasks-per-node=$tasks_per_node != ntasks=$tasks"))
    gpus=haskey(values,"gpus-per-node") ? tryparse(Int,last(split(values["gpus-per-node"],':'))) : 0
    gpus!==nothing && gpus>=0 || throw(ArgumentError("invalid --gpus-per-node=$(values["gpus-per-node"])"))
    values["gpus"]=string(gpus)
    values
end

"""Refuse a layout the run cannot use: x slabs too thin for the Julia ranks, more CPUs per node than a node has
(FFNO_CPUS_PER_NODE, from the site file; not checked when unset), and, only when `service` (the run predicts populations
with the FFNO service), no GPUs or an FSDP world (nodes × GPUs per node) wider than the H slabs or the rfft bins."""
function _check_layout(resources,config,atmosphere_shape;service::Bool=true)
    _,ny,nx=atmosphere_shape
    tasks=parse(Int,resources["ntasks"]); tasks_per_node=parse(Int,resources["ntasks-per-node"])
    cpus=parse(Int,resources["cpus-per-task"]); world=parse(Int,resources["nodes"])*parse(Int,resources["gpus"])
    if config.parallel.enabled
        process_grid(tasks,nx,ny,config.parallel.decomposition;min_columns=config.parallel.min_columns_per_rank)
    end
    if service
        world>0 || throw(ArgumentError("the run predicts populations with the FFNO service, which runs on GPUs: "*
            "submit it with --gpus-per-node"))
        nx>=world || throw(ArgumentError("FSDP world of $world GPUs is wider than nx=$nx"))
        ny÷2+1>=world || throw(ArgumentError("FSDP world of $world GPUs needs ny÷2+1 >= $world rfft bins (ny=$ny)"))
    end
    node_cpus=tryparse(Int,get(ENV,"FFNO_CPUS_PER_NODE",""))
    node_cpus===nothing || cpus*tasks_per_node<=node_cpus || throw(ArgumentError(
        "$tasks_per_node ranks × $cpus CPUs exceed the $node_cpus CPUs of a node (FFNO_CPUS_PER_NODE)"))
    nothing
end

function _source_description(source,run_dir,lines,line_center)
    if source.mode===:ffno
        return join((string("FFNO ",describe_ffno_line(line,line_center),line.resonance ? " (resonance line: needs PRD, synthesized without)" : "")
            for line in lines),"; ")
    end
    line_list=_required_file("Kurucz line list",_run_path(run_dir,source.linelist_file))
    "Kurucz LTE $(line_list)"
end

function _factory_assets(run_dir,declared)
    assets=Pair{String,String}[]
    if declared!==nothing
        declared isa AbstractDict || throw(ArgumentError("FFNO_INVERSION_ASSETS must be a dictionary"))
        append!(assets,(string(label)=>_run_path(run_dir,string(path)) for (label,path) in declared))
    else
        production_assets=(
            "H checkpoint"=>joinpath(run_dir,"training_FFNO3D_zscale_expand_lognlte","3D_sim_train_H.pt"),
            "Ca checkpoint"=>joinpath(run_dir,"training_FFNO3D_zscale_expand_lognlte","3D_sim_train_CA.pt"),
            "H atom"=>joinpath(run_dir,"inputs","atoms","atom.h6_tiago2.yaml"),
            "Ca atom"=>joinpath(run_dir,"inputs","atoms","atom.ca2.yaml"),
            "EOS library"=>joinpath(run_dir,"inputs","wittmann","libwitt_ffno.$(Libdl.dlext)"),
            "partition functions"=>joinpath(run_dir,"inputs","pf_Kurucz.input"),
        )
        all(pair->isfile(last(pair)),production_assets) && append!(assets,production_assets)
    end
    for (label,path) in assets
        _required_file("model asset '$label'",path)
    end
    sort!(unique(assets);by=first)
end

"""The files of the model the configuration describes (no factory file): the networks and atoms of the species its FFNO
lines need, except those given, and the synthesis EOS. A library that does not exist yet is built inside the job."""
function _configured_assets(config,ffno_lines)
    assets=Pair{String,String}[]; generated=Pair{String,String}[]
    given=config.given_populations===nothing ? Symbol[] : collect(keys(config.given_populations.files))
    for species in sort!(unique(line.species for line in Iterators.flatten(ffno_lines));by=string)
        entry=config.models.ffno[species]
        push!(assets,"$species atom"=>entry.atom)
        species in given && continue
        isempty(entry.checkpoint) && throw(ArgumentError("[ffno.$species] needs checkpoint: $species is predicted, not given"))
        push!(assets,"$species checkpoint"=>entry.checkpoint)
    end
    push!(assets,"partition functions"=>synthesis_partition_functions(config.models))
    # the job builds the library at FFNO_WITTMANN_LIBRARY, by default the run directory's inputs/wittmann/libwitt_ffno.so
    # (initialize_environment.sh), which is also the synthesis's default; any other library must exist
    build=synthesis_eos_build(config.models)
    library=something(config.models.eos_library,build)
    push!(isfile(library) ? assets : abspath(library)==build ? generated : assets,"EOS library"=>library)
    for (label,path) in assets
        _required_file("model asset '$label'",path)
    end
    sort!(unique(assets);by=first),generated
end

function _generated_factory_assets(run_dir,declared)
    declared===nothing && return Pair{String,String}[]
    declared isa AbstractDict || throw(ArgumentError(
        "FFNO generated model assets must be a dictionary"))
    sort!(unique(string(label)=>_run_path(run_dir,string(path))
        for (label,path) in declared);by=first)
end

"""FFNO lines of each region (empty without an FFNO source), found as production finds them, from the factory's `ATOM_FILES`."""
function _ffno_lines(config,run_dir,population_levels)
    regions=[any(source.mode===:ffno for source in region.sources) for region in config.regions]
    any(regions) || return [FFNOLine[] for _ in regions]
    Base.invokelatest(isdefined,Main,:ATOM_FILES) || throw(ArgumentError(
        "the model factory must define ATOM_FILES (species => atom file) for mode = \"ffno\""))
    atom_files=Base.invokelatest(getglobal,Main,:ATOM_FILES)
    for (species,path) in atom_files
        _required_file("$species atom",_run_path(run_dir,string(path)))
    end
    atom_lines=ffno_atom_lines(Dict(species=>_run_path(run_dir,string(path)) for (species,path) in atom_files))
    found=[wanted ? ffno_region_lines(region,atom_lines;line_center=config.line_center) : FFNOLine[]
           for (region,wanted) in zip(config.regions,regions)]
    if population_levels isa AbstractDict
        for line in Iterators.flatten(found)
            haskey(population_levels,line.species) || throw(ArgumentError(
                "model factory has no population levels for $(line.species), needed by $(describe_ffno_line(line,config.line_center))"))
            population_levels[line.species]==line.level_count || throw(ArgumentError(
                "model factory has $(population_levels[line.species]) $(line.species) levels; its atom has $(line.level_count)"))
        end
    end
    found
end

"""A value for the report: long vectors shortened, structs as `name=value` of their fields."""
function _short(value)
    value===nothing && return "none"
    value isa AbstractString && return value
    value isa Symbol && return string(value)
    if value isa AbstractVector
        length(value)<=8 && return "[" * join(_short.(value),", ") * "]"
        return "[" * join(_short.(value[1:3]),", ") * ", … " * join(_short.(value[end-1:end]),", ") * "] (" * string(length(value)) * ")"
    end
    value isa AbstractArray && return "array " * join(size(value),"×")
    value isa AbstractDict && return "{" * join((string(k,"=",_short(v)) for (k,v) in sort!(collect(value);by=string∘first)),", ") * "}"
    value isa Tuple && return "(" * join(_short.(value),", ") * ")"
    value isa AbstractFloat && return string(round(value;sigdigits=6))
    isstructtype(typeof(value)) && !(value isa Number) && !isempty(fieldnames(typeof(value))) && return _fields(value)
    string(value)
end
_fields(value)=join((string(name,"=",_short(getfield(value,name))) for name in fieldnames(typeof(value))),", ")

function _file_description(path)
    isfile(path) || return "$path (missing)"
    info=stat(path)
    "$path ($(round(info.size/2^20;digits=1)) MiB, modified $(Libc.strftime("%Y-%m-%d %H:%M",info.mtime)))"
end

"""The code that will run: this checkout's commit and the HSEMHS and WittBifrostEOS pins of its Manifest."""
function _code_description(package_dir)
    commit=try
        head=strip(read(`git -C $package_dir rev-parse --short HEAD`,String))
        branch=strip(read(`git -C $package_dir rev-parse --abbrev-ref HEAD`,String))
        dirty=isempty(strip(read(`git -C $package_dir status --porcelain --untracked-files=no`,String))) ? "" : ", uncommitted changes"
        "$head ($branch$dirty)"
    catch
        "unknown (not a git checkout)"
    end
    manifest=joinpath(package_dir,"Manifest.toml")
    pins=String[]
    if isfile(manifest)
        deps=get(FFNOInversion.TOML.parsefile(manifest),"deps",Dict())
        for name in ("HSEMHS","WittBifrostEOS")
            entry=get(deps,name,nothing)
            entry===nothing && continue
            rev=get(first(entry),"repo-rev",get(first(entry),"path","?"))
            push!(pins,"$name $(first(rev,min(7,length(rev))))")
        end
    end
    commit,join(pins,", ")
end

_eos_description(model)=model=="nlte" ? "NLTE (HSEMHS eos.model = nlte: hydrogen ionization of Bifrost hion runs)" :
    "LTE (Wittmann)"

"""The configuration as the run will use it: every section with its resolved values."""
function _configuration_details(io,config,run_dir)
    eq=config.equilibrium
    given_atmosphere=config.atmosphere.ne_dataset!==nothing && eq.backend!="density"
    println(io,"  Equilibrium:")
    if given_atmosphere
        println(io,"    given atmosphere: nₑ",config.atmosphere.rho_dataset===nothing ? "" : ", ρ",
            config.atmosphere.hydrogen_populations_dataset===nothing ? "" : ", hydrogen populations"," from the input; no HSEMHS solve")
    end
    println(io,"    backend=",eq.backend," model=",eq.model," mode=",eq.mode," gravity=",eq.gravity_m_s2," m/s²",
        " on_nonconvergence=",eq.on_nonconvergence)
    println(io,"    EOS:            ",_eos_description(eq.eos_model))
    println(io,"    EOS table:      ",_file_description(_run_path(run_dir,eq.eos_table_file)))
    if eq.density!==nothing
        d=eq.density
        println(io,"    density: reference=",d.reference," correction=",d.correction," electron density=",d.electron_density,
            " (rho and ne from the input; P from the EOS table at (T, rho))")
        println(io,"    geometry: anchor=",d.anchor," anchor_value=",something(d.anchor_value,"default")," (",d.anchor_value_source,
            ") reference heights=",d.reference_heights," (",d.reference_heights_source,") chi500=",d.chi500,
            " top column mass=",d.top_column_mass)
    end
    eq.column===nothing || println(io,"    column options: ",_short(eq.column))
    eq.poisson===nothing || println(io,"    poisson options: ",_short(eq.poisson))
    a=config.atmosphere
    println(io,"  Atmosphere input:")
    println(io,"    format=",a.model_format," vertical=",a.vertical_coordinate," (dataset ",a.vertical_dataset,")",
        " time_index=",config.time_index," vz_positive=",config.vz_positive)
    println(io,"    datasets: T=",a.temperature_dataset," vx=",a.vx_dataset," vy=",a.vy_dataset," vz=",a.vz_dataset,
        " B=",_short(a.magnetic_datasets)," vturb=",_short(a.vturb_dataset)," x=",_short(a.x_dataset)," y=",_short(a.y_dataset))
    println(io,"    given: ne=",_short(a.ne_dataset)," rho=",_short(a.rho_dataset)," pgas=",_short(a.pgas_dataset),
        " hydrogen=",_short(a.hydrogen_populations_dataset)," temperature_floor=",a.temperature_floor_k," K")
    println(io,"  Population mesh:")
    mesh=config.population_mesh
    if mesh===nothing
        println(io,"    off: the FFNO sees the native grid")
    else
        kind=!isempty(mesh.heights_m) ? "explicit ($(length(mesh.heights_m)) heights)" : mesh.adaptive ? "adaptive" : "fixed"
        println(io,"    ",kind,": ",round(mesh.bottom_m/1e3;digits=1)," to ",round(mesh.top_m/1e3;digits=1)," km",
            mesh.adaptive ? (mesh.extend ? " (extend = true)" : " (extend = false: within the columns' own heights)") : "")
        if mesh.adaptive
            println(io,"    spacing ",round(mesh.min_spacing_m/1e3;digits=2),"–",round(mesh.max_spacing_m/1e3;digits=2)," km, growth ",
                mesh.growth,"; steps |Δln T| ≤ ",mesh.lnT_step,", |Δlog nₑ| ≤ ",mesh.log_ne_step,", |Δlog ρ| ≤ ",mesh.log_rho_step,
                ", |Δv| ≤ ",mesh.velocity_step_m_s/1e3," km/s")
        else
            println(io,"    spacing ",round(mesh.spacing_m/1e3;digits=2)," km up to ",round(mesh.uniform_top_m/1e3;digits=1),
                " km, stretch ",mesh.stretch,", max ",round(mesh.max_spacing_m/1e3;digits=2)," km")
        end
        println(io,"    below the columns: ∇ = ",mesh.nabla,"; corona ",mesh.corona_temperature_k," K over ",
            round(mesh.corona_transition_m/1e3;digits=1)," km")
        println(io,"    column <-> mesh: ",mesh.interpolation===:cubic ? "natural cubic splines in z" : "linear in z")
    end
    config.given_populations===nothing || println(io,"    given populations: ",_short(config.given_populations))
    println(io,"  Physics:        redistribution=",config.redistribution," stokes=",join(config.stokes.components,","),
        " continuum_populations=",config.continuum_populations," line_center=",config.line_center,
        " ffno_population_limit=",config.ffno_population_limit," ffno_no_inversion=",config.ffno_no_inversion)
    println(io,"  Views:          ",config.multi_camera===nothing ? "normal" : join(config.multi_camera.view_names,", "))
    println(io,"  Grid:           dx=",config.synthesis.dx_m," m dy=",config.synthesis.dy_m," m; ",
        length(config.synthesis.wavelength_m)," wavelengths")
    println(io,"  Observation model: ",_fields(config.observation_model))
    config.observed===nothing || println(io,"  Observed data:  ",_fields(config.observed))
    if config.multi_camera!==nothing
        for d in config.multi_camera.datasets
            println(io,"  Observation ",d["name"],": view=",d["view"]," line=",only(d["lines"])," ",_short(Dict(k=>v for (k,v) in d if
                k in ("weight","spectral_response","spatial","observation"))))
        end
    end
    config.weights===nothing || println(io,"  Weights:        ",_fields(config.weights))
    if !isempty(config.controls)
        c=first(config.controls)
        println(io,"  Controls:       node model ",c.model,c.model===:value ? " (node values are the model, as STiC)" :
            " (corrections to the start atmosphere)",", ",c.interpolation," in depth")
        for c in config.controls
            println(io,"    ",c.variable,": nodes ",_short(c.nodes)," (",c.kind,") on ",c.control_nx,"×",c.control_ny,
                " maps; bounds ",c.lower,"–",c.upper,", scale ",c.scale)
        end
    end
    println(io,"  Solver:         ",nameof(typeof(config.solver)),": ",_fields(config.solver))
    println(io,"  Regularization: ",_short(config.regularization))
    println(io,"  Parallel:       ",_fields(config.parallel))
    println(io,"  Output units:   intensity=",config.outputs.intensity_units," wavelength_frame=",config.outputs.wavelength_frame)
end

"""The service script the GPU launcher will run in the job: the launcher reached, as in the job, through a run project's
`scripts` link (prepare_environment.jl), so a path it derives from its own location is checked where it will be used."""
function _service_script(package_dir)
    mktempdir() do project
        symlink(joinpath(package_dir,"scripts"),joinpath(project,"scripts"))
        launcher=joinpath(project,"scripts","ffno_fsdp_service.sh")
        output=IOBuffer()
        success(pipeline(`bash $launcher --check`;stdout=output,stderr=output)) || throw(ArgumentError(
            "the FFNO service launcher, reached through a run project's scripts link, fails: "*
            strip(String(take!(output)))))
        strip(String(take!(output)))
    end
end

"""`factory_path` empty: the model the configuration describes (`default_model_factory`); else a model factory file."""
function run_submission_preflight(config_path::AbstractString,factory_path::AbstractString,
        run_dir::AbstractString,batch_script::AbstractString;io::IO=stdout)
    run_dir=abspath(run_dir)
    config_path=_required_file("configuration",abspath(config_path))
    factory_path=isempty(factory_path) ? nothing : _required_file("model factory",abspath(factory_path))
    batch_script=_required_file("batch script",abspath(batch_script))
    resources=_batch_resources(batch_script)

    config=cd(run_dir) do
        load_config(config_path)
    end
    atmosphere_path,observation_path,atmosphere_shape=_validate_hdf5_inputs(config,run_dir)
    # its layout and control mapping are checked when the job starts, against the problem it builds
    start_controls=config.initial_controls_checkpoint===nothing ? nothing :
        _required_file("initial controls checkpoint",_run_path(run_dir,config.initial_controls_checkpoint))

    for region in config.regions
        region.psf_file===nothing || _required_file("spectral PSF",_run_path(run_dir,region.psf_file))
        for source in region.sources
            source.mode===:kurucz_lte && _required_file("Kurucz line list",_run_path(run_dir,source.linelist_file))
        end
    end

    if factory_path===nothing
        ffno_lines=ffno_lines_by_region(config)
        _ffno_specs_check(config,ffno_lines)
        factory_assets,generated_factory_assets=_configured_assets(config,ffno_lines)
    else
        included_factory=withenv("FFNOML_RUN_DIR"=>run_dir) do
            cd(run_dir) do
                Base.include(Main,factory_path)
            end
        end
        factory=if included_factory isa NamedTuple && hasproperty(included_factory,:factory)
            included_factory.factory
        else
            included_factory
        end
        factory isa InversionModelFactory || throw(ArgumentError("FFNO_INVERSION_FACTORY has the wrong type"))
        declared_assets=included_factory isa NamedTuple && hasproperty(included_factory,:assets) ?
            included_factory.assets : nothing
        factory_assets=_factory_assets(run_dir,declared_assets)
        declared_generated_assets=included_factory isa NamedTuple &&
            hasproperty(included_factory,:generated_assets) ? included_factory.generated_assets : nothing
        generated_factory_assets=_generated_factory_assets(run_dir,declared_generated_assets)
        ffno_lines=_ffno_lines(config,run_dir,factory.population_levels)
    end
    # given populations ([population.given]) are read in the job: their files must exist now
    if config.given_populations!==nothing
        for (species,file) in sort!(collect(config.given_populations.files);by=string∘first)
            _required_file("given $species populations",file)
        end
        config.given_populations.tau500===nothing || _required_file("given populations' tau500",config.given_populations.tau500)
    end
    # the FFNO service (GPUs) runs when a species is predicted; a factory file says so with FFNO_SERVICE_REQUIRED
    service=factory_path===nothing ? ffno_service_required(config) : factory_service_required()
    _check_layout(resources,config,atmosphere_shape;service)
    service_script=service ? _service_script(dirname(@__DIR__)) : "none (no species is predicted)"

    for output in (config.outputs.synthesis_file,config.outputs.atmosphere_file)
        mkpath(dirname(_run_path(run_dir,output)))
    end

    commit,pins=_code_description(dirname(@__DIR__))
    println(io,"FFNO submission preflight")
    println(io,"  Date:           ",Libc.strftime("%Y-%m-%d %H:%M:%S %Z",time())," on ",gethostname(),", Julia ",VERSION)
    println(io,"  Code:           FFNOInversion ",commit,"; ",pins)
    println(io,"  Run directory:  ",run_dir)
    println(io,"  Configuration:  ",config_path)
    println(io,"  Model factory:  ",factory_path===nothing ? "none: the networks of the configuration's [ffno] tables" : "$factory_path (load OK)")
    if factory_path===nothing
        species=sort!(unique(string(line.species) for line in Iterators.flatten(ffno_lines)))
        given=config.given_populations===nothing ? String[] : sort!(string.(collect(keys(config.given_populations.files))))
        predicted=setdiff(species,given)
        println(io,"  FFNO species:   ",isempty(species) ? "none (no FFNO line)" :
            join(species,", ")*" (predicted: "*(isempty(predicted) ? "none, no service" : join(predicted,", "))*
            (isempty(given) ? "" : "; given: "*join(given,", "))*")")
    end
    if !isempty(factory_assets)
        println(io,"  Model assets:")
        for (label,path) in factory_assets
            println(io,"    ",label,": ",path)
        end
    end
    if !isempty(generated_factory_assets)
        println(io,"  Generated inside allocated job:")
        for (label,path) in generated_factory_assets
            println(io,"    ",label,": ",path)
        end
    end
    # read by submit_slurm.sh, which passes it to the job (FFNO_SERVICE_REQUIRED)
    println(io,"  FFNO service required: ",service ? "yes (GPUs)" : "no (CPUs only)")
    println(io,"  FFNO service:   ",service_script)
    println(io,"  Mode:           ",uppercase(string(config.mode)))
    println(io,"  Atmosphere storage order: ",uppercase(string(config.atmosphere.storage_order)))
    println(io,"  Atmosphere:     ",atmosphere_path," shape=",atmosphere_shape," (z,y,x)")
    println(io,"  Observations:   ",isnothing(observation_path) ? "not required for forward mode" : observation_path)
    println(io,"  Spectral regions:")
    for (index,region) in enumerate(config.regions)
        wavelength=wavelengths(region).*1e10
        sources=join((_source_description(source,run_dir,ffno_lines[index],config.line_center) for source in region.sources),"; ")
        println(io,"    [$index] ",round(first(wavelength),digits=6),"–",round(last(wavelength),digits=6),
            " Å; count=",region.count,"; step=",round(region.step_m*1e10,digits=6)," Å; ",sources)
    end
    _configuration_details(io,config,run_dir)
    start_controls===nothing || println(io,"  Start controls: ",start_controls," (LM checkpoint; its final checkpoint at job start)")
    println(io,"  Outputs:        ",_run_path(run_dir,config.outputs.synthesis_file))
    println(io,"                  ",_run_path(run_dir,config.outputs.atmosphere_file))
    println(io,"  SLURM layout:   nodes=",resources["nodes"]," ranks=",resources["ntasks"],
        " ranks/node=",resources["ntasks-per-node"]," CPUs/rank=",resources["cpus-per-task"],
        " GPUs/node=",resources["gpus"],service ? " FSDP world="*string(parse(Int,resources["nodes"])*parse(Int,resources["gpus"])) : "",
        " walltime=",get(resources,"time","unspecified"))
    println(io,"  Configuration file (verbatim):")
    for line in eachline(config_path)
        println(io,"    | ",line)
    end
    println(io,"Sanity check OK")
    config
end

"""Every species an FFNO line needs has its [ffno] table, and every given species is needed (as the run checks)."""
function _ffno_specs_check(config,ffno_lines)
    species=Set(line.species for line in Iterators.flatten(ffno_lines))
    for name in sort!(collect(species);by=string)
        haskey(config.models.ffno,name) || throw(ArgumentError(
            "an FFNO line needs $name populations: add [ffno.$name] (checkpoint, atom) to the configuration"))
    end
    config.given_populations===nothing && return nothing
    for name in keys(config.given_populations.files)
        name in species || throw(ArgumentError("population.given.files.$name: the run's lines need no $name populations; remove the file"))
    end
    nothing
end

function main(args=ARGS)
    length(args)==4 || error("usage: preflight_inversion.jl CONFIG.toml MODEL_FACTORY.jl|\"\" RUN_DIR BATCH_SCRIPT")
    try
        run_submission_preflight(args...)
    catch exception
        println(stderr,"Sanity check FAILED: ",sprint(showerror,exception))
        return 2
    end
    0
end

if abspath(PROGRAM_FILE)==@__FILE__
    exit(main())
end
