"""Canonical two-file scientific input after selecting one time plane."""
struct InversionInputBundle{A,O}
    atmosphere::A
    observation::O
end

"""Application factory kept separate from the two scientific input files.

`population_levels` is an integer or species-to-level dictionary. `build_model`
is called on every rank as
`build_model(config, distributed, workspace, context)` and returns a
`HybridForwardModel` whose `equilibrium` is a prepared backend
(`prepare_equilibrium(config, distributed, context)`); the pressure boundary is
part of the HSEMHS configuration, not an input field.
Production FFNO models are constructed collectively with
`launch_fsdp_population_models`; the persistent multi-GPU FSDP service is
launched only by MPI rank 0.
"""
struct InversionModelFactory{L,B}
    population_levels::L
    build_model::B
end

struct InversionRunResult{S,Y,A,P,O,V,W}
    solver::S
    synthesis::Y
    atmosphere::A
    populations::P
    objective::O
    provenance::V
    views::W         # `_gather_views`: every view's spectra and the inclined views' ray atmospheres, or nothing
end
InversionRunResult(solver,synthesis,atmosphere,populations,objective,provenance)=
    InversionRunResult(solver,synthesis,atmosphere,populations,objective,provenance,nothing)

function _read_dataset(file,path)
    haskey(file,path) || throw(ArgumentError("HDF5 dataset not found: $path"))
    read(file[path])
end

function _time_slice(value,time_index,without_time_ndims,name)
    if ndims(value)==without_time_ndims
        return Array(value)
    elseif ndims(value)==without_time_ndims+1
        1<=time_index<=size(value,1) || throw(ArgumentError(
            "$name time index $time_index is outside 1:$(size(value,1))"))
        return Array(selectdim(value,1,time_index))
    end
    throw(DimensionMismatch("$name needs $without_time_ndims dimensions, optionally preceded by time"))
end

function _from_atmosphere_storage(value,storage_order::Symbol)
    storage_order===:julia && return value
    storage_order===:python || throw(ArgumentError("unsupported atmosphere storage order: $storage_order"))
    ndims(value)<=1 ? value : permutedims(value,reverse(1:ndims(value)))
end

_zyx_to_zxy(value)=permutedims(value,(1,3,2))

"""x and y [m]: the explicit coordinate datasets (origin preserved, uniform and
increasing, consistent with the configured spacing) or `(0:n-1)*dx`."""
function _horizontal_axes(::Type{T},file,config,nx,ny) where T
    if config.atmosphere.x_dataset===nothing
        return T.(0:nx-1).*config.synthesis.dx_m,T.(0:ny-1).*config.synthesis.dy_m
    end
    axes=map(((config.atmosphere.x_dataset,nx,config.synthesis.dx_m),(config.atmosphere.y_dataset,ny,config.synthesis.dy_m))) do (name,n,d)
        values=vec(_read_dataset(file,name))
        length(values)==n || throw(DimensionMismatch("$name has $(length(values)) points; the atmosphere has $n"))
        spacing=_uniform_axis_spacing(values,name)
        spacing===nothing || abs(spacing-d)<=1e-9*abs(d) || throw(ArgumentError(
            "$name spacing $spacing differs from the configured $d"))
        T.(values)
    end
    axes[1],axes[2]
end
_syx_to_xys(value)=permutedims(value,(2,1))
_slyx_to_lsxy(value)=permutedims(value,(2,1,4,3))

"""Dex to add to a log10 column-mass dataset to reach kg m^-2: SI unless its `units` attribute (of m) says g cm^-2
(1 g cm^-2 = 10 kg m^-2), as HSEMHS `read_log10m`. An unknown unit is an error: a wrong factor would silently scale every pressure."""
function _log10m_si_offset(dataset)
    a=HDF5.attributes(dataset)
    units=haskey(a,"units") ? String(read(a["units"])) : "kg m-2"
    units in ("kg m-2","kg/m2","kg/m^2","kg m^-2") && return 0.0
    units in ("g cm-2","g/cm2","g/cm^2","g cm^-2") && return 1.0
    throw(ArgumentError("log10m: unknown units \"$units\" (kg m-2 or g cm-2)"))
end

"""Output dataset of a native vertical axis."""
_native_axis_dataset(kind)=kind===:z_m ? "z_m" : kind===:log10m ? "log10m" : "logtau_500"

"""The written wavelength axis [m] of the air grid `air_m`: a label only, the synthesis is on the vacuum grid in either frame."""
_output_wavelength(air_m,frame)=frame===:vacuum ? _air_to_vacuum_nm.(air_m.*1e9).*1e-9 : air_m

"""Read the configured observation and initial-atmosphere HDF5 files.

Logical file axes follow the user contract: atmosphere `(time,z,y,x)` and
observation `(time,Stokes,wavelength,y,x)`. With `storage_order=:python`, the
HDF5.jl-visible atmosphere dimensions are reversed before this contract is
applied. Internal axes are `(z,x,y)` and `(wavelength,Stokes,x,y)`.
"""
function read_inversion_inputs(config::RunConfig{T}) where T
    model_format=config.atmosphere.model_format
    atmosphere_data=model_format===:iris ? (atmosphere=read_iris_atmosphere(config),) : model_format===:multi3d ? (atmosphere=read_multi3d_atmosphere(config),) : h5open(config.atmosphere.file,"r") do file
        storage_order=config.atmosphere.storage_order; kind=config.atmosphere.vertical_coordinate
        vertical_raw=_from_atmosphere_storage(
            _read_dataset(file,config.atmosphere.vertical_dataset),storage_order)
        vertical=ndims(vertical_raw)==1 ? vec(vertical_raw) :
            vec(_time_slice(vertical_raw,config.time_index,1,string(config.atmosphere.vertical_dataset)))
        kind===:log10m && (vertical=vertical.+_log10m_si_offset(file[config.atmosphere.vertical_dataset]))
        temperature=_zyx_to_zxy(_time_slice(_from_atmosphere_storage(
            _read_dataset(file,config.atmosphere.temperature_dataset),storage_order),
            config.time_index,3,"temperature"))
        vx=_zyx_to_zxy(_time_slice(_from_atmosphere_storage(
            _read_dataset(file,config.atmosphere.vx_dataset),storage_order),config.time_index,3,"vx"))
        vy=_zyx_to_zxy(_time_slice(_from_atmosphere_storage(
            _read_dataset(file,config.atmosphere.vy_dataset),storage_order),config.time_index,3,"vy"))
        vz=_zyx_to_zxy(_time_slice(_from_atmosphere_storage(
            _read_dataset(file,config.atmosphere.vz_dataset),storage_order),config.time_index,3,"vz"))
        size(temperature)==size(vx)==size(vy)==size(vz) || throw(DimensionMismatch(
            "initial-atmosphere parameter arrays differ"))
        nz,nx,ny=size(temperature); length(vertical)==nz || throw(DimensionMismatch(
            "vertical axis $(config.atmosphere.vertical_dataset) has $(length(vertical)) levels; the atmosphere has $nz"))
        magnetic=if config.atmosphere.magnetic_datasets===nothing
            nothing
        else
            names=config.atmosphere.magnetic_datasets
            arrays=map(name->T.(_zyx_to_zxy(_time_slice(_from_atmosphere_storage(
                _read_dataset(file,name),storage_order),
                config.time_index,3,"magnetic field"))),names)
            MagneticField3D(arrays...)
        end
        x,y=_horizontal_axes(T,file,config,nx,ny)
        vturb=config.atmosphere.vturb_dataset===nothing ? zeros(T,nz,nx,ny) :
            T.(_zyx_to_zxy(_time_slice(_from_atmosphere_storage(
                _read_dataset(file,config.atmosphere.vturb_dataset),storage_order),
                config.time_index,3,"vturb")))
        ne=config.atmosphere.ne_dataset===nothing ? nothing : T.(_zyx_to_zxy(_time_slice(_from_atmosphere_storage(
            _read_dataset(file,config.atmosphere.ne_dataset),storage_order),config.time_index,3,"electron density")))
        ne===nothing || (size(ne)==(nz,nx,ny) && all(>(0),ne)) || throw(ArgumentError(
            "electron density $(config.atmosphere.ne_dataset) must have the atmosphere's shape and be positive"))
        # (level, z, y, x) in the file, as written to the output's populations
        hydrogen=config.atmosphere.hydrogen_populations_dataset===nothing ? nothing : T.(permutedims(_time_slice(_from_atmosphere_storage(
            _read_dataset(file,config.atmosphere.hydrogen_populations_dataset),storage_order),config.time_index,4,"hydrogen populations"),(2,4,3,1)))
        rho=config.atmosphere.rho_dataset===nothing ? nothing : T.(_zyx_to_zxy(_time_slice(_from_atmosphere_storage(
            _read_dataset(file,config.atmosphere.rho_dataset),storage_order),config.time_index,3,"mass density")))
        rho===nothing || (size(rho)==(nz,nx,ny) && all(>(0),rho)) || throw(ArgumentError(
            "mass density $(config.atmosphere.rho_dataset) must have the atmosphere's shape and be positive"))
        pgas=config.atmosphere.pgas_dataset===nothing ? nothing : T.(_zyx_to_zxy(_time_slice(_from_atmosphere_storage(
            _read_dataset(file,config.atmosphere.pgas_dataset),storage_order),config.time_index,3,"gas pressure")))
        pgas===nothing || (size(pgas)==(nz,nx,ny) && all(>(0),pgas)) || throw(ArgumentError(
            "gas pressure $(config.atmosphere.pgas_dataset) must have the atmosphere's shape and be positive"))
        config.vz_positive===:down && (vz=-vz)   # the file's vz sign; nothing else differs
        # canonical order is top first; reverse the axis and every 3-D field together
        bottom_first=kind===:z_m ? vertical[1]<vertical[end] : vertical[1]>vertical[end]
        flip(a)=bottom_first ? reverse(a;dims=1) : a
        bottom_first && (vertical=reverse(vertical))
        haskey(HDF5.attributes(file),"view_mu") && Float64(read(HDF5.attributes(file)["view_mu"]))!=1 && throw(ArgumentError(
            "$(config.atmosphere.file) holds an atmosphere along the line of sight of a view with mu = "*
            "$(read(HDF5.attributes(file)["view_mu"])); the input is always vertical columns (views are [[views]])"))
        grid=Grid3D(VerticalAxis(kind,T.(vertical)),x,y)
        magnetic=magnetic===nothing ? nothing : MagneticField3D(flip(magnetic.Bx),flip(magnetic.By),flip(magnetic.Bz))
        # a native height axis is also the atmosphere's (column-independent) z field
        column_heights=config.atmosphere.column_z_dataset!==nothing
        zfield=column_heights ? flip(T.(_zyx_to_zxy(_time_slice(_from_atmosphere_storage(
            _read_dataset(file,config.atmosphere.column_z_dataset),storage_order),config.time_index,3,"column heights")))) :
            kind===:z_m ? repeat(reshape(T.(vertical),:,1,1),1,nx,ny) : nothing
        atmosphere=Atmosphere3D(grid,flip(T.(temperature)),flip(T.(vx)),flip(T.(vy)),flip(T.(vz)),flip(vturb);
            magnetic_field=magnetic,z=zfield,ne=ne===nothing ? nothing : flip(ne),column_heights=column_heights)
        check_coordinate_consistency(atmosphere)
        config.equilibrium.backend=="given" && set_given_inputs!(atmosphere;rho=rho===nothing ? nothing : flip(rho),
            pgas=pgas===nothing ? nothing : flip(pgas),hydrogen=hydrogen===nothing ? nothing : flip(hydrogen))
        (atmosphere=atmosphere,)
    end
    config.mode===:forward && return InversionInputBundle(atmosphere_data.atmosphere,nothing)
    if config.multi_camera!==nothing && !isempty(config.multi_camera.datasets)
        return InversionInputBundle(atmosphere_data.atmosphere,_read_camera_observations(config))
    end
    observation=h5open(config.observed.file,"r") do file
        intensity=T.(_slyx_to_lsxy(_time_slice(_read_dataset(file,config.observed.intensity_dataset),
            config.time_index,4,"observed intensity")))
        sigma=T.(_slyx_to_lsxy(_time_slice(_read_dataset(file,config.observed.sigma_dataset),
            config.time_index,4,"observed sigma")))
        wavelength_weights=T.(_time_slice(_read_dataset(file,config.weights.wavelength_dataset),
            config.time_index,2,"wavelength weights"))
        spatial_weights=T.(_syx_to_xys(_time_slice(_read_dataset(file,config.weights.spatial_dataset),
            config.time_index,2,"spatial weights")))
        size(intensity)==size(sigma) || throw(DimensionMismatch("intensity and sigma shapes differ"))
        size(intensity,1)==length(config.synthesis.wavelength_m) || throw(DimensionMismatch(
            "observed wavelength count differs from configured synthesis grid"))
        size(intensity,2)==length(config.stokes.components) || throw(DimensionMismatch(
            "observed Stokes count differs from configuration"))
        # the file holds [outputs] intensity_units divided by the region normalization; the objective works in the
        # synthesis unit (chi-square is the same in either, sigma scales with the intensity)
        scale=T.(output_intensity_scale(config.regions,config.outputs.intensity_units))
        intensity=intensity./scale; sigma=sigma./scale
        weights=build_inversion_weights(wavelength_weights,spatial_weights)
        size(weights)==size(intensity) || throw(DimensionMismatch(
            "wavelength/spatial weights do not span the observed cube"))
        ObservationCube(SpectralCube(intensity,T.(config.synthesis.wavelength_m),config.stokes),sigma,weights)
    end
    size(observation.spectrum.data)[3:4]==size(atmosphere_data.atmosphere.temperature)[2:3] ||
        throw(DimensionMismatch("observation and initial atmosphere spatial grids differ"))
    InversionInputBundle(atmosphere_data.atmosphere,observation)
end

function _with_time_zyx(value)
    zyx=permutedims(value,(1,3,2)); reshape(zyx,(1,size(zyx)...))
end

function _with_time_slyx(value)
    slyx=permutedims(value,(2,1,4,3)); reshape(slyx,(1,size(slyx)...))
end

"""View attributes of an output, with the sign of its `vz`."""
function _output_view_attributes(config,view,columns)
    attrs=view_attributes(view,columns)
    attrs["vz_positive"]=String(config.vz_positive)
    attrs
end

"""The synthesis's provenance capabilities: "intensity" for the scalar Stokes I, else the Stokes components and the
formal solver."""
_synthesis_capabilities(config)=config.stokes.components==(:I,) && config.formal_solver isa ScalarFormalSolver ?
    ["intensity"] : ["stokes="*join(config.stokes.components,","),"formal_solver="*_formal_solver_name(config.formal_solver)]

"""Write exactly the configured synthesis and atmosphere products on rank 0, with `vz` in the input's sign. The normal
view (the vertical columns) is at the root of both files when it is written (`MultiCameraConfig.normal_output`); each
inclined view is in `views/<name>`, each camera dataset in `datasets/<name>` of the synthesis file."""
function write_inversion_outputs(config::RunConfig,result::InversionRunResult)
    result.synthesis===nothing && return nothing
    mkpath(dirname(abspath(config.outputs.synthesis_file)))
    mkpath(dirname(abspath(config.outputs.atmosphere_file)))
    mc=config.multi_camera;normal=mc===nothing || mc.normal_output
    h5open(config.outputs.synthesis_file,"w") do file
        if normal
            # every Stokes parameter in the configured per-frequency unit, divided by its region's normalization; with
            # datasets the observation is the cameras', so the normal view is its intrinsic spectra
            nλ=length(config.synthesis.wavelength_m)
            spectra=has_datasets(mc) ? result.views.intrinsic.data[1:nλ,:,:,:] : result.synthesis.data
            scale=output_intensity_scale(config.regions,config.outputs.intensity_units)
            length(scale)==size(spectra,1) || throw(DimensionMismatch("synthesis and region grids differ"))
            file["intensity"]=_with_time_slyx(spectra.*scale)
            attributes(file["intensity"])["units"]=first(INTENSITY_UNITS[config.outputs.intensity_units])
            attributes(file["intensity"])["normalization"]="divided by the region normalization (dataset normalization)"
            file["normalization"]=reduce(vcat,[fill(region.normalization,region.count) for region in config.regions])
            file["wavelength_m"]=_output_wavelength(config.synthesis.wavelength_m,config.outputs.wavelength_frame)
            for (key,value) in _output_view_attributes(config,ViewGeometry(),"vertical"); attributes(file)[key]=value; end
        end
        attributes(file)["normal_view_written"]=Int(normal)
        mc===nothing || (attributes(file)["views"]=join(mc.view_names,","))
        _write_view_spectra(file,config,result)
        has_datasets(mc) && _write_camera_datasets(file,config,result)
        if result.objective!==nothing
            file["objective_total"]=result.objective.components.total
            file["objective_data"]=result.objective.components.data
            file["objective_regularization"]=result.objective.components.regularization
        end
        attributes(file)["execution_mode"]=string(config.mode)
        attributes(file)["provenance_toml"]=sprint(io->TOML.print(io,result.provenance;sorted=true))
        attributes(file)["axis_order"]="time,stokes,wavelength,y,x"
        attributes(file)["stokes"]=join(config.stokes.components,",")          # the Stokes axis, in order
        attributes(file)["formal_solver"]=_formal_solver_name(config.formal_solver)
        attributes(file)["wavelength_frame"]=string(config.outputs.wavelength_frame)
        attributes(file)["ffno_population_limit"]=config.ffno_population_limit
        attributes(file)["ffno_no_inversion"]=Int(config.ffno_no_inversion)
    end
    atmosphere=result.atmosphere
    h5open(config.outputs.atmosphere_file,"w") do file
        kind=vertical_coordinate(atmosphere.grid)
        file["x_m"]=atmosphere.grid.x; file["y_m"]=atmosphere.grid.y
        attributes(file)["normal_view_written"]=Int(normal)
        _write_view_atmospheres(file,config,result)
        normal && _write_normal_atmosphere(file,config,result)
        # spherical views: where on the Sun the columns stand, so that the output can start the next run
        if has_spherical_views(mc)
            write_spherical_box!(file,first(d for d in result.views.observation.datasets if d isa SphericalCameraDataset).view.box)
        end
        attributes(file)["execution_mode"]=string(config.mode)
        attributes(file)["provenance_toml"]=sprint(io->TOML.print(io,result.provenance;sorted=true))
        if result.solver!==nothing
            attributes(file)["solver_method"]=result.solver isa LMInversionResult ? "lm" :
                result.solver isa LBFGSInversionResult ? "lbfgs" : "prototype_pattern_search"
            attributes(file)["solver_termination"]=hasproperty(result.solver.state,:termination) ?
                string(result.solver.state.termination) : (result.solver.state.converged ? "converged" : "maximum_iterations")
        end
    end
    (synthesis=config.outputs.synthesis_file,atmosphere=config.outputs.atmosphere_file)
end

"""The normal view's atmosphere: the vertical columns, the root of the atmosphere file."""
function _write_normal_atmosphere(file,config,result)
    atmosphere=result.atmosphere;kind=vertical_coordinate(atmosphere.grid)
    attributes(file)["column_heights"]=Int(atmosphere.column_heights)
    file[_native_axis_dataset(kind)]=native_depth(atmosphere.grid)
    for name in (:temperature,:vx,:vy,:vz,:vturb,:pgas,:rho,:ne,:z,:logtau500,:chi500,:h_neutral,:h_proton)
        value=getfield(atmosphere,name)
        value===nothing || (file[string(name)]=_with_time_zyx(name===:vz && config.vz_positive===:down ? -value : value))
    end
    if atmosphere.magnetic_field!==nothing
        for name in (:Bx,:By,:Bz)
            file[string(name)]=_with_time_zyx(getfield(atmosphere.magnetic_field,name))
        end
    end
    if result.populations isa AbstractDict
        group=create_group(file,"populations")
        for (species,value) in result.populations
            group[string(species)]=permutedims(value,(4,1,3,2))
        end
    elseif result.populations!==nothing
        file["populations"]=permutedims(result.populations,(4,1,3,2))
    end
    if config.equilibrium.backend=="given"
        file["column_mass"]=_with_time_zyx(given_column_mass(atmosphere,config.equilibrium.gravity_m_s2))
        attributes(file["column_mass"])["units"]="kg m^-2"
    end
    attributes(file)["axis_order"]="time,z,y,x; populations=level,z,y,x"
    attributes(file)["vertical_coordinate"]=string(kind)
    attributes(file)["vertical_unit"]=vertical_unit(kind)
    attributes(file)["vertical_order"]="top_first"
    attributes(file)["native_axis_dataset"]=_native_axis_dataset(kind)
    for (key,value) in _output_view_attributes(config,ViewGeometry(),"vertical")
        attributes(file)[key]=value
    end
    nothing
end

_factory_levels(factory::InversionModelFactory,config)=factory.population_levels isa Function ?
    factory.population_levels(config) : factory.population_levels

_is_fsdp_population_backend(model)=false
# given populations ([population.given], forward only) stand in for the service's species
_is_fsdp_population_backend(model::RootDistributedPopulationModel)=
    _unwrap_population_model(model.root_model) isa Union{FSDPFFNOModel,GivenPopulationModel}
_is_fsdp_population_backend(model::CompositeDistributedPopulationModel)=
    !isempty(model.models) && all(_is_fsdp_population_backend,values(model.models))

function _require_production_population_backend(model,context)
    local_valid=if isroot(context)
        _is_fsdp_population_backend(model) ? 1 : 0
    else
        # RootDistributedPopulationModel intentionally contains `nothing` away
        # from the Julia launcher rank, so rank 0 is authoritative for the
        # service handle and broadcasts the validation decision.
        0
    end
    valid=mpi_broadcast(isroot(context) ? local_valid : nothing,context)
    valid==1 || throw(ArgumentError(
        "run_inversion! requires the persistent multi-GPU FSDP population service; " *
        "construct it collectively with launch_fsdp_population_models"))
    nothing
end

function _gather_populations(populations,distributed,context)
    grid=distributed.global_grid; tile=distributed.tile; nz=nlevels(grid)
    nx=length(grid.x); ny=length(grid.y)
    gather_one(value,tag)=begin
        packed=permutedims(value,(1,4,2,3))
        global_packed=gather_field(_field(packed,tile,(nz,size(value,4),nx,ny)),context;tag=tag)
        isroot(context) ? permutedims(global_packed,(1,3,4,2)) : nothing
    end
    if populations isa AbstractDict
        gathered=Dict{Symbol,Any}()
        for (offset,species) in enumerate(sort!(collect(keys(populations));by=string))
            value=gather_one(populations[species],780+offset)
            isroot(context) && (gathered[species]=value)
        end
        return isroot(context) ? gathered : nothing
    end
    gather_one(populations,779)
end

"""Execute the sole MPI/hybrid two-input/two-output inversion route.

`restart=true` (or `solver.resume`) continues from the solver checkpoint; `finish=true`
does not iterate: it restores the selected solver's checkpoint and writes the outputs of its
parameters (a run that was stopped by the time limit before it wrote them).
"""
function run_inversion!(config::RunConfig,root_inputs,
        factory::InversionModelFactory,context::ParallelContext;
        gradient_backend::AbstractObjectiveGradient=HybridAdjointObjectiveGradient(),restart=false,finish=false)
    config.mode===:forward && (restart || finish) && throw(ArgumentError("forward mode does not accept optimizer restart"))
    metadata=mpi_broadcast(if isroot(context)
        root_inputs isa InversionInputBundle || throw(ArgumentError("rank 0 must provide InversionInputBundle"))
        (atmosphere_shape=size(root_inputs.atmosphere.temperature),
            observation_shape=config.mode===:forward || (config.multi_camera!==nothing && !isempty(config.multi_camera.datasets)) ? nothing : size(root_inputs.observation.spectrum.data),
            reference_id=_atmosphere_reference_id(root_inputs.atmosphere))
    else nothing end,context)
    distributed=_run_phase(context,"distribute") do
        distribute_atmosphere(Float64,isroot(context) ? root_inputs.atmosphere : nothing,context)
    end
    levels=_factory_levels(factory,config)
    workspace,given,model=_run_phase(context,"model") do
        workspace=HybridForwardWorkspace(Float64,distributed,config.synthesis.wavelength_m,config.stokes,levels)
        given=prepare_given_populations(config,isroot(context) ? root_inputs.atmosphere : nothing,levels,context)
        workspace,given,Base.ScopedValues.with(()->factory.build_model(config,distributed,workspace,context),GIVEN_POPULATIONS=>given)
    end
    model isa HybridForwardModel || throw(ArgumentError("model factory must return HybridForwardModel"))
    try
        model,workspace,root_inputs=_run_phase(context,"views") do
            _prepare_multi_camera(config,model,workspace,distributed,root_inputs,context)
        end
        _require_production_population_backend(model.populations,context)
        if given!==nothing
            used=mpi_broadcast(isroot(context) ? _given_in_use(model.populations,given) : nothing,context)
            used || throw(ArgumentError("[population.given]: the model factory did not use the given populations of "*
                "$(join(given.species,", ")); build its populations with launch_fsdp_population_models"))
        end
        if config.mode===:forward
            _log_section(context,"Forward model")
            result=_run_phase(()->forward!(workspace,model,distributed,context;reuse_prepared=true),context,"forward")
            result.valid || throw(ArgumentError(result.reason===:nonfinite_features ?
                "the FFNO input of this atmosphere holds NaN or Inf" :
                "equilibrium reconstruction failed: $(result.equilibrium.reason); "*join(result.equilibrium.messages,"; ")))
            provenance=parallel_provenance(context,distributed.tile;capabilities=vcat(_synthesis_capabilities(config),["non_prd","forward","fsdp_distributed_h_slab"]))
            _equilibrium_provenance!(provenance,model,result.equilibrium)
            _population_service_provenance!(provenance,model.populations)
            given===nothing || provenance===nothing || (provenance["given_populations"]=given.provenance)
            gathered=_run_phase(context,"gather") do
                InversionRunResult(nothing,gather_spectrum(workspace.output,distributed,context),
                    gather_atmosphere(distributed,context),_gather_populations(workspace.populations,distributed,context),
                    nothing,provenance,_gather_views(config,model,workspace,distributed,context))
            end
            log_memory(context,model.populations); _end_log_section()
            return gathered
        end
        local_observation,layout,problem=_run_phase(context,"problem") do
            local_observation=distribute_observation(Float64,isroot(context) ? root_inputs.observation : nothing,
                model.observation isa CameraObservation ? model.observation.packed_shape : metadata.observation_shape,
                workspace.output.wavelength_m,config.stokes,context)
            layout=mpi_broadcast(isroot(context) ? hold_uncovered_controls(build_control_layout(root_inputs.atmosphere,
                config.controls),model,context) : nothing,context)
            problem=DistributedInversionProblem(model,workspace,distributed,local_observation,
                config.regularization,config.synthesis.dx_m,config.synthesis.dy_m,context;
                control_layout=_node_model(config.controls)===:value ? nothing : layout,reference_id=metadata.reference_id)
            local_observation,layout,problem
        end
        solver=_run_phase(context,"solve") do
            if config.solver isa LBFGSSolverOptions
                resume=finish || restart || _resume_requested(config.solver,context)
                lbfgs_invert!(problem,layout,gradient_backend,context;options=config.solver,restart=resume,iterate=!finish)
            elseif config.solver isa LMSolverOptions
                resume=finish || restart || _resume_requested(config.solver,context)
                source=config.initial_controls_checkpoint
                resume && source!==nothing && _log_line(context,"LM resumes its own checkpoint: initial_controls_checkpoint $source is not used")
                initial=resume || source===nothing ? initial_parameters(layout) : _lm_initial_controls(source,layout,problem,context)
                lm_invert!(problem,layout,context;initial,options=config.solver,restart=resume,iterate=!finish)
            else
                finish && throw(ArgumentError("finishing from a checkpoint needs solver.method = \"lbfgs\""))
                restart ? prototype_invert!(problem,layout,context;options=config.solver,restart=true) :
                    prototype_invert!(problem,layout,context;options=config.solver)
            end
        end
        final_parameters=solver.state.parameters
        _log_section(context,"Final evaluation (the outputs)")
        # the solver usually leaves the workspace at its final parameters: no second forward run
        held=last_evaluation(problem,final_parameters)
        held===nothing || _log_line(context,"FORWARD event=reuse_evaluation (the workspace holds the final parameters)")
        objective=held===nothing ? _run_phase(()->evaluate_objective!(problem,layout,final_parameters,context),context,"final") : held
        _forward_stage(context,"final total=$(objective.components.total) data=$(objective.components.data) "*
            "regularization=$(objective.components.regularization)")
        synthesis,atmosphere,populations=_run_phase(context,"gather") do
            gather_spectrum(workspace.output,distributed,context),gather_atmosphere(distributed,context),
                _gather_populations(workspace.populations,distributed,context)
        end
        solver_capabilities=config.solver isa LMSolverOptions ? ["analytic_jacobian","lm"] : ["matrix_free_vjp","lbfgs"]
        provenance=parallel_provenance(context,distributed.tile;capabilities=vcat(_synthesis_capabilities(config),["non_prd",
            "fsdp_distributed_h_slab"],solver_capabilities))
        _equilibrium_provenance!(provenance,model,objective.equilibrium)
        _population_service_provenance!(provenance,model.populations)
        _end_log_section()
        views=_run_phase(()->_gather_views(config,model,workspace,distributed,context),context,"gather views")
        InversionRunResult(solver,synthesis,atmosphere,populations,objective,provenance,views)
    catch exception
        abort_on_rank_failure(exception,catch_backtrace(),context)
        rethrow()
    finally
        close_model_resources!(model.populations,model.equilibrium,context)
    end
end

"""Close the population model and the equilibrium backend, always attempting both.

Collective. A failure in either is logged and returned instead of thrown, so calling
this while handling an exception (`catch; close_model_resources!(...); rethrow(); end`)
keeps that exception as the one reported.
"""
function close_model_resources!(populations,equilibrium,context)
    failures=Any[]
    for (label,close!) in (("population model",() -> close_distributed_population_model!(populations,context)),
                           ("equilibrium backend",() -> close_equilibrium!(equilibrium)))
        try
            close!()
        catch exception
            push!(failures,exception)
            @error "closing the $label failed" exception=(exception,catch_backtrace())
        end
    end
    failures
end

"""Record the equilibrium backend, mode, EOS provenance and final status (root only: other ranks have no provenance)."""
_equilibrium_provenance!(::Nothing,model,outcome)=nothing
function _equilibrium_provenance!(provenance,model,outcome)
    backend=model.equilibrium
    entry=Dict{String,Any}("backend"=>string(nameof(typeof(backend))))
    hasproperty(backend,:provenance) && merge!(entry,backend.provenance)
    if outcome isa EquilibriumOutcome
        entry["requested_model"]=string(outcome.requested_model); entry["effective_mode"]=string(outcome.effective_mode)
        entry["final_reason"]=string(outcome.reason); entry["final_valid"]=outcome.valid; entry["final_steps"]=outcome.steps
    end
    provenance["equilibrium"]=entry
    provenance
end

function _population_service_provenance!(provenance,populations)
    provenance===nothing && return nothing
    service=population_service(populations)
    service===nothing && return provenance
    provenance["population_service_backend"]=String(service.backend)
    provenance["population_service_devices"]=service.world_size
    provenance
end

"""Give an L-BFGS run the job's end time (`FFNO_JOB_END_EPOCH`, set by the batch script) as its deadline,
unless the configuration sets `solver.deadline` itself."""
function _with_job_deadline(config::RunConfig,environment=ENV)
    solver=config.solver
    solver isa Union{LBFGSSolverOptions,LMSolverOptions} && isinf(solver.deadline) || return config
    raw=strip(get(environment,"FFNO_JOB_END_EPOCH",""))
    isempty(raw) && return config
    deadline=tryparse(Float64,raw)
    deadline===nothing && throw(ArgumentError("FFNO_JOB_END_EPOCH must be a unix time, got \"$raw\""))
    RunConfig((name===:solver ? _with_options(solver;deadline=deadline) : getfield(config,name)
        for name in fieldnames(RunConfig))...)
end

"""A run the batch script restarted in its allocation (`FFNO_INITIAL_CONTROLS_CHECKPOINT`): a fresh LM run from that
checkpoint's controls, as `[inputs] initial_controls_checkpoint` gives, never a resume. `FFNO_RESTART_FILE` (the file
the batch script watches) replaces the LM `solver.restart_file`."""
function _with_restart_segment(config::RunConfig,environment=ENV)
    solver=config.solver; file=strip(get(environment,"FFNO_RESTART_FILE",""))
    source=strip(get(environment,"FFNO_INITIAL_CONTROLS_CHECKPOINT",""))
    solver isa LMSolverOptions && !isempty(file) && (solver=_with_options(solver;restart_file=String(file)))
    if !isempty(source)
        solver isa LMSolverOptions || throw(ArgumentError("FFNO_INITIAL_CONTROLS_CHECKPOINT needs an LM inversion (solver.method = \"lm\")"))
        solver=_with_options(solver;resume=:never)
    end
    solver isa LMSolverOptions && _validate(solver)
    RunConfig((name===:solver ? solver : name===:initial_controls_checkpoint && !isempty(source) ? String(source) :
        getfield(config,name) for name in fieldnames(RunConfig))...)
end

function run_inversion_files!(config_path::AbstractString,factory::InversionModelFactory;
        gradient_backend::AbstractObjectiveGradient=HybridAdjointObjectiveGradient(),restart=false,finish=false)
    Base.cumulative_compile_timing(true)         # the compile time of each RUN phase
    config=_with_restart_segment(_with_job_deadline(load_config(config_path))); context=initialize_parallel(options=config.parallel)
    try
        inputs=_run_phase(()->isroot(context) ? read_inversion_inputs(config) : nothing,context,"read")
        result=run_inversion!(config,inputs,factory,context;gradient_backend=gradient_backend,restart=restart,finish=finish)
        started=time(); compiled=Base.cumulative_compile_time_ns()[1]
        if isroot(context)
            result.provenance["configuration_hash"]=bytes2hex(open(SHA.sha256,config_path))
            result.provenance["reference_atmosphere_sha256"]=_atmosphere_reference_id(inputs.atmosphere)
            result.provenance["execution_mode"]=string(config.mode)
            result.provenance["control_mapping"]=config.mode===:forward ? "none" : "starting_atmosphere_plus_node_corrections"
            write_inversion_outputs(config,result)
            _log_line(context,"RUN phase=write seconds=$(round(time()-started;digits=2)) "*
                "compile=$(round((Base.cumulative_compile_time_ns()[1]-compiled)/1e9;digits=2))s (rank 0)")
        end
        result
    finally
        finalize_parallel!(context)
    end
end

# Hash the full independent input fields in canonical order without another
# full-domain copy. The ID is independent of the MPI decomposition.
"""The controls' node model: `:value` (no reference atmosphere, `apply_control_maps!` writes the expanded nodes) or `:correction`."""
_node_model(controls)=only(unique(getfield.(controls,:model)))

function _atmosphere_reference_id(atmosphere)
    hash=SHA.SHA2_256_CTX()
    SHA.update!(hash,codeunits(string(vertical_coordinate(atmosphere.grid))))
    for value in (native_depth(atmosphere.grid),atmosphere.grid.x,atmosphere.grid.y,
            atmosphere.temperature,atmosphere.vx,atmosphere.vy,atmosphere.vz,atmosphere.vturb)
        SHA.update!(hash,codeunits(string(size(value))))
        SHA.update!(hash,reinterpret(UInt8,vec(value)))
    end
    if atmosphere.magnetic_field!==nothing
        for name in (:Bx,:By,:Bz)
            SHA.update!(hash,reinterpret(UInt8,vec(getfield(atmosphere.magnetic_field,name))))
        end
    end
    bytes2hex(SHA.digest!(hash))
end
