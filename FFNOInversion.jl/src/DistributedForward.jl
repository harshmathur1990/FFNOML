"""Rank-owned atmosphere together with its immutable global coordinate metadata."""
struct DistributedAtmosphere{T<:AbstractFloat,A<:Atmosphere3D{T}}
    local_atmosphere::A
    global_grid::Grid3D{T}
    tile::Tile2D
end

_field(a,tile,global_shape) = DistributedField(a,global_shape,tile)

function distribute_atmosphere(::Type{T},root_atmosphere,context::ParallelContext) where T<:AbstractFloat
    metadata=mpi_broadcast(if isroot(context)
        root_atmosphere===nothing && throw(ArgumentError("root must supply the initial atmosphere"))
        (grid=root_atmosphere.grid,shape=size(root_atmosphere.temperature),
         magnetic=root_atmosphere.magnetic_field!==nothing,pgas=root_atmosphere.pgas!==nothing,
         rho=root_atmosphere.rho!==nothing,ne=root_atmosphere.ne!==nothing,z=root_atmosphere.z!==nothing,
         logtau500=root_atmosphere.logtau500!==nothing,chi500=root_atmosphere.chi500!==nothing,
         h_neutral=root_atmosphere.h_neutral!==nothing,h_proton=root_atmosphere.h_proton!==nothing,
         column_heights=root_atmosphere.column_heights,delta_logrho=root_atmosphere.delta_logrho!==nothing)
    else nothing end,context)
    shape=metadata.shape; tile=local_tile(context,shape[2],shape[3])
    getroot(name)=isroot(context) ? getfield(root_atmosphere,name) : nothing
    temperature=distribute_field(T,getroot(:temperature),shape,context;tag=301).values
    vx=distribute_field(T,getroot(:vx),shape,context;tag=302).values
    vy=distribute_field(T,getroot(:vy),shape,context;tag=303).values
    vz=distribute_field(T,getroot(:vz),shape,context;tag=304).values
    vturb=distribute_field(T,getroot(:vturb),shape,context;tag=305).values
    optional(name,flag,tag)=flag ? distribute_field(T,getroot(name),shape,context;tag=tag).values : nothing
    pgas=optional(:pgas,metadata.pgas,306); rho=optional(:rho,metadata.rho,307)
    ne=optional(:ne,metadata.ne,308); z=optional(:z,metadata.z,309)
    logtau500=optional(:logtau500,metadata.logtau500,313); chi500=optional(:chi500,metadata.chi500,314)
    h_neutral=optional(:h_neutral,metadata.h_neutral,315); h_proton=optional(:h_proton,metadata.h_proton,316)
    delta_logrho=optional(:delta_logrho,metadata.delta_logrho,317)
    B=if metadata.magnetic
        rootB=isroot(context) ? root_atmosphere.magnetic_field : nothing
        bx=distribute_field(T,isroot(context) ? rootB.Bx : nothing,shape,context;tag=310).values
        by=distribute_field(T,isroot(context) ? rootB.By : nothing,shape,context;tag=311).values
        bz=distribute_field(T,isroot(context) ? rootB.Bz : nothing,shape,context;tag=312).values
        MagneticField3D(bx,by,bz)
    else nothing end
    local_grid=Grid3D(metadata.grid.vertical,copy(metadata.grid.x[tile.xrange]),copy(metadata.grid.y[tile.yrange]),
        metadata.grid.view,tile_frame(metadata.grid.frame,tile.xrange,tile.yrange))
    local_atmos=Atmosphere3D(local_grid,temperature,vx,vy,vz,vturb;magnetic_field=B,pgas=pgas,rho=rho,ne=ne,z=z,
        logtau500=logtau500,chi500=chi500,h_neutral=h_neutral,h_proton=h_proton,column_heights=metadata.column_heights,
        delta_logrho=delta_logrho)
    DistributedAtmosphere(local_atmos,metadata.grid,tile)
end

"""Collect final output state on rank 0 only."""
function gather_atmosphere(distributed::DistributedAtmosphere,context::ParallelContext)
    a=distributed.local_atmosphere; g=distributed.global_grid
    shape=(nlevels(g),length(g.x),length(g.y)); tile=distributed.tile
    gather(value,tag)=gather_field(_field(value,tile,shape),context;tag=tag)
    temperature=gather(a.temperature,321); vx=gather(a.vx,322); vy=gather(a.vy,323)
    vz=gather(a.vz,324); vturb=gather(a.vturb,325)
    pgas=a.pgas===nothing ? nothing : gather(a.pgas,326)
    rho=a.rho===nothing ? nothing : gather(a.rho,327)
    ne=a.ne===nothing ? nothing : gather(a.ne,328)
    z=a.z===nothing ? nothing : gather(a.z,329)
    logtau500=a.logtau500===nothing ? nothing : gather(a.logtau500,333)
    chi500=a.chi500===nothing ? nothing : gather(a.chi500,334)
    h_neutral=a.h_neutral===nothing ? nothing : gather(a.h_neutral,335)
    h_proton=a.h_proton===nothing ? nothing : gather(a.h_proton,336)
    delta_logrho=a.delta_logrho===nothing ? nothing : gather(a.delta_logrho,341)
    B=if a.magnetic_field===nothing
        nothing
    else
        bx=gather(a.magnetic_field.Bx,330); by=gather(a.magnetic_field.By,331); bz=gather(a.magnetic_field.Bz,332)
        isroot(context) ? MagneticField3D(bx,by,bz) : nothing
    end
    isroot(context) ? Atmosphere3D(g,temperature,vx,vy,vz,vturb;magnetic_field=B,pgas=pgas,rho=rho,ne=ne,z=z,
        logtau500=logtau500,chi500=chi500,h_neutral=h_neutral,h_proton=h_proton,column_heights=a.column_heights,
        delta_logrho=delta_logrho) : nothing
end

const _GATHERED_FIELDS=((:temperature,321),(:vx,322),(:vy,323),(:vz,324),(:vturb,325),(:pgas,326),(:rho,327),(:ne,328),
    (:z,329),(:logtau500,333),(:chi500,334),(:h_neutral,335),(:h_proton,336),(:delta_logrho,341))
_same_fields(a::Atmosphere3D,b::Atmosphere3D)=all(((name,_),)->(getfield(a,name)===nothing)==(getfield(b,name)===nothing),
    _GATHERED_FIELDS) && (a.magnetic_field===nothing)==(b.magnetic_field===nothing)

"""In-place `gather_atmosphere` (the same messages): rank 0 refills `destination`, an earlier gather, through `scratch`
(at least one tile of one field) and returns it; it allocates a new one only when `destination` is `nothing` or holds
other fields. Other ranks send and return `nothing`."""
function gather_atmosphere!(destination,distributed::DistributedAtmosphere,context::ParallelContext,scratch::AbstractVector)
    a=distributed.local_atmosphere; root=isroot(context)
    root && (destination===nothing || !_same_fields(destination,a)) && return gather_atmosphere(distributed,context)
    for (name,tag) in _GATHERED_FIELDS
        value=getfield(a,name)
        value===nothing || gather_field!(root ? getfield(destination,name) : value,value,distributed.tile,context,scratch;tag)
    end
    if a.magnetic_field!==nothing
        for (name,tag) in ((:Bx,330),(:By,331),(:Bz,332))
            value=getfield(a.magnetic_field,name)
            gather_field!(root ? getfield(destination.magnetic_field,name) : value,value,distributed.tile,context,scratch;tag)
        end
    end
    root || return nothing
    destination.column_heights=a.column_heights
    destination
end

abstract type AbstractDistributedPopulationModel end
struct LocalDistributedPopulationModel{M<:AbstractPopulationModel} <: AbstractDistributedPopulationModel
    model::M; levels::Int
end
"""The FFNO prediction on rank 0. With `mesh`, the population mesh on every rank (on rank 0 `root_model` itself), each
rank builds the mesh features of its own columns and maps the mesh populations back to them; without it, rank 0 does
both for the gathered atmosphere."""
struct RootDistributedPopulationModel{M} <: AbstractDistributedPopulationModel
    root_model::M; levels::Int
    mesh::Any
    packed::Dict{DataType,Vector}       # rank 0: the scattered populations' packed tiles, by element type
    RootDistributedPopulationModel{M}(root_model,levels,mesh) where M=new{M}(root_model,levels,mesh,Dict{DataType,Vector}())
end
RootDistributedPopulationModel(root_model::M,levels::Integer,mesh) where M=RootDistributedPopulationModel{M}(root_model,Int(levels),mesh)
RootDistributedPopulationModel(root_model,levels::Integer)=RootDistributedPopulationModel(root_model,levels,nothing)
struct CompositeDistributedPopulationModel{M<:AbstractDict} <: AbstractDistributedPopulationModel
    models::M
    # empty: a run whose lines need no FFNO populations (default_model_factory)
    function CompositeDistributedPopulationModel(models::M) where {M<:AbstractDict}
        all(value->value isa AbstractDistributedPopulationModel,values(models)) || throw(ArgumentError(
            "every composite population entry must be a distributed population model"))
        new{M}(models)
    end
end

# Each returns `out`, or `nothing` when the trial atmosphere's FFNO input is not finite (NonFiniteFeaturesError): an
# infeasible trial, decided identically on every rank.
function predict_distributed_populations!(out,backend::LocalDistributedPopulationModel,distributed,context)
    infeasible=try
        predict_populations!(out,backend.model,distributed.local_atmosphere); false
    catch e
        e isa NonFiniteFeaturesError || rethrow(); true
    end
    allreduce_max(infeasible ? 1 : 0,context)==1 ? nothing : out
end

predict_distributed_populations!(out,backend::RootDistributedPopulationModel,distributed,context)=
    _predict_root!(out,backend,distributed,context,Ref{Union{Nothing,Some}}(nothing))

# `shared` holds the gathered atmosphere once a species has gathered it (Some(nothing) off the root), so the species of
# one forward gather it once: the gather is collective, and every rank sees the same species in the same order.
function _predict_root!(out,backend::RootDistributedPopulationModel,distributed,context,shared)
    _rank_mesh_features(backend,distributed) && return _predict_from_rank_meshes!(out,backend,distributed,context)
    started=time()
    shared[]===nothing && (shared[]=Some(gather_atmosphere(distributed,context)))
    global_atmosphere=something(shared[])
    gathered=time()
    shape=(nlevels(distributed.global_grid),length(distributed.global_grid.x),length(distributed.global_grid.y))
    coordinator=RootGPUCoordinator(() -> begin
        backend.root_model===nothing && error("rank 0 has no FFNO population model")
        populations=zeros(eltype(out),shape...,backend.levels)
        try
            predict_populations!(populations,backend.root_model,global_atmosphere)
        catch e
            e isa NonFiniteFeaturesError || rethrow()
            return nothing                       # rejected before anything reached the GPU service
        end
        populations
    end;launcher_rank=context.root)
    global_populations=launch_gpu!(coordinator,context)
    mpi_broadcast(isroot(context) ? global_populations===nothing : nothing,context) && return nothing
    predicted=time()
    _distribute_levels!(out,global_populations,backend,distributed.tile,context;tag=350)
    r(t)=round(t;digits=1)
    _forward_stage(context,"populations root seconds gather=$(r(gathered-started)) predict=$(r(predicted-gathered)) "*
        "scatter=$(r(time()-predicted))")
    out
end

"""Each rank's tile of the root's populations (n, nx, ny, levels) into `out` (n, lx, ly, levels), one message per rank
(`distribute_levels!`) through the model's packed buffer on the root, kept between forwards: no permuted copies."""
function _distribute_levels!(out,root_populations,backend,tile,context;tag)
    T=eltype(out)
    buffer=context.enabled && isroot(context) ? _packed_buffer!(backend.packed,T,length(root_populations)) : T[]
    distribute_levels!(out,root_populations,tile,context,buffer;tag=tag)
end
_packed_buffer!(buffers,::Type{T},n) where T=(b=get!(()->T[],buffers,T)::Vector{T}; length(b)<n && resize!(b,n); b)

_rank_mesh_features(backend,distributed)=backend.mesh!==nothing && distributed.local_atmosphere.z!==nothing &&
    _mesh_active(backend.mesh,distributed.local_atmosphere)

"""Population-mesh prediction with the column work on every rank: each rank builds the mesh features of its own columns
(interpolation onto the mesh, corona and deep extensions; for an adaptive mesh the spacing its columns need, reduced
over the ranks), rank 0 gathers only those features and predicts on the mesh, and each rank maps the mesh populations
back to its own column heights. Bit for bit what rank 0 computes for the gathered atmosphere."""
function _predict_from_rank_meshes!(out,backend,distributed,context)
    model=backend.mesh; a=distributed.local_atmosphere; grid=distributed.global_grid
    nx,ny=length(grid.x),length(grid.y); levels=backend.levels
    started=time()
    _distributed_mesh_for!(model,a,context)
    # this rank's mesh features and, on rank 0, the gathered ones: kept between forwards (the request key is a version)
    nm=length(model.mesh)
    f=_mesh_features!(_mesh_buffer(model,:rank_features,Float64,6,nm,size(a.temperature,2),size(a.temperature,3)),model,a)
    features=allreduce_max(time()-started,context)
    built=time()
    global_features=isroot(context) ? _mesh_buffer(model,:global_features,Float64,6,nm,nx,ny) : f
    gather_field!(global_features,f,distributed.tile,context,_gather_scratch(model,distributed,context,6nm);tag=351)
    gathered=time()
    coordinator=RootGPUCoordinator(() -> begin
        backend.root_model===nothing && error("rank 0 has no FFNO population model")
        try
            _mesh_predict!(backend.root_model,grid,global_features,eltype(out),levels)
        catch e
            e isa NonFiniteFeaturesError || rethrow()
            nothing                              # rejected before anything reached the GPU service
        end
    end;launcher_rank=context.root)
    pm=launch_gpu!(coordinator,context)
    mpi_broadcast(isroot(context) ? pm===nothing : nothing,context) && return nothing
    predicted=time()
    local_pm=_mesh_buffer(model,:rank_populations,eltype(out),nm,size(a.temperature,2),size(a.temperature,3),levels)
    _distribute_levels!(local_pm,pm,backend,distributed.tile,context;tag=352)
    scattered=time()
    _mesh_to_columns!(out,model.mesh,local_pm,a.z,model.interpolation===:cubic;make=_spline_pool(model,levels,size(a.z,1)))
    columns=allreduce_max(time()-scattered,context)
    r(t)=round(t;digits=1)
    _forward_stage(context,"populations rank-mesh seconds features=$(r(features)) gather=$(r(gathered-built)) "*
        "predict=$(r(predicted-gathered)) scatter=$(r(scattered-predicted)) columns=$(r(columns))")
    out
end

"""The kept scratch of a gather of `per_column` values per column: the largest rank's tile."""
function _gather_scratch(model,distributed,context,per_column)
    g=distributed.global_grid; nx,ny=length(g.x),length(g.y)
    tilemax=maximum(length(t.xrange)*length(t.yrange) for t in
        (tile_for_rank(nx,ny,r,context.size;grid=distributed.tile.process_grid) for r in 0:context.size-1))
    _mesh_buffer(model,:gather_scratch,Float64,per_column*tilemax)
end

"""`_mesh_for!` over the ranks: the adaptive mesh from the extent and needed spacing of every rank's columns."""
function _distributed_mesh_for!(model,atmosphere,context)
    model.adaptive===nothing && return model.mesh
    top,bottom=_adaptive_extent(model.adaptive,atmosphere)
    top=allreduce_max(top,context); bottom=-allreduce_max(-bottom,context)
    probe=_adaptive_probe(model.adaptive,top,bottom)
    need=allreduce_min(_adaptive_need(model,atmosphere,probe),context)
    _set_mesh!(model,_adaptive_mesh(model,top,bottom,probe,need);log=isroot(context))
end

"""Species request order: alphabetical unless `FFNO_POPULATION_MODEL_ORDER` (comma-separated, naming every
species once, e.g. `H,CA`) overrides it for diagnostics. Each request is collective, so the variable must be
identical on all ranks."""
function _population_model_order(models)
    names=sort!(collect(keys(models));by=string)
    raw=strip(get(ENV,"FFNO_POPULATION_MODEL_ORDER",""))
    isempty(raw) && return names
    requested=[Symbol(strip(name)) for name in split(raw,',')]
    sort(requested;by=string)==names || throw(ArgumentError(
        "FFNO_POPULATION_MODEL_ORDER=$raw must name each population model once: $(join(names,','))"))
    requested
end

function predict_distributed_populations!(out::AbstractDict,backend::CompositeDistributedPopulationModel,
        distributed,context)
    Set(keys(out))==Set(keys(backend.models)) || throw(ArgumentError(
        "population workspace species differ from composite model"))
    shared=Ref{Union{Nothing,Some}}(nothing)    # the atmosphere, gathered once for all root-predicted species
    for species in _population_model_order(backend.models)
        m=backend.models[species]
        result=m isa RootDistributedPopulationModel ? _predict_root!(out[species],m,distributed,context,shared) :
            predict_distributed_populations!(out[species],m,distributed,context)
        result===nothing && return nothing
    end
    out
end

mutable struct HybridForwardWorkspace{T<:AbstractFloat,P}
    populations::P
    intrinsic::SpectralCube{T,Array{T,4}}
    output::SpectralCube{T,Array{T,4}}
    synthesis_cache::ThreadedSynthesisCache{T}
    derivatives::Any            # DerivativeBuffers of the derivative products, made by the first one (`_derivative_buffers`)
end
HybridForwardWorkspace(populations,intrinsic::SpectralCube,output::SpectralCube,cache::ThreadedSynthesisCache)=
    HybridForwardWorkspace(populations,intrinsic,output,cache,nothing)

"""Wall-clock breakdown for one complete distributed forward evaluation."""
struct HybridForwardTimings
    equilibrium_seconds::Float64
    populations_seconds::Float64
    synthesis_seconds::Float64
    observation_seconds::Float64
    total_seconds::Float64
end

function HybridForwardWorkspace(::Type{T},distributed::DistributedAtmosphere,wavelength,stokes,levels) where T
    a=distributed.local_atmosphere; nz,nx,ny=size(a.temperature); nλ=length(wavelength)
    cube()=SpectralCube(zeros(T,nλ,length(stokes.components),nx,ny),T.(wavelength),stokes)
    populations=zeros(T,nz,nx,ny,levels)
    HybridForwardWorkspace(populations,cube(),cube(),ThreadedSynthesisCache(T,nz,nλ))
end

function HybridForwardWorkspace(::Type{T},distributed::DistributedAtmosphere,wavelength,stokes,
        levels::AbstractDict) where T
    a=distributed.local_atmosphere; nz,nx,ny=size(a.temperature); nλ=length(wavelength)
    cube()=SpectralCube(zeros(T,nλ,length(stokes.components),nx,ny),T.(wavelength),stokes)
    populations=Dict{Symbol,Array{T,4}}(Symbol(species)=>zeros(T,nz,nx,ny,Int(count))
        for (species,count) in levels)
    HybridForwardWorkspace(populations,cube(),cube(),ThreadedSynthesisCache(T,nz,nλ))
end

"""Distributed forward model. `equilibrium` is an `AbstractEquilibriumBackend`
(HSEMHS in production); `prepared_equilibrium` optionally holds the outcome of an
equilibrium and population evaluation already done on the current state, reused
once by `forward!(...; reuse_prepared=true)`."""
struct HybridForwardModel{P,R,S,O,E,Q}
    populations::P; redistribution::R; synthesizer::S; observation::O
    equilibrium::E; capabilities::CapabilityManifest
    prepared_equilibrium::Q
end

function HybridForwardModel(populations,redistribution,synthesizer,observation,equilibrium,
        capabilities::CapabilityManifest;prepared_equilibrium=nothing)
    HybridForwardModel(populations,redistribution,synthesizer,observation,equilibrium,capabilities,
        Ref{Any}(prepared_equilibrium))
end

function _distributed_observation!(output,intrinsic,model::IdentityObservation,distributed,context)
    copyto!(output.data,intrinsic.data); output
end

function _convolve_padded_owned(padded,kernel,axis,lx,ly)
    radius=(length(kernel)-1)÷2; lead=(size(padded,1),size(padded,2)); out=zeros(eltype(padded),lead...,lx,ly)
    for l in axes(out,1),s in axes(out,2),i in 1:lx,j in 1:ly
        acc=zero(eltype(out))
        for o in -radius:radius
            ii=axis==3 ? i+radius+o : i+radius
            jj=axis==4 ? j+radius+o : j+radius
            acc+=kernel[o+radius+1]*padded[l,s,ii,jj]
        end
        out[l,s,i,j]=acc
    end
    out
end

function _distributed_observation!(output,intrinsic,model::GaussianPSFObservation,distributed,context)
    T=eltype(intrinsic.data)
    spectral=model.spectral_fwhm_m==0 ? copy(intrinsic.data) : _convolve_axis(intrinsic.data,
        _kernel(T,T(model.spectral_fwhm_m),_uniform_spacing(intrinsic.wavelength_m)),1)
    tile=distributed.tile; global_shape=(size(spectral,1),size(spectral,2),length(distributed.global_grid.x),length(distributed.global_grid.y))
    kx=_kernel(T,T(model.spatial_fwhm_x_m),T(model.dx_m)); rx=(length(kx)-1)÷2
    xdata=rx==0 ? spectral : _convolve_padded_owned(exchange_halos(_field(spectral,tile,global_shape),context,rx),kx,3,size(spectral,3),size(spectral,4))
    ky=_kernel(T,T(model.spatial_fwhm_y_m),T(model.dy_m)); ry=(length(ky)-1)÷2
    ydata=ry==0 ? xdata : _convolve_padded_owned(exchange_halos(_field(xdata,tile,global_shape),context,ry),ky,4,size(xdata,3),size(xdata,4))
    copyto!(output.data,ydata); output
end

# The run log is in sections: a header at the margin ("Iteration 3") and that section's lines below it after a tab.
const _LOG_INDENT=Ref("")

"""Root-rank progress line for a forward stage (stdout, flushed so a running job shows where it is)."""
_forward_stage(context,message)=_log_line(context,"FORWARD stage=$message")

"""
The memory churn since `start` (a `Base.gc_num()` of this process) for the run log, collective: the bytes allocated and
the seconds spent in garbage collection, each the largest over the ranks, as `alloc=…GiB gc=…s`.
"""
function _churn_since(start,context)
    d=Base.GC_Diff(Base.gc_num(),start)
    bytes=allreduce_max(Float64(d.allocd),context); seconds=allreduce_max(d.total_time/1e9,context)
    "alloc=$(round(bytes/2^30;sigdigits=3))GiB gc=$(round(seconds;sigdigits=3))s"
end

"""
Runs `f()` as one phase of a run (collective) and logs `RUN phase=NAME seconds=… compile=…s alloc=…GiB gc=…s`, each the
largest over the ranks: the end-to-end account of a run, setup and output included, with the time Julia spent
compiling (counted once `Base.cumulative_compile_timing(true)` is on, as `run_inversion_files!` sets it).
"""
function _run_phase(f,context,name)
    started=time(); churn=Base.gc_num(); compiled=Base.cumulative_compile_time_ns()[1]
    result=f()
    seconds=allreduce_max(time()-started,context)
    compile=allreduce_max((Base.cumulative_compile_time_ns()[1]-compiled)/1e9,context)
    _log_line(context,"RUN phase=$name seconds=$(round(seconds;digits=2)) compile=$(round(compile;digits=2))s "*
        _churn_since(churn,context))
    result
end

"""A root-rank line of the run log, indented under the current section."""
function _log_line(context,message)
    isroot(context) || return nothing
    println(stdout,_LOG_INDENT[],message); flush(stdout); nothing
end

"""Start a run-log section: `title` at the margin on rank 0, and the lines that follow it indented by a tab."""
function _log_section(context,title)
    _LOG_INDENT[]=""; _log_line(context,title); _LOG_INDENT[]="\t"; nothing
end
_end_log_section()=(_LOG_INDENT[]=""; nothing)

"""One collective forward evaluation: equilibrium, populations, synthesis,
observation. If the equilibrium is invalid (identical verdict on every rank) the
populations, synthesis and observation are skipped, the workspace keeps its
previous spectrum and populations, and `valid = false` is returned with the
equilibrium outcome; the caller decides whether that rejects a trial or aborts.

`reconstruct_prepared`: with a prepared state, redo the equilibrium anyway (so that it records its adjoint state) and
keep the prepared populations only if the equilibrium gives exactly the prepared atmosphere; otherwise predict."""
function forward!(workspace::HybridForwardWorkspace,model::HybridForwardModel,
                  distributed::DistributedAtmosphere,context::ParallelContext;reuse_prepared::Bool=false,
                  reconstruct_prepared::Bool=false)
    total_start=time_ns(); total_churn=Base.gc_num()
    validate_capabilities(model.capabilities,model.redistribution,workspace.output.stokes)
    prepared=reuse_prepared ? model.prepared_equilibrium[] : nothing
    model.prepared_equilibrium[]=nothing
    if prepared!==nothing && reconstruct_prepared
        a=distributed.local_atmosphere;names=(:pgas,:rho,:ne,:z,:logtau500,:chi500)
        before=[getfield(a,n)===nothing ? nothing : copy(getfield(a,n)) for n in names]
        stage_start=time_ns()
        equilibrium=reconstruct_equilibrium!(model.equilibrium,distributed,context)
        equilibrium_elapsed=(time_ns()-stage_start)/1e9
        same=equilibrium.valid && all(isequal(b,getfield(a,n)) for (b,n) in zip(before,names))
        if allreduce_sum(same ? 1 : 0,context)==context.size
            isroot(context) && (println(stdout,"FORWARD event=reuse_prepared_populations (equilibrium redone, identical)");
                flush(stdout))
            prepared=equilibrium;reuse_seconds=equilibrium_elapsed
        else
            prepared=nothing
        end
    else
        reuse_seconds=0.0
    end
    outcome,equilibrium_seconds,populations_seconds=if prepared===nothing
        stage_start=time_ns()
        equilibrium=reconstruct_equilibrium!(model.equilibrium,distributed,context)
        equilibrium_elapsed=(time_ns()-stage_start)/1e9
        if !equilibrium.valid
            timings=HybridForwardTimings(equilibrium_elapsed,0.0,0.0,0.0,(time_ns()-total_start)/1e9)
            return (spectrum=workspace.output,equilibrium=equilibrium,timings=timings,valid=false,reason=:equilibrium)
        end
        stage_start=time_ns(); churn=Base.gc_num()
        _forward_stage(context,"populations begin")
        predicted=predict_distributed_populations!(workspace.populations,model.populations,distributed,context)
        populations_elapsed=(time_ns()-stage_start)/1e9
        if predicted===nothing
            _forward_stage(context,"populations rejected reason=nonfinite_features (FFNO input holds NaN or Inf, or left the EOS table)")
            timings=HybridForwardTimings(equilibrium_elapsed,populations_elapsed,0.0,0.0,(time_ns()-total_start)/1e9)
            return (spectrum=workspace.output,equilibrium=equilibrium,timings=timings,valid=false,reason=:nonfinite_features)
        end
        _forward_stage(context,"populations done seconds=$(round(populations_elapsed;digits=1)) $(_churn_since(churn,context))")
        (equilibrium,equilibrium_elapsed,populations_elapsed)
    elseif reconstruct_prepared
        (prepared,reuse_seconds,0.0)
    else
        isroot(context) && (println(stdout,"FORWARD event=reuse_prepared_equilibrium_and_populations"); flush(stdout))
        (prepared,0.0,0.0)
    end
    stage_start=time_ns(); churn=Base.gc_num()
    _forward_stage(context,"synthesis begin integration=$(_axis_integration(distributed.local_atmosphere) ? vertical_coordinate(distributed.local_atmosphere.grid) : "z")")
    infeasible=try
        Base.ScopedValues.with(SYNTHESIS_PROGRESS=>isroot(context)) do
            synthesize!(workspace.intrinsic,model.synthesizer,model.redistribution,distributed.local_atmosphere,
                workspace.populations,workspace.synthesis_cache)
        end
        nothing
    catch e
        e isa NonFiniteFeaturesError || rethrow()                  # raised on every rank (`_spherical_state_mesh!`)
        e
    end
    synthesis_seconds=(time_ns()-stage_start)/1e9
    if infeasible!==nothing
        _forward_stage(context,"synthesis rejected reason=nonfinite_features ($(infeasible.message))")
        timings=HybridForwardTimings(equilibrium_seconds,populations_seconds,synthesis_seconds,0.0,(time_ns()-total_start)/1e9)
        return (spectrum=workspace.output,equilibrium=outcome,timings=timings,valid=false,reason=:nonfinite_features)
    end
    _forward_stage(context,"synthesis done seconds=$(round(synthesis_seconds;digits=1)) $(_churn_since(churn,context))")
    stage_start=time_ns(); churn=Base.gc_num()
    _distributed_observation!(workspace.output,workspace.intrinsic,model.observation,distributed,context)
    observation_seconds=(time_ns()-stage_start)/1e9
    _forward_stage(context,"observation done seconds=$(round(observation_seconds;digits=1)) $(_churn_since(churn,context))")
    _forward_stage(context,"done seconds=$(round((time_ns()-total_start)/1e9;digits=1)) $(_churn_since(total_churn,context))")
    timings=HybridForwardTimings(equilibrium_seconds,populations_seconds,synthesis_seconds,
        observation_seconds,(time_ns()-total_start)/1e9)
    (spectrum=workspace.output,equilibrium=outcome,timings=timings,valid=true,reason=:none)
end

_array_bytes(value)=value isa AbstractArray ? sizeof(eltype(value))*length(value) : 0

"""Audit array ownership in the distributed scientific hot path.

The report intentionally excludes final root gathers and the transient global
atmosphere/population staging on the GPU launcher rank.
"""
function distributed_memory_report(distributed::DistributedAtmosphere,workspace::HybridForwardWorkspace,
        context::ParallelContext)
    a=distributed.local_atmosphere
    atmosphere_bytes=sum(_array_bytes(getfield(a,name)) for name in
        (:temperature,:vx,:vy,:vz,:vturb,:pgas,:rho,:ne,:z))
    if a.magnetic_field!==nothing
        atmosphere_bytes+=sum(_array_bytes(getfield(a.magnetic_field,name)) for name in (:Bx,:By,:Bz))
    end
    population_bytes=workspace.populations isa AbstractDict ?
        sum(_array_bytes(value) for value in values(workspace.populations)) : _array_bytes(workspace.populations)
    workspace_bytes=population_bytes+_array_bytes(workspace.intrinsic.data)+
        _array_bytes(workspace.output.data)+sum(_array_bytes(ws.extinction)+_array_bytes(ws.emissivity)
            for ws in workspace.synthesis_cache.workspaces)
    local_entry=Dict{String,Any}(
        "rank"=>context.rank,
        "tile_shape"=>[length(distributed.tile.xrange),length(distributed.tile.yrange)],
        "atmosphere_bytes"=>atmosphere_bytes,
        "workspace_bytes"=>workspace_bytes,
        "owned_bytes"=>atmosphere_bytes+workspace_bytes)
    ranks=context.enabled ? (_assert_mpi_thread(context); MPI.gather(local_entry,context.comm;root=context.root)) : [local_entry]
    isroot(context) || return nothing
    Dict{String,Any}(
        "scope"=>"scientific hot path; excludes root final gathers and transient GPU staging",
        "global_spatial_shape"=>[distributed.tile.global_nx,distributed.tile.global_ny],
        "rank_count"=>context.size,
        "rank_owned"=>ranks,
        "maximum_owned_bytes"=>maximum(entry["owned_bytes"] for entry in ranks),
        "sum_owned_bytes"=>sum(entry["owned_bytes"] for entry in ranks))
end

function gather_spectrum(cube::SpectralCube,distributed::DistributedAtmosphere,context::ParallelContext)
    shape=(size(cube.data,1),size(cube.data,2),length(distributed.global_grid.x),length(distributed.global_grid.y))
    values=gather_field(_field(cube.data,distributed.tile,shape),context;tag=360)
    isroot(context) ? SpectralCube(values,cube.wavelength_m,cube.stokes) : nothing
end

function distribute_observation(::Type{T},root_observation,global_shape::NTuple{4,Int},
                                wavelength,stokes,context::ParallelContext) where T<:AbstractFloat
    spectrum=distribute_field(T,isroot(context) ? root_observation.spectrum.data : nothing,global_shape,context;tag=370).values
    sigma=distribute_field(T,isroot(context) ? root_observation.sigma : nothing,global_shape,context;tag=371).values
    weights=distribute_field(T,isroot(context) ? root_observation.inversion_weights : nothing,global_shape,context;tag=372).values
    ObservationCube(SpectralCube(spectrum,T.(wavelength),stokes),sigma,weights)
end

function distributed_chi2(synthetic::SpectralCube,observation::ObservationCube,context::ParallelContext)
    size(synthetic.data)==size(observation.spectrum.data) || throw(DimensionMismatch("local observation and synthesis differ"))
    local_chi2=zero(eltype(synthetic.data))
    for i in eachindex(synthetic.data)
        r=observation.inversion_weights[i]*(synthetic.data[i]-observation.spectrum.data[i])/observation.sigma[i]
        local_chi2+=r*r
    end
    allreduce_sum(local_chi2,context)
end

"""The penalty of `spec` on the atmosphere (collective). `work`: the `RegularizationWork` whose buffers hold the derived
variables, their scaled copies and the halos (the problem's derivative buffers: nothing that grows with the atmosphere
is allocated per call); a new one by default."""
function distributed_regularization_penalty(distributed::DistributedAtmosphere,spec::RegularizationSpec,dx,dy,context;
        work=RegularizationWork(eltype(distributed.local_atmosphere.temperature),distributed.local_atmosphere))
    a=distributed.local_atmosphere; terms=Dict{Symbol,Float64}()
    for (var,typ,strength) in _vertical_terms(spec)
        _skip_vertical_term(var,typ,strength) && continue
        values=_vertical_values!(_regularized_field!(work.values,a,var),var,typ); scale=get(spec.scales,var,one(eltype(values)))
        localpen=var===:pgas_boundary && typ==1 ? _boundary_penalty(values,scale) :
            _vertical_penalty_loop(values,scale,_vertical_spacing_axis(a.grid,spec),typ)
        weight=length(values); globalpen=allreduce_sum(localpen*weight,context)/allreduce_sum(weight,context)
        terms[var]=get(terms,var,0.0)+strength*globalpen
    end
    # Horizontal terms use a root-free global reduction over uniquely owned forward differences.
    for (var,weight) in spec.horizontal
        order=spec.horizontal_order; scale=get(spec.scales,var,one(eltype(a.temperature)))
        halo=exchange_halos!(_halo_work(work,order),_scaled_field!(work,a,var,scale),distributed.tile,context)
        sx,sy,cx,cy=_horizontal_sums(halo,size(work.values),distributed.tile,length(distributed.global_grid.x),
            length(distributed.global_grid.y),order,dx,dy,_difference_period(var,scale))
        gx=allreduce_sum(sx,context)/max(allreduce_sum(cx,context),1)
        gy=allreduce_sum(sy,context)/max(allreduce_sum(cy,context),1)
        terms[var]=get(terms,var,0.0)+weight*(gx+gy)
    end
    (total=sum(values(terms);init=0.0),terms=terms)
end

"""The regularized variable `var` of `a` (`_atmospheric_variable`): a stored field itself, or a derived one computed
into `out`."""
function _regularized_field!(out,a,var::Symbol)
    var in (:temperature,:vx,:vy,:vz,:vturb,:pgas,:rho,:ne,:z,:pgas_boundary,:delta_logrho) && return _atmospheric_variable(a,var)
    if var in VELOCITY_CONTROLS
        u=velocity_axis(a.grid.frame,var); u==(0.0,0.0,1.0) && return a.vz
        out.=u[1].*a.vx.+u[2].*a.vy.+u[3].*a.vz; return out
    end
    B=a.magnetic_field; B===nothing && throw(ArgumentError("$var requested but B is unavailable"))
    var in (:Bx,:By,:Bz) && return getfield(B,var)
    var===:B && (out.=sqrt.(B.Bx.^2 .+B.By.^2 .+B.Bz.^2); return out)
    var in (:inc,:azi,:Blos,:Bhor) && return observer_field_component!(out,a,var)
    throw(ArgumentError("unsupported regularized variable $var"))
end
"""`work.values` = the regularized variable `var` divided by `scale`."""
function _scaled_field!(work,a,var,scale)
    values=_regularized_field!(work.values,a,var)
    work.values.=values./scale
end
"""Mean of (P/scale − 1)² over the top level (`pgas_boundary`, type 1)."""
function _boundary_penalty(values,scale)
    s=0.0; @inbounds for v in values; s+=(v/scale-1)^2; end
    s/length(values)
end
"""`_vertical_penalty(v ./ scale, axis, typ)` without temporaries (a function barrier: `v`'s type is known at run time)."""
function _vertical_penalty_loop(v,scale,axis,typ)
    (typ==0 || isempty(v)) && return 0.0
    nz=size(v,1); s=0.0
    if typ==3
        @inbounds for x in v; s+=(x/scale)^2; end
        return s/length(v)
    elseif typ==2
        @inbounds for j in axes(v,3),i in axes(v,2)
            m=0.0; for k in 1:nz; m+=v[k,i,j]/scale; end; m/=nz
            for k in 1:nz; s+=(v[k,i,j]/scale-m)^2; end
        end
        return s/length(v)
    end
    axis===nothing && throw(ArgumentError(
        "vertical regularization types 1 and 4 on a height grid need regularization.vertical.length_scale_m"))
    nz>=2 || return 0.0
    typ==4 && nz<3 && return 0.0
    @inbounds for j in axes(v,3),i in axes(v,2)
        if typ==1
            for k in 1:nz-1; d=(v[k+1,i,j]/scale-v[k,i,j]/scale)/(axis[k+1]-axis[k]); s+=d*d; end
        else
            for k in 1:nz-2
                s0=(v[k+1,i,j]/scale-v[k,i,j]/scale)/(axis[k+1]-axis[k])
                s1=(v[k+2,i,j]/scale-v[k+1,i,j]/scale)/(axis[k+2]-axis[k+1])
                c=(s1-s0)/((axis[k+1]+axis[k+2])/2-(axis[k]+axis[k+1])/2); s+=c*c
            end
        end
    end
    s/((typ==1 ? nz-1 : nz-2)*size(v,2)*size(v,3))
end
"""`G` = the gradient of `_vertical_penalty_loop(v, scale, axis, typ)` with respect to v/scale, times `factor`; `col`: a
scratch of length nz."""
function _vertical_penalty_grad!(G,col,v,scale,axis,typ,factor)
    fill!(G,0); (typ==0 || isempty(v)) && return G
    nz=size(v,1); n=length(v)
    if typ==3
        @inbounds for i in eachindex(v); G[i]=factor*2*(v[i]/scale)/n; end
        return G
    elseif typ==2
        @inbounds for j in axes(v,3),i in axes(v,2)
            m=0.0; for k in 1:nz; m+=v[k,i,j]/scale; end; m/=nz
            for k in 1:nz; G[k,i,j]=factor*2*(v[k,i,j]/scale-m)/n; end
        end
        return G
    end
    axis===nothing && throw(ArgumentError(
        "vertical regularization types 1 and 4 on a height grid need regularization.vertical.length_scale_m"))
    nz>=2 || return G
    typ==4 && nz<3 && return G
    L=(typ==1 ? nz-1 : nz-2)*size(v,2)*size(v,3)
    @inbounds for j in axes(v,3),i in axes(v,2)
        for k in 1:nz-1; col[k]=0.0; end
        if typ==1
            for k in 1:nz-1; d=(v[k+1,i,j]/scale-v[k,i,j]/scale)/(axis[k+1]-axis[k]); col[k]=2d/L; end
        else
            for k in 1:nz-2
                s0=(v[k+1,i,j]/scale-v[k,i,j]/scale)/(axis[k+1]-axis[k])
                s1=(v[k+2,i,j]/scale-v[k+1,i,j]/scale)/(axis[k+2]-axis[k+1])
                dc=(axis[k+1]+axis[k+2])/2-(axis[k]+axis[k+1])/2
                cb=2*((s1-s0)/dc)/L/dc; col[k]-=cb; col[k+1]+=cb
            end
        end
        for k in 1:nz-1
            sb=factor*col[k]/(axis[k+1]-axis[k]); G[k,i,j]-=sb; G[k+1,i,j]+=sb
        end
    end
    G
end

# a function barrier: the variable's array type is known only at run time (`_atmospheric_variable`), and inline every
# cell's arithmetic boxed its Float64s (four allocations per cell and variable at every forward)
"""Sums of the squared forward differences (order 1) or second differences (order 2) along x and y over the cells this
rank owns, and their counts, from the haloed tile `halo` of a field of local shape `shape`."""
function _horizontal_sums(halo,shape,tile,nxg,nyg,order,dx,dy,period)
    sx=sy=0.0; cx=cy=0
    for k in 1:shape[1],i in 1:shape[2],j in 1:shape[3]
        gi=first(tile.xrange)+i-1; gj=first(tile.yrange)+j-1
        if gi<=nxg-order
            d=order==1 ? _shortest(halo[k,i+order+1,j+order]-halo[k,i+order,j+order],period)/dx :
                _second_difference(halo[k,i+order,j+order],halo[k,i+order+1,j+order],halo[k,i+order+2,j+order],period)/dx^2
            sx+=d*d; cx+=1
        end
        if gj<=nyg-order
            d=order==1 ? _shortest(halo[k,i+order,j+order+1]-halo[k,i+order,j+order],period)/dy :
                _second_difference(halo[k,i+order,j+order],halo[k,i+order,j+order+1],halo[k,i+order,j+order+2],period)/dy^2
            sy+=d*d; cy+=1
        end
    end
    sx,sy,cx,cy
end

"""Gradient of `_vertical_penalty(a, axis, typ)` with respect to `a`."""
function _vertical_penalty_grad(a,axis,typ)
    g=zero(a)
    (typ==0 || isempty(a)) && return g
    typ==3 && return 2 .* a ./ length(a)
    typ==2 && return 2 .* (a .- sum(a,dims=1)./size(a,1)) ./ length(a)
    axis===nothing && throw(ArgumentError(
        "vertical regularization types 1 and 4 on a height grid need regularization.vertical.length_scale_m"))
    size(a,1)>=2 || return g
    spacing=reshape(diff(axis),:,1,1)
    slope=diff(a,dims=1)./spacing
    sbar=if typ==1
        2 .* slope ./ length(slope)
    else
        size(a,1)>=3 || return g
        dc=reshape(diff((axis[1:end-1].+axis[2:end])./2),:,1,1)
        curv=diff(slope,dims=1)./dc
        cb=2 .* curv ./ length(curv) ./ dc
        s=zero(slope); s[1:end-1,:,:].-=cb; s[2:end,:,:].+=cb; s
    end
    sb=sbar./spacing
    g[1:end-1,:,:].-=sb; g[2:end,:,:].+=sb
    g
end

"""Adds the cotangent `g` of the field quantity `variable` (B, inc, azi, Blos, Bhor in the frame `axes`) to the local
field's: (b1, b2, bl) along e1, e2, n; the cotangent goes back along the same axes."""
function _add_field_cotangent!(xb,yb,zb,axes,bx,by,bz,variable::Symbol,g)
    @inbounds for i in CartesianIndices(g)
        n,e1,e2=_axes_at(axes,i)
        x=bx[i]; y=by[i]; z=bz[i]
        b1=e1[1]*x+e1[2]*y+e1[3]*z; b2=e2[1]*x+e2[2]*y+e2[3]*z; bl=n[1]*x+n[2]*y+n[3]*z
        s2=b1^2+b2^2+bl^2; s=sqrt(s2); h2=b1^2+b2^2
        g1,g2,gl=if variable===:B
            s>0 || continue
            (g[i]*b1/s,g[i]*b2/s,g[i]*bl/s)
        elseif variable===:inc                     # inc = acos(bl/|B|)
            (s>0 && abs(bl/s)<1) || continue
            w=-g[i]/sqrt(1-(bl/s)^2)/(s2*s)
            (w*(-bl*b1),w*(-bl*b2),w*h2)
        elseif variable===:azi                     # azi = atan(b2, b1)
            h2>0 || continue
            (-g[i]*b2/h2,g[i]*b1/h2,0.0)
        elseif variable===:Blos
            (0.0,0.0,g[i])
        else                                        # Bhor = √(b1² + b2²)
            h2>0 || continue
            h=sqrt(h2); (g[i]*b1/h,g[i]*b2/h,0.0)
        end
        xb[i]+=g1*e1[1]+g2*e2[1]+gl*n[1]; yb[i]+=g1*e1[2]+g2*e2[2]+gl*n[2]; zb[i]+=g1*e1[3]+g2*e2[3]+gl*n[3]
    end
    nothing
end

"""Adds ∂/∂field of the cotangent `g` of the regularized variable `variable` (as `_atmospheric_variable` forms it) to `bar`."""
function _add_variable_cotangent!(bar,atmosphere,variable::Symbol,g)
    if variable===:temperature || variable in (:vx,:vy,:vz,:vturb,:pgas,:rho,:ne,:z)
        getfield(bar,variable).+=g
    elseif variable===:delta_logrho
        _density_correction_field(bar).+=g
    elseif variable in VELOCITY_CONTROLS
        u=velocity_axis(atmosphere.grid.frame,variable)
        if u==(0.0,0.0,1.0)
            bar.vz.+=g
        else
            bar.vx.+=u[1].*g; bar.vy.+=u[2].*g; bar.vz.+=u[3].*g
        end
    elseif variable===:pgas_boundary
        @views bar.pgas[1:1,:,:].+=g
    elseif variable in (:Bx,:By,:Bz)
        getfield(bar.magnetic_field,variable).+=g
    elseif variable in (:B,:inc,:azi,:Blos,:Bhor)
        B=atmosphere.magnetic_field; mb=bar.magnetic_field
        _add_field_cotangent!(mb.Bx,mb.By,mb.Bz,observer_axes(atmosphere.grid.frame),B.Bx,B.By,B.Bz,variable,g)
    else
        throw(ArgumentError("unsupported regularized variable $variable"))
    end
    bar
end

"""
    distributed_regularization_vjp!(bar, distributed, spec, dx, dy, context) -> bar

Adds the gradient of `distributed_regularization_penalty(...).total` with respect to the atmosphere's fields to the
`AtmosphereCotangent` bar (temperature, velocities, vturb, B, and pgas for `pgas_boundary` or a horizontal pgas term).
Collective (the horizontal terms send their halo cotangents back to their owners).
"""
function distributed_regularization_vjp!(bar,distributed::DistributedAtmosphere,spec::RegularizationSpec,dx,dy,context;
        work=RegularizationWork(eltype(distributed.local_atmosphere.temperature),distributed.local_atmosphere))
    a=distributed.local_atmosphere
    for (var,typ,strength) in _vertical_terms(spec)
        _skip_vertical_term(var,typ,strength) && continue
        values=_vertical_values!(_regularized_field!(work.values,a,var),var,typ); scale=get(spec.scales,var,one(eltype(values)))
        factor=strength*length(values)/allreduce_sum(length(values),context)
        if var===:pgas_boundary && typ==1
            @views bar.pgas[1:1,:,:].+=(factor/scale).*(2 .*(values./scale.-1)./length(values))
        else
            G=_vertical_penalty_grad!(work.field,work.column,values,scale,_vertical_spacing_axis(a.grid,spec),typ,factor/scale)
            _add_variable_cotangent!(bar,a,var,G)
        end
    end
    nxg=length(distributed.global_grid.x); nyg=length(distributed.global_grid.y)
    for (var,weight) in spec.horizontal
        scale=get(spec.scales,var,one(eltype(a.temperature)))
        order=spec.horizontal_order
        halo=exchange_halos!(_halo_work(work,order),_scaled_field!(work,a,var,scale),distributed.tile,context)
        cx,cy=_horizontal_counts(size(work.values),distributed.tile,nxg,nyg,order)
        Cx=max(allreduce_sum(cx,context),1); Cy=max(allreduce_sum(cy,context),1)
        hw=_halo_work(work,-order); fill!(hw.padded,0)
        _horizontal_vjp!(hw.padded,halo,size(work.values),distributed.tile,nxg,nyg,order,dx,dy,weight,Cx,Cy,
            _difference_period(var,scale))
        cotangent=exchange_halos_vjp!(hw,distributed.tile,context)
        cotangent./=scale
        _add_variable_cotangent!(bar,a,var,cotangent)
    end
    bar
end

"""The cells this rank owns that start a difference along x and along y (order 1 or 2)."""
function _horizontal_counts(shape,tile,nxg,nyg,order)
    cx=cy=0
    for k in 1:shape[1],i in 1:shape[2],j in 1:shape[3]
        gi=first(tile.xrange)+i-1; gj=first(tile.yrange)+j-1
        gi<=nxg-order && (cx+=1); gj<=nyg-order && (cy+=1)
    end
    cx,cy
end

"""`hb` += the cotangent of the haloed tile `halo` of the horizontal penalty `weight` (Σ d²/C over x and y); a function
barrier, as `_horizontal_sums`."""
function _horizontal_vjp!(hb,halo,shape,tile,nxg,nyg,o,dx,dy,weight,Cx,Cy,period)
    @inbounds for k in 1:shape[1],i in 1:shape[2],j in 1:shape[3]
        gi=first(tile.xrange)+i-1; gj=first(tile.yrange)+j-1
        if gi<=nxg-o
            if o==1
                d=_shortest(halo[k,i+2,j+1]-halo[k,i+1,j+1],period)/dx; w=weight*2d/Cx/dx
                hb[k,i+2,j+1]+=w; hb[k,i+1,j+1]-=w
            else
                d=_second_difference(halo[k,i+2,j+2],halo[k,i+3,j+2],halo[k,i+4,j+2],period)/dx^2; w=weight*2d/Cx/dx^2
                hb[k,i+4,j+2]+=w; hb[k,i+3,j+2]-=2w; hb[k,i+2,j+2]+=w
            end
        end
        if gj<=nyg-o
            if o==1
                d=_shortest(halo[k,i+1,j+2]-halo[k,i+1,j+1],period)/dy; w=weight*2d/Cy/dy
                hb[k,i+1,j+2]+=w; hb[k,i+1,j+1]-=w
            else
                d=_second_difference(halo[k,i+2,j+2],halo[k,i+2,j+3],halo[k,i+2,j+4],period)/dy^2; w=weight*2d/Cy/dy^2
                hb[k,i+2,j+4]+=w; hb[k,i+2,j+3]-=2w; hb[k,i+2,j+2]+=w
            end
        end
    end
    hb
end
