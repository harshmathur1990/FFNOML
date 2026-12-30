"""Description of one checkpoint hosted by the persistent FSDP service."""
struct FSDPModelSpec
    name::Symbol
    checkpoint_path::String
    factory_module::String
    factory_name::String
    metadata::PopulationMetadata
    factory_kwargs::Dict{String,Any}
end

function FSDPModelSpec(name::Symbol,checkpoint_path::AbstractString,
        metadata::PopulationMetadata;factory_module::AbstractString="ffno.model_factory",
        factory_name::AbstractString="create_ffno3d",factory_kwargs=Dict{String,Any}())
    isfile(checkpoint_path) || throw(ArgumentError("FSDP checkpoint does not exist: $checkpoint_path"))
    FSDPModelSpec(name,abspath(checkpoint_path),String(factory_module),String(factory_name),metadata,
        Dict{String,Any}(string(key)=>value for (key,value) in factory_kwargs))
end

mutable struct FSDPServiceClient
    socket::TCPSocket
    process::Any
    log_stream::Any
    host::String
    port::Int
    token::String
    world_size::Int
    models::Dict{Symbol,PopulationMetadata}
    lock::ReentrantLock
    closed::Bool
    backend::Symbol
end

# The service's own backend name (the handshake's last field) unless given.
FSDPServiceClient(socket,process,log_stream,host,port,token,world,models,lock,closed)=
    FSDPServiceClient(socket,process,log_stream,host,port,token,world,models,lock,closed,:FFNO_PASSES)

mutable struct FSDPFFNOModel <: AbstractPopulationModel
    service::FSDPServiceClient
    name::Symbol
    metadata::PopulationMetadata
    calls::Int
    inputs_key::Any     # the next request's inputs (`set_population_inputs_key!`), and those the service holds
    sent_key::Any
    function FSDPFFNOModel(service::FSDPServiceClient,name::Symbol,
            metadata::PopulationMetadata,calls::Integer=0)
        service.world_size>=1 || throw(ArgumentError("FFNO inversion requires an FFNO service with at least one rank"))
        haskey(service.models,name) || throw(ArgumentError(
            "FSDP service does not host model $name"))
        new(service,name,metadata,Int(calls),nothing,nothing)
    end
end

"""
Names the inputs (features and heights) of a population model's next request by `key`: a version that identifies them
(`next_inputs_version`), taken anew whenever they change, so that their arrays can be overwritten in place (the
population mesh keeps one per state). A request whose key is the one the service last received carries `SAME_INPUTS`
instead of them, and the service reuses its copy: every derivative product of an LM iteration has the same inputs
(0.8 GB on a full map). A key is used by one request.
"""
set_population_inputs_key!(model,key)=nothing
const _INPUTS_VERSION=Threads.Atomic{Int}(0)
"""A new FFNO request key: one counter for the process, so that no two sets of inputs share a key, whichever model or
array holds them."""
next_inputs_version()=Threads.atomic_add!(_INPUTS_VERSION,1)+1
set_population_inputs_key!(model::FSDPFFNOModel,key)=(model.inputs_key=key; nothing)
# the service computes in Float32 and its tangents and cotangents cross the socket as Float32
_population_wire_type(::FSDPFFNOModel,::Type)=Float32
"""
One run-log line per FFNO call (rank 0), in seconds: building the features, sending the request (the service reads it as
it arrives), waiting for the reply (the service's scatter, compute and gather), and receiving the result; `inputs=held`
when SAME_INPUTS spared the features and heights.
"""
function _log_ffno_call(operation,model,features,send,service,receive,same)
    r(t)=round(t;digits=2)
    println(stdout,_LOG_INDENT[],"FFNO call=$operation model=$(model.name) features=$(r(features)) send=$(r(send)) ",
        "service=$(r(service)) receive=$(r(receive)) inputs=$(same ? "held" : "sent")"); flush(stdout)
end
"""Takes the request's key: whether the service holds its inputs, and the key to record once they are sent."""
function _take_inputs_key!(model::FSDPFFNOModel)
    key=model.inputs_key; model.inputs_key=nothing
    key!==nothing && key===model.sent_key,key
end

# Arrays cross the socket as Float32 in their linear order. A full map is gigabytes: a Float32 array is written as it
# is, any other through a fixed chunk (each element converted as Float32.(value) would), and a reply is converted chunk
# by chunk into its destination (as dest .= T.(reply)), with no full-size copy either way.
const _SOCKET_CHUNK=1<<22
function _write_float32_array(stream,value)
    value isa Array{Float32} && return write(stream,reinterpret(UInt8,vec(value)))
    n=length(value); buffer=Vector{Float32}(undef,min(n,_SOCKET_CHUNK)); i=0
    while i<n
        m=min(length(buffer),n-i)
        @inbounds for j in 1:m; buffer[j]=Float32(value[i+j]); end
        GC.@preserve buffer unsafe_write(stream,pointer(buffer),4m); i+=m
    end
    n
end

"""Reads `length(dest)` Float32 values into `dest` (any element type), in linear order."""
function _read_float32_array!(stream,dest::AbstractArray)
    n=length(dest); buffer=Vector{Float32}(undef,min(n,_SOCKET_CHUNK)); i=0
    while i<n
        m=min(length(buffer),n-i)
        GC.@preserve buffer unsafe_read(stream,pointer(buffer),4m)
        @inbounds for j in 1:m; dest[i+j]=buffer[j]; end
        i+=m
    end
    dest
end
_read_float32_array(stream,shape)=_read_float32_array!(stream,Array{Float32}(undef,shape))

function _service_response(stream,operation,shape)
    fields=split(readline(stream))
    length(fields)>=2 || error("truncated FSDP service response: the GPU service closed the " *
        "connection during $operation (see the ffno-fsdp-service log and per-rank logs)")
    fields[1]=="OK" || error("FSDP service returned: $(join(fields,' '))")
    fields[2]==operation || error("FSDP service response operation differs from request")
    returned=Tuple(parse.(Int,fields[3:end]))
    returned==shape || throw(DimensionMismatch(
        "FSDP service returned shape $returned; expected $shape"))
end

function predict_populations!(out::AbstractArray{T,4},model::FSDPFFNOModel,
        atmosphere::Atmosphere3D,cache=nothing) where T
    service=model.service; service.closed && error("FSDP service is closed")
    size(out,4)==length(model.metadata.level_names) || throw(DimensionMismatch(
        "population level count differs from FSDP metadata"))
    size(out)[1:3]==size(atmosphere.temperature) || throw(DimensionMismatch(
        "population shape differs from atmosphere"))
    same,key=_take_inputs_key!(model)
    t0=time(); features=same ? nothing : population_features(atmosphere); z=atmosphere.z; t1=time()
    dx=_spacing(atmosphere.grid.x,:x); dy=_spacing(atmosphere.grid.y,:y)
    nz,nx,ny=size(z); levels=size(out,4)
    t2,t3,t4=lock(service.lock) do
        println(service.socket,"PREDICT $(model.name) $nz $nx $ny $levels $dx $dy"*(same ? " SAME_INPUTS" : ""))
        same || (_write_float32_array(service.socket,features); _write_float32_array(service.socket,z))
        flush(service.socket); t2=time()
        _service_response(service.socket,"PREDICT",(nz,nx,ny,levels)); t3=time()
        _read_float32_array!(service.socket,out); t4=time()
        all(isfinite,out)&&all(>(0),out) || error(
            "FSDP FFNO returned non-positive or non-finite populations")
        t2,t3,t4
    end
    _log_ffno_call("PREDICT",model,t1-t0,t2-t1,t3-t2,t4-t3,same)
    model.sent_key=key; model.calls+=1; out
end

function population_vjp!(feature_bar::AbstractArray{T,4},z_bar::AbstractArray{T,3},
        model::FSDPFFNOModel,atmosphere::Atmosphere3D,
        population_bar::AbstractArray{T,4};fixed_heights::Bool=false) where T
    service=model.service; service.closed && error("FSDP service is closed")
    size(feature_bar)==(6,size(atmosphere.temperature)...) || throw(DimensionMismatch(
        "FFNO feature cotangent shape differs from atmosphere"))
    size(z_bar)==size(atmosphere.temperature) || throw(DimensionMismatch(
        "FFNO z cotangent shape differs from atmosphere"))
    size(population_bar)[1:3]==size(atmosphere.temperature) || throw(DimensionMismatch(
        "FFNO population cotangent grid differs from atmosphere"))
    size(population_bar,4)==length(model.metadata.level_names) || throw(DimensionMismatch(
        "FFNO population cotangent level count differs from FSDP metadata"))
    same,key=_take_inputs_key!(model)
    t0=time(); features=same ? nothing : population_features(atmosphere); z=atmosphere.z; t1=time()
    dx=_spacing(atmosphere.grid.x,:x); dy=_spacing(atmosphere.grid.y,:y)
    nz,nx,ny=size(z); levels=size(population_bar,4)
    t2,t3,t4=lock(service.lock) do
        println(service.socket,"VJP $(model.name) $nz $nx $ny $levels $dx $dy"*(fixed_heights ? " FIXED_HEIGHTS" : "")*
            (same ? " SAME_INPUTS" : ""))
        same || (_write_float32_array(service.socket,features); _write_float32_array(service.socket,z))
        _write_float32_array(service.socket,population_bar)
        flush(service.socket); t2=time()
        _service_response(service.socket,"VJP",(nz,nx,ny,levels)); t3=time()
        _read_float32_array!(service.socket,feature_bar)
        # FIXED_HEIGHTS: the heights are constants, the service sends no height cotangent
        fixed_heights ? fill!(z_bar,zero(T)) : _read_float32_array!(service.socket,z_bar)
        t2,t3,time()
    end
    _log_ffno_call("VJP",model,t1-t0,t2-t1,t3-t2,t4-t3,same)
    model.sent_key=key
    all(isfinite,feature_bar)&&all(isfinite,z_bar) || error(
        "FSDP FFNO VJP returned NaN or Inf")
    model.calls+=1; feature_bar,z_bar
end

# Without a height gradient the service's height operator keeps one shared quadrature for columns on equal heights
# instead of per-column Fourier weights, which do not fit in GPU memory for a full-map VJP; the height cotangent is
# neither computed nor sent.
population_vjp_fixed_heights!(feature_bar,z_bar,model::FSDPFFNOModel,atmosphere,population_bar)=
    population_vjp!(feature_bar,z_bar,model,atmosphere,population_bar;fixed_heights=true)

function population_jvp!(population_dot::AbstractArray{T,4},model::FSDPFFNOModel,
        atmosphere::Atmosphere3D,feature_dot::AbstractArray{<:Real,4}) where T
    service=model.service; service.closed && error("FSDP service is closed")
    size(feature_dot)==(6,size(atmosphere.temperature)...) || throw(DimensionMismatch(
        "FFNO feature tangent shape differs from atmosphere"))
    size(population_dot)[1:3]==size(atmosphere.temperature) || throw(DimensionMismatch(
        "FFNO population tangent grid differs from atmosphere"))
    size(population_dot,4)==length(model.metadata.level_names) || throw(DimensionMismatch(
        "FFNO population tangent level count differs from FSDP metadata"))
    same,key=_take_inputs_key!(model)
    t0=time(); features=same ? nothing : population_features(atmosphere); z=atmosphere.z; t1=time()
    dx=_spacing(atmosphere.grid.x,:x); dy=_spacing(atmosphere.grid.y,:y)
    nz,nx,ny=size(z); levels=size(population_dot,4)
    t2,t3,t4=lock(service.lock) do
        println(service.socket,"JVP $(model.name) $nz $nx $ny $levels $dx $dy"*(same ? " SAME_INPUTS" : ""))
        same || (_write_float32_array(service.socket,features); _write_float32_array(service.socket,z))
        _write_float32_array(service.socket,feature_dot)
        flush(service.socket); t2=time()
        _service_response(service.socket,"JVP",(nz,nx,ny,levels)); t3=time()
        _read_float32_array!(service.socket,population_dot)
        t2,t3,time()
    end
    _log_ffno_call("JVP",model,t1-t0,t2-t1,t3-t2,t4-t3,same)
    model.sent_key=key
    all(isfinite,population_dot) || error("FSDP FFNO JVP returned NaN or Inf")
    model.calls+=1; population_dot
end

# Port 0: the service binds a free port on its own host and writes it to `port_file` (next to the manifest, on a file
# system both hosts see, named for this launch alone), which the client reads before it connects. A port chosen here and
# released before the service binds it could be taken in between, and would be free on this host, not necessarily on
# the service's.
function _reported_service_port(port_file)
    isfile(port_file) || return 0
    something(tryparse(Int,strip(read(port_file,String))),0)
end

function _write_fsdp_manifest(path,specs,host,port,token,port_file)
    document=Dict{String,Any}(
        "service"=>Dict("bind_host"=>"0.0.0.0","advertised_host"=>host,
            "port"=>port,"token"=>token,"port_file"=>port_file),
        "models"=>[Dict("name"=>string(spec.name),
            "checkpoint_path"=>spec.checkpoint_path,
            "factory_module"=>spec.factory_module,"factory_name"=>spec.factory_name,
            "level_names"=>collect(spec.metadata.level_names),
            "factory_kwargs"=>spec.factory_kwargs) for spec in specs])
    open(path,"w") do stream; TOML.print(stream,document;sorted=true); end
    path
end

function _connect_fsdp_service(host,port,token,process,timeout_seconds;port_file=nothing)
    deadline=time()+timeout_seconds; last_error=nothing
    while time()<deadline
        if process!==nothing && !process_running(process)
            error("FSDP launcher exited before the service became ready")
        end
        try
            port==0 && (port=_reported_service_port(port_file))
            port==0 && error("the service has not reported its port in $port_file")
            socket=connect(host,port)
            println(socket,"HELLO $token"); flush(socket)
            fields=split(readline(socket))
            length(fields)==5 && fields[1]=="READY" || error(
                "invalid FSDP service handshake: $(join(fields,' '))")
            parse(Int,fields[2])==2 || error("unsupported FSDP service protocol")
            # one rank (a plain process: every visible GPU) or several (torchrun: one GPU or CPU domain each)
            world=parse(Int,fields[3]); world>=1 || error("FFNO service started without ranks")
            fields[5]=="FFNO_PASSES" || error("FFNO service advertised $(fields[5]), not FFNO_PASSES")
            return socket,world,Symbol(fields[5]),port
        catch exception
            last_error=exception; sleep(0.2)
        end
    end
    error("timed out after $timeout_seconds s connecting to FSDP service at $host:$port: " *
        sprint(showerror,last_error))
end

"""Launch one persistent torchrun/FSDP service from MPI rank 0.

The TOML manifest is startup metadata only. Every population and VJP request is
transferred in memory over the persistent socket; no per-evaluation HDF5 files
or Python process launches occur.
"""
function launch_fsdp_service(specs::AbstractVector{FSDPModelSpec};
        launcher::AbstractString=joinpath(dirname(@__DIR__),"scripts","ffno_fsdp_service.sh"),
        # FFNO_FSDP_SERVICE_HOST: a service on another host than rank 0 (scripts/ffno_fsdp_service_ssh.sh)
        host::AbstractString=get(ENV,"FFNO_FSDP_SERVICE_HOST",get(ENV,"FFNO_GPU_CONTROL_HOST",gethostname())),
        # FFNO_FSDP_SERVICE_PORT: a fixed port; by default (0) the service binds a free one and reports it
        port::Int=let raw=get(ENV,"FFNO_FSDP_SERVICE_PORT",""); isempty(raw) ? 0 : parse(Int,raw) end,
        timeout_seconds::Real=180,
        diagnostics_directory::AbstractString=get(ENV,"FFNO_GPU_DIAGNOSTICS_DIR",pwd()))
    isempty(specs) && throw(ArgumentError("at least one FSDP model specification is required"))
    length(unique(spec.name for spec in specs))==length(specs) || throw(ArgumentError(
        "FSDP model names must be unique"))
    isfile(launcher)&&isexecutable(launcher) || throw(ArgumentError(
        "FSDP launcher is missing or not executable: $launcher"))
    timeout_seconds>0 || throw(ArgumentError("FSDP service timeout must be positive"))
    directory=abspath(diagnostics_directory); mkpath(directory)
    # the handshake's secret, only in the manifest (readable by this user alone); the launch's files are named by host, pid
    # and time, since Julia processes on different hosts can share a pid and the directory
    token=bytes2hex(read("/dev/urandom",16))
    launch="$(gethostname())-$(getpid())-$(time_ns())"
    manifest=joinpath(directory,"ffno-fsdp-service-$launch.toml")
    port_file=joinpath(directory,"ffno-fsdp-service-$launch.port")
    touch(manifest); chmod(manifest,0o600)
    _write_fsdp_manifest(manifest,specs,String(host),port,token,port_file)
    log_path=joinpath(directory,"ffno-fsdp-service-$launch.log")
    log_stream=open(log_path,"w")
    process=run(pipeline(`$(abspath(launcher)) $manifest`,stdout=log_stream,stderr=log_stream);wait=false)
    socket,world,backend,port=try
        _connect_fsdp_service(String(host),port,token,process,Float64(timeout_seconds);port_file)
    catch
        process_running(process)&&kill(process)
        close(log_stream)
        rethrow()
    end
    metadata=Dict(spec.name=>spec.metadata for spec in specs)
    FSDPServiceClient(socket,process,log_stream,String(host),port,token,world,metadata,
        ReentrantLock(),false,backend)
end

"""Every GPU rank's memory since the previous call: `(host, local_rank, peak_allocated, reserved, total)` in bytes (the
service's `MEMORY` command; the peak is reset by it)."""
function gpu_memory(service::FSDPServiceClient)
    service.closed && error("FSDP service is closed")
    lock(service.lock) do
        println(service.socket,"MEMORY"); flush(service.socket)
        fields=split(readline(service.socket))
        length(fields)==3 && fields[1:2]==["OK","MEMORY"] || error("FSDP service answered MEMORY with: $(join(fields,' '))")
        map(1:parse(Int,fields[3])) do _
            host,local_rank,peak,reserved,total=split(readline(service.socket))
            (host=String(host),local_rank=parse(Int,local_rank),peak_allocated=parse(Int,peak),
                reserved=parse(Int,reserved),total=parse(Int,total))
        end
    end
end

"""The FSDP service behind a population model on this rank, or `nothing` (other ranks, models without one)."""
population_service(model)=nothing
function population_service(model::RootDistributedPopulationModel)
    root=_unwrap_population_model(model.root_model)
    root isa FSDPFFNOModel ? root.service : nothing
end
function population_service(model::CompositeDistributedPopulationModel)
    for species in values(model.models)
        service=population_service(species); service===nothing || return service
    end
    nothing
end

"""This node's (total, available) memory in bytes."""
function _node_memory()
    Sys.islinux() || return Float64(Sys.total_memory()),Float64(Sys.free_memory())
    total=available=NaN
    for line in eachline("/proc/meminfo")
        key,value=split(line,':';limit=2)
        key=="MemTotal" && (total=1024*parse(Float64,split(value)[1]))
        key=="MemAvailable" && (available=1024*parse(Float64,split(value)[1]))
    end
    total,available
end

"""Collective: one run-log line per node with its CPU memory (in use on the node, and the Julia ranks' resident and
peak memory) and, from the FSDP service, each GPU's peak allocated and reserved memory since the previous report."""
function log_memory(context,populations)
    status=_linux_status(); rss=_status_mib(status,"VmRSS"); hwm=_status_mib(status,"VmHWM")
    isfinite(rss) || (rss=Sys.maxrss()/2^20); isfinite(hwm) || (hwm=Sys.maxrss()/2^20)
    total,available=_node_memory()
    entry=(host=gethostname(),rss=rss/1024,hwm=hwm/1024,used=(total-available)/2^30,total=total/2^30)
    entries=context.enabled ? (_assert_mpi_thread(context); MPI.gather(entry,context.comm;root=context.root)) : [entry]
    isroot(context) || return nothing
    service=population_service(populations)
    # a report only: a service that cannot answer must not cost the run (a forward run lost its finished synthesis that way)
    gpus=service===nothing ? NamedTuple[] : try
        gpu_memory(service)
    catch failure
        @warn "FSDP service memory report unavailable" exception=failure
        NamedTuple[]
    end
    gb(x)=round(x;digits=1); list(v)="["*join(gb.(v),", ")*"]"
    for host in sort!(unique(vcat([e.host for e in entries],[g.host for g in gpus])))
        ranks=filter(e->e.host==host,entries); line="memory node=$host"
        if !isempty(ranks)
            line*=" cpu_used=$(gb(first(ranks).used))/$(gb(first(ranks).total)) GB julia_ranks=$(length(ranks)) "*
                "julia_rss=$(gb(sum(e->e.rss,ranks))) GB (peak $(gb(sum(e->e.hwm,ranks))) GB)"
        end
        on_node=sort!(filter(g->g.host==host,gpus);by=g->g.local_rank)
        if !isempty(on_node)
            line*=" gpu_peak_allocated=$(list([g.peak_allocated/2^30 for g in on_node])) GB "*
                "gpu_reserved=$(list([g.reserved/2^30 for g in on_node])) GB of $(gb(first(on_node).total/2^30)) GB each"
        end
        _log_line(context,line)
    end
    nothing
end

"""Stop the service and release its socket, process and log; safe to call twice.

Every cleanup step runs even when the service has already died (for example after a
GPU-worker crash broke the connection mid-request). Shutdown problems are logged and
returned rather than thrown, so cleanup in an error path never replaces the error that
is being handled.
"""
function close_fsdp_service!(service::FSDPServiceClient;
        timeout_seconds::Real=parse(Float64,get(ENV,"FFNO_FSDP_SHUTDOWN_TIMEOUT","60")))
    problems=String[]
    service.closed && return problems
    service.closed=true
    try
        try
            println(service.socket,"SHUTDOWN"); flush(service.socket)
            reply=strip(readline(service.socket))
            reply=="BYE" || push!(problems,isempty(reply) ?
                "FSDP service closed the connection without acknowledging shutdown" :
                "FSDP service answered shutdown with: $reply")
        catch exception
            push!(problems,"FSDP service shutdown request failed: "*sprint(showerror,exception))
        finally
            isopen(service.socket)&&close(service.socket)
        end
        deadline=time()+timeout_seconds
        while service.process!==nothing && process_running(service.process) && time()<deadline
            sleep(0.1)
        end
        if service.process!==nothing && process_running(service.process)
            kill(service.process)
            push!(problems,"FSDP service did not stop within $timeout_seconds s and was killed")
            deadline=time()+10
            while process_running(service.process) && time()<deadline
                sleep(0.1)
            end
            process_running(service.process) && kill(service.process,Base.SIGKILL)
            wait(service.process)
        end
    finally
        service.log_stream===nothing || close(service.log_stream)
    end
    for problem in problems
        @warn problem
    end
    problems
end

"""Collectively start the rank-0-controlled FSDP service and return population backends. With
`population_mesh` (from `population_mesh_options(config)`) each model predicts on the height mesh. Species with given populations
(`[population.given]`, set by `run_inversion!` in `GIVEN_POPULATIONS`) get those instead, and no service starts when every species has them."""
function launch_fsdp_population_models(specs::AbstractVector{FSDPModelSpec},context::ParallelContext;
        population_mesh=nothing,kwargs...)
    given=GIVEN_POPULATIONS[]
    given_species=given===nothing ? Symbol[] : given.species
    predicted=filter(spec->!(spec.name in given_species),specs)
    models=Dict{Symbol,Any}()
    for spec in specs
        spec.name in given_species || continue
        root_model=isroot(context) ? given.models[spec.name] : nothing
        levels=length(spec.metadata.level_names)
        root_model===nothing || size(root_model.populations,4)==levels || throw(DimensionMismatch(
            "given $(spec.name) populations have $(size(root_model.populations,4)) levels; the model has $levels"))
        models[spec.name]=RootDistributedPopulationModel(root_model,levels)
    end
    isempty(predicted) && return CompositeDistributedPopulationModel(models)
    client=launch_gpu!(RootGPUCoordinator(() -> launch_fsdp_service(predicted;kwargs...);
        launcher_rank=gpu_launcher_rank(context)),context)
    # every rank: each builds the mesh features of its own columns
    eos=population_mesh!==nothing ? WittBifrostEOS.load_table(population_mesh.eos_table_file;model=population_mesh.eos_model) : nothing
    for spec in predicted
        root_model=isroot(context) ? wrap_population_mesh(FSDPFFNOModel(client,spec.name,spec.metadata,0),
            population_mesh,eos) : nothing
        mesh=population_mesh===nothing ? nothing : isroot(context) ? root_model :
            wrap_population_mesh(MeshFeaturesOnly(),population_mesh,eos;log=false)
        models[spec.name]=RootDistributedPopulationModel(root_model,length(spec.metadata.level_names),mesh)
    end
    CompositeDistributedPopulationModel(models)
end

close_distributed_population_model!(model,context)=nothing
function _close_fsdp_services_collectively!(services,context)
    count=mpi_broadcast(isroot(context) ? length(services) : nothing,context)
    for index in 1:count
        coordinator=RootGPUCoordinator(() -> begin
            close_fsdp_service!(services[index]); true
        end;launcher_rank=gpu_launcher_rank(context))
        launch_gpu!(coordinator,context)
    end
    nothing
end

function close_distributed_population_model!(model::RootDistributedPopulationModel,context)
    root_model=_unwrap_population_model(model.root_model)
    services=isroot(context) && root_model isa FSDPFFNOModel ? FSDPServiceClient[root_model.service] : FSDPServiceClient[]
    _close_fsdp_services_collectively!(services,context)
end
function close_distributed_population_model!(model::CompositeDistributedPopulationModel,context)
    services=IdSet{FSDPServiceClient}()
    if isroot(context)
        for backend in values(model.models)
            root_model=backend isa RootDistributedPopulationModel ? _unwrap_population_model(backend.root_model) : nothing
            root_model isa FSDPFFNOModel && push!(services,root_model.service)
        end
    end
    _close_fsdp_services_collectively!(collect(services),context)
end
