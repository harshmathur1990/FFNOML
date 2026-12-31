"""Hybrid MPI/Julia-thread execution support.

MPI calls are made only by the thread that initialized the context.  Julia
threads are used inside rank-local kernels and never call MPI directly.
"""
Base.@kwdef struct ParallelOptions
    enabled::Bool = false
    decomposition::Symbol = :cartesian_2d       # :cartesian_2d or :x_slabs (process grid (nranks,1), full y)
    min_columns_per_rank::Int = 2               # x_slabs only: smallest owned x extent
    threads_per_rank::Int = Threads.nthreads()
    gpu_launcher_rank::Int = 0
    gpu_connect_timeout_seconds::Float64 = 30.0
    gpu_status_timeout_seconds::Float64 = 0.0
    gpu_diagnostic_interval_seconds::Float64 = 30.0
    gpu_diagnostics_directory::String = ""
end

struct Tile2D
    global_nx::Int
    global_ny::Int
    process_grid::NTuple{2,Int}
    coordinates::NTuple{2,Int}
    xrange::UnitRange{Int}
    yrange::UnitRange{Int}
end

"""The ranks of a run and their communicator (a `DistributedBridge.Context`, in `bridge`), with FFNO's options. `root` is
the rank that gathers and scatters the run's fields; the rank that runs the GPU launcher is `gpu_launcher_rank(context)`,
an option of its own (`launch_gpu!` requires the two to be the same rank, since the launcher works on the gathered
fields).

Two communicators, so that the two kinds of message never share a tag space: the bridge's own (its duplicate of
`MPI.COMM_WORLD`), on which DistributedBridge's collectives and `TransferPlan`s communicate, each plan with a tag the
library reserves; and `comm`, a duplicate of that one made here (`nothing` on a serial context), for FFNOML's own MPI calls
with literal tags (halos, the camera and spherical views), which have not moved to DistributedBridge yet. `plans` caches
the run's plans (`transfer_plan`)."""
struct ParallelContext{C}
    enabled::Bool
    rank::Int
    size::Int
    root::Int
    comm::C
    owns_mpi::Bool
    initializing_thread::Int
    options::ParallelOptions
    bridge::DistributedBridge.Context
    plans::Any                  # a PlanCache (defined below)
end
function ParallelContext(bridge::DistributedBridge.Context,root::Int,options::ParallelOptions)
    parallel=DistributedBridge.isparallel(bridge)
    comm=parallel ? MPI.Comm_dup(DistributedBridge.communicator(bridge)) : nothing      # collective, on every rank
    ParallelContext(parallel,DistributedBridge.rank(bridge),DistributedBridge.nranks(bridge),root,comm,bridge.owns_mpi,
        bridge.thread,options,bridge,PlanCache())
end

"""The rank that runs the GPU launcher (`parallel.gpu_launcher_rank`)."""
gpu_launcher_rank(context::ParallelContext) = context.options.gpu_launcher_rank

"""Report a failure on this rank at once and, on a multi-rank run, abort every rank.

An exception on one rank otherwise leaves the others waiting forever in their next collective, and the failing
rank waits too in the collective cleanup (`close_model_resources!`) before its error is ever printed. Call this in a
`catch` before any collective cleanup; on a serial run it only prints, and the caller rethrows.
"""
abort_on_rank_failure(exception,backtrace,context::ParallelContext) =
    DistributedBridge.abort_on_rank_failure(exception,backtrace,context.bridge;label="FFNO_RANK_FAILURE")

serial_context(;options=ParallelOptions()) =
    ParallelContext(DistributedBridge.serial_context(),options.gpu_launcher_rank,options)
isroot(context::ParallelContext) = context.rank == context.root

"""BLAS and FFTW run single-threaded inside each rank: Julia threads parallelize
the column and slab loops (HSEMHS and synthesis), so library threads would
oversubscribe the cores allocated to the rank."""
function _set_library_threads!()
    LinearAlgebra.BLAS.set_num_threads(1)
    FFTW.set_num_threads(1)
    nothing
end

function initialize_parallel(;options=ParallelOptions())
    options.threads_per_rank > 0 || throw(ArgumentError("threads_per_rank must be positive"))
    options.threads_per_rank == Threads.nthreads() || throw(ArgumentError(
        "configured threads_per_rank=$(options.threads_per_rank), but Julia started with $(Threads.nthreads()) threads"))
    options.decomposition in (:cartesian_2d,:x_slabs) || throw(ArgumentError("decomposition must be cartesian_2d or x_slabs"))
    options.min_columns_per_rank >= 1 || throw(ArgumentError("min_columns_per_rank must be positive"))
    options.gpu_connect_timeout_seconds >= 0 || throw(ArgumentError("gpu_connect_timeout_seconds must be non-negative"))
    options.gpu_status_timeout_seconds >= 0 || throw(ArgumentError("gpu_status_timeout_seconds must be non-negative"))
    options.gpu_diagnostic_interval_seconds >= 0 || throw(ArgumentError("gpu_diagnostic_interval_seconds must be non-negative"))
    _set_library_threads!()
    # FFNO owns MPI (DistributedBridge initializes it unless it is). Embedded HSEMHS needs at least THREAD_FUNNELED (MPI
    # calls on the main thread only); a serial run is a managed single-rank MPI run, so the equilibrium backend can use
    # COMM_SELF.
    if !options.enabled
        bridge = DistributedBridge.initialize_parallel(parallel=false,threadlevel=:funneled)
        MPI.Comm_size(MPI.COMM_WORLD) == 1 || throw(ArgumentError(
            "parallel.enabled = false under a $(MPI.Comm_size(MPI.COMM_WORLD))-rank launch; set parallel.enabled = true (independent serial runs would collide on outputs and the GPU service)"))
        return ParallelContext(bridge,options.gpu_launcher_rank,options)
    end
    # the fields are gathered to and scattered from the GPU launcher rank
    bridge = try
        DistributedBridge.initialize_parallel(threadlevel=:funneled,root=options.gpu_launcher_rank)
    catch exception
        exception isa ArgumentError && occursin("outside the communicator",exception.msg) &&
            throw(ArgumentError("gpu_launcher_rank is outside COMM_WORLD"))
        rethrow()
    end
    ParallelContext(bridge,options.gpu_launcher_rank,options)
end

"""Free the context's communicators (its plans first), and finalize MPI if this context initialized it (serial contexts
too). Close equilibrium backends first: they own communicators. Safe to call more than once."""
function finalize_parallel!(context::ParallelContext)
    if context.bridge.open
        _assert_mpi_thread(context)
        empty!(context.plans)
        context.comm!==nothing && MPI.Initialized() && !MPI.Finalized() && MPI.free(context.comm)
    end
    DistributedBridge.finalize_parallel!(context.bridge)
end

_assert_mpi_thread(context::ParallelContext) = DistributedBridge.assert_mpi_thread(context.bridge)

barrier(context::ParallelContext) = DistributedBridge.barrier(context.bridge)
mpi_broadcast(value,context::ParallelContext) = DistributedBridge.broadcast_object(value,context.bridge;root=context.root)
allreduce_sum(value,context::ParallelContext) = DistributedBridge.global_sum(value,context.bridge)
allreduce_max(value,context::ParallelContext) = DistributedBridge.global_max(value,context.bridge)
allreduce_min(value,context::ParallelContext) = DistributedBridge.global_min(value,context.bridge)

"""Collect reproducibility metadata for the active MPI/thread topology.

Only rank 0 receives the returned dictionary.  The payload contains metadata,
not atmospheric arrays, and is therefore safe to gather as Julia objects.
"""
function parallel_provenance(context::ParallelContext,tile::Tile2D;
        configuration_hash::AbstractString="",model_hash::AbstractString="",
        source_revision::AbstractString="",capabilities=String[])
    local_entry=Dict{String,Any}(
        "rank"=>context.rank,
        "hostname"=>gethostname(),
        "threads"=>Threads.nthreads(),
        "coordinates"=>collect(tile.coordinates),
        "xrange"=>[first(tile.xrange),last(tile.xrange)],
        "yrange"=>[first(tile.yrange),last(tile.yrange)])
    ranks=DistributedBridge.gather_object(local_entry,context.bridge;root=context.root)
    isroot(context) || return nothing
    Dict{String,Any}(
        "schema_version"=>1,
        "julia_version"=>string(VERSION),
        "mpi_ranks"=>context.size,
        "threads_per_rank"=>context.options.threads_per_rank,
        "decomposition"=>string(context.options.decomposition),
        "process_grid"=>collect(tile.process_grid),
        "gpu_launcher_rank"=>context.root,
        "gpu_connect_timeout_seconds"=>context.options.gpu_connect_timeout_seconds,
        "gpu_status_timeout_seconds"=>context.options.gpu_status_timeout_seconds,
        "gpu_diagnostic_interval_seconds"=>context.options.gpu_diagnostic_interval_seconds,
        "gpu_diagnostics_directory"=>context.options.gpu_diagnostics_directory,
        "global_spatial_shape"=>[tile.global_nx,tile.global_ny],
        "configuration_hash"=>String(configuration_hash),
        "model_hash"=>String(model_hash),
        "source_revision"=>String(source_revision),
        "capabilities"=>String.(capabilities),
        "rank_layout"=>ranks)
end

"""Write a rank-0 provenance dictionary in stable, human-readable TOML."""
function write_parallel_provenance(path::AbstractString,provenance)
    provenance===nothing && return nothing
    open(path,"w") do io
        TOML.print(io,provenance;sorted=true)
    end
    path
end

"""Choose the process grid (a `DistributedBridge.CartesianLayout`). `:cartesian_2d` picks a near-square grid that fits
the domain; `:x_slabs` uses `(nranks,1)`: every rank owns whole y rows of a contiguous x range, and at least
`min_columns` x columns (checked identically on every rank, so an impossible layout fails on all ranks together)."""
function process_grid(nranks::Int,nx::Int,ny::Int,decomposition::Symbol;min_columns::Int=2)
    decomposition===:cartesian_2d && return process_grid(nranks,nx,ny)
    decomposition===:x_slabs || throw(ArgumentError("unknown decomposition $decomposition"))
    DistributedBridge.process_grid(DistributedBridge.CartesianLayout(nranks,(nx,ny);grid=:x_slabs,min_columns=min_columns))
end

"""Choose a near-square process grid that fits the spatial domain."""
process_grid(nranks::Int,nx::Int,ny::Int) = DistributedBridge.process_grid(DistributedBridge.CartesianLayout(nranks,(nx,ny)))

"""The tile of `rank`: its grid coordinates and the x and y ranges it owns in the `grid` decomposition of (nx, ny)."""
function tile_for_rank(nx::Int,ny::Int,rank::Int,nranks::Int;grid=process_grid(nranks,nx,ny))
    layout=DistributedBridge.CartesianLayout(nranks,(nx,ny);grid=Tuple(grid))
    Tile2D(nx,ny,DistributedBridge.process_grid(layout),DistributedBridge.coordinates(layout,rank),
        DistributedBridge.local_ranges(layout,rank)...)
end
local_tile(context::ParallelContext,nx::Int,ny::Int) = tile_for_rank(nx,ny,context.rank,context.size;
    grid=process_grid(context.size,nx,ny,context.options.decomposition;min_columns=context.options.min_columns_per_rank))

"""Rank-owned array plus global shape and tile metadata; arrays exclude halos."""
struct DistributedField{T,N,A<:AbstractArray{T,N}}
    values::A
    global_shape::NTuple{N,Int}
    tile::Tile2D
    function DistributedField(values::A,global_shape::NTuple{N,Int},tile::Tile2D) where {T,N,A<:AbstractArray{T,N}}
        N >= 2 || throw(ArgumentError("distributed fields require x and y dimensions"))
        size(values,N-1) == length(tile.xrange) || throw(DimensionMismatch("local x extent differs from tile"))
        size(values,N) == length(tile.yrange) || throw(DimensionMismatch("local y extent differs from tile"))
        new{T,N,A}(values,global_shape,tile)
    end
end

function _tile_array(values::AbstractArray,tile::Tile2D)
    n = ndims(values)
    n >= 2 || throw(ArgumentError("tile arrays require x and y trailing dimensions"))
    inds = (ntuple(_ -> Colon(),n-2)...,tile.xrange,tile.yrange)
    copy(@view values[inds...])
end

"""The tag of message `index` (0 ≤ index < `width`) of a channel that owns the tags `base:base+width-1`. Channels that
send one message per field or level take their tags from disjoint blocks, so they cannot share a tag however many fields
or levels there are; an index past the block throws instead of running into the next channel's tags."""
function block_tag(base::Int,width::Int,index::Int)
    0<=index<width || throw(ArgumentError("message index $index does not fit the $width tags from $base"))
    base+index
end

"""The most plans a context keeps. A fixed-mesh inversion uses a few tens; a workload that keeps changing shapes (an
adaptive population mesh) drops its least recently used plans beyond this, so their packing buffers can be freed."""
const PLAN_CACHE_CAPACITY=64

mutable struct _CachedPlan
    key::Any
    plan::Any
    used::Int                   # the cache's clock at the last use
end

"""The plans of a context, by a hash of their key, with a clock for least-recently-used eviction."""
mutable struct PlanCache
    entries::Dict{UInt64,_CachedPlan}
    clock::Int
    capacity::Int
end
PlanCache(capacity::Int=PLAN_CACHE_CAPACITY) = PlanCache(Dict{UInt64,_CachedPlan}(),0,capacity)
Base.length(cache::PlanCache) = length(cache.entries)
Base.empty!(cache::PlanCache) = (empty!(cache.entries); cache)

"""The context's `DistributedBridge.TransferPlan` for arrays of element type `T` and global size `global_dims` whose
dimensions `axes` are the (x, y) of the `grid` decomposition: made at the first call and kept on the context.

Making a plan is collective, so the cache must change alike on every rank: the key is made of these arguments only, which
every rank of a collective transfer knows (the global size, not a rank's tile), and the eviction depends only on the
sequence of keys, the same on every rank. When the cache holds `PLAN_CACHE_CAPACITY` plans, a new one replaces the least
recently used, whose packing buffer can then be freed. `buffer` (a `Vector{T}`, used on the root only) is lent to the plan
when it is made and kept by it while the plan is cached: a later call with another buffer reuses the plan and its first
buffer, which only ever holds packing scratch. Each plan takes one MPI tag of the bridge's communicator for good (32767
in all); FFNOML's literal tags are on a communicator of their own. A lookup allocates nothing."""
function transfer_plan(context::ParallelContext,::Type{T},global_dims::NTuple{N,Int},grid::NTuple{2,Int};
                       axes::NTuple{2,Int}=(N-1,N),schedule::Symbol=:sequential,threads::Bool=false,
                       buffer::Union{Nothing,Vector{T}}=nothing) where {T,N}
    cache=context.plans::PlanCache
    key=(T,global_dims,grid,axes,schedule,threads)
    h=hash(key)
    cache.clock+=1
    entry=get(cache.entries,h,nothing)
    if entry!==nothing
        entry.key isa typeof(key) && entry.key::typeof(key)==key ||          # typed: no allocation
            error("transfer plan cache: hash collision between $(entry.key) and $key")
        entry.used=cache.clock
        return entry.plan::DistributedBridge.TransferPlan{T,N}
    end
    layout=DistributedBridge.CartesianLayout(context.size,(global_dims[axes[1]],global_dims[axes[2]]);grid=grid)
    plan=DistributedBridge.TransferPlan(context.bridge,layout,T,global_dims;axes=axes,schedule=schedule,threads=threads,
        buffer=isroot(context) ? buffer : nothing)
    if length(cache.entries)>=cache.capacity
        oldest=argmin(e->e.used,values(cache.entries))
        delete!(cache.entries,hash(oldest.key))
    end
    cache.entries[h]=_CachedPlan(key,plan,cache.clock)
    plan
end

"""Scatter a numeric array whose final two axes are x and y.

Only `context.root` supplies `root_values` (converted to an `Array{T}` there if it is not one); every rank receives one
contiguous, typed tile, through the context's sequential `TransferPlan` for the shape. Metadata may be broadcast
separately, but atmospheric payloads are never serialized as Julia objects.

`tag` is accepted for callers written before the plans, and ignored (deprecated): the plan has a tag of its own.
"""
function distribute_field(::Type{T},root_values,global_shape::NTuple{N,Int},
                          context::ParallelContext;tag::Union{Nothing,Integer}=nothing) where {T<:Number,N}
    tag===nothing || Base.depwarn("distribute_field: `tag` is ignored; the transfer plan has a tag of its own",:distribute_field)
    _assert_mpi_thread(context)
    tile=local_tile(context,global_shape[N-1],global_shape[N])
    local_shape=(global_shape[1:N-2]...,length(tile.xrange),length(tile.yrange))
    if !context.enabled
        root_values === nothing && throw(ArgumentError("serial distribution requires root_values"))
        return DistributedField(_tile_array(root_values,tile),global_shape,tile)
    end
    values=Array{T}(undef,local_shape)
    plan=transfer_plan(context,T,global_shape,tile.process_grid;threads=true)    # the key of distribute_field!'s plan
    # a root without values, or with the wrong shape, aborts the job inside the scatter (the other ranks wait in it)
    source=isroot(context) && root_values isa AbstractArray && !(root_values isa Array{T}) ? Array{T}(root_values) : root_values
    DistributedBridge.scatter!(values,isroot(context) ? source : nothing,plan)
    DistributedField(values,global_shape,tile)
end

"""Gather a typed distributed field through the context's sequential `TransferPlan`. Only root receives a global array.
`tag` is accepted and ignored (deprecated), as in `distribute_field`."""
function gather_field(field::DistributedField,context::ParallelContext;tag::Union{Nothing,Integer}=nothing)
    tag===nothing || Base.depwarn("gather_field: `tag` is ignored; the transfer plan has a tag of its own",:gather_field)
    _assert_mpi_thread(context)
    context.enabled || return copy(field.values)
    T=eltype(field.values)
    plan=transfer_plan(context,T,field.global_shape,field.tile.process_grid;threads=true)   # the key of gather_field!'s
    values=field.values isa Array ? field.values : Array{T}(field.values)
    result=isroot(context) ? Array{T}(undef,field.global_shape) : nothing
    DistributedBridge.gather!(result,values,plan)
    result
end

const _COPY_VALUES_PER_TASK=1<<20

"""`dst .= src` on several threads, split over the last dimension: the root's copies of whole fields into and out of the
MPI buffers (a serial copy is a large share of a forward on one rank). One task per `_COPY_VALUES_PER_TASK` values at
most: a `@threads` loop on 128 threads costs tens of milliseconds, more than copying one rank's tile."""
function _threaded_copy!(dst::AbstractArray,src::AbstractArray)
    size(dst)==size(src) || throw(DimensionMismatch("copy of $(size(src)) into $(size(dst))"))
    n=ndims(dst); m=size(dst,n)
    tasks=min(Threads.nthreads(),m,cld(length(dst),_COPY_VALUES_PER_TASK))
    tasks<=1 && return (dst.=src)
    @sync for part in Iterators.partition(1:m,cld(m,tasks))
        Threads.@spawn selectdim(dst,n,part).=selectdim(src,n,part)
    end
    dst
end

# `scratch` when it can be a sequential plan's packing buffer for `local_array`'s field: a Vector{T} of at least the
# largest rank's tile (the plan would refuse a shorter one); else nothing, and the plan keeps a buffer of its own
function _lendable(scratch,::Type{T},local_array::AbstractArray,tile::Tile2D,context::ParallelContext) where T
    scratch isa Vector{T} || return nothing
    layout=DistributedBridge.CartesianLayout(context.size,(tile.global_nx,tile.global_ny);grid=tile.process_grid)
    largest=maximum(r->prod(DistributedBridge.local_size(layout,r)),0:context.size-1)
    length(scratch)>=prod(size(local_array)[1:end-2];init=1)*largest ? scratch : nothing
end

# the global size of a field whose tile is `local_array` (its leading dimensions whole, the last two the tile's)
_global_dims(local_array::AbstractArray,tile::Tile2D) = (size(local_array)[1:end-2]...,tile.global_nx,tile.global_ny)
# the global size of levels (n, lx, ly, levels) of `tile`
_global_level_dims(local_array::AbstractArray{<:Any,4},tile::Tile2D) =
    (size(local_array,1),tile.global_nx,tile.global_ny,size(local_array,4))

"""Every rank's tile (n, lx, ly, levels) of the root's `root_values` (n, nx, ny, levels) in one message per rank, through
the context's batched `TransferPlan` for the shape: the root packs all tiles (with Julia threads) into `buffer` (at least
n·nx·ny·levels values on the root, unused elsewhere; lent to the plan when the plan is made) and posts every rank's
part at once. Serial runs copy. Equal to `distribute_field!` level by level, without a message and a tile copy per level
and rank."""
function distribute_levels!(destination::DenseArray{T,4},root_values,tile::Tile2D,context::ParallelContext,
                            buffer::Vector{T}) where T
    _assert_mpi_thread(context)
    if !context.enabled
        copyto!(destination,root_values); return destination
    end
    plan=transfer_plan(context,T,_global_level_dims(destination,tile),tile.process_grid;axes=(2,3),schedule=:batched,
        threads=true,buffer=buffer)
    DistributedBridge.scatter!(destination,isroot(context) ? root_values : nothing,plan)
end

"""The reverse of `distribute_levels!` (the adjoint): the root's `destination` (n, nx, ny, levels) receives every rank's
tile `values` (n, lx, ly, levels) in one message per rank, through `buffer` and the same plan. Serial runs copy."""
function gather_levels!(destination,values::DenseArray{T,4},tile::Tile2D,context::ParallelContext,
                        buffer::Vector{T}) where T
    _assert_mpi_thread(context)
    if !context.enabled
        copyto!(destination,values); return destination
    end
    plan=transfer_plan(context,T,_global_level_dims(values,tile),tile.process_grid;axes=(2,3),schedule=:batched,
        threads=true,buffer=buffer)
    DistributedBridge.gather!(isroot(context) ? destination : nothing,values,plan)
    destination
end

"""In-place `gather_field`: the root fills `destination` (the global shape) with every rank's tile `values`. Serial runs
copy.

Without `tag`, through the context's sequential `TransferPlan` for the shape (threaded copies on the root): the arrays
must be dense, of one element type (a wrong one aborts the job), and `scratch` is lent to the plan as the root's packing
buffer when it is a `Vector` of that type (else the plan keeps its own of one tile). With `tag` (the camera and spherical
views, until they move to DistributedBridge), the older path: one message per rank with that tag, received through
`scratch` (at least one tile's length), any arrays, converted on copy. Choose per call site: every rank of a call must
take the same path. No array is allocated."""
function gather_field!(destination::AbstractArray,values::AbstractArray,tile::Tile2D,context::ParallelContext,
                       scratch::AbstractVector;tag::Union{Nothing,Int}=nothing)
    _assert_mpi_thread(context)
    n=ndims(values)
    if !context.enabled
        copyto!(destination,values); return destination
    end
    if tag===nothing
        T=eltype(values)
        plan=transfer_plan(context,T,_global_dims(values,tile),tile.process_grid;threads=true,
            buffer=_lendable(scratch,T,values,tile,context))
        DistributedBridge.gather!(isroot(context) ? destination : nothing,values,plan)
        return destination
    end
    if !isroot(context)
        MPI.Send(values,context.comm;dest=context.root,tag=tag); return destination
    end
    for rank in 0:context.size-1
        t=tile_for_rank(tile.global_nx,tile.global_ny,rank,context.size;grid=tile.process_grid)
        inds=(ntuple(_->Colon(),n-2)...,t.xrange,t.yrange)
        if rank==context.root
            _threaded_copy!(view(destination,inds...),values)
        else
            shape=(size(destination)[1:n-2]...,length(t.xrange),length(t.yrange))
            buffer=view(scratch,1:prod(shape)); MPI.Recv!(buffer,context.comm;source=rank,tag=tag)
            _threaded_copy!(view(destination,inds...),reshape(buffer,shape))
        end
    end
    destination
end

"""In-place `distribute_field`: every rank's `destination` (its local tile) receives its part of the root's
`root_values`. Serial runs copy. Without `tag`, through the context's sequential `TransferPlan` (dense arrays of one
element type; `scratch` lent as in `gather_field!`); with `tag`, the older path of the views, sent through `scratch` (at
least one tile's length). No array is allocated."""
function distribute_field!(destination::AbstractArray,root_values,tile::Tile2D,context::ParallelContext,
                           scratch::AbstractVector;tag::Union{Nothing,Int}=nothing)
    _assert_mpi_thread(context)
    n=ndims(destination)
    if !context.enabled
        copyto!(destination,root_values); return destination
    end
    if tag===nothing
        T=eltype(destination)
        plan=transfer_plan(context,T,_global_dims(destination,tile),tile.process_grid;threads=true,
            buffer=_lendable(scratch,T,destination,tile,context))
        DistributedBridge.scatter!(destination,isroot(context) ? root_values : nothing,plan)
        return destination
    end
    if !isroot(context)
        MPI.Recv!(destination,context.comm;source=context.root,tag=tag); return destination
    end
    for rank in 0:context.size-1
        t=tile_for_rank(tile.global_nx,tile.global_ny,rank,context.size;grid=tile.process_grid)
        inds=(ntuple(_->Colon(),n-2)...,t.xrange,t.yrange)
        if rank==context.root
            _threaded_copy!(destination,view(root_values,inds...))
        else
            shape=(size(destination)[1:n-2]...,length(t.xrange),length(t.yrange))
            buffer=view(scratch,1:prod(shape)); _threaded_copy!(reshape(buffer,shape),view(root_values,inds...))
            MPI.Send(buffer,context.comm;dest=rank,tag=tag)
        end
    end
    destination
end

_rank_at(tile::Tile2D,cx::Int,cy::Int) =
    0 <= cx < tile.process_grid[1] && 0 <= cy < tile.process_grid[2] ? cy*tile.process_grid[1]+cx : nothing

"""Return a halo-padded copy of a distributed field.

The final two axes are spatial. X boundaries are exchanged first, then Y
boundaries including the new X halos, which also transfers corner values.
Physical domain boundaries use edge replication.
"""
function exchange_halos(field::DistributedField,context::ParallelContext,width::Int)
    width >= 0 || throw(ArgumentError("halo width must be non-negative"))
    width==0 && return copy(field.values)
    lx,ly=size(field.values,ndims(field.values)-1),size(field.values,ndims(field.values))
    width<=min(lx,ly) || throw(ArgumentError("halo width exceeds local tile extent"))
    lead=size(field.values)[1:end-2]
    padded=Array{eltype(field.values)}(undef,(lead...,lx+2width,ly+2width))
    center=(ntuple(_->Colon(),length(lead))...,width+1:width+lx,width+1:width+ly)
    @views padded[center...].=field.values
    cx,cy=field.tile.coordinates
    left=_rank_at(field.tile,cx-1,cy); right=_rank_at(field.tile,cx+1,cy)
    prefix=ntuple(_->Colon(),length(lead))

    left_recv=Array{eltype(field.values)}(undef,(lead...,width,ly))
    right_recv=similar(left_recv)
    if context.enabled
        _assert_mpi_thread(context)
        send_right=copy(@view field.values[prefix...,lx-width+1:lx,:])
        send_left=copy(@view field.values[prefix...,1:width,:])
        left===nothing && (@views left_recv.=field.values[prefix...,1:1,:])
        right===nothing && (@views right_recv.=field.values[prefix...,lx:lx,:])
        MPI.Sendrecv!(send_right,left_recv,context.comm;dest=something(right,MPI.PROC_NULL),sendtag=201,
            source=something(left,MPI.PROC_NULL),recvtag=201)
        MPI.Sendrecv!(send_left,right_recv,context.comm;dest=something(left,MPI.PROC_NULL),sendtag=202,
            source=something(right,MPI.PROC_NULL),recvtag=202)
    else
        @views left_recv.=field.values[prefix...,1:1,:]
        @views right_recv.=field.values[prefix...,lx:lx,:]
    end
    @views padded[prefix...,1:width,width+1:width+ly].=left_recv
    @views padded[prefix...,width+lx+1:width+lx+width,width+1:width+ly].=right_recv

    down=_rank_at(field.tile,cx,cy-1); up=_rank_at(field.tile,cx,cy+1)
    lower_recv=Array{eltype(field.values)}(undef,(lead...,lx+2width,width))
    upper_recv=similar(lower_recv)
    if context.enabled
        send_up=copy(@view padded[prefix...,:,width+ly-width+1:width+ly])
        send_down=copy(@view padded[prefix...,:,width+1:width+width])
        down===nothing && (@views lower_recv.=padded[prefix...,:,width+1:width+1])
        up===nothing && (@views upper_recv.=padded[prefix...,:,width+ly:width+ly])
        MPI.Sendrecv!(send_up,lower_recv,context.comm;dest=something(up,MPI.PROC_NULL),sendtag=203,
            source=something(down,MPI.PROC_NULL),recvtag=203)
        MPI.Sendrecv!(send_down,upper_recv,context.comm;dest=something(down,MPI.PROC_NULL),sendtag=204,
            source=something(up,MPI.PROC_NULL),recvtag=204)
    else
        @views lower_recv.=padded[prefix...,:,width+1:width+1]
        @views upper_recv.=padded[prefix...,:,width+ly:width+ly]
    end
    @views padded[prefix...,:,1:width].=lower_recv
    @views padded[prefix...,:,width+ly+1:width+ly+width].=upper_recv
    padded
end

"""
Transpose of `exchange_halos`: the cotangent of a halo-padded copy (`padded_bar`, the size `exchange_halos` returns) pulled
back to the rank's own values. Each halo's cotangent goes back to the rank its values came from (the Y stage first, then
X, the reverse of the forward); at a physical boundary the replicated edge row or column receives the sum.
"""
function exchange_halos_vjp(padded_bar::AbstractArray,tile::Tile2D,context::ParallelContext,width::Int)
    width==0 && return copy(padded_bar)
    P=copy(padded_bar)
    lead=size(P)[1:end-2]; prefix=ntuple(_->Colon(),length(lead))
    lx=size(P,ndims(P)-1)-2width; ly=size(P,ndims(P))-2width
    cx,cy=tile.coordinates
    down=_rank_at(tile,cx,cy-1); up=_rank_at(tile,cx,cy+1)
    lower=copy(@view P[prefix...,:,1:width]); upper=copy(@view P[prefix...,:,width+ly+1:width+ly+width])
    from_up=zeros(eltype(P),size(lower)); from_down=zeros(eltype(P),size(upper))
    if context.enabled
        _assert_mpi_thread(context)
        MPI.Sendrecv!(lower,from_up,context.comm;dest=something(down,MPI.PROC_NULL),sendtag=213,
            source=something(up,MPI.PROC_NULL),recvtag=213)
        MPI.Sendrecv!(upper,from_down,context.comm;dest=something(up,MPI.PROC_NULL),sendtag=214,
            source=something(down,MPI.PROC_NULL),recvtag=214)
    end
    # my upper boundary rows were the lower halo of `up`; my lower boundary rows the upper halo of `down`
    up===nothing ? (@views P[prefix...,:,width+ly:width+ly].+=sum(upper;dims=ndims(P))) :
        (@views P[prefix...,:,width+ly-width+1:width+ly].+=from_up)
    down===nothing ? (@views P[prefix...,:,width+1:width+1].+=sum(lower;dims=ndims(P))) :
        (@views P[prefix...,:,width+1:width+width].+=from_down)
    rows=width+1:width+ly
    left=_rank_at(tile,cx-1,cy); right=_rank_at(tile,cx+1,cy)
    lefth=copy(@view P[prefix...,1:width,rows]); righth=copy(@view P[prefix...,width+lx+1:width+lx+width,rows])
    from_right=zeros(eltype(P),size(lefth)); from_left=zeros(eltype(P),size(righth))
    if context.enabled
        MPI.Sendrecv!(lefth,from_right,context.comm;dest=something(left,MPI.PROC_NULL),sendtag=211,
            source=something(right,MPI.PROC_NULL),recvtag=211)
        MPI.Sendrecv!(righth,from_left,context.comm;dest=something(right,MPI.PROC_NULL),sendtag=212,
            source=something(left,MPI.PROC_NULL),recvtag=212)
    end
    right===nothing ? (@views P[prefix...,width+lx:width+lx,rows].+=sum(righth;dims=ndims(P)-1)) :
        (@views P[prefix...,width+lx-width+1:width+lx,rows].+=from_right)
    left===nothing ? (@views P[prefix...,width+1:width+1,rows].+=sum(lefth;dims=ndims(P)-1)) :
        (@views P[prefix...,width+1:width+width,rows].+=from_left)
    return P[prefix...,width+1:width+lx,rows]
end

"""Buffers of `exchange_halos!` and `exchange_halos_vjp!` for one nz×lx×ly tile and halo width, allocated once."""
struct HaloWork{T}
    width::Int
    padded::Array{T,3}          # nz×(lx+2width)×(ly+2width)
    xstrips::NTuple{4,Array{T,3}}   # nz×width×ly: send and receive strips of the X stage
    ystrips::NTuple{4,Array{T,3}}   # nz×(lx+2width)×width: those of the Y stage
end
function HaloWork(::Type{T},nz::Int,lx::Int,ly::Int,width::Int) where T
    width<=min(lx,ly) || throw(ArgumentError("halo width exceeds local tile extent"))
    x()=zeros(T,nz,width,ly); y()=zeros(T,nz,lx+2width,width)
    HaloWork{T}(width,zeros(T,nz,lx+2width,ly+2width),(x(),x(),x(),x()),(y(),y(),y(),y()))
end

"""In-place `exchange_halos` of a rank's nz×lx×ly `values` into `work.padded` (returned), with the same messages."""
function exchange_halos!(work::HaloWork,values::AbstractArray{<:Any,3},tile::Tile2D,context::ParallelContext)
    width=work.width; padded=work.padded; nz,lx,ly=size(values)
    size(padded)==(nz,lx+2width,ly+2width) || throw(DimensionMismatch("halo buffers are for another tile"))
    @views padded[:,width+1:width+lx,width+1:width+ly].=values
    cx,cy=tile.coordinates
    left=_rank_at(tile,cx-1,cy); right=_rank_at(tile,cx+1,cy)
    send_right,send_left,left_recv,right_recv=work.xstrips
    if context.enabled
        _assert_mpi_thread(context)
        @views send_right.=values[:,lx-width+1:lx,:]; @views send_left.=values[:,1:width,:]
        left===nothing && (@views left_recv.=values[:,1:1,:])
        right===nothing && (@views right_recv.=values[:,lx:lx,:])
        MPI.Sendrecv!(send_right,left_recv,context.comm;dest=something(right,MPI.PROC_NULL),sendtag=201,
            source=something(left,MPI.PROC_NULL),recvtag=201)
        MPI.Sendrecv!(send_left,right_recv,context.comm;dest=something(left,MPI.PROC_NULL),sendtag=202,
            source=something(right,MPI.PROC_NULL),recvtag=202)
    else
        @views left_recv.=values[:,1:1,:]
        @views right_recv.=values[:,lx:lx,:]
    end
    @views padded[:,1:width,width+1:width+ly].=left_recv
    @views padded[:,width+lx+1:width+lx+width,width+1:width+ly].=right_recv
    down=_rank_at(tile,cx,cy-1); up=_rank_at(tile,cx,cy+1)
    send_up,send_down,lower_recv,upper_recv=work.ystrips
    if context.enabled
        @views send_up.=padded[:,:,width+ly-width+1:width+ly]; @views send_down.=padded[:,:,width+1:width+width]
        down===nothing && (@views lower_recv.=padded[:,:,width+1:width+1])
        up===nothing && (@views upper_recv.=padded[:,:,width+ly:width+ly])
        MPI.Sendrecv!(send_up,lower_recv,context.comm;dest=something(up,MPI.PROC_NULL),sendtag=203,
            source=something(down,MPI.PROC_NULL),recvtag=203)
        MPI.Sendrecv!(send_down,upper_recv,context.comm;dest=something(down,MPI.PROC_NULL),sendtag=204,
            source=something(up,MPI.PROC_NULL),recvtag=204)
    else
        @views lower_recv.=padded[:,:,width+1:width+1]
        @views upper_recv.=padded[:,:,width+ly:width+ly]
    end
    @views padded[:,:,1:width].=lower_recv
    @views padded[:,:,width+ly+1:width+ly+width].=upper_recv
    padded
end

"""In-place `exchange_halos_vjp`: `work.padded` holds the cotangent of the padded copy and is overwritten; returns a
view of its centre, the cotangent of the rank's own values."""
function exchange_halos_vjp!(work::HaloWork,tile::Tile2D,context::ParallelContext)
    width=work.width; P=work.padded
    lx=size(P,2)-2width; ly=size(P,3)-2width
    cx,cy=tile.coordinates
    down=_rank_at(tile,cx,cy-1); up=_rank_at(tile,cx,cy+1)
    lower,upper,from_up,from_down=work.ystrips
    @views lower.=P[:,:,1:width]; @views upper.=P[:,:,width+ly+1:width+ly+width]
    fill!(from_up,0); fill!(from_down,0)
    if context.enabled
        _assert_mpi_thread(context)
        MPI.Sendrecv!(lower,from_up,context.comm;dest=something(down,MPI.PROC_NULL),sendtag=213,
            source=something(up,MPI.PROC_NULL),recvtag=213)
        MPI.Sendrecv!(upper,from_down,context.comm;dest=something(up,MPI.PROC_NULL),sendtag=214,
            source=something(down,MPI.PROC_NULL),recvtag=214)
    end
    # my upper boundary rows were the lower halo of `up`; my lower boundary rows the upper halo of `down`
    up===nothing ? _add_strip_sum!(P,upper,3,width+ly) : (@views P[:,:,width+ly-width+1:width+ly].+=from_up)
    down===nothing ? _add_strip_sum!(P,lower,3,width+1) : (@views P[:,:,width+1:width+width].+=from_down)
    rows=width+1:width+ly
    left=_rank_at(tile,cx-1,cy); right=_rank_at(tile,cx+1,cy)
    lefth,righth,from_right,from_left=work.xstrips
    @views lefth.=P[:,1:width,rows]; @views righth.=P[:,width+lx+1:width+lx+width,rows]
    fill!(from_right,0); fill!(from_left,0)
    if context.enabled
        MPI.Sendrecv!(lefth,from_right,context.comm;dest=something(left,MPI.PROC_NULL),sendtag=211,
            source=something(right,MPI.PROC_NULL),recvtag=211)
        MPI.Sendrecv!(righth,from_left,context.comm;dest=something(right,MPI.PROC_NULL),sendtag=212,
            source=something(left,MPI.PROC_NULL),recvtag=212)
    end
    right===nothing ? _add_strip_sum!(P,righth,2,width+lx;rows) :
        (@views P[:,width+lx-width+1:width+lx,rows].+=from_right)
    left===nothing ? _add_strip_sum!(P,lefth,2,width+1;rows) : (@views P[:,width+1:width+width,rows].+=from_left)
    @view P[:,width+1:width+lx,rows]
end
"""P[.., index, ..] += sum of `strip` over `dimension` (2: x, rows `rows` of y; 3: y), as `sum(strip;dims)` would."""
function _add_strip_sum!(P,strip,dimension,index;rows=axes(P,3))
    w=size(strip,dimension)
    if dimension==3
        for i in axes(strip,2),k in axes(strip,1)
            s=strip[k,i,1]; for o in 2:w; s+=strip[k,i,o]; end
            P[k,i,index]+=s
        end
    else
        for (j,jj) in enumerate(rows),k in axes(strip,1)
            s=strip[k,1,j]; for o in 2:w; s+=strip[k,o,j]; end
            P[k,index,jj]+=s
        end
    end
    P
end

"""Copy one rank-local atmosphere. The returned object owns no global arrays."""
function local_atmosphere(atmosphere::Atmosphere3D,tile::Tile2D)
    g = atmosphere.grid
    grid = Grid3D(g.vertical,copy(g.x[tile.xrange]),copy(g.y[tile.yrange]),g.view,tile_frame(g.frame,tile.xrange,tile.yrange))
    cut(value) = value === nothing ? nothing : _tile_array(value,tile)
    B = atmosphere.magnetic_field
    local_B = B === nothing ? nothing : MagneticField3D(cut(B.Bx),cut(B.By),cut(B.Bz))
    Atmosphere3D(grid,cut(atmosphere.temperature),cut(atmosphere.vx),cut(atmosphere.vy),
        cut(atmosphere.vz),cut(atmosphere.vturb);magnetic_field=local_B,pgas=cut(atmosphere.pgas),
        rho=cut(atmosphere.rho),ne=cut(atmosphere.ne),z=cut(atmosphere.z),logtau500=cut(atmosphere.logtau500),
        chi500=cut(atmosphere.chi500),h_neutral=cut(atmosphere.h_neutral),h_proton=cut(atmosphere.h_proton),
        column_heights=atmosphere.column_heights)
end

abstract type AbstractGPUCoordinator end
struct RootGPUCoordinator{F} <: AbstractGPUCoordinator
    launcher::F
    launcher_rank::Int
end
RootGPUCoordinator(launcher;launcher_rank=0) = RootGPUCoordinator(launcher,launcher_rank)

"""Execute a GPU control-plane operation on exactly one MPI rank.

The launcher should manage a persistent worker. Its result remains on the
launcher rank; subsequent distributed staging/scatter is a separate operation.
"""
function _gpu_timeout(context::ParallelContext,name::AbstractString,configured::Float64)
    raw=get(ENV,name,"")
    isempty(raw) && return configured
    value=tryparse(Float64,raw)
    value===nothing && throw(ArgumentError("$name must be a number of seconds"))
    value>=0 || throw(ArgumentError("$name must be zero (disabled) or positive"))
    value
end

function _gpu_diagnostics_directory(context::ParallelContext)
    configured=get(ENV,"FFNO_GPU_DIAGNOSTICS_DIR",context.options.gpu_diagnostics_directory)
    !isempty(configured) && return configured
    job_id=get(ENV,"SLURM_JOB_ID","")
    isempty(job_id) ? "" : abspath("gpu-control-diagnostics-slurm-$job_id")
end

# Bytes of the agreement after rank 0's status: a peer acknowledges the status; rank 0 lets every peer proceed to the
# post-launch barrier once all have acknowledged, and cancels the call on every peer otherwise.
const _GPU_STATUS_ACK=0x01
const _GPU_STATUS_PROCEED=0x02
const _GPU_STATUS_CANCEL=0x03
# (functions of their own, so that the MPI tests can make one of them fail)
_acknowledge_gpu_status(control)=(write(control,_GPU_STATUS_ACK); flush(control); nothing)
_let_gpu_peer_proceed(socket)=(write(socket,_GPU_STATUS_PROCEED); flush(socket); nothing)
"""How long a peer waits for rank 0's PROCEED or CANCEL after acknowledging its status [s; 0: no limit]. Rank 0 sends
one as soon as every acknowledgement has arrived or its wait for them (`connect_timeout`) has ended; with no connect
timeout that wait ends when every peer has acknowledged or, at its status timeout, closed its connection. Twice that
bound leaves room for a slow rank 0."""
_gpu_decision_timeout(connect_timeout,status_timeout)=connect_timeout>0 ? 2connect_timeout :
    status_timeout>0 ? 2status_timeout : 0.0
"""Rank 0's PROCEED or CANCEL byte, within `timeout` seconds (0: no limit). The read is not interrupted on expiry: the
caller aborts the job, since other ranks may wait in the post-launch barrier already."""
function _read_gpu_decision(control,timeout)
    timeout>0 || return read(control,UInt8)
    reply=@async read(control,UInt8)
    timedwait(() -> istaskdone(reply),timeout;pollint=0.01)===:ok ||
        error("no PROCEED or CANCEL from rank 0 within $timeout s of acknowledging its status")
    fetch(reply)
end

"""Runs `f()`, closing every socket of `peers` if it has not returned after `seconds` (0: no limit). Returns "" if it
returned, otherwise what went wrong."""
function _peer_step_error(f,peers,seconds)
    guard=ReentrantLock(); finished=Ref(false); expired=Ref(false)
    timer=seconds>0 ? Timer(seconds) do _
        lock(guard) do
            finished[] && return
            expired[]=true
            foreach(socket -> isopen(socket) && close(socket),peers)
        end
    end : nothing
    try
        f(); ""
    catch exception
        expired[] ? "timed out after $seconds s" : sprint(showerror,exception)
    finally
        lock(() -> finished[]=true,guard)
        timer===nothing || close(timer)
    end
end

function _launch_gpu_control!(coordinator::RootGPUCoordinator,context::ParallelContext,
        diagnostics,args...;kwargs...)
    connect_timeout=_gpu_timeout(context,"FFNO_GPU_CONNECT_TIMEOUT",
        context.options.gpu_connect_timeout_seconds)
    status_timeout=_gpu_timeout(context,"FFNO_GPU_STATUS_TIMEOUT",
        context.options.gpu_status_timeout_seconds)
    set_diagnostic_context!(diagnostics;phase="control_setup")
    diagnostic_checkpoint!(diagnostics,"gpu_control_setup_start";
        connect_timeout_s=connect_timeout,status_timeout_s=status_timeout)

    coordinator.launcher_rank == context.root || throw(ArgumentError("the GPU launcher rank must be the context root, which gathers the fields the launcher works on"))
    _assert_mpi_thread(context)

    # Establish the non-MPI control path before the nested GPU operation. This
    # is the charge-branch pattern that avoids holding an outer MPI collective
    # open while Slurm/NCCL launches overlapping work.
    server=isroot(context) ? listen(ip"0.0.0.0",0) : nothing
    endpoint=mpi_broadcast(isroot(context) ?
        (get(ENV,"FFNO_GPU_CONTROL_HOST",string(getipaddr())),Int(getsockname(server)[2])) : nothing,context)
    # Some MPI transports need root to keep entering MPI until every peer has
    # consumed the serialized endpoint. Finish that exchange before root blocks
    # in accept; otherwise a peer can remain inside Bcast and never connect.
    barrier(context)
    diagnostic_checkpoint!(diagnostics,"gpu_control_endpoint_ready";host=endpoint[1],port=endpoint[2])
    peers=TCPSocket[]
    control=nothing
    if isroot(context)
        ranks=Set{Int}()
        accept_timed_out=Ref(false)
        accept_timer=connect_timeout>0 ? Timer(connect_timeout) do _
            accept_timed_out[]=true
            isopen(server) && close(server)
        end : nothing
        try
            for _ in 1:context.size-1
                socket=accept(server); rank=Int(read(socket,Int32))
                rank in ranks && error("duplicate GPU-control connection from MPI rank $rank")
                push!(ranks,rank); push!(peers,socket)
                diagnostic_event!(diagnostics,"gpu_control_peer_connected";
                    peer_rank=rank,connected=length(ranks),expected=context.size-1)
            end
        catch exception
            accept_timed_out[] && error("timed out after $connect_timeout s accepting GPU-control peers; connected=$(length(ranks))/$(context.size-1)$(diagnostic_location(diagnostics))")
            rethrow(exception)
        finally
            accept_timer===nothing || close(accept_timer)
            isopen(server) && close(server)
        end
    else
        deadline=connect_timeout>0 ? time()+connect_timeout : Inf
        attempts=0
        while control===nothing
            attempts+=1
            try
                control=connect(endpoint[1],endpoint[2])
            catch exception
                time()>=deadline && error("timed out after $connect_timeout s connecting to rank-0 GPU control at $(endpoint[1]):$(endpoint[2]); attempts=$attempts$(diagnostic_location(diagnostics))")
                sleep(0.05)
            end
        end
        write(control,Int32(context.rank)); flush(control)
        diagnostic_checkpoint!(diagnostics,"gpu_control_connected_to_root";attempts=attempts)
    end
    set_diagnostic_context!(diagnostics;phase="prelaunch_barrier")
    diagnostic_checkpoint!(diagnostics,"gpu_prelaunch_barrier_start")
    barrier(context)
    diagnostic_checkpoint!(diagnostics,"gpu_prelaunch_barrier_complete")
    result=nothing; success=true; message=""
    if isroot(context)
        set_diagnostic_context!(diagnostics;phase="launcher")
        launch_start=time()
        diagnostic_checkpoint!(diagnostics,"gpu_launcher_start")
        try
            result=coordinator.launcher(args...;kwargs...)
        catch exception
            success=false; message=sprint(showerror,exception,catch_backtrace())
        end
        diagnostic_checkpoint!(diagnostics,"gpu_launcher_returned";
            seconds=time()-launch_start,success=success)
        notification_errors=String[]
        for socket in peers
            try
                serialize(socket,(success=success,message=message)); flush(socket)
            catch exception
                push!(notification_errors,sprint(showerror,exception))
            end
        end
        # Every rank enters the post-launch barrier, or none does. A write to a peer that has given up waiting can
        # still succeed, so rank 0 waits for every peer's acknowledgement (a peer that gave up has closed its socket)
        # before it lets them proceed. Otherwise it cancels the call on every peer, over connections still open (a
        # late acknowledgement does not close them), and waits until each peer has closed its end (closing first, with
        # an acknowledgement unread, could reset the connection before the cancellation is read); all ranks raise. A
        # peer left without either reply once it has tried to acknowledge (connection lost, or no reply within
        # _gpu_decision_timeout) cannot know whether the others proceeded, and aborts the job; so does rank 0 when
        # telling a peer to proceed fails.
        acknowledgement_error=""
        acknowledgements=Task[]
        if isempty(notification_errors)
            acknowledgements=[@async(read(socket,UInt8)) for socket in peers]
            arrived=connect_timeout>0 ? timedwait(() -> all(istaskdone,acknowledgements),connect_timeout;
                pollint=0.01)===:ok : (foreach(task -> (try wait(task) catch end),acknowledgements); true)
            if !arrived
                acknowledgement_error="not every acknowledgement arrived within $connect_timeout s"
            else
                for task in acknowledgements
                    reply=try fetch(task) catch exception; sprint(showerror,exception) end
                    reply===_GPU_STATUS_ACK && continue
                    acknowledgement_error=reply isa String ? reply : "unexpected GPU-control acknowledgement $reply"
                    break
                end
            end
        end
        if isempty(notification_errors) && isempty(acknowledgement_error)
            diagnostic_checkpoint!(diagnostics,"gpu_status_acknowledged";peers=length(peers))
            for (index,socket) in enumerate(peers)
                try
                    _let_gpu_peer_proceed(socket)
                catch exception
                    # the byte may have reached this peer, and the earlier ones wait in the barrier: none can recover
                    abort_on_rank_failure(ErrorException("GPU control: telling peer $index of $(length(peers)) to proceed to the post-launch barrier failed: $(sprint(showerror,exception))"),
                        catch_backtrace(),context)
                    rethrow()
                end
            end
            foreach(close,peers)
        else
            for socket in peers
                try
                    write(socket,_GPU_STATUS_CANCEL); flush(socket)
                catch
                end
            end
            _peer_step_error(peers,connect_timeout) do     # a peer that does not close in time is closed
                foreach(task -> (try wait(task) catch end),acknowledgements)   # reads still pending on a socket
                foreach(socket -> while !eof(socket) read(socket,UInt8) end,peers)
            end
            foreach(socket -> isopen(socket) && close(socket),peers)
        end
        isempty(notification_errors) || error("failed to notify $(length(notification_errors)) GPU-control peers after launcher return: $(join(notification_errors,"; "))$(diagnostic_location(diagnostics))")
        isempty(acknowledgement_error) || error("GPU-control peers did not acknowledge rank 0's launcher status (a rank stopped waiting for it): $acknowledgement_error$(diagnostic_location(diagnostics))")
    else
        set_diagnostic_context!(diagnostics;phase="status_wait")
        wait_start=time(); timed_out=Ref(false); received=Ref(false); guard=ReentrantLock()
        diagnostic_checkpoint!(diagnostics,"gpu_status_wait_start";timeout_s=status_timeout)
        # the status timeout applies until the status is here; then rank 0 decides whether the ranks proceed, within
        # decision_timeout of the acknowledgement
        timeout_timer=status_timeout>0 ? Timer(status_timeout) do _
            lock(guard) do
                received[] && return
                timed_out[]=true
                isopen(control) && close(control)
            end
        end : nothing
        acknowledged=false; cancelled=false
        status=try
            value=deserialize(control)
            lock(() -> timed_out[] || (received[]=true),guard)
            received[] || error("the status arrived as the timeout closed the connection")
            acknowledged=true       # from here rank 0 may have the acknowledgement, even if writing it fails
            _acknowledge_gpu_status(control)
            reply=_read_gpu_decision(control,_gpu_decision_timeout(connect_timeout,status_timeout))
            cancelled=reply==_GPU_STATUS_CANCEL
            cancelled && error("cancelled")
            reply==_GPU_STATUS_PROCEED || error("unexpected GPU-control reply $reply")
            value
        catch exception
            if timed_out[]
                diagnostic_checkpoint!(diagnostics,"gpu_status_timeout";
                    seconds=time()-wait_start,timeout_s=status_timeout)
                error("timed out after $status_timeout s waiting for rank-0 GPU launcher status$(diagnostic_location(diagnostics))")
            end
            cancelled && error("rank 0 cancelled the GPU-control call after its launcher returned, because another rank did not acknowledge its status$(diagnostic_location(diagnostics))")
            if acknowledged     # the other ranks may wait in the post-launch barrier already
                abort_on_rank_failure(ErrorException("GPU control: lost rank 0 after acknowledging its status, before it said whether to proceed: $(sprint(showerror,exception))$(diagnostic_location(diagnostics))"),
                    catch_backtrace(),context)
                rethrow()
            end
            error("lost rank-0 GPU-control connection: $(sprint(showerror,exception))$(diagnostic_location(diagnostics))")
        finally
            timeout_timer===nothing || close(timeout_timer)
            isopen(control) && close(control)
        end
        success=status.success; message=status.message
        diagnostic_checkpoint!(diagnostics,"gpu_status_received";
            seconds=time()-wait_start,success=success)
    end
    set_diagnostic_context!(diagnostics;phase="postlaunch_barrier")
    diagnostic_checkpoint!(diagnostics,"gpu_postlaunch_barrier_start")
    barrier(context)
    diagnostic_checkpoint!(diagnostics,"gpu_postlaunch_barrier_complete")
    success || error("rank-0 GPU launcher failed:\n$message$(diagnostic_location(diagnostics))")
    set_diagnostic_context!(diagnostics;phase="complete")
    diagnostic_checkpoint!(diagnostics,"gpu_control_complete")
    result
end

function launch_gpu!(coordinator::RootGPUCoordinator,context::ParallelContext,args...;
        diagnostics=nothing,kwargs...)
    coordinator.launcher_rank == context.root || throw(ArgumentError("the GPU launcher rank must be the context root, which gathers the fields the launcher works on"))
    context.enabled || return coordinator.launcher(args...;kwargs...)
    _assert_mpi_thread(context)
    active=diagnostics; owned=false
    directory=_gpu_diagnostics_directory(context)
    if active===nothing && !isempty(directory)
        interval=_gpu_timeout(context,"FFNO_GPU_DIAGNOSTIC_INTERVAL",
            context.options.gpu_diagnostic_interval_seconds)
        active=initialize_gpu_control_diagnostics(context;directory=directory,interval=interval)
        owned=true
    end
    try
        _launch_gpu_control!(coordinator,context,active,args...;kwargs...)
    catch exception
        record_diagnostic_failure!(active,exception,catch_backtrace())
        rethrow(exception)
    finally
        owned && stop_diagnostics!(active)
    end
end
