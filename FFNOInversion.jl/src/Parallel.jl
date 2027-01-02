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

Every message goes through DistributedBridge, on the bridge's communicator (its duplicate of `MPI.COMM_WORLD`): its
collectives, and its plans, each with a tag the library reserves. `plans` caches the run's plans (`transfer_plan`,
`halo_plan`; the spherical views keep theirs on their engines)."""
struct ParallelContext
    enabled::Bool
    rank::Int
    size::Int
    root::Int
    owns_mpi::Bool
    initializing_thread::Int
    options::ParallelOptions
    bridge::DistributedBridge.Context
    plans::Any                  # a PlanCache (defined below)
end
function ParallelContext(bridge::DistributedBridge.Context,root::Int,options::ParallelOptions)
    ParallelContext(DistributedBridge.isparallel(bridge),DistributedBridge.rank(bridge),DistributedBridge.nranks(bridge),
        root,bridge.owns_mpi,bridge.thread,options,bridge,PlanCache())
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

"""Free the context's plans and its communicator, and finalize MPI if this context initialized it (serial contexts too).
Close equilibrium backends first: they own communicators. Safe to call more than once."""
function finalize_parallel!(context::ParallelContext)
    if context.bridge.open
        _assert_mpi_thread(context)
        empty!(context.plans)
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
in all), and FFNOML sends no message of its own. A lookup allocates nothing."""
function transfer_plan(context::ParallelContext,::Type{T},global_dims::NTuple{N,Int},grid::NTuple{2,Int};
                       axes::NTuple{2,Int}=(N-1,N),schedule::Symbol=:sequential,threads::Bool=false,
                       buffer::Union{Nothing,Vector{T}}=nothing) where {T,N}
    key=(T,global_dims,grid,axes,schedule,threads)
    plan=_cached_plan(context,key)
    plan===nothing || return plan::DistributedBridge.TransferPlan{T,N}
    layout=DistributedBridge.CartesianLayout(context.size,(global_dims[axes[1]],global_dims[axes[2]]);grid=grid)
    _cache_plan!(context,key,DistributedBridge.TransferPlan(context.bridge,layout,T,global_dims;axes=axes,
        schedule=schedule,threads=threads,buffer=isroot(context) ? buffer : nothing))
end

"""The context's `DistributedBridge.HaloExchangePlan` for arrays of element type `T` and global size `global_dims` whose
last two dimensions are the (x, y) of the `grid` decomposition, padded by `width = (wx, wy)` with edge replication at the
domain's boundaries: made at the first call and kept on the context, in the cache of `transfer_plan` and under its rules
(the key: these arguments, which every rank of a collective exchange knows). A lookup allocates nothing."""
function halo_plan(context::ParallelContext,::Type{T},global_dims::NTuple{N,Int},grid::NTuple{2,Int},
                   width::NTuple{2,Int}) where {T,N}
    key=(:halo,T,global_dims,grid,width)
    plan=_cached_plan(context,key)
    plan===nothing || return plan::DistributedBridge.HaloExchangePlan{T,N}
    layout=DistributedBridge.CartesianLayout(context.size,(global_dims[N-1],global_dims[N]);grid=grid)
    _cache_plan!(context,key,DistributedBridge.HaloExchangePlan(context.bridge,layout,T,global_dims;width=width,
        boundary=:replicate))
end

# The cached plan of `key`, or nothing; a hit marks it used
function _cached_plan(context::ParallelContext,key)
    cache=context.plans::PlanCache
    cache.clock+=1
    entry=get(cache.entries,hash(key),nothing)
    entry===nothing && return nothing
    entry.key isa typeof(key) && entry.key::typeof(key)==key ||          # typed: no allocation
        error("plan cache: hash collision between $(entry.key) and $key")
    entry.used=cache.clock
    entry.plan
end

# `plan` cached under `key`, replacing the least recently used plan when the cache is full; returns the plan
function _cache_plan!(context::ParallelContext,key,plan)
    cache=context.plans::PlanCache
    if length(cache.entries)>=cache.capacity
        oldest=argmin(e->e.used,values(cache.entries))
        delete!(cache.entries,hash(oldest.key))
    end
    cache.entries[hash(key)]=_CachedPlan(key,plan,cache.clock)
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
    isroot(context) && scratch isa Vector{T} || return nothing          # only the root's buffer is lent
    length(scratch)>=prod(size(local_array)[1:end-2];init=1)*_largest_tile(tile) ? scratch : nothing
end

# the columns of the largest rank's tile: the layout splits each axis into blocks of ⌊n/p⌋ or ⌈n/p⌉ (divrem), so without a
# scan of the ranks
_largest_tile(tile::Tile2D)=cld(tile.global_nx,tile.process_grid[1])*cld(tile.global_ny,tile.process_grid[2])

# the buffer a levels plan gets: the batched plan's, always (the caller sizes it for the whole array); a sequential plan's
# when it holds the largest rank's tile of every level, else nothing (the plan keeps one of its own)
function _lendable_levels(buffer::Vector,schedule::Symbol,local_array::AbstractArray{<:Any,4},tile::Tile2D,
                          context::ParallelContext)
    schedule===:batched && return buffer
    isroot(context) || return nothing                                  # only the root's buffer is lent
    length(buffer)>=size(local_array,1)*size(local_array,4)*_largest_tile(tile) ? buffer : nothing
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
and rank.

`schedule=:sequential` sends one rank's tile at a time instead (the root packs, with threads, and sends each in turn, as
`distribute_field!` does a field): the root needs a buffer of the largest tile's levels only, and `buffer` is lent to the
plan when it holds that many (else the plan keeps one of its own)."""
function distribute_levels!(destination::DenseArray{T,4},root_values,tile::Tile2D,context::ParallelContext,
                            buffer::Vector{T};schedule::Symbol=:batched) where T
    _assert_mpi_thread(context)
    if !context.enabled
        copyto!(destination,root_values); return destination
    end
    plan=transfer_plan(context,T,_global_level_dims(destination,tile),tile.process_grid;axes=(2,3),schedule=schedule,
        threads=true,buffer=_lendable_levels(buffer,schedule,destination,tile,context))
    DistributedBridge.scatter!(destination,isroot(context) ? root_values : nothing,plan)
end

"""The reverse of `distribute_levels!` (the adjoint): the root's `destination` (n, nx, ny, levels) receives every rank's
tile `values` (n, lx, ly, levels) in one message per rank, through `buffer` and the same plan (or the sequential one,
with `schedule=:sequential`). Serial runs copy."""
function gather_levels!(destination,values::DenseArray{T,4},tile::Tile2D,context::ParallelContext,
                        buffer::Vector{T};schedule::Symbol=:batched) where T
    _assert_mpi_thread(context)
    if !context.enabled
        copyto!(destination,values); return destination
    end
    plan=transfer_plan(context,T,_global_level_dims(values,tile),tile.process_grid;axes=(2,3),schedule=schedule,
        threads=true,buffer=_lendable_levels(buffer,schedule,values,tile,context))
    DistributedBridge.gather!(isroot(context) ? destination : nothing,values,plan)
    destination
end

"""In-place `gather_field`: the root fills `destination` (the global shape) with every rank's tile `values`. Serial runs
copy. Through the context's sequential `TransferPlan` for the shape (threaded copies on the root): the arrays must be
dense, of one element type (a wrong one aborts the job), and `scratch` is lent to the plan as the root's packing buffer
when it is a `Vector` of that type and holds the largest tile (else the plan keeps its own of one tile). No array is
allocated."""
function gather_field!(destination::AbstractArray,values::AbstractArray,tile::Tile2D,context::ParallelContext,
                       scratch::AbstractVector)
    _assert_mpi_thread(context)
    if !context.enabled
        copyto!(destination,values); return destination
    end
    T=eltype(values)
    plan=transfer_plan(context,T,_global_dims(values,tile),tile.process_grid;threads=true,
        buffer=_lendable(scratch,T,values,tile,context))
    DistributedBridge.gather!(isroot(context) ? destination : nothing,values,plan)
    destination
end

"""In-place `distribute_field`: every rank's `destination` (its local tile) receives its part of the root's
`root_values`. Serial runs copy. Through the context's sequential `TransferPlan` (dense arrays of one element type;
`scratch` lent as in `gather_field!`). No array is allocated."""
function distribute_field!(destination::AbstractArray,root_values,tile::Tile2D,context::ParallelContext,
                           scratch::AbstractVector)
    _assert_mpi_thread(context)
    if !context.enabled
        copyto!(destination,root_values); return destination
    end
    T=eltype(destination)
    plan=transfer_plan(context,T,_global_dims(destination,tile),tile.process_grid;threads=true,
        buffer=_lendable(scratch,T,destination,tile,context))
    DistributedBridge.scatter!(destination,isroot(context) ? root_values : nothing,plan)
    destination
end

_rank_at(tile::Tile2D,cx::Int,cy::Int) =
    0 <= cx < tile.process_grid[1] && 0 <= cy < tile.process_grid[2] ? cy*tile.process_grid[1]+cx : nothing

"""Return a halo-padded copy of a distributed field.

The final two axes are spatial. X boundaries are exchanged first, then Y
boundaries including the new X halos, which also transfers corner values.
Physical domain boundaries use edge replication. Through the context's
`DistributedBridge.HaloExchangePlan` for the shape and width (`halo_plan`).
"""
function exchange_halos(field::DistributedField,context::ParallelContext,width::Int)
    width >= 0 || throw(ArgumentError("halo width must be non-negative"))
    width==0 && return copy(field.values)
    T=eltype(field.values)
    plan=halo_plan(context,T,field.global_shape,field.tile.process_grid,(width,width))
    values=field.values isa Array ? field.values : Array{T}(field.values)
    DistributedBridge.exchange_halos!(Array{T}(undef,DistributedBridge.padded_dims(plan)),values,plan)
end

"""
Transpose of `exchange_halos`: the cotangent of a halo-padded copy (`padded_bar`, the size `exchange_halos` returns) pulled
back to the rank's own values. Each halo's cotangent goes back to the rank its values came from (the Y stage first, then
X, the reverse of the forward); at a physical boundary the replicated edge row or column receives the sum.
"""
function exchange_halos_vjp(padded_bar::AbstractArray,tile::Tile2D,context::ParallelContext,width::Int)
    width==0 && return copy(padded_bar)
    T=eltype(padded_bar); lead=size(padded_bar)[1:end-2]
    plan=halo_plan(context,T,(lead...,tile.global_nx,tile.global_ny),tile.process_grid,(width,width))
    DistributedBridge.exchange_halos_adjoint!(Array{T}(undef,DistributedBridge.local_dims(plan)),Array{T}(padded_bar),plan)
end

"""Buffers of `exchange_halos!` and `exchange_halos_vjp!` for one nz×lx×ly tile and halo width, allocated once (the
messages' buffers are the halo plan's)."""
struct HaloWork{T}
    width::Int
    padded::Array{T,3}          # nz×(lx+2width)×(ly+2width)
    centre::Array{T,3}          # nz×lx×ly: the cotangent `exchange_halos_vjp!` returns, or a copy of a block not an Array{T,3}
end
function HaloWork(::Type{T},nz::Int,lx::Int,ly::Int,width::Int) where T
    width<=min(lx,ly) || throw(ArgumentError("halo width exceeds local tile extent"))
    HaloWork{T}(width,zeros(T,nz,lx+2width,ly+2width),zeros(T,nz,lx,ly))
end

"""In-place `exchange_halos` of a rank's nz×lx×ly `values` into `work.padded` (returned), with the same messages."""
function exchange_halos!(work::HaloWork{T},values::AbstractArray{<:Any,3},tile::Tile2D,context::ParallelContext) where T
    width=work.width; nz,lx,ly=size(values)
    size(work.padded)==(nz,lx+2width,ly+2width) || throw(DimensionMismatch("halo buffers are for another tile"))
    plan=halo_plan(context,T,(nz,tile.global_nx,tile.global_ny),tile.process_grid,(width,width))
    block=values isa Array{T,3} ? values : copyto!(work.centre,values)
    DistributedBridge.exchange_halos!(work.padded,block,plan)
end

"""In-place `exchange_halos_vjp`: `work.padded` holds the cotangent of the padded copy and is overwritten; returns
`work.centre`, the cotangent of the rank's own values."""
function exchange_halos_vjp!(work::HaloWork{T},tile::Tile2D,context::ParallelContext) where T
    plan=halo_plan(context,T,(size(work.padded,1),tile.global_nx,tile.global_ny),tile.process_grid,(work.width,work.width))
    DistributedBridge.exchange_halos_adjoint!(work.centre,work.padded,plan)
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

# DistributedBridge.root_execute's steps, into the GPU-control diagnostics under the names they have always had there
# (gpu_status_timeout, ...); nothing without diagnostics
_gpu_events(::Nothing)=nothing
_gpu_events(diagnostics)=function(kind,name;data...)
    kind===:phase ? set_diagnostic_context!(diagnostics;phase=name) :
    kind===:checkpoint ? diagnostic_checkpoint!(diagnostics,"gpu_"*name;data...) :
    diagnostic_event!(diagnostics,"gpu_"*name;data...)
end

"""Runs `coordinator.launcher(args...;kwargs...)` on the launcher rank (the context's root) while every other rank waits
for its verdict outside MPI (`DistributedBridge.root_execute`: a TCP connection per call, the agreement on the status,
an abort when a rank may be left in the final barrier). The launcher's result stays on the root; every rank throws
when it throws. `FFNO_GPU_CONNECT_TIMEOUT`, `FFNO_GPU_STATUS_TIMEOUT` and `FFNO_GPU_CONTROL_HOST` override the
options; the steps go to the GPU-control diagnostics (`FFNO_GPU_DIAGNOSTICS_DIR`), whose location is added to an
error's message."""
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
        DistributedBridge.root_execute(() -> coordinator.launcher(args...;kwargs...),context.bridge;
            connect_timeout=_gpu_timeout(context,"FFNO_GPU_CONNECT_TIMEOUT",context.options.gpu_connect_timeout_seconds),
            status_timeout=_gpu_timeout(context,"FFNO_GPU_STATUS_TIMEOUT",context.options.gpu_status_timeout_seconds),
            host=get(ENV,"FFNO_GPU_CONTROL_HOST",nothing),label="FFNO_RANK_FAILURE",events=_gpu_events(active))
    catch exception
        record_diagnostic_failure!(active,exception,catch_backtrace())
        location=diagnostic_location(active)
        isempty(location) || !(exception isa ErrorException) || error(exception.msg*location)
        rethrow(exception)
    finally
        owned && stop_diagnostics!(active)
    end
end
