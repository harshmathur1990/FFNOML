# Derivative products of a population-mesh species with the column work on every rank, as the forward does it
# (`_predict_from_rank_meshes!`): each rank maps its own columns' feature tangents onto the mesh and the mesh-population
# tangents back to its columns (or the transposes), rank 0 gathers only the mesh tangents and runs the FFNO product.
# Rank 0 alone did all of this for the full map before, on the gathered atmosphere, while the other ranks waited:
# ~9.5 GiB per product on rank 0 of the 252² en024048 inversion. The same per-column arithmetic: the same bits.

"""The state of one linearization for the rank-mesh derivative products of one species: the local atmosphere fields it
belongs to (copies), its mesh features and mesh populations on this rank's columns, and on rank 0 the global mesh
features with their FFNO request key (the root model's `last_version` when they were predicted) and request atmosphere;
and the products' work arrays, all kept between products and linearizations (a new state overwrites them). W: the element type of the FFNO's mesh tangents and cotangents
across MPI (`_population_wire_type`): Float32 for the FSDP service, whose values cross its socket as Float32 anyway, so
half the bytes give the same bits."""
mutable struct RankMeshDerivatives{T,W}
    key::Any                            # the local atmosphere fields (_feature_inputs), copied
    mesh::Vector{Float64}
    f::Array{Float64,4}                 # 6×nm×lx×ly: local mesh features
    pm::Array{T,4}                      # nm×lx×ly×levels: local mesh populations
    fm_dot::Array{Float32,4}            # 6×nm×lx×ly: local mesh-feature tangent
    fm_bar::Array{W,4}                  # 6×nm×lx×ly: local mesh-feature cotangent
    pm_d::Array{T,4}                    # nm×lx×ly×levels: local mesh-population cotangent (VJP, accumulated)
    pm_w::Array{W,4}                    # nm×lx×ly×levels: local mesh-population tangent, or the cotangent as sent
    scratch32::Vector{Float32}          # one tile of the mesh features (gather_field!, distribute_field!); the three are the
    scratch64::Vector{Float64}          # model's grow-only scratch of their type, shared by every mesh length's state (the
    scratch::Vector{W}                  # plans keep the first buffer they are lent: see `_derivative_scratch`)
    global_f::Any                       # rank 0: 6×nm×nx×ny global mesh features (the forward's gather array)
    version::Int                        # rank 0: their FFNO request key
    request::Any                        # rank 0: (version, the FFNO request atmosphere of global_f)
    global_fm_dot::Array{Float32,4}     # rank 0: 6×nm×nx×ny
    global_fm_bar::Array{W,4}           # rank 0: 6×nm×nx×ny
    global_zm_bar::Array{W,3}           # rank 0: nm×nx×ny (fixed mesh heights: unused)
    global_pm_d::Array{W,4}             # rank 0: nm×nx×ny×levels
end

"""The element type the FFNO product of `model` takes and returns its mesh tangents and cotangents in, for values of
type T: T, except for a model whose own precision is lower (the FSDP service: Float32)."""
_population_wire_type(model,::Type{T}) where T=T

"""Whether the derivative products of `backend` run their column work on every rank: a population-mesh species whose
forward builds the mesh features on every rank, unless rank 0's mesh model serves the spherical views (they read and
add to its full-map mesh tangents and cotangents)."""
_rank_mesh_derivatives(backend::RootDistributedPopulationModel,distributed,context)=
    _rank_mesh_features(backend,distributed) && mpi_broadcast(isroot(context) ?
        backend.root_model isa MeshPopulationModel && !backend.root_model.keep_mesh_tangent &&
        backend.root_model.mesh_population_bar===nothing : nothing,context)

_same_fields(key,inputs)=key!==nothing && length(key)==length(inputs) && all(isequal(a,b) for (a,b) in zip(key,inputs))

"""The `RankMeshDerivatives` of the current local atmosphere (collective): kept while no rank's atmosphere or the mesh
changed, else rebuilt, with the mesh populations of rank 0's last forward when its global mesh features are the same
(otherwise rank 0 predicts them) scattered to the ranks."""
function _rank_mesh_state!(backend,distributed,context,::Type{T}) where T
    model=backend.mesh; a=distributed.local_atmosphere; root=isroot(context); tile=distributed.tile
    grid=distributed.global_grid; levels=backend.levels
    _distributed_mesh_for!(model,a,context)
    s=get(model.buffers,:rank_mesh,nothing); inputs=_feature_inputs(a)
    current=s isa RankMeshDerivatives{T} && s.mesh==model.mesh && _same_fields(s.key,inputs)
    allreduce_max(current ? 0 : 1,context)==0 && return s
    nm=length(model.mesh); nx,ny=length(grid.x),length(grid.y); lx,ly=size(a.temperature,2),size(a.temperature,3)
    if !(s isa RankMeshDerivatives{T} && size(s.f)==(6,nm,lx,ly) && size(s.pm,4)==levels)
        tilemax=maximum(length(t.xrange)*length(t.yrange) for t in
            (tile_for_rank(nx,ny,r,context.size;grid=tile.process_grid) for r in 0:context.size-1))
        g(dims...)=root ? dims : map(_->0,dims)
        W=mpi_broadcast(root ? _population_wire_type(backend.root_model.inner,T) : nothing,context)
        pm_d=zeros(T,nm,lx,ly,levels)
        s=RankMeshDerivatives{T,W}(nothing,Float64[],zeros(6,nm,lx,ly),zeros(T,nm,lx,ly,levels),zeros(Float32,6,nm,lx,ly),
            zeros(W,6,nm,lx,ly),pm_d,W===T ? pm_d : zeros(W,nm,lx,ly,levels),_derivative_scratch(model,Float32,6nm*tilemax),
            _derivative_scratch(model,Float64,6nm*tilemax),_derivative_scratch(model,W,6nm*tilemax),nothing,0,nothing,
            zeros(Float32,g(6,nm,nx,ny)...),zeros(W,g(6,nm,nx,ny)...),zeros(W,g(nm,nx,ny)...),zeros(W,g(nm,nx,ny,levels)...))
        model.buffers[:rank_mesh]=s
        _log_line(context,"DERIVATIVE buffers (allocated once): rank-mesh products, $nm mesh heights, $levels levels")
    end
    _mesh_features!(s.f,model,a)
    s.mesh==model.mesh || (s.request=nothing)        # new mesh heights: a new request atmosphere
    # rank 0 gathers into the forward's kept array (`_predict_from_rank_meshes!`) and builds the request atmosphere at
    # once, so that a later forward may overwrite it
    root && (s.global_f=_mesh_buffer(model,:global_features,Float64,6,nm,nx,ny))
    gather_field!(root ? s.global_f : s.f,s.f,tile,context,s.scratch64)
    pm=launch_gpu!(RootGPUCoordinator(() -> begin
        p=_mesh_populations(backend.root_model,grid,s.global_f,T,levels)
        s.version=backend.root_model.last_version   # the last forward's key when the features are its own: SAME_INPUTS
        _rank_mesh_request(s,backend,grid)
        p
    end;launcher_rank=context.root),context)
    distribute_levels!(s.pm,root ? pm : nothing,tile,context,_packed_buffer!(backend.packed,T,root ? length(pm) : 0))
    key=_copy_fields!(s.key===nothing ? nothing : (s.mesh,s.key),model.mesh,inputs); s.mesh=key[1]; s.key=key[2]
    s
end

"""The model's grow-only scratch of element type `S`, of at least `n` values: one per type for every mesh length (the
Float64 one is the forward's feature-gather scratch, `_gather_scratch`). A cached transfer plan keeps the buffer it was
first lent, so a fresh scratch per mesh length would stay alive in the plans of every length seen; this one grows in place
instead, and the plans of every length share it."""
_derivative_scratch(model,::Type{S},n::Int) where S=
    _grow_buffer!(model,S===Float64 ? :gather_scratch : (:derivative_scratch,S),S,n)

"""Rank 0's FFNO request atmosphere of the state's global mesh features: built with the state (in place after the first
state), kept for its products."""
function _rank_mesh_request(s,backend,grid)
    s.request!==nothing && s.request[1]==s.version && return s.request[2]
    m=s.request===nothing ? _mesh_atmosphere(backend.root_model,grid,s.global_f) : _mesh_atmosphere!(s.request[2],s.global_f)
    s.request=(s.version,m)
    m
end

function _rank_mesh_jvp!(out,backend,distributed,d,context,e)
    T=eltype(out); s=_rank_mesh_state!(backend,distributed,context,T); model=backend.mesh
    a=distributed.local_atmosphere; tile=distributed.tile; root=isroot(context); grid=distributed.global_grid
    _feature_tangent!(e.features,a,d)
    _mesh_tangents!(s.fm_dot,model,a,s.f,e.features,d.z)
    gather_field!(root ? s.global_fm_dot : s.fm_dot,s.fm_dot,tile,context,s.scratch32)
    launch_gpu!(RootGPUCoordinator(() -> begin
        inner=backend.root_model.inner; fill!(s.global_pm_d,0)
        set_population_inputs_key!(inner,s.version)
        population_jvp!(s.global_pm_d,inner,_rank_mesh_request(s,backend,grid),s.global_fm_dot)
        nothing
    end;launcher_rank=context.root),context)
    distribute_levels!(s.pm_w,root ? s.global_pm_d : nothing,tile,context,
        _packed_buffer!(backend.packed,eltype(s.pm_w),root ? length(s.global_pm_d) : 0))
    _mesh_back_map_jvp!(out,model,a,s.pm,s.pm_w,d.z)
end

function _rank_mesh_vjp!(bar,backend,distributed,population_bar,context,e)
    T=eltype(population_bar); s=_rank_mesh_state!(backend,distributed,context,T); model=backend.mesh
    a=distributed.local_atmosphere; tile=distributed.tile; root=isroot(context); grid=distributed.global_grid
    fill!(e.features,0); fill!(e.z,0)
    _mesh_back_map_vjp!(fill!(s.pm_d,0),e.z,model,a,s.pm,population_bar)
    s.pm_w===s.pm_d || (s.pm_w.=s.pm_d)    # rounded as rank 0 would round it for the service
    gather_levels!(s.global_pm_d,s.pm_w,tile,context,
        _packed_buffer!(backend.packed,eltype(s.pm_w),root ? length(s.global_pm_d) : 0))
    launch_gpu!(RootGPUCoordinator(() -> begin
        inner=backend.root_model.inner; fill!(s.global_fm_bar,0); fill!(s.global_zm_bar,0)
        set_population_inputs_key!(inner,s.version)
        population_vjp_fixed_heights!(s.global_fm_bar,s.global_zm_bar,inner,_rank_mesh_request(s,backend,grid),s.global_pm_d)
        nothing
    end;launcher_rank=context.root),context)
    distribute_field!(s.fm_bar,root ? s.global_fm_bar : nothing,tile,context,s.scratch)
    _mesh_columns_vjp!(e.features,e.z,model,a,s.f,s.fm_bar)
    _features_to_atmosphere_vjp!(bar,e.features,e.z,a)
end
