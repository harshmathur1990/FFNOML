# Derivative products of a population-mesh species with the column work on every rank, as the forward does it
# (`_predict_from_rank_meshes!`): each rank maps its own columns' feature tangents onto the mesh and the mesh-population
# tangents back to its columns (or the transposes), rank 0 gathers only the mesh tangents and runs the FFNO product.
# Rank 0 alone did all of this for the full map before, on the gathered atmosphere, while the other ranks waited:
# ~9.5 GiB per product on rank 0 of the 252² en024048 inversion. The same per-column arithmetic: the same bits.

"""The state of one linearization for the rank-mesh derivative products of one species: the local atmosphere fields it
belongs to (copies), its mesh features and mesh populations on this rank's columns, and on rank 0 the global mesh
features (the FFNO request key, the root model's `last_features`) with their request atmosphere; and the products' work
arrays, kept between products and linearizations."""
mutable struct RankMeshDerivatives{T}
    key::Any                            # the local atmosphere fields (_feature_inputs), copied
    mesh::Vector{Float64}
    f::Array{Float64,4}                 # 6×nm×lx×ly: local mesh features
    pm::Array{T,4}                      # nm×lx×ly×levels: local mesh populations
    fm_dot::Array{Float32,4}            # 6×nm×lx×ly: local mesh-feature tangent
    fm_bar::Array{T,4}                  # 6×nm×lx×ly: local mesh-feature cotangent
    pm_d::Array{T,4}                    # nm×lx×ly×levels: local mesh-population tangent or cotangent
    scratch32::Vector{Float32}          # one tile of the mesh features (gather_field!, distribute_field!)
    scratch64::Vector{Float64}
    scratch::Vector{T}
    global_f::Any                       # rank 0: 6×nm×nx×ny global mesh features
    request::Any                        # rank 0: (global_f, the FFNO request atmosphere of global_f)
    global_fm_dot::Array{Float32,4}     # rank 0: 6×nm×nx×ny
    global_fm_bar::Array{T,4}           # rank 0: 6×nm×nx×ny
    global_zm_bar::Array{T,3}           # rank 0: nm×nx×ny (fixed mesh heights: unused)
    global_pm_d::Array{T,4}             # rank 0: nm×nx×ny×levels
end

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
        s=RankMeshDerivatives{T}(nothing,Float64[],zeros(6,nm,lx,ly),zeros(T,nm,lx,ly,levels),zeros(Float32,6,nm,lx,ly),
            zeros(T,6,nm,lx,ly),zeros(T,nm,lx,ly,levels),zeros(Float32,6nm*tilemax),zeros(6nm*tilemax),zeros(T,6nm*tilemax),nothing,nothing,
            zeros(Float32,g(6,nm,nx,ny)...),zeros(T,g(6,nm,nx,ny)...),zeros(T,g(nm,nx,ny)...),zeros(T,g(nm,nx,ny,levels)...))
        model.buffers[:rank_mesh]=s
        _log_line(context,"DERIVATIVE buffers (allocated once): rank-mesh products, $nm mesh heights, $levels levels")
    end
    s.f.=_mesh_features(model,a)
    global_f=root ? zeros(6,nm,nx,ny) : nothing     # a new array: the FFNO request key of the new state
    gather_field!(root ? global_f : s.f,s.f,tile,context,s.scratch64;tag=870)
    pm=launch_gpu!(RootGPUCoordinator(() -> begin
        p=_mesh_populations(backend.root_model,grid,global_f,T,levels)
        s.global_f=backend.root_model.last_features  # the last forward's array when equal: its key, SAME_INPUTS
        p
    end;launcher_rank=context.root),context)
    distribute_levels!(s.pm,root ? pm : nothing,tile,context,_packed_buffer!(backend.packed,T,root ? length(pm) : 0);tag=869)
    s.key=map(copy,inputs); s.mesh=copy(model.mesh)
    s
end

"""Rank 0's FFNO request atmosphere of the state's global mesh features, built once per state."""
function _rank_mesh_request(s,backend,grid)
    s.request!==nothing && s.request[1]===s.global_f && return s.request[2]
    m=_mesh_atmosphere(backend.root_model,grid,s.global_f); s.request=(s.global_f,m)
    m
end

function _rank_mesh_jvp!(out,backend,distributed,d,context,e)
    _product_lap!(:columns)
    T=eltype(out); s=_rank_mesh_state!(backend,distributed,context,T); model=backend.mesh; _product_lap!(:mesh_state)
    a=distributed.local_atmosphere; tile=distributed.tile; root=isroot(context); grid=distributed.global_grid
    _feature_tangent!(e.features,a,d)
    _mesh_tangents!(s.fm_dot,model,a,s.f,e.features,d.z); _product_lap!(:features)
    gather_field!(root ? s.global_fm_dot : s.fm_dot,s.fm_dot,tile,context,s.scratch32;tag=874); _product_lap!(:gather)
    launch_gpu!(RootGPUCoordinator(() -> begin
        inner=backend.root_model.inner; fill!(s.global_pm_d,0)
        set_population_inputs_key!(inner,s.global_f)
        population_jvp!(s.global_pm_d,inner,_rank_mesh_request(s,backend,grid),s.global_fm_dot)
        nothing
    end;launcher_rank=context.root),context); _product_lap!(:ffno)
    distribute_levels!(s.pm_d,root ? s.global_pm_d : nothing,tile,context,
        _packed_buffer!(backend.packed,T,root ? length(s.global_pm_d) : 0);tag=875); _product_lap!(:scatter)
    _mesh_back_map_jvp!(out,model,a,s.pm,s.pm_d,d.z); _product_lap!(:columns)
    out
end

function _rank_mesh_vjp!(bar,backend,distributed,population_bar,context,e)
    _product_lap!(:features)
    T=eltype(population_bar); s=_rank_mesh_state!(backend,distributed,context,T); model=backend.mesh; _product_lap!(:mesh_state)
    a=distributed.local_atmosphere; tile=distributed.tile; root=isroot(context); grid=distributed.global_grid
    fill!(e.features,0); fill!(e.z,0)
    _mesh_back_map_vjp!(fill!(s.pm_d,0),e.z,model,a,s.pm,population_bar); _product_lap!(:columns)
    gather_levels!(s.global_pm_d,s.pm_d,tile,context,_packed_buffer!(backend.packed,T,root ? length(s.global_pm_d) : 0);tag=876)
    _product_lap!(:gather)
    launch_gpu!(RootGPUCoordinator(() -> begin
        inner=backend.root_model.inner; fill!(s.global_fm_bar,0); fill!(s.global_zm_bar,0)
        set_population_inputs_key!(inner,s.global_f)
        population_vjp_fixed_heights!(s.global_fm_bar,s.global_zm_bar,inner,_rank_mesh_request(s,backend,grid),s.global_pm_d)
        nothing
    end;launcher_rank=context.root),context); _product_lap!(:ffno)
    distribute_field!(s.fm_bar,root ? s.global_fm_bar : nothing,tile,context,s.scratch;tag=877); _product_lap!(:scatter)
    _mesh_columns_vjp!(e.features,e.z,model,a,s.f,s.fm_bar)
    _features_to_atmosphere_vjp!(bar,e.features,e.z,a); _product_lap!(:features)
    bar
end
