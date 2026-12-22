"""
The population mesh of an atmosphere whose columns are the lines of sight of an inclined main view (`[observation]
view` on a log τ₅₀₀ or log m axis, `column_view`). Column (ξ, η) at mesh height z_m lies at (ξ, η) + t z_m, t = tan θ
(cos φ, sin φ), so a mesh level of the columns is the regular grid shifted by t z_m: the sheared cube of HSEMHS's
footprint grid. The FFNO's horizontal Fourier layers mix the points of one level and were trained on vertical columns,
so `ShearedPopulationModel` moves every mesh level to the vertical columns before the network (periodic bilinear
interpolation by −t z_m, HSEMHS `ViewTau.shear_levels`, the views' `ShearPlan`) and its populations back to the
columns (+t z_m). The features are moved as the network sees them (T and the velocities linearly, log₁₀ nₑ and
log₁₀ ρ), the populations linearly, as the views sample them. Both maps are fixed linear maps of a level: the JVP
applies them to the tangents, the VJP their transposes to the cotangents. On μ = 1 the wrapper is not used.
"""
mutable struct ShearedPopulationModel{M<:AbstractPopulationModel} <: AbstractPopulationModel
    inner::M
    slant::NTuple{2,Float64}          # t of the columns' view
    dx::Float64
    dy::Float64
    mesh::Vector{Float64}             # the heights the plans were built for
    to_vertical::ShearPlan            # level k of the columns read at −t z_k: the vertical columns
    to_columns::ShearPlan             # level k of the vertical columns read at +t z_k: the columns
    vertical::Any                     # the vertical mesh atmosphere of the last request (rebuilt for new features)
    source::Any                       # the column-mesh atmosphere it was built from, and its request key
    source_key::Any
    key::Any                          # the next request's key (`set_population_inputs_key!`)
    buffers::Dict{Symbol,Any}         # tangents, cotangents and populations on the vertical columns, kept between calls
end
function ShearedPopulationModel(inner::AbstractPopulationModel,slant::NTuple{2,Float64},dx::Real,dy::Real)
    ShearedPopulationModel(inner,slant,Float64(dx),Float64(dy),Float64[],ShearPlan(Float64[],1.0,1.0,slant,-1),
        ShearPlan(Float64[],1.0,1.0,slant,1),nothing,nothing,nothing,nothing,Dict{Symbol,Any}())
end

_unwrap_population_model(model::ShearedPopulationModel)=_unwrap_population_model(model.inner)
set_population_inputs_key!(model::ShearedPopulationModel,key)=(model.key=key; set_population_inputs_key!(model.inner,key))
_population_wire_type(model::ShearedPopulationModel,::Type{T}) where T=_population_wire_type(model.inner,T)

"""The plans for the heights of the mesh atmosphere `a` (one height per level, top first), rebuilt when they change."""
function _shear_plans!(model::ShearedPopulationModel,a::Atmosphere3D)
    mesh=native_depth(a.grid)
    vertical_coordinate(a.grid)===:z_m || throw(ArgumentError("the sheared population model takes the population mesh"))
    model.mesh==mesh && return model
    model.mesh=Vector{Float64}(mesh)
    model.to_vertical=ShearPlan(mesh,model.dx,model.dy,model.slant,-1)
    model.to_columns=ShearPlan(mesh,model.dx,model.dy,model.slant,1)
    model.vertical=nothing; model.source=nothing
    model
end

"""out = level k of A moved by `plan` (periodic bilinear, `ShearPlan` convention: out[i, j] = A(i − 1 + f_x, j − 1 + f_y)),
or by its transpose; `A`, `out` are (nx, ny). The transpose is the gather out[p, q] = Σ w A[p − i₀ − a, q − j₀ − b]."""
@inline function _shear_plane!(out::AbstractMatrix,A::AbstractMatrix,plan::ShearPlan,k::Int,transpose::Bool)
    nx,ny=size(A); wx=plan.wx[k]; wy=plan.wy[k]; i0=plan.i0[k]; j0=plan.j0[k]
    w00=(1-wx)*(1-wy); w10=wx*(1-wy); w01=(1-wx)*wy; w11=wx*wy
    @inbounds for j in 1:ny
        ja=transpose ? mod1(j-j0,ny) : mod1(j+j0,ny); jb=transpose ? mod1(j-j0-1,ny) : mod1(ja+1,ny)
        for i in 1:nx
            ia=transpose ? mod1(i-i0,nx) : mod1(i+i0,nx); ib=transpose ? mod1(i-i0-1,nx) : mod1(ia+1,nx)
            out[i,j]=w00*A[ia,ja]+w10*A[ib,ja]+w01*A[ia,jb]+w11*A[ib,jb]
        end
    end
    out
end

"""Every level of a (6, nmesh, nx, ny) feature array (`lead`) or a (nmesh, nx, ny, levels) population array moved by
`plan` or its transpose into `out` (not `A`), the planes on the threads."""
function _shear_features!(out::AbstractArray{<:Real,4},A::AbstractArray{<:Real,4},plan::ShearPlan,transpose::Bool)
    nc,nm=size(A,1),size(A,2)
    _each_index(nc*nm,()->nothing;chunk=1) do _,n
        c=mod1(n,nc); k=cld(n,nc)
        _shear_plane!(view(out,c,k,:,:),view(A,c,k,:,:),plan,k,transpose)
    end
    out
end
function _shear_populations!(out::AbstractArray{<:Real,4},A::AbstractArray{<:Real,4},plan::ShearPlan,transpose::Bool)
    nm,nl=size(A,1),size(A,4)
    _each_index(nm*nl,()->nothing;chunk=1) do _,n
        k=mod1(n,nm); l=cld(n,nm)
        _shear_plane!(view(out,k,:,:,l),view(A,k,:,:,l),plan,k,transpose)
    end
    out
end

"""A kept work array of the model, (re)made when its type or shape changes; its contents are the caller's."""
function _shear_buffer(model::ShearedPopulationModel,key::Symbol,::Type{T},dims...) where T
    b=get(model.buffers,key,nothing)
    b isa Array{T} && size(b)==dims && return b
    model.buffers[key]=zeros(T,dims...)
end

"""The mesh atmosphere `a` (on the columns) moved to the vertical columns, as the network sees it: kept while `a` is
the same atmosphere with the same request key (the mesh model overwrites its request atmosphere for each new version),
its arrays reused for the next."""
function _vertical_mesh_atmosphere(model::ShearedPopulationModel,a::Atmosphere3D)
    _shear_plans!(model,a)
    model.source===a && model.vertical!==nothing && model.key!==nothing && model.source_key==model.key && return model.vertical
    v=model.vertical
    if v===nothing || size(v.temperature)!=size(a.temperature) || eltype(v.temperature)!=eltype(a.temperature)
        z=copy(a.z); S=eltype(a.temperature)
        # copies: the constructor checks the fields, which are overwritten below
        v=Atmosphere3D(Grid3D(a.grid.vertical,a.grid.x,a.grid.y),copy(a.temperature),copy(a.vx),copy(a.vy),copy(a.vz),
            zeros(S,size(a.temperature));rho=copy(a.rho),ne=copy(a.ne),z=z)
    end
    plan=model.to_vertical; nm=size(a.temperature,1)
    log10field=_shear_buffer(model,:log10_source,Float64,size(a.temperature)...)
    moved=_shear_buffer(model,:log10_moved,Float64,size(a.temperature)...)
    _each_index(4nm,()->nothing;chunk=1) do _,n
        c=mod1(n,4); k=cld(n,4)
        source,target=c==1 ? (a.temperature,v.temperature) : c==2 ? (a.vx,v.vx) : c==3 ? (a.vy,v.vy) : (a.vz,v.vz)
        _shear_plane!(view(target,k,:,:),view(source,k,:,:),plan,k,false)
    end
    for (source,target) in ((a.ne,v.ne),(a.rho,v.rho))
        log10field.=log10.(source)
        _each_index(nm,()->nothing;chunk=1) do _,k
            _shear_plane!(view(moved,k,:,:),view(log10field,k,:,:),plan,k,false)
        end
        target.=exp10.(moved)
    end
    model.vertical=v; model.source=a; model.source_key=model.key
    v
end

function predict_populations!(out::AbstractArray{T,4},model::ShearedPopulationModel,atmosphere::Atmosphere3D,
        cache=nothing) where T
    v=_vertical_mesh_atmosphere(model,atmosphere)
    pv=_shear_buffer(model,:populations,T,size(out)...)
    predict_populations!(pv,model.inner,v)
    _shear_populations!(out,pv,model.to_columns,false)
end

# A lower-precision inner model (the FSDP service: Float32, `_population_wire_type`) takes and returns its tangents and
# cotangents rounded; the wrapper rounds them at its own edges as that model would, so that a caller holding them in
# Float64 gets the bits of one holding them in Float32 (the rank-mesh products send them across MPI that way).
_round_wire!(A::AbstractArray{T},::Type{W}) where {T,W}=(W===T || (A.=W.(A)); A)

function population_jvp!(population_dot::AbstractArray{T,4},model::ShearedPopulationModel,atmosphere::Atmosphere3D,
        feature_dot::AbstractArray{<:Real,4}) where T
    v=_vertical_mesh_atmosphere(model,atmosphere)
    fd=_shear_features!(_shear_buffer(model,:feature_dot,eltype(feature_dot),size(feature_dot)...),feature_dot,
        model.to_vertical,false)
    pd=fill!(_shear_buffer(model,:population_dot,T,size(population_dot)...),zero(T))
    population_jvp!(pd,model.inner,v,fd)
    _round_wire!(_shear_populations!(population_dot,pd,model.to_columns,false),_population_wire_type(model.inner,T))
end

function population_vjp!(feature_bar::AbstractArray{T,4},z_bar::AbstractArray{T,3},model::ShearedPopulationModel,
        atmosphere::Atmosphere3D,population_bar::AbstractArray{T,4}) where T
    _sheared_vjp!(feature_bar,z_bar,model,atmosphere,population_bar,population_vjp!)
end
population_vjp_fixed_heights!(feature_bar,z_bar,model::ShearedPopulationModel,atmosphere,population_bar)=
    _sheared_vjp!(feature_bar,z_bar,model,atmosphere,population_bar,population_vjp_fixed_heights!)

# The height cotangent stays zero: the mesh heights are constants (the mesh model discards it).
function _sheared_vjp!(feature_bar,z_bar,model,atmosphere,population_bar,inner_vjp!)
    v=_vertical_mesh_atmosphere(model,atmosphere); T=eltype(population_bar); W=_population_wire_type(model.inner,T)
    rounded=_round_wire!(copyto!(_shear_buffer(model,:population_bar_in,T,size(population_bar)...),population_bar),W)
    pb=_shear_populations!(_shear_buffer(model,:population_bar,T,size(population_bar)...),rounded,model.to_columns,true)
    fb=fill!(_shear_buffer(model,:feature_bar,eltype(feature_bar),size(feature_bar)...),zero(eltype(feature_bar)))
    zb=fill!(_shear_buffer(model,:z_bar,eltype(z_bar),size(z_bar)...),zero(eltype(z_bar)))
    inner_vjp!(fb,zb,model.inner,v,pb)
    _round_wire!(_shear_features!(feature_bar,fb,model.to_vertical,true),_population_wire_type(model.inner,eltype(feature_bar)))
    fill!(z_bar,zero(eltype(z_bar)))
    feature_bar,z_bar
end
