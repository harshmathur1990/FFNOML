# This optional route leaves the legacy one-view executable and its arithmetic intact.
# Geometry is fixed per run; per-column heights, interpolation weights and their
# analytic derivatives are recomputed at every atmospheric state.
struct RaySamplingPlan
    shape::NTuple{3,Int}
    source_shape::NTuple{3,Int}
    heights::Array{Float64,3}   # the source heights (a reference: the cache updates them in place for every state)
    zaxis::Vector{Float64}
    shear::ShearPlan
end
function RaySamplingPlan(a::Atmosphere3D,zaxis::AbstractVector,view::ViewGeometry,dx::Real,dy::Real)
    z=a.z;z===nothing && throw(ArgumentError("camera views require equilibrium heights"))
    _check_ray_heights(z)
    nz,nx,ny=size(z)
    RaySamplingPlan((length(zaxis),nx,ny),size(z),z,Float64.(zaxis),ShearPlan(zaxis,dx,dy,relative_slant(view,a.grid.view),1))
end
"""Slant of the rays of `view` relative to the columns, which run along `columns`: a ray at height z sits t_view z from
its origin and a column point t_columns z from its own, so the ray reads the columns (t_view − t_columns) z away."""
relative_slant(view::ViewGeometry,columns::ViewGeometry)=slant(view).-slant(columns)
function _check_ray_heights(z)       # a loop: diff(z; dims=1) allocated a full array at every evaluation
    @inbounds for j in axes(z,3),i in axes(z,2),k in 2:size(z,1)
        z[k,i,j]<z[k-1,i,j] || throw(ArgumentError("ray heights must decrease in every column"))
    end
    true
end
@inline function _ray_bracket(plan,k,x,y)
    h=plan.heights;nz=size(h,1);target=plan.zaxis[k]
    @inbounds begin
        # Explicit constant endpoint extension, with zero height derivative there.
        target>=h[1,x,y] && return (1,1,0.0)
        target<=h[nz,x,y] && return (nz,nz,0.0)
        # bisection on the decreasing column: lo is the last level at or above the target (no view, no keywords:
        # searchsortedlast(view; rev=true) allocated on every call)
        lo=1;hi=nz
        while hi-lo>1
            mid=(lo+hi)>>>1
            if h[mid,x,y]>=target;lo=mid;else;hi=mid;end
        end
        lo,hi,(target-h[lo,x,y])/(h[hi,x,y]-h[lo,x,y])
    end
end
@inline function _ray_neighbors(plan,k,i,j)
    nx,ny=plan.shape[2:3];sh=plan.shear;wx=sh.wx[k];wy=sh.wy[k]
    ia=mod1(i+sh.i0[k],nx);ib=mod1(ia+1,nx);ja=mod1(j+sh.j0[k],ny);jb=mod1(ja+1,ny)
    ((ia,ja,(1-wx)*(1-wy)),(ib,ja,wx*(1-wy)),(ia,jb,(1-wx)*wy),(ib,jb,wx*wy))
end

# In-place kernels. A positive field is sampled in log: `x` is its log (precomputed once per state, not per point).
"""out = ray samples of x (exp of them when `exponentiate`)."""
function _ray_sample!(out,plan,x,exponentiate::Bool)
    Threads.@threads for j in axes(out,3)
        for i in axes(out,2),k in axes(out,1)
            val=0.0
            for (xx,yy,w) in _ray_neighbors(plan,k,i,j)
                w==0 && continue
                lo,hi,t=_ray_bracket(plan,k,xx,yy);val+=w*((1-t)*x[lo,xx,yy]+t*x[hi,xx,yy])
            end
            out[k,i,j]=exponentiate ? exp(val) : val
        end
    end
    out
end
"""out = tangent of the ray samples: the field's tangent dvalue and the source heights' tangent dz. For a log field `x`
is log(value), the tangent dvalue/value is formed per point and the result is multiplied by the ray value `primal`."""
function _ray_sample_jvp!(out,plan,x,value,dvalue,dz,primal,logarithmic::Bool)
    Threads.@threads for j in axes(out,3)
        for i in axes(out,2),k in axes(out,1)
            val=0.0
            for (xx,yy,w) in _ray_neighbors(plan,k,i,j)
                w==0 && continue
                lo,hi,t=_ray_bracket(plan,k,xx,yy)
                dlo=logarithmic ? dvalue[lo,xx,yy]/value[lo,xx,yy] : dvalue[lo,xx,yy]
                dhi=logarithmic ? dvalue[hi,xx,yy]/value[hi,xx,yy] : dvalue[hi,xx,yy]
                slope=lo==hi ? 0.0 : (x[hi,xx,yy]-x[lo,xx,yy])/(plan.heights[hi,xx,yy]-plan.heights[lo,xx,yy])
                val+=w*((1-t)*dlo+t*dhi-slope*((1-t)*dz[lo,xx,yy]+t*dz[hi,xx,yy]))
            end
            out[k,i,j]=logarithmic ? val*primal[k,i,j] : val
        end
    end
    out
end
"""xb += field cotangent, zb += source-height cotangent of the ray samples, for the ray cotangent `seed`."""
function _ray_sample_vjp!(xb,zb,plan,x,value,seed,primal,logarithmic::Bool)
    nx,ny=plan.shape[2:3];sh=plan.shear
    # Iterate source columns, reversing the periodic shear. Each thread owns
    # complete source columns, so scatter has no races and no private full cubes.
    Threads.@threads for y in 1:ny
        for xcol in 1:nx,k in axes(seed,1)
            wx=sh.wx[k];wy=sh.wy[k];s=0.0
            for (di,dj,w) in ((0,0,(1-wx)*(1-wy)),(1,0,wx*(1-wy)),(0,1,(1-wx)*wy),(1,1,wx*wy))
                i=mod1(xcol-sh.i0[k]-di,nx);j=mod1(y-sh.j0[k]-dj,ny)
                s+=w*(logarithmic ? seed[k,i,j]*primal[k,i,j] : seed[k,i,j])
            end
            lo,hi,t=_ray_bracket(plan,k,xcol,y)
            xb[lo,xcol,y]+=(1-t)*s/(logarithmic ? value[lo,xcol,y] : 1.0)
            xb[hi,xcol,y]+=t*s/(logarithmic ? value[hi,xcol,y] : 1.0)
            if lo!=hi
                slope=(x[hi,xcol,y]-x[lo,xcol,y])/(plan.heights[hi,xcol,y]-plan.heights[lo,xcol,y])
                zb[lo,xcol,y]-=(1-t)*s*slope;zb[hi,xcol,y]-=t*s*slope
            end
        end
    end
    xb,zb
end
# Allocating forms (tests and one-off use)
function _ray_field(plan,value;logarithmic=false)
    value===nothing && return nothing
    logarithmic && minimum(value)<=0 && throw(ArgumentError("positive ray-interpolated field contains zero or negative values"))
    _ray_sample!(zeros(eltype(value),plan.shape),plan,logarithmic ? log.(value) : value,logarithmic)
end
_ray_field_jvp(plan,value,dvalue,dz;logarithmic=false)=_ray_sample_jvp!(zeros(eltype(value),plan.shape),plan,
    logarithmic ? log.(value) : value,value,dvalue,dz,logarithmic ? _ray_field(plan,value;logarithmic=true) : nothing,logarithmic)
function _ray_field_vjp(plan,value,seed;logarithmic=false)
    xb=zeros(eltype(value),plan.source_shape);zb=zero(xb)
    _ray_sample_vjp!(xb,zb,plan,logarithmic ? log.(value) : value,value,seed,logarithmic ? _ray_field(plan,value;logarithmic=true) : nothing,logarithmic)
end
const _RAY_FIELDS=(:temperature,:vx,:vy,:vz,:vturb,:pgas,:rho,:ne)
_ray_log(name)=name in (:temperature,:pgas,:rho,:ne)
_ray_source(a,name)=name in (:Bx,:By,:Bz) ? getfield(a.magnetic_field,name) : getfield(a,name)
_ray_names(a)=a.magnetic_field===nothing ? (_RAY_FIELDS...,:z) : (_RAY_FIELDS...,:z,:Bx,:By,:Bz)
function _ray_atmosphere(a,plan,zaxis,view)
    g=Grid3D(VerticalAxis(:z_m,Float64.(zaxis)),a.grid.x,a.grid.y,view)
    sample(n)=_ray_field(plan,getfield(a,n);logarithmic=_ray_log(n))
    B=a.magnetic_field===nothing ? nothing : MagneticField3D((_ray_field(plan,getfield(a.magnetic_field,n)) for n in (:Bx,:By,:Bz))...)
    Atmosphere3D(g,sample(:temperature),sample(:vx),sample(:vy),sample(:vz),sample(:vturb);
        pgas=sample(:pgas),rho=sample(:rho),ne=sample(:ne),z=repeat(reshape(zaxis,:,1,1),1,plan.shape[2],plan.shape[3]),
        magnetic_field=B,h_neutral=_ray_field(plan,a.h_neutral),h_proton=_ray_field(plan,a.h_proton))
end

# populations as (species, array) pairs without building a Dict per call
_population_pairs(p::AbstractDict)=p
_population_pairs(p::AbstractArray)=((:_single,p),)

"""Everything the views need, allocated once (on the first forward) and reused at every state: the root's gathered
source fields, their logs and populations; each sampled view's ray fields and populations on the root and rank-local
(by ray slot: `slots[view]`, 0 for the view of the columns themselves); each slot's synthesizer bound to them; the
columns' view's synthesis cache and population cotangent; tangent and cotangent scratch; one MPI tile buffer. `bytes`
is the total, logged."""
mutable struct MultiViewCache
    fingerprint::Float64
    slots::Vector{Int}
    normalcache::Any                                       # the columns' view's ThreadedSynthesisCache (source levels)
    normalpopbar::Any                                      # rank-local population cotangent of the columns' view
    names::Vector{Symbol}                                  # the sampled fields (B and h_* when present)
    dnames::Vector{Symbol}                                 # those with a cotangent (all but h_*), then :z
    source::Dict{Symbol,Array{Float64,3}}                  # root, (nz, nx, ny)
    logsource::Dict{Symbol,Array{Float64,3}}               # root, log of the positive fields
    sourcepop::Dict{Symbol,Array{Float64,4}}               # root, (nz, nx, ny, levels)
    plans::Vector{RaySamplingPlan}                         # root
    ray::Vector{Dict{Symbol,Array{Float64,3}}}             # root, per view, (nray, nx, ny)
    raypop::Vector{Dict{Symbol,Array{Float64,4}}}         # root, per view
    rayatmos::Vector{DistributedAtmosphere}                # rank-local, per view
    localpop::Vector{Dict{Symbol,Array{Float64,4}}}        # rank-local, per view
    synths::Vector{Any}                                    # per view: the base synthesizer bound to that view's populations
    synthcache::Any
    cube::Any                                              # one view's intrinsic spectra (rank-local)
    dsource::Dict{Symbol,Array{Float64,3}}                 # root: gathered tangent of the source fields (and :z)
    dsourcepop::Dict{Symbol,Array{Float64,4}}
    dray::Dict{Symbol,Array{Float64,3}}                    # root: one view's ray tangent or ray cotangent
    draypop::Dict{Symbol,Array{Float64,4}}
    raytangent::Any                                        # rank-local AtmosphereCotangent on the ray grid
    raypoptangent::Dict{Symbol,Array{Float64,4}}           # rank-local, ray grid
    sourcebar::Dict{Symbol,Array{Float64,3}}               # root: accumulated source cotangent over the views
    sourcepopbar::Dict{Symbol,Array{Float64,4}}
    localbar::Dict{Symbol,Array{Float64,3}}                # rank-local, source grid: what is scattered back
    localpopbar::Dict{Symbol,Array{Float64,4}}
    scratch::Vector{Float64}
    bytes::Int
end

mutable struct MultiViewSynthesizer{S,D,C} <: AbstractSynthesizer
    base::S
    distributed::D
    context::C
    views::Vector{ViewGeometry}
    wavelength::Vector{Float64}
    zaxis::Vector{Float64}
    dx::Float64
    dy::Float64
    data_signature::String
    active::Vector{Bool}          # views whose spectra enter the fit; the derivatives skip the others
    stokes::StokesSet             # the Stokes components of every view's spectra
    cache::Union{Nothing,MultiViewCache}
end
"""Spectra of `views`, stacked view after view: the view the source columns run along (`views[1]`, the main view, on a
log τ₅₀₀ or log m axis; the normal view on z) is synthesized on the columns themselves, the others are sampled along
rays onto the height mesh `zaxis`."""
MultiViewSynthesizer(base,distributed,context,views,wavelength,zaxis,dx,dy,signature::AbstractString="";
        active=fill(true,length(views)),stokes=StokesSet(:I))=
    MultiViewSynthesizer(base,distributed,context,views,wavelength,zaxis,dx,dy,String(signature),collect(Bool,active),stokes,nothing)
supports_analytic_derivatives(m::MultiViewSynthesizer)=supports_analytic_derivatives(m.base)
function _rebind_synthesizer(model::MixedIntensitySynthesizer,old,new)
    rebind(p)=p===nothing ? nothing : old isa AbstractDict ? new[only(k for k in keys(old) if old[k]===p)] : (p===old ? new : throw(ArgumentError("unknown synthesis population reference")))
    MixedIntensitySynthesizer([OpacityContributor(_rebind_opacity(c.model,rebind),rebind(c.populations)) for c in model.contributors],model.solver)
end
_rebind_opacity(model,rebind)=model
_rebind_opacity(m::ZeemanLine,rebind)=ZeemanLine(_rebind_opacity(m.model,rebind),m.pattern)
_rebind_synthesizer(model::MockIntensitySynthesizer,old,new)=model
_rebind_synthesizer(setups::AbstractVector{<:RegionSynthesisSetup},old,new)=
    [RegionSynthesisSetup(s.wavelength_air_m,s.wavelength_vacuum_m,_rebind_synthesizer(s.synthesizer,old,new)) for s in setups]

_ray_local_pop(local_pop,p)=p isa AbstractDict ? local_pop : local_pop[:_single]

function _multi_view_cache(m::MultiViewSynthesizer,a,p)
    ctx=m.context;d=m.distributed;root=isroot(ctx);g=d.global_grid
    slots=zeros(Int,length(m.views));rayviews=ViewGeometry[]
    for (i,v) in enumerate(m.views); v==g.view || (push!(rayviews,v); slots[i]=length(rayviews)); end
    nv=length(rayviews)
    nz=nlevels(g);nx=length(g.x);ny=length(g.y);nr=length(m.zaxis)
    a.z===nothing && throw(ArgumentError("camera views require equilibrium heights"))
    names=Symbol[n for n in (_RAY_FIELDS...,:Bx,:By,:Bz,:h_neutral,:h_proton) if _has_ray_field(a,n)]
    rootarray(shape...)=root ? zeros(shape...) : zeros(ntuple(_->0,length(shape))...)
    levels=Dict(k=>size(v,4) for (k,v) in _population_pairs(p))
    source=Dict(n=>rootarray(nz,nx,ny) for n in (names...,:z));logsource=Dict(n=>rootarray(nz,nx,ny) for n in names if _ray_log(n))
    sourcepop=Dict(k=>rootarray(nz,nx,ny,L) for (k,L) in levels)
    plans=root ? [RaySamplingPlan((nr,nx,ny),(nz,nx,ny),source[:z],m.zaxis,ShearPlan(m.zaxis,m.dx,m.dy,relative_slant(v,g.view),1))
        for v in rayviews] : RaySamplingPlan[]
    ray=[Dict(n=>rootarray(nr,nx,ny) for n in names) for _ in 1:nv];raypop=[Dict(k=>rootarray(nr,nx,ny,L) for (k,L) in levels) for _ in 1:nv]
    tile=d.tile;lx=length(tile.xrange);ly=length(tile.yrange)
    rayatmos=DistributedAtmosphere[];localpop=Dict{Symbol,Array{Float64,4}}[];synths=Any[]
    for v in rayviews
        grid=Grid3D(VerticalAxis(:z_m,m.zaxis),g.x,g.y,v)
        root && warn_view_travel(grid,m.zaxis,"camera")
        localgrid=Grid3D(VerticalAxis(:z_m,m.zaxis),g.x[tile.xrange],g.y[tile.yrange],v)
        # overwritten by every forward; positive fields start at 1 (the constructor checks them)
        field()=zeros(nr,lx,ly);opt(n)=n in names ? (_ray_log(n) ? ones(nr,lx,ly) : field()) : nothing
        B=:Bx in names ? MagneticField3D(field(),field(),field()) : nothing
        atmos=Atmosphere3D(localgrid,ones(nr,lx,ly),field(),field(),field(),field();pgas=opt(:pgas),rho=opt(:rho),ne=opt(:ne),
            z=repeat(reshape(m.zaxis,:,1,1),1,lx,ly),magnetic_field=B,h_neutral=opt(:h_neutral),h_proton=opt(:h_proton))
        push!(rayatmos,DistributedAtmosphere(atmos,grid,tile))
        pops=Dict(k=>zeros(nr,lx,ly,L) for (k,L) in levels);push!(localpop,pops)
        push!(synths,_rebind_synthesizer(m.base,p,_ray_local_pop(pops,p)))
    end
    n=length(m.wavelength)
    cube=SpectralCube(zeros(n,length(m.stokes.components),lx,ly),m.wavelength,m.stokes)
    synthcache=ThreadedSynthesisCache(Float64,nr,n)
    raytangent=isempty(rayatmos) ? nothing : AtmosphereCotangent(first(rayatmos).local_atmosphere)
    normal=any(==(0),slots)
    normalcache=normal ? ThreadedSynthesisCache(Float64,nz,n) : nothing
    normalpopbar=normal ? _population_bar(p) : nothing
    tilemax=maximum(prod(length.((t.xrange,t.yrange))) for t in (tile_for_rank(nx,ny,r,ctx.size;grid=tile.process_grid) for r in 0:ctx.size-1))
    scratch=zeros(max(nz,nr)*tilemax*maximum(values(levels);init=1))
    dnames=Symbol[filter(n->!(n in (:h_neutral,:h_proton)),names);:z]
    cache=MultiViewCache(NaN,slots,normalcache,normalpopbar,names,dnames,source,logsource,sourcepop,plans,ray,raypop,rayatmos,localpop,synths,synthcache,cube,
        Dict(n=>rootarray(nz,nx,ny) for n in dnames),Dict(k=>rootarray(nz,nx,ny,L) for (k,L) in levels),
        Dict(n=>rootarray(nr,nx,ny) for n in dnames if n!==:z),Dict(k=>rootarray(nr,nx,ny,L) for (k,L) in levels),
        raytangent,Dict(k=>zeros(nr,lx,ly,L) for (k,L) in levels),
        Dict(n=>rootarray(nz,nx,ny) for n in dnames),Dict(k=>rootarray(nz,nx,ny,L) for (k,L) in levels),
        Dict(n=>zeros(nz,lx,ly) for n in dnames),Dict(k=>zeros(nz,lx,ly,L) for (k,L) in levels),scratch,0)
    rootbytes=_cache_bytes(source,logsource,sourcepop,ray,raypop,cache.dsource,cache.dsourcepop,cache.dray,cache.draypop,
        cache.sourcebar,cache.sourcepopbar)
    localbytes=_cache_bytes([[getfield(r.local_atmosphere,f) for f in (:temperature,:vx,:vy,:vz,:vturb,:pgas,:rho,:ne,:z,:h_neutral,:h_proton)]
        for r in rayatmos],localpop,cube.data,cache.raypoptangent,cache.localbar,cache.localpopbar,scratch)+
        (raytangent===nothing ? 0 : _cache_bytes([getfield(raytangent,f) for f in fieldnames(typeof(raytangent)) if getfield(raytangent,f) isa AbstractArray]))+
        (normalpopbar===nothing ? 0 : _population_bytes(normalpopbar))+
        (normalcache===nothing ? 0 : sum(Base.summarysize(w) for w in normalcache.workspaces;init=0))+
        sum(Base.summarysize(w) for w in synthcache.workspaces;init=0)
    cache.bytes=rootbytes+localbytes
    peak=mpi_broadcast(root ? rootbytes : 0,ctx)
    _log_line(ctx,"CAMERA multi-view buffers (allocated once): $(nv) sampled views$(normal ? " and the columns' own view" : ""), source $(nz)×$(nx)×$(ny), rays $(nr) levels, "*
        "$(length(names)) fields, $(sum(values(levels);init=0)) population levels; root $(round(peak/2^20;digits=1)) MiB, "*
        "rank 0 local $(round(localbytes/2^20;digits=1)) MiB")
    cache
end
_cache_bytes(x::AbstractArray{<:Number})=sizeof(x)
_cache_bytes(::Nothing)=0
_cache_bytes(x::AbstractDict)=sum(_cache_bytes,values(x);init=0)
_cache_bytes(x::AbstractArray)=sum(_cache_bytes,x;init=0)     # arrays of arrays or dicts
_cache_bytes(x::Tuple)=sum(_cache_bytes,x;init=0)
_cache_bytes(x,y,rest...)=_cache_bytes((x,y,rest...))
_has_ray_field(a,n)=n in (:Bx,:By,:Bz) ? a.magnetic_field!==nothing : getfield(a,n)!==nothing
_local_field(a,n)=n in (:Bx,:By,:Bz) ? getfield(a.magnetic_field,n) : getfield(a,n)
_bar_field(bar,n)=n in (:Bx,:By,:Bz) ? getfield(bar.magnetic_field,n) : getfield(bar,n)

"""
A collective identity of the state the rays were built from: a hash of every field they sample (the magnetic field,
neutral hydrogen and protons, and the populations included), point by point and seeded with each rank's tile, so that a
change of any value, values moved between points or tiles, or signs reversed in pairs give another one. A Float64 of 53
bits, the same on every rank.
"""
function _ray_fingerprint(m,a,p)
    tile=hasproperty(m,:distributed) ? m.distributed.tile : nothing
    h=hash(tile===nothing ? nothing : (tile.xrange,tile.yrange),0x9e3779b97f4a7c15)
    for n in (:temperature,:vx,:vy,:vz,:vturb,:z,:pgas,:rho,:ne,:h_neutral,:h_proton)
        v=getfield(a,n);v===nothing || (h=_mix_field(v,hash(n,h)))
    end
    B=a.magnetic_field;B===nothing || (h=_mix_field(B.Bz,_mix_field(B.By,_mix_field(B.Bx,h))))
    for (k,v) in _population_pairs(p);h=_mix_field(v,hash(k,h));end
    h=m.context.enabled ? MPI.Allreduce(h,+,m.context.comm) : h
    Float64(h>>11)
end
"""`h` mixed with every value of `v` in order: xor, an odd multiply and a shift, so that a change in any bit, the sign's
included, reaches the bits the next multiply spreads."""
function _mix_field(v::AbstractArray,h::UInt64)
    @inbounds for x in v
        h=(h⊻reinterpret(UInt64,Float64(x)))*0x9e3779b97f4a7c15; h⊻=h>>32
    end
    h
end

# The views' messages: channel c owns the tags 3000+1000c to 3999+1000c (block_tag), one per field or level, above every
# other tag of the package and below 16000 (MPI guarantees tags up to 32767). Channels: rays 0-3 (gather fields, gather
# levels, scatter fields, scatter levels), their JVP 4-7 and VJP 8-11 in the same order, the camera operator 12.
const _VIEW_TAG_BASE=3000
const _VIEW_TAG_WIDTH=1000
const _VIEW_TAG_CHANNELS=13
_view_tag(channel,index)=block_tag(_VIEW_TAG_BASE+_VIEW_TAG_WIDTH*channel,_VIEW_TAG_WIDTH,index)

"""Sample every view's rays from the current state into the cache (collective). Allocation-free after the first call."""
function _update_rays!(m::MultiViewSynthesizer,a,p)
    m.cache===nothing && (m.cache=_multi_view_cache(m,a,p))
    c=m.cache;ctx=m.context;tile=m.distributed.tile;root=isroot(ctx)
    for (i,n) in enumerate((c.names...,:z))
        gather_field!(c.source[n],_local_field(a,n),tile,ctx,c.scratch;tag=_view_tag(0,i))
    end
    for (k,v) in _population_pairs(p),l in axes(v,4)
        gather_field!(root ? @view(c.sourcepop[k][:,:,:,l]) : v,@view(v[:,:,:,l]),tile,ctx,c.scratch;tag=_view_tag(1,l))   # non-root: unused
    end
    if root
        _check_ray_heights(c.source[:z])
        for n in keys(c.logsource)
            src=c.source[n];minimum(src)>0 || throw(ArgumentError("positive ray-interpolated field $n contains zero or negative values"))
            dst=c.logsource[n]
            Threads.@threads for j in axes(src,3)
                @inbounds for i in axes(src,2),k in axes(src,1); dst[k,i,j]=log(src[k,i,j]); end
            end
        end
    end
    for vi in eachindex(c.rayatmos)            # ray slots
        if root
            plan=c.plans[vi]
            for n in c.names
                log=haskey(c.logsource,n);_ray_sample!(c.ray[vi][n],plan,log ? c.logsource[n] : c.source[n],log)
            end
            for (k,P) in c.sourcepop,l in axes(P,4);_ray_sample!(@view(c.raypop[vi][k][:,:,:,l]),plan,@view(P[:,:,:,l]),false);end
        end
        ra=c.rayatmos[vi].local_atmosphere
        for (i,n) in enumerate(c.names)
            distribute_field!(_local_field(ra,n),root ? c.ray[vi][n] : nothing,tile,ctx,c.scratch;tag=_view_tag(2,i))
        end
        for (k,P) in c.localpop[vi],l in axes(P,4)
            distribute_field!(@view(P[:,:,:,l]),root ? @view(c.raypop[vi][k][:,:,:,l]) : nothing,tile,ctx,c.scratch;tag=_view_tag(3,l))
        end
    end
    c.fingerprint=_ray_fingerprint(m,a,p)
    c
end
function _rays_at!(m,a,p)
    c=m.cache
    (c===nothing || c.fingerprint!=_ray_fingerprint(m,a,p)) && return _update_rays!(m,a,p)
    c
end

function synthesize!(cube::SpectralCube,m::MultiViewSynthesizer,redistribution,a,p,cache=nothing)
    c=_update_rays!(m,a,p);n=length(m.wavelength)
    for vi in eachindex(m.views)
        fill!(c.cube.data,0);r=c.slots[vi]
        if r==0                                   # the columns' own view: the source columns themselves
            synthesize!(c.cube,m.base,redistribution,a,p,c.normalcache)
        else
            synthesize!(c.cube,c.synths[r],redistribution,c.rayatmos[r].local_atmosphere,_ray_local_pop(c.localpop[r],p),c.synthcache)
        end
        @views cube.data[(vi-1)*n+1:vi*n,:,:,:].=c.cube.data
    end
    cube
end

function synthesis_jvp!(output,m::MultiViewSynthesizer,a,p,d,pd,wavelength;stokes=m.stokes.components)
    c=_rays_at!(m,a,p);ctx=m.context;tile=m.distributed.tile;root=isroot(ctx);n=length(m.wavelength)
    for (i,name) in enumerate(c.dnames)
        gather_field!(c.dsource[name],_bar_field(d,name),tile,ctx,c.scratch;tag=_view_tag(4,i))
    end
    for (k,v) in _population_pairs(pd),l in axes(v,4)
        gather_field!(root ? @view(c.dsourcepop[k][:,:,:,l]) : v,@view(v[:,:,:,l]),tile,ctx,c.scratch;tag=_view_tag(5,l))
    end
    rt=c.raytangent;rpt=c.raypoptangent
    for vi in eachindex(m.views)
        out=@view(output[(vi-1)*n+1:vi*n,:,:,:]);r=c.slots[vi]
        m.active[vi] || (fill!(out,0); continue)        # no dataset sees this view
        r==0 && (synthesis_jvp!(out,m.base,a,p,d,pd,m.wavelength;stokes); continue)
        if root
            plan=c.plans[r]
            for name in c.dnames
                name===:z && continue
                log=haskey(c.logsource,name)
                _ray_sample_jvp!(c.dray[name],plan,log ? c.logsource[name] : c.source[name],c.source[name],c.dsource[name],
                    c.dsource[:z],c.ray[r][name],log)
            end
            for (k,P) in c.sourcepop,l in axes(P,4)
                _ray_sample_jvp!(@view(c.draypop[k][:,:,:,l]),plan,@view(P[:,:,:,l]),@view(P[:,:,:,l]),
                    @view(c.dsourcepop[k][:,:,:,l]),c.dsource[:z],nothing,false)
            end
        end
        _zero_cotangent!(rt)                        # the ray mesh is fixed: the ray tangent has no height component
        for (i,name) in enumerate(c.dnames)
            name===:z && continue
            distribute_field!(_bar_field(rt,name),root ? c.dray[name] : nothing,tile,ctx,c.scratch;tag=_view_tag(6,i))
        end
        for (k,P) in rpt,l in axes(P,4)
            distribute_field!(@view(P[:,:,:,l]),root ? @view(c.draypop[k][:,:,:,l]) : nothing,tile,ctx,c.scratch;tag=_view_tag(7,l))
        end
        synthesis_jvp!(out,c.synths[r],c.rayatmos[r].local_atmosphere,
            _ray_local_pop(c.localpop[r],p),rt,_ray_local_pop(rpt,pd),m.wavelength;stokes)
    end
    output
end

function synthesis_vjp!(bar::AtmosphereCotangent,m::MultiViewSynthesizer,redistribution,a,p,intrinsic,seed,cache=nothing;
        population_bar=_population_bar(p))
    c=_rays_at!(m,a,p);ctx=m.context;tile=m.distributed.tile;root=isroot(ctx);n=length(m.wavelength)
    if root
        foreach(v->fill!(v,0),values(c.sourcebar));foreach(v->fill!(v,0),values(c.sourcepopbar))
    end
    normal=false
    for vi in eachindex(m.views)
        r=c.slots[vi]
        m.active[vi] || continue                      # no dataset sees this view: its seed is zero
        @views c.cube.data.=intrinsic.data[(vi-1)*n+1:vi*n,:,:,:]
        if r==0                                       # the columns' own view: straight onto the source columns
            synthesis_vjp!(bar,m.base,redistribution,a,p,c.cube,@view(seed[(vi-1)*n+1:vi*n,:,:,:]);
                population_bar=c.normalpopbar)
            normal=true; continue
        end
        rb=c.raytangent;_zero_cotangent!(rb)
        rpb=synthesis_vjp!(rb,c.synths[r],redistribution,c.rayatmos[r].local_atmosphere,_ray_local_pop(c.localpop[r],p),
            c.cube,@view(seed[(vi-1)*n+1:vi*n,:,:,:]);population_bar=_ray_local_pop(c.raypoptangent,p))
        for (i,name) in enumerate(c.dnames)
            name===:z && continue
            gather_field!(c.dray[name],_bar_field(rb,name),tile,ctx,c.scratch;tag=_view_tag(8,i))
        end
        for (k,v) in _population_pairs(rpb),l in axes(v,4)
            gather_field!(root ? @view(c.draypop[k][:,:,:,l]) : v,@view(v[:,:,:,l]),tile,ctx,c.scratch;tag=_view_tag(9,l))
        end
        if root
            plan=c.plans[r]
            for name in c.dnames
                name===:z && continue
                log=haskey(c.logsource,name)
                _ray_sample_vjp!(c.sourcebar[name],c.sourcebar[:z],plan,log ? c.logsource[name] : c.source[name],
                    c.source[name],c.dray[name],c.ray[r][name],log)
            end
            for (k,P) in c.sourcepop,l in axes(P,4)
                _ray_sample_vjp!(@view(c.sourcepopbar[k][:,:,:,l]),c.sourcebar[:z],plan,@view(P[:,:,:,l]),@view(P[:,:,:,l]),
                    @view(c.draypop[k][:,:,:,l]),nothing,false)
            end
        end
    end
    for (i,name) in enumerate(c.dnames)
        distribute_field!(c.localbar[name],root ? c.sourcebar[name] : nothing,tile,ctx,c.scratch;tag=_view_tag(10,i))
        _bar_field(bar,name).+=c.localbar[name]
    end
    pb=_zero_populations!(population_bar)    # one combined population VJP is called by the existing outer pullback
    for (k,P) in c.localpopbar,l in axes(P,4)
        distribute_field!(@view(P[:,:,:,l]),root ? @view(c.sourcepopbar[k][:,:,:,l]) : nothing,tile,ctx,c.scratch;tag=_view_tag(11,l))
    end
    for (k,v) in _population_pairs(pb)
        v.+=c.localpopbar[k]
        normal && (v.+=c.normalpopbar isa AbstractDict ? c.normalpopbar[k] : c.normalpopbar)
    end
    pb
end

function _camera_work!(model::CameraObservation,distributed,context)
    w=model.work;isempty(w.scratch) || return w
    root=isroot(context);tile=distributed.tile;nx,ny=model.input_shape[3:4]
    tilemax=maximum(length(t.xrange)*length(t.yrange) for t in (tile_for_rank(nx,ny,r,context.size;grid=tile.process_grid) for r in 0:context.size-1))
    global4(shape)=root ? zeros(shape) : zeros(0,0,0,0)
    w.gathered=global4(model.input_shape);w.inputbar=global4(model.input_shape)
    w.packed=global4(model.packed_shape);w.packedbar=global4(model.packed_shape)
    w.scratch=zeros(max(model.input_shape[1],model.packed_shape[1])*model.input_shape[2]*tilemax)
    datasetbytes=sum(_dataset_bytes(d) for d in model.datasets;init=0)
    bytes=sizeof(w.gathered)+sizeof(w.inputbar)+sizeof(w.packed)+sizeof(w.packedbar)+sizeof(w.scratch)+datasetbytes
    _log_line(context,"CAMERA operator buffers (allocated once): $(length(model.datasets)) datasets, intrinsic $(model.input_shape), "*
        "packed $(model.packed_shape); root $(round(bytes/2^20;digits=1)) MiB")
    w
end
function _distributed_observation!(output,intrinsic,model::CameraObservation,distributed,context)
    w=_camera_work!(model,distributed,context);root=isroot(context);tile=distributed.tile
    gather_field!(root ? w.gathered : intrinsic.data,intrinsic.data,tile,context,w.scratch;tag=_view_tag(12,1))
    root && _camera_forward!(w.packed,model,w.gathered)
    distribute_field!(output.data,root ? w.packed : nothing,tile,context,w.scratch;tag=_view_tag(12,2))
    output
end
function observation_vjp!(intrinsic_bar,output_bar,model::CameraObservation,intrinsic,distributed,context)
    w=_camera_work!(model,distributed,context);root=isroot(context);tile=distributed.tile
    gather_field!(root ? w.packedbar : output_bar,output_bar,tile,context,w.scratch;tag=_view_tag(12,3))
    root && _camera_transpose!(w.inputbar,model,w.packedbar)
    distribute_field!(intrinsic_bar,root ? w.inputbar : nothing,tile,context,w.scratch;tag=_view_tag(12,4))
    intrinsic_bar
end

"""
The views of a configuration (`MultiCameraConfig`), or `nothing` for a run on the normal view alone. `[[views]]` lists
inclined views (name, mu < 1, azimuth_deg, geometry, default inclined); the normal view, named "normal", is implicit.
`[observation] view` names the main view, a Cartesian one ("normal" by default): the observation file is fitted on it,
the outputs' root holds it, and on a log τ₅₀₀ or log m axis the atmosphere's columns are its lines of sight unless
`[atmosphere] columns = "normal"` keeps them vertical (the nodes on the normal view, the main view sampled along rays). With an
inclined main view the normal view is computed only when a dataset sees it or `[outputs] normal_view = true`.
`[[datasets]]` fit named `[[lines]]` seen from a view, "normal" included; without datasets an inversion fits the
observation file on the model grid, seen from the main view.
"""
function _multi_camera_config!(cfg,base;forward_only::Bool=false)
    haskey(cfg,"view") && throw(ArgumentError("[view] was removed: list views in [[views]] (name, mu, azimuth_deg), "*
        "choose the main view with [observation] view = \"<name>\", and fit views with [[datasets]]"))
    haskey(get(cfg,"outputs",Dict()),"camera") && throw(ArgumentError("[outputs.camera] was removed: add a [[datasets]] "*
        "entry for a camera image of a view"))
    primary=String(get(get(cfg,"observation",Dict()),"view",NORMAL_VIEW))
    columns=lowercase(String(get(get(cfg,"atmosphere",Dict()),"columns","main")))
    columns in ("main","normal") || throw(ArgumentError("[atmosphere] columns must be \"main\" (along the main view's lines "*
        "of sight on a log tau500 or log m axis) or \"normal\" (vertical), got \"$columns\""))
    if !any(haskey(cfg,k) for k in ("lines","views","datasets"))
        primary==NORMAL_VIEW || throw(ArgumentError("[observation] view = \"$primary\" is not a view: list it in [[views]]"))
        return nothing
    end
    haskey(cfg,"lines")==haskey(cfg,"regions") && throw(ArgumentError("give the spectral windows as [[lines]] or as [[regions]]"))
    names=haskey(cfg,"lines") ? String[String(_required(l,"name")) for l in cfg["lines"]] : String[]
    haskey(cfg,"lines") && isempty(names) && throw(ArgumentError("at least one named line is required"))
    # geometry per view: the top-level `geometry` is the default for [[views]] ("cartesian": inclined rays through the
    # columns; "spherical": rays from an observer through the curved atmosphere, docs/views.md)
    default=lowercase(String(get(cfg,"geometry","cartesian")))
    default in ("cartesian","spherical") || throw(ArgumentError("geometry must be \"cartesian\" or \"spherical\", got \"$default\""))
    rawviews=get(cfg,"views",Dict{String,Any}[])
    spherical_view(v)=lowercase(String(get(v,"geometry",default)))=="spherical"
    cartesian=[v for v in rawviews if !spherical_view(v)];sphericals=[v for v in rawviews if spherical_view(v)]
    cartesian,geometry=_main_view_geometry(cartesian,primary,get(cfg,"observation",Dict{String,Any}()))
    vnames=String[NORMAL_VIEW;[String(_required(v,"name")) for v in cartesian];[String(_required(v,"name")) for v in sphericals]]
    views=ViewGeometry[ViewGeometry();[_view(merge(Dict("geometry"=>"inclined"),Dict(k=>value for (k,value) in v if k!="name" &&
        !(k=="geometry" && lowercase(String(value))=="cartesian")))) for v in cartesian]]
    spherical_views=[_spherical_view(v) for v in sphericals]
    outputs=get(cfg,"outputs",Dict{String,Any}())
    isempty(sphericals) && any(haskey(outputs,k) for k in ("spherical_samples","max_sample_output_gib")) && throw(ArgumentError(
        "[outputs] spherical_samples and max_sample_output_gib are for spherical views, and no view is spherical"))
    spherical=isempty(sphericals) ? (haskey(cfg,"spherical") ? throw(ArgumentError("[spherical] is given, but no view is spherical")) : nothing) :
        _spherical_config(get(cfg,"spherical",Dict{String,Any}()),vnames[length(views)+1:end],outputs)
    all(!is_vertical,views[2:end]) || throw(ArgumentError("[[views]] lists inclined views (mu < 1); the normal view "*
        "(mu = 1, named \"$NORMAL_VIEW\") is always computed"))
    length(unique(names))==length(names) && length(unique(vnames))==length(vnames) || throw(ArgumentError(
        "line and view names must be unique, and \"$NORMAL_VIEW\" is the normal view's"))
    haskey(cfg,"lines") && (cfg["regions"]=[merge(Dict("psf_type"=>"none"),l) for l in cfg["lines"]])
    datasets=Dict{String,Any}[Dict(d) for d in get(cfg,"datasets",Dict{String,Any}[])]
    isempty(datasets) || haskey(cfg,"lines") || throw(ArgumentError("[[datasets]] name their spectral window from [[lines]]"))
    dnames=[String(_required(d,"name")) for d in datasets]
    length(unique(dnames))==length(dnames) || throw(ArgumentError("dataset names must be unique"))
    all(n->!isempty(n) && !occursin('/',n),[names;vnames;dnames]) || throw(ArgumentError("names must be nonempty HDF5 group names without '/'"))
    for d in datasets
        d["view"] in vnames || throw(ArgumentError("unknown view $(d["view"]) (views: $(join(vnames,", ")))"))
        if only(findall(==(d["view"]),vnames))>length(views)
            _check_spherical_dataset(d)
        end
        ls=get(d,"lines",[get(d,"line","")]);length(ls)==1 && only(ls) in names || throw(ArgumentError("each dataset names one line; use separate datasets for different spectral windows"))
        d["lines"]=ls
        # one Stokes set for the run: a dataset measures the components of [observation] stokes
        run_stokes=get(get(cfg,"observation",Dict()),"stokes",["I"])
        get(d,"stokes",run_stokes)==run_stokes || throw(ArgumentError("dataset $(d["name"]) stokes = $(d["stokes"]) differs "*
            "from [observation] stokes = $run_stokes"))
        w=Float64(get(d,"weight",1.0));isfinite(w) && w>=0 || throw(ArgumentError("dataset weight must be finite and nonnegative"))
        for section in (d,get(d,"spatial",Dict()),get(d,"spectral_response",Dict()))
            for key in ("file","psf_file","wcs_fits")
                haskey(section,key) && (section[key]=isabspath(section[key]) ? section[key] : normpath(joinpath(base,section[key])))
            end
        end
    end
    z=get(get(cfg,"camera_rays",Dict()),"z_m",nothing)
    z===nothing || VerticalAxis(:z_m,Float64.(z))
    rotates_image(geometry) && !isempty(datasets) && throw(ArgumentError("[observation] rotation = \"ffno\" turns the "*
        "observation file; camera datasets are placed on the detector by their own roll_deg"))
    p=findfirst(==(primary),vnames)
    p===nothing && throw(ArgumentError("[observation] view = \"$primary\" is not a view (views: $(join(vnames,", ")))"))
    p<=length(views) || throw(ArgumentError("[observation] view = \"$primary\" is spherical; the main view must be "*
        "Cartesian (its lines of sight carry the atmosphere's columns)"))
    requested=get(get(cfg,"outputs",Dict()),"normal_view",nothing)
    requested===nothing || requested isa Bool || throw(ArgumentError("[outputs] normal_view must be true or false"))
    seen=any(d->d["view"]==NORMAL_VIEW,datasets)
    if p==1
        # the calculation uses the normal view: no inclined view, a dataset on it, or the observation file of an inversion
        used=length(views)==1 || seen || (!forward_only && isempty(datasets))
        used && requested===false && throw(ArgumentError("[outputs] normal_view = false, but this run computes its "*
            "spectra on the normal view, which is therefore written"))
    else
        # the main view first; the normal view only when a dataset sees it or it is asked for
        seen && requested===false && throw(ArgumentError("[outputs] normal_view = false, but a dataset is on the normal "*
            "view, which is therefore written"))
        order=[p;[i for i in eachindex(views) if i!=p && (i>1 || seen || requested===true)]]
        vnames=[vnames[order];vnames[length(views)+1:end]];views=views[order]
        used=true
    end
    for (i,v) in enumerate(spherical_views)
        any(d->d["view"]==vnames[length(views)+i],datasets) || throw(ArgumentError("spherical view $(vnames[length(views)+i]) "*
            "has no dataset: a spherical view is seen through its datasets' detectors"))
    end
    MultiCameraConfig(names,vnames,views,datasets,z===nothing ? nothing : Float64.(z),base,used || requested===true,
        spherical_views,spherical,columns=="main",geometry)
end
const _OBSERVATION_GEOMETRY_KEYS=("pixel_arcsec","pixel_m","observer_distance_au","observer_distance_m","rotation","interpolation",
    "alignment_tolerance_deg")
const _POINTING_KEYS=("center_hpc_arcsec","roll_deg")

"""
The geometry of the observation file (`ObservationGeometry`, or `nothing` without `[observation] pixel_arcsec` or
`pixel_m`) and the Cartesian `[[views]]` with the main view's entry resolved to mu and azimuth_deg. The main view is
given by mu and azimuth_deg (from +x toward +y, the direction of the image toward disc centre) or by its pointing:
`center_hpc_arcsec` = [Tx, Ty] of the field centre and `roll_deg` of the image axes from solar west and north
(counterclockwise), seen from `[observation] observer_distance_au` (default 1; or `observer_distance_m`, from Sun
centre). The pixels are the columns, so the limbward direction must lie along an image axis (within
`alignment_tolerance_deg`, default 0.5): otherwise `rotation = "user"` (default) stops with the angle to rotate the data
by, and `rotation = "ffno"` turns the observation here (`interpolation` = "nearest", "linear" (default) or "cubic").
The pixel at the Sun is the angular pixel times the distance to the field centre (D − R without a pointing).
"""
function _main_view_geometry(cartesian,primary,obs)
    i=findfirst(v->String(get(v,"name",""))==primary,cartesian); raw=i===nothing ? nothing : cartesian[i]
    pointing=raw!==nothing && any(k->haskey(raw,k),_POINTING_KEYS)
    pixel=haskey(obs,"pixel_m") || haskey(obs,"pixel_arcsec")
    rotation=lowercase(String(get(obs,"rotation","user")))
    rotation in ("user","ffno") || throw(ArgumentError("[observation] rotation must be \"user\" or \"ffno\", got \"$rotation\""))
    interpolation=Symbol(lowercase(String(get(obs,"interpolation","linear"))))
    interpolation in IMAGE_INTERPOLATIONS || throw(ArgumentError("[observation] interpolation must be one of "*
        "$(join(string.(IMAGE_INTERPOLATIONS),", ")), got \"$interpolation\""))
    if !pixel
        pointing && throw(ArgumentError("[[views]] $primary is given by its pointing: set [observation] pixel_arcsec or pixel_m"))
        any(k->haskey(obs,k),_OBSERVATION_GEOMETRY_KEYS) && throw(ArgumentError("[observation] $(join(filter(k->haskey(obs,k),
            _OBSERVATION_GEOMETRY_KEYS),", ")) describe the observed pixels: set pixel_arcsec or pixel_m"))
        return cartesian,nothing
    end
    haskey(obs,"pixel_m") && haskey(obs,"pixel_arcsec") && throw(ArgumentError("give [observation] pixel_m or pixel_arcsec, not both"))
    distance=haskey(obs,"observer_distance_m") ? Float64(obs["observer_distance_m"]) :
        Float64(get(obs,"observer_distance_au",1.0))*ASTRONOMICAL_UNIT_M
    isfinite(distance) && distance>SOLAR_RADIUS_M || throw(ArgumentError("[observation] observer distance must exceed the solar radius"))
    tolerance=Float64(get(obs,"alignment_tolerance_deg",0.5))
    0<=tolerance<45 || throw(ArgumentError("[observation] alignment_tolerance_deg must lie in [0, 45)"))
    # the main view's μ and the limbward direction on the image
    mu,limb,range=if pointing
        for k in ("mu","azimuth_deg"); haskey(raw,k) && throw(ArgumentError("[[views]] $primary: give its pointing or mu and azimuth_deg, not both")); end
        g=pointing_geometry(_required(raw,"center_hpc_arcsec"),Float64(get(raw,"roll_deg",0.0)),distance)
        tx,ty=Float64.(raw["center_hpc_arcsec"]).*ARCSEC; p=hpc_to_hgs_surface(SolarObserver(0.0,0.0,distance),tx,ty)
        g.mu,g.limb_angle_deg,_norm(_sub(p,_scale(distance,(1.0,0.0,0.0))))
    elseif raw===nothing
        1.0,NaN,distance-SOLAR_RADIUS_M                     # the normal view
    else
        Float64(get(raw,"mu",1.0)),mod(Float64(get(raw,"azimuth_deg",0.0))-180.0,360.0),distance-SOLAR_RADIUS_M
    end
    p=haskey(obs,"pixel_m") ? Float64(obs["pixel_m"]) : Float64(obs["pixel_arcsec"])*ARCSEC*range
    isfinite(p) && p>0 || throw(ArgumentError("[observation] pixel size must be positive"))
    if raw===nothing
        rotation=="ffno" && throw(ArgumentError("[observation] rotation = \"ffno\": the main view is the normal view, there is nothing to align"))
        return cartesian,ObservationGeometry(p,1.0,:none,0.0,interpolation,limb)
    end
    mu<1-1e-9 || throw(ArgumentError("[[views]] $primary has mu = 1 (the disc centre): make the normal view the main view"))
    a=_main_view_alignment(limb,tolerance)
    if a.delta_deg!=0 && rotation=="user"
        throw(ArgumentError("the limbward direction lies at $(round(limb;digits=3))° from the image's +x axis: rotate the "*
            "observation by $(round(a.delta_deg;digits=3))° counterclockwise (onto the $(a.limb_axis) axis), or set "*
            "[observation] rotation = \"ffno\" to have it rotated, with interpolation = \"nearest\", \"linear\" or \"cubic\""))
    end
    resolved=Dict{String,Any}(k=>v for (k,v) in raw if !(k in _POINTING_KEYS))
    resolved["mu"]=mu; resolved["azimuth_deg"]=a.azimuth_deg
    cartesian=[j==i ? resolved : v for (j,v) in enumerate(cartesian)]
    cartesian,ObservationGeometry(p,mu,a.limb_axis,a.delta_deg,interpolation,limb)
end

function _camera_geometry(raw;shape=nothing)
    haskey(raw,"pixel_m")==haskey(raw,"pixel_arcsec") && throw(ArgumentError("specify exactly one of camera pixel_m or pixel_arcsec"))
    p=if haskey(raw,"pixel_m")
        Float64(raw["pixel_m"])
    else
        distance=haskey(raw,"observer_distance_m") ? Float64(raw["observer_distance_m"]) : Float64(_required(raw,"observer_distance_au"))*149597870700.0
        isfinite(distance) && distance>0 || throw(ArgumentError("observer distance must be positive"))
        Float64(raw["pixel_arcsec"])*pi/(180*3600)*distance
    end
    CameraGeometry(pixel_m=p,nx=Int(get(raw,"nx",shape===nothing ? 0 : shape[1])),ny=Int(get(raw,"ny",shape===nothing ? 0 : shape[2])),
        roll_deg=Float64(get(raw,"roll_deg",0.0)),offset_m=Tuple(Float64.(get(raw,"offset_m",[0,0]))),
        origin_m=haskey(raw,"origin_m") ? Tuple(Float64.(raw["origin_m"])) : nothing,flip=Symbol(get(raw,"flip","none")))
end
"""The camera with its detector's lower pixel edge from `center_pixel`, the (1-based) pixel at which it sees the centre of
the atmosphere's box; unchanged without it."""
function _placed_camera(geom,view,spatial,grid)
    haskey(spatial,"center_pixel") || return geom
    c=_camera_matrix(view,geom)*[(first(grid.x)+last(grid.x))/2,(first(grid.y)+last(grid.y))/2];p=geom.pixel_m;q=Float64.(spatial["center_pixel"])
    CameraGeometry(pixel_m=p,nx=geom.nx,ny=geom.ny,roll_deg=geom.roll_deg,offset_m=geom.offset_m,flip=geom.flip,
        origin_m=(c[1]-(q[1]-0.5)*p,c[2]-(q[2]-0.5)*p))
end
function _read_camera_observations(config)
    observations=[haskey(d,"observation") ? _read_observation_dataset(d,config.stokes) : h5open(d["file"],"r") do f
        storage=Symbol(get(d,"storage_order","python"));storage in (:python,:julia) || throw(ArgumentError("dataset storage_order must be python or julia"))
        readcube(key)=Float64.(_slyx_to_lsxy(_time_slice(_from_atmosphere_storage(read(f[key]),storage),config.time_index,4,key)))
        intensity=readcube(get(d,"intensity_dataset","intensity"));sigma=readcube(get(d,"sigma_dataset","sigma"))
        size(intensity)==size(sigma) && size(intensity,2)==length(config.stokes.components) || throw(DimensionMismatch(
            "camera dataset intensity/sigma shapes differ or their Stokes axis is not $(join(config.stokes.components,","))"))
        wave=vec(Float64.(read(f[get(d,"wavelength_dataset","wavelength_m")])))
        length(wave)==size(intensity,1) && all(isfinite,wave) || throw(DimensionMismatch("measured wavelength count differs"))
        frame=Symbol(get(d,"wavelength_frame","air"));frame in (:air,:vacuum) || throw(ArgumentError("dataset wavelength_frame must be air or vacuum"))
        frame===:vacuum && (wave=_vacuum_to_air_nm.(wave.*1e9).*1e-9)
        mask=haskey(d,"mask_dataset") ? readcube(d["mask_dataset"]) : ones(size(intensity))
        size(mask)==size(intensity) && all(isfinite,mask) && all(>=(0),mask) || throw(ArgumentError("dataset mask must be finite, nonnegative and match intensity"))
        # Invalid samples may occur only under an explicit zero mask.
        valid=isfinite.(intensity).&isfinite.(sigma).&(sigma.>0)
        all(valid .| (mask.==0)) || throw(ArgumentError("nonfinite intensity or invalid sigma outside the dataset mask"))
        intensity[.!valid].=0;sigma[.!valid].=1
        (intensity=intensity,sigma=sigma,mask=mask,wavelength=wave)
    end for d in config.multi_camera.datasets]
    _check_line_shifts(config.multi_camera.datasets,observations;line_center=config.line_center,atom_lines=_check_atom_lines(config))
    observations
end

"""The camera operator of a run's datasets, in dataset order. A spherical view's datasets are the run's own
(`spherical`, from `_prepare_spherical_views`): their detector images on the root, their shapes elsewhere."""
function _build_camera_operator(config,grid,observations=nothing;spherical=nothing,data_signature="")
    mc=config.multi_camera;nλ=length(config.synthesis.wavelength_m);nx=length(grid.x);ny=length(grid.y)
    starts=cumsum(vcat(0,[r.count for r in config.regions]));ds=AbstractCameraDataset[]
    for (i,raw) in enumerate(mc.datasets)
        line=only(raw["lines"]);li=only(findall(==(line),mc.line_names));vi=only(findall(==(raw["view"]),mc.view_names))
        if vi>length(mc.views)
            spherical===nothing && throw(ArgumentError("dataset $(raw["name"]) is on a spherical view: its operator is built "*
                "with the run's spherical views"))
            push!(ds,get(spherical.datasets,i,nothing)===nothing ? SphericalDatasetShape(String(raw["name"]),vi,spherical.shapes[i]) :
                spherical.datasets[i])
            continue
        end
        range=starts[li]+1:starts[li+1]
        ob=observations===nothing ? nothing : observations[i]
        measured=ob===nothing ? Float64.(_required(raw,"wavelength_angstrom")).*1e-10 : ob.wavelength
        spatial=get(raw,"spatial",Dict());shape=ob===nothing ? nothing : size(ob.intensity)[3:4]
        geom=_placed_camera(_camera_geometry(spatial;shape),mc.views[vi],spatial,grid)
        if geom.pixel_m+1e-9<max(config.synthesis.dx_m,config.synthesis.dy_m)
            @warn "Camera pixels are finer than the atmospheric grid; conservative piecewise-constant resampling preserves the supplied footprint resolution and does not add physical resolution" dataset=raw["name"] pixel_m=geom.pixel_m dx_m=config.synthesis.dx_m dy_m=config.synthesis.dy_m
        end
        coarse=CameraMap(grid.x,grid.y,config.synthesis.dx_m,config.synthesis.dy_m,mc.views[vi],geom)
        shape===nothing || coarse.output_shape==shape || throw(DimensionMismatch("configured camera shape differs from data"))
        k=Int(get(spatial,"integration_subpixels",1));k>=1 || throw(ArgumentError("integration_subpixels must be positive"))
        kernel=camera_psf(spatial,geom.pixel_m/k);halo=(size(kernel).-1).÷2
        finegeom=CameraGeometry(pixel_m=geom.pixel_m/k,nx=coarse.output_shape[1]*k+2halo[1],ny=coarse.output_shape[2]*k+2halo[2],
            roll_deg=geom.roll_deg,offset_m=geom.offset_m,origin_m=(first(coarse.x_m)-geom.pixel_m/2-halo[1]*geom.pixel_m/k,first(coarse.y_m)-geom.pixel_m/2-halo[2]*geom.pixel_m/k),flip=geom.flip)
        camera=k==1 && halo==(0,0) ? coarse : CameraMap(grid.x,grid.y,config.synthesis.dx_m,config.synthesis.dy_m,mc.views[vi],finegeom)
        R,scale=_dataset_response(config,raw,range,measured)
        push!(ds,CameraDataset(String(raw["name"]),vi,collect(range).+(vi-1)*nλ,R,camera,kernel,k,measured,scale,halo;
            stokes=config.stokes))
    end
    CameraObservation(ds,(nλ*length(mc.views)+(spherical===nothing ? 0 : spherical.planes),length(config.stokes.components),nx,ny);
        data_signature)
end
"""
Scales the masks of the datasets (`weights` on their `ranges`) so that the data term, the sum of squares over all fitted
samples divided by their number, is Σ w_d χ²_d / Σ w_d: χ²_d is dataset d's own mean square residual and w_d its weight.
Equal weights then count equally whatever the numbers of pixels and wavelengths, and the data term keeps its size
against the regularization when a dataset is added. A dataset without a fitted sample, or of weight 0, is left out.
"""
function _balance_datasets!(weights,ranges,requested)
    counts=[count(>(0),@view weights[r]) for r in ranges]
    used=[n>0 && w>0 for (n,w) in zip(counts,requested)]
    any(used) || throw(ArgumentError("no dataset has a fitted sample and a positive weight"))
    total=sum(counts[used]);share=sum(requested[used])
    for (r,n,w,u) in zip(ranges,counts,requested,used)
        @view(weights[r]).*=u ? sqrt(w/share*total/n) : 0.0
    end
    weights
end

"""One run-log line with every dataset's share of the data term and its weighted mean square residual (collective), so
that a dataset the fit neglects shows. Other observation models have one dataset: nothing."""
_log_dataset_chi2(model,output,observation,distributed,active,context)=nothing
function _log_dataset_chi2(model::CameraObservation,output,observation,distributed,active,context)
    length(model.datasets)>1 || return nothing
    n1,S,nx,_=model.packed_shape;xr=distributed.tile.xrange;yr=distributed.tile.yrange;last_=last.(model.ranges)
    chi=zeros(length(model.datasets))
    for y in axes(output,4),x in axes(output,3),s in axes(output,2),i in axes(output,1)
        w=observation.inversion_weights[i,s,x,y];w==0 && continue
        k=i+n1*((s-1)+S*((xr[x]-1)+nx*(yr[y]-1)))         # the sample's place in the packed cube
        chi[searchsortedfirst(last_,k)]+=abs2(w*(output[i,s,x,y]-observation.spectrum.data[i,s,x,y])/observation.sigma[i,s,x,y])
    end
    chi=[allreduce_sum(c,context)/active for c in chi];total=sum(chi)
    _log_line(context,"DATASETS chi2 "*join(("$(d.name)=$(round(c;sigdigits=4)) ($(round(100c/max(total,floatmin());digits=1))%)"
        for (d,c) in zip(model.datasets,chi)),"  "))
end

function _pack_camera_observations(model,observations,config)
    data=zeros(model.packed_shape);sigma=ones(model.packed_shape);weights=zeros(model.packed_shape)
    requested=[Float64(get(raw,"weight",1.0)) for raw in config.multi_camera.datasets]
    for (d,r,ob,raw) in zip(model.datasets,model.ranges,observations,config.multi_camera.datasets)
        size(ob.intensity)==_dataset_shape(d) || throw(DimensionMismatch("dataset $(d.name) shape differs"))
        valid=_dataset_valid(d)
        d isa CameraDataset && get(raw,"include_periodic_fill",false) && fill!(valid,true)   # spherical: in the rays' validity
        data[r].=vec(ob.intensity);sigma[r].=vec(ob.sigma)
        weights[r].=vec(ob.mask.*reshape(valid,1,1,size(valid)...))
    end
    _balance_datasets!(weights,model.ranges,requested)
    ObservationCube(SpectralCube(data,collect(Float64,1:size(data,1)),config.stokes),sigma,weights)
end
"""The observation of the main view alone (the observation file on the model grid, with its Gaussian PSF) when other
views are only computed: `inner` applied to the first `n` spectra of the stacked views."""
struct PrimaryViewObservation{O<:AbstractObservationModel,C} <: AbstractObservationModel
    inner::O
    n::Int
    cube::C          # rank-local normal-view spectra (inner's input)
    bar::Array{Float64,4}
end
function _distributed_observation!(output,intrinsic,model::PrimaryViewObservation,distributed,context)
    @views model.cube.data.=intrinsic.data[1:model.n,:,:,:]
    _distributed_observation!(output,model.cube,model.inner,distributed,context)
end
function observation_vjp!(intrinsic_bar,output_bar,model::PrimaryViewObservation,intrinsic,distributed,context)
    @views model.cube.data.=intrinsic.data[1:model.n,:,:,:]
    observation_vjp!(model.bar,output_bar,model.inner,model.cube,distributed,context)
    fill!(intrinsic_bar,0); @views intrinsic_bar[1:model.n,:,:,:].=model.bar
    intrinsic_bar
end

"""
The observation of the main view on its image's axes. The synthesis gives a view's Q and U on its own sky axes
(`stokes_frame`: e1 along the tilt on the sky), the observation file holds them on the image's (e1 the image of the
local +x axis, `observer_axes`); `rotation_deg` = −γ, γ the angle of the image's e1 in the view's frame, turns them
before `inner` (Q + iU times e^{−2iγ}), and the VJP turns the cotangent back.
"""
struct ImageFrameObservation{O<:AbstractObservationModel,C} <: AbstractObservationModel
    inner::O
    rotation_deg::Float64
    stokes::StokesSet
    cube::C
end
function _distributed_observation!(output,intrinsic,model::ImageFrameObservation,distributed,context)
    copyto!(model.cube.data,intrinsic.data); rotate_stokes_frame!(model.cube.data,model.stokes,model.rotation_deg)
    _distributed_observation!(output,model.cube,model.inner,distributed,context)
end
function observation_vjp!(intrinsic_bar,output_bar,model::ImageFrameObservation,intrinsic,distributed,context)
    copyto!(model.cube.data,intrinsic.data); rotate_stokes_frame!(model.cube.data,model.stokes,model.rotation_deg)
    observation_vjp!(intrinsic_bar,output_bar,model.inner,model.cube,distributed,context)
    rotate_stokes_frame!(intrinsic_bar,model.stokes,-model.rotation_deg)
end

"""The rotation [deg] of Q + iU (as `rotate_stokes_frame!`) from a view's own sky axes to its image's axes."""
function image_frame_rotation(view::ViewGeometry)
    is_vertical(view) && return 0.0
    f=stokes_frame(view); _,e1,_=observer_axes(view)
    -atand(e1[1]*f.e2[1]+e1[2]*f.e2[2]+e1[3]*f.e2[3],e1[1]*f.e1[1]+e1[2]*f.e1[2]+e1[3]*f.e1[3])
end

"""`observation` on the main view's image axes (`ImageFrameObservation`) when the run fits Q or U of an inclined main
view from the observation file and the frames differ by other than a half turn; else `observation` itself."""
function _image_frame_observation(config,observation,nλ,nx,ny)
    mc=config.multi_camera; main=primary_view(mc); stokes=config.stokes
    (has_datasets(mc) || !any(c->c in (:Q,:U),stokes.components)) && return observation
    β=image_frame_rotation(main); abs(sind(2β))<1e-12 && abs(cosd(2β)-1)<1e-12 && return observation
    ImageFrameObservation(observation,β,stokes,SpectralCube(zeros(nλ,length(stokes.components),nx,ny),
        config.synthesis.wavelength_m,stokes))
end

"""
Set up the views of a run (collective): when a view is sampled along rays (any view but the one the columns run along)
the synthesizer becomes a `MultiViewSynthesizer` over the main view and the other views, its intrinsic spectra stacked
view after view; with datasets the observation becomes their `CameraObservation`, else the main view's observation of
the observation file. The views no dataset sees are synthesized for the outputs only; the derivatives skip them.
"""
function _prepare_multi_camera(config,model,workspace,distributed,root_inputs,context)
    mc=config.multi_camera;kind=config.atmosphere.vertical_coordinate
    distributed.global_grid.view==column_view(mc,kind) || throw(ArgumentError("the atmosphere's columns run along "*
        "mu = $(distributed.global_grid.view.mu), not along the run's column view (column_view)"))
    rays=has_ray_views(mc,kind)
    framed=_image_frame_observation(config,model.observation,length(config.synthesis.wavelength_m),
        size(workspace.intrinsic.data)[3:4]...)
    framed===model.observation || (model=HybridForwardModel(model.populations,model.redistribution,model.synthesizer,framed,
        model.equilibrium,model.capabilities;prepared_equilibrium=model.prepared_equilibrium[]))
    (rays || has_datasets(mc)) || return model,workspace,root_inputs
    obs=config.mode===:inversion && has_datasets(mc) ? mpi_broadcast(isroot(context) ? root_inputs.observation : nothing,context) : nothing
    nλ=length(config.synthesis.wavelength_m);nx,ny=size(workspace.intrinsic.data)[3:4]
    spherical=has_spherical_views(mc) ? _prepare_spherical_views(config,model,distributed,context,obs,nλ*length(mc.views)) : nothing
    # the data the datasets fit, whatever the views: a checkpoint is of these data
    signature=has_datasets(mc) ? mpi_broadcast(isroot(context) ? _camera_data_signature(mc,obs) : nothing,context) : ""
    operator=has_datasets(mc) ? _build_camera_operator(config,distributed.global_grid,obs;spherical,data_signature=signature) : nothing
    synthesizer=model.synthesizer;nv=1
    if rays
        global_a=gather_atmosphere(distributed,context)
        zaxis=mpi_broadcast(isroot(context) ? (mc.ray_z_m===nothing ? (vertical_coordinate(global_a.grid)===:z_m ? native_depth(global_a.grid) : vec(sum(global_a.z;dims=(2,3))./(size(global_a.z,2)*size(global_a.z,3)))) : mc.ray_z_m) : nothing,context)
        VerticalAxis(:z_m,Float64.(zaxis))
        _log_line(context,"VIEWS $(join(mc.view_names,", ")); ray_mesh_levels=$(length(zaxis)) top_m=$(first(zaxis)) "*
            "bottom_m=$(last(zaxis)) endpoint_extension=constant")
        active=[operator===nothing ? (i==1 && config.mode===:inversion) : any(d->d.view_index==i,operator.datasets)
            for i in eachindex(mc.views)]
        synthesizer=MultiViewSynthesizer(model.synthesizer,distributed,context,mc.views,config.synthesis.wavelength_m,
            Float64.(zaxis),config.synthesis.dx_m,config.synthesis.dy_m,signature;active,stokes=config.stokes)
        nv=length(mc.views)
    end
    if spherical!==nothing
        synthesizer=_spherical_synthesizer(synthesizer,nλ*nv,spherical,model.populations,distributed,context)
    end
    if operator!==nothing && isroot(context)
        stops=cumsum([r.count for r in config.regions])
        for raw in mc.datasets                                  # what sst_fpi chose, since the user did not write it
            get(get(raw,"spectral_response",Dict()),"type","none")=="sst_fpi" || continue
            li=only(findall(==(only(raw["lines"])),mc.line_names))
            s=_sst_response(raw,config.synthesis.wavelength_m[stops[li]-config.regions[li].count+1:stops[li]])
            _log_line(context,"SST_FPI dataset=$(raw["name"]) instrument=$(uppercase(String(s.instrument))) at $(round(s.w0;digits=2)) Å: "*
                "FWHM $(round(1e3s.fwhm;digits=1)) mÅ, $(length(s.profile)) grid points; prefilter centre $(round(s.prefilter[1]*1e10;digits=2)) Å, "*
                "FWHM $(round(s.prefilter[2]*1e10;digits=2)) Å")
        end
        for (d,raw) in zip(operator.datasets,mc.datasets)
            d isa CameraDataset || continue
            haskey(raw,"flat_drift_pixels") && _log_line(context,"CAMERA dataset=$(d.name) flat geometry: up to "*
                "$(round(raw["flat_drift_pixels"];sigdigits=3)) pixels from the curved Sun at the corners of its field")
            _log_line(context,"CAMERA dataset=$(d.name) view=$(mc.view_names[d.view_index]) shape=$(_dataset_shape(d)) masked_partial_pixels=$(count(<(1-1e-8),d.camera.coverage))")
        end
    end
    P=spherical===nothing ? 0 : spherical.planes
    # the spherical views' packed planes follow the Cartesian views' spectra; their "wavelengths" are plane numbers
    S=length(config.stokes.components)
    intrinsic=SpectralCube(zeros(nλ*nv+P,S,nx,ny),[repeat(config.synthesis.wavelength_m,nv);collect(1.0:P)],config.stokes)
    observation,output=if operator!==nothing
        operator,SpectralCube(zeros(operator.packed_shape[1],S,nx,ny),collect(Float64,1:operator.packed_shape[1]),config.stokes)
    else
        PrimaryViewObservation(model.observation,nλ,SpectralCube(zeros(nλ,S,nx,ny),config.synthesis.wavelength_m,config.stokes),
            zeros(nλ,S,nx,ny)),workspace.output
    end
    work=HybridForwardWorkspace(workspace.populations,intrinsic,output,workspace.synthesis_cache)
    wrapped=HybridForwardModel(model.populations,model.redistribution,synthesizer,observation,model.equilibrium,model.capabilities;
        prepared_equilibrium=model.prepared_equilibrium[])
    inputs=isroot(context) && config.mode===:inversion && operator!==nothing ?
        InversionInputBundle(root_inputs.atmosphere,_pack_camera_observations(operator,obs,config)) : root_inputs
    wrapped,work,inputs
end

"""The spectra of every view (stacked) and each sampled view's atmosphere along its rays, on rank 0 (collective):
what the outputs write besides the main view's spectra and the columns. `nothing` for a run on the columns' view alone."""
function _gather_views(config,model,workspace,distributed,context)
    mc=config.multi_camera
    (has_ray_views(mc,config.atmosphere.vertical_coordinate) || has_datasets(mc)) || return nothing
    intrinsic=gather_spectrum(workspace.intrinsic,distributed,context)
    m=model.synthesizer;rays=nothing
    # the spherical views' mesh atmosphere of the state (the root's), for their per-sample outputs: `_state_mesh!` is
    # collective and called on every rank alike (only the root holds a mesh), and rebuilds it only for another state
    mesh=m isa SphericalViewsSynthesizer ? (mc.spherical.samples ?
        _state_mesh!(m,distributed.local_atmosphere,workspace.populations) : m.mesh) : nothing
    m isa SphericalViewsSynthesizer && (m=m.inner)
    if m isa MultiViewSynthesizer
        c=_rays_at!(m,distributed.local_atmosphere,workspace.populations)
        rays=isroot(context) ? [(fields=Dict(k=>copy(v) for (k,v) in c.ray[r]),populations=Dict(k=>copy(v) for (k,v) in c.raypop[r]),
            zaxis=copy(m.zaxis)) for r in eachindex(c.ray)] : nothing
    end
    isroot(context) ? (intrinsic=intrinsic,rays=rays,observation=model.observation,mesh=mesh) : nothing
end

"""Each view's spectra but the main view's (`views/<name>` of the synthesis file) on the grid of its ray origins."""
function _write_view_spectra(file,config,result)
    mc=config.multi_camera;has_inclined_views(mc) || return nothing
    nλ=length(config.synthesis.wavelength_m);scale=output_intensity_scale(config.regions,config.outputs.intensity_units)
    group=create_group(file,"views")
    for vi in 2:length(mc.views)
        g=create_group(group,mc.view_names[vi])
        g["intensity"]=_with_time_slyx(result.views.intrinsic.data[(vi-1)*nλ+1:vi*nλ,:,:,:].*scale)
        attributes(g["intensity"])["units"]=first(INTENSITY_UNITS[config.outputs.intensity_units])
        g["normalization"]=reduce(vcat,[fill(region.normalization,region.count) for region in config.regions])
        g["wavelength_m"]=_output_wavelength(config.synthesis.wavelength_m,config.outputs.wavelength_frame)
        g["x_m"]=result.atmosphere.grid.x;g["y_m"]=result.atmosphere.grid.y
        attributes(g)["axis_order"]="time,stokes,wavelength,y,x"
        attributes(g)["x_y"]="ray origins at z = 0"
        for (key,value) in _output_view_attributes(config,mc.views[vi],_view_columns(mc.views[vi],atmosphere_view(config)))
            attributes(g)[key]=value
        end
    end
    nothing
end

"""Each sampled view's atmosphere along its rays (`views/<name>` of the atmosphere file), on the ray height mesh: every
view but the one the columns run along (the main view itself on a z axis)."""
function _write_view_atmospheres(file,config,result)
    mc=config.multi_camera;columns=atmosphere_view(config)
    has_ray_views(mc,config.atmosphere.vertical_coordinate) || return nothing
    group=create_group(file,"views")
    sampled=[vi for vi in eachindex(mc.views) if mc.views[vi]!=columns]
    for (r,vi) in enumerate(sampled)
        g=create_group(group,mc.view_names[vi]);ray=result.views.rays[r]
        g["z_m"]=ray.zaxis;g["x_m"]=result.atmosphere.grid.x;g["y_m"]=result.atmosphere.grid.y
        for name in (:temperature,:vx,:vy,:vz,:vturb,:pgas,:rho,:ne,:Bx,:By,:Bz,:h_neutral,:h_proton)
            haskey(ray.fields,name) || continue
            value=ray.fields[name]
            g[string(name)]=_with_time_zyx(name===:vz && config.vz_positive===:down ? -value : value)
        end
        if !isempty(ray.populations)
            if haskey(ray.populations,:_single)
                g["populations"]=permutedims(ray.populations[:_single],(4,1,3,2))
            else
                pg=create_group(g,"populations")
                for (species,value) in ray.populations;pg[string(species)]=permutedims(value,(4,1,3,2));end
            end
        end
        attributes(g)["axis_order"]="time,z,y,x; populations=level,z,y,x"
        attributes(g)["vertical_coordinate"]="z_m";attributes(g)["vertical_order"]="top_first"
        attributes(g)["x_y"]="ray origins at z = 0"
        for (key,value) in _output_view_attributes(config,mc.views[vi],"rays");attributes(g)[key]=value;end
    end
    nothing
end

function _write_camera_datasets(file,config,result)
    observations=config.mode===:inversion ? _read_camera_observations(config) : nothing
    # spherical views: the run's own operator (its rays were traced once); Cartesian datasets are rebuilt as they were
    model=has_spherical_views(config.multi_camera) ? result.views.observation :
        _build_camera_operator(config,result.atmosphere.grid,observations)
    group=create_group(file,"datasets");active=0;metrics=NamedTuple[]
    for (i,(d,r)) in enumerate(zip(model.datasets,model.ranges))
        if d isa SphericalCameraDataset
            _write_spherical_dataset(create_group(group,d.name),config,d,reshape(result.synthesis.data[r],_dataset_shape(d));
                mesh=result.views.mesh)
            continue
        end
        g=create_group(group,d.name);image=reshape(result.synthesis.data[r],_dataset_shape(d))
        g["intensity"]=_with_time_slyx(image);g["wavelength_m"]=_output_wavelength(d.measured_m,config.outputs.wavelength_frame)
        k=d.integration;g["x_m"]=[sum(d.camera.x_m[d.halo[1]+(j-1)*k+1:d.halo[1]+j*k])/k for j in 1:(d.camera.output_shape[1]-2d.halo[1])÷k]
        g["y_m"]=[sum(d.camera.y_m[d.halo[2]+(j-1)*k+1:d.halo[2]+j*k])/k for j in 1:(d.camera.output_shape[2]-2d.halo[2])÷k]
        g["coverage"]=permutedims(_detector_coverage(d))
        attributes(g)["view"]=config.multi_camera.view_names[d.view_index]
        attributes(g)["pixel_m"]=d.camera.geometry.pixel_m*k
        attributes(g)["axis_order"]="time,stokes,wavelength,y,x"
        attributes(g)["intensity_units"]=String(config.outputs.intensity_units)
        attributes(g)["wavelength_frame"]=String(config.outputs.wavelength_frame)
        for (key,value) in view_attributes(config.multi_camera.views[d.view_index],"rays");attributes(g)[key]=value;end
        if observations!==nothing
            packed=_pack_camera_observations(model,observations,config);weight=reshape(packed.inversion_weights[r],_dataset_shape(d));ob=observations[i]
            residual=(image.-ob.intensity)./ob.sigma;mask=weight.>0
            g["residual_sigma"]=_with_time_slyx(residual);g["active_mask"]=_with_time_slyx(Int.(mask))
            g["chi2_unweighted"]=sum(abs2,residual[mask]);g["weighted_residual_sum_squares"]=sum(abs2,weight.*residual)
            active+=count(mask);push!(metrics,(g=g,sum=sum(abs2,weight.*residual)))
        end
    end
    for entry in metrics;entry.g["objective_contribution"]=entry.sum/active;end
    attributes(file)["dataset_configuration_toml"]=sprint(io->TOML.print(io,Dict("datasets"=>config.multi_camera.datasets)))
end
"""The identity of a run's camera operator for its checkpoints: datasets, views, ray mesh and wavelengths, and with `data`
the observed data they fit (`CameraObservation.data_signature`, set whatever the views)."""
function _camera_checkpoint_signature(model;data::Bool=true)
    io=IOBuffer();m=model.synthesizer
    # the operator's definition only: its work buffers change at every evaluation
    o=model.observation
    datasets=[d isa CameraDataset ? (d.name,d.view_index,d.wavelength_indices,d.response,d.camera.weights,d.camera.coverage,camera_stokes_matrix(d.camera.geometry),d.camera.output_shape,
        d.kernel,d.integration,d.measured_m,d.scale,d.halo) : _dataset_signature(d) for d in o.datasets]
    m isa SphericalViewsSynthesizer && (m=m.inner)
    views=m isa MultiViewSynthesizer ? (m.views,m.zaxis,m.wavelength) : ([ViewGeometry()],nothing,nothing)
    serialize(io,(version=3,views=views[1],z=views[2],wavelength=views[3],
        observation=(datasets,o.ranges,o.packed_shape,o.input_shape),data=data ? o.data_signature : ""))
    bytes2hex(sha256(take!(io)))
end

"""The identity of the data a camera run fits: the observed arrays, and the datasets' weights and periodic fill, which
set the inversion weights. Not where the files lie: a run moved to another directory keeps it (the operator has its own,
`_camera_checkpoint_signature`)."""
function _camera_data_signature(config,observations)
    sets=config.datasets
    io=IOBuffer();serialize(io,(observations=observations,weights=[Float64(get(d,"weight",1.0)) for d in sets],
        periodic=[Bool(get(d,"include_periodic_fill",false)) for d in sets]));bytes2hex(sha256(take!(io)))
end
