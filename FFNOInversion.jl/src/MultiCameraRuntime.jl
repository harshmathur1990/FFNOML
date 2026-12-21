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
    RaySamplingPlan((length(zaxis),nx,ny),size(z),z,Float64.(zaxis),ShearPlan(zaxis,dx,dy,slant(view),1))
end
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
source fields, their logs and populations; each inclined view's ray fields and populations on the root and rank-local
(by ray slot: `slots[view]`, 0 for the normal view); each slot's synthesizer bound to them; the normal view's synthesis
cache and population cotangent; tangent and cotangent scratch; one MPI tile buffer. `bytes` is the total, logged."""
mutable struct MultiViewCache
    fingerprint::Float64
    slots::Vector{Int}
    normalcache::Any                                       # the normal view's ThreadedSynthesisCache (source levels)
    normalpopbar::Any                                      # rank-local population cotangent of the normal view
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
"""Spectra of `views` (`views[1]` may be the normal view, synthesized on the source columns themselves; the others are
sampled along rays onto the height mesh `zaxis`), stacked view after view."""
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
function _rebind_opacity(m::MuspelLineOpacityModel,rebind)
    MuspelLineOpacityModel(m.line,m.continuum,m.voigt,rebind(m.hydrogen_populations),m.lower_level,m.upper_level,
        m.include_continuum,m.neutral_hydrogen,m.center_nm,m.total_per_rho,m.no_inversion,m.lower_fraction,m.upper_fraction)
end
_rebind_synthesizer(model::MockIntensitySynthesizer,old,new)=model
_rebind_synthesizer(setups::AbstractVector{<:RegionSynthesisSetup},old,new)=
    [RegionSynthesisSetup(s.wavelength_air_m,s.wavelength_vacuum_m,_rebind_synthesizer(s.synthesizer,old,new)) for s in setups]

_ray_local_pop(local_pop,p)=p isa AbstractDict ? local_pop : local_pop[:_single]

function _multi_view_cache(m::MultiViewSynthesizer,a,p)
    ctx=m.context;d=m.distributed;root=isroot(ctx);g=d.global_grid
    slots=zeros(Int,length(m.views));rayviews=ViewGeometry[]
    for (i,v) in enumerate(m.views); is_vertical(v) || (push!(rayviews,v); slots[i]=length(rayviews)); end
    nv=length(rayviews)
    nz=nlevels(g);nx=length(g.x);ny=length(g.y);nr=length(m.zaxis)
    a.z===nothing && throw(ArgumentError("camera views require equilibrium heights"))
    names=Symbol[n for n in (_RAY_FIELDS...,:Bx,:By,:Bz,:h_neutral,:h_proton) if _has_ray_field(a,n)]
    rootarray(shape...)=root ? zeros(shape...) : zeros(ntuple(_->0,length(shape))...)
    levels=Dict(k=>size(v,4) for (k,v) in _population_pairs(p))
    source=Dict(n=>rootarray(nz,nx,ny) for n in (names...,:z));logsource=Dict(n=>rootarray(nz,nx,ny) for n in names if _ray_log(n))
    sourcepop=Dict(k=>rootarray(nz,nx,ny,L) for (k,L) in levels)
    plans=root ? [RaySamplingPlan((nr,nx,ny),(nz,nx,ny),source[:z],m.zaxis,ShearPlan(m.zaxis,m.dx,m.dy,slant(v),1)) for v in rayviews] : RaySamplingPlan[]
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
    _log_line(ctx,"CAMERA multi-view buffers (allocated once): $(nv) inclined views$(normal ? " and the normal view" : ""), source $(nz)×$(nx)×$(ny), rays $(nr) levels, "*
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

"""A cheap, collective identity of the state the rays were built from (heights, fields, populations)."""
function _ray_fingerprint(m,a,p)
    f=0.0
    for (i,n) in enumerate((:temperature,:vx,:vy,:vz,:vturb,:z))
        v=getfield(a,n);v===nothing || (f+=i*sum(v))
    end
    for (k,v) in _population_pairs(p);f+=sum(v);end
    m.context.enabled ? MPI.Allreduce(f,+,m.context.comm) : f
end

"""Sample every view's rays from the current state into the cache (collective). Allocation-free after the first call."""
function _update_rays!(m::MultiViewSynthesizer,a,p)
    m.cache===nothing && (m.cache=_multi_view_cache(m,a,p))
    c=m.cache;ctx=m.context;tile=m.distributed.tile;root=isroot(ctx)
    for (i,n) in enumerate((c.names...,:z))
        gather_field!(c.source[n],_local_field(a,n),tile,ctx,c.scratch;tag=1600+i)
    end
    for (k,v) in _population_pairs(p),l in axes(v,4)
        gather_field!(root ? @view(c.sourcepop[k][:,:,:,l]) : v,@view(v[:,:,:,l]),tile,ctx,c.scratch;tag=1640+l)   # non-root: unused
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
            distribute_field!(_local_field(ra,n),root ? c.ray[vi][n] : nothing,tile,ctx,c.scratch;tag=1660+i)
        end
        for (k,P) in c.localpop[vi],l in axes(P,4)
            distribute_field!(@view(P[:,:,:,l]),root ? @view(c.raypop[vi][k][:,:,:,l]) : nothing,tile,ctx,c.scratch;tag=1690+l)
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
        if r==0                                   # the normal view: the source columns themselves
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
        gather_field!(c.dsource[name],_bar_field(d,name),tile,ctx,c.scratch;tag=1700+i)
    end
    for (k,v) in _population_pairs(pd),l in axes(v,4)
        gather_field!(root ? @view(c.dsourcepop[k][:,:,:,l]) : v,@view(v[:,:,:,l]),tile,ctx,c.scratch;tag=1740+l)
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
            distribute_field!(_bar_field(rt,name),root ? c.dray[name] : nothing,tile,ctx,c.scratch;tag=1760+i)
        end
        for (k,P) in rpt,l in axes(P,4)
            distribute_field!(@view(P[:,:,:,l]),root ? @view(c.draypop[k][:,:,:,l]) : nothing,tile,ctx,c.scratch;tag=1790+l)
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
        if r==0                                       # the normal view: straight onto the source columns
            synthesis_vjp!(bar,m.base,redistribution,a,p,c.cube,@view(seed[(vi-1)*n+1:vi*n,:,:,:]);
                population_bar=c.normalpopbar)
            normal=true; continue
        end
        rb=c.raytangent;_zero_cotangent!(rb)
        rpb=synthesis_vjp!(rb,c.synths[r],redistribution,c.rayatmos[r].local_atmosphere,_ray_local_pop(c.localpop[r],p),
            c.cube,@view(seed[(vi-1)*n+1:vi*n,:,:,:]);population_bar=_ray_local_pop(c.raypoptangent,p))
        for (i,name) in enumerate(c.dnames)
            name===:z && continue
            gather_field!(c.dray[name],_bar_field(rb,name),tile,ctx,c.scratch;tag=1840+i)
        end
        for (k,v) in _population_pairs(rpb),l in axes(v,4)
            gather_field!(root ? @view(c.draypop[k][:,:,:,l]) : v,@view(v[:,:,:,l]),tile,ctx,c.scratch;tag=1880+l)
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
        distribute_field!(c.localbar[name],root ? c.sourcebar[name] : nothing,tile,ctx,c.scratch;tag=1900+i)
        _bar_field(bar,name).+=c.localbar[name]
    end
    pb=_zero_populations!(population_bar)    # one combined population VJP is called by the existing outer pullback
    for (k,P) in c.localpopbar,l in axes(P,4)
        distribute_field!(@view(P[:,:,:,l]),root ? @view(c.sourcepopbar[k][:,:,:,l]) : nothing,tile,ctx,c.scratch;tag=1940+l)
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
    w.scratch=zeros(max(model.input_shape[1],model.packed_shape[1])*tilemax)
    datasetbytes=sum(_dataset_bytes(d) for d in model.datasets;init=0)
    bytes=sizeof(w.gathered)+sizeof(w.inputbar)+sizeof(w.packed)+sizeof(w.packedbar)+sizeof(w.scratch)+datasetbytes
    _log_line(context,"CAMERA operator buffers (allocated once): $(length(model.datasets)) datasets, intrinsic $(model.input_shape), "*
        "packed $(model.packed_shape); root $(round(bytes/2^20;digits=1)) MiB")
    w
end
function _distributed_observation!(output,intrinsic,model::CameraObservation,distributed,context)
    w=_camera_work!(model,distributed,context);root=isroot(context);tile=distributed.tile
    gather_field!(root ? w.gathered : intrinsic.data,intrinsic.data,tile,context,w.scratch;tag=1901)
    root && _camera_forward!(w.packed,model,w.gathered)
    distribute_field!(output.data,root ? w.packed : nothing,tile,context,w.scratch;tag=1902)
    output
end
function observation_vjp!(intrinsic_bar,output_bar,model::CameraObservation,intrinsic,distributed,context)
    w=_camera_work!(model,distributed,context);root=isroot(context);tile=distributed.tile
    gather_field!(root ? w.packedbar : output_bar,output_bar,tile,context,w.scratch;tag=1903)
    root && _camera_transpose!(w.inputbar,model,w.packedbar)
    distribute_field!(intrinsic_bar,root ? w.inputbar : nothing,tile,context,w.scratch;tag=1904)
    intrinsic_bar
end

"""
The views of a configuration (`MultiCameraConfig`), or `nothing` for a run on the normal view alone. `[[views]]` lists
inclined views (name, mu < 1, azimuth_deg, geometry, default inclined); the normal view, named "normal", is implicit.
`[[datasets]]` fit named `[[lines]]` seen from a view, "normal" included; without datasets an inversion fits the
observation file on the model grid, which is the normal view.
"""
function _multi_camera_config!(cfg,base;forward_only::Bool=false)
    haskey(cfg,"view") && throw(ArgumentError("[view] was removed: the atmosphere is always vertical columns, and the "*
        "normal view (mu = 1) is always computed; list inclined views in [[views]] (name, mu, azimuth_deg) and fit them "*
        "with [[datasets]]"))
    haskey(get(cfg,"outputs",Dict()),"camera") && throw(ArgumentError("[outputs.camera] was removed: add a [[datasets]] "*
        "entry for a camera image of a view"))
    any(haskey(cfg,k) for k in ("lines","views","datasets")) || return nothing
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
    # the calculation uses the normal view: no inclined view, a dataset on it, or the observation file of an inversion
    used=length(views)==1 || any(d->d["view"]==NORMAL_VIEW,datasets) || (!forward_only && isempty(datasets))
    requested=get(get(cfg,"outputs",Dict()),"normal_view",nothing)
    requested===nothing || requested isa Bool || throw(ArgumentError("[outputs] normal_view must be true or false"))
    used && requested===false && throw(ArgumentError("[outputs] normal_view = false, but this run computes its "*
        "spectra on the normal view, which is therefore written"))
    for (i,v) in enumerate(spherical_views)
        any(d->d["view"]==vnames[length(views)+i],datasets) || throw(ArgumentError("spherical view $(vnames[length(views)+i]) "*
            "has no dataset: a spherical view is seen through its datasets' detectors"))
    end
    MultiCameraConfig(names,vnames,views,datasets,z===nothing ? nothing : Float64.(z),base,used || requested===true,
        spherical_views,spherical)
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
function _read_camera_observations(config)
    [h5open(d["file"],"r") do f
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
end

"""The camera operator of a run's datasets, in dataset order. A spherical view's datasets are the run's own
(`spherical`, from `_prepare_spherical_views`): their detector images on the root, their shapes elsewhere."""
function _build_camera_operator(config,grid,observations=nothing;spherical=nothing)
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
        range=starts[li]+1:starts[li+1];wave=config.synthesis.wavelength_m[range]
        ob=observations===nothing ? nothing : observations[i]
        measured=ob===nothing ? Float64.(_required(raw,"wavelength_angstrom")).*1e-10 : ob.wavelength
        spatial=get(raw,"spatial",Dict());shape=ob===nothing ? nothing : size(ob.intensity)[3:4]
        geom=_camera_geometry(spatial;shape)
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
        response=get(raw,"spectral_response",Dict());typ=Symbol(get(response,"type","none"));transmission=nothing
        if haskey(response,"file")
            transmission=h5open(response["file"],"r") do f
                axis=vec(Float64.(read(f["wavelength_m"])));M=Float64.(read(f["transmission"]))
                get(response,"storage_order","python")=="python" && (M=permutedims(M))
                size(M,1)==length(measured) && size(M,2)==length(axis) || throw(DimensionMismatch("response file dimensions differ"))
                # Interpolate tabulated response onto the intrinsic (air wavelength) grid, zero beyond its support.
                out=zeros(length(measured),length(wave))
                for j in eachindex(wave)
                    first(axis)<=wave[j]<=last(axis) || continue
                    weights=spectral_response(axis,[wave[j]]);out[:,j].=M*vec(weights)
                end
                out
            end
        end
        R=spectral_response(wave,measured;type=typ,fwhm_m=Float64(get(response,"fwhm_angstrom",0.0))*1e-10,transmission,
            finesse=Float64(get(response,"finesse",0.0)),free_spectral_range_m=Float64(get(response,"free_spectral_range_angstrom",0.0))*1e-10)
        scale=output_intensity_scale(config.regions,config.outputs.intensity_units)[range]
        push!(ds,CameraDataset(String(raw["name"]),vi,collect(range).+(vi-1)*nλ,R,camera,kernel,k,measured,scale,halo;
            stokes=config.stokes))
    end
    CameraObservation(ds,(nλ*length(mc.views)+(spherical===nothing ? 0 : spherical.planes),length(config.stokes.components),nx,ny))
end
function _pack_camera_observations(model,observations,config)
    data=zeros(model.packed_shape);sigma=ones(model.packed_shape);weights=zeros(model.packed_shape)
    for (d,r,ob,raw) in zip(model.datasets,model.ranges,observations,config.multi_camera.datasets)
        size(ob.intensity)==_dataset_shape(d) || throw(DimensionMismatch("dataset $(d.name) shape differs"))
        valid=_dataset_valid(d)
        d isa CameraDataset && get(raw,"include_periodic_fill",false) && fill!(valid,true)   # spherical: in the rays' validity
        data[r].=vec(ob.intensity);sigma[r].=vec(ob.sigma)
        weights[r].=vec(ob.mask.*reshape(valid,1,1,size(valid)...).*sqrt(Float64(get(raw,"weight",1.0))))
    end
    ObservationCube(SpectralCube(data,collect(Float64,1:size(data,1)),config.stokes),sigma,weights)
end
"""The observation of the normal view alone (the observation file on the model grid, with its Gaussian PSF) when other
views are only computed: `inner` applied to the first `n` spectra of the stacked views."""
struct NormalViewObservation{O<:AbstractObservationModel,C} <: AbstractObservationModel
    inner::O
    n::Int
    cube::C          # rank-local normal-view spectra (inner's input)
    bar::Array{Float64,4}
end
function _distributed_observation!(output,intrinsic,model::NormalViewObservation,distributed,context)
    @views model.cube.data.=intrinsic.data[1:model.n,:,:,:]
    _distributed_observation!(output,model.cube,model.inner,distributed,context)
end
function observation_vjp!(intrinsic_bar,output_bar,model::NormalViewObservation,intrinsic,distributed,context)
    @views model.cube.data.=intrinsic.data[1:model.n,:,:,:]
    observation_vjp!(model.bar,output_bar,model.inner,model.cube,distributed,context)
    fill!(intrinsic_bar,0); @views intrinsic_bar[1:model.n,:,:,:].=model.bar
    intrinsic_bar
end

"""
Set up the views of a run (collective): with inclined views the synthesizer becomes a `MultiViewSynthesizer` over the
normal view and the `[[views]]`, its intrinsic spectra stacked view after view; with datasets the observation becomes
their `CameraObservation`, else the normal view's observation of the observation file. The views no dataset sees are
synthesized for the outputs only; the derivatives skip them.
"""
function _prepare_multi_camera(config,model,workspace,distributed,root_inputs,context)
    mc=config.multi_camera
    (has_inclined_views(mc) || has_datasets(mc)) || return model,workspace,root_inputs
    obs=config.mode===:inversion && has_datasets(mc) ? mpi_broadcast(isroot(context) ? root_inputs.observation : nothing,context) : nothing
    nλ=length(config.synthesis.wavelength_m);nx,ny=size(workspace.intrinsic.data)[3:4]
    spherical=has_spherical_views(mc) ? _prepare_spherical_views(config,model,distributed,context,obs,nλ*length(mc.views)) : nothing
    operator=has_datasets(mc) ? _build_camera_operator(config,distributed.global_grid,obs;spherical) : nothing
    synthesizer=model.synthesizer;nv=1;signature=""
    if has_inclined_views(mc)
        global_a=gather_atmosphere(distributed,context)
        zaxis=mpi_broadcast(isroot(context) ? (mc.ray_z_m===nothing ? (vertical_coordinate(global_a.grid)===:z_m ? native_depth(global_a.grid) : vec(sum(global_a.z;dims=(2,3))./(size(global_a.z,2)*size(global_a.z,3)))) : mc.ray_z_m) : nothing,context)
        VerticalAxis(:z_m,Float64.(zaxis))
        _log_line(context,"VIEWS $(join(mc.view_names,", ")); ray_mesh_levels=$(length(zaxis)) top_m=$(first(zaxis)) "*
            "bottom_m=$(last(zaxis)) endpoint_extension=constant")
        active=[operator===nothing ? (i==1 && config.mode===:inversion) : any(d->d.view_index==i,operator.datasets)
            for i in eachindex(mc.views)]
        signature=mpi_broadcast(isroot(context) ? _camera_data_signature(mc,obs) : nothing,context)
        synthesizer=MultiViewSynthesizer(model.synthesizer,distributed,context,mc.views,config.synthesis.wavelength_m,
            Float64.(zaxis),config.synthesis.dx_m,config.synthesis.dy_m,signature;active,stokes=config.stokes)
        nv=length(mc.views)
    end
    if spherical!==nothing
        synthesizer=_spherical_synthesizer(synthesizer,nλ*nv,spherical,model.populations,distributed,context)
    end
    if operator!==nothing && isroot(context)
        for d in operator.datasets
            d isa CameraDataset || continue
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
        NormalViewObservation(model.observation,nλ,SpectralCube(zeros(nλ,S,nx,ny),config.synthesis.wavelength_m,config.stokes),
            zeros(nλ,S,nx,ny)),workspace.output
    end
    work=HybridForwardWorkspace(workspace.populations,intrinsic,output,workspace.synthesis_cache)
    wrapped=HybridForwardModel(model.populations,model.redistribution,synthesizer,observation,model.equilibrium,model.capabilities;
        prepared_equilibrium=model.prepared_equilibrium[])
    inputs=isroot(context) && config.mode===:inversion && operator!==nothing ?
        InversionInputBundle(root_inputs.atmosphere,_pack_camera_observations(operator,obs,config)) : root_inputs
    wrapped,work,inputs
end

"""The spectra of every view (stacked) and each inclined view's atmosphere along its rays, on rank 0 (collective):
what the outputs write besides the normal view. `nothing` for a run on the normal view alone."""
function _gather_views(config,model,workspace,distributed,context)
    mc=config.multi_camera
    (has_inclined_views(mc) || has_datasets(mc)) || return nothing
    intrinsic=gather_spectrum(workspace.intrinsic,distributed,context)
    m=model.synthesizer;rays=nothing
    # the spherical views' mesh atmosphere of the last synthesis (the root's), for their per-sample outputs
    # (a native grid's forward builds none: it is built here when the per-sample outputs ask for it, collectively)
    mesh=m isa SphericalViewsSynthesizer ? (m.mesh===nothing && mc.spherical.samples ?
        _state_mesh!(m,distributed.local_atmosphere,workspace.populations) : m.mesh) : nothing
    m isa SphericalViewsSynthesizer && (m=m.inner)
    if m isa MultiViewSynthesizer
        c=_rays_at!(m,distributed.local_atmosphere,workspace.populations)
        rays=isroot(context) ? [(fields=Dict(k=>copy(v) for (k,v) in c.ray[r]),populations=Dict(k=>copy(v) for (k,v) in c.raypop[r]),
            zaxis=copy(m.zaxis)) for r in eachindex(c.ray)] : nothing
    end
    isroot(context) ? (intrinsic=intrinsic,rays=rays,observation=model.observation,mesh=mesh) : nothing
end

"""Each inclined view's spectra (`views/<name>` of the synthesis file) on the grid of its ray origins."""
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
        for (key,value) in _output_view_attributes(config,mc.views[vi],"rays");attributes(g)[key]=value;end
    end
    nothing
end

"""Each inclined view's atmosphere along its rays (`views/<name>` of the atmosphere file), on the ray height mesh."""
function _write_view_atmospheres(file,config,result)
    mc=config.multi_camera;has_inclined_views(mc) || return nothing
    group=create_group(file,"views")
    for (r,vi) in enumerate(2:length(mc.views))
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
function _camera_checkpoint_signature(model)
    io=IOBuffer();m=model.synthesizer
    # the operator's definition only: its work buffers change at every evaluation
    o=model.observation
    datasets=[d isa CameraDataset ? (d.name,d.view_index,d.wavelength_indices,d.response,d.camera.weights,d.camera.output_shape,
        d.kernel,d.integration,d.measured_m,d.scale,d.halo) : _dataset_signature(d) for d in o.datasets]
    m isa SphericalViewsSynthesizer && (m=m.inner)
    views=m isa MultiViewSynthesizer ? (m.views,m.zaxis,m.wavelength,m.data_signature) : ([ViewGeometry()],nothing,nothing,"")
    serialize(io,(version=2,views=views[1],z=views[2],wavelength=views[3],
        observation=(datasets,o.ranges,o.packed_shape,o.input_shape),data=views[4]))
    bytes2hex(sha256(take!(io)))
end

function _camera_data_signature(config,observations)
    io=IOBuffer();serialize(io,(config=config,observations=observations));bytes2hex(sha256(take!(io)))
end
