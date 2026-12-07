# This optional route leaves the legacy one-view executable and its arithmetic intact.
# Geometry is fixed per run; per-column heights, interpolation weights and their
# analytic derivatives are recomputed at every atmospheric state.
struct RaySamplingPlan
    shape::NTuple{3,Int}
    source_shape::NTuple{3,Int}
    heights::Array{Float64,3}
    zaxis::Vector{Float64}
    shear::ShearPlan
end
function RaySamplingPlan(a::Atmosphere3D,zaxis::AbstractVector,view::ViewGeometry,dx::Real,dy::Real)
    z=a.z;z===nothing && throw(ArgumentError("camera views require equilibrium heights"))
    all(<(0),diff(z;dims=1)) || throw(ArgumentError("ray heights must decrease in every column"))
    nz,nx,ny=size(z)
    RaySamplingPlan((length(zaxis),nx,ny),size(z),z,Float64.(zaxis),ShearPlan(zaxis,dx,dy,slant(view),1))
end
@inline function _ray_bracket(plan,k,x,y)
    column=@view(plan.heights[:,x,y]);target=plan.zaxis[k];nz=length(column)
    # Explicit constant endpoint extension, with zero height derivative there.
    target>=column[1] && return (1,1,0.0)
    target<=column[end] && return (nz,nz,0.0)
    lo=clamp(searchsortedlast(column,target;rev=true),1,nz-1);hi=lo+1
    lo,hi,(target-column[lo])/(column[hi]-column[lo])
end
@inline function _ray_neighbors(plan,k,i,j)
    nx,ny=plan.shape[2:3];sh=plan.shear;wx=sh.wx[k];wy=sh.wy[k]
    ia=mod1(i+sh.i0[k],nx);ib=mod1(ia+1,nx);ja=mod1(j+sh.j0[k],ny);jb=mod1(ja+1,ny)
    ((ia,ja,(1-wx)*(1-wy)),(ib,ja,wx*(1-wy)),(ia,jb,(1-wx)*wy),(ib,jb,wx*wy))
end
function _ray_field(plan,value;logarithmic=false)
    value===nothing && return nothing
    logarithmic && minimum(value)<=0 && throw(ArgumentError("positive ray-interpolated field contains zero or negative values"))
    x=logarithmic ? log.(value) : value;out=zeros(eltype(value),plan.shape)
    Threads.@threads for j in axes(out,3)
        for i in axes(out,2),k in axes(out,1)
            val=zero(eltype(value))
            for (xx,yy,w) in _ray_neighbors(plan,k,i,j)
                w==0 && continue
                lo,hi,t=_ray_bracket(plan,k,xx,yy);val+=w*((1-t)*x[lo,xx,yy]+t*x[hi,xx,yy])
            end
            out[k,i,j]=logarithmic ? exp(val) : val
        end
    end
    out
end
function _ray_field_jvp(plan,value,dvalue,dz;logarithmic=false)
    x=logarithmic ? log.(value) : value;xd=logarithmic ? dvalue./value : dvalue
    out=zeros(eltype(value),plan.shape);primal=logarithmic ? _ray_field(plan,value;logarithmic=true) : nothing
    Threads.@threads for j in axes(out,3)
        for i in axes(out,2),k in axes(out,1)
            val=zero(eltype(value))
            for (xx,yy,w) in _ray_neighbors(plan,k,i,j)
                w==0 && continue
                lo,hi,t=_ray_bracket(plan,k,xx,yy)
                slope=lo==hi ? 0.0 : (x[hi,xx,yy]-x[lo,xx,yy])/(plan.heights[hi,xx,yy]-plan.heights[lo,xx,yy])
                val+=w*((1-t)*xd[lo,xx,yy]+t*xd[hi,xx,yy]-slope*((1-t)*dz[lo,xx,yy]+t*dz[hi,xx,yy]))
            end
            out[k,i,j]=logarithmic ? val*primal[k,i,j] : val
        end
    end
    out
end
function _ray_field_vjp(plan,value,seed;logarithmic=false)
    x=logarithmic ? log.(value) : value
    g=logarithmic ? seed.*_ray_field(plan,value;logarithmic=true) : seed
    xb=zeros(eltype(value),plan.source_shape);zb=zero(xb);nx,ny=plan.shape[2:3];sh=plan.shear
    # Iterate source columns, reversing the periodic shear. Each thread owns
    # complete source columns, so scatter has no races and no private full cubes.
    Threads.@threads for y in 1:ny
        for xcol in 1:nx,k in axes(g,1)
            wx=sh.wx[k];wy=sh.wy[k];s=zero(eltype(value))
            for (di,dj,w) in ((0,0,(1-wx)*(1-wy)),(1,0,wx*(1-wy)),(0,1,(1-wx)*wy),(1,1,wx*wy))
                i=mod1(xcol-sh.i0[k]-di,nx);j=mod1(y-sh.j0[k]-dj,ny);s+=w*g[k,i,j]
            end
            lo,hi,t=_ray_bracket(plan,k,xcol,y)
            xb[lo,xcol,y]+=(1-t)*s;xb[hi,xcol,y]+=t*s
            if lo!=hi
                slope=(x[hi,xcol,y]-x[lo,xcol,y])/(plan.heights[hi,xcol,y]-plan.heights[lo,xcol,y])
                zb[lo,xcol,y]-=(1-t)*s*slope;zb[hi,xcol,y]-=t*s*slope
            end
        end
    end
    (logarithmic ? xb./value : xb),zb
end
const _RAY_FIELDS=(:temperature,:vx,:vy,:vz,:vturb,:pgas,:rho,:ne)
_ray_log(name)=name in (:temperature,:pgas,:rho,:ne)
_ray_source(a,name)=name in (:Bx,:By,:Bz) ? getfield(a.magnetic_field,name) : getfield(a,name)
_ray_names(a)=a.magnetic_field===nothing ? (_RAY_FIELDS...,:z) : (_RAY_FIELDS...,:z,:Bx,:By,:Bz)
function _ray_atmosphere(a,plan,zaxis,view)
    g=Grid3D(VerticalAxis(:z_m,Float64.(zaxis)),a.grid.x,a.grid.y,footprint_view(view))
    sample(n)=_ray_field(plan,getfield(a,n);logarithmic=_ray_log(n))
    B=a.magnetic_field===nothing ? nothing : MagneticField3D((_ray_field(plan,getfield(a.magnetic_field,n)) for n in (:Bx,:By,:Bz))...)
    Atmosphere3D(g,sample(:temperature),sample(:vx),sample(:vy),sample(:vz),sample(:vturb);
        pgas=sample(:pgas),rho=sample(:rho),ne=sample(:ne),z=repeat(reshape(zaxis,:,1,1),1,plan.shape[2],plan.shape[3]),
        magnetic_field=B,h_neutral=_ray_field(plan,a.h_neutral),h_proton=_ray_field(plan,a.h_proton))
end
function _ray_populations(plan,p)
    mapone(value)=cat((_ray_field(plan,@view(value[:,:,:,l])) for l in axes(value,4))...;dims=4)
    p isa AbstractDict ? Dict(k=>mapone(v) for (k,v) in p) : mapone(p)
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
end
MultiViewSynthesizer(args::Vararg{Any,8})=MultiViewSynthesizer(args...,"")
supports_analytic_derivatives(m::MultiViewSynthesizer)=supports_analytic_derivatives(m.base)
function _rebind_synthesizer(model::MixedIntensitySynthesizer,old,new)
    rebind(p)=p===nothing ? nothing : old isa AbstractDict ? new[only(k for k in keys(old) if old[k]===p)] : (p===old ? new : throw(ArgumentError("unknown synthesis population reference")))
    MixedIntensitySynthesizer([OpacityContributor(_rebind_opacity(c.model,rebind),rebind(c.populations)) for c in model.contributors],model.solver)
end
_rebind_opacity(model,rebind)=model
function _rebind_opacity(m::MuspelLineOpacityModel,rebind)
    MuspelLineOpacityModel(m.line,m.continuum,m.voigt,rebind(m.hydrogen_populations),m.lower_level,m.upper_level,
        m.include_continuum,m.neutral_hydrogen,m.center_nm,m.total_per_rho,m.no_inversion)
end
_rebind_synthesizer(model::MockIntensitySynthesizer,old,new)=model
_rebind_synthesizer(setups::AbstractVector{<:RegionSynthesisSetup},old,new)=
    [RegionSynthesisSetup(s.wavelength_air_m,s.wavelength_vacuum_m,_rebind_synthesizer(s.synthesizer,old,new)) for s in setups]

function _ray_inputs(m,p,view)
    ctx=m.context;d=m.distributed;a=gather_atmosphere(d,ctx)
    pops=_gather_population_dict(_population_dict(p),d,ctx;tag=1600)
    plan=isroot(ctx) ? RaySamplingPlan(a,m.zaxis,view,m.dx,m.dy) : nothing
    ra=isroot(ctx) ? _ray_atmosphere(a,plan,m.zaxis,view) : nothing
    rd=distribute_atmosphere(Float64,ra,ctx)
    rp=isroot(ctx) ? Dict(k=>_ray_populations(plan,v) for (k,v) in pops) : nothing
    localp=Dict(k=>zeros(Float64,length(m.zaxis),size(rd.local_atmosphere.temperature,2),size(rd.local_atmosphere.temperature,3),size(v,4)) for (k,v) in _population_dict(p))
    _scatter_population_dict!(localp,rp,rd,ctx;tag=1620)
    lp=p isa AbstractDict ? localp : localp[:_single]
    (source=a,source_pop=pops,plan=plan,distributed=rd,populations=lp,root_ray=ra)
end
function synthesize!(cube::SpectralCube,m::MultiViewSynthesizer,redistribution,a,p,cache=nothing)
    n=length(m.wavelength)
    for (i,v) in enumerate(m.views)
        ray=_ray_inputs(m,p,v);model=_rebind_synthesizer(m.base,p,ray.populations)
        dest=SpectralCube(zeros(eltype(cube.data),n,1,size(cube.data,3),size(cube.data,4)),m.wavelength,cube.stokes)
        synthesize!(dest,model,redistribution,ray.distributed.local_atmosphere,ray.populations,
            ThreadedSynthesisCache(eltype(cube.data),length(m.zaxis),n))
        cube.data[(i-1)*n+1:i*n,:,:,:].=dest.data
    end
    cube
end

function _gather_ray_bar(d,bar,ctx;tag=1700)
    shape=size(d.local_atmosphere.temperature);globalshape=(shape[1],length(d.global_grid.x),length(d.global_grid.y))
    result=Dict{Symbol,Any}()
    for (i,n) in enumerate(_ray_names(bar))
        result[n]=gather_field(_field(_ray_source(bar,n),d.tile,globalshape),ctx;tag=tag+i)
    end
    result
end
function _scatter_ray_bar!(out,fields,d,ctx;tag=1750)
    shape=(nlevels(d.global_grid),length(d.global_grid.x),length(d.global_grid.y))
    for (i,n) in enumerate(_ray_names(out))
        value=distribute_field(Float64,isroot(ctx) ? fields[n] : nothing,shape,ctx;tag=tag+i).values
        _ray_source(out,n).+=value
    end
    out
end
function synthesis_jvp!(output,m::MultiViewSynthesizer,a,p,d,pd,wavelength)
    ctx=m.context;n=length(m.wavelength)
    globald=_gather_ray_bar(m.distributed,d,ctx)
    globalpd=_gather_population_dict(_population_dict(pd),m.distributed,ctx;tag=1800)
    for (i,v) in enumerate(m.views)
        ray=_ray_inputs(m,p,v);rd=ray.distributed;rootd=isroot(ctx) ? Dict{Symbol,Any}() : nothing
        if isroot(ctx)
            for name in filter(!=(:z),_ray_names(ray.source))
                rootd[name]=_ray_field_jvp(ray.plan,_ray_source(ray.source,name),globald[name],globald[:z];logarithmic=_ray_log(name))
            end
            rootd[:z]=zeros(ray.plan.shape) # the ray height mesh is fixed, not differentiated
        end
        tangent=AtmosphereCotangent(rd.local_atmosphere);_scatter_ray_bar!(tangent,rootd,rd,ctx)
        rootpd=isroot(ctx) ? Dict(k=>cat((_ray_field_jvp(ray.plan,@view(ray.source_pop[k][:,:,:,l]),@view(globalpd[k][:,:,:,l]),globald[:z]) for l in axes(value,4))...;dims=4) for (k,value) in globalpd) : nothing
        localpd=_population_bar(ray.populations);_scatter_population_dict!(_population_dict(localpd),rootpd,rd,ctx;tag=1820)
        model=_rebind_synthesizer(m.base,p,ray.populations)
        synthesis_jvp!(@view(output[(i-1)*n+1:i*n,:,:,:]),model,rd.local_atmosphere,ray.populations,tangent,localpd,m.wavelength)
    end
    output
end
function synthesis_vjp!(bar::AtmosphereCotangent,m::MultiViewSynthesizer,redistribution,a,p,intrinsic,seed,cache=nothing)
    ctx=m.context;n=length(m.wavelength);pb=_population_bar(p)
    for (i,v) in enumerate(m.views)
        ray=_ray_inputs(m,p,v);rd=ray.distributed;rb=AtmosphereCotangent(rd.local_atmosphere)
        model=_rebind_synthesizer(m.base,p,ray.populations)
        cube=SpectralCube(copy(intrinsic.data[(i-1)*n+1:i*n,:,:,:]),m.wavelength,intrinsic.stokes)
        rpb=synthesis_vjp!(rb,model,redistribution,rd.local_atmosphere,ray.populations,cube,@view(seed[(i-1)*n+1:i*n,:,:,:]))
        globalbar=_gather_ray_bar(rd,rb,ctx);globalpb=_gather_population_dict(_population_dict(rpb),rd,ctx;tag=1840)
        sourcebar=isroot(ctx) ? Dict(n=>zeros(size(ray.source.temperature)) for n in _ray_names(ray.source)) : nothing
        sourcepb=isroot(ctx) ? Dict(k=>zeros(size(value)) for (k,value) in ray.source_pop) : nothing
        if isroot(ctx)
            for name in filter(!=(:z),_ray_names(ray.source))
                xb,zb=_ray_field_vjp(ray.plan,_ray_source(ray.source,name),globalbar[name];logarithmic=_ray_log(name))
                sourcebar[name].+=xb;sourcebar[:z].+=zb
            end
            for (k,value) in globalpb,l in axes(value,4)
                xb,zb=_ray_field_vjp(ray.plan,@view(ray.source_pop[k][:,:,:,l]),@view(value[:,:,:,l]))
                sourcepb[k][:,:,:,l].+=xb;sourcebar[:z].+=zb
            end
        end
        _scatter_ray_bar!(bar,sourcebar,m.distributed,ctx)
        localpb=_population_bar(p);_scatter_population_dict!(_population_dict(localpb),sourcepb,m.distributed,ctx;tag=1860)
        for (k,value) in _population_dict(localpb);_population_dict(pb)[k].+=value;end
    end
    pb # one combined population VJP is called by the existing outer pullback
end

function _distributed_observation!(output,intrinsic,model::CameraObservation,distributed,context)
    full=gather_spectrum(intrinsic,distributed,context)
    result=isroot(context) ? _camera_forward(model,full.data) : nothing
    output.data.=distribute_field(eltype(output.data),result,model.packed_shape,context;tag=1901).values
    output
end
function observation_vjp!(intrinsic_bar,output_bar,model::CameraObservation,intrinsic,distributed,context)
    seed=gather_field(_field(output_bar,distributed.tile,model.packed_shape),context;tag=1902)
    full=isroot(context) ? _camera_transpose(model,seed) : nothing
    intrinsic_bar.=distribute_field(eltype(intrinsic_bar),full,model.input_shape,context;tag=1903).values
    intrinsic_bar
end

function _multi_camera_config!(cfg,base)
    modern=any(haskey(cfg,k) for k in ("lines","views","datasets"))
    camera=get(get(cfg,"outputs",Dict()),"camera",nothing)
    !modern && camera===nothing && return nothing
    if modern
        all(haskey(cfg,k) for k in ("lines","views","datasets")) || throw(ArgumentError("provide [[lines]], [[views]] and [[datasets]] together"))
        any(haskey(cfg,k) for k in ("regions","view")) && throw(ArgumentError("do not combine named lines/views with legacy regions/view"))
        isempty(cfg["lines"]) && throw(ArgumentError("at least one named line is required"))
        names=String[String(_required(l,"name")) for l in cfg["lines"]]
        vnames=String[String(_required(v,"name")) for v in cfg["views"]]
        isempty(cfg["datasets"]) && throw(ArgumentError("at least one named dataset is required"))
        isempty(vnames) && throw(ArgumentError("at least one named view is required"))
        length(unique(names))==length(names) && length(unique(vnames))==length(vnames) || throw(ArgumentError("line and view names must be unique"))
        views=ViewGeometry[_view(merge(Dict("geometry"=>"inclined"),Dict(k=>value for (k,value) in v if k!="name"))) for v in cfg["views"]]
        cfg["regions"]=[merge(Dict("psf_type"=>"none"),l) for l in cfg["lines"]]
        cfg["view"]=Dict("mu"=>1.0) # atmosphere/EOS/populations are always vertical Cartesian columns
        datasets=Dict{String,Any}[Dict(d) for d in cfg["datasets"]]
        dnames=[String(_required(d,"name")) for d in datasets]
        length(unique(dnames))==length(dnames) || throw(ArgumentError("dataset names must be unique"))
        all(n->!isempty(n) && !occursin('/',n),[names;vnames;dnames]) || throw(ArgumentError("names must be nonempty HDF5 group names without '/'"))
        for d in datasets
            d["view"] in vnames || throw(ArgumentError("unknown view $(d["view"])"))
            ls=get(d,"lines",[get(d,"line","")]);length(ls)==1 && only(ls) in names || throw(ArgumentError("each dataset names one line; use separate datasets for different spectral windows"))
            d["lines"]=ls
            get(d,"stokes",["I"])==["I"] || throw(ArgumentError("camera route supports Stokes I only"))
            w=Float64(get(d,"weight",1.0));isfinite(w) && w>=0 || throw(ArgumentError("dataset weight must be finite and nonnegative"))
            for section in (d,get(d,"spatial",Dict()),get(d,"spectral_response",Dict()))
                for key in ("file","psf_file")
                    haskey(section,key) && (section[key]=isabspath(section[key]) ? section[key] : normpath(joinpath(base,section[key])))
                end
            end
        end
        z=get(get(cfg,"camera_rays",Dict()),"z_m",nothing)
        z===nothing || VerticalAxis(:z_m,Float64.(z))
        return MultiCameraConfig(names,vnames,views,datasets,camera,z===nothing ? nothing : Float64.(z),base)
    end
    MultiCameraConfig(String[],String[],ViewGeometry[],Dict{String,Any}[],camera,nothing,base)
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
        size(intensity)==size(sigma) && size(intensity,2)==1 || throw(DimensionMismatch("camera dataset intensity/sigma shapes differ or Stokes is not I"))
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

function _build_camera_operator(config,grid,observations=nothing)
    mc=config.multi_camera;nλ=length(config.synthesis.wavelength_m);nx=length(grid.x);ny=length(grid.y)
    starts=cumsum(vcat(0,[r.count for r in config.regions]));ds=CameraDataset[]
    for (i,raw) in enumerate(mc.datasets)
        line=only(raw["lines"]);li=only(findall(==(line),mc.line_names));vi=only(findall(==(raw["view"]),mc.view_names))
        range=starts[li]+1:starts[li+1];wave=config.synthesis.wavelength_m[range]
        ob=observations===nothing ? nothing : observations[i]
        measured=ob===nothing ? Float64.(_required(raw,"wavelength_angstrom")).*1e-10 : ob.wavelength
        spatial=get(raw,"spatial",Dict());shape=ob===nothing ? nothing : size(ob.intensity)[3:4]
        geom=_camera_geometry(spatial;shape)
        geom.pixel_m+1e-9>=max(config.synthesis.dx_m,config.synthesis.dy_m) || throw(ArgumentError("dataset $(raw["name"]) pixels are finer than the atmospheric grid; supply a finer atmosphere"))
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
        push!(ds,CameraDataset(String(raw["name"]),vi,collect(range).+(vi-1)*nλ,R,camera,kernel,k,measured,scale,halo))
    end
    CameraObservation(ds,(nλ*length(mc.views),1,nx,ny))
end
function _pack_camera_observations(model,observations,config)
    data=zeros(model.packed_shape);sigma=ones(model.packed_shape);weights=zeros(model.packed_shape)
    for (d,r,ob,raw) in zip(model.datasets,model.ranges,observations,config.multi_camera.datasets)
        size(ob.intensity)==_dataset_shape(d) || throw(DimensionMismatch("dataset $(d.name) shape differs"))
        valid=_detector_coverage(d).>=1-1e-8
        get(raw,"include_periodic_fill",false) && fill!(valid,true)
        data[r].=vec(ob.intensity);sigma[r].=vec(ob.sigma)
        weights[r].=vec(ob.mask.*reshape(valid,1,1,size(valid)...).*sqrt(Float64(get(raw,"weight",1.0))))
    end
    ObservationCube(SpectralCube(data,collect(Float64,1:size(data,1)),StokesSet(:I)),sigma,weights)
end
function _prepare_multi_camera(config,model,workspace,distributed,root_inputs,context)
    mc=config.multi_camera
    (mc===nothing || isempty(mc.datasets)) && return model,workspace,root_inputs
    workspace.footprint===nothing || throw(ArgumentError("multi-camera atmosphere must be Cartesian, with a vertical base view"))
    global_a=gather_atmosphere(distributed,context)
    zaxis=mpi_broadcast(isroot(context) ? (mc.ray_z_m===nothing ? (vertical_coordinate(global_a.grid)===:z_m ? native_depth(global_a.grid) : vec(sum(global_a.z;dims=(2,3))./(size(global_a.z,2)*size(global_a.z,3)))) : mc.ray_z_m) : nothing,context)
    VerticalAxis(:z_m,Float64.(zaxis))
    obs=config.mode===:inversion ? mpi_broadcast(isroot(context) ? root_inputs.observation : nothing,context) : nothing
    operator=_build_camera_operator(config,distributed.global_grid,obs)
    if isroot(context)
        for d in operator.datasets
            _log_line(context,"CAMERA dataset=$(d.name) view=$(mc.view_names[d.view_index]) shape=$(_dataset_shape(d)) masked_partial_pixels=$(count(<(1-1e-8),d.camera.coverage))")
        end
        _log_line(context,"CAMERA ray_mesh_levels=$(length(zaxis)) top_m=$(first(zaxis)) bottom_m=$(last(zaxis)) endpoint_extension=constant")
    end
    signature=mpi_broadcast(isroot(context) ? _camera_data_signature(mc,obs) : nothing,context)
    synthesizer=MultiViewSynthesizer(model.synthesizer,distributed,context,mc.views,config.synthesis.wavelength_m,Float64.(zaxis),config.synthesis.dx_m,config.synthesis.dy_m,signature)
    nλ=length(config.synthesis.wavelength_m);nv=length(mc.views);nx,ny=size(workspace.intrinsic.data)[3:4]
    intrinsic=SpectralCube(zeros(nλ*nv,1,nx,ny),repeat(config.synthesis.wavelength_m,nv),config.stokes)
    output=SpectralCube(zeros(operator.packed_shape[1],1,nx,ny),collect(Float64,1:operator.packed_shape[1]),config.stokes)
    work=HybridForwardWorkspace(workspace.populations,intrinsic,output,workspace.synthesis_cache)
    wrapped=HybridForwardModel(model.populations,model.redistribution,synthesizer,operator,model.equilibrium,model.capabilities;
        prepared_equilibrium=model.prepared_equilibrium[])
    inputs=isroot(context) && config.mode===:inversion ? InversionInputBundle(root_inputs.atmosphere,_pack_camera_observations(operator,obs,config)) : root_inputs
    wrapped,work,inputs
end

function _write_camera_datasets(file,config,result)
    observations=config.mode===:inversion ? _read_camera_observations(config) : nothing
    model=_build_camera_operator(config,result.atmosphere.grid,observations)
    group=create_group(file,"datasets");active=0;metrics=NamedTuple[]
    for (i,(d,r)) in enumerate(zip(model.datasets,model.ranges))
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
function _write_forward_camera(file,config,result)
    mc=config.multi_camera
    (mc===nothing || mc.camera_output===nothing) && return nothing
    isempty(mc.datasets) || return nothing # datasets already contain camera images for each configured view
    geom=_camera_geometry(mc.camera_output);grid=result.atmosphere.grid
    map=CameraMap(grid.x,grid.y,config.synthesis.dx_m,config.synthesis.dy_m,grid.view,geom)
    camera=camera_apply(map,result.synthesis.data)
    scale=output_intensity_scale(config.regions,config.outputs.intensity_units)
    file["intensity_sky"]=_with_time_slyx(camera.*scale)
    file["sky_x_m"]=map.x_m;file["sky_y_m"]=map.y_m;file["sky_coverage"]=permutedims(map.coverage)
    attributes(file["intensity_sky"])["pixel_m"]=geom.pixel_m
    attributes(file["intensity_sky"])["roll_deg"]=geom.roll_deg
    attributes(file["intensity_sky"])["footprint_to_sky"]=map.transform
    nothing
end

function _camera_checkpoint_signature(model)
    io=IOBuffer();m=model.synthesizer
    serialize(io,(version=1,views=m.views,z=m.zaxis,wavelength=m.wavelength,observation=model.observation,data=m.data_signature))
    bytes2hex(sha256(take!(io)))
end

function _camera_data_signature(config,observations)
    io=IOBuffer();serialize(io,(config=config,observations=observations));bytes2hex(sha256(take!(io)))
end
