# `[[observations]]` in forced Cartesian geometry (`geometry = "cartesian"`, docs/views.md): every observation is a flat view
# (one μ and azimuth, parallel rays) and its dataset, seen through the forward camera map, however its detector is turned.
# The box's tangent point is the reference observation's field centre on the photosphere, at the centre of the atmosphere's
# grid. The box axis nearest to the limbward direction of the reference image runs along it, so that the columns, one per
# reference pixel, are its footprints: a pixel apart across the tilt, a pixel/μ along it.

const _VIEW_TABLE_KEYS=("mu","azimuth_deg","pixel_m","roll_deg","offset_m","flip")

"""One observation on the flat box: its μ and azimuth, the camera's roll and flip (Camera.jl), the pixel [m] at the Sun and
the distance to it [m], the pixel that sees the box centre (`nothing`: the detector bounds the box's image), the pointing
offset [m], and the flat geometry's largest error over its field [pixels] (`nothing` when no pointing gives it)."""
struct FlatObservation
    view::ViewGeometry
    roll_deg::Float64
    flip::Symbol
    pixel_m::Float64
    range_m::Float64
    center_pixel::Union{Nothing,NTuple{2,Float64}}
    offset_m::NTuple{2,Float64}
    drift_pixels::Union{Nothing,Float64}
end

"""The view of `mu` and `azimuth_deg`; the normal view for μ = 1."""
_flat_view(mu,azimuth_deg)=1-mu<=1e-9 ? ViewGeometry() : ViewGeometry(mu,mod(azimuth_deg,360.0),:inclined)
"""The camera roll that puts the image's +x axis along the image of the box's x axis (`observer_axes`' e1)."""
_box_aligned_roll(v::ViewGeometry)=is_vertical(v) ? 0.0 : atand(sind(v.azimuth_deg),v.mu*cosd(v.azimuth_deg))

"""A `view = {mu, azimuth_deg, pixel_m}` entry: the image axes are those of the box as seen from the view, turned by
`roll_deg` counterclockwise; `offset_m` moves the detector on the sky, `flip` mirrors it."""
function _flat_from_view(raw,shape)
    v=_check_keys(raw["view"],_VIEW_TABLE_KEYS,"observation $(raw["name"]), view");mu=Float64(get(v,"mu",1.0))
    0<mu<=1 || throw(ArgumentError("observation $(raw["name"]): mu must be in (0, 1]"))
    view=_flat_view(mu,Float64(get(v,"azimuth_deg",0.0)));p=Float64(_required(v,"pixel_m"))
    isfinite(p) && p>0 || throw(ArgumentError("observation $(raw["name"]): pixel_m must be positive"))
    # a detector without nx, ny bounds the whole box wherever it points: an offset would do nothing
    shape===nothing && any(!iszero,get(v,"offset_m",[0.0,0.0])) && throw(ArgumentError("observation $(raw["name"]): "*
        "view.offset_m moves a detector of nx × ny pixels; without nx and ny it bounds the whole box"))
    FlatObservation(view,_box_aligned_roll(view)-Float64(get(v,"roll_deg",0.0)),Symbol(get(v,"flip","none")),p,
        ASTRONOMICAL_UNIT_M-SOLAR_RADIUS_M,shape===nothing ? nothing : (shape.+1)./2,Tuple(Float64.(get(v,"offset_m",[0.0,0.0]))),nothing)
end

"""
The observations of image WCS `wcs` (of their crops), detector shapes and observers on one flat box, the tangent plane at
the field centre of observation `reference`. Returns the `FlatObservation`s.
"""
function _flat_from_pointing(names,wcs,shapes,observers,reference)
    w,o=wcs[reference],observers[reference];tx,ty=pixel_to_world(w,((shapes[reference].+1)./2)...)
    p0=hpc_to_hgs_surface(o,tx,ty);p0===nothing && throw(ArgumentError("observation $(names[reference]): its field centre is off the disc"))
    up=_unit(p0)
    image_x(w)=atan(w.cd[3],w.cd[1])                                # of the image's +x axis, from +Tx toward +Ty
    angle(v,r,w)=atan(_dot(v,r.e2),_dot(v,r.e1))-image_x(w)          # of a direction on the image
    tangential(v)=_unit(_sub(v,_scale(_dot(v,up),up)))
    # the box axes: x̂ along an image axis of the reference (as near as the tilt allows)
    r=SolarRay(o,tx,ty);x̂,ŷ=if 1-_dot(r.n,up)<=1e-9
        s,c=sincos(image_x(w));x=tangential(_add(_scale(c,r.e1),_scale(s,r.e2)));(x,_cross(up,x))
    else
        h=tangential(r.n);t=_cross(up,h);φ=_main_view_alignment(rad2deg(angle(up,r,w)),0.0).azimuth_deg
        (_sub(_scale(cosd(φ),h),_scale(sind(φ),t)),_add(_scale(sind(φ),h),_scale(cosd(φ),t)))
    end
    map(eachindex(names)) do i
        o=observers[i];w=wcs[i];tx,ty,d=hgs_to_hpc(o,p0);r=SolarRay(o,tx,ty);mu=_dot(r.n,up)
        mu>0 || throw(ArgumentError("observation $(names[i]): the field of $(names[reference]) is behind its limb"))
        view=_flat_view(min(mu,1.0),rad2deg(atan(_dot(r.n,ŷ),_dot(r.n,x̂))))
        # the sky axis of the camera map before its roll: the image of the tilt, toward disc centre (x̂ at μ = 1)
        roll=rad2deg(angle(is_vertical(view) ? x̂ : _scale(-1.0,up),r,w))
        a,b=hypot(w.cd[1],w.cd[3]),hypot(w.cd[2],w.cd[4]);det=w.cd[1]*w.cd[4]-w.cd[2]*w.cd[3]
        abs(a-b)<=1e-3a && abs(w.cd[1]*w.cd[2]+w.cd[3]*w.cd[4])<=1e-3a*b || throw(ArgumentError("observation $(names[i]): its pixels are not square"))
        pixel=sqrt(abs(det))*d;flip=det<0 ? :y : :none;q=world_to_pixel(w,tx,ty)
        A=_camera_matrix(view,CameraGeometry(;pixel_m=pixel,roll_deg=roll,flip));nx,ny=shapes[i];drift=0.0
        for (u,v) in ((1,1),(nx,1),(1,ny),(nx,ny))
            s=hpc_to_hgs_surface(o,pixel_to_world(w,u,v)...);s===nothing && (drift=Inf;continue)
            δ=_sub(s,p0);f=A*[_dot(δ,x̂),_dot(δ,ŷ)]./pixel;drift=max(drift,hypot(q[1]+f[1]-u,q[2]+f[2]-v))
        end
        FlatObservation(view,roll,flip,pixel,d,q,(0.0,0.0),drift)
    end
end

"""An angular PSF of `_entry_psf` in metres at the distance of observation `f` (the Cartesian datasets' keys)."""
function _flat_psf(psf,f::FlatObservation)
    out=Dict{String,Any}()
    for (k,v) in psf
        if endswith(k,"_arcsec"); out[replace(k,"_arcsec"=>"_m")]=Float64(v)*ARCSEC*f.range_m else out[k]=v end
    end
    psf["psf"]=="airy" && (out["observer_distance_m"]=f.range_m)
    out
end

"""
The columns that hold the detectors of flat observations, their PSF halos included, with the box centred on them:
(nx, ny, dx, dy). The spacing is the footprint of the reference's pixels unless given; an aligned reference keeps its
pixels on the columns.
"""
function _plan_flat_grid(flats,shapes,halos,reference;dx=nothing,dy=nothing)
    r=flats[reference];dx,dy=_flat_spacing(r;dx,dy)
    half=[0.0,0.0]
    for (f,shape,halo) in zip(flats,shapes,halos)
        B=inv(_camera_matrix(f.view,CameraGeometry(;pixel_m=f.pixel_m,roll_deg=f.roll_deg,flip=f.flip)));q=f.center_pixel
        for u in (0.5-halo[1],shape[1]+0.5+halo[1]),v in (0.5-halo[2],shape[2]+0.5+halo[2])
            half=max.(half,abs.(B*[(u-q[1])*f.pixel_m+f.offset_m[1],(v-q[2])*f.pixel_m+f.offset_m[2]]))
        end
    end
    # the parity of the reference detector along each box axis, so that its footprints lie on the columns
    A=abs.(_camera_matrix(r.view,CameraGeometry(;pixel_m=r.pixel_m,roll_deg=r.roll_deg,flip=r.flip)));swapped=A[1,1]<A[2,1]
    count(h,d,n)=(m=ceil(Int,2h/d-1e-6);m+isodd(m-n))
    s=shapes[reference];(nx=count(half[1],dx,s[swapped ? 2 : 1]),ny=count(half[2],dy,s[swapped ? 1 : 2]),dx_m=dx,dy_m=dy)
end

"""The column spacing (dx, dy) of the reference observation `r`: its pixels' footprints, a pixel across the tilt and a
pixel/μ along it, unless given."""
function _flat_spacing(r::FlatObservation;dx=nothing,dy=nothing)
    along=is_vertical(r.view) ? :none : abs(cosd(r.view.azimuth_deg))>=abs(sind(r.view.azimuth_deg)) ? :x : :y
    fx,fy=footprint_spacing(ObservationGeometry(r.pixel_m,r.view.mu,along,0.0,:linear,NaN))
    something(dx,fx),something(dy,fy)
end

"""The grid of a Cartesian run with `[[observations]]`, from its expanded datasets (`_plan_flat_grid`)."""
function _planned_flat_grid(cfg)
    datasets=cfg["datasets"];views=Dict{String,ViewGeometry}(NORMAL_VIEW=>ViewGeometry())
    for v in cfg["views"]; views[v["name"]]=ViewGeometry(v["mu"],v["azimuth_deg"],:inclined); end
    all(d->haskey(d["spatial"],"center_pixel"),datasets) || throw(ArgumentError("the grid of the atmosphere cannot be planned "*
        "from observations without nx and ny"))
    s(d)=d["spatial"];flats=[FlatObservation(views[d["view"]],s(d)["roll_deg"],Symbol(s(d)["flip"]),s(d)["pixel_m"],0.0,
        Tuple(Float64.(s(d)["center_pixel"])),Tuple(Float64.(s(d)["offset_m"])),nothing) for d in datasets]
    halos=[(k=s(d)["integration_subpixels"];(size(camera_psf(s(d),s(d)["pixel_m"]/k)).-1)./2k) for d in datasets]
    grid=get(cfg,"grid",Dict{String,Any}());main=get(cfg["observation"],"view","")
    # the reference observation's detector (two observations may share its view), else one on the main view
    reference=something(findfirst(d->get(d,"frame_reference",false)===true,datasets),findfirst(d->d["view"]==main,datasets),1)
    _plan_flat_grid(flats,[(s(d)["nx"],s(d)["ny"]) for d in datasets],halos,reference;dx=get(grid,"dx_m",nothing),dy=get(grid,"dy_m",nothing))
end

"""`map_to_box` for a Cartesian run: the column `prior` in every column of the planned grid."""
function _prior_to_flat_grid(cfg,out,prior)
    g=_planned_flat_grid(cfg);atmos=_required(cfg,"atmosphere");datasets=_required(atmos,"datasets")
    order=Symbol(lowercase(String(get(atmos,"storage_order","julia"))));vertical=only(k for k in ("logtau500","z_m","log10m") if haskey(datasets,k))
    haskey(datasets,"hydrogen_populations") && throw(ArgumentError("map_to_box does not carry hydrogen populations"))
    mkpath(dirname(abspath(out)))
    h5open(prior,"r") do f
        h5open(out,"w") do h
            axis=vec(Float64.(read(f[datasets[vertical]])));h[datasets[vertical]]=axis
            for (key,name) in datasets
                key in (vertical,"x_m","y_m") && continue
                v=vec(Float64.(read(f[name])));length(v)==length(axis) || throw(DimensionMismatch("prior $key has $(length(v)) "*
                    "points, the vertical axis $(length(axis))"))
                h[name]=_to_atmosphere_storage(repeat(reshape(v,:,1,1),1,g.ny,g.nx),order)
            end
            h[get(datasets,"x_m","x_m")]=collect(0:g.nx-1).*g.dx_m;h[get(datasets,"y_m","y_m")]=collect(0:g.ny-1).*g.dy_m
            attributes(h)["initial_atmosphere_source"]="prior: $(abspath(prior)), one column replicated over the grid"
        end
    end
    out
end

"""
`[outputs] views`: spectra and atmosphere of views no observation has, on the run's columns: `"normal"`, seen from directly
above (μ = 1), and tables {name, mu, azimuth_deg}. They become `normal_view` and Cartesian `[[views]]`.
"""
function _expand_output_views!(cfg)
    outputs=get(cfg,"outputs",Dict{String,Any}());haskey(outputs,"views") || return cfg
    for v in pop!(outputs,"views")
        if v isa AbstractString
            v==NORMAL_VIEW || throw(ArgumentError("[outputs] views: \"$v\" is not a view: give \"$NORMAL_VIEW\" or {name, mu, azimuth_deg}"))
            outputs["normal_view"]=true
        else
            _check_keys(v,("name","mu","azimuth_deg"),"[outputs] views");mu=Float64(_required(v,"mu"))
            0<mu<1 || throw(ArgumentError("[outputs] views $(_required(v,"name")): mu must be in (0, 1); \"$NORMAL_VIEW\" is mu = 1"))
            push!(get!(cfg,"views",Dict{String,Any}[]),Dict{String,Any}("name"=>String(_required(v,"name")),"geometry"=>"cartesian",
                "mu"=>mu,"azimuth_deg"=>Float64(get(v,"azimuth_deg",0.0))))
        end
    end
    cfg
end
