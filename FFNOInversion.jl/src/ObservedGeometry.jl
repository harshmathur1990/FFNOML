"""
The geometry of an observation seen from an inclined main view (docs/views.md, "Main view"). The atmosphere's columns
are the observed pixels' lines of sight, so the columns lie on a regular rectangular grid only when the limbward
direction on the image (from disc centre toward the limb) lies along an image axis: footprints are then a pixel apart
across the tilt and a pixel/μ apart along it. `pointing_geometry` gives μ and that direction from the pointing;
`_main_view_alignment` decides whether the image is aligned, must be rotated by the user, or is rotated here
(`ImageResampling`: nearest, bilinear or cubic convolution, with the Stokes Q/U frame and the horizontal vectors turned
with it). Nothing here depends on the atmosphere.
"""

"""
μ and the limbward direction on the image of a field centred at helioprojective (Tx, Ty) [arcsec], seen from a distance
`distance_m` from Sun centre, the image's +x and +y axes turned `roll_deg` counterclockwise from solar west (+Tx) and
north (+Ty). The limbward direction is the sky projection of the local vertical at the field centre (the local
horizontal component of the line of sight points the other way, toward disc centre); `limb_angle_deg` is its angle
from the image's +x axis toward +y.
"""
function pointing_geometry(center_hpc_arcsec,roll_deg::Real,distance_m::Real)
    length(center_hpc_arcsec)==2 || throw(ArgumentError("center_hpc_arcsec must be [Tx, Ty]"))
    o=SolarObserver(0.0,0.0,distance_m); tx,ty=Float64.(center_hpc_arcsec).*ARCSEC
    p=hpc_to_hgs_surface(o,tx,ty)
    p===nothing && throw(ArgumentError("center_hpc_arcsec = $(center_hpc_arcsec) is off the disc"))
    r=SolarRay(o,tx,ty); up=_unit(p)
    mu=_dot(r.n,up)
    psi=rad2deg(atan(_dot(up,r.e2),_dot(up,r.e1)))
    (mu=mu,limb_angle_deg=mod(psi-Float64(roll_deg),360.0))
end

"""
The main view of an observation whose pixels are the columns: from the limbward direction `limb_angle_deg` on the image,
the image axis nearest to it (`limb_axis`, :x or :y, and the view's azimuth: the tilt toward the observer points to
disc centre, opposite to the limb) and the rotation the image needs (`delta_deg` counterclockwise brings the limbward
direction onto that axis). Within `tolerance_deg` the image counts as aligned.
"""
function _main_view_alignment(limb_angle_deg::Real,tolerance_deg::Real)
    k=round(Int,limb_angle_deg/90); delta=90k-limb_angle_deg
    (limb_axis=iseven(k) ? :x : :y,azimuth_deg=mod(90k+180.0,360.0),delta_deg=abs(delta)<=tolerance_deg ? 0.0 : delta,
     residual_deg=delta)
end

"""
The geometry of the observation file of an inclined main view (`[observation]`): the sky pixel [m] at the Sun, μ, the
image axis along the tilt (:x, :y, or :none for the normal view), the rotation applied here before the fit
(`rotation_deg` counterclockwise, 0 for none) with its interpolation, and the limbward direction on the original
image (NaN when not known).
"""
struct ObservationGeometry
    pixel_m::Float64
    mu::Float64
    limb_axis::Symbol
    rotation_deg::Float64
    interpolation::Symbol
    limb_angle_deg::Float64
end
const IMAGE_INTERPOLATIONS=(:nearest,:linear,:cubic)

"""Column spacings (dx, dy) [m] of a pixel's footprints: the pixel across the tilt, the pixel/μ along it."""
footprint_spacing(g::ObservationGeometry)=(g.limb_axis===:x ? g.pixel_m/g.mu : g.pixel_m,g.limb_axis===:y ? g.pixel_m/g.mu : g.pixel_m)
"""True when the observation is rotated here before the fit and its products rotated back."""
rotates_image(g)=g!==nothing && g.rotation_deg!=0

# ---------------------------------------------------------------------------------------------------------------------
# image rotation
# ---------------------------------------------------------------------------------------------------------------------

"""
A fixed resampling of images of size `source` onto images of size `target`, both on the same pixel size: target pixel
(i, j) reads the source at R(−β) (i − cᵢ, j − cⱼ) + c (centres c), i.e. the content turned by β counterclockwise. Each
target pixel holds its stencil (`index`, linear source indices, clamped to the edge) and weights; `inside` marks the
pixels whose stencil lies within the source (the others are extrapolated from the edge and carry no data weight).
"""
struct ImageResampling
    source::NTuple{2,Int}
    target::NTuple{2,Int}
    rotation_deg::Float64
    interpolation::Symbol
    index::Matrix{Int}
    weight::Matrix{Float64}
    inside::BitVector
end

"""The size of the smallest image holding an `nx` × `ny` image turned by β."""
function rotated_shape(nx::Integer,ny::Integer,rotation_deg::Real)
    c,s=abs(cosd(rotation_deg)),abs(sind(rotation_deg))
    (ceil(Int,c*nx+s*ny-1e-9),ceil(Int,s*nx+c*ny-1e-9))
end

"""Keys' cubic convolution kernel (a = −1/2): exact for quadratics, interpolating."""
@inline function _keys_cubic(t::Float64)
    t=abs(t)
    t<1 ? (1.5t-2.5)*t*t+1 : t<2 ? ((-0.5t+2.5)*t-4)*t+2 : 0.0
end

function ImageResampling(source::NTuple{2,Int},target::NTuple{2,Int},rotation_deg::Real,interpolation::Symbol)
    interpolation in IMAGE_INTERPOLATIONS || throw(ArgumentError("interpolation must be one of $(join(IMAGE_INTERPOLATIONS,", ")), got $interpolation"))
    nx,ny=source; mx,my=target; K=interpolation===:nearest ? 1 : interpolation===:linear ? 4 : 16
    cs=((nx+1)/2,(ny+1)/2); ct=((mx+1)/2,(my+1)/2); c,s=cosd(rotation_deg),sind(rotation_deg)
    index=ones(Int,K,mx*my); weight=zeros(K,mx*my); inside=falses(mx*my)
    clampx(i)=clamp(i,1,nx); clampy(j)=clamp(j,1,ny); lin(i,j)=clampx(i)+(clampy(j)-1)*nx
    for j in 1:my, i in 1:mx
        t=i+(j-1)*mx; u=i-ct[1]; v=j-ct[2]
        x=c*u+s*v+cs[1]; y=-s*u+c*v+cs[2]
        if interpolation===:nearest
            index[1,t]=lin(round(Int,x),round(Int,y)); weight[1,t]=1
            inside[t]=0.5<=x<nx+0.5 && 0.5<=y<ny+0.5
        else
            i0=floor(Int,x); j0=floor(Int,y); fx=x-i0; fy=y-j0
            inside[t]=1-1e-9<=x<=nx+1e-9 && 1-1e-9<=y<=ny+1e-9
            if interpolation===:linear
                for (n,(a,b,w)) in enumerate(((0,0,(1-fx)*(1-fy)),(1,0,fx*(1-fy)),(0,1,(1-fx)*fy),(1,1,fx*fy)))
                    index[n,t]=lin(i0+a,j0+b); weight[n,t]=w
                end
            else
                n=0
                for b in -1:2, a in -1:2
                    n+=1; index[n,t]=lin(i0+a,j0+b); weight[n,t]=_keys_cubic(fx-a)*_keys_cubic(fy-b)
                end
            end
        end
    end
    ImageResampling(source,target,Float64(rotation_deg),interpolation,index,weight,inside)
end

"""The resampling back: the target images onto the source's grid, turned by −β (the same interpolation)."""
Base.inv(r::ImageResampling)=ImageResampling(r.target,r.source,-r.rotation_deg,r.interpolation)

"""`out` = the images of `A` resampled (the last two dimensions are x and y; any leading dimensions are images). With
`logarithmic`, a positive field is resampled in log (cubic weights can overshoot)."""
function resample_image!(out::AbstractArray,A::AbstractArray,r::ImageResampling;logarithmic::Bool=false)
    size(A)[end-1:end]==r.source || throw(DimensionMismatch("image of size $(size(A)[end-1:end]); the resampling takes $(r.source)"))
    size(out)[end-1:end]==r.target && size(out)[1:end-2]==size(A)[1:end-2] || throw(DimensionMismatch("resampled image size differs"))
    M=prod(size(A)[1:end-2];init=1); src=reshape(A,M,:); dst=reshape(out,M,:); K=size(r.index,1)
    Threads.@threads for t in axes(dst,2)
        @inbounds for m in 1:M
            v=0.0
            for n in 1:K
                a=src[m,r.index[n,t]]; v+=r.weight[n,t]*(logarithmic ? log(a) : a)
            end
            dst[m,t]=logarithmic ? exp(v) : v
        end
    end
    out
end
resample_image(A::AbstractArray,r::ImageResampling;logarithmic::Bool=false)=
    resample_image!(zeros(eltype(A),size(A)[1:end-2]...,r.target...),A,r;logarithmic)

"""Horizontal vector components (a, b) along the image axes, turned in place by β counterclockwise with the image."""
function rotate_horizontal!(a::AbstractArray,b::AbstractArray,rotation_deg::Real)
    c,s=cosd(rotation_deg),sind(rotation_deg)
    @inbounds for i in eachindex(a,b)
        x=a[i]; y=b[i]; a[i]=c*x-s*y; b[i]=s*x+c*y
    end
    a,b
end

"""
Stokes Q and U of a (wavelength, Stokes, x, y) cube in the frame of an image turned by β counterclockwise: a linear
polarization at χ from +x lies at χ + β afterwards, so Q + iU turns by 2β. `sigma`: the uncertainties, combined in
quadrature. Q and U are needed together unless β is a multiple of 90°.
"""
function rotate_stokes_frame!(data::AbstractArray,stokes::StokesSet,rotation_deg::Real;sigma::Bool=false)
    q=findfirst(==(:Q),stokes.components); u=findfirst(==(:U),stokes.components)
    q===nothing && u===nothing && return data
    c,s=cosd(2rotation_deg),sind(2rotation_deg)
    if q===nothing || u===nothing
        abs(s)<1e-12 || throw(ArgumentError("rotating the image turns Q into U: give both Stokes Q and U, or rotate by a multiple of 90°"))
        data[:,something(q,u),:,:].*=sigma ? 1 : c; return data
    end
    @inbounds for y in axes(data,4), x in axes(data,3), l in axes(data,1)
        Q=data[l,q,x,y]; U=data[l,u,x,y]
        data[l,q,x,y],data[l,u,x,y]=sigma ? (sqrt((c*Q)^2+(s*U)^2),sqrt((s*Q)^2+(c*U)^2)) : (c*Q-s*U,s*Q+c*U)
    end
    data
end
