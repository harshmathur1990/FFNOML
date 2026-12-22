"""Square detector pixels in the sky plane, in metres at the target distance.

`origin_m` is the lower pixel edge in detector coordinates (before offset/flip).
`nothing` selects the bounding rectangle of the projected footprint. `offset_m`
is the detector pointing in the sky basis. The footprint origin is preserved.
"""
Base.@kwdef struct CameraGeometry
    pixel_m::Float64
    nx::Int=0
    ny::Int=0
    roll_deg::Float64=0.0
    offset_m::NTuple{2,Float64}=(0.0,0.0)
    origin_m::Union{Nothing,NTuple{2,Float64}}=nothing
    flip::Symbol=:none
end

function _camera_matrix(v,c)
    c.flip in (:none,:x,:y) || throw(ArgumentError("camera flip must be none, x or y"))
    all(isfinite,(c.pixel_m,c.roll_deg,c.offset_m...)) && c.pixel_m>0 || throw(ArgumentError("invalid camera scale or pointing"))
    c.nx>=0 && c.ny>=0 || throw(ArgumentError("camera dimensions must be nonnegative"))
    φ=v.azimuth_deg; r=c.roll_deg
    rotation=[cosd(r) -sind(r); sind(r) cosd(r)]
    flip=Diagonal([c.flip===:x ? -1.0 : 1.0,c.flip===:y ? -1.0 : 1.0])
    flip*rotation*[v.mu*cosd(φ) v.mu*sind(φ); -sind(φ) cosd(φ)]
end

# Sutherland-Hodgman clipping: exact overlaps of piecewise constant footprint cells.
function _clip_camera(poly,axis,edge,lower)
    isempty(poly) && return poly
    out=NTuple{2,Float64}[]; a=last(poly); ina=lower ? a[axis]>=edge : a[axis]<=edge
    for b in poly
        inb=lower ? b[axis]>=edge : b[axis]<=edge
        if ina!=inb
            t=(edge-a[axis])/(b[axis]-a[axis]);push!(out,(a[1]+t*(b[1]-a[1]),a[2]+t*(b[2]-a[2])))
        end
        inb && push!(out,b); a=b;ina=inb
    end
    out
end
function _camera_area(poly,x0,x1,y0,y1)
    for (axis,edge,lower) in ((1,x0,true),(1,x1,false),(2,y0,true),(2,y1,false))
        poly=_clip_camera(poly,axis,edge,lower)
    end
    length(poly)<3 && return 0.0
    a=first(poly);area=0.0
    for k in 2:length(poly)-1
        b=poly[k];c=poly[k+1];area+=(b[1]-a[1])*(c[2]-a[2])-(b[2]-a[2])*(c[1]-a[1])
    end
    abs(area)/2
end

struct CameraMap
    weights::SparseMatrixCSC{Float64,Int}
    input_shape::Tuple{Int,Int}
    output_shape::Tuple{Int,Int}
    x_m::Vector{Float64}
    y_m::Vector{Float64}
    coverage::Matrix{Float64} # fraction covered without a periodic wrap
    transform::Matrix{Float64}
    geometry::CameraGeometry
end

"""Area-integrating footprint → sky map, with periodic fill outside the box.

Weights are exact polygon overlaps, rather than point supersampling. Constants
are preserved; area-weighted integrals are conserved over matching footprints.
`coverage<1` flags pixels containing periodic fill or the bounding-box corners.
"""
function CameraMap(x::AbstractVector,y::AbstractVector,dx::Real,dy::Real,v::ViewGeometry,c::CameraGeometry)
    dx>0 && dy>0 || throw(ArgumentError("footprint spacings must be positive"))
    all(isapprox.(diff(x),dx;rtol=1e-9)) && all(isapprox.(diff(y),dy;rtol=1e-9)) || throw(ArgumentError("camera requires uniform footprint axes"))
    A=_camera_matrix(v,c); B=inv(A); nx=length(x);ny=length(y);p=c.pixel_m
    xedge=first(x)-dx/2;yedge=first(y)-dy/2
    project(a,b)=begin t=A*[a,b];(t[1]-c.offset_m[1],t[2]-c.offset_m[2]) end
    corners=[project(a,b) for a in (xedge,xedge+nx*dx), b in (yedge,yedge+ny*dy)]
    lo=c.origin_m===nothing ? (minimum(first.(corners)),minimum(last.(corners))) : c.origin_m
    all(isfinite,lo) || throw(ArgumentError("camera origin must be finite"))
    nxout=c.nx==0 ? max(1,ceil(Int,(maximum(first.(corners))-lo[1])/p-1e-10)) : c.nx
    nyout=c.ny==0 ? max(1,ceil(Int,(maximum(last.(corners))-lo[2])/p-1e-10)) : c.ny
    rows=Int[];cols=Int[];vals=Float64[];coverage=zeros(nxout,nyout)
    for j in 1:nyout,i in 1:nxout
        u0=lo[1]+(i-1)*p;u1=u0+p;v0=lo[2]+(j-1)*p;v1=v0+p
        back=[B*[u+c.offset_m[1],w+c.offset_m[2]] for u in (u0,u1),w in (v0,v1)]
        imin=floor(Int,(minimum(t[1] for t in back)-xedge)/dx)+1
        imax=ceil(Int,(maximum(t[1] for t in back)-xedge)/dx)
        jmin=floor(Int,(minimum(t[2] for t in back)-yedge)/dy)+1
        jmax=ceil(Int,(maximum(t[2] for t in back)-yedge)/dy)
        for jj in jmin:jmax,ii in imin:imax
            a=xedge+(ii-1)*dx;b=yedge+(jj-1)*dy
            polygon=[project(a,b),project(a+dx,b),project(a+dx,b+dy),project(a,b+dy)]
            weight=_camera_area(polygon,u0,u1,v0,v1)/p^2
            weight>1e-14 || continue
            push!(rows,i+(j-1)*nxout);push!(cols,mod1(ii,nx)+(mod1(jj,ny)-1)*nx);push!(vals,weight)
            1<=ii<=nx && 1<=jj<=ny && (coverage[i,j]+=weight)
        end
    end
    W=sparse(rows,cols,vals,nxout*nyout,nx*ny)
    sums=vec(sum(W;dims=2));all(isapprox.(sums,1;atol=1e-8)) || error("camera overlap weights do not cover detector pixels")
    CameraMap(W,(nx,ny),(nxout,nyout),lo[1].+((1:nxout).-0.5).*p,lo[2].+((1:nyout).-0.5).*p,
        clamp.(coverage,0,1),A,c)
end
# The sparse weights (detector pixel × footprint cell) applied entry by entry: no temporary arrays.
"""out = the camera image of `input` (λ, Stokes, x, y on the footprint) on the detector, in place."""
function camera_apply!(out::AbstractArray{<:Real,4},map::CameraMap,input::AbstractArray{<:Real,4})
    size(input)[3:4]==map.input_shape || throw(DimensionMismatch("camera footprint shape differs"))
    size(out)==(size(input,1),size(input,2),map.output_shape...) || throw(DimensionMismatch("camera output shape differs"))
    fill!(out,0);W=map.weights;rows=rowvals(W);vals=nonzeros(W);nx=map.input_shape[1];ox=map.output_shape[1]
    @inbounds for c in 1:size(W,2)
        ci=(c-1)%nx+1;cj=(c-1)÷nx+1
        for idx in nzrange(W,c)
            r=rows[idx];w=vals[idx];ri=(r-1)%ox+1;rj=(r-1)÷ox+1
            for s in axes(input,2),l in axes(input,1);out[l,s,ri,rj]+=w*input[l,s,ci,cj];end
        end
    end
    out
end
"""out = the transpose of the camera map applied to the detector cotangent `seed`, in place."""
function camera_adjoint!(out::AbstractArray{<:Real,4},map::CameraMap,seed::AbstractArray{<:Real,4})
    size(seed)[3:4]==map.output_shape || throw(DimensionMismatch("camera detector shape differs"))
    size(out)==(size(seed,1),size(seed,2),map.input_shape...) || throw(DimensionMismatch("camera adjoint shape differs"))
    fill!(out,0);W=map.weights;rows=rowvals(W);vals=nonzeros(W);nx=map.input_shape[1];ox=map.output_shape[1]
    @inbounds for c in 1:size(W,2)
        ci=(c-1)%nx+1;cj=(c-1)÷nx+1
        for idx in nzrange(W,c)
            r=rows[idx];w=vals[idx];ri=(r-1)%ox+1;rj=(r-1)÷ox+1
            for s in axes(seed,2),l in axes(seed,1);out[l,s,ci,cj]+=w*seed[l,s,ri,rj];end
        end
    end
    out
end
camera_apply(map::CameraMap,input::AbstractArray{T,4}) where T=
    camera_apply!(zeros(T,size(input,1),size(input,2),map.output_shape...),map,input)
camera_adjoint(map::CameraMap,seed::AbstractArray{T,4}) where T=
    camera_adjoint!(zeros(T,size(seed,1),size(seed,2),map.input_shape...),map,seed)

# Q/U of the detector image. Synthesis gives Q and U in the view's sky frame (`stokes_frame`), the axes of the camera
# map before roll and flip; the detector axes are f1 = cos ρ e1 − sin ρ e2, f2 = sin ρ e1 + cos ρ e2 (roll ρ), and a
# flip negates one of them. The roll is the same for every pixel, so it commutes with the camera map.
"""The matrix taking (Q, U) in the view's sky frame to the detector's axes: a turn by 2ρ, and U negated by a flip
(the mirrored frame measures angles the other way). I and V are unchanged."""
function camera_stokes_matrix(c::CameraGeometry)
    s,co=sincosd(2c.roll_deg); f=c.flip===:none ? 1.0 : -1.0
    (co,-s,f*s,f*co)
end
function _turn_stokes!(data::AbstractArray{<:Real,4},stokes::StokesSet,(m11,m12,m21,m22))
    iq=findfirst(==(:Q),stokes.components); iu=findfirst(==(:U),stokes.components)
    iq===nothing && iu===nothing && return data
    if iq===nothing || iu===nothing
        # one of Q, U alone: fine when the turn does not mix them (a roll by a multiple of 90°, a flip): its own
        # diagonal coefficient, ±1, then applies
        (iq===nothing ? abs(m12)<1e-12 : abs(m21)<1e-12) || throw(ArgumentError(
            "a camera roll or flip that mixes Q and U needs both in the Stokes set"))
        i,m=iq===nothing ? (iu,m22) : (iq,m11); f=round(m)
        f==1 && return data
        @inbounds for j in axes(data,4),k in axes(data,3),l in axes(data,1); data[l,i,k,j]*=f; end
        return data
    end
    @inbounds for j in axes(data,4),i in axes(data,3),l in axes(data,1)
        q=data[l,iq,i,j]; u=data[l,iu,i,j]
        data[l,iq,i,j]=m11*q+m12*u; data[l,iu,i,j]=m21*q+m22*u
    end
    data
end
"""Turn the Q and U of a detector image (λ, Stokes, x, y) from the view's sky frame to camera `c`'s axes, in place."""
camera_stokes!(data::AbstractArray{<:Real,4},stokes::StokesSet,c::CameraGeometry)=_turn_stokes!(data,stokes,camera_stokes_matrix(c))
"""The adjoint (transpose) of `camera_stokes!`, in place on a detector cotangent."""
camera_stokes_adjoint!(seed::AbstractArray{<:Real,4},stokes::StokesSet,c::CameraGeometry)=
    ((m11,m12,m21,m22)=camera_stokes_matrix(c); _turn_stokes!(seed,stokes,(m11,m21,m12,m22)))
