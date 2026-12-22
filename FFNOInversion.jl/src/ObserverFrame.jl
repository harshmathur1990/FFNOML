"""
The observer's frame: velocities and the magnetic field as an observer of the main view describes them (`Grid3D`'s
`frame`, `[observation] view`). Along the line of sight n (positive toward the observer) and the image's axes on the
sky, e1 the image of the local +x axis and e2 = n × e1 (HSEMHS `sky_basis`; x̂, ŷ, ẑ at μ = 1):

    v = vlos n + vx_sky e1 + vy_sky e2            B = Blos n + Bhor (cos azi e1 + sin azi e2)

The controls, their regularization and the outputs use these; HSEMHS, the FFNO and the synthesis keep the local
Bx, By, Bz and vx, vy, vz. `azi` is in radians, in (−π, π] from e1 toward e2; `Bhor` ≥ 0. At μ = 1 they are vz, vx, vy and
Bz, the horizontal field and its azimuth from +x.
"""

const VELOCITY_CONTROLS=(:vlos,:vx_sky,:vy_sky)
const FIELD_CONTROLS=(:Blos,:Bhor,:azi)

"""(n, e1, e2) of a view in the local frame (exactly ẑ, x̂, ŷ for μ = 1)."""
function observer_axes(v::ViewGeometry)
    is_vertical(v) && return ((0.0,0.0,1.0),(1.0,0.0,0.0),(0.0,1.0,0.0))
    n=view_direction(v); p=(1-n[1]^2,-n[1]*n[2],-n[1]*n[3]); a=sqrt(p[1]^2+p[2]^2+p[3]^2)
    e1=(p[1]/a,p[2]/a,p[3]/a)
    (n,e1,(n[2]*e1[3]-n[3]*e1[2],n[3]*e1[1]-n[1]*e1[3],n[1]*e1[2]-n[2]*e1[1]))
end
observer_axes(g::Grid3D)=observer_axes(g.frame)

"""The local unit vector of an observer-frame velocity component."""
velocity_axis(frame,variable::Symbol)=(a=observer_axes(frame); variable===:vlos ? a[1] : variable===:vx_sky ? a[2] :
    variable===:vy_sky ? a[3] : throw(ArgumentError("$variable is not an observer-frame velocity")))

@inline _along(u,x,y,z)=u[1]*x+u[2]*y+u[3]*z

"""An observer-frame velocity component of the atmosphere (a new array; vz itself at μ = 1 for vlos)."""
function observer_velocity(a,variable::Symbol)
    u=velocity_axis(a.grid.frame,variable)
    u==(0.0,0.0,1.0) && return a.vz
    eltype(a.vz).(_along.(Ref(u),a.vx,a.vy,a.vz))
end

"""(Blos, Bhor, azi) at one point of the local field (bx, by, bz), with `axes` = observer_axes."""
@inline function observer_field(axes,bx,by,bz)
    n,e1,e2=axes
    l=_along(n,bx,by,bz); h1=_along(e1,bx,by,bz); h2=_along(e2,bx,by,bz)
    l,sqrt(h1^2+h2^2),atan(h2,h1)
end

"""An observer-frame field quantity of the atmosphere: `:Blos`, `:Bhor`, `:azi`, or `:B` (strength) and `:inc`
(inclination to the line of sight, acos(Blos/B))."""
observer_field_component(a,variable::Symbol)=(B=a.magnetic_field; B===nothing && throw(ArgumentError(
    "$variable requested but B is unavailable")); observer_field_component!(similar(B.Bx),a,variable))
"""`observer_field_component` into `out`."""
function observer_field_component!(out,a,variable::Symbol)
    B=a.magnetic_field; axes=observer_axes(a.grid.frame); T=eltype(B.Bx)
    @inbounds for i in eachindex(out)
        l,h,az=observer_field(axes,B.Bx[i],B.By[i],B.Bz[i])
        out[i]=variable===:Blos ? l : variable===:Bhor ? h : variable===:azi ? az : variable===:B ? sqrt(l^2+h^2) :
            variable===:inc ? acos(clamp(l/max(sqrt(l^2+h^2),eps(T)),-1,1)) : throw(ArgumentError("unknown field quantity $variable"))
    end
    out
end

"""The local field of (Blos, Bhor, azi) at one point."""
@inline function local_field(axes,l,h,az)
    n,e1,e2=axes; c,s=cos(az),sin(az)
    (l*n[1]+h*(c*e1[1]+s*e2[1]),l*n[2]+h*(c*e1[2]+s*e2[2]),l*n[3]+h*(c*e1[3]+s*e2[3]))
end

"""The local direction ∂B/∂q of field control q at one point of (Bhor, azi): n, the transverse unit vector at azi, or
Bhor times the transverse unit vector turned by 90° toward e2."""
@inline function field_direction(axes,variable::Symbol,h,az)
    n,e1,e2=axes; c,s=cos(az),sin(az)
    variable===:Blos && return n
    variable===:Bhor && return (c*e1[1]+s*e2[1],c*e1[2]+s*e2[2],c*e1[3]+s*e2[3])
    (h*(-s*e1[1]+c*e2[1]),h*(-s*e1[2]+c*e2[2]),h*(-s*e1[3]+c*e2[3]))
end
