# The magnetic field on a ray, against the ray's Q/U reference frame: e1 (positive Q), e2 (positive U lies at 45° from
# e1 toward e2) and n̂ toward the observer, orthonormal and right-handed (e1 × e2 = n̂, so V keeps its sign convention).
#
#  - Cartesian views (columns, inclined rays, the rays of a camera): the sky axes of the view, the axes of `CameraMap`
#    before roll and flip, e1 = (μ cos φ, μ sin φ, −sin θ), e2 = (−sin φ, cos φ, 0). The vertical view (μ = 1, φ = 0)
#    has e1 = x̂, e2 = ŷ. A camera's roll and flip turn the detector image's Q/U afterwards (`camera_stokes!`).
#  - Spherical rays: the observer's helioprojective axes at the ray, e1 = +Tx (solar west), e2 = +Ty (solar north),
#    taken into each sample's local box basis (x̂, ŷ, r̂) as n̂ is. The planar reference ray of a spherical ray keeps the
#    spherical ray's frame, taken into the box-centre basis. The detector image's Q/U are turned to the detector's axes
#    afterwards (`detector_stokes_matrix`).
#
# The field components are in the atmosphere's own basis (x, y, z of the columns, or the local box basis of a spherical
# mesh), as the velocity is.

"""The magnetic field at one point of a ray: its strength [T], cos γ and sin²γ of its inclination γ to the ray (towards
the observer), and q = sin²γ cos 2χ, u = sin²γ sin 2χ of its azimuth χ from the Q/U frame's first axis. The profiles
use only these products, which are smooth in the field components except at B = 0."""
struct RayField{T<:Real}
    B::T; cosγ::T; sin2γ::T; q::T; u::T
end
"""`RayField` of a field with components (b1, b2) along the Q/U frame's axes and b3 along the ray (towards the
observer), without trigonometric functions. B = 0 has cos γ = 1 and no transverse terms, and B is b3 there (zero, of
either sign): the profiles are smooth in (b1, b2, b3) at B = 0, V linear in b3 and Q, U and I quadratic, and with B = b3,
cos γ = 1 their first derivatives in dual numbers are those (∂V/∂b3 alone), so that an inversion starting from B = 0 has
a gradient in B∥. The values are unchanged: a shift of ±0 is no shift."""
@inline function ray_field(b1::T,b2::T,b3::T) where T<:Real
    B2=b1^2+b2^2+b3^2
    iszero(B2) && return RayField(b3,one(T),zero(T),zero(T),zero(T))
    B=sqrt(B2)
    RayField(B,b3/B,(b1^2+b2^2)/B2,(b1^2-b2^2)/B2,2b1*b2/B2)
end
ray_field(b1,b2,b3)=ray_field(promote(float(b1),float(b2),float(b3))...)
Base.convert(::Type{RayField{T}},r::RayField) where T<:Real=RayField{T}(r.B,r.cosγ,r.sin2γ,r.q,r.u)

"""A ray's Q/U reference frame: `e1`, `e2` across the ray and `n` towards the observer, right-handed."""
struct StokesFrame
    e1::Vec3; e2::Vec3; n::Vec3
end
"""The frame of a Cartesian view: its sky axes (`CameraMap` before roll and flip) and `view_direction`."""
function stokes_frame(v::ViewGeometry)
    s=sqrt(1-v.mu^2); c=cosd(v.azimuth_deg); t=sind(v.azimuth_deg)
    StokesFrame((v.mu*c,v.mu*t,-s),(-t,c,0.0),view_direction(v))
end
"""The frame of a spherical ray in HGS: the observer's helioprojective axes at the ray, +Tx and +Ty."""
stokes_frame(r::SolarRay)=StokesFrame(r.e1,r.e2,r.n)
"""The frame of a planar reference ray, in the box basis."""
stokes_frame(p::PlanarRay)=StokesFrame(p.e1,p.e2,p.n)

@inline _component(e::Vec3,bx,by,bz)=oftype(bx,e[1]*bx+e[2]*by+e[3]*bz)
"""`RayField` of the field (bx, by, bz) in frame `f` (components in the frame's basis)."""
@inline project_field(f::StokesFrame,bx,by,bz)=ray_field(_component(f.e1,bx,by,bz),_component(f.e2,bx,by,bz),_component(f.n,bx,by,bz))

"""`field[k]` = the `RayField` at level k of column (x, y) of `atmosphere`, in the frame of its view (the atmosphere of
an inclined view or camera holds the rays). An atmosphere without a magnetic field gives B = 0. Allocates nothing."""
function ray_field!(field::AbstractVector,atmosphere,x,y)
    B=atmosphere.magnetic_field
    if B===nothing
        z=zero(eltype(atmosphere.temperature)); fill!(field,ray_field(z,z,z)); return field
    end
    f=stokes_frame(atmosphere.grid.view)
    @inbounds for k in eachindex(field)
        field[k]=project_field(f,B.Bx[k,x,y],B.By[k,x,y],B.Bz[k,x,y])
    end
    field
end

"""The field at the samples of a spherical (or planar reference) ray, `out[i]` a `RayField` in the sample's frame: B
sampled linearly, as the velocity is (`sample_los_velocity!`)."""
function sample_ray_field!(out::AbstractVector,Bx,By,Bz,w::RayWorkspace)
    @inbounds for i in 1:length(w)
        f=StokesFrame(w.e1[i],w.e2[i],w.n[i]); out[i]=project_field(f,_sample(Bx,w,i),_sample(By,w,i),_sample(Bz,w,i))
    end
    out
end
