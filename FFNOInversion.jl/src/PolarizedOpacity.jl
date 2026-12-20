# Polarized line opacity (Zeeman effect, LS coupling, weak-field regime): the propagation matrix and emission vector of
# the lines of a region, for a 4 x 4 formal solver. The continuum stays scalar: it adds to χ_I and ε_I only, through the
# scalar models' χ and η, so these buffers hold the lines alone.
#
#   K = χ_c 1 + ⎡η_I  η_Q  η_U  η_V⎤      ε = ε_c (1,0,0,0) + (ε_I, ε_Q, ε_U, ε_V)
#               ⎜η_Q  η_I  ρ_V -ρ_U⎥
#               ⎜η_U -ρ_V  η_I  ρ_Q⎥
#               ⎣η_V  ρ_U -ρ_Q  η_I⎦
#
# Each term is a line's opacity (emissivity) times a profile: the π, σ_b and σ_r components' Voigt (absorption) and
# Faraday-Voigt (magneto-optical) profiles combined by the field's inclination γ to the ray and azimuth χ in the Q/U
# frame (Landi Degl'Innocenti & Landolfi 2004, eq. 6.58; Muspel's `stokes` branch). Positive Q is along the frame's
# first axis.

"""The terms of the polarized line opacity, in this order along the first axis of `polarized_opacity` buffers."""
const POLARIZED_TERMS=(:eta_I,:eta_Q,:eta_U,:eta_V,:rho_Q,:rho_U,:rho_V,:eps_I,:eps_Q,:eps_U,:eps_V)

"""A zeroed buffer of the polarized line terms of `nz` levels and `nλ` wavelengths, `(11, nz, nλ)`: the terms of one
level and wavelength next to each other, as the formal solver reads them."""
polarized_opacity(::Type{T},nz::Integer,nλ::Integer) where T<:AbstractFloat=zeros(T,length(POLARIZED_TERMS),nz,nλ)

"""The magnetic field at one point of a ray: its strength [T] and its direction to the ray, as the profiles use it:
cos γ and sin²γ of the inclination to the ray (towards the observer), cos 2χ and sin 2χ of the azimuth from the Q/U frame's
first axis."""
struct RayField{T<:AbstractFloat}
    B::T; cosγ::T; sin2γ::T; cos2χ::T; sin2χ::T
end
"""`RayField` of a field with components (b1, b2) in the Q/U frame across the ray and b3 along it (towards the observer),
without trigonometric functions. B = 0, or a field along the ray, has sin²γ = 0 and the frame's own azimuth."""
@inline function ray_field(b1::T,b2::T,b3::T) where T<:AbstractFloat
    across=b1^2+b2^2; B=sqrt(across+b3^2)
    iszero(B) && return RayField(zero(T),one(T),zero(T),one(T),zero(T))
    iszero(across) && return RayField(B,b3/B,zero(T),one(T),zero(T))
    RayField(B,b3/B,across/B^2,(b1^2-b2^2)/across,2b1*b2/across)
end
ray_field(b1,b2,b3)=ray_field(promote(float(b1),float(b2),float(b3))...)

"""A line model with its Zeeman patterns: `model`'s opacity, split into the components of `pattern` in a magnetic field
(one `ZeemanPattern`, or one per line of a Kurucz model)."""
struct ZeemanLine{M<:AbstractLineOpacityModel,P} <: AbstractLineOpacityModel
    model::M; pattern::P
end

"""`zeeman_line(model, pattern)`: the line `model` with Zeeman `pattern` (`zeeman_pattern(line)`), for
`add_polarized_opacity!`. Defined for Muspel line models (the FFNO lines) by the Muspel extension."""
function zeeman_line end

"""`add_polarized_opacity!(P, model, wavelength, atmosphere, x, y, populations, field; work)`: add the polarized terms
of line `model` in column (x, y) to `P` (`polarized_opacity`, terms × levels × wavelengths), with `field[k]` the
`RayField` at level k. Allocates nothing."""
function add_polarized_opacity! end

"""The Zeeman-split profiles of a line at one point: the strength-weighted sums of the σ_r (M_u - M_l = -1), π and σ_b
components' Voigt and Faraday-Voigt profiles, unnormalized, at Doppler units v from the line centre and Zeeman shift
`shift_D` = Δλ_B / Δλ_D, combined into (φ_I, φ_Q, φ_U, φ_V, ψ_Q, ψ_U, ψ_V) for `field`. `profile(a, u)` gives (H, F) at
u (F odd in u). At B = 0 φ_I is H(a, v) and the others vanish."""
@inline function zeeman_profiles(profile,pattern::ZeemanPattern,a,v,shift_D,field::RayField)
    φr,ψr=_zeeman_group(profile,pattern.sigma_r_strength,pattern.sigma_r_shift,a,v,shift_D)
    φp,ψp=_zeeman_group(profile,pattern.pi_strength,pattern.pi_shift,a,v,shift_D)
    φb,ψb=_zeeman_group(profile,pattern.sigma_b_strength,pattern.sigma_b_shift,a,v,shift_D)
    σφ=(φb+φr)/2; σψ=(ψb+ψr)/2
    Δφ=(φp-σφ)/2; Δψ=(ψp-σψ)/2
    s=field.sin2γ; c=field.cosγ
    (Δφ*s+σφ,Δφ*s*field.cos2χ,Δφ*s*field.sin2χ,(φr-φb)*c/2,Δψ*s*field.cos2χ,Δψ*s*field.sin2χ,(ψr-ψb)*c/2)
end
@inline function _zeeman_group(profile,strength,shift,a,v,shift_D)
    h,f=profile(a,v+first(shift)*shift_D); φ=first(strength)*h; ψ=first(strength)*f
    @inbounds for i in 2:length(strength)
        h,f=profile(a,v+shift[i]*shift_D); φ+=strength[i]*h; ψ+=strength[i]*f
    end
    φ,ψ
end

"""Add a level's terms at one wavelength: `absorb` and `emit` (the line's opacity and emissivity per unit normalized
profile) times the profiles."""
@inline function _add_polarized_terms!(P,k,l,absorb,emit,p)
    φI,φQ,φU,φV,ψQ,ψU,ψV=p
    @inbounds begin
        P[1,k,l]+=absorb*φI; P[2,k,l]+=absorb*φQ; P[3,k,l]+=absorb*φU; P[4,k,l]+=absorb*φV
        P[5,k,l]+=absorb*ψQ; P[6,k,l]+=absorb*ψU; P[7,k,l]+=absorb*ψV
        P[8,k,l]+=emit*φI; P[9,k,l]+=emit*φQ; P[10,k,l]+=emit*φU; P[11,k,l]+=emit*φV
    end
    nothing
end
