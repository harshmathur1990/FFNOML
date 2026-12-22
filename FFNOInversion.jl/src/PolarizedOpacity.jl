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
# first axis; the field on a ray and its frame are in FieldGeometry.jl.

"""The terms of the polarized line opacity, in this order along the first axis of `polarized_opacity` buffers."""
const POLARIZED_TERMS=(:eta_I,:eta_Q,:eta_U,:eta_V,:rho_Q,:rho_U,:rho_V,:eps_I,:eps_Q,:eps_U,:eps_V)
# their rows in the buffers (the opacity, the formal solvers, their tangents and pullbacks): compile-time constants
const ETA_I=1; const ETA_Q=2; const ETA_U=3; const ETA_V=4; const RHO_Q=5; const RHO_U=6; const RHO_V=7
const EPS_I=8; const EPS_Q=9; const EPS_U=10; const EPS_V=11
@assert POLARIZED_TERMS[ETA_I]===:eta_I && POLARIZED_TERMS[RHO_Q]===:rho_Q && POLARIZED_TERMS[EPS_V]===:eps_V

"""A zeroed buffer of the polarized line terms of `nz` levels and `nλ` wavelengths, `(11, nz, nλ)`: the terms of one
level and wavelength next to each other, as the formal solver reads them."""
polarized_opacity(::Type{T},nz::Integer,nλ::Integer) where T<:AbstractFloat=zeros(T,length(POLARIZED_TERMS),nz,nλ)

"""A line model with its Zeeman patterns: `model`'s opacity, split into the components of `pattern` in a magnetic field
(one `ZeemanPattern`, or one per line of a Kurucz model)."""
struct ZeemanLine{M<:AbstractLineOpacityModel,P} <: AbstractLineOpacityModel
    model::M; pattern::P
end

"""`zeeman_line(model, pattern)`: the line `model` with Zeeman `pattern` (`zeeman_pattern(line)`), for
`add_polarized_opacity!`. Defined for Muspel line models (the FFNO lines) by the Muspel extension."""
function zeeman_line end
_uses_column_work(m::ZeemanLine)=_uses_column_work(m.model)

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
    c=field.cosγ
    (Δφ*field.sin2γ+σφ,Δφ*field.q,Δφ*field.u,(φr-φb)*c/2,Δψ*field.q,Δψ*field.u,(ψr-ψb)*c/2)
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
        P[ETA_I,k,l]+=absorb*φI; P[ETA_Q,k,l]+=absorb*φQ; P[ETA_U,k,l]+=absorb*φU; P[ETA_V,k,l]+=absorb*φV
        P[RHO_Q,k,l]+=absorb*ψQ; P[RHO_U,k,l]+=absorb*ψU; P[RHO_V,k,l]+=absorb*ψV
        P[EPS_I,k,l]+=emit*φI; P[EPS_Q,k,l]+=emit*φQ; P[EPS_U,k,l]+=emit*φU; P[EPS_V,k,l]+=emit*φV
    end
    nothing
end
