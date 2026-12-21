# Zeeman splitting of a line in the weak-field (Zeeman, not Paschen-Back) regime: Landé factors of its two levels, the
# strengths and shifts of its π and σ components (Landi Degl'Innocenti & Landolfi 2004, ch. 3), as Muspel's `stokes`
# branch computes them. Built once per line when the synthesis is set up; the opacities only read them.

const _ORBITALS="SPDFGHIKLMNOQRTUV"
const _TERM=r"^[a-z]?(\d+)([SPDFGHIKLMNOQRTUV])([OE*]?)$"

"""(S, L) of the LS term in an atom or Kurucz level label: its last token of the form multiplicity, orbital letter and an
optional parity (`2PO` in "CA II 3P6 4P 2PO 3/2", `z5P` in a Kurucz label), or `nothing` when it has none."""
function ls_term(label::AbstractString)
    for token in Iterators.reverse(split(label))
        m=match(_TERM,token); m===nothing && continue
        return (parse(Int,m[1])-1)//2,findfirst(m[2][1],_ORBITALS)-1
    end
    nothing
end

"""Landé factor of a level in LS coupling (g_s = 2)."""
lande_ls(S,L,J)=iszero(J) ? 1.0 : 1+(J*(J+1)+S*(S+1)-L*(L+1))/(2*J*(J+1))

"""Effective Landé factor of a line (lower level J, g; upper J, g)."""
effective_lande(lower_j,lower_g,upper_j,upper_g)=
    (lower_g+upper_g)/2+(lower_g-upper_g)*(lower_j*(lower_j+1)-upper_j*(upper_j+1))/4

"""Relative strength of the component M_l -> M_u of a line J_l -> J_u. The strengths of each of the three groups
(M_u - M_l = -1, 0, +1) add up to 1."""
function zeeman_strength(Jl,Ju,Ml,Mu)
    J=Jl; M=Ml; dJ=Ju-Jl; q=Mu-Ml
    Jl==Ju==0 && throw(DomainError((Jl,Ju),"J_l = J_u = 0"))
    abs(dJ)<=1 && abs(q)<=1 || throw(DomainError((Jl,Ju,Ml,Mu),"not a dipole component"))
    if q==1
        dJ==1 ? 3(J+M+1)*(J+M+2)/(2(J+1)*(2J+1)*(2J+3)) : dJ==0 ? 3(J-M)*(J+M+1)/(2J*(J+1)*(2J+1)) :
            3(J-M)*(J-M-1)/(2J*(2J-1)*(2J+1))
    elseif q==0
        dJ==1 ? 3(J-M+1)*(J+M+1)/((J+1)*(2J+1)*(2J+3)) : dJ==0 ? 3M^2/(J*(J+1)*(2J+1)) :
            3(J-M)*(J+M)/(J*(2J-1)*(2J+1))
    else
        dJ==1 ? 3(J-M+1)*(J-M+2)/(2(J+1)*(2J+1)*(2J+3)) : dJ==0 ? 3(J+M)*(J-M+1)/(2J*(J+1)*(2J+1)) :
            3(J+M)*(J+M-1)/(2J*(2J-1)*(2J+1))
    end
end

"""The Zeeman components of a line: for each group (σ_r: M_u - M_l = -1, π: 0, σ_b: +1) the strengths and the shifts
g_u M_u - g_l M_l, in units of the Larmor shift Δλ_B = e λ₀² B / (4π mₑ c) and towards the blue: a component lies at
λ₀ - shift Δλ_B. Components of zero strength are left out. Built once; synthesis reads its vectors in place."""
struct ZeemanPattern
    lower_j::Float64; upper_j::Float64; lower_lande::Float64; upper_lande::Float64
    sigma_r_strength::Vector{Float64}; sigma_r_shift::Vector{Float64}
    pi_strength::Vector{Float64}; pi_shift::Vector{Float64}
    sigma_b_strength::Vector{Float64}; sigma_b_shift::Vector{Float64}
end
function ZeemanPattern(lower_j,lower_lande,upper_j,upper_lande)
    isfinite(lower_lande) && isfinite(upper_lande) || throw(ArgumentError("a Zeeman pattern needs the Landé factors of both levels"))
    groups=ntuple(_->(Float64[],Float64[]),3)
    for Ml in -lower_j:lower_j,Mu in -upper_j:upper_j
        q=Mu-Ml; abs(q)<=1 || continue
        s=zeeman_strength(lower_j,upper_j,Ml,Mu); s>0 || continue
        strength,shift=groups[Int(q)+2]; push!(strength,s); push!(shift,upper_lande*Mu-lower_lande*Ml)
    end
    ZeemanPattern(Float64(lower_j),Float64(upper_j),Float64(lower_lande),Float64(upper_lande),
        groups[1]...,groups[2]...,groups[3]...)
end
"""The pattern of a line that does not split: one component of strength 1 at the centre in each group, so that the
line has η_I alone (a line without Landé factors, or a J pair the dipole rules do not connect)."""
unsplit_pattern(lower_j,upper_j)=ZeemanPattern(Float64(lower_j),Float64(upper_j),0.0,0.0,[1.0],[0.0],[1.0],[0.0],[1.0],[0.0])
effective_lande(p::ZeemanPattern)=effective_lande(p.lower_j,p.lower_lande,p.upper_j,p.upper_lande)

"""e / (4π mₑ c) [m⁻¹ T⁻¹]: the Larmor shift Δλ_B = this λ₀² B, with λ₀ in m and B in T."""
const LARMOR_COEFFICIENT=1.602176634e-19/(4pi*9.1093837015e-31*299792458.0)
