# The polarized formal solution: (I, Q, U, V) along a ray, with the propagation matrix K and emission vector ε of the
# lines (PolarizedOpacity.jl) on top of the scalar χ and η of the continuum and the unsplit lines. Dividing by χ_I,
#
#   dI/dτ = I - S_eff,   S_eff = ε/χ_I - K' I,   K' = K/χ_I - 1 (zero diagonal),
#
# with τ along the ray away from the observer. DELO-linear (Rees, Murphy & Durrant 1989; Muspel's `stokes` branch) takes
# S_eff linear in τ over each step, with `ScalarFormalSolver`'s weights, so that
#
#   (1 + w3 K'_k) I_k = (w1 - w2 K'_{k+1}) I_{k+1} + w2 S_{k+1} + w3 S_k.
#
# Its sub-steps are the scalar solver's (`_substeps`): χ_I and ε_I log-linear, the reduced terms K' and ε_{Q,U,V}/χ_I
# linear in between. Without polarization every step is the scalar one operation for operation, so I is bit for bit
# `ScalarFormalSolver`'s. DELO-Bezier (below) is the higher-order alternative (fourth order on smooth columns,
# test/stokes_solver.jl). The functions are generic over `Real`: the
# JVP comes through dual numbers.

"""The Stokes solvers by their configuration name."""
const STOKES_SOLVERS=Dict("delo-linear"=>DELOLinearSolver(),"delo-bezier"=>DELOBezierSolver())
"""The Stokes solver configured as `name` (`STOKES_SOLVERS`)."""
function stokes_solver(name::AbstractString)
    key=lowercase(strip(name))
    haskey(STOKES_SOLVERS,key) || throw(ArgumentError("unknown Stokes solver \"$name\"; known: $(join(sort!(collect(keys(STOKES_SOLVERS))),", "))"))
    STOKES_SOLVERS[key]
end

# A Zeeman line in a scalar (Stokes I) solution, or in a column without a magnetic field, is its field-free line.
@inline _add_opacity!(chi,eta,model::ZeemanLine,wavelength,atmosphere,x,y,populations,work)=
    _add_opacity!(chi,eta,model.model,wavelength,atmosphere,x,y,populations,work)

"""The reduced propagation terms (η_Q, η_U, η_V, ρ_Q, ρ_U, ρ_V)/χ_I of level k and wavelength l."""
@inline function _reduced_matrix(P,k,l,c)
    @inbounds (P[ETA_Q,k,l]/c,P[ETA_U,k,l]/c,P[ETA_V,k,l]/c,P[RHO_Q,k,l]/c,P[RHO_U,k,l]/c,P[RHO_V,k,l]/c)
end
"""The reduced emission (ε_Q, ε_U, ε_V)/χ_I of level k and wavelength l."""
@inline _reduced_emission(P,k,l,c)=@inbounds (P[EPS_Q,k,l]/c,P[EPS_U,k,l]/c,P[EPS_V,k,l]/c)
@inline _lerp(a::Tuple,b::Tuple,t)=map((x,y)->(1-t)*x+t*y,a,b)

"""K' I for the reduced terms K = (kQ, kU, kV, rQ, rU, rV)."""
@inline function _reduced_product((kQ,kU,kV,rQ,rU,rV),(i,q,u,v))
    (kQ*q+kU*u+kV*v,kQ*i+rV*u-rU*v,kU*i-rV*q+rQ*v,kV*i+rU*q-rQ*u)
end

"""Solution x of (1 + a K') x = r. Gaussian elimination without pivoting: the leading minors of 1 + a K' are positive
for a propagation matrix (|η_{Q,U,V}| <= η_I) and a <= 1. At K' = 0 it returns r itself, exactly."""
@inline function _propagation_solve(a,(kQ,kU,kV,rQ,rU,rV),(r1,r2,r3,r4))
    aQ=a*kQ; aU=a*kU; aV=a*kV; bQ=a*rQ; bU=a*rU; bV=a*rV
    # column 1 (pivot 1)
    m22=1-aQ*aQ; m23=bV-aQ*aU; m24=-bU-aQ*aV; s2=r2-aQ*r1
    m32=-bV-aU*aQ; m33=1-aU*aU; m34=bQ-aU*aV; s3=r3-aU*r1
    m42=bU-aV*aQ; m43=-bQ-aV*aU; m44=1-aV*aV; s4=r4-aV*r1
    # column 2
    f3=m32/m22; m33-=f3*m23; m34-=f3*m24; s3-=f3*s2
    f4=m42/m22; m43-=f4*m23; m44-=f4*m24; s4-=f4*s2
    # column 3
    f=m43/m33; m44-=f*m34; s4-=f*s3
    x4=s4/m44; x3=(s3-m34*x4)/m33; x2=(s2-m23*x3-m24*x4)/m22
    (r1-aQ*x2-aU*x3-aV*x4,x2,x3,x4)
end

"""One DELO-linear step: the right-hand side (w1 - w2 K'_up) I + w2 S_up + w3 S_dn, then the solve with 1 + w3 K'_dn. For
I it adds in `ScalarFormalSolver`'s order."""
@inline function _delo_step((w1,w2,w3),I,Kup,Sup,Kdn,Sdn)
    KI=_reduced_product(Kup,I)
    rhs=map((i,ki,su,sd)->w1*i-w2*ki+w2*su+w3*sd,I,KI,Sup,Sdn)
    _propagation_solve(w3,Kdn,rhs)
end

"""
    formal_solve_stokes!(out, solver, χ, η, P, z; incident=nothing) -> out

(I, Q, U, V) emerging at point 1 into `out[l, 1:4]` (nλ x 4), from the scalar opacity and emissivity `χ`, `η` (nz x nλ:
the continuum and the unsplit lines) and the polarized line terms `P` (`polarized_opacity`, `POLARIZED_TERMS` x nz x
>= nλ), along the path `z` from the bottom point `nz` to the top point 1. The intensity entering at `nz` is the solution
for an infinitely deep medium of the bottom point's K and ε, (1 + K')⁻¹ ε/χ_I (`incident = nothing`), or the
unpolarized constant `incident`; a constant has no derivative. Sub-steps, weights and the order of the scalar sums are
`formal_solve!`'s with `ScalarFormalSolver`.
"""
function formal_solve_stokes!(out,::DELOLinearSolver,χ,η,P,z;incident=nothing)
    nz,nλ=size(χ); length(z)==nz || throw(DimensionMismatch("z column length mismatch"))
    size(η)==(nz,nλ) || throw(DimensionMismatch("χ and η differ in shape"))
    size(P,1)==length(POLARIZED_TERMS) && size(P,2)==nz && size(P,3)>=nλ ||
        throw(DimensionMismatch("polarized opacity buffer is not terms × levels × wavelengths"))
    size(out,1)>=nλ && size(out,2)==4 || throw(DimensionMismatch("Stokes output is not wavelengths × 4"))
    @inbounds for l in 1:nλ
        cb=χ[nz,l]+P[ETA_I,nz,l]; eb=η[nz,l]+P[EPS_I,nz,l]
        K=_reduced_matrix(P,nz,l,cb); E=_reduced_emission(P,nz,l,cb)
        source=(eb/cb,E...)
        I=incident===nothing ? _propagation_solve(one(cb),K,source) :
            (oftype(source[1],incident),zero(source[1]),zero(source[1]),zero(source[1]))
        for k in nz-1:-1:1
            ca=cb; ea=eb; Ka=K; Ea=E
            cb=χ[k,l]+P[ETA_I,k,l]; eb=η[k,l]+P[EPS_I,k,l]
            Kb=_reduced_matrix(P,k,l,cb); Eb=_reduced_emission(P,k,l,cb)
            m=_substeps(ca,cb,ea,eb)
            h=abs(z[k+1]-z[k])/m; chi_prev=ca
            for q in 1:m
                c=_substep_value(ca,cb,q,m); e=_substep_value(ea,eb,q,m)
                if q==m
                    Kq=Kb; Eq=Eb
                else
                    t=oftype(c,q/m); Kq=_lerp(Ka,Kb,t); Eq=_lerp(Ea,Eb,t)
                end
                next_source=(e/c,Eq...)
                I=_delo_step(_formal_weights(h*(chi_prev+c)/2),I,K,source,Kq,next_source)
                source=next_source; K=Kq; chi_prev=c
            end
            K=Kb; E=Eb
        end
        out[l,1],out[l,2],out[l,3],out[l,4]=I
    end
    out
end

# ---------------------------------------------------------------------------
# DELO-Bezier
# ---------------------------------------------------------------------------
#
# de la Cruz Rodríguez & Piskunov (2013), as RH's bezier_1D.c builds it: over the step from the upwind point u to the
# point 0, S_eff = S - K'I is a cubic Bezier in τ whose control points come from its derivative at each end, with dI/dx
# from the transfer equation itself (x the optical path toward the observer). With the integration coefficients
# ε, α, β, γ, θ of the end points and control points (`_bezier3_coefficients`) and d = Δτ/3,
#
#   [1 + (β + θ + θd) K'_0 + θd K'_0² - θd K̇'_0] I_0 = ε I_u + (γd - γ - α) K'_u I_u + γd K'_u² I_u - γd K̇'_u I_u
#        + (α + γ) S_u - γd K'_u S_u + (β + θ) S_0 + θd K'_0 S_0 + γd Ṡ_u - θd Ṡ_0,
#
# dots the derivatives along x. Each control point takes its own end's derivative: RH's code pairs the source
# derivatives with the other end and flips the sign of K̇'_0, which is first order where K' varies. Derivatives:
# Steffen's (1990) monotone one at interior points, term by term, one-sided at the two ends; Δτ the integral of a cubic
# Bezier of χ_I along the path with Steffen derivatives in path length. No sub-steps: the scheme stays monotone through
# jumps. The limiter keeps the control points within their neighbours on uneven steps (a centred derivative overshoots
# on a coarse spherical ray by 70 times DELO-linear's difference); its price is a kink where a term's slopes change
# sign, at zero field for every polarized term (the derivative there is the zero branch's, not the directional one; the
# term-by-term limiting also depends slightly on the Q/U frame). Order on smooth columns: test/stokes_solver.jl.

"""Taylor coefficients (x⁰ … x¹⁷) of (p(x) + q(x) e^(-x)) / x³ for the polynomial coefficients `p` and `q` (x⁰ first),
exact in rationals: the Bezier coefficients for x <= 1, where the closed forms lose up to 5 digits to cancellation (at
x = 0.1); the truncation is below 10⁻¹⁸ there, and above 1 the closed forms lose under 1.5 digits."""
function _bezier_series(p,q)
    n=18; c=zeros(Rational{BigInt},n+4)
    for (i,v) in enumerate(p); c[i]+=v; end
    for (j,v) in enumerate(q), m in 0:n+4-j
        c[j+m]+=v*(-1)^m//factorial(big(m))
    end
    all(iszero,c[1:3]) || error("not divisible by x³")
    ntuple(i->Float64(c[i+3]),n)
end
const _BEZIER_ALPHA_SERIES=_bezier_series((6,),(-6,-6,-3,-1))
const _BEZIER_BETA_SERIES=_bezier_series((-6,6,-3,1),(6,))
const _BEZIER_GAMMA_SERIES=_bezier_series((-18,6),(18,12,3))
const _BEZIER_THETA_SERIES=_bezier_series((18,-12,3),(-18,-6))

"""p[1] + x p[2] + ... by Horner's rule without fused multiply-adds (`evalpoly` fuses them for floats, not for dual
numbers), so that a solution in dual numbers has the float solution's values bit for bit. The coefficients are
converted to x's precision (a Float32 solve stays Float32; dual numbers keep their partials)."""
@inline _horner(x,p::NTuple{N}) where N=(acc=oftype(x,p[N]); for i in N-1:-1:1; acc=acc*x+oftype(x,p[i]); end; acc)

"""Integration coefficients of a cubic Bezier source over a step Δτ = `x`: ε = e^(-x) for the incoming intensity,
α and β for the upwind and downwind end points, γ and θ for the control points next to them (each x/4 for small x)."""
@inline function _bezier3_coefficients(x)
    ε=exp(-x)
    x<=1 && return ε,_horner(x,_BEZIER_ALPHA_SERIES),_horner(x,_BEZIER_BETA_SERIES),
        _horner(x,_BEZIER_GAMMA_SERIES),_horner(x,_BEZIER_THETA_SERIES)
    x2=x*x; x3=x2*x
    α=(6-(6+6x+3x2+x3)*ε)/x3; β=(-6+6x-3x2+x3+6ε)/x3
    γ=(-18+6x+(18+12x+3x2)*ε)/x3; θ=(18-12x+3x2-(18+6x)*ε)/x3
    ε,α,β,γ,θ
end

@inline _sgn(x)=x>0 ? 1 : x<0 ? -1 : 0
"""The branch of Steffen's derivative for the slopes `su`, `sd` and their weighted mean `w`: 0 (an extremum: zero),
1 (2 s_u), 2 (2 s_d) or 3 (w). Chosen on primal values (dual numbers compare by them), shared by the forward solution and
its pullback (`_steffen_vjp`)."""
@inline function _steffen_branch(su,sd,w)
    _sgn(su)+_sgn(sd)==0 && return 0
    au=abs(su); ad=abs(sd); aw=abs(w)/2
    au<=ad && au<=aw && return 1
    ad<=aw && return 2
    3
end
"""Steffen's (1990) derivative at the middle of three points (`yu` upwind, `y0`, `yd` downwind) spaced `hu` and `hd`:
the slope of the monotone cubic, 0 at an extremum. Its value is one of 0, 2 s_u, 2 s_d and the weighted mean w of the
two slopes (`_steffen_branch`); dual numbers differentiate the branch taken."""
@inline function _steffen(hu,hd,yu,y0,yd)
    su=(y0-yu)/hu; sd=(yd-y0)/hd; w=(su*hd+sd*hu)/(hu+hd)   # w first: its type is every branch's
    branch=_steffen_branch(su,sd,w)
    branch==0 ? zero(w) : branch==1 ? oftype(w,2su) : branch==2 ? oftype(w,2sd) : w
end
@inline _steffen(hu,hd,yu::Tuple,y0::Tuple,yd::Tuple)=map((a,b,c)->_steffen(hu,hd,a,b,c),yu,y0,yd)
@inline _slope(h,ya::Tuple,yb::Tuple)=map((a,b)->(b-a)/h,ya,yb)

"""Δτ over a step of path length `h` from a to b: the integral of the cubic Bezier of χ with slopes `da`, `db` along it."""
@inline _bezier_dtau(h,ca,cb,da,db)=h/4*(2ca+2cb+h/3*(da-db))

"""The input contract of DELO-Bezier's path: strictly monotone (no repeated points: the steps, the slopes of χ_I and the
derivatives in τ divide by the step lengths). Ray builders merge coincident samples; a column has strictly decreasing
heights. The same check guards the forward solution, its tangent and its pullback. A χ_I that is not positive (no
continuum) gives no finite S and K' at all: the solution is then not finite, and the objective rejects the trial."""
function _bezier_path_contract(z)
    @inbounds for k in 1:length(z)-1
        z[k+1]!=z[k] || throw(ArgumentError("DELO-Bezier needs distinct path points; points $k and $(k+1) coincide"))
    end
    nothing
end

"""χ_I, the source vector (ε_I/χ_I, ε_{Q,U,V}/χ_I) and the reduced terms K' of point k at wavelength l."""
@inline function _bezier_point(χ,η,P,k,l)
    c=χ[k,l]+P[ETA_I,k,l]
    c,((η[k,l]+P[EPS_I,k,l])/c,_reduced_emission(P,k,l,c)...),_reduced_matrix(P,k,l,c)
end

"""Solution x of the 4 x 4 system A x = r (A row-major as 16 numbers), Gaussian elimination with partial pivoting:
the DELO-Bezier matrix is not of the propagation form `_propagation_solve` relies on."""
@inline _solve4(A::NTuple{16},r::NTuple{4})=_solve4_rows(((A[1],A[2],A[3],A[4]),(A[5],A[6],A[7],A[8]),(A[9],A[10],A[11],A[12]),
    (A[13],A[14],A[15],A[16])),r)
@inline function _solve4_rows(rows,b)
    r1,r2,r3,r4=rows; b1,b2,b3,b4=b
    p=_argmax_abs4(r1[1],r2[1],r3[1],r4[1])
    if p==2; r1,r2=r2,r1; b1,b2=b2,b1 elseif p==3; r1,r3=r3,r1; b1,b3=b3,b1 elseif p==4; r1,r4=r4,r1; b1,b4=b4,b1 end
    f2=r2[1]/r1[1]; f3=r3[1]/r1[1]; f4=r4[1]/r1[1]
    s2=(r2[2]-f2*r1[2],r2[3]-f2*r1[3],r2[4]-f2*r1[4]); c2=b2-f2*b1
    s3=(r3[2]-f3*r1[2],r3[3]-f3*r1[3],r3[4]-f3*r1[4]); c3=b3-f3*b1
    s4=(r4[2]-f4*r1[2],r4[3]-f4*r1[3],r4[4]-f4*r1[4]); c4=b4-f4*b1
    q=_argmax_abs3(s2[1],s3[1],s4[1])
    if q==2; s2,s3=s3,s2; c2,c3=c3,c2 elseif q==3; s2,s4=s4,s2; c2,c4=c4,c2 end
    g3=s3[1]/s2[1]; g4=s4[1]/s2[1]
    t3=(s3[2]-g3*s2[2],s3[3]-g3*s2[3]); d3=c3-g3*c2
    t4=(s4[2]-g4*s2[2],s4[3]-g4*s2[3]); d4=c4-g4*c2
    if abs(t4[1])>abs(t3[1]); t3,t4=t4,t3; d3,d4=d4,d3 end
    h=t4[1]/t3[1]
    x4=(d4-h*d3)/(t4[2]-h*t3[2])
    x3=(d3-t3[2]*x4)/t3[1]
    x2=(c2-s2[2]*x3-s2[3]*x4)/s2[1]
    x1=(b1-r1[2]*x2-r1[3]*x3-r1[4]*x4)/r1[1]
    (x1,x2,x3,x4)
end
@inline _argmax_abs4(a,b,c,d)=(i=1; m=abs(a); abs(b)>m && (i=2; m=abs(b)); abs(c)>m && (i=3; m=abs(c)); abs(d)>m && (i=4); i)
@inline _argmax_abs3(a,b,c)=(i=1; m=abs(a); abs(b)>m && (i=2; m=abs(b)); abs(c)>m && (i=3); i)

"""The DELO-Bezier matrix 1 + a K' + b (K'² - K̇') of the downwind point (row-major). K'² written out from the reduced
terms (the rows of `_reduced_product` squared)."""
@inline function _bezier_matrix(a,b,(kQ,kU,kV,rQ,rU,rV),(dQ,dU,dV,eQ,eU,eV))
    o=one(a)
    # K'² of the rows of `_reduced_product` (row-major)
    s11=kQ*kQ+kU*kU+kV*kV; s12=kV*rU-kU*rV; s13=kQ*rV-kV*rQ; s14=kU*rQ-kQ*rU
    s21=kU*rV-kV*rU; s22=kQ*kQ-rV*rV-rU*rU; s23=kQ*kU+rU*rQ; s24=kQ*kV+rV*rQ
    s31=kV*rQ-kQ*rV; s32=kU*kQ+rQ*rU; s33=kU*kU-rV*rV-rQ*rQ; s34=kU*kV+rV*rU
    s41=kQ*rU-kU*rQ; s42=kV*kQ+rQ*rV; s43=kV*kU+rU*rV; s44=kV*kV-rU*rU-rQ*rQ
    (o+b*s11,       a*kQ+b*(s12-dQ),  a*kU+b*(s13-dU),  a*kV+b*(s14-dV),
     a*kQ+b*(s21-dQ), o+b*s22,        a*rV+b*(s23-eV),  -a*rU+b*(s24+eU),
     a*kU+b*(s31-dU), -a*rV+b*(s32+eV), o+b*s33,        a*rQ+b*(s34-eQ),
     a*kV+b*(s41-dV), a*rU+b*(s42-eU), -a*rQ+b*(s43+eQ), o+b*s44)
end

"""One DELO-Bezier step from the upwind point u (Stokes vector `I`) to the point 0 over Δτ = `dt` (see above)."""
@inline function _bezier_step(dt,I,Ku,K0,dKu,dK0,Su,S0,dSu,dS0)
    ε,α,β,γ,θ=_bezier3_coefficients(dt); d=dt/3; g=γ*d; b=θ*d
    KuI=_reduced_product(Ku,I); KuKuI=_reduced_product(Ku,KuI); dKuI=_reduced_product(dKu,I)
    KuSu=_reduced_product(Ku,Su); K0S0=_reduced_product(K0,S0); cu=g-γ-α
    rhs=map((i,ki,kki,dki,ks,ds,su,s0,ks0,ds0)->ε*i+cu*ki+g*(kki-dki-ks+ds)+(α+γ)*su+(β+θ)*s0+b*(ks0-ds0),
        I,KuI,KuKuI,dKuI,KuSu,dSu,Su,S0,K0S0,dS0)
    _solve4(_bezier_matrix(β+θ+b,b,K0,dK0),rhs)
end

"""
    formal_solve_stokes!(out, ::DELOBezierSolver, χ, η, P, z; incident=nothing) -> out

Cubic DELO-Bezier along the path `z` from the bottom point `nz` to the top point 1 (arguments as for DELO-linear). The
intensity entering at `nz` is (1 + K')⁻¹ ε/χ_I, or the unpolarized constant `incident`. Derivatives of χ_I (in path
length), K' and S (in τ) are Steffen's at interior points and one-sided at `nz` and 1; the points are streamed, so
nothing is allocated.
"""
function formal_solve_stokes!(out,::DELOBezierSolver,χ,η,P,z;incident=nothing)
    nz,nλ=size(χ); length(z)==nz || throw(DimensionMismatch("z column length mismatch"))
    size(η)==(nz,nλ) || throw(DimensionMismatch("χ and η differ in shape"))
    size(P,1)==length(POLARIZED_TERMS) && size(P,2)==nz && size(P,3)>=nλ ||
        throw(DimensionMismatch("polarized opacity buffer is not terms × levels × wavelengths"))
    size(out,1)>=nλ && size(out,2)==4 || throw(DimensionMismatch("Stokes output is not wavelengths × 4"))
    nz>=2 || throw(ArgumentError("DELO-Bezier needs at least two points"))
    _bezier_path_contract(z)
    for l in 1:nλ
        cu,Su,Ku=_bezier_point(χ,η,P,nz,l); c0,S0,K0=_bezier_point(χ,η,P,nz-1,l)
        hu=abs(z[nz]-z[nz-1])
        chu=(c0-cu)/hu
        ch0=nz==2 ? chu : _steffen(hu,abs(z[nz-1]-z[nz-2]),cu,c0,χ[nz-2,l]+P[ETA_I,nz-2,l])
        Δu=_bezier_dtau(hu,cu,c0,chu,ch0)
        dKu=_slope(Δu,Ku,K0); dSu=_slope(Δu,Su,S0)
        I=incident===nothing ? _propagation_solve(one(cu),Ku,Su) : (oftype(cu,incident),zero(cu),zero(cu),zero(cu))
        for k in nz-1:-1:1
            if k>1
                cd,Sd,Kd=_bezier_point(χ,η,P,k-1,l); hd=abs(z[k]-z[k-1])
                chd=k==2 ? (cd-c0)/hd : _steffen(hd,abs(z[k-1]-z[k-2]),c0,cd,χ[k-2,l]+P[ETA_I,k-2,l])
                Δd=_bezier_dtau(hd,c0,cd,ch0,chd)
                dK0=_steffen(Δu,Δd,Ku,K0,Kd); dS0=_steffen(Δu,Δd,Su,S0,Sd)
            else
                dK0=_slope(Δu,Ku,K0); dS0=_slope(Δu,Su,S0)
            end
            I=_bezier_step(Δu,I,Ku,K0,dKu,dK0,Su,S0,dSu,dS0)
            k>1 || break
            Ku,Su,dKu,dSu=K0,S0,dK0,dS0; K0,S0,c0=Kd,Sd,cd; ch0=chd; Δu=Δd
        end
        out[l,1],out[l,2],out[l,3],out[l,4]=I
    end
    out
end

"""`formal_column!` for Stokes: the native-axis weight scales the polarized terms as it does χ and η."""
function formal_column_stokes!(out,solver::AbstractStokesSolver,chi,eta,P,atmosphere,x,y,work::ColumnWorkspace)
    _axis_integration(atmosphere) ||
        return formal_solve_stokes!(out,solver,chi,eta,P,_geometric_path!(work.path,atmosphere,x,y))
    coordinate=_axis_coordinate!(work.coordinate,atmosphere,x,y)
    weight=_axis_weight!(work.weight,atmosphere,x,y)
    chi.*=weight; eta.*=weight
    @inbounds for l in axes(chi,2), k in axes(chi,1), j in axes(P,1)
        P[j,k,l]*=weight[k]
    end
    formal_solve_stokes!(out,solver,chi,eta,P,coordinate)
end

"""The Stokes buffers of a synthesis workspace for `nz` levels and `nλ` wavelengths (allocated once per size)."""
function _stokes_buffers!(work::SynthesisCache{T},nz,nλ) where T
    size(work.polarized,2)==nz && size(work.polarized,3)>=nλ ||
        (work.polarized=zeros(T,length(POLARIZED_TERMS),nz,max(nλ,size(work.extinction,2))))
    length(work.field)==nz || resize!(work.field,nz)
    size(work.stokes,1)>=nλ || (work.stokes=zeros(T,max(nλ,size(work.extinction,2)),4))
    work
end

"""Contributor opacities and the Stokes formal solution of column (x, y) into `stokes` (nλ x 4). The Zeeman lines add
their polarized terms when the atmosphere has a magnetic field (`field` holds it on the column), their field-free
opacity otherwise. `contributors` is a tuple (`Tuple(model.contributors)`): each opacity call is then compiled for its
model, and nothing is allocated (a loop over the abstract vector boxes the buffers at every call)."""
function _stokes_column!(stokes,solver,contributors::Tuple,chi,eta,P,field,wavelength,atmosphere,x,y,populations,work)
    fill!(chi,zero(eltype(chi))); fill!(eta,zero(eltype(eta))); fill!(P,zero(eltype(P)))
    magnetic=atmosphere.magnetic_field!==nothing
    magnetic && ray_field!(field,atmosphere,x,y)
    _add_stokes_opacities!(chi,eta,P,contributors,magnetic,wavelength,atmosphere,x,y,populations,field,work)
    formal_column_stokes!(stokes,solver,chi,eta,P,atmosphere,x,y,work)
end
@inline _add_stokes_opacities!(chi,eta,P,::Tuple{},magnetic,wavelength,atmosphere,x,y,populations,field,work)=nothing
@inline function _add_stokes_opacities!(chi,eta,P,contributors::Tuple,magnetic,wavelength,atmosphere,x,y,populations,field,work)
    c=first(contributors); p=c.populations===nothing ? populations : c.populations
    _add_stokes_opacity!(chi,eta,P,c.model,magnetic,wavelength,atmosphere,x,y,p,field,work)
    _add_stokes_opacities!(chi,eta,P,Base.tail(contributors),magnetic,wavelength,atmosphere,x,y,populations,field,work)
end
@inline _add_stokes_opacity!(chi,eta,P,model,magnetic,wavelength,atmosphere,x,y,populations,field,work)=
    _add_opacity!(chi,eta,model,wavelength,atmosphere,x,y,populations,work)
@inline _add_stokes_opacity!(chi,eta,P,model::ZeemanLine,magnetic,wavelength,atmosphere,x,y,populations,field,work)=
    magnetic ? add_polarized_opacity!(P,model,wavelength,atmosphere,x,y,populations,field;work) :
               _add_opacity!(chi,eta,model,wavelength,atmosphere,x,y,populations,work)

"""The cube's Stokes components (`stokes`, in I, Q, U, V order) of every column."""
function _synthesize_mixed!(data,wavelength,model::MixedIntensitySynthesizer{<:AbstractStokesSolver},atmosphere,
                            populations,threaded;label="wavelengths=$(length(wavelength))",stokes=(:I,))
    nx,ny=size(data,3),size(data,4); nλ=length(wavelength); ncolumns=nx*ny; nz=size(atmosphere.temperature,1)
    size(data,1)==nλ || throw(DimensionMismatch("spectral slice and wavelength grid differ"))
    size(data,2)==length(stokes) || throw(DimensionMismatch("Stokes axis and components differ"))
    index=map(s->findfirst(==(s),VALID_STOKES),stokes)
    foreach(w->_stokes_buffers!(w,nz,nλ),threaded.workspaces)
    progress=Progress(ncolumns;desc="Synthesis $label (rank-0 slab) ",dt=10,output=stdout,
                      enabled=SYNTHESIS_PROGRESS[])
    _stokes_columns!(data,index,model.solver,Tuple(model.contributors),wavelength,atmosphere,populations,threaded,progress)
    finish!(progress)
    data
end
function _stokes_columns!(data,index,solver,contributors,wavelength,atmosphere,populations,threaded,progress)
    nx,ny=size(data,3),size(data,4); nλ=length(wavelength)
    Threads.@threads :static for column in 1:nx*ny
        x=(column-1)%nx+1; y=(column-1)÷nx+1
        work=threaded.workspaces[Threads.threadid()]
        out=@view(work.stokes[1:nλ,:])
        _stokes_column!(out,solver,contributors,@view(work.extinction[:,1:nλ]),@view(work.emissivity[:,1:nλ]),
            @view(work.polarized[:,:,1:nλ]),work.field,wavelength,atmosphere,x,y,populations,work.column)
        for (i,s) in enumerate(index), l in 1:nλ
            data[l,i,x,y]=out[l,s]
        end
        next!(progress)
    end
end
