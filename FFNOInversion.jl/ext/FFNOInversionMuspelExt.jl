module FFNOInversionMuspelExt

using FFNOInversion
using Muspel
include("MuspelDifferentials.jl")
FFNOInversion.supports_analytic_derivatives(::MuspelLineOpacityModel)=true
FFNOInversion.supports_analytic_derivatives(::MuspelContinuumModel)=true

const _CONTINUUM_ATOMS=("Al.yaml","C.yaml","Ca.yaml","Fe.yaml","H_6.yaml","He.yaml","KI.yaml","Mg.yaml","N.yaml","Na.yaml","NiI.yaml","O.yaml","S.yaml","Si.yaml")
const _CONTINUUM_TABLES=Ref{Any}(nothing)
const _CONTINUUM_LOG10_T=(3.2,7.5)      # the fixed (log10 T [K], log10 nₑ [m⁻³]) range of every continuum interpolator
const _CONTINUUM_LOG10_NE=(8.0,24.0)

"""Muspel's continuum interpolator at `λ_nm` on one fixed (T, nₑ) range, so that it does not depend on the rank's slab or on an inversion's
trial temperatures. The atoms are read once."""
function _continuum_itp(λ_nm)
    if _CONTINUUM_TABLES[]===nothing
        atoms=Vector{Muspel.AtomicModel}(undef,length(_CONTINUUM_ATOMS))
        for (i,name) in enumerate(_CONTINUUM_ATOMS); atoms[i]=Muspel.read_atom(joinpath(Muspel.AtomicData.get_atom_dir(),name)); end
        _CONTINUUM_TABLES[]=(atoms,Muspel.get_atoms_bf_interpolant(atoms))
    end
    atoms,interpolants=_CONTINUUM_TABLES[]
    Muspel.create_σ_itp_NLTE(Float64(λ_nm),LinRange(_CONTINUUM_LOG10_T...,216),LinRange(_CONTINUUM_LOG10_NE...,161),atoms,interpolants)
end

FFNOInversion.build_muspel_continuum_model(λ_nm;eos=nothing)=FFNOInversion.MuspelContinuumModel(_continuum_itp(λ_nm),eos)

FFNOInversion._uses_column_work(::FFNOInversion.MuspelContinuumModel)=true
FFNOInversion._uses_column_work(::MuspelLineOpacityModel)=true

"""Float64 copies of column (x, y)'s temperature and pressure: in the workspace, or new arrays without one."""
function _column_tp(atmosphere,x,y,work)
    work===nothing && return Float64.(atmosphere.temperature[:,x,y]),Float64.(atmosphere.pgas[:,x,y])
    @views work.temp.=atmosphere.temperature[:,x,y]; @views work.pgas.=atmosphere.pgas[:,x,y]
    work.temp,work.pgas
end
"""Neutral H and protons of column (x, y) from the EOS at its (T, P): into the workspace (the values kept for the column
when its (T, P) are unchanged, `column_neutral_hydrogen!`), or new arrays without one."""
function _eos_hydrogen(state,atmosphere,x,y,temp,pgas,work)
    work===nothing && return FFNOInversion.eos_neutral_hydrogen!(zeros(length(temp)),state,temp,pgas),FFNOInversion.eos_protons(state,temp,pgas)
    FFNOInversion.column_neutral_hydrogen!(work.neutral,state,atmosphere,x,y,temp,pgas;lower=work.lower),
        FFNOInversion.column_protons!(work.protons,state,atmosphere,x,y,temp,pgas,work)
end

"""Neutral H and protons of column (x, y): the atmosphere's when given, otherwise the EOS's at (T, P)."""
function _continuum_hydrogen(model,atmosphere,x,y,work=nothing)
    atmosphere.h_neutral!==nothing && return @view(atmosphere.h_neutral[:,x,y]),@view(atmosphere.h_proton[:,x,y])
    model.eos===nothing && throw(ArgumentError("the Muspel continuum needs the EOS, or an atmosphere with given hydrogen"))
    temp,pgas=_column_tp(atmosphere,x,y,work)
    _eos_hydrogen(model.eos,atmosphere,x,y,temp,pgas,work)
end

function FFNOInversion.add_opacity_emissivity!(chi,eta,model::FFNOInversion.MuspelContinuumModel,wavelength,atmosphere,x,y,populations;work=nothing)
    neutral,protons=_continuum_hydrogen(model,atmosphere,x,y,work)
    nz=size(chi,1)
    if work!==nothing && length(work.xna)>=nz && length(work.xne)>=nz
        # α and T of the column into the work vectors (the EOS above is done with them), then wavelength by wavelength:
        # chi is depth-fastest, and the Planck function's λ factors are computed once per wavelength
        alpha=work.xna; temp=work.xne
        @inbounds for k in 1:nz
            t=Float64(atmosphere.temperature[k,x,y]); temp[k]=t
            alpha[k]=Muspel.α_cont(model.continuum,t,Float64(atmosphere.ne[k,x,y]),Float64(neutral[k]),Float64(protons[k]))
        end
        @inbounds for l in eachindex(wavelength)
            f=FFNOInversion._planck_factors(wavelength[l])
            for k in 1:nz
                chi[k,l]+=alpha[k]; eta[k,l]+=alpha[k]*FFNOInversion._source_planck(f,temp[k])
            end
        end
        return
    end
    @inbounds for k in axes(chi,1)
        temp=Float64(atmosphere.temperature[k,x,y])
        alpha=Muspel.α_cont(model.continuum,temp,Float64(atmosphere.ne[k,x,y]),Float64(neutral[k]),Float64(protons[k]))
        for l in eachindex(wavelength)
            chi[k,l]+=alpha; eta[k,l]+=alpha*FFNOInversion.source_planck(wavelength[l],temp)
        end
    end
end

"""Adjoint of the continuum, local in depth: α(T, nₑ, n_H, n_p) with n_H, n_p from the EOS at (T, P), and the Planck function in T. Forward only for given hydrogen."""
function FFNOInversion.add_opacity_emissivity_vjp!(atmosphere_bar,population_bar,population_lookup,chi_bar,eta_bar,
        model::FFNOInversion.MuspelContinuumModel,wavelength,atmosphere,x,y,populations;work=nothing)
    atmosphere.h_neutral===nothing || throw(ArgumentError("a given atmosphere is forward only: its continuum has no adjoint"))
    state=model.eos
    temp,pgas=_column_tp(atmosphere,x,y,work)
    neutral,protons=_eos_hydrogen(state,atmosphere,x,y,temp,pgas,work)
    hdiff=work===nothing ? nothing : FFNOInversion.column_hydrogen_differentials(state,atmosphere,x,y,temp,pgas)
    @inbounds for k in axes(chi_bar,1)
        t=temp[k]; ne=Float64(atmosphere.ne[k,x,y])
        h=hdiff===nothing ? FFNOInversion.hydrogen_differential(state,t,pgas[k]) : hdiff[k]
        isapprox(h[1],neutral[k];rtol=1e-8) && isapprox(h[4],protons[k];rtol=1e-8) ||
            error("analytic hydrogen backend differs from the active EOS")
        values=(t,ne,h[1],h[4])
        td,nd,hd,pd=ntuple(i->FFNOInversion._seed(values[i],Val(4),i),Val(4))
        alpha=_continuum_differential(model.continuum,td,nd,hd,pd)
        # a loop in sum's order, not a generator (allocated at every level)
        first_l=firstindex(wavelength)
        result=chi_bar[k,first_l]*alpha+eta_bar[k,first_l]*alpha*FFNOInversion.source_planck(wavelength[first_l],td)
        for l in first_l+1:lastindex(wavelength)
            result+=chi_bar[k,l]*alpha+eta_bar[k,l]*alpha*FFNOInversion.source_planck(wavelength[l],td)
        end
        dt,dn,dh,dp=result.partials
        atmosphere_bar.temperature[k,x,y]+=dt+dh*h[2]+dp*h[5]
        atmosphere_bar.ne[k,x,y]+=dn
        atmosphere_bar.pgas[k,x,y]+=dh*h[3]+dp*h[6]
    end
    atmosphere_bar
end

"""χ₅₀₀ of a given atmosphere: Muspel's continuum at 500 nm from T, nₑ, neutral H and protons."""
function FFNOInversion.given_chi500(temperature,ne,neutral,protons)
    nz,nx,ny=size(temperature); continuum=_continuum_itp(500)
    [Muspel.α_cont(continuum,Float64(temperature[k,x,y]),Float64(ne[k,x,y]),Float64(neutral[k,x,y]),Float64(protons[k,x,y]))
        for k in 1:nz,x in 1:nx,y in 1:ny]
end

# χ₅₀₀ with a prescribed nₑ and its partials at fixed P (the representation in Thermodynamics.jl): α(T, nₑ, n_HI, n_p) and
# its differential (`_continuum_differential`), with n_HI, n_p and their (T, P) partials from the hydrogen state
# (`hydrogen_differential`). χ itself is `Muspel.α_cont`, the value `given_chi500` gives, bit for bit.
_chi500_native(state::FFNOInversion.WittmannKuruczState)=FFNOInversion._native_hydrogen_differential(state)
_chi500_native(state)=nothing
@inline _chi500_hydrogen_ok(state::FFNOInversion.NLTEHydrogenState,t,p)=FFNOInversion.WittBifrostEOS.in_table(state.table,log(t),log(p))
@inline _chi500_hydrogen_ok(state,t,p)=true

"""χ₅₀₀ and its partials at fixed P at one point: (χ, χ_T|P, χ_P|T, χ_nₑ, status code)."""
@inline function _chi500_point(itp,state,native,t::Float64,p::Float64,ne::Float64)
    nan=(NaN,NaN,NaN,NaN)
    (isfinite(t) && isfinite(p) && t>0 && p>0) || return nan...,FFNOInversion.CHI500_HYDROGEN_FAILED
    (isfinite(ne) && ne>0 && _CONTINUUM_LOG10_T[1]<=log10(t)<=_CONTINUUM_LOG10_T[2] &&
        _CONTINUUM_LOG10_NE[1]<=log10(ne)<=_CONTINUUM_LOG10_NE[2]) || return nan...,FFNOInversion.CHI500_OUT_OF_RANGE
    _chi500_hydrogen_ok(state,t,p) || return nan...,FFNOInversion.CHI500_HYDROGEN_FAILED
    h=FFNOInversion.hydrogen_differential(state,t,p;native=native)
    (all(isfinite,h) && h[1]>=0 && h[4]>=0) || return nan...,FFNOInversion.CHI500_HYDROGEN_FAILED
    values=(t,ne,h[1],h[4])
    td,nd,hd,pd=ntuple(i->FFNOInversion._seed(values[i],Val(4),i),Val(4))
    a_t,a_ne,a_hi,a_hp=_continuum_differential(itp,td,nd,hd,pd).partials
    chi=Muspel.α_cont(itp,t,ne,h[1],h[4])
    chi,a_t+a_hi*h[2]+a_hp*h[5],a_hi*h[3]+a_hp*h[6],a_ne,FFNOInversion.CHI500_OK
end

function _chi500_column!(chi,cw,itp,state,native,T,P,ne,x,y,with_ne)
    @inbounds for k in axes(cw.chi_T,1)
        c,cT,cP,cn,code=_chi500_point(itp,state,native,Float64(T[k,x,y]),Float64(P[k,x,y]),Float64(ne[k,x,y]))
        chi[k,x,y]=c; cw.chi_T[k,x,y]=cT; cw.chi_P[k,x,y]=cP; cw.status[k,x,y]=code
        with_ne && (cw.chi_ne[k,x,y]=cn)
    end
    nothing
end

function FFNOInversion.chi500_continuum!(chi::AbstractArray{<:Real,3},cw::FFNOInversion.Chi500Workspace,model::FFNOInversion.MuspelContinuumModel,
        T::AbstractArray{<:Real,3},P::AbstractArray{<:Real,3},ne::AbstractArray{<:Real,3})
    size(chi)==size(T)==size(P)==size(ne)==size(cw.chi_T) || throw(DimensionMismatch(
        "χ $(size(chi)), T $(size(T)), P $(size(P)), nₑ $(size(ne)), workspace $(size(cw.chi_T))"))
    itp=model.continuum; state=model.eos
    itp isa Muspel.ExtinctionItpNLTE && itp.λ==500 || throw(ArgumentError("χ₅₀₀ needs the Muspel continuum at 500 nm (build_muspel_continuum_model(500; eos))"))
    state===nothing && throw(ArgumentError("χ₅₀₀ with a prescribed nₑ needs the hydrogen state: build_muspel_continuum_model(500; eos = state)"))
    native=_chi500_native(state); with_ne=FFNOInversion.has_ne_partial(cw); _,nx,ny=size(chi); n=nx*ny
    if Threads.nthreads()==1 || n==1
        for c in 1:n; _chi500_column!(chi,cw,itp,state,native,T,P,ne,(c-1)%nx+1,(c-1)÷nx+1,with_ne); end
    else
        Threads.@threads :static for c in 1:n
            _chi500_column!(chi,cw,itp,state,native,T,P,ne,(c-1)%nx+1,(c-1)÷nx+1,with_ne)
        end
    end
    FFNOInversion._chi500_counts(cw.status)
end

"""The Voigt and Faraday-Voigt functions H(a, v) + i F(a, v) = erfcx(a - iv) on a table, with the exact values outside
its (a, v) range.

`Muspel.create_voigt_itp` interpolates linearly, and extrapolates linearly too, which goes negative for damping above
the table (a > 10): van der Waals broadening in an HSE-collapsed column (n_H ~ 1e25 m^-3) then made the Ca 8542 line
opacity about -1e3 m^-1 and the formal solution grow without bound. Linear in v, on its 0.2 Doppler-width steps, the
profile was also up to 1 % off in line cores and its slope, which a weak-field Stokes V follows, up to 23 %.

Here both parts are cubic Hermite in v, with the exact slopes at the nodes from w' = -2z w + 2i/√π (z = v + ia), and
linear in a; the tables keep v fastest (a line's wavelengths step through v at one damping)."""
struct BoundedVoigt{R,T}
    a::R                  # the table's damping and v grids (ranges)
    v::R
    re::Matrix{T}         # H = Re erfcx(a - iv) at (v, a)
    im::Matrix{T}         # F = Im erfcx(a - iv)
    a_min::T
    a_max::T
    v_max::T
end
"""The tables on the ranges `a` and `v`."""
function BoundedVoigt(a::AbstractRange{T},v::AbstractRange{T}) where T
    re=Matrix{T}(undef,length(v),length(a)); fi=similar(re)
    Threads.@threads for ia in eachindex(a)
        for iv in eachindex(v); w=Muspel.erfcx(a[ia]-v[iv]*im); re[iv,ia]=real(w); fi[iv,ia]=imag(w); end
    end
    BoundedVoigt(a,v,re,fi,first(a),last(a),last(v))
end
@inline _in_table(f::BoundedVoigt,a,u)=f.a_min<=a<=f.a_max && u<=f.v_max
@inline (f::BoundedVoigt)(a,v)=_in_table(f,a,abs(v)) ? _voigt_table(f,a,abs(v)) :
    real(Muspel.erfcx(complex(Float64(a),-Float64(abs(v)))))

# The cell of x on a range and the offset in it: the index scaled from the range, clamped to the axis, the last cell closed.
@inline function _voigt_cell(r,x)
    n=length(r); t=clamp((x-first(r))/step(r)+one(eltype(r)),1,n)
    f=floor(t); f=ifelse(t==n,f-oneunit(f),f)
    unsafe_trunc(Int,f),t-f
end
const _TWO_OVER_SQRTPI=2/sqrt(pi)
"""H, F and their first and second v-derivatives on the table's damping row i (a = a_i), cubic Hermite in v on cell j at
offset t ∈ [0, 1]."""
@inline function _voigt_row(f::BoundedVoigt,i,j,t)
    @inbounds begin
        a=f.a[i]; h=step(f.v); v0=f.v[j]; v1=f.v[j+1]
        H0=f.re[j,i]; H1=f.re[j+1,i]; F0=f.im[j,i]; F1=f.im[j+1,i]
    end
    # the node slopes in v: dw/dv = -2 z w + 2i/√π with z = v + ia
    dH0=-2*(v0*H0-a*F0); dH1=-2*(v1*H1-a*F1)
    dF0=_TWO_OVER_SQRTPI-2*(v0*F0+a*H0); dF1=_TWO_OVER_SQRTPI-2*(v1*F1+a*H1)
    t2=t*t; t3=t2*t
    p0=2t3-3t2+1; m0=(t3-2t2+t)*h; p1=3t2-2t3; m1=(t3-t2)*h            # Hermite basis (slopes per unit v)
    q0=(6t2-6t)/h; n0=3t2-4t+1; n1=3t2-2t                                # first derivatives in v
    r0=(12t-6)/h^2; o0=(6t-4)/h; o1=(6t-2)/h                             # second derivatives in v
    (p0*H0+m0*dH0+p1*H1+m1*dH1,p0*F0+m0*dF0+p1*F1+m1*dF1,
     q0*(H0-H1)+n0*dH0+n1*dH1,q0*(F0-F1)+n0*dF0+n1*dF1,
     r0*(H0-H1)+o0*dH0+o1*dH1,r0*(F0-F1)+o0*dF0+o1*dF1)
end
"""(H, F, ∂H/∂a, ∂H/∂v, ∂F/∂a, ∂F/∂v) of the interpolant inside the table, at u >= 0: cubic Hermite in v on two damping
rows, and between them cubic Hermite in a with the slopes w being analytic gives, ∂H/∂a = -∂F/∂v and ∂F/∂a = ∂H/∂v
(Cauchy-Riemann). The surface is smooth (C¹) in both, so its gradient has no jumps at the cells."""
@inline function _voigt_interpolant(f::BoundedVoigt,a,u)
    i,s=_voigt_cell(f.a,a); j,t=_voigt_cell(f.v,u); ha=step(f.a)
    Ha,Fa,Hva,Fva,Hvva,Fvva=_voigt_row(f,i,j,t); Hb,Fb,Hvb,Fvb,Hvvb,Fvvb=_voigt_row(f,i+1,j,t)
    s2=s*s; s3=s2*s
    p0=2s3-3s2+1; m0=(s3-2s2+s)*ha; p1=3s2-2s3; m1=(s3-s2)*ha
    q0=(6s2-6s)/ha; n0=3s2-4s+1; n1=3s2-2s
    H=p0*Ha-m0*Fva+p1*Hb-m1*Fvb; F=p0*Fa+m0*Hva+p1*Fb+m1*Hvb
    H,F,q0*(Ha-Hb)-n0*Fva-n1*Fvb,p0*Hva-m0*Fvva+p1*Hvb-m1*Fvvb,q0*(Fa-Fb)+n0*Hva+n1*Hvb,p0*Fva+m0*Hvva+p1*Fvb+m1*Hvvb
end
"""H inside the table, at v >= 0."""
@inline _voigt_table(f::BoundedVoigt,a,v)=first(_voigt_interpolant(f,a,v))
"""(∂H/∂a, ∂H/∂v) of the interpolant inside the table, at v >= 0."""
@inline function _voigt_table_gradient(f::BoundedVoigt,a,v)
    _,_,Ha,Hv,_,_=_voigt_interpolant(f,a,v); Ha,Hv
end
"""(H(a, v), F(a, v)): Re and Im of erfcx(a - iv), F odd in v; the table inside its range, the exact values outside it."""
@inline function _voigt_faraday(f::BoundedVoigt{R,T},a,v) where {R,T}
    S=promote_type(T,typeof(a),typeof(v)); u=abs(v)       # one type from both branches: nothing is boxed
    if _in_table(f,a,u)
        H,F,_,_,_,_=_voigt_interpolant(f,a,u)
        return S(H),copysign(S(F),v)
    end
    w=Muspel.erfcx(complex(Float64(a),-Float64(u)))
    S(real(w)),copysign(S(imag(w)),v)
end

"""The table's grid: Hermite in v and a, the v step (0.2 Doppler widths) sets the error (5e-5 in H and F); 2000 damping
points keep both tables at 40 MB (the linear table had 20000, 200 MB)."""
const DEFAULT_VOIGT=(a_min=1f-4,a_max=1f1,a_n=2000,v_min=0f0,v_max=5f2,v_n=2500)

# Read-only tables that line models share: a sublevel atom gives a region several lines from one file (7 for Hα), and
# each line read the whole atom and built its own Voigt table (200 MB at the default resolution) before
const _SHARED_ATOMS=Dict{Tuple{String,Float64},Any}()
const _SHARED_VOIGT=Dict{Any,BoundedVoigt}()
const _SHARED_LOCK=ReentrantLock()
"""The Muspel atom of a file, read once while the file is unchanged."""
_shared_atom(path)=lock(()->get!(()->Muspel.read_atom(FFNOInversion.resolve_abo_broadening(path)),_SHARED_ATOMS,(abspath(path),mtime(path))),
    _SHARED_LOCK)
"""The Voigt table of the settings `voigt`, built once."""
_shared_voigt(voigt)=lock(_SHARED_LOCK) do
    get!(_SHARED_VOIGT,voigt) do
        BoundedVoigt(LinRange(Float32(voigt.a_min),Float32(voigt.a_max),voigt.a_n),LinRange(Float32(voigt.v_min),Float32(voigt.v_max),voigt.v_n))
    end
end

"""The FFNO line `line_index` (levels `lower_level`, `upper_level` of the species' populations) of `atom_file`, without a
continuum. Neutral H in its broadening: the atmosphere's when given (`h_neutral`), otherwise the EOS state
`neutral_hydrogen` (`WittmannKuruczState`, `NLTEHydrogenState`), required then."""
function FFNOInversion.build_muspel_line_model(atmosphere,atom_file::AbstractString,line_index::Integer,
                                                lower_level::Integer,upper_level::Integer;
                                                voigt=DEFAULT_VOIGT,neutral_hydrogen=nothing,center_nm=nothing,
                                                population_limit=0.0,no_inversion=false,lower_fraction=1.0,upper_fraction=1.0)
    atmosphere.h_neutral===nothing && neutral_hydrogen===nothing && throw(ArgumentError(_NO_NEUTRAL_HYDROGEN))
    atom=_shared_atom(atom_file); line=atom.lines[line_index]
    vitp=_shared_voigt(voigt)
    MuspelLineOpacityModel(line,vitp,Int(lower_level),Int(upper_level),neutral_hydrogen,
        center_nm===nothing ? Float64(line.λ0) : Float64(center_nm),
        Float64(population_limit)*exp10(Float64(atom.abundance)-12)/FFNOInversion._GIVEN_MASS_PER_H_KG,Bool(no_inversion),
        Float64(lower_fraction),Float64(upper_fraction))
end

"""What synthesis reads of an FFNO line at one level: nₗ and nᵤ (a sublevel line's shares of its parent levels), all the species' levels
scaled down when their total exceeds what ρ holds, and nᵤ capped where the line opacity would turn negative. Also the scale and whether the
cap acted, for the VJP. An atmosphere without ρ has no total to compare with."""
@inline function _limited_levels(model,populations,atmosphere,k,x,y)
    nl=populations[k,x,y,model.lower_level]; nu=populations[k,x,y,model.upper_level]; scale=one(nl); capped=false
    # in the populations' type: a fraction of 1 leaves them bit for bit
    nl*=oftype(nl,model.lower_fraction); nu*=oftype(nu,model.upper_fraction)
    if model.total_per_rho>0 && atmosphere.rho!==nothing
        total=sum(@view populations[k,x,y,:]); limit=model.total_per_rho*atmosphere.rho[k,x,y]
        total>limit && (scale=oftype(nl,limit/total); nl*=scale; nu*=scale)
    end
    if model.no_inversion
        cap=nl*oftype(nl,model.line.Blu/model.line.Bul)
        nu>cap && (nu=cap; capped=true)
    end
    nl,nu,scale,capped
end

function FFNOInversion.add_opacity_emissivity!(chi,eta,model::MuspelLineOpacityModel,wavelength,atmosphere,x,y,populations;work=nothing)
    populations===nothing && throw(ArgumentError("Muspel FFNO line populations are required"))
    line=model.line; neutral=_line_neutral(model,atmosphere,x,y,work)
    @inbounds for k in axes(chi,1)
        temp=Float32(atmosphere.temperature[k,x,y]); ne=Float32(atmosphere.ne[k,x,y]); hi=Float32(neutral[k])
        gamma=Muspel.calc_broadening(line.γ,temp,ne,hi)
        # thermal and microturbulent widths in quadrature; vturb = 0 is exactly the thermal width
        dwidth=hypot(Muspel.doppler_width(line.λ0,line.mass,temp),Float32(line.λ0*atmosphere.vturb[k,x,y]/299792458.0))
        nl,nu,_,_=_limited_levels(model,populations,atmosphere,k,x,y)
        gamma_energy=6.62607015e-34*299792458.0/(4pi*line.λ0*1e-9)
        vlos=FFNOInversion.los_velocity(atmosphere,k,x,y)      # once per level, not per wavelength
        for l in eachindex(wavelength)
            lambda_nm=wavelength[l]*1e9
            a=Muspel.damping(gamma,lambda_nm,dwidth)
            v=(lambda_nm-model.center_nm+line.λ0*vlos/299792458.0)/dwidth
            profile=real(model.voigt(a,abs(v)))/(sqrt(pi)*dwidth)
            factor=gamma_energy*profile
            chi[k,l]+=factor*(nl*line.Blu-nu*line.Bul)*1e9; eta[k,l]+=factor*nu*line.Aul*1e-3
        end
    end
end

FFNOInversion.zeeman_line(model::MuspelLineOpacityModel,pattern::ZeemanPattern)=ZeemanLine(model,pattern)

"""The polarized terms of a Muspel line: its opacity and emissivity exactly as `add_opacity_emissivity!` computes them
(broadening, Doppler width, levels and their limits, centre and line-of-sight shift), split into the Zeeman components
of the line's pattern with Δλ_B = e λ₀² B / (4π mₑ c). The continuum is the region's."""
function FFNOInversion.add_polarized_opacity!(P,zl::ZeemanLine{<:MuspelLineOpacityModel},wavelength,atmosphere,x,y,populations,field;work=nothing)
    populations===nothing && throw(ArgumentError("Muspel FFNO line populations are required"))
    model=zl.model
    size(P,1)==length(FFNOInversion.POLARIZED_TERMS) && size(P,2)==size(atmosphere.temperature,1) && size(P,3)>=length(wavelength) ||
        throw(DimensionMismatch("polarized opacity buffer is not terms × levels × wavelengths"))
    _polarized_column!(P,zl,model,model.line,_line_neutral(model,atmosphere,x,y,work),wavelength,atmosphere,x,y,populations,field)
end
# a function barrier: `neutral` is a view or a vector; inside, every level is concrete
function _polarized_column!(P,zl,model,line,neutral,wavelength,atmosphere,x,y,populations,field)
    profile=let h=model.voigt; (a,v)->_voigt_faraday(h,a,v) end
    larmor=Float32(FFNOInversion.LARMOR_COEFFICIENT*(line.λ0*1e-9)^2*1e9)     # Δλ_B [nm] per tesla
    @inbounds for k in axes(P,2)
        temp=Float32(atmosphere.temperature[k,x,y]); ne=Float32(atmosphere.ne[k,x,y]); hi=Float32(neutral[k])
        gamma=Muspel.calc_broadening(line.γ,temp,ne,hi)
        dwidth=hypot(Muspel.doppler_width(line.λ0,line.mass,temp),Float32(line.λ0*atmosphere.vturb[k,x,y]/299792458.0))
        nl,nu,_,_=_limited_levels(model,populations,atmosphere,k,x,y)
        gamma_energy=6.62607015e-34*299792458.0/(4pi*line.λ0*1e-9)
        vlos=FFNOInversion.los_velocity(atmosphere,k,x,y)
        g=field[k]; shift_D=larmor*Float32(g.B)/dwidth
        norm=1/(sqrt(pi)*dwidth)
        absorb=gamma_energy*norm*(nl*line.Blu-nu*line.Bul)*1e9; emit=gamma_energy*norm*nu*line.Aul*1e-3
        for l in eachindex(wavelength)
            lambda_nm=wavelength[l]*1e9
            a=Muspel.damping(gamma,lambda_nm,dwidth)
            v=(lambda_nm-model.center_nm+line.λ0*vlos/299792458.0)/dwidth
            FFNOInversion._add_polarized_terms!(P,k,l,absorb,emit,FFNOInversion.zeeman_profiles(profile,zl.pattern,a,v,shift_D,g))
        end
    end
    nothing
end

"""The Kurucz lines of `model` with their Zeeman patterns; a line that does not split (`splits`) has η_I alone."""
function FFNOInversion.zeeman_line(model::KuruczLTEModel)
    unsplit=[round(l.wavelength0_m*1e9;digits=4) for l in model.lines if !FFNOInversion.splits(l)]
    isempty(unsplit) || @warn "Kurucz lines without Landé factors or a dipole J pair: unpolarized" wavelengths_nm=unsplit
    ZeemanLine(model,[FFNOInversion.splits(l) ? zeeman_pattern(l) : FFNOInversion.unsplit_pattern((l.lower_g-1)/2,(l.upper_g-1)/2)
        for l in model.lines])
end

"""(H, F) of a Kurucz line: H as its scalar opacity computes it (Armstrong), F = Im erfcx(a - iv), odd in v."""
@inline _kurucz_profile(a,v)=(FFNOInversion._voigt_armstrong(a,v),imag(Muspel.erfcx(complex(Float64(a),-Float64(v)))))

"""The polarized terms of Kurucz LTE lines: their opacity as `_add_wittmann_kurucz_work!` computes it (lower level from
the Wittmann backend, upper by Boltzmann, source function B_λ(T)), split into each line's Zeeman components."""
function FFNOInversion.add_polarized_opacity!(P,zl::ZeemanLine{<:KuruczLTEModel},wavelength,atmosphere,x,y,populations,field;work=nothing)
    F=FFNOInversion; model=zl.model
    model.eos===nothing && throw(ArgumentError("polarized Kurucz lines need the Wittmann EOS"))
    model.include_continuum && throw(ArgumentError("a polarized line takes the region's continuum, not its own"))
    work===nothing && throw(ArgumentError("polarized Kurucz lines need the column workspace"))
    (atmosphere.ne===nothing || atmosphere.pgas===nothing) && throw(ArgumentError("Kurucz synthesis needs nₑ and the gas pressure"))
    nz=size(atmosphere.temperature,1)
    size(P,1)==length(F.POLARIZED_TERMS) && size(P,2)==nz && size(P,3)>=length(wavelength) ||
        throw(DimensionMismatch("polarized opacity buffer is not terms × levels × wavelengths"))
    temp=work.temp; pgas=work.pgas; lower=work.lower; nh=work.neutral; ne=work.ne
    state,fn,fn_ne,nlte=F._kurucz_column_state!(model,atmosphere,x,y,work)
    for (line,pattern) in zip(model.lines,zl.pattern)
        F._kurucz_line_lower!(lower,nh,state,fn,fn_ne,nlte,temp,pgas,ne,line,nz)
        atmosphere.h_neutral===nothing || (@views nh.=atmosphere.h_neutral[:,x,y])
        _kurucz_polarized_line!(P,line,pattern,wavelength,atmosphere,x,y,field,temp,lower,nh)
    end
    nothing
end
function _kurucz_polarized_line!(P,line,pattern,wavelength,atmosphere,x,y,field,temp,lower,nh)
    F=FFNOInversion; c=299792458.0; h=6.62607015e-34; kb=1.380649e-23
    λ0=line.wavelength0_m; Aji=6.670e13/(λ0*1e9)^2*10^line.loggf/line.upper_g
    Bji=λ0^3/(2*h*c)*Aji; Bij=line.upper_g/line.lower_g*Bji
    larmor=F.LARMOR_COEFFICIENT*λ0*c                     # Δλ_B / Δλ_D = this B / v_b
    @inbounds for k in axes(P,2)
        vb=sqrt(2*kb*temp[k]/line.atomic_mass_kg+atmosphere.vturb[k,x,y]^2)
        vlos=F.los_velocity(atmosphere,k,x,y)
        gamma=line.grad_s+line.gstark_m3_s*atmosphere.ne[k,x,y]+(line.gvdwaals_m3_s+line.vdw_coefficient*temp[k]^line.vdw_exponent)*nh[k]
        adamp=gamma*λ0/(4pi*vb)
        nu=line.upper_g/line.lower_g*lower[k]*exp(-(h*c/λ0)/(kb*temp[k]))
        absorb=h*c/(4pi)*Bij*line.lower_g*(lower[k]/line.lower_g-nu/line.upper_g)/(sqrt(pi)*vb)
        g=field[k]; shift_D=larmor*g.B/vb
        for l in eachindex(wavelength)
            v=(wavelength[l]/λ0-1)*c/vb+vlos/vb
            F._add_polarized_terms!(P,k,l,absorb,absorb*F.source_planck(wavelength[l],temp[k]),
                F.zeeman_profiles(_kurucz_profile,pattern,adamp,v,shift_D,g))
        end
    end
    nothing
end

"""The pairing's coefficients of the line's levels, which it is linear in: nₗ, and nᵤ in opacity and in emissivity. Exact, because at the
no-inversion cap the opacity terms cancel and differences in Float32 could not resolve what is left."""
function _level_coefficients(model,wavelength,chi_bar,eta_bar,temp,ne,vz,hi,vturb)
    line=model.line
    gamma=Muspel.calc_broadening(line.γ,temp,ne,hi)
    dwidth=hypot(Muspel.doppler_width(line.λ0,line.mass,temp),line.λ0*vturb/299792458.0)
    gamma_energy=6.62607015e-34*299792458.0/(4pi*line.λ0*1e-9)
    lower=0.0; upper_opacity=0.0; upper_emissivity=0.0
    for l in eachindex(wavelength)
        lambda_nm=wavelength[l]*1e9
        a=Muspel.damping(gamma,lambda_nm,dwidth)
        v=(lambda_nm-model.center_nm+line.λ0*vz/299792458.0)/dwidth
        factor=Float64(gamma_energy*real(model.voigt(a,abs(v)))/(sqrt(pi)*dwidth))
        lower+=chi_bar[l]*factor*line.Blu*1e9
        upper_opacity-=chi_bar[l]*factor*line.Bul*1e9
        upper_emissivity+=eta_bar[l]*factor*line.Aul*1e-3
    end
    lower,upper_opacity,upper_emissivity
end

"""Neutral H of the line's broadening from the EOS at column (x, y)'s (T, P): into the workspace, or a new array."""
function _line_neutral_hydrogen(state,atmosphere,x,y,work)
    temp,pgas=_column_tp(atmosphere,x,y,work)
    work===nothing ? FFNOInversion.eos_neutral_hydrogen!(zeros(Float64,length(temp)),state,temp,pgas) :
        FFNOInversion.column_neutral_hydrogen!(work.neutral,state,atmosphere,x,y,temp,pgas;lower=work.lower)
end
const _NO_NEUTRAL_HYDROGEN="an FFNO line needs neutral hydrogen for its broadening: an atmosphere with given hydrogen (h_neutral) or the "*
    "EOS state (neutral_hydrogen)"
"""`column(neutral, hds)` with a Muspel line's neutral hydrogen in column (x, y) as its opacity reads it (`_line_neutral`): the
atmosphere's when given (`hds` nothing), otherwise the EOS's with its (n_H⁰, ∂T, ∂P) of each level (`hds`, nothing without
a workspace). One call per kind, so that each passes concrete arguments (a returned view-or-vector was boxed)."""
@inline function _with_line_neutral(column,model,atmosphere,x,y,work)
    atmosphere.h_neutral===nothing || return column(@view(atmosphere.h_neutral[:,x,y]),nothing)
    state=model.neutral_hydrogen
    state===nothing && throw(ArgumentError(_NO_NEUTRAL_HYDROGEN))
    neutral=_line_neutral_hydrogen(state,atmosphere,x,y,work)
    # _line_neutral_hydrogen left the column's (T, P) in the workspace
    work===nothing && return column(neutral,nothing)
    column(neutral,FFNOInversion.column_hydrogen_differentials(state,atmosphere,x,y,work.temp,work.pgas))
end
"""Neutral H of the line's broadening in column (x, y): the atmosphere's when given, otherwise the EOS's (`_line_neutral_hydrogen`).
Inlined: its result is a view or a vector, which a call would box."""
@inline function _line_neutral(model,atmosphere,x,y,work)
    atmosphere.h_neutral===nothing || return @view(atmosphere.h_neutral[:,x,y])
    model.neutral_hydrogen===nothing && throw(ArgumentError(_NO_NEUTRAL_HYDROGEN))
    _line_neutral_hydrogen(model.neutral_hydrogen,atmosphere,x,y,work)
end
"""Cell-local automatic/analytic VJP for Muspel's cached opacity primitives.

Scalar opacity/emissivity derivatives follow the interpolation and broadening formulas. The formal solve,
the distributed forward model and FFNO inference are not repeated.
"""
function FFNOInversion.add_opacity_emissivity_vjp!(atmosphere_bar,population_bar,
        population_lookup,chi_bar,eta_bar,model::MuspelLineOpacityModel,wavelength,
        atmosphere,x,y,populations;work=nothing)
    populations===nothing && throw(ArgumentError("Muspel VJP requires line populations"))
    _with_line_neutral(model,atmosphere,x,y,work) do neutral,hdiff
        _line_column_vjp!(atmosphere_bar,population_bar,chi_bar,eta_bar,model,wavelength,atmosphere,x,y,populations,neutral,hdiff)
    end
end
# a function barrier with concrete arguments (`_with_line_neutral`)
function _line_column_vjp!(atmosphere_bar,population_bar,chi_bar,eta_bar,model,wavelength,atmosphere,x,y,populations,neutral,hdiff)
    # neutral H of a given atmosphere (forward only) is fixed; from the EOS, its derivative in T and P joins theirs
    given=atmosphere.h_neutral!==nothing; state=model.neutral_hydrogen
    for k in axes(chi_bar,1)
        temp=Float32(atmosphere.temperature[k,x,y]); ne=Float32(atmosphere.ne[k,x,y])
        vz=Float32(FFNOInversion.los_velocity(atmosphere,k,x,y)); hi=Float32(neutral[k])
        limited_l,limited_u,level_scale,capped=_limited_levels(model,populations,atmosphere,k,x,y)
        nu=Float32(limited_u); nl=Float32(limited_l)
        cb=@view chi_bar[k,:]; eb=@view eta_bar[k,:]
        vturb=Float32(atmosphere.vturb[k,x,y])
        differential=_cell_pairing_differential(model,wavelength,cb,eb,temp,ne,vz,hi,nu,nl,vturb)
        derivatives=differential.partials
        atmosphere_bar.temperature[k,x,y]+=derivatives[1]
        atmosphere_bar.ne[k,x,y]+=derivatives[2]
        FFNOInversion.add_los_cotangent!(atmosphere_bar,atmosphere,k,x,y,derivatives[3])
        if !given
            h=hdiff===nothing ? FFNOInversion.hydrogen_differential(state,Float64(atmosphere.temperature[k,x,y]),
                Float64(atmosphere.pgas[k,x,y])) : hdiff[k]
            isapprox(h[1],neutral[k];rtol=1e-8) || error("analytic hydrogen backend differs from the active EOS")
            atmosphere_bar.temperature[k,x,y]+=derivatives[4]*h[2]
            atmosphere_bar.pgas[k,x,y]+=derivatives[4]*h[3]
        end
        # through _limited_levels: nₗ' = s fₗ nₗ, nᵤ' = s fᵤ nᵤ or, capped, s r fₗ nₗ, where the opacity cancels; s = limit/total, when the
        # total is over; f the line levels' shares of the population levels (1 but for a sublevel atom)
        lower,upper_opacity,upper_emissivity=_level_coefficients(model,wavelength,cb,eb,temp,ne,vz,hi,vturb)
        fl=model.lower_fraction; fu=model.upper_fraction
        raw_l=fl*populations[k,x,y,model.lower_level]; raw_u=fu*populations[k,x,y,model.upper_level]; ratio=model.line.Blu/model.line.Bul
        if capped
            population_bar[k,x,y,model.lower_level]+=level_scale*ratio*upper_emissivity*fl
            through_scale=ratio*upper_emissivity*raw_l
        else
            population_bar[k,x,y,model.lower_level]+=level_scale*lower*fl
            population_bar[k,x,y,model.upper_level]+=level_scale*(upper_opacity+upper_emissivity)*fu
            through_scale=lower*raw_l+(upper_opacity+upper_emissivity)*raw_u
        end
        if level_scale<1
            @views population_bar[k,x,y,:].-=through_scale*level_scale/sum(populations[k,x,y,:])
            atmosphere_bar.rho[k,x,y]+=through_scale*level_scale/atmosphere.rho[k,x,y]
        end
        atmosphere_bar.vturb[k,x,y]+=derivatives[7]
    end
    nothing
end

function FFNOInversion.formal_solve!(out,::MuspelFormalSolver,chi,eta,z)
    n=size(chi,1); source=Vector{eltype(out)}(undef,n); tmp=similar(source)
    for l in axes(chi,2)
        @inbounds for k in 1:n; source[k]=eta[k,l]/chi[k,l]; end
        Muspel.piecewise_1D_linear!(z,@view(chi[:,l]),source,tmp)
        out[l]=tmp[1]
    end
    out
end


include("PolarizedDifferentials.jl")

end
