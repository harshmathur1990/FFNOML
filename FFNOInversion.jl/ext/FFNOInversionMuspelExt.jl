module FFNOInversionMuspelExt

using FFNOInversion
using Muspel
include("MuspelDifferentials.jl")
FFNOInversion.supports_analytic_derivatives(::MuspelLineOpacityModel)=true
FFNOInversion.supports_analytic_derivatives(::MuspelContinuumModel)=true

function _muspel_atmosphere(atmosphere,hydrogen_populations)
    nz,nx,ny=size(atmosphere.temperature)
    size(hydrogen_populations)[1:3]==(nz,nx,ny) || throw(DimensionMismatch("H-population grid differs from atmosphere"))
    size(hydrogen_populations,4)>=6 || throw(DimensionMismatch("six-level H populations are required for Muspel continuum"))
    hi=dropdims(sum(@view(hydrogen_populations[:,:,:,1:5]),dims=4),dims=4)
    hp=@view hydrogen_populations[:,:,:,6]
    p(A)=permutedims(Float32.(A),(1,3,2))
    z=atmosphere.z isa AbstractVector ? Float32.(atmosphere.z) : p(atmosphere.z)
    Muspel.Atmosphere3D(nx,ny,nz,Float32.(atmosphere.grid.x),Float32.(atmosphere.grid.y),z,
        p(atmosphere.temperature),p(atmosphere.vx),p(atmosphere.vy),p(atmosphere.vz),p(atmosphere.ne),p(hi),p(hp))
end

const _CONTINUUM_ATOMS=("Al.yaml","C.yaml","Ca.yaml","Fe.yaml","H_6.yaml","He.yaml","KI.yaml","Mg.yaml","N.yaml","Na.yaml","NiI.yaml","O.yaml","S.yaml","Si.yaml")
const _CONTINUUM_TABLES=Ref{Any}(nothing)

"""Muspel's continuum interpolator at `λ_nm` on one fixed (T, nₑ) range, so that it does not depend on the rank's slab or on an inversion's
trial temperatures. The atoms are read once."""
function _continuum_itp(λ_nm)
    if _CONTINUUM_TABLES[]===nothing
        atoms=Vector{Muspel.AtomicModel}(undef,length(_CONTINUUM_ATOMS))
        for (i,name) in enumerate(_CONTINUUM_ATOMS); atoms[i]=Muspel.read_atom(joinpath(Muspel.AtomicData.get_atom_dir(),name)); end
        _CONTINUUM_TABLES[]=(atoms,Muspel.get_atoms_bf_interpolant(atoms))
    end
    atoms,interpolants=_CONTINUUM_TABLES[]
    Muspel.create_σ_itp_NLTE(Float64(λ_nm),LinRange(3.2,7.5,216),LinRange(8.0,24.0,161),atoms,interpolants)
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

"""The real part of Muspel's Voigt table, Re erfcx(a - iv), with the exact value outside its (a, v) range.

`Muspel.create_voigt_itp` extrapolates linearly (`Line()`), which goes negative for damping above the table
(a > 10): van der Waals broadening in an HSE-collapsed column (n_H ~ 1e25 m^-3) then made the Ca 8542 line
opacity about -1e3 m^-1 and the formal solution grow without bound.

Inside the range it is Muspel's table and its linear interpolation bit for bit (`_voigt_table`,
`_voigt_table_gradient`), on the real part only (all synthesis reads) and stored with v fastest (a line's wavelengths
step through v at one damping): half the memory of the complex table and faster to read.
"""
struct BoundedVoigt{R,T}
    a::R                  # the table's damping and v grids (ranges)
    v::R
    re::Matrix{T}         # Re erfcx(a - iv) at (v, a)
    a_min::T
    a_max::T
    v_max::T
end
"""The table on the ranges `a` and `v`: each entry as `Muspel.create_voigt_itp` computes it."""
function BoundedVoigt(a::AbstractRange{T},v::AbstractRange{T}) where T
    re=Matrix{T}(undef,length(v),length(a))
    Threads.@threads for ia in eachindex(a)
        for iv in eachindex(v); re[iv,ia]=real(Muspel.erfcx(a[ia]-v[iv]*im)); end
    end
    BoundedVoigt(a,v,re,first(a),last(a),last(v))
end
@inline (f::BoundedVoigt)(a,v)=(f.a_min<=a<=f.a_max && abs(v)<=f.v_max) ? _voigt_table(f,a,abs(v)) :
    real(Muspel.erfcx(complex(Float64(a),-Float64(abs(v)))))

# Interpolations' linear B-spline on a range, written out in its own order of operations: the cell of x and the
# offset in it (the index scaled from the range, clamped to the axis, the last cell closed), then the weights.
@inline function _voigt_cell(r,x)
    n=length(r); t=clamp((x-first(r))/step(r)+one(eltype(r)),1,n)
    f=floor(t); f=ifelse(t==n,f-oneunit(f),f)
    unsafe_trunc(Int,f),t-f
end
"""Re of `linear_interpolation((a, v), table)(a, v)` inside the table, as Interpolations evaluates it."""
@inline function _voigt_table(f::BoundedVoigt,a,v)
    i,da=_voigt_cell(f.a,a); j,dv=_voigt_cell(f.v,v); R=f.re
    wa1,wa2=1-da,da; wv1,wv2=1-dv,dv
    @inbounds wa2*(wv2*R[j+1,i+1]+wv1*R[j,i+1])+wa1*(wv2*R[j+1,i]+wv1*R[j,i])
end
"""Re of `Interpolations.gradient` of the same interpolation: (∂/∂a, ∂/∂v)."""
@inline function _voigt_table_gradient(f::BoundedVoigt,a,v)
    i,da=_voigt_cell(f.a,a); j,dv=_voigt_cell(f.v,v); R=f.re
    wa1,wa2=1-da,da; wv1,wv2=1-dv,dv; ga1,ga2=-oneunit(da),oneunit(da); gv1,gv2=-oneunit(dv),oneunit(dv)
    @inbounds begin
        g1=ga2*(wv2*R[j+1,i+1]+wv1*R[j,i+1])+ga1*(wv2*R[j+1,i]+wv1*R[j,i])
        g2=wa2*(gv2*R[j+1,i+1]+gv1*R[j,i+1])+wa1*(gv2*R[j+1,i]+gv1*R[j,i])
    end
    g1/step(f.a),g2/step(f.v)
end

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

function FFNOInversion.build_muspel_line_model(atmosphere,hydrogen_populations,atom_file::AbstractString,line_index::Integer,
                                                lower_level::Integer,upper_level::Integer;
                                                voigt=(a_min=1f-4,a_max=1f1,a_n=20000,v_min=0f0,v_max=5f2,v_n=2500),
                                                include_continuum=true,neutral_hydrogen=nothing,center_nm=nothing,
                                                population_limit=0.0,no_inversion=false,lower_fraction=1.0,upper_fraction=1.0)
    atom=_shared_atom(atom_file); line=atom.lines[line_index]
    size(hydrogen_populations)[1:3]==size(atmosphere.temperature) || throw(DimensionMismatch("H-population grid differs from atmosphere"))
    size(hydrogen_populations,4)>=6 || throw(DimensionMismatch("six-level H populations are required for Muspel continuum"))
    # the line's own continuum only when it is included (the regions' FFNO lines leave it to the region's continuum model)
    continuum=include_continuum ? Muspel.get_σ_itp(_muspel_atmosphere(atmosphere,hydrogen_populations),line.λ0,
        [joinpath(Muspel.AtomicData.get_atom_dir(),name) for name in _CONTINUUM_ATOMS]) : nothing
    vitp=_shared_voigt(voigt)
    MuspelLineOpacityModel(line,continuum,vitp,hydrogen_populations,Int(lower_level),Int(upper_level),include_continuum,neutral_hydrogen,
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
    hp=model.hydrogen_populations; line=model.line; given=atmosphere.h_neutral!==nothing
    neutral=given ? @view(atmosphere.h_neutral[:,x,y]) : model.neutral_hydrogen===nothing ? nothing :
        _line_neutral_hydrogen(model.neutral_hydrogen,atmosphere,x,y,work)
    @inbounds for k in axes(chi,1)
        temp=Float32(atmosphere.temperature[k,x,y]); ne=Float32(atmosphere.ne[k,x,y])
        hi=neutral===nothing ? Float32(sum(@view hp[k,x,y,1:5])) : Float32(neutral[k]); proton=Float32(given ? atmosphere.h_proton[k,x,y] : hp[k,x,y,6])
        alpha_c=model.include_continuum ? Muspel.α_cont(model.continuum,temp,ne,hi,proton) : zero(temp)
        j_c=model.include_continuum ? alpha_c*Muspel.blackbody_λ(line.λ0,temp) : zero(temp)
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
            alpha=factor*(nl*line.Blu-nu*line.Bul)*1e9+(model.include_continuum ? alpha_c : 0)
            emiss=factor*nu*line.Aul*1e-3+(model.include_continuum ? j_c : 0)
            chi[k,l]+=alpha; eta[k,l]+=emiss
        end
    end
end

function _cell_pairing(model,wavelength,chi_bar,eta_bar,temp,ne,vz,hi,proton,nu,nl,vturb)
    line=model.line
    alpha_c=model.include_continuum ? Muspel.α_cont(model.continuum,temp,ne,hi,proton) : zero(temp)
    j_c=model.include_continuum ? alpha_c*Muspel.blackbody_λ(line.λ0,temp) : zero(temp)
    gamma=Muspel.calc_broadening(line.γ,temp,ne,hi)
    dwidth=hypot(Muspel.doppler_width(line.λ0,line.mass,temp),line.λ0*vturb/299792458.0)
    gamma_energy=6.62607015e-34*299792458.0/(4pi*line.λ0*1e-9)
    result=zero(promote_type(typeof(temp),eltype(chi_bar)))
    for l in eachindex(wavelength)
        lambda_nm=wavelength[l]*1e9
        a=Muspel.damping(gamma,lambda_nm,dwidth)
        v=(lambda_nm-model.center_nm+line.λ0*vz/299792458.0)/dwidth
        profile=real(model.voigt(a,abs(v)))/(sqrt(pi)*dwidth)
        factor=gamma_energy*profile
        alpha=factor*(nl*line.Blu-nu*line.Bul)*1e9+
            (model.include_continuum ? alpha_c : 0)
        emiss=factor*nu*line.Aul*1e-3+(model.include_continuum ? j_c : 0)
        result+=chi_bar[l]*alpha+eta_bar[l]*emiss
    end
    result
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
"""Cell-local automatic/analytic VJP for Muspel's cached opacity primitives.

Scalar opacity/emissivity derivatives follow the interpolation and broadening formulas. The formal solve,
the distributed forward model and FFNO inference are not repeated.
"""
function FFNOInversion.add_opacity_emissivity_vjp!(atmosphere_bar,population_bar,
        population_lookup,chi_bar,eta_bar,model::MuspelLineOpacityModel,wavelength,
        atmosphere,x,y,populations;work=nothing)
    populations===nothing && throw(ArgumentError("Muspel VJP requires line populations"))
    hydrogen=model.hydrogen_populations; hydrogen_bar=population_lookup(hydrogen)
    line=model.line
    state=model.neutral_hydrogen; column_T,column_P=_column_tp(atmosphere,x,y,work)
    neutral=state===nothing ? nothing : work===nothing ?
        FFNOInversion.eos_neutral_hydrogen!(zeros(Float64,length(column_T)),state,column_T,column_P) :
        FFNOInversion.column_neutral_hydrogen!(work.neutral,state,atmosphere,x,y,column_T,column_P;lower=work.lower)
    hdiff=state===nothing || work===nothing ? nothing :
        FFNOInversion.column_hydrogen_differentials(state,atmosphere,x,y,column_T,column_P)
    for k in axes(chi_bar,1)
        temp=Float32(atmosphere.temperature[k,x,y]); ne=Float32(atmosphere.ne[k,x,y])
        vz=Float32(FFNOInversion.los_velocity(atmosphere,k,x,y))
        hi=neutral===nothing ? Float32(sum(@view hydrogen[k,x,y,1:5])) : Float32(neutral[k])
        proton=Float32(hydrogen[k,x,y,6])
        limited_l,limited_u,level_scale,capped=_limited_levels(model,populations,atmosphere,k,x,y)
        nu=Float32(limited_u); nl=Float32(limited_l)
        cb=@view chi_bar[k,:]; eb=@view eta_bar[k,:]
        vturb=Float32(atmosphere.vturb[k,x,y])
        differential=_cell_pairing_differential(model,wavelength,cb,eb,temp,ne,vz,hi,proton,nu,nl,vturb)
        derivatives=differential.partials
        atmosphere_bar.temperature[k,x,y]+=derivatives[1]
        atmosphere_bar.ne[k,x,y]+=derivatives[2]
        FFNOInversion.add_los_cotangent!(atmosphere_bar,atmosphere,k,x,y,derivatives[3])
        if state===nothing
            @views hydrogen_bar[k,x,y,1:5].+=derivatives[4]
        else
            # n_H⁰ from the EOS at this level: its derivative in T and P joins theirs
            h=hdiff===nothing ? FFNOInversion.hydrogen_differential(state,column_T[k],column_P[k]) : hdiff[k]
            isapprox(h[1],neutral[k];rtol=1e-8) || error("analytic hydrogen backend differs from the active EOS")
            atmosphere_bar.temperature[k,x,y]+=derivatives[4]*h[2]
            atmosphere_bar.pgas[k,x,y]+=derivatives[4]*h[3]
        end
        hydrogen_bar[k,x,y,6]+=derivatives[5]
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
        atmosphere_bar.vturb[k,x,y]+=derivatives[8]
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

end
