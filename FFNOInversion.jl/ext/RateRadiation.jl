# 1.5D radiation field for the rate equations (FFNOInversion.radiative_rates_1p5d): every column a plane-parallel atmosphere,
# rays at Gauss-Legendre μ and uniform azimuths in both hemispheres, one formal solution (Muspel's Bézier solver) per ray and
# wavelength through the given hydrogen populations, with no iteration of J. Columns are independent: threaded over the
# rank's own columns, no communication.

const _RR_H=6.62607015e-34; const _RR_C=299792458.0; const _RR_KB=1.380649e-23

# The background atoms of the synthesis continuum except hydrogen, whose bound-free opacity comes from the given populations
const _RR_BACKGROUND_ATOMS=filter(!=("H_6.yaml"),collect(_CONTINUUM_ATOMS))
const _RR_BACKGROUND=Ref{Any}(nothing)
const _RR_ITP=Dict{Float64,Any}()
const _RR_LOCK=ReentrantLock()

"""Background extinction at λ [nm] (one table per line centre and per continuum wavelength) without hydrogen bound-free: H⁻, H free-free, H₂⁺, Rayleigh, Thomson and the LTE metals'
bound-free (Muspel), one interpolator per wavelength, cached."""
function _rr_background_itp(λ_nm::Float64)
    lock(_RR_LOCK) do
        haskey(_RR_ITP,λ_nm) && return _RR_ITP[λ_nm]
        if _RR_BACKGROUND[]===nothing
            atoms=Muspel.AtomicModel[Muspel.read_atom(joinpath(Muspel.AtomicData.get_atom_dir(),n)) for n in _RR_BACKGROUND_ATOMS]
            _RR_BACKGROUND[]=(atoms,Muspel.get_atoms_bf_interpolant(atoms))
        end
        atoms,itps=_RR_BACKGROUND[]
        # coarser than the synthesis continuum's table: J needs ~70 of them, the background is smooth in log T and log nₑ
        _RR_ITP[λ_nm]=Muspel.create_σ_itp_NLTE(λ_nm,LinRange(3.2,7.5,87),LinRange(8.0,24.0,65),atoms,itps)
    end
end

"""Gauss-Legendre nodes and weights on (0, 1)."""
function _rr_gauss(n)
    x=zeros(n); w=zeros(n)
    for i in 1:n
        z=cos(pi*(i-0.25)/(n+0.5))
        for _ in 1:100
            p1=1.0; p2=0.0
            for j in 1:n; p3=p2; p2=p1; p1=((2j-1)*z*p2-(j-1)*p3)/j; end
            pp=n*(z*p1-p2)/(z^2-1); dz=p1/pp; z-=dz; abs(dz)<1e-15 && break
        end
        p1=1.0; p2=0.0
        for j in 1:n; p3=p2; p2=p1; p1=((2j-1)*z*p2-(j-1)*p3)/j; end
        pp=n*(z*p1-p2)/(z^2-1)
        x[i]=(1-z)/2; w[i]=1/((1-z^2)*pp^2)
    end
    x,w
end

_rr_planck(ν,T)=2*_RR_H*ν^3/_RR_C^2/expm1(_RR_H*ν/(_RR_KB*T))

"""σ of a continuum at λ [m]: its table, extrapolated as λ³ below the table (hydrogenic), zero above the edge."""
function _rr_sigma(cont,λ)
    λ>cont.λ[end] && return 0.0
    λ<cont.λ[1] && return cont.σ[1]*(λ/cont.λ[1])^3
    FFNOInversion._re_interp(λ,cont.λ,cont.σ)
end

"""Opacity and thermal emissivity of the continua at λ [m] in one column: background (absorptive, source B_ν) and the bound-free
of every given level (stimulated emission with the LTE ratio at the column's nₑ). Fills α, η (nz)."""
function _rr_continuum!(α,η,atom,λ,itp,T,ne,pops)
    ν=_RR_C/λ
    @inbounds for k in eachindex(T)
        neutral=0.0; for l in 1:FFNOInversion.nlevels(atom)-1; neutral+=pops[k,l]; end
        protons=pops[k,end]
        a=Muspel.α_cont(itp,Float64(T[k]),Float64(ne[k]),neutral,protons)
        e=a*_rr_planck(ν,T[k])
        stim=exp(-_RR_H*ν/(_RR_KB*T[k]))
        for cont in atom.continua
            σ=_rr_sigma(cont,λ); σ==0 && continue
            nstar=FFNOInversion._re_saha(atom,cont.lo,T[k])*ne[k]*protons      # n*_i (LTE w.r.t. the ions)
            a+=σ*(pops[k,cont.lo]-nstar*stim)
            e+=σ*nstar*2*_RR_H*ν^3/_RR_C^2*stim
        end
        α[k]=a; η[k]=e
    end
    nothing
end

struct _RRLine
    rate::Int                    # index in atom.lines
    λ::Vector{Float64}           # [m]
    w::Vector{Float64}           # trapezoid weights in λ
    itp::Vector{Any}
    muspel::Any                  # Muspel.AtomicLine (broadening, Voigt, mass)
end

function _rr_setup(atom::FFNOInversion.RateAtom)
    m=Muspel.read_atom(atom.file)
    lines=_RRLine[]
    for (l,line) in enumerate(atom.lines)
        λ0=_RR_C/line.ν0*1e9
        i=findfirst(ml->abs(ml.λ0-λ0)<1e-6*λ0,m.lines); i===nothing && throw(ArgumentError("no Muspel line at $λ0 nm in $(atom.file)"))
        λ=Float64.(m.lines[i].λ).*1e-9; w=zeros(length(λ))
        for k in 1:length(λ)-1; d=λ[k+1]-λ[k]; w[k]+=d/2; w[k+1]+=d/2; end
        # one background table per line, at its centre: the background hardly changes across a line profile
        itp=_rr_background_itp(λ0); push!(lines,_RRLine(l,λ,w,Any[itp for _ in λ],m.lines[i]))
    end
    cλ=sort(unique(vcat([c.λ for c in atom.continua]...)))
    (lines=lines,cont_λ=cλ,cont_itp=Any[_rr_background_itp(x*1e9) for x in cλ],mass=m.lines[1].mass)
end

const _RR_SETUP=Dict{String,Any}()
_rr_setup_cached(atom)=lock(_RR_LOCK) do; get!(()->_rr_setup(atom),_RR_SETUP,atom.file); end

"""Intensity along one ray through a column, I (nz), for path coordinate s = z/|μ| (top first): up (from the bottom, I = S
there) or down (from the top, no incident radiation)."""
function _rr_ray!(I,s,α,S,up::Bool)
    up ? Muspel.piecewise_1D_bezier3!(s,α,S,I;to_end=false,initial_condition=:source) :
         Muspel.piecewise_1D_bezier3!(s,α,S,I;to_end=true,initial_condition=:zero)
    I
end

function FFNOInversion.radiative_rates_1p5d(atom::FFNOInversion.RateAtom,a::FFNOInversion.Atmosphere3D,
        populations::AbstractArray{<:Real,4};nmu::Integer=3,nphi::Integer=4)
    setup=_rr_setup_cached(atom)
    nz,nx,ny=size(a.temperature); K=FFNOInversion.nlevels(atom)
    size(populations)==(nz,nx,ny,K) || throw(DimensionMismatch("populations $(size(populations)) differ from the atmosphere and atom ($nz,$nx,$ny,$K)"))
    a.z===nothing && throw(ArgumentError("the radiation field needs the heights z"))
    rates=FFNOInversion.RadiativeRates(atom,nz*nx*ny); cells=LinearIndices((nz,nx,ny))
    μ,wμ=_rr_gauss(nmu); φs=[2pi*(j-0.5)/nphi for j in 1:nphi]
    columns=vec(CartesianIndices((nx,ny)))
    Threads.@threads for chunk in collect(Iterators.partition(columns,max(1,cld(length(columns),4Threads.nthreads()))))
        α=zeros(nz); η=zeros(nz); αc=zeros(nz); ηc=zeros(nz); S=zeros(nz); I=zeros(nz); s=zeros(nz)
        prof=zeros(nz); acc=zeros(nz); norm=zeros(nz); jbar=zeros(nz); dop=zeros(nz); dmp=zeros(nz)
        Jc=zeros(nz,length(setup.cont_λ))
        for col in chunk
            x,y=Tuple(col)
            T=Float64.(@view a.temperature[:,x,y]); ne=Float64.(@view a.ne[:,x,y]); z=Float64.(@view a.z[:,x,y])
            vt=Float64.(@view a.vturb[:,x,y]); vx=Float64.(@view a.vx[:,x,y]); vy=Float64.(@view a.vy[:,x,y]); vz=Float64.(@view a.vz[:,x,y])
            pops=Float64.(@view populations[:,x,y,:])
            neutral=vec(sum(@view(pops[:,1:K-1]);dims=2))
            # continua: J at the table wavelengths (no Doppler shifts), rays in μ only
            for (j,λ) in enumerate(setup.cont_λ)
                _rr_continuum!(α,η,atom,λ,setup.cont_itp[j],T,ne,pops); S.=η./α
                fill!(acc,0.0)
                for (m,mu) in enumerate(μ)
                    s.=z./mu
                    for upward in (true,false); _rr_ray!(I,s,α,S,upward); acc.+=wμ[m]/2 .*I; end
                end
                Jc[:,j].=acc
            end
            for k in 1:nz
                cell=cells[k,x,y]
                for (c,cont) in enumerate(atom.continua)
                    J(λ)=Jc[k,searchsortedfirst(setup.cont_λ,λ)]
                    rates.photo[c,cell],rates.recombination[c,cell]=FFNOInversion._re_continuum_integrals(cont,J,T[k])
                end
            end
            # lines: profile-weighted J̄ over directions (CRD), Doppler shifts by n·v
            for ln in setup.lines
                line=atom.lines[ln.rate]; λ0=_RR_C/line.ν0; ml=ln.muspel; lo,up=line.lo,line.up
                for k in 1:nz
                    dop[k]=λ0/_RR_C*sqrt(2*_RR_KB*T[k]/ml.mass+vt[k]^2)
                    dmp[k]=ml.Voigt ? Muspel.calc_broadening(ml.γ,T[k],ne[k],neutral[k])*λ0^2/(4pi*_RR_C*dop[k]) : 0.0
                end
                nλ=length(ln.λ); A=zeros(nz,nλ); E=zeros(nz,nλ)           # continuum under the line, direction independent
                for (j,λ) in enumerate(ln.λ)
                    _rr_continuum!(αc,ηc,atom,λ,ln.itp[j],T,ne,pops); A[:,j].=αc; E[:,j].=ηc
                end
                fill!(jbar,0.0)
                for (m,mu) in enumerate(μ), φ in φs, upward in (true,false)
                    w=wμ[m]/(2*length(φs)); sθ=sqrt(1-mu^2); nz_=upward ? mu : -mu
                    s.=z./mu; fill!(acc,0.0); fill!(norm,0.0)
                    for (j,λ) in enumerate(ln.λ)
                        @views αc.=A[:,j]; @views ηc.=E[:,j]
                        @inbounds for k in 1:nz
                            vlos=sθ*(cos(φ)*vx[k]+sin(φ)*vy[k])+nz_*vz[k]
                            v=(λ-λ0+λ0*vlos/_RR_C)/dop[k]
                            p=(ml.Voigt ? FFNOInversion._voigt_armstrong(dmp[k],v) : exp(-v^2))/(sqrt(pi)*dop[k])   # per m
                            prof[k]=p
                            φν=p*λ^2/_RR_C
                            α[k]=αc[k]+_RR_H*line.ν0/(4pi)*(pops[k,lo]*line.Blu-pops[k,up]*line.Bul)*φν
                            η[k]=ηc[k]+_RR_H*line.ν0/(4pi)*pops[k,up]*line.A*φν
                            S[k]=η[k]/α[k]
                        end
                        _rr_ray!(I,s,α,S,upward)
                        @inbounds for k in 1:nz; acc[k]+=ln.w[j]*prof[k]*I[k]; norm[k]+=ln.w[j]*prof[k]; end
                    end
                    @inbounds for k in 1:nz; jbar[k]+=w*acc[k]/norm[k]; end
                end
                for k in 1:nz; rates.jbar[ln.rate,cells[k,x,y]]=jbar[k]; end
            end
        end
    end
    rates
end
