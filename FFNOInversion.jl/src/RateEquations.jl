# Hydrogen statistical equilibrium with charge conservation per cell (Bjørgen et al. 2019, A&A 631, A33, Appendix A): the
# rate equations of every level, particle conservation in place of the equation of the most populated level, and
# nₑ = n(H⁺) + metal electrons (LTE), solved together by Newton-Raphson for n₁…n_K, n(H⁺) and nₑ, with the radiative rates
# fixed from a given radiation field (docs/charge-conservation/README.md, "rate equations").

const _RE_H=6.62607015e-34; const _RE_C=299792458.0; const _RE_KB=1.380649e-23; const _RE_ME=9.1093837015e-31
const _RE_QE=1.602176634e-19; const _RE_EPS0=8.8541878128e-12
const _RE_SAHA=(_RE_H^2/(2pi*_RE_ME*_RE_KB))^1.5              # (h²/2πmₑk)^{3/2} [m³ K^{3/2}]

"""Bound-bound transition: lower and upper level, A_ul [s⁻¹], B_ul and B_lu [m² J⁻¹ s⁻¹ sr per Hz], ν₀ [Hz]."""
struct RateLine
    lo::Int; up::Int; A::Float64; Bul::Float64; Blu::Float64; ν0::Float64
end

"""Bound-free transition from level `lo` to the continuum `up`: cross section σ [m²] at wavelengths λ [m] (increasing)."""
struct RateContinuum
    lo::Int; up::Int; λ::Vector{Float64}; σ::Vector{Float64}
end

"""Collisional data of a transition: `:omega` (effective collision strength Ω(T), bound-bound) or `:ci` (RH/MULTI CI(T)
[s⁻¹ K^{-1/2} m³], ionization), tabulated at T [K] and interpolated linearly, held at the table ends."""
struct RateCollision
    lo::Int; up::Int; kind::Symbol; T::Vector{Float64}; value::Vector{Float64}
end

"""A model atom for the rate equations: levels sorted by stage and energy (the continuum last), g, E [J], and its lines,
continua and collisional data, all read from the YAML atom file the FFNO's atoms come from."""
struct RateAtom
    file::String
    label::Vector{String}
    g::Vector{Float64}
    E::Vector{Float64}
    stage::Vector{Int}
    lines::Vector{RateLine}
    continua::Vector{RateContinuum}
    collisions::Vector{RateCollision}
end
nlevels(a::RateAtom)=length(a.g)

function _re_unit(raw,expected)
    unit=String(raw["unit"]); unit==expected || throw(ArgumentError("unsupported unit $unit (expected $expected)")); nothing
end

"""Read the levels, lines, continua and collisions of a YAML model atom (Multi3D/RH conversion format) for the rate
equations. Only one ionization stage above the bound levels (one continuum level) is supported, as for H."""
function read_rate_atom(path::AbstractString)
    raw=YAML.load_file(path)
    levels=raw["atomic_levels"]; keys_=collect(keys(levels))
    energy(k)=(e=levels[k]["energy"]; _re_unit(e,"cm^-1"); 100*Float64(e["value"])*_RE_H*_RE_C)
    order=sortperm(keys_;by=k->(Int(levels[k]["stage"]),energy(k)))
    keys_=keys_[order]; index=Dict(k=>i for (i,k) in enumerate(keys_))
    g=[Float64(levels[k]["g"]) for k in keys_]; E=[energy(k) for k in keys_]; stage=[Int(levels[k]["stage"]) for k in keys_]
    count(==(maximum(stage)),stage)==1 && maximum(stage)==minimum(stage)+1 || throw(ArgumentError(
        "$path: the rate equations need bound levels of one stage and one continuum level"))
    lines=RateLine[]
    for t in raw["radiative_bound_bound"]
        a,b=index[t["transition"][1]],index[t["transition"][2]]; lo,up=minmax(a,b)
        ν=(E[up]-E[lo])/_RE_H; f=Float64(t["f_value"])
        A=2pi*_RE_QE^2*ν^2/(_RE_EPS0*_RE_ME*_RE_C^3)*g[lo]/g[up]*f
        Bul=A*_RE_C^2/(2*_RE_H*ν^3); push!(lines,RateLine(lo,up,A,Bul,Bul*g[up]/g[lo],ν))
    end
    continua=RateContinuum[]
    for t in raw["radiative_bound_free"]
        a,b=index[t["transition"][1]],index[t["transition"][2]]; lo,up=minmax(a,b)
        cs=t["cross_section"]; String.(cs["unit"])==["Å","cm^2"] || throw(ArgumentError("$path: cross sections must be in [Å, cm^2]"))
        tab=reduce(hcat,[Float64.(row) for row in cs["value"]])
        λ=tab[1,:].*1e-10; σ=tab[2,:].*1e-4
        i=findfirst(c->c.lo==lo && c.up==up,continua)                  # a transition given in pieces is one continuum
        if i!==nothing
            λ=vcat(continua[i].λ,λ); σ=vcat(continua[i].σ,σ); deleteat!(continua,i)
        end
        p=sortperm(λ); λ=λ[p]; σ=σ[p]; keep=[true;diff(λ).>0]
        push!(continua,RateContinuum(lo,up,λ[keep],σ[keep]))
    end
    sort!(continua;by=c->c.lo)
    collisions=RateCollision[]
    for t in raw["collisional"]
        a,b=index[t["transition"][1]],index[t["transition"][2]]; lo,up=minmax(a,b)
        for d in t["data"]
            kind=Symbol(lowercase(String(d["type"])))
            temp=d["temperature"]; _re_unit(temp,"K")
            if kind===:omega
                _re_unit(d["data"],"m/m"); scale=1.0
            elseif kind===:ci
                _re_unit(d["data"],"s^-1 * K^-(1/2) * cm^3"); scale=1e-6
            else
                throw(ArgumentError("$path: collisional data of type $(d["type"]) is not supported (Omega, CI)"))
            end
            push!(collisions,RateCollision(lo,up,kind,Float64.(temp["value"]),Float64.(d["data"]["value"]).*scale))
        end
    end
    RateAtom(abspath(path),keys_,g,E,stage,lines,continua,collisions)
end

"""Value of a table (x increasing) at x: linear, held at the ends."""
function _re_interp(x,xs,ys)
    x<=xs[1] && return ys[1]; x>=xs[end] && return ys[end]
    k=searchsortedlast(xs,x); w=(x-xs[k])/(xs[k+1]-xs[k]); (1-w)*ys[k]+w*ys[k+1]
end

"""n*_i / (n*_c nₑ) of bound level i (Saha-Boltzmann, `c` the continuum level) [m³]."""
_re_saha(atom::RateAtom,i,T)=atom.g[i]/(2*atom.g[end])*_RE_SAHA*T^-1.5*exp((atom.E[end]-atom.E[i])/(_RE_KB*T))

"""
    RadiativeRates(atom, ncells)

The radiative rate coefficients of every cell, fixed from a radiation field for the Newton step: per line the profile- and
angle-averaged mean intensity J̄ [W m⁻² Hz⁻¹ sr⁻¹]; per continuum the photoionization rate per atom in the lower level
`photo` = 4π∫σ J/(hν) dν [s⁻¹] and `recombination` = 4π∫σ/(hν) (2hν³/c² + J) e^{−hν/kT} dν [s⁻¹], which times
n*_i/n*_c gives the radiative recombination rate per ion.
"""
struct RadiativeRates
    jbar::Matrix{Float64}            # (line, cell)
    photo::Matrix{Float64}           # (continuum, cell)
    recombination::Matrix{Float64}   # (continuum, cell)
end
RadiativeRates(atom::RateAtom,n::Integer)=RadiativeRates(zeros(length(atom.lines),n),zeros(length(atom.continua),n),zeros(length(atom.continua),n))

"""Radiative rates of a radiation field equal to the Planck function at the cells' temperatures (LTE: detailed balance)."""
function planck_radiative_rates(atom::RateAtom,temperature::AbstractVector)
    r=RadiativeRates(atom,length(temperature))
    planck(ν,T)=2*_RE_H*ν^3/_RE_C^2/expm1(_RE_H*ν/(_RE_KB*T))
    Threads.@threads for i in eachindex(temperature)
        T=temperature[i]
        for (l,line) in enumerate(atom.lines); r.jbar[l,i]=planck(line.ν0,T); end
        for (c,cont) in enumerate(atom.continua)
            r.photo[c,i],r.recombination[c,i]=_re_continuum_integrals(cont,λ->planck(_RE_C/λ,T),T)
        end
    end
    r
end

"""4π∫σ J/(hν) dν and 4π∫σ/(hν)(2hν³/c² + J) e^{−hν/kT} dν over the continuum's wavelength table (trapezoid in ν), J(λ) given."""
function _re_continuum_integrals(cont::RateContinuum,J,T)
    photo=0.0; rec=0.0
    for k in 1:length(cont.λ)-1
        ν1=_RE_C/cont.λ[k]; ν2=_RE_C/cont.λ[k+1]; dν=ν1-ν2
        f(λ,σ)=(ν=_RE_C/λ; j=J(λ); (σ*j/(_RE_H*ν),σ/(_RE_H*ν)*(2*_RE_H*ν^3/_RE_C^2+j)*exp(-_RE_H*ν/(_RE_KB*T))))
        a=f(cont.λ[k],cont.σ[k]); b=f(cont.λ[k+1],cont.σ[k+1])
        photo+=0.5*(a[1]+b[1])*dν; rec+=0.5*(a[2]+b[2])*dν
    end
    4pi*photo,4pi*rec
end

"""
Rate matrix of one cell split by its power of nₑ, P = P0 + nₑ P1 + nₑ² P2 with P[i, j] the rate i → j [s⁻¹] per particle in i:
radiative bound-bound and photoionization in P0; collisional bound-bound and ionization and radiative recombination in P1;
three-body recombination in P2.
"""
function _re_rate_parts!(P0,P1,P2,atom::RateAtom,rates::RadiativeRates,cell,T)
    fill!(P0,0.0); fill!(P1,0.0); fill!(P2,0.0); K=nlevels(atom); kT=_RE_KB*T
    for (l,line) in enumerate(atom.lines)
        J=rates.jbar[l,cell]
        P0[line.lo,line.up]+=line.Blu*J; P0[line.up,line.lo]+=line.A+line.Bul*J
    end
    for (c,cont) in enumerate(atom.continua)
        P0[cont.lo,cont.up]+=rates.photo[c,cell]
        P1[cont.up,cont.lo]+=_re_saha(atom,cont.lo,T)*rates.recombination[c,cell]
    end
    for col in atom.collisions
        v=_re_interp(T,col.T,col.value); i,j=col.lo,col.up
        if col.kind===:omega
            down=8.6291e-12*v/(atom.g[j]*sqrt(T))                       # C_ul / nₑ (RH, SI)
            P1[j,i]+=down; P1[i,j]+=down*atom.g[j]/atom.g[i]*exp(-(atom.E[j]-atom.E[i])/kT)
        else
            up=v*sqrt(T)*exp(-(atom.E[K]-atom.E[i])/kT)                  # C_ic / nₑ
            P1[i,K]+=up; P2[K,i]+=up*_re_saha(atom,i,T)
        end
    end
    nothing
end

"""
    solve_rate_equations!(populations, ne, atom, rates, temperature, hydrogen, metals; tolerance=1e-10, max_iterations=200)

Per cell (columns of `populations`, K × n with the continuum last, and `ne`, both the starting guess and the result): the
rate equations with the radiative rates `rates`, particle conservation Σ nᵢ = `hydrogen` in place of one level's equation,
and charge conservation nₑ = n(H⁺) + n_H m(T, nₑ), `metals(T, ne)` returning the metal electrons per hydrogen of every cell:
the paper's eq. A.1-A.5. For a given nₑ the first two are linear in the populations and are solved exactly
(`_re_populations_at!`); what remains is G(nₑ) = nₑ − n(H⁺)(nₑ) − n_H m(nₑ) = 0, which rises with nₑ (fewer protons and metal
electrons), so its root is unique and bracketed by (0, n_H (1 + 2 Σα)]. It is bracketed from the starting nₑ by factors of
10 and found by Illinois regula falsi in ln nₑ to `tolerance`, all cells together (threaded; `metals` once per step).
Returns the iterations of every cell (-1 where it did not converge).
"""
function solve_rate_equations!(populations::AbstractMatrix,ne::AbstractVector,atom::RateAtom,rates::RadiativeRates,
        temperature::AbstractVector,hydrogen::AbstractVector,metals;tolerance::Float64=1e-10,max_iterations::Int=200)
    K=nlevels(atom); n=length(ne)
    size(populations)==(K,n) && length(temperature)==n==length(hydrogen) || throw(DimensionMismatch("rate equation inputs differ in size"))
    replaced=[argmax(@view populations[:,i]) for i in 1:n]          # the level whose equation gives way to conservation
    G=zeros(n)
    function residual!(G,lne,cells)
        e=exp.(lne); m=metals(temperature[cells],e[cells])
        Threads.@threads for chunk in collect(Iterators.partition(eachindex(cells),max(1,cld(length(cells),4Threads.nthreads()))))
            P0=zeros(K,K); P1=zeros(K,K); P2=zeros(K,K); A=zeros(K,K); b=zeros(K)
            for q in chunk
                i=cells[q]
                _re_rate_parts!(P0,P1,P2,atom,rates,i,temperature[i])
                _re_populations_at!(@view(populations[:,i]),A,b,P0,P1,P2,e[i],hydrogen[i],replaced[i])
                G[i]=e[i]-populations[K,i]-hydrogen[i]*m[q]
            end
        end
        G
    end
    x=log.(Float64.(ne)); all=collect(1:n)
    residual!(G,x,all); g=copy(G)
    # bracket: lo with G < 0, hi with G > 0, by factors of 10 from the start
    lo=copy(x); glo=copy(g); hi=copy(x); ghi=copy(g)
    open_=[i for i in all if !(g[i]>0)]; xl=copy(x)
    for _ in 1:80
        isempty(open_) && break
        xl[open_].+=log(10.0); residual!(G,xl,open_)
        for i in open_; G[i]>0 && (hi[i]=xl[i]; ghi[i]=G[i]); end
        open_=[i for i in open_ if !(G[i]>0)]
    end
    open_=[i for i in all if !(g[i]<0)]; xl=copy(x)
    for _ in 1:80
        isempty(open_) && break
        xl[open_].-=log(10.0); residual!(G,xl,open_)
        for i in open_; G[i]<0 && (lo[i]=xl[i]; glo[i]=G[i]); end
        open_=[i for i in open_ if !(G[i]<0)]
    end
    iterations=fill(-1,n); side=zeros(Int,n)
    active=[i for i in all if glo[i]<0 && ghi[i]>0]
    for i in all; (g[i]==0) && (iterations[i]=0; active=setdiff(active,[i])); end
    xt=copy(x)
    for it in 1:max_iterations
        isempty(active) && break
        for i in active; xt[i]=(lo[i]*ghi[i]-hi[i]*glo[i])/(ghi[i]-glo[i]); end
        residual!(G,xt,active)
        still=Int[]
        for i in active
            if G[i]<0
                lo[i]=xt[i]; glo[i]=G[i]; side[i]==-1 && (ghi[i]*=0.5); side[i]=-1
            else
                hi[i]=xt[i]; ghi[i]=G[i]; side[i]==1 && (glo[i]*=0.5); side[i]=1
            end
            if hi[i]-lo[i]<=tolerance || abs(G[i])<=1e-14*exp(xt[i])
                iterations[i]=it; ne[i]=exp(xt[i])
            else
                push!(still,i)
            end
        end
        active=still
    end
    # the populations of the final nₑ of every cell (the last residual call may have been at another nₑ)
    done=[i for i in all if iterations[i]>=0]; residual!(G,log.(Float64.(ne)),done)
    iterations
end

"""Populations of one cell at nₑ = `e`: the rate equations with particle conservation Σ x = `nh` in place of level `r`'s
equation, solved exactly (linear in x); tiny negative round-off is clipped."""
function _re_populations_at!(x,A,b,P0,P1,P2,e,nh,r)
    K=length(x); fill!(A,0.0); fill!(b,0.0)
    for a in 1:K, c in 1:K
        a==c && continue
        p=P0[a,c]+e*P1[a,c]+e^2*P2[a,c]                              # rate a -> c
        A[a,a]-=p; A[c,a]+=p
    end
    for c in 1:K; A[r,c]=1.0; end; b[r]=nh
    _re_solve!(A,b)
    for c in 1:K; x[c]=max(b[c],0.0); end
    x
end

"""Solve A x = b in place (Gaussian elimination with partial pivoting); `b` returns x."""
function _re_solve!(A,b)
    N=length(b)
    @inbounds for k in 1:N
        p=k; v=abs(A[k,k])
        for r in k+1:N; abs(A[r,k])>v && (p=r; v=abs(A[r,k])); end
        if p!=k
            for c in 1:N; A[k,c],A[p,c]=A[p,c],A[k,c]; end
            b[k],b[p]=b[p],b[k]
        end
        piv=A[k,k]
        for r in k+1:N
            f=A[r,k]/piv; f==0 && continue
            for c in k:N; A[r,c]-=f*A[k,c]; end
            b[r]-=f*b[k]
        end
    end
    @inbounds for k in N:-1:1
        s=b[k]; for c in k+1:N; s-=A[k,c]*b[c]; end; b[k]=s/A[k,k]
    end
    b
end

"""
    radiative_rates_1p5d(atom, atmosphere, populations; nmu=3, nphi=4) -> RadiativeRates

The radiative rates of every cell of `atmosphere` (cells in the order of `LinearIndices(size(atmosphere.temperature))`) from
the radiation field of the hydrogen `populations` (nz, nx, ny, K): every column a plane-parallel atmosphere, rays at `nmu`
Gauss-Legendre μ and `nphi` azimuths in both hemispheres, one formal solution per ray and wavelength (no iteration of J).
Lines in complete redistribution with Doppler shifts n·v; continua with the background opacity of Muspel. Threaded over
the columns. In the Muspel extension.
"""
function radiative_rates_1p5d end

"""LTE populations (Saha-Boltzmann) of the atom at (T, nₑ) holding `hydrogen` nuclei in total, K × n."""
function lte_populations(atom::RateAtom,temperature::AbstractVector,ne::AbstractVector,hydrogen::AbstractVector)
    K=nlevels(atom); out=zeros(K,length(ne))
    for i in eachindex(ne)
        s=0.0
        for k in 1:K-1; out[k,i]=_re_saha(atom,k,temperature[i])*ne[i]; s+=out[k,i]; end
        out[K,i]=1.0; s+=1.0
        out[:,i].*=hydrogen[i]/s
    end
    out
end

"""Metal electrons per hydrogen at (T, nₑ) from the Wittmann library (He to Ni in LTE, `witt_metal_electrons_parallel`)."""
function metal_electrons(eos::WittmannEOS,temperature::AbstractVector,ne::AbstractVector;threads::Integer=Threads.nthreads())
    fn=Libdl.dlsym(Libdl.dlopen(eos.library),:witt_metal_electrons_parallel;throw_error=false)
    fn===nothing && throw(ArgumentError("the Wittmann library $(eos.library) has no metal electrons: rebuild it with scripts/build_wittmann_backend.jl"))
    t=Array{Float64}(temperature); e=Array{Float64}(ne); m=zeros(length(t))
    status=ccall(fn,Cint,(Cstring,Ptr{Cdouble},Ptr{Cdouble},Ptr{Cdouble},Csize_t,Cint),eos.partition_functions,t,e,m,length(t),Cint(threads))
    status==0 || throw(ErrorException("metal electrons failed for one or more cells"))
    m
end
