# Charge conservation with FFNO hydrogen (docs/charge-conservation/README.md): the electron density of a given atmosphere is
# iterated to nₑ = n(H⁺) − n(H⁻) + n(H₂⁺) + metal electrons, with the FFNO's hydrogen ionization (Bjørgen et al. 2019, A&A 631,
# A33, eq. A.5) and H⁻, H₂, H₂⁺ and the metals in LTE (WittBifrostEOS `witt_charge_balance_parallel`). Forward only.

"""`[charge_conservation]`, forward synthesis of a given atmosphere only (`docs/charge-conservation/README.md`)."""
struct ChargeConservationConfig
    max_iterations::Int
    tolerance_dex::Float64       # stop when every cell's log10 nₑ moved by less than this
    damping::Float64             # ω of the damped step
    acceleration::Symbol         # :secant or :none
    max_step_dex::Float64        # largest secant step
    checkpoint_directory::String # nₑ of each finished iteration, one file per rank; "" none
    method::Symbol               # :balance (charge balance at the FFNO's ionization) or :rate_equations (Bjørgen et al. App. A)
    hydrogen_atom_file::String   # :rate_equations: the H model atom (YAML) of its rates
    j_mu::Int                    # :rate_equations: Gauss-Legendre μ per hemisphere of the radiation field
    j_azimuths::Int              # :rate_equations: azimuths of the radiation field
end
ChargeConservationConfig(iterations,tolerance,damping,acceleration,step,directory)=
    ChargeConservationConfig(iterations,tolerance,damping,acceleration,step,directory,:balance,"",3,4)

const _CHARGE_KEYS=("enabled","max_iterations","tolerance_dex","damping","acceleration","max_step_dex","checkpoint_directory",
    "method","hydrogen_atom_file","j_mu","j_azimuths")

function _charge_conservation(raw,forward_only::Bool,base::AbstractString)
    raw===nothing && return nothing
    raw isa AbstractDict || throw(ArgumentError("[charge_conservation] must be a table"))
    unknown=setdiff(collect(keys(raw)),collect(_CHARGE_KEYS))
    isempty(unknown) || throw(ArgumentError("unknown key(s) in [charge_conservation]: $(join(sort(unknown),", "))"))
    Bool(get(raw,"enabled",true)) || return nothing
    forward_only || throw(ArgumentError("[charge_conservation] is for forward synthesis only: an inversion's gradient would "*
        "have to pass through the nₑ fixed point"))
    iterations=Int(get(raw,"max_iterations",15)); tolerance=Float64(get(raw,"tolerance_dex",1.0e-3))
    damping=Float64(get(raw,"damping",0.5)); step=Float64(get(raw,"max_step_dex",0.5))
    acceleration=Symbol(get(raw,"acceleration","secant"))
    iterations>=1 || throw(ArgumentError("charge_conservation.max_iterations must be positive"))
    isfinite(tolerance) && tolerance>0 || throw(ArgumentError("charge_conservation.tolerance_dex must be positive"))
    0<damping<=1 || throw(ArgumentError("charge_conservation.damping must be in (0, 1]"))
    isfinite(step) && step>0 || throw(ArgumentError("charge_conservation.max_step_dex must be positive"))
    acceleration in (:secant,:none) || throw(ArgumentError("charge_conservation.acceleration must be \"secant\" or \"none\""))
    directory=String(get(raw,"checkpoint_directory",""))
    directory=isempty(directory)||isabspath(directory) ? directory : normpath(joinpath(base,directory))
    method=Symbol(get(raw,"method","balance"))
    method in (:balance,:rate_equations) || throw(ArgumentError("charge_conservation.method must be \"balance\" or \"rate_equations\""))
    atom=String(get(raw,"hydrogen_atom_file",""))
    atom=isempty(atom)||isabspath(atom) ? atom : normpath(joinpath(base,atom))
    method===:rate_equations && !isfile(atom) && throw(ArgumentError(
        "charge_conservation.method = \"rate_equations\" needs hydrogen_atom_file (the H model atom, YAML); not found: \"$atom\""))
    nmu=Int(get(raw,"j_mu",3)); nphi=Int(get(raw,"j_azimuths",4))
    nmu>=1 && nphi>=1 || throw(ArgumentError("charge_conservation.j_mu and j_azimuths must be positive"))
    ChargeConservationConfig(iterations,tolerance,damping,acceleration,step,directory,method,atom,nmu,nphi)
end

"""Refuse what charge conservation cannot be combined with; called once the whole configuration is read."""
function _check_charge_conservation(cc::ChargeConservationConfig,equilibrium,view,given)
    # As Bjørgen et al. (2019) with MURaM: the model's T and density are kept and only nₑ is solved. A given atmosphere has its
    # ρ; with only T on heights, HSEMHS's column HSE sets P and ρ once and they stay (no hydrostatic feedback).
    equilibrium.backend=="given" || (equilibrium.backend=="HSEMHS" && equilibrium.model===:column_hse && equilibrium.mode===:column_hse_z) ||
        throw(ArgumentError("[charge_conservation] is for a given atmosphere (ρ, or nₑ with ρ or P, an IRIS/MURaM or MULTI3D "*
            "snapshot) or for T on heights with HSEMHS's column HSE (column-hse-z), which sets ρ once; not for $(equilibrium.backend) "*
            "$(equilibrium.mode)"))
    is_vertical(view) || throw(ArgumentError("[charge_conservation] needs a vertical view ([view] mu = 1)"))
    given===nothing || !(haskey(given.files,"H") || haskey(given.files,:H)) || throw(ArgumentError(
        "[charge_conservation] needs the FFNO's hydrogen: remove H from [population.given.files]"))
    cc
end

charge_conservation_enabled(config)=hasproperty(config,:charge_conservation) && config.charge_conservation!==nothing

"""
    charge_balance(eos, temperature, ratio, hydrogen; ne_guess=nothing, threads=Threads.nthreads())

Per cell (arrays of one shape, SI): the electron density at which the total hydrogen `hydrogen` [m⁻³] is held with the
ionization ratio `ratio` = n(H⁺)/n(H I) given, H⁻, H₂ and H₂⁺ in LTE relative to H I and H⁺ and He to Ni in LTE (the Wittmann
library's `witt_charge_balance_parallel`). Returns `(ne, neutral, protons, hminus, h2, h2plus, pgas)`: H I and H⁺ are what is
left of the hydrogen in atoms, H₂ counts molecules, P [Pa] is the gas pressure of that state.
"""
function charge_balance(eos::WittmannEOS,temperature,ratio,hydrogen;ne_guess=nothing,threads::Integer=Threads.nthreads())
    fn=Libdl.dlsym(Libdl.dlopen(eos.library),:witt_charge_balance_parallel;throw_error=false)
    fn===nothing && throw(ArgumentError("the Wittmann library $(eos.library) has no charge balance: rebuild it with "*
        "scripts/build_wittmann_backend.jl"))
    size(ratio)==size(temperature)==size(hydrogen) || throw(DimensionMismatch("charge balance inputs differ in shape"))
    t=Array{Float64}(temperature); r=Array{Float64}(ratio); n=Array{Float64}(hydrogen)
    guess=ne_guess===nothing ? nothing : Array{Float64}(ne_guess)
    out=ntuple(_->zeros(size(t)),7); evaluations=zeros(Cint,size(t))
    status=ccall(fn,Cint,(Cstring,Ptr{Cdouble},Ptr{Cdouble},Ptr{Cdouble},Ptr{Cdouble},Ptr{Cdouble},Ptr{Cdouble},Ptr{Cdouble},
            Ptr{Cdouble},Ptr{Cdouble},Ptr{Cdouble},Ptr{Cdouble},Ptr{Cint},Csize_t,Cint),
        eos.partition_functions,t,r,n,guess===nothing ? C_NULL : guess,out[1],out[2],out[3],out[4],out[5],out[6],out[7],
        evaluations,length(t),Cint(threads))
    if status!=0
        bad=findfirst(<(0),evaluations)
        where_=bad===nothing ? "" : ": first at T=$(t[bad]) K, n(H+)/n(H I)=$(r[bad]), n_H=$(n[bad]) m^-3"
        throw(ErrorException("charge balance failed for $(count(<(0),evaluations)) cell(s)$where_"))
    end
    (ne=out[1],neutral=out[2],protons=out[3],hminus=out[4],h2=out[5],h2plus=out[6],pgas=out[7],evaluations=evaluations)
end

# ---------------------------------------------------------------------------------------------------------------------
# The H prediction of each iteration
# ---------------------------------------------------------------------------------------------------------------------

"""H prediction through the population mesh with the GPU service on rank 0, nₑ only changing between calls: the mesh features
of the starting atmosphere are built once (their corona and deep extensions are the costly part) and only their nₑ channel is
updated; the mesh populations are scattered by x slab and every rank maps its own columns back to their heights."""
mutable struct _ChargeMeshPredictor
    backend::RootDistributedPopulationModel
    levels::Int
    mesh::Vector{Float64}        # on every rank
    cubic::Bool
    root_atmosphere::Any         # rank 0: the global atmosphere, nₑ replaced every call
    features::Any                # rank 0: (6, nmesh, nx, ny)
    started::Bool                # every rank: the first call (the collective gather of the atmosphere) is done
end

"""H prediction through `predict_distributed_populations!` (any backend)."""
struct _ChargeGenericPredictor
    backend::AbstractDistributedPopulationModel
end

function _charge_predictor(backend,distributed,context)
    mesh_model(m)=m isa MeshPopulationModel && m.adaptive===nothing
    fast=backend isa RootDistributedPopulationModel &&
        mpi_broadcast(isroot(context) ? mesh_model(backend.root_model) &&
            _mesh_active(backend.root_model,distributed.local_atmosphere) : nothing,context)
    fast || return _ChargeGenericPredictor(backend)
    mesh,cubic=mpi_broadcast(isroot(context) ? (Float64.(backend.root_model.mesh),backend.root_model.interpolation===:cubic) :
        nothing,context)
    _ChargeMeshPredictor(backend,backend.levels,mesh,cubic,nothing,nothing,false)
end

_predict_hydrogen!(out,p::_ChargeGenericPredictor,distributed,context)=predict_distributed_populations!(out,p.backend,distributed,context)

function _predict_hydrogen!(out,p::_ChargeMeshPredictor,distributed,context)
    a=distributed.local_atmosphere; g=distributed.global_grid; shape=(nlevels(g),length(g.x),length(g.y))
    if !p.started
        global_atmosphere=gather_atmosphere(distributed,context)            # collective, once
        if isroot(context)
            p.root_atmosphere=global_atmosphere
            p.features=_mesh_features(p.backend.root_model,global_atmosphere)
        end
        p.started=true
    else
        ne=gather_field(_field(a.ne,distributed.tile,shape),context;tag=381)
        if isroot(context)
            p.root_atmosphere.ne.=ne
            _mesh_update_ne!(p.features,p.backend.root_model,p.root_atmosphere)
        end
    end
    T=eltype(out); nm=length(p.mesh)
    coordinator=RootGPUCoordinator(() -> begin
        try
            _mesh_predict!(p.backend.root_model,p.root_atmosphere,p.features,T,p.levels)
        catch e
            e isa NonFiniteFeaturesError || rethrow()
            nothing
        end
    end;launcher_rank=context.root)
    pm=launch_gpu!(coordinator,context)
    mpi_broadcast(isroot(context) ? pm===nothing : nothing,context) && return nothing
    packed=isroot(context) ? permutedims(pm,(1,4,2,3)) : nothing
    field=distribute_field(T,packed,(nm,p.levels,shape[2],shape[3]),context;tag=382)
    _mesh_to_columns!(out,p.mesh,permutedims(field.values,(1,3,4,2)),a.z,p.cubic)
end

# ---------------------------------------------------------------------------------------------------------------------
# Statistics (reductions only: nothing is gathered)
# ---------------------------------------------------------------------------------------------------------------------

const _CHARGE_HISTOGRAM_EDGES=collect(-12.0:0.05:2.0)       # log10 |step| [dex]

"""Median of `values` over all ranks from a histogram of log10 |value| (resolution 0.05 dex)."""
function _charge_global_median(values,context)
    counts=zeros(Int,length(_CHARGE_HISTOGRAM_EDGES)+1)
    for v in values
        lv=v>0 ? log10(v) : -Inf
        counts[searchsortedlast(_CHARGE_HISTOGRAM_EDGES,lv)+1]+=1
    end
    counts=allreduce_sum(counts,context); half=sum(counts)/2; running=0
    for (i,c) in enumerate(counts)
        running+=c
        running>=half && return i==1 ? 0.0 : i>length(_CHARGE_HISTOGRAM_EDGES) ? exp10(_CHARGE_HISTOGRAM_EDGES[end]) :
            exp10(_CHARGE_HISTOGRAM_EDGES[i-1]+0.025)
    end
    0.0
end

_charge_min(v,context)=-allreduce_max(-Float64(minimum(v;init=Inf)),context)
_charge_max(v,context)=allreduce_max(Float64(maximum(v;init=-Inf)),context)

# ---------------------------------------------------------------------------------------------------------------------
# Checkpoints: one file per rank, its slab's log10 nₑ and the previous step
# ---------------------------------------------------------------------------------------------------------------------

_charge_checkpoint_file(directory,context)=joinpath(directory,"rank_$(lpad(context.rank,5,'0')).jls")

function _charge_save(directory,context,state)
    isempty(directory) && return nothing
    mkpath(directory); path=_charge_checkpoint_file(directory,context)
    temporary=path*".partial"; open(io->serialize(io,state),temporary,"w"); mv(temporary,path;force=true)
    nothing
end

"""The state of the last iteration every rank finished, or `nothing` (no checkpoint, or one of another atmosphere)."""
function _charge_restore(directory,context,shape,reference)
    isempty(directory) && return nothing
    path=_charge_checkpoint_file(directory,context)
    state=isfile(path) ? try open(deserialize,path) catch; nothing end : nothing
    ok=state!==nothing && state.shape==shape && state.reference==reference
    iteration=ok ? state.iteration : -1
    allreduce_max(ok ? 0 : 1,context)==0 || return nothing
    _charge_min([iteration],context)==_charge_max([iteration],context) || return nothing
    state
end

# ---------------------------------------------------------------------------------------------------------------------
# The loop
# ---------------------------------------------------------------------------------------------------------------------

"""
    predict_initial_populations!(workspace, populations, equilibrium, distributed, context, config, eos)

The populations of the starting atmosphere, as a model factory needs them before it builds the synthesis: with
`[charge_conservation]` from `charge_conservation!`, otherwise one `predict_distributed_populations!`.
"""
function predict_initial_populations!(workspace,populations,equilibrium,distributed,context,config,eos)
    charge_conservation_enabled(config) || return predict_distributed_populations!(cartesian_populations(workspace),
        populations,distributed,context)
    charge_conservation!(workspace,populations,equilibrium,distributed,context,config.charge_conservation,eos)
end

"""
    charge_conservation!(workspace, populations, equilibrium, distributed, context, cc, eos)

Iterate the electron density of a given atmosphere (`GivenAtmosphereBackend`), or of T on heights after HSEMHS's column HSE
(`HSEMHSBackend`, column-hse-z), after `reconstruct_equilibrium!`, to charge conservation; T and ρ stay fixed, as in
Bjørgen et al. (2019), with the FFNO's hydrogen (docs/charge-conservation/README.md). Each iteration predicts H at the current nₑ, takes
its ionization ratio n(H⁺)/n(H I) to `charge_balance` with the total hydrogen ρ/(mass per H), and moves log10 nₑ toward the
balance's (damped, or a safeguarded per-cell secant step). At the end the H levels are rescaled to the balance's H I and H⁺,
nₑ, P, the continuum hydrogen, χ₅₀₀ and log τ₅₀₀ are the balance's, and every other species is predicted at that nₑ. Returns
the workspace populations; the summary is in `equilibrium.provenance["charge_conservation"]`.
"""
function charge_conservation!(workspace,populations,equilibrium::Union{GivenAtmosphereBackend,HSEMHSBackend},distributed,context,
        cc::ChargeConservationConfig,eos::WittmannEOS)
    started=time()
    a=distributed.local_atmosphere; S=eltype(a.temperature)
    out=cartesian_populations(workspace)
    haskey(out,:H) || throw(ArgumentError("charge conservation needs the FFNO's H populations"))
    hmodel=populations isa CompositeDistributedPopulationModel ? populations.models[:H] : populations
    predictor=_charge_predictor(hmodel,distributed,context)
    temperature=Array{Float64}(a.temperature); nh=Array{Float64}(a.rho)./_GIVEN_MASS_PER_H_KG
    ne_initial=copy(a.ne); x=log10.(Array{Float64}(a.ne)); x0=copy(x)
    xprev=nothing; hprev=nothing; first_iteration=0
    g=distributed.global_grid; shape=(nlevels(g),length(g.x),length(g.y))
    reference=(hash(temperature),hash(nh))
    restored=_charge_restore(cc.checkpoint_directory,context,size(x),reference)
    if restored!==nothing
        x.=restored.x; x0.=restored.x0; ne_initial.=restored.ne_initial; xprev=restored.xprev; hprev=restored.hprev
        first_iteration=restored.iteration+1
        _forward_stage(context,"charge_conservation resumed after iteration $(restored.iteration)")
    end
    _forward_stage(context,"charge_conservation begin max_iterations=$(cc.max_iterations) tolerance_dex=$(cc.tolerance_dex) "*
        "acceleration=$(cc.acceleration) predictor=$(predictor isa _ChargeMeshPredictor ? "mesh_cached" : "generic")")
    history=Dict{String,Any}[]; balance=nothing; converged=false; last_step=zeros(size(x)); iteration=first_iteration-1
    rate_atom=cc.method===:rate_equations ? read_rate_atom(cc.hydrogen_atom_file) : nothing; newton_failed=0
    cold=temperature.<1.0e4
    for k in first_iteration:cc.max_iterations-1
        iteration=k; t0=time()
        a.ne.=S.(exp10.(x))
        _predict_hydrogen!(out[:H],predictor,distributed,context)===nothing && throw(ArgumentError(
            "charge conservation: the FFNO input holds NaN or Inf at iteration $k"))
        predicted=time()-t0
        p=out[:H]; bound=dropdims(sum(@view(p[:,:,:,1:end-1]);dims=4);dims=4); protons=Array{Float64}(p[:,:,:,end])
        balance=cc.method===:rate_equations ? _charge_rate_step(rate_atom,a,p,temperature,nh,x,eos,cc) :
            charge_balance(eos,temperature,protons./bound,nh;ne_guess=exp10.(x))
        cc.method===:rate_equations && (newton_failed=allreduce_sum(balance.failed,context))
        h=log10.(balance.ne).-x; habs=abs.(h); last_step.=habs
        # statistics over all ranks
        max_step=_charge_max(habs,context); median_step=_charge_global_median(habs,context)
        above=allreduce_sum(count(>(cc.tolerance_dex),habs),context)
        scale=(balance.neutral.+balance.protons)./(bound.+protons)
        fraction=balance.protons./(balance.neutral.+balance.protons)
        change=log10.(balance.ne).-x0
        record=Dict{String,Any}("iteration"=>k,"max_step_dex"=>max_step,"median_step_dex"=>median_step,"cells_above_tolerance"=>above,
            "log10_ne_min"=>_charge_min(log10.(balance.ne),context),"log10_ne_max"=>_charge_max(log10.(balance.ne),context),
            "change_from_initial_dex_min"=>_charge_min(change,context),"change_from_initial_dex_max"=>_charge_max(change,context),
            "change_from_initial_dex_min_below_1e4K"=>_charge_min(change[cold],context),
            "change_from_initial_dex_max_below_1e4K"=>_charge_max(change[cold],context),
            "hydrogen_rescaling_min"=>_charge_min(scale,context),"hydrogen_rescaling_max"=>_charge_max(scale,context),
            "proton_fraction_min"=>_charge_min(fraction,context),"proton_fraction_max"=>_charge_max(fraction,context))
        cc.method===:rate_equations && (record["newton_failed_cells"]=newton_failed)
        converged=max_step<=cc.tolerance_dex
        damped=0
        if !converged && k<cc.max_iterations-1
            xnew=similar(x)
            @inbounds for i in eachindex(x)
                step=cc.damping*h[i]
                if cc.acceleration===:secant && xprev!==nothing
                    dh=h[i]-hprev[i]; dx=x[i]-xprev[i]
                    if abs(dh)>1e-12 && abs(dx)>1e-14
                        s=-h[i]*dx/dh
                        if isfinite(s) && abs(s)<=cc.max_step_dex && sign(s)==sign(h[i])
                            step=s
                        else
                            damped+=1
                        end
                    else
                        damped+=1
                    end
                else
                    damped+=1
                end
                xnew[i]=x[i]+step
            end
            xprev=copy(x); hprev=h; x.=xnew
            _charge_save(cc.checkpoint_directory,context,(iteration=k,x=x,x0=x0,ne_initial=ne_initial,xprev=xprev,hprev=hprev,
                shape=size(x),reference=reference))
        end
        record["damped_cells"]=allreduce_sum(damped,context); record["prediction_seconds"]=predicted
        record["seconds"]=time()-t0; push!(history,record)
        _forward_stage(context,"charge_conservation iteration=$k max_step_dex=$(round(max_step;sigdigits=4)) "*
            "median_step_dex=$(round(median_step;sigdigits=3)) cells_above_tolerance=$above damped=$(record["damped_cells"]) "*
            "log10_ne=[$(round(record["log10_ne_min"];digits=2)),$(round(record["log10_ne_max"];digits=2))] "*
            "change_dex_below_1e4K=[$(round(record["change_from_initial_dex_min_below_1e4K"];digits=3)),"*
            "$(round(record["change_from_initial_dex_max_below_1e4K"];digits=3))] "*
            "H_rescaling=[$(round(record["hydrogen_rescaling_min"];sigdigits=4)),$(round(record["hydrogen_rescaling_max"];sigdigits=4))] "*
            "seconds=$(round(record["seconds"];digits=1))")
        converged && break
    end
    balance===nothing && throw(ArgumentError("charge conservation: no iteration ran (checkpoint at max_iterations?)"))
    converged || (isroot(context) && @warn "charge conservation did not reach $(cc.tolerance_dex) dex in $(cc.max_iterations) "*
        "iterations: the last step is written per cell (charge_conservation_last_step_dex)")
    # the final state: the rate equations' populations, or the last H prediction rescaled to the balance's H I and H⁺; and the
    # nₑ, P and hydrogen of that solution
    p=out[:H]
    if cc.method===:rate_equations
        p.=S.(balance.levels)
    else
        bound=sum(@view(p[:,:,:,1:end-1]);dims=4)
        p[:,:,:,1:end-1].*=reshape(S.(balance.neutral),size(bound))./bound
        p[:,:,:,end].=S.(balance.protons)
    end
    a.ne.=S.(balance.ne); a.pgas.=S.(balance.pgas)
    a.h_neutral=S.(balance.neutral); a.h_proton=S.(balance.protons)
    a.chi500=S.(given_chi500(a.temperature,a.ne,a.h_neutral,a.h_proton))
    _given_columns!(a)
    equilibrium isa GivenAtmosphereBackend && (equilibrium.hydrogen=nothing)   # the synthesis reads the atmosphere's hydrogen
    equilibrium.charge=(ne_initial=ne_initial,converged=UInt8.(last_step.<=cc.tolerance_dex),last_step_dex=Float32.(last_step))
    for species in keys(out)
        species===:H && continue
        model=populations isa CompositeDistributedPopulationModel ? populations.models[species] : populations
        predict_distributed_populations!(out[species],model,distributed,context)===nothing && throw(ArgumentError(
            "charge conservation: the FFNO input holds NaN or Inf for $species"))
    end
    equilibrium.provenance["charge_conservation"]=Dict{String,Any}("converged"=>converged,"iterations"=>iteration+1,
        "resumed_after"=>first_iteration-1,
        "max_iterations"=>cc.max_iterations,"tolerance_dex"=>cc.tolerance_dex,"damping"=>cc.damping,
        "acceleration"=>String(cc.acceleration),"max_step_dex"=>cc.max_step_dex,"history"=>history,
        "seconds"=>time()-started)
    _forward_stage(context,"charge_conservation done converged=$converged iterations=$(iteration+1) "*
        "seconds=$(round(time()-started;digits=1))")
    out
end

"""
One iteration's solution with the rate equations (Bjørgen et al. 2019, App. A, without M-ALI): the radiative rates from a
1.5D radiation field through the FFNO's populations `p` (nz, nx, ny, K) at the current nₑ, then per cell the Newton-Raphson
on the rate equations, particle conservation (all hydrogen in atoms, eq. A.3) and charge conservation with LTE metals
(eq. A.5), started from the FFNO's populations scaled to n_H and the current nₑ. Returns the fields of a charge balance
(nₑ, H I, H⁺, P) and the level populations, and the cells whose Newton step did not converge (`failed`; they keep the
last iterate).
"""
function _charge_rate_step(atom,a,p,temperature,nh,x,eos,cc)
    K=nlevels(atom); dims=size(temperature); n=prod(dims)
    size(p,4)==K || throw(DimensionMismatch("the FFNO's H has $(size(p,4)) levels; the rate atom $(atom.file) has $K"))
    rates=radiative_rates_1p5d(atom,a,p;nmu=cc.j_mu,nphi=cc.j_azimuths)
    P=Matrix{Float64}(reshape(permutedims(Float64.(p),(4,1,2,3)),K,n))
    total=vec(sum(P;dims=1)); P.*=reshape(vec(nh)./total,1,n)
    ne=vec(exp10.(x))
    its=solve_rate_equations!(P,ne,atom,rates,vec(temperature),vec(nh),(t,e)->metal_electrons(eos,t,e))
    levels=permutedims(reshape(P,K,dims...),(2,3,4,1))
    neutral=reshape(vec(sum(@view(P[1:K-1,:]);dims=1)),dims); protons=reshape(P[K,:],dims)
    ne=reshape(ne,dims)
    pgas=(nh.*_GIVEN_TOTAL_ABUNDANCE.+ne).*_KB_SI.*temperature          # all hydrogen in atoms (eq. A.3)
    (ne=ne,neutral=neutral,protons=protons,pgas=pgas,levels=levels,failed=count(<(0),its))
end
