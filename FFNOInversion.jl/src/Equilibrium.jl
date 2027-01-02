"""Atmospheric equilibrium reconstruction behind one interface.

HSEMHS is the only production backend (`[equilibrium] backend = "HSEMHS"`); the
abstract interface also admits test doubles. A backend owns its solver state and
communicators; FFNO owns MPI, threads and the phase order (controls, equilibrium,
populations, synthesis, observation).

    backend = prepare_equilibrium(config, distributed, context)        # collective, once
    outcome = reconstruct_equilibrium!(backend, distributed, context)  # collective, every evaluation
    close_equilibrium!(backend)                                        # collective

`reconstruct_equilibrium!` fills `pgas`, `rho`, `ne`, `z`, `logtau500` and `chi500` of the
rank-local atmosphere from its temperature (and B) without changing T, B,
velocities or microturbulence, and returns an `EquilibriumOutcome` that is
identical on every rank. It does not throw for physics failures (EOS envelope,
non-finite or folded columns): `outcome.valid` is false and the fields are not
to be used.
"""
abstract type AbstractEquilibriumBackend end

function reconstruct_equilibrium! end
close_equilibrium!(::AbstractEquilibriumBackend) = nothing

"""Rank-identical result of one reconstruction. `detail` holds the backend's own
status (an `HSEMHS.EquilibriumStatus` for the HSEMHS backend)."""
struct EquilibriumOutcome
    valid::Bool
    reason::Symbol
    requested_model::Symbol
    effective_mode::Symbol
    steps::Int
    seconds::Float64
    messages::Vector{String}
    detail::Any
end

"""Whether an invalid `EquilibriumOutcome` rejects the trial (the solver treats it as infeasible, J = Inf) instead of
stopping the run: a Poisson solve that did not converge (`[equilibrium] on_nonconvergence = "reject_trial"`). Backends
add their own reasons."""
equilibrium_rejects_trial(backend,outcome::EquilibriumOutcome)=outcome.reason===:not_converged

# ---------------------------------------------------------------------------------------------------------------------
# configuration
# ---------------------------------------------------------------------------------------------------------------------

"""Parsed `[equilibrium]` section. `mode` is derived from the native vertical
coordinate and `model` (brief §2): column_hse_z, column_hse_ltau, column_hse_logm,
mhs_poisson_z, mhs_poisson_ltau, mhs_poisson_logm. The column options use HSEMHS's names, defaults and
semantics; HSEMHS is the authority on the pressure boundary."""
struct EquilibriumConfig
    backend::String
    model::Symbol
    mode::Symbol
    gravity_m_s2::Float64
    eos_table_file::String
    on_nonconvergence::Symbol
    column::Any                       # HSEMHS.ColumnZOptions or HSEMHS.ColumnTauOptions (= ColumnMassOptions)
    poisson::Any                      # model = "mhs": HSEMHS.PoissonZOptions, PoissonTauOptions or PoissonMassOptions; else nothing
    eos_model::String                 # "lte" (Wittmann) or "nlte" (HSEMHS eos.model: hydrogen ionization of Bifrost hion runs); the table must be of it
    align_reference::Symbol           # τ and mass axes, align = "ptot": :initial (fixed at the initial atmosphere's median), :median (of each solve) or :fixed (given)
    warm_start::Bool                  # model = "mhs" on τ and mass axes: each solve starts from the last valid one (HSEMHS start = :previous)
    layer_scales::Symbol              # model = "mhs": :initial (the weights' layer scales fixed at the initial atmosphere's) or :median (of each solve)
    density::Any                      # backend = "density" ([density]): its DensityConfig; else nothing
end
EquilibriumConfig(backend,model,mode,g,table,policy,column,poisson,eos_model,align_reference,warm_start,layer_scales)=
    EquilibriumConfig(backend,model,mode,g,table,policy,column,poisson,eos_model,align_reference,warm_start,layer_scales,nothing)
EquilibriumConfig(backend,model,mode,g,table,policy,column,poisson)=EquilibriumConfig(backend,model,mode,g,table,policy,column,poisson,"lte")
EquilibriumConfig(backend,model,mode,g,table,policy,column,poisson,eos_model)=
    EquilibriumConfig(backend,model,mode,g,table,policy,column,poisson,eos_model,:median)
EquilibriumConfig(backend,model,mode,g,table,policy,column,poisson,eos_model,align_reference,warm_start=false)=
    EquilibriumConfig(backend,model,mode,g,table,policy,column,poisson,eos_model,align_reference,warm_start,:median)

const _EQ_KEYS = ("backend","model","gravity_m_s2","eos_table_file","eos_model","on_nonconvergence","column_z","column_ltau","column_logm",
    "poisson")
# [equilibrium.poisson]: HSEMHS's Poisson options under their own names (PoissonZOptions on z, PoissonTauOptions on
# log τ, PoissonMassOptions with logm_cut on log m); warm_start and layer_scales are FFNO's
const _POISSON_SYMBOLS=(:cut_frame,:stop,:lm,:forcing,:precond,:damping)
const _POISSON_INTEGERS=(:max_steps,:n_consec,:gn_consec,:cg_maxit,:cg_cap,:klow,:qual_maxit,:polish)

"""`[equilibrium.poisson]` for the native axis: HSEMHS's options (unknown keys are HSEMHS's errors), `polish` 3 unless
given (Newton steps to the stationary point the adjoint differentiates), FFNO's `warm_start` (default
false) and `layer_scales` (`_fix_layer_scales!`): "initial" (default) or "median"."""
function _poisson_options(raw,height::Bool,mass::Bool)
    raw=Dict{String,Any}(raw); warm=Bool(pop!(raw,"warm_start",false))
    scales=Symbol(lowercase(String(pop!(raw,"layer_scales","initial"))))
    scales in (:initial,:median) || throw(ArgumentError("[equilibrium.poisson] layer_scales must be \"initial\" or \"median\", got \"$scales\""))
    height && warm && throw(ArgumentError("[equilibrium.poisson] warm_start applies to log tau and log m axes (HSEMHS start = :previous)"))
    fields=height ? fieldnames(HSEMHS.PoissonZOptions) : (fieldnames(HSEMHS.PoissonTauOptions)...,:logm_cut)
    unknown=[k for k in keys(raw) if !(Symbol(k) in fields) || (mass && k=="logtau_cut") || (!mass && k=="logm_cut")]
    isempty(unknown) || throw(ArgumentError("unknown key(s) in [equilibrium.poisson]: $(join(sort(unknown),", "))"))
    value(k,v)=k in _POISSON_SYMBOLS ? Symbol(lowercase(String(v))) : k in _POISSON_INTEGERS ? Int(v) : Float64(v)
    options=Dict{Symbol,Any}(Symbol(k)=>value(Symbol(k),v) for (k,v) in raw)
    haskey(options,:polish) || (options[:polish]=3)
    o=height ? HSEMHS.PoissonZOptions(;options...) : mass ? HSEMHS.PoissonMassOptions(;options...) : HSEMHS.PoissonTauOptions(;options...)
    o,warm,scales
end
const EOS_MODELS = ("lte","nlte")

"""`[equilibrium] eos_model`: "lte" (default) or "nlte", HSEMHS's `eos.model`; the EOS table is checked to be of it when loaded."""
function _eos_model(raw)
    model=lowercase(String(get(raw,"eos_model","lte")))
    model in EOS_MODELS || throw(ArgumentError("equilibrium.eos_model must be \"lte\" or \"nlte\", got \"$model\""))
    model
end
const _COLUMN_Z_KEYS = Dict("anchor"=>:anchor,"P_ref_pa"=>:P_ref,"z_ref_m"=>:z_ref,"n_sub"=>:n_sub,"adapt"=>:adapt,
    "rk_tol"=>:rk_tol,"n_sub_max"=>:n_sub_max,"tau_top"=>:tau_top,"H_max_m"=>:H_max)
const _COLUMN_LTAU_KEYS = Dict("align"=>:align,"align_reference"=>:align_reference)
const _COLUMN_LOGM_KEYS = Dict("align"=>:align,"align_reference"=>:align_reference)

"""
`align_reference` of `[equilibrium.column_ltau]` / `[equilibrium.column_logm]` (with align = "ptot"): the total pressure
the columns are aligned on. "initial" (default) fixes it at the median bottom total pressure of the initial atmosphere's
equilibrium, "median" takes the median of each reconstruction, a number is ln of the pressure in Pa. The median of many
columns is not differentiable at the scale of a solver step (the columns reorder around it), and its derivative is
taken as that of the middle column, so with "median" every derivative of the heights is wrong on a large map (the
heights of every column move with the reference). Returns (the column options' keyword arguments, the policy).
"""
function _align_reference(options)
    value=get(options,:align_reference,"initial")
    rest=Base.structdiff(options,NamedTuple{(:align_reference,)})
    get(options,:align,"ptot")=="ptot" || return (rest,:median)            # no alignment: nothing to fix
    value isa Real && return (merge(rest,(align_reference=Float64(value),)),:fixed)
    policy=Symbol(lowercase(String(value)))
    policy in (:initial,:median) || throw(ArgumentError("align_reference must be \"initial\", \"median\" or a number (ln Pa), got \"$value\""))
    (rest,policy)
end

function _option_value(field,value)
    field in (:anchor,:tau_top) && return Symbol(lowercase(String(value)))
    field===:align && return String(value)
    field===:align_reference && return value isa Real ? Float64(value) : String(value)
    field===:adapt && return Bool(value)
    field in (:n_sub,:n_sub_max) && return Int(value)
    Float64(value)
end

function _options(raw,keys,section)
    unknown=setdiff(collect(Base.keys(raw)),collect(Base.keys(keys)))
    isempty(unknown) || throw(ArgumentError("unknown key(s) in [$section]: $(join(sort(unknown),", "))"))
    (; (keys[k]=>_option_value(keys[k],v) for (k,v) in raw)...)
end

"""Parse `[equilibrium]` for native coordinate `vertical_coordinate`, relative to `base` (paths)."""
function _equilibrium_config(raw,vertical_coordinate::Symbol,base::AbstractString)
    unknown=setdiff(collect(keys(raw)),collect(_EQ_KEYS))
    isempty(unknown) || throw(ArgumentError("unknown key(s) in [equilibrium]: $(join(sort(unknown),", "))"))
    backend=String(get(raw,"backend","HSEMHS"))
    backend=="HSEMHS" || throw(ArgumentError("equilibrium.backend must be \"HSEMHS\" (the only equilibrium backend), got \"$backend\""))
    model=Symbol(lowercase(String(_required(raw,"model"))))
    model in (:column_hse,:mhs) || throw(ArgumentError("equilibrium.model must be \"column_hse\" or \"mhs\", got \"$model\""))
    height=vertical_coordinate===:z_m; mass=vertical_coordinate===:log10m
    model===:column_hse && haskey(raw,"poisson") && throw(ArgumentError("[equilibrium.poisson] needs model = \"mhs\""))
    poisson,warm,scales=model===:mhs ? _poisson_options(get(raw,"poisson",Dict{String,Any}()),height,mass) : (nothing,false,:median)
    suffix=height ? "z" : mass ? "logm" : "ltau"
    mode=Symbol(model===:column_hse ? "column_hse_" : "mhs_poisson_",suffix)
    g=Float64(get(raw,"gravity_m_s2",274.0)); isfinite(g)&&g>0 || throw(ArgumentError("equilibrium.gravity_m_s2 must be positive"))
    table=String(_required(raw,"eos_table_file")); table=isabspath(table) ? table : normpath(joinpath(base,table))
    policy=Symbol(lowercase(String(get(raw,"on_nonconvergence","reject_trial"))))
    policy in (:reject_trial,:abort) || throw(ArgumentError("equilibrium.on_nonconvergence must be reject_trial or abort"))
    column=if height
        haskey(raw,"column_ltau") && throw(ArgumentError("[equilibrium.column_ltau] does not apply to a native-z run ($mode)"))
        haskey(raw,"column_logm") && throw(ArgumentError("[equilibrium.column_logm] does not apply to a native-z run ($mode)"))
        cz=get(raw,"column_z",Dict{String,Any}())
        haskey(cz,"P_ref_pa") || throw(ArgumentError(
            "[equilibrium.column_z] P_ref_pa is required for $mode (HSEMHS column_hse.P_ref; the pressure boundary is set by HSEMHS)"))
        HSEMHS.ColumnZOptions(; _options(cz,_COLUMN_Z_KEYS,"equilibrium.column_z")...)
    elseif mass
        haskey(raw,"column_z") && throw(ArgumentError(
            "[equilibrium.column_z] does not apply to a native log-m run ($mode): P = g m sets the pressure"))
        haskey(raw,"column_ltau") && throw(ArgumentError("[equilibrium.column_ltau] does not apply to a native log-m run ($mode)"))
        options,align_reference=_align_reference(_options(get(raw,"column_logm",Dict{String,Any}()),_COLUMN_LOGM_KEYS,"equilibrium.column_logm"))
        HSEMHS.ColumnMassOptions(; options...)
    else
        haskey(raw,"column_logm") && throw(ArgumentError("[equilibrium.column_logm] does not apply to a native log-tau run ($mode)"))
        haskey(raw,"column_z") && throw(ArgumentError(
            "[equilibrium.column_z] does not apply to a native log-tau run ($mode): the τ-hydrostatic top closure sets the pressure"))
        options,align_reference=_align_reference(_options(get(raw,"column_ltau",Dict{String,Any}()),_COLUMN_LTAU_KEYS,"equilibrium.column_ltau"))
        HSEMHS.ColumnTauOptions(; options...)
    end
    errors=column isa HSEMHS.ColumnTauOptions ? HSEMHS.option_errors(column,[0.0,1.0]) :
        filter(e->!occursin("z_ref",e),HSEMHS.option_errors(column,[1.0,0.0]))     # z_ref is checked against the axis at prepare
    isempty(errors) || throw(ArgumentError("[equilibrium] options: "*join(errors,"; ")))
    EquilibriumConfig(backend,model,mode,g,table,policy,column,poisson,_eos_model(raw),height ? :median : align_reference,warm,scales)
end

hsemhs_mode_name(mode::Symbol) = replace(String(mode),"_"=>"-")
"""The column-HSE mode on the axis of an HSEMHS mode."""
_column_mode(mode::Symbol)=Symbol(replace(String(mode),"mhs_poisson_"=>"column_hse_"))

# ---------------------------------------------------------------------------------------------------------------------
# a given atmosphere: nₑ and hydrogen populations, no HSEMHS
# ---------------------------------------------------------------------------------------------------------------------

# Wittmann's abundances (ABUND_RAW and AMASS in WittBifrostEOS's deps/witt/witt_eos_cpp.cpp), so that a given atmosphere has the composition of the synthesis EOS
const _GIVEN_TOTAL_ABUNDANCE = 1.0950187898409673
const _GIVEN_MASS_PER_H_KG = 2.3396723599405787e-27
const _KB_SI = 1.380649e-23

"""χ₅₀₀ [m⁻¹] from T, nₑ, neutral H and protons (nz, nx, ny); the method is in the Muspel extension."""
function given_chi500 end

"""
Fill what can be derived without an EOS from an atmosphere's given nₑ (already in `a`), ρ, P and hydrogen populations (nz, nx, ny, level; the last level
the protons). A given field is never replaced. With Wittmann's composition, as RH's `MULTIatmos` and `convertScales`:

    n_H = Σ n, or ρ/(mass per H)      ρ = (mass per H) n_H, or (mass per H) (P/kT − nₑ)/Σ abundances      P = (n_H Σ abundances + nₑ) k T

nₑ itself is not derived from P and ρ here: it is a small difference of large numbers in the photosphere. `GivenAtmosphereBackend` takes a missing nₑ, and the
P and χ₅₀₀ that need it, from the EOS. Neutral hydrogen and protons are kept for the continuum and broadening when given.
"""
function set_given_inputs!(a;rho=nothing,pgas=nothing,hydrogen=nothing)
    T=eltype(a.temperature)
    nh=nothing
    if hydrogen!==nothing
        size(hydrogen)[1:3]==size(a.temperature) && size(hydrogen,4)>=2 || throw(DimensionMismatch(
            "hydrogen populations have size $(size(hydrogen)); expected $(size(a.temperature)) and at least two levels, the last the protons"))
        all(isfinite,hydrogen) && all(>=(0),hydrogen) && all(>(0),sum(hydrogen;dims=4)) || throw(ArgumentError(
            "hydrogen populations must be finite, not negative, and sum to a positive density"))
        a.h_neutral=dropdims(sum(@view(hydrogen[:,:,:,1:end-1]);dims=4);dims=4); a.h_proton=hydrogen[:,:,:,end]; nh=a.h_neutral.+a.h_proton
        rho===nothing || _warn_given_mismatch("rho",rho,nh.*T(_GIVEN_MASS_PER_H_KG))
    end
    a.rho=rho!==nothing ? rho : nh===nothing ? nothing : nh.*T(_GIVEN_MASS_PER_H_KG)
    a.pgas=pgas
    if a.ne!==nothing && (a.rho!==nothing || a.pgas!==nothing)
        if a.rho===nothing                  # nₑ and P: n_H is P/kT less the small nₑ, so this is well conditioned
            heavy=pgas./(T(_KB_SI).*a.temperature).-a.ne
            all(>(0),heavy) || throw(ArgumentError("the given pgas and ne leave no room for atoms at $(count(<=(0),heavy)) levels: P/kT must exceed ne"))
            a.rho=heavy./T(_GIVEN_TOTAL_ABUNDANCE).*T(_GIVEN_MASS_PER_H_KG)
        end
        _given_pressure!(a,nh)
        nh===nothing || (a.chi500=T.(given_chi500(a.temperature,a.ne,a.h_neutral,a.h_proton)))
    end
    a
end
set_given_state!(a,hydrogen)=set_given_inputs!(a;hydrogen=hydrogen)
set_given_density!(a,rho)=set_given_inputs!(a;rho=rho)

"""P from n_H (the given populations, else ρ) and nₑ, unless given; the given P is compared with it."""
function _given_pressure!(a,nh)
    T=eltype(a.temperature); density=nh===nothing ? a.rho./T(_GIVEN_MASS_PER_H_KG) : nh
    derived=(density.*T(_GIVEN_TOTAL_ABUNDANCE).+a.ne).*T(_KB_SI).*a.temperature
    a.pgas===nothing ? (a.pgas=derived) : _warn_given_mismatch("pgas",a.pgas,derived)
    a
end

"""Fields given together need not agree: each is used as given. A large disagreement is usually a mistake in the input, so say so."""
function _warn_given_mismatch(name,given,derived)
    worst=maximum(abs.(log10.(given).-log10.(derived)))
    worst>0.3 && @warn "the given $name differs from the other given fields' value by up to $(round(worst;digits=2)) dex; it is used as given" maxlog=1
    nothing
end

"""Fill the ρ and nₑ of an atmosphere that lacks them from the synthesis EOS at (T, P). A given field stays as given."""
function _given_eos_state!(a,synthesis_eos)
    temperature=Array{Float64,3}(a.temperature); pressure=Array{Float64,3}(a.pgas); rho=zeros(size(temperature)); ne=zeros(size(temperature))
    thermodynamics!(rho,ne,synthesis_eos,temperature,pressure)
    S=eltype(a.temperature)
    a.rho===nothing && (a.rho=S.(rho))
    a.ne===nothing && (a.ne=S.(ne))
    a
end

"""
Column mass [kg m⁻²] of every column of a given atmosphere, along the line of sight, as RH's `convertScales`: m₁ = P₁/(μ g) at the top, so that
P = μ g m there, and dm = (ρₖ₋₁+ρₖ)/2 · |dz|/μ below it. On a native column-mass axis it is the axis itself.
"""
function given_column_mass(a,gravity)
    T=eltype(a.temperature); nz,nx,ny=size(a.temperature); mu=a.grid.view.mu
    if vertical_coordinate(a.grid)===:log10m
        return repeat(reshape(T.(exp10.(native_depth(a.grid))),nz,1,1),1,nx,ny)
    end
    m=zeros(T,nz,nx,ny)
    for y in 1:ny, x in 1:nx
        m[1,x,y]=a.pgas[1,x,y]/(mu*gravity)
        for k in 2:nz
            m[k,x,y]=m[k-1,x,y]+(a.rho[k-1,x,y]+a.rho[k,x,y])/2*abs(a.z[k-1,x,y]-a.z[k,x,y])/mu
        end
    end
    m
end

"""
P [Pa] at which the Wittmann EOS gives `target` at T, on every level: ρ or nₑ, whichever `which` names; both grow with P at fixed T. Regula falsi (Illinois) in ln P,
on the levels still unconverged at each pass, to 1e-10 in ln of the target.
"""
_wittmann_pressure_at(eos,temperature,target,which::Symbol)=_pressure_at((r,e,t,p)->thermodynamics!(r,e,eos,t,p),temperature,target,which)

"""As `_wittmann_pressure_at`, for any EOS `thermo!(ρ, nₑ, T, P)` on (cells, 1, 1) arrays."""
function _pressure_at(thermo!,temperature,target,which::Symbol)
    t=vec(Array{Float64}(temperature)); y=log.(vec(Array{Float64}(target))); n=length(t)
    function f(indices,lnP)
        cells=length(indices); r=zeros(cells,1,1); e=zeros(cells,1,1)
        thermo!(r,e,reshape(t[indices],cells,1,1),reshape(exp.(lnP),cells,1,1))
        log.(vec(which===:rho ? r : e)).-y[indices]
    end
    guess=which===:rho ? y.+log(_GIVEN_TOTAL_ABUNDANCE*_KB_SI/_GIVEN_MASS_PER_H_KG).+log.(t) : y.+log(2*_KB_SI).+log.(t)
    all_cells=collect(1:n); lo=copy(guess); hi=copy(guess); flo=f(all_cells,lo); fhi=copy(flo); step=0.5
    for _ in 1:60
        below=findall(>(0),flo); above=findall(<(0),fhi)
        isempty(below) && isempty(above) && break
        isempty(below) || (lo[below].-=step; flo[below]=f(below,lo[below]))
        isempty(above) || (hi[above].+=step; fhi[above]=f(above,hi[above]))
        step*=1.3
    end
    outside=count(>(0),flo)+count(<(0),fhi)+count(!isfinite,flo)+count(!isfinite,fhi)
    outside>0 && throw(ArgumentError("$outside levels have a given $which no EOS state reaches at their temperature"))
    x=copy(lo); active=findall(i->flo[i]!=0,all_cells)
    for _ in 1:200
        isempty(active) && break
        c=(lo[active].*fhi[active].-hi[active].*flo[active])./(fhi[active].-flo[active]); fc=f(active,c); x[active]=c
        below=fc.<0; above=.!below
        lo[active[below]]=c[below]; flo[active[below]]=fc[below]; fhi[active[below]]./=2
        hi[active[above]]=c[above]; fhi[active[above]]=fc[above]; flo[active[above]]./=2
        active=active[abs.(fc).>=1e-10]
    end
    isempty(active) || throw(ArgumentError("$(length(active)) levels did not converge to the given $which through the EOS"))
    reshape(exp.(x),size(temperature))
end

"""ρ, nₑ, neutral H and protons [SI] from the EOS at (T, P), with one Pₑ solve per cell."""
function _given_hydrogen_state(synthesis_eos,temperature::Array{Float64,3},pressure::Array{Float64,3})
    fn=Libdl.dlsym(Libdl.dlopen(synthesis_eos.library),:witt_given_state_parallel;throw_error=false)
    fn===nothing && return _given_hydrogen_state_separately(synthesis_eos,temperature,pressure)   # a library built before this entry
    rho=zeros(size(temperature)); ne=zeros(size(temperature)); neutral=zeros(size(temperature)); protons=zeros(size(temperature))
    status=ccall(fn,Cint,(Cstring,Ptr{Cdouble},Ptr{Cdouble},Ptr{Cdouble},Ptr{Cdouble},Ptr{Cdouble},Ptr{Cdouble},Csize_t,Cint),
        synthesis_eos.partition_functions,temperature,pressure,rho,ne,neutral,protons,length(rho),Threads.nthreads())
    status==0 || throw(ErrorException("Wittmann EOS failed for one or more cells"))
    all(isfinite,rho)&&all(>(0),rho) || throw(ErrorException("Wittmann EOS returned invalid density"))
    all(isfinite,ne)&&all(>(0),ne) || throw(ErrorException("Wittmann EOS returned invalid electron density"))
    rho,ne,neutral,protons
end

function _given_hydrogen_state_separately(synthesis_eos,temperature,pressure)
    rho=zeros(size(temperature)); ne=zeros(size(temperature)); thermodynamics!(rho,ne,synthesis_eos,temperature,pressure)
    state=WittmannKuruczState(synthesis_eos); nz,nx,ny=size(temperature)
    neutral=zeros(Float64,nz,nx,ny); protons=zeros(Float64,nz,nx,ny)
    Threads.@threads for y in 1:ny
        for x in 1:nx
            column_t=temperature[:,x,y]; column_p=pressure[:,x,y]
            neutral[:,x,y].=eos_neutral_hydrogen!(zeros(Float64,nz),state,column_t,column_p)
            protons[:,x,y].=eos_protons(state,column_t,column_p)
        end
    end
    rho,ne,neutral,protons
end

"""The NLTE EOS table of a given atmosphere with `[equilibrium] eos_model = "nlte"`."""
function _given_nlte_table(eq)
    isempty(eq.eos_table_file) && throw(ArgumentError("[equilibrium] eos_model = \"nlte\" on a given atmosphere needs eos_table_file, an NLTE EOS table"))
    WittBifrostEOS.load_table(eq.eos_table_file;model="nlte")
end

"""ρ, nₑ, neutral H and protons [SI] from the NLTE EOS at (T, P) (`_nlte_eos`: the table, and outside it the model it was built from); an error where it fails."""
function _given_nlte_fields(nlte::NLTEHydrogenState,temperature,pressure)
    rho=zeros(Float64,size(temperature)); ne=similar(rho); neutral=similar(rho); protons=similar(rho); failed=Threads.Atomic{Int}(0)
    X=log.(Float64.(temperature)); Y=log.(Float64.(pressure))
    any(i->!WittBifrostEOS.in_table(nlte.table,X[i],Y[i]),eachindex(X)) && _nlte_model(nlte)              # built once, before the threads
    Threads.@threads for i in eachindex(rho)
        r,e,_,h,p=_nlte_eos(nlte,X[i],Y[i])
        if isfinite(r)&&isfinite(e)&&isfinite(h)&&isfinite(p)
            rho[i]=exp(r); ne[i]=exp(e); neutral[i]=exp(h); protons[i]=exp(p)
        else
            Threads.atomic_add!(failed,1); rho[i]=ne[i]=neutral[i]=protons[i]=NaN
        end
    end
    failed[]>0 && throw(ArgumentError("the NLTE EOS fails at $(failed[]) levels of the given atmosphere"))
    rho,ne,neutral,protons
end
"""`thermo!(ρ, nₑ, T, P)` of the NLTE EOS for `_pressure_at`: NaN where it fails."""
_nlte_thermodynamics(nlte::NLTEHydrogenState)=(r,e,t,p)->for i in eachindex(r)
    lnrho,lnne,_,_,_=_nlte_eos(nlte,log(t[i]),log(p[i])); r[i]=exp(lnrho); e[i]=exp(lnne)
end

"""ρ and nₑ, where not given, and χ₅₀₀ of a given atmosphere with the NLTE EOS: Muspel's continuum at 500 nm with the EOS's neutral H and protons,
which are kept in `h_neutral` and `h_proton` for the synthesis (evaluated once: outside the table each is an HSEMHS model solve). With given hydrogen
populations, χ₅₀₀ and the synthesis use them instead."""
function _given_nlte_state!(a,nlte::NLTEHydrogenState,hydrogen_given::Bool)
    rho,ne,neutral,protons=_given_nlte_fields(nlte,a.temperature,a.pgas)
    S=eltype(a.temperature)
    a.rho===nothing && (a.rho=S.(rho))
    a.ne===nothing && (a.ne=S.(ne))
    if !hydrogen_given
        a.h_neutral=S.(neutral); a.h_proton=S.(protons)
    end
    a.chi500=S.(given_chi500(a.temperature,a.ne,a.h_neutral,a.h_proton))
    a
end

"""ρ and nₑ, where not given, and χ₅₀₀ of a given atmosphere without hydrogen populations: Muspel's continuum at 500 nm, with neutral H and protons from the EOS at (T, P)."""
function _given_density_chi500!(a,synthesis_eos)
    synthesis_eos===nothing && throw(ArgumentError("a given nₑ and ρ need the synthesis EOS: prepare_equilibrium(...; synthesis_eos)"))
    rho,ne,neutral,protons=_given_hydrogen_state(synthesis_eos,Array{Float64,3}(a.temperature),Array{Float64,3}(a.pgas))
    S=eltype(a.temperature)
    a.rho===nothing && (a.rho=S.(rho))
    a.ne===nothing && (a.ne=S.(ne))
    a.chi500=S.(given_chi500(a.temperature,a.ne,neutral,protons))
    a
end

"""
Geometry of one column from its ρ and χ₅₀₀, RH's `convertScales`: dz = −2 μ Δm/(ρₖ₋₁+ρₖ) with τ₁ = (χ₅₀₀/ρ) m on a mass axis;
dz = −2 μ Δτ/(χ₅₀₀ₖ₋₁+χ₅₀₀ₖ) on a τ axis; the axis itself on a height axis, with τ₁ = χ₅₀₀ |Δz|/(2μ), 0 if that exceeds 1 (written one dex
above the next level, its logarithm being undefined). Elsewhere dτ = (χ₅₀₀ₖ₋₁+χ₅₀₀ₖ)/2 · |dz|/μ. m and τ are along the line of sight, z vertical. On the
mass and τ axes z(τ = 1) = 0 in every column (linear in τ).
"""
function given_geometry!(z,logtau,kind::Symbol,axis,rho,chi,mu)
    n=length(axis); tau=zeros(Float64,n)
    if kind===:z_m
        z.=axis; tau[1]=chi[1]*(axis[1]-axis[2])/(2mu); tau[1]>1 && (tau[1]=0.0)
    elseif kind===:log10m
        m=exp10.(Float64.(axis)); z[1]=0; tau[1]=chi[1]/rho[1]*m[1]
        for k in 2:n; z[k]=z[k-1]-2mu*(m[k]-m[k-1])/(rho[k-1]+rho[k]); end
    else
        tau.=exp10.(Float64.(axis)); z[1]=0
        for k in 2:n; z[k]=z[k-1]-2mu*(tau[k]-tau[k-1])/(chi[k-1]+chi[k]); end
    end
    kind===:log10tau500 || for k in 2:n
        tau[k]=tau[k-1]+(chi[k-1]+chi[k])/2*(z[k-1]-z[k])/mu
    end
    if kind===:log10tau500
        logtau.=axis
    else
        logtau.=log10.(tau)
        tau[1]==0 && (logtau[1]=logtau[2]-1)
    end
    if kind!==:z_m
        j=searchsortedfirst(tau,1.0)
        zero_level=j==1 ? z[1] : j>n ? z[n] : z[j-1]+(z[j]-z[j-1])*(1-tau[j-1])/(tau[j]-tau[j-1])
        z.-=zero_level
    end
    nothing
end

"""`z` and `logtau500` of every column of `a` from its `rho` and `chi500`."""
function _given_columns!(a)
    T=eltype(a.temperature); a.z===nothing && (a.z=zeros(T,size(a.temperature))); a.logtau500===nothing && (a.logtau500=zeros(T,size(a.temperature)))
    kind=vertical_coordinate(a.grid); axis=native_depth(a.grid); mu=a.grid.view.mu; _,nx,ny=size(a.temperature)
    Threads.@threads for y in 1:ny
        for x in 1:nx
            column_axis=a.column_heights ? copy(@view(a.z[:,x,y])) : axis
            @views given_geometry!(a.z[:,x,y],a.logtau500[:,x,y],kind,column_axis,a.rho[:,x,y],a.chi500[:,x,y],mu)
        end
    end
    check_coordinate_consistency(a)
end

"""
The atmosphere is given by any of nₑ, ρ, P and the hydrogen populations. What these don't fix comes from the synthesis Wittmann EOS at (T, P), with P itself found
from a given nₑ or ρ when it is missing (`set_given_inputs!`). Without hydrogen populations, χ₅₀₀ uses the EOS's hydrogen. With `[equilibrium] eos_model = "nlte"`
the EOS is instead the NLTE EOS (`eos_table_file`, and outside it the model it was built from, WittBifrostEOS): ρ, nₑ, P and χ₅₀₀'s hydrogen where not given, and, without given hydrogen populations, the synthesis
hydrogen (`synthesis_hydrogen`). `pgas`, `rho` and `chi500` are fixed, and every axis's geometry follows column by column. No HSEMHS solve, no EOS table but
the NLTE one, and no MPI. Forward only.
"""
mutable struct GivenAtmosphereBackend <: AbstractEquilibriumBackend
    config::EquilibriumConfig
    provenance::Dict{String,Any}
    hydrogen::Any                     # the NLTE table's NLTEHydrogenState for the synthesis (eos_model = "nlte", no given hydrogen populations), else nothing
    function GivenAtmosphereBackend(eq::EquilibriumConfig,distributed::DistributedAtmosphere;synthesis_eos=nothing)
        a=distributed.local_atmosphere
        hydrogen_given=a.h_neutral!==nothing; ne_input=a.ne!==nothing
        nlte=eq.eos_model=="nlte" ? NLTEHydrogenState(_given_nlte_table(eq)) : nothing
        if a.chi500===nothing
            synthesis_eos===nothing && throw(ArgumentError("a given atmosphere needs the synthesis EOS for what it doesn't fix: prepare_equilibrium(...; synthesis_eos)"))
            if a.pgas===nothing
                eos_at=nlte===nothing ? (r,e,t,p)->thermodynamics!(r,e,synthesis_eos,t,p) : _nlte_thermodynamics(nlte)
                a.pgas=eltype(a.temperature).(a.ne===nothing ? _pressure_at(eos_at,a.temperature,a.rho,:rho) : _pressure_at(eos_at,a.temperature,a.ne,:ne))
            end
            if nlte!==nothing
                _given_nlte_state!(a,nlte,hydrogen_given)
            elseif hydrogen_given
                _given_eos_state!(a,synthesis_eos)
                a.chi500=eltype(a.temperature).(given_chi500(a.temperature,a.ne,a.h_neutral,a.h_proton))
            else
                _given_density_chi500!(a,synthesis_eos)
            end
        end
        all(n->getfield(a,n)!==nothing,(:ne,:rho,:pgas,:chi500)) || throw(ArgumentError(
            "a given atmosphere needs ne, rho, pgas and chi500 (read_inversion_inputs and this constructor fill them from what is given)"))
        new(eq,Dict{String,Any}("mode"=>hsemhs_mode_name(eq.mode),"ne_given"=>ne_input,"hydrogen_populations_given"=>hydrogen_given,
            "total_abundance"=>_GIVEN_TOTAL_ABUNDANCE,"mass_per_H_kg"=>_GIVEN_MASS_PER_H_KG,"eos_model"=>eq.eos_model),
            nlte===nothing||hydrogen_given ? nothing : nlte)
    end
end

function reconstruct_equilibrium!(backend::GivenAtmosphereBackend,distributed::DistributedAtmosphere,context::ParallelContext)
    started=time()
    _forward_stage(context,"equilibrium begin mode=$(hsemhs_mode_name(backend.config.mode))")
    _given_columns!(distributed.local_atmosphere)
    _forward_stage(context,"equilibrium done seconds=$(round(time()-started;digits=1)) valid=true reason=given")
    EquilibriumOutcome(true,:given,:given,backend.config.mode,0,time()-started,String[],nothing)
end

"""`[equilibrium]` of a given atmosphere (any of `ne`, `rho`, `pgas` and `hydrogen_populations` in the datasets): optional, and only `gravity_m_s2` and
`eos_table_file` (with `eos_model`) have a use, both for the population mesh's extensions of the columns."""
function _given_equilibrium_config(raw,vertical_coordinate::Symbol,base::AbstractString)
    # the column sections configure HSEMHS, which this route doesn't use: ignored, so that the datasets alone choose the mode
    unknown=setdiff(collect(keys(raw)),collect(_EQ_KEYS))
    isempty(unknown) || throw(ArgumentError("unknown key(s) in [equilibrium]: $(join(sort(unknown),", "))"))
    g=Float64(get(raw,"gravity_m_s2",274.0)); isfinite(g)&&g>0 || throw(ArgumentError("equilibrium.gravity_m_s2 must be positive"))
    table=String(get(raw,"eos_table_file","")); table=isempty(table)||isabspath(table) ? table : normpath(joinpath(base,table))
    mode=vertical_coordinate===:z_m ? :given_z : vertical_coordinate===:log10m ? :given_logm : :given_ltau
    EquilibriumConfig("given",:given,mode,g,table,:abort,nothing,nothing,_eos_model(raw))
end

# ---------------------------------------------------------------------------------------------------------------------
# a prescribed density: [density], [electron_density], [density.geometry] (DensityCorrectionBackend, DensityBackend.jl)
# ---------------------------------------------------------------------------------------------------------------------

"""
Parsed `[density]`, `[electron_density]` and `[density.geometry]` (docs/configuration.md): what `DensityBackendOptions` needs
besides `[equilibrium]`, with the defaults resolved for the input's native coordinate and datasets. The per-column maps
(`z_reference_dataset`, `top_column_mass_dataset`, 2-D, in the initial atmosphere file `map_file`) are read when the
backend is prepared (`read_density_column_map`).
"""
struct DensityConfig
    reference::Symbol                         # :prescribed (datasets.rho), :hse or :mhs (HSEMHS, `hsemhs`)
    correction::Symbol                        # :none or :delta_logrho (ρ = ρ_ref 10^q, q the control)
    electron_density::Symbol                  # :prescribed (datasets.ne) or :eos (the EOS table's nₑ(T, P))
    anchor::Symbol                            # :total_pressure, :native_level, :tau_unity, :top; :none on z
    anchor_value::Union{Nothing,Float64}      # native-coordinate value; nothing: the default
    anchor_value_source::String
    reference_heights::Symbol                 # :dataset, :initial, :zero; :none (z, or the tau-unity anchor)
    reference_heights_source::String          # why (the default taken, or "configured")
    chi500::Symbol                            # :continuum or :eos_table (experimental)
    top_column_mass::Symbol                   # :dataset (datasets.top_column_mass) or :initial (P1/(mu g) once), frozen; :axis on log m
    map_file::String
    storage_order::Symbol
    time_index::Int
    z_reference_dataset::Union{Nothing,String}
    top_column_mass_dataset::Union{Nothing,String}
    hsemhs::Any                               # reference "hse"/"mhs": the HSEMHS EquilibriumConfig of [equilibrium]; else nothing
end
DensityConfig(args::Vararg{Any,15})=DensityConfig(args...,nothing)

const _DENSITY_KEYS=("reference","correction","geometry")
const _DENSITY_KURUCZ_LTE_REFUSAL="Kurucz LTE lines (mode = \"kurucz_lte\") with [density], a prescribed ne and the LTE EOS: "*
    "their lower levels take Wittmann's own electron pressure at (T, P), not the prescribed ne (docs/physics.md); use "*
    "[electron_density] source = \"eos\", or [equilibrium] eos_model = \"nlte\", whose Kurucz populations take the prescribed ne, "*
    "or leave the Kurucz lines out"
"""
    density_kurucz_lte_conflict(equilibrium, regions; lte_hydrogen) -> Bool

Whether Kurucz LTE lines in `regions` would mix two electron densities: a `[density]` run with a prescribed nₑ whose
synthesis takes the LTE EOS's Wittmann-Kurucz hydrogen (`lte_hydrogen`), where their lower levels take Wittmann's own
electron pressure at (T, P). With the EOS's nₑ, or the NLTE EOS (whose Kurucz populations take the atmosphere's nₑ),
there is no conflict. The one rule of the configuration check (IO.jl) and of `build_synthesis_setup`.
"""
density_kurucz_lte_conflict(equilibrium,regions;lte_hydrogen::Bool)=equilibrium!==nothing && equilibrium.backend=="density" &&
    lte_hydrogen && equilibrium.density.electron_density===:prescribed &&
    any(source.mode===:kurucz_lte for region in regions for source in region.sources)

const _DENSITY_GEOMETRY_KEYS=("anchor","anchor_value","reference_heights","chi500","top_column_mass")
const _ELECTRON_DENSITY_KEYS=("source",)
const _DENSITY_EQUILIBRIUM_KEYS=("gravity_m_s2","eos_table_file","eos_model")

function _density_choice(raw,key,section,default,allowed,later)
    v=get(raw,key,default); v isa AbstractString || throw(ArgumentError("[$section] $key must be a string, got $(repr(v))"))
    value=lowercase(v)
    haskey(later,value) && throw(ArgumentError("[$section] $key = \"$value\" is not implemented before $(later[value]); use "*
        join(("\"$a\"" for a in allowed)," or ")))
    value in allowed || throw(ArgumentError("[$section] $key must be "*join(("\"$a\"" for a in allowed)," or ")*
        (isempty(later) ? "" : " (later: "*join(("\"$k\"" for k in sort!(collect(keys(later))))," and ")*")")*", got \"$value\""))
    Symbol(value)
end

"""
`[density]` (with `[density.geometry]`), `[electron_density]` and `[equilibrium]` of a prescribed-density run; `datasets` the
atmosphere's `[atmosphere.datasets]`, `vertical_coordinate` the input's native axis, `base` the TOML file's directory,
`file`, `storage_order`, `time_index` where the per-column maps are read. Returns the `EquilibriumConfig` (backend
"density", mode density_ltau, density_logm or density_z). Every unsupported value and combination is an error here.
"""
function _density_equilibrium_config(cfg,datasets,vertical_coordinate::Symbol,base::AbstractString;file::AbstractString,
        storage_order::Symbol,time_index::Integer)
    raw=cfg["density"]; raw isa AbstractDict || throw(ArgumentError("[density] must be a table"))
    unknown=setdiff(collect(keys(raw)),collect(_DENSITY_KEYS))
    isempty(unknown) || throw(ArgumentError("unknown key(s) in [density]: $(join(sort(unknown),", "))"))
    density_reference=_density_choice(raw,"reference","density","prescribed",("prescribed","hse","mhs"),Dict{String,String}())
    dynamic=density_reference in (:hse,:mhs)
    correction=_density_choice(raw,"correction","density","none",("none","delta_logrho"),Dict{String,String}())
    haskey(cfg,"electron_density") || throw(ArgumentError("[density] needs [electron_density] source = \"prescribed\" (the "*
        "input's ne, datasets.ne) or \"eos\" (the EOS table's ne at (T, P))"))
    er=cfg["electron_density"]; er isa AbstractDict || throw(ArgumentError("[electron_density] must be a table"))
    unknown=setdiff(collect(keys(er)),collect(_ELECTRON_DENSITY_KEYS))
    isempty(unknown) || throw(ArgumentError("unknown key(s) in [electron_density]: $(join(sort(unknown),", "))"))
    electron=_density_choice(er,"source","electron_density","prescribed",("prescribed","eos"),Dict{String,String}())
    # the datasets the backend takes as they are
    if dynamic
        haskey(datasets,"rho") && throw(ArgumentError("[density] reference = \"$density_reference\": the reference density comes "*
            "from HSEMHS; remove datasets.rho"))
        correction===:delta_logrho || throw(ArgumentError("[density] reference = \"$density_reference\" needs correction = "*
            "\"delta_logrho\" (without a correction it is the HSEMHS equilibrium: configure [equilibrium] without [density])"))
        electron===:eos || throw(ArgumentError("[density] reference = \"$density_reference\" needs [electron_density] source = "*
            "\"eos\" (the reference's nₑ is the EOS's)"))
    else
        haskey(datasets,"rho") || throw(ArgumentError("[density] reference = \"prescribed\" needs the density: map datasets.rho [kg m^-3]"))
    end
    electron===:prescribed && !haskey(datasets,"ne") && throw(ArgumentError(
        "[electron_density] source = \"prescribed\" needs the electron density: map datasets.ne [m^-3]"))
    electron===:eos && haskey(datasets,"ne") && throw(ArgumentError("[electron_density] source = \"eos\" computes nₑ from the "*
        "EOS: remove datasets.ne (or use source = \"prescribed\")"))
    for (key,why) in (("pgas","the density backend takes P from (T, rho) through the EOS table"),
                      ("hydrogen_populations","the density backend takes hydrogen from the EOS"))
        haskey(datasets,key) && throw(ArgumentError("atmosphere.datasets.$key is not allowed with [density]: $why"))
    end
    # [equilibrium]: the EOS table and gravity only; with an HSE or MHS reference, HSEMHS's full section (its model the
    # reference's: column_hse for "hse", mhs for "mhs")
    haskey(cfg,"equilibrium") || throw(ArgumentError("[density] needs [equilibrium] eos_table_file (the EOS table of P(T, rho))"))
    eq=cfg["equilibrium"]
    hsemhs=nothing
    if dynamic
        want=density_reference===:hse ? "column_hse" : "mhs"
        lowercase(String(get(eq,"model",want)))==want || throw(ArgumentError("[density] reference = \"$density_reference\" takes "*
            "[equilibrium] model = \"$want\", got \"$(eq["model"])\""))
        hsemhs=_equilibrium_config(merge(Dict{String,Any}(eq),Dict{String,Any}("model"=>want)),vertical_coordinate,base)
    else
        refused=sort([k for k in keys(eq) if !(k in _DENSITY_EQUILIBRIUM_KEYS)])
        isempty(refused) || throw(ArgumentError("[equilibrium] $(join(refused,", ")): with [density] only "*
            join(_DENSITY_EQUILIBRIUM_KEYS,", ")*" apply (the density backend solves no HSEMHS equilibrium)"))
    end
    g=Float64(get(eq,"gravity_m_s2",274.0)); isfinite(g)&&g>0 || throw(ArgumentError("equilibrium.gravity_m_s2 must be positive"))
    haskey(eq,"eos_table_file") || throw(ArgumentError("[density] needs [equilibrium] eos_table_file (the EOS table of P(T, rho))"))
    table=String(eq["eos_table_file"]); table=isabspath(table) ? table : normpath(joinpath(base,table))
    # [density.geometry]
    geometry=get(raw,"geometry",Dict{String,Any}()); geometry isa AbstractDict || throw(ArgumentError("[density.geometry] must be a table"))
    unknown=setdiff(collect(keys(geometry)),collect(_DENSITY_GEOMETRY_KEYS))
    isempty(unknown) || throw(ArgumentError("unknown key(s) in [density.geometry]: $(join(sort(unknown),", "))"))
    height=vertical_coordinate===:z_m; mass=vertical_coordinate===:log10m
    has_zref=haskey(datasets,"z_reference_m"); has_m1=haskey(datasets,"top_column_mass")
    # χ₅₀₀: the continuum by default; with an HSE or MHS reference the EOS table's, HSEMHS's own
    chi500=_density_choice(geometry,"chi500","density.geometry",dynamic ? "eos_table" : "continuum",("continuum","eos_table"),Dict{String,String}())
    if height
        lowercase(string(get(geometry,"anchor","")))=="tau_unity" && throw(ArgumentError("[density.geometry] anchor = \"tau_unity\" on a z "*
            "axis: the heights are the grid, there is nothing to anchor"))
        for key in ("anchor","anchor_value","reference_heights")
            haskey(geometry,key) && throw(ArgumentError("[density.geometry] $key does not apply on a z axis: the heights are the grid"))
        end
        has_zref && throw(ArgumentError("datasets.z_reference_m does not apply on a z axis: the heights are the grid (per-column "*
            "heights: z_columns_m)"))
        anchor=:none; value=nothing; value_source="none"; reference=:none; reference_source="none (z axis)"
    else
        # the default anchor: native level when the reference heights are given (z_reference_m), else total pressure
        default_anchor=has_zref ? "native_level" : "total_pressure"
        anchor=_density_choice(geometry,"anchor","density.geometry",default_anchor,("total_pressure","native_level","tau_unity","top"),
            Dict{String,String}())
        anchor_source=haskey(geometry,"anchor") ? "configured" : has_zref ? "default: datasets.z_reference_m is given" :
            "default: no datasets.z_reference_m"
        value=nothing; value_source="none"
        if haskey(geometry,"anchor_value")
            anchor===:native_level || throw(ArgumentError("[density.geometry] anchor_value is the level of anchor = "*
                "\"native_level\"; anchor = \"$anchor\" takes none"))
            v=geometry["anchor_value"]; v isa Real && isfinite(v) || throw(ArgumentError("[density.geometry] anchor_value must be a "*
                "finite number ($(vertical_unit(vertical_coordinate)))"))
            value=Float64(v); value_source="configured: $(vertical_coordinate) = $value"
        elseif anchor===:native_level
            value_source=mass ? "default: the mean log10 m over all columns of the initial tau500 = 1 surface" :
                "default: log10 tau500 = 0"
        end
        if anchor in (:tau_unity,:total_pressure)
            what=anchor===:tau_unity ? "puts z(tau500 = 1) = 0 in every column" :
                "aligns every column on the reference total pressure (P_tot = P_ref at z = 0)"
            haskey(geometry,"reference_heights") && throw(ArgumentError("[density.geometry] reference_heights: anchor = "*
                "\"$anchor\" $what and takes no reference heights"))
            has_zref && throw(ArgumentError("datasets.z_reference_m: anchor = \"$anchor\" $what and takes no reference heights "*
                "(remove the dataset, or use anchor = \"native_level\")"))
            reference=:none; reference_source="none ($(anchor===:tau_unity ? "tau-unity" : "total-pressure") anchor)"
        else
            if haskey(geometry,"reference_heights")
                reference=_density_choice(geometry,"reference_heights","density.geometry","initial",("dataset","initial","zero"),Dict{String,String}())
                reference===:dataset && !has_zref && throw(ArgumentError("[density.geometry] reference_heights = \"dataset\" "*
                    "needs datasets.z_reference_m (the height of the anchor level in every column, (y, x) [m])"))
                reference!==:dataset && has_zref && throw(ArgumentError("datasets.z_reference_m is given but [density.geometry] "*
                    "reference_heights = \"$reference\" would not use it: remove one"))
                reference_source="configured: $reference"
            elseif has_zref
                reference=:dataset; reference_source="default: datasets.z_reference_m is given"
            else
                # an input on log tau500 or log m carries no heights: the initial total-pressure alignment's, once
                reference=:initial; reference_source="default: the initial atmosphere's heights (an input on "*
                    "$(vertical_coordinate) has none: those of the total-pressure alignment at preparation)"
            end
        end
        value_source=anchor_source*"; "*value_source
    end
    top=if mass
        haskey(geometry,"top_column_mass") && throw(ArgumentError("[density.geometry] top_column_mass does not apply on a log10m "*
            "axis: the top column mass is the axis"))
        has_m1 && throw(ArgumentError("datasets.top_column_mass does not apply on a log10m axis: the top column mass is the axis"))
        :axis
    else
        if haskey(geometry,"top_column_mass")
            t=get(geometry,"top_column_mass",nothing)
            lowercase(string(t))=="hydrostatic" && throw(ArgumentError("[density.geometry] top_column_mass = \"hydrostatic\" was "*
                "removed: m1 is determined once at the start (datasets.top_column_mass, else P1/(mu g) of the initial state) and "*
                "frozen; remove the key"))
            _density_choice(geometry,"top_column_mass","density.geometry","initial",("initial",),Dict{String,String}())
        end
        has_m1 ? :dataset : :initial
    end
    mode=height ? :density_z : mass ? :density_logm : :density_ltau
    density=DensityConfig(density_reference,correction,electron,anchor,value,value_source,reference,reference_source,chi500,top,String(file),
        storage_order,Int(time_index),has_zref ? String(datasets["z_reference_m"]) : nothing,has_m1 ? String(datasets["top_column_mass"]) : nothing,
        hsemhs)
    EquilibriumConfig("density",:density,mode,g,table,:abort,nothing,nothing,_eos_model(eq),:median,false,:median,density)
end

# ---------------------------------------------------------------------------------------------------------------------
# HSEMHS backend
# ---------------------------------------------------------------------------------------------------------------------

"""HSEMHS in process: an embedded workspace on the inversion's communicator (a
duplicate of it, owned by HSEMHS) and this rank's x slab."""
mutable struct HSEMHSBackend <: AbstractEquilibriumBackend
    config::EquilibriumConfig
    workspace::Any                    # HSEMHS.EmbeddedWorkspace
    provenance::Dict{String,Any}
    closed::Bool
    ne_given::Bool                    # the input supplies nₑ: HSEMHS derives P and rho from it on every reconstruction
    record::Bool                      # reconstructions keep what HSEMHS.adjoint_embedded! needs (set_equilibrium_record!)
    buffers::Dict{Symbol,Any}         # HSEMHS-layout inputs, cotangents and results reused by every call (`_hsemhs_buffer!`)
    column_workspace::Any             # model = "mhs": the column-HSE workspace of a globally zero field (README rule 2), else nothing
    active::Any                       # the workspace of the last reconstruction: its record is the one differentiated
end
HSEMHSBackend(config,workspace,provenance,closed,ne_given,record,buffers)=
    HSEMHSBackend(config,workspace,provenance,closed,ne_given,record,buffers,nothing,workspace)

function _backend_comm(context::ParallelContext)
    context.enabled && return context.comm
    MPI.Initialized() || throw(ArgumentError(
        "the HSEMHS backend needs MPI; create the context with initialize_parallel (serial runs use a single-rank MPI)"))
    MPI.COMM_SELF
end

_file_sha256(path)=bytes2hex(open(SHA.sha256,path))

"""Provenance of the equilibrium EOS table and its compatibility with the
synthesis-side Wittmann EOS: the same partition functions are required (hard
mismatch → error); the table's other build settings are recorded."""
function _eos_provenance(table,synthesis_eos)
    meta=table.meta
    p=Dict{String,Any}("eos_table_sha256"=>WittBifrostEOS.table_sha256(table),"eos_model"=>WittBifrostEOS.eos_model(table),"T_sw"=>table.T_sw,"hot_branch"=>table.hot_branch,
        "abundances"=>string(get(meta,"abundances","")),"fix_gasc_h2"=>get(meta,"fix_gasc_h2",-1),
        "wittmann_source_sha256"=>string(get(meta,"source_sha256","")),"pf_sha256"=>string(get(meta,"pf_sha256","")),
        "chi500"=>"extinction per length [m^-1] at 5000 A, absorption + scattering")
    if synthesis_eos!==nothing
        synthesis_pf=_file_sha256(synthesis_eos.partition_functions)
        p["synthesis_pf_sha256"]=synthesis_pf
        synthesis_pf==p["pf_sha256"] || throw(ArgumentError(
            "the HSEMHS EOS table was built with partition functions $(p["pf_sha256"]) but synthesis uses $(synthesis_pf) ($(synthesis_eos.partition_functions))"))
        p["abundances"]=="wittmann_default" || throw(ArgumentError(
            "the HSEMHS EOS table uses abundances \"$(p["abundances"])\"; the synthesis Wittmann library uses its built-in defaults"))
    end
    p
end

"""
    prepare_equilibrium(config, distributed, context; synthesis_eos=nothing) -> HSEMHSBackend

Collective. Requires the `x_slabs` decomposition (HSEMHS solves on x slabs) for
multi-rank runs; checks that HSEMHS's slab equals this rank's tile, loads the EOS
table once per rank and, if `synthesis_eos` is given, compares partition functions
and abundances with the synthesis Wittmann EOS. Local failures on any rank
become the same error on every rank (HSEMHS two-stage protocol).
"""
function prepare_equilibrium(config,distributed::DistributedAtmosphere,context::ParallelContext;
        synthesis_eos=nothing)                                 # config::RunConfig (defined later, in IO.jl)
    eq=config.equilibrium
    eq===nothing && throw(ArgumentError("the configuration has no [equilibrium] section"))
    # HSEMHS's view: on log τ and log m that of the columns (the main view's lines of sight, or vertical with
    # [atmosphere] columns = "normal"); on z the main view, along which τ₅₀₀ is integrated (also an HSE or MHS reference's)
    view=vertical_coordinate(distributed.global_grid)===:z_m ? primary_view(config.multi_camera) : distributed.global_grid.view
    eq.backend=="density" && return prepare_density_equilibrium(eq,distributed,context;synthesis_eos=synthesis_eos,view)
    prepare_equilibrium(eq,distributed,context;synthesis_eos=synthesis_eos,view)
end

"""`view`: the main view, HSEMHS's viewing angle. On a log τ₅₀₀ or log m axis the columns are its lines of sight (it
must be the grid's view: HSEMHS integrates τ and m along them, hydrostatic with μ g, and its Poisson modes balance the
slanted columns); on a z axis HSEMHS solves on the vertical columns and τ₅₀₀ is the optical depth along the view's rays."""
function prepare_equilibrium(eq::EquilibriumConfig,distributed::DistributedAtmosphere,context::ParallelContext;
        synthesis_eos=nothing,view::ViewGeometry=distributed.global_grid.view)
    eq.backend=="given" && return GivenAtmosphereBackend(eq,distributed;synthesis_eos=synthesis_eos)
    # [density]: the prescribed-density backend (DensityBackend.jl), on the atmosphere's own columns
    eq.backend=="density" && return prepare_density_equilibrium(eq,distributed,context;synthesis_eos=synthesis_eos,view)
    try
        _prepare_hsemhs(eq,distributed,context,synthesis_eos,view)
    catch e
        # HSEMHS agrees on failures collectively, so every rank throws the same error here
        e isa WittBifrostEOS.InvalidInput ? throw(ArgumentError(e.msg)) : rethrow()
    end
end

"""HSEMHS's viewing angle of a view (μ = 1: the vertical default)."""
hsemhs_view(v::ViewGeometry)=is_vertical(v) ? HSEMHS.ViewOptions() :
    HSEMHS.ViewOptions(mu=v.mu,azimuth_deg=v.azimuth_deg,geometry=v.geometry)

function _prepare_hsemhs(eq,distributed,context,synthesis_eos,view=distributed.global_grid.view)
    _assert_mpi_thread(context)
    grid=distributed.global_grid; comm=_backend_comm(context)
    expected=eq.mode in (:column_hse_z,:mhs_poisson_z) ? :z_m : eq.mode in (:column_hse_logm,:mhs_poisson_logm) ? :log10m : :log10tau500
    local_state=HSEMHS.agree(comm,"prepare_equilibrium") do
        vertical_coordinate(grid)===expected || throw(ArgumentError(
            "equilibrium mode $(hsemhs_mode_name(eq.mode)) needs a native $expected grid, got $(vertical_coordinate(grid))"))
        (expected===:z_m ? is_vertical(grid.view) : grid.view==view) || throw(ArgumentError(
            "the atmosphere's columns run along mu = $(grid.view.mu), azimuth_deg = $(grid.view.azimuth_deg); HSEMHS's "*
            "view is mu = $(view.mu), azimuth_deg = $(view.azimuth_deg) (log tau and log m columns are the view's lines "*
            "of sight, z columns vertical)"))
        context.enabled && context.size>1 && context.options.decomposition!==:x_slabs && throw(ArgumentError(
            "the HSEMHS equilibrium needs parallel.decomposition = \"x_slabs\" (got $(context.options.decomposition))"))
        isfile(eq.eos_table_file) || throw(ArgumentError("EOS table not found: $(eq.eos_table_file)"))
        table=WittBifrostEOS.load_table(eq.eos_table_file;model=eq.eos_model)
        (table,_eos_provenance(table,synthesis_eos))
    end
    table,provenance=local_state
    column=eq.column
    ws=HSEMHS.prepare_embedded(comm,eq.mode;axis=native_depth(grid),x=grid.x,y=grid.y,eos=table,g=eq.gravity_m_s2,
        column=column,poisson=eq.poisson,progress=isroot(context),eos_model=eq.eos_model,view=hsemhs_view(view))
    ok=HSEMHS.agree(comm,"equilibrium slab ownership") do
        HSEMHS.owned_columns(ws)==distributed.tile.xrange && distributed.tile.yrange==1:length(grid.y) ||
            throw(ArgumentError("HSEMHS owns x $(HSEMHS.owned_columns(ws)) but this rank's tile is x $(distributed.tile.xrange), y $(distributed.tile.yrange)"))
        true
    end
    provenance["mode"]=hsemhs_mode_name(eq.mode); provenance["gravity_m_s2"]=eq.gravity_m_s2
    is_vertical(view) || for (key,value) in HSEMHS.view_attrs(ws.view); provenance[key]=value; end   # μ = 1: as before
    provenance["eos_table_file"]=abspath(eq.eos_table_file); provenance["hsemhs_version"]=string(pkgversion(HSEMHS))
    ne_given=distributed.local_atmosphere.ne!==nothing
    ne_given && (provenance["ne_given"]=true)
    backend=HSEMHSBackend(eq,ws,provenance,false,ne_given,false,Dict{Symbol,Any}())
    if eq.model===:mhs
        # a globally zero field selects the matching column HSE (README rule 2): its own workspace, prepared once
        backend.column_workspace=HSEMHS.prepare_embedded(comm,_column_mode(eq.mode);axis=native_depth(grid),x=grid.x,y=grid.y,
            eos=table,g=eq.gravity_m_s2,column=column,poisson=nothing,progress=false,eos_model=eq.eos_model,view=hsemhs_view(view))
        provenance["column_mode_for_zero_field"]=hsemhs_mode_name(_column_mode(eq.mode))
        provenance["poisson_warm_start"]=eq.warm_start
    end
    _fix_alignment_reference!(backend,distributed,context)
    eq.model===:mhs && _fix_layer_scales!(backend,distributed,context)
    backend
end

"""
`align_reference = "initial"` (`_align_reference`): reconstruct the initial atmosphere's equilibrium once and fix the
alignment at its median bottom total pressure for every later reconstruction, then restore the atmosphere's fields. The
initial atmosphere is that of the configuration also on a restart, and the median does not depend on the ranks, so every
segment of a run aligns on the same pressure. Records the reference in the provenance. Collective.
"""
function _fix_alignment_reference!(backend::HSEMHSBackend,distributed,context)
    eq=backend.config; ws=backend.workspace
    aligned=ws.column isa HSEMHS.ColumnTauOptions && ws.column.align=="ptot"
    backend.provenance["align_reference"]=aligned ? String(eq.align_reference) : "none"
    if !(aligned && eq.align_reference===:initial && !backend.ne_given)
        aligned && eq.align_reference===:fixed && (backend.provenance["align_reference_ln_pa"]=ws.column.align_reference)
        return backend
    end
    a=distributed.local_atmosphere; names=(:pgas,:rho,:ne,:z,:logtau500,:chi500)
    saved=[getfield(a,n)===nothing ? nothing : copy(getfield(a,n)) for n in names]
    outcome=reconstruct_equilibrium!(backend,distributed,context)
    for (n,v) in zip(names,saved); setfield!(a,n,v); end
    outcome.valid || throw(ArgumentError("align_reference = \"initial\": the initial atmosphere has no valid equilibrium " *
        "($(outcome.reason); $(join(outcome.messages,"; ")))"))
    reference=HSEMHS.alignment_reference(backend.active)
    HSEMHS.set_alignment_reference!(ws,reference)
    backend.column_workspace===nothing || HSEMHS.set_alignment_reference!(backend.column_workspace,reference)
    backend.provenance["align_reference_ln_pa"]=reference
    _log_line(context,"EQUILIBRIUM alignment reference fixed at the initial atmosphere's median: ln P_tot $(round(reference;digits=6)) " *
        "($(round(exp(reference);sigdigits=6)) Pa)")
    backend
end

"""
`layer_scales = "initial"` of `[equilibrium.poisson]`: fix the layer scales of the MHS solve's weights (HSEMHS: the medians
over the columns of the pressure scale height and the layer thickness, of the solve's column-HSE start) at those of the
initial atmosphere. The medians of each solve are not differentiable at the scale of a solver step (the columns reorder
around them), and what a solve minimises would change with every step. Without a field the scales are those of a solve with
a uniform vertical one: they depend on the temperature only, but for the alignment. Collective.
"""
function _fix_layer_scales!(backend::HSEMHSBackend,distributed,context)
    eq=backend.config; ws=backend.workspace
    backend.provenance["poisson_layer_scales"]=String(eq.layer_scales)
    (eq.layer_scales===:initial && !backend.ne_given) || return backend
    a=distributed.local_atmosphere; dims=_zyx_dims(a.temperature); B=a.magnetic_field
    b=B===nothing ? 0.0 : max(maximum(abs,B.Bx;init=0.0),maximum(abs,B.By;init=0.0),maximum(abs,B.Bz;init=0.0))
    zero_field=allreduce_max(b,context)==0
    fields=ntuple(3) do c
        out=_hsemhs_buffer!(backend,(:Bx,:By,:Bz)[c],dims)
        zero_field ? fill!(out,c==3 ? 1e-4 : 0.0) : _to_zyx!(out,(B.Bx,B.By,B.Bz)[c])
    end
    st=HSEMHS.solve_embedded!(ws,_to_zyx!(_hsemhs_buffer!(backend,:lnT,dims),a.temperature,log),fields...).status
    scales=HSEMHS.layer_scales(ws)
    scales===nothing && throw(ArgumentError("layer_scales = \"initial\": the initial atmosphere has no equilibrium "*
        "($(st.reason); $(join(st.messages,"; ")))"))
    HSEMHS.set_layer_scales!(ws,scales)
    km(v)=join(round.(extrema(v)./1e3;sigdigits=3)," to ")
    _log_line(context,"EQUILIBRIUM layer scales of the MHS weights fixed at the initial atmosphere's medians: scale height $(km(scales.H)) km")
    backend
end

# The calls of every iteration (reconstruction, VJP, JVP) move fields between this package's (z, x, y) layout and HSEMHS's
# (z, y, x) through the backend's buffers rather than new arrays, and HSEMHS writes its adjoint and tangent into arrays
# kept here (`out`): nothing of the size of the atmosphere is allocated per call.

"""The backend's Float64 (z, y, x) buffer `name` of size `dims`, made on first use and reused."""
function _hsemhs_buffer!(backend::HSEMHSBackend,name::Symbol,dims::NTuple{3,Int})
    b=get(backend.buffers,name,nothing)
    b isa Array{Float64,3} && size(b)==dims && return b
    b=zeros(dims); backend.buffers[name]=b
    b
end
_zyx_dims(a)=(size(a,1),size(a,3),size(a,2))
"""dst[k, y, x] = f(src[k, x, y]) (and divided by den[k, x, y] when given): a (z, x, y) field into the HSEMHS layout."""
function _to_zyx!(dst,src,f=identity,den=nothing)
    @inbounds for y in axes(src,3),x in axes(src,2),k in axes(src,1)
        v=f(src[k,x,y]); dst[k,y,x]=den===nothing ? v : v/den[k,x,y]
    end
    dst
end
"""dst[k, x, y] += src[k, y, x] (divided by den[k, x, y] when given): an HSEMHS-layout result added to a (z, x, y) field."""
function _add_zxy!(dst,src,den=nothing)
    @inbounds for y in axes(dst,3),x in axes(dst,2),k in axes(dst,1)
        dst[k,x,y]+=den===nothing ? src[k,y,x] : src[k,y,x]/den[k,x,y]
    end
    dst
end
"""A (z, y, x) result into the atmosphere's field `name` (z, x, y), in place when it exists."""
function _set_field_zyx!(atmosphere,name,value)
    destination=getfield(atmosphere,name)
    destination===nothing ? setfield!(atmosphere,name,permutedims(value,(1,3,2))) : permutedims!(destination,value,(1,3,2))
    nothing
end

function _set_field!(atmosphere,name,value)
    destination=getfield(atmosphere,name)
    destination===nothing ? setfield!(atmosphere,name,copy(value)) : copyto!(destination,value)
    nothing
end

"""
Column-mass axis with a given nₑ and no hydrogen populations: P is the pressure at which the EOS gives nₑ at T and ρ, χ₅₀₀ the EOS's there
(as HSEMHS does for a given nₑ on the other axes); `given_geometry!` builds the rest. Fills `a` and returns (valid, reason, messages),
identical on every rank.
"""
function _given_ne_column_mass!(backend,a,context)
    eos=backend.workspace.eos; T=eltype(a.temperature); nz,nx,ny=size(a.temperature)
    P=zeros(T,nz,nx,ny); rho=zeros(T,nz,nx,ny); chi=zeros(T,nz,nx,ny); z=zeros(T,nz,nx,ny); lt=zeros(T,nz,nx,ny)
    Threads.@threads for y in 1:ny
        for x in 1:nx, k in 1:nz
            lnT=log(Float64(a.temperature[k,x,y]))
            lnP=HSEMHS.lnP_from_lnne(eos,lnT,log(Float64(a.ne[k,x,y])))
            P[k,x,y]=exp(lnP); isfinite(lnP) || continue
            r,_,c,_=WittBifrostEOS.state(eos,lnT,lnP)
            rho[k,x,y]=exp(r); chi[k,x,y]=exp(c)
        end
    end
    nbad=allreduce_sum(count(!isfinite,P),context)
    nbad>0 && return false,:eos_out_of_envelope,["$nbad levels have a given electron density no EOS state reaches"]
    _set_field!(a,:pgas,P); _set_field!(a,:rho,rho); _set_field!(a,:chi500,chi)
    _given_columns!(a)
    true,:converged,String[]
end

function reconstruct_equilibrium!(backend::HSEMHSBackend,distributed::DistributedAtmosphere,context::ParallelContext)
    backend.closed && throw(ArgumentError("the equilibrium backend is closed"))
    _assert_mpi_thread(context)
    a=distributed.local_atmosphere
    if backend.ne_given && backend.config.mode===:column_hse_logm
        started=time()
        _forward_stage(context,"equilibrium begin mode=$(hsemhs_mode_name(backend.config.mode)) ne_given=true")
        valid,reason,messages=_given_ne_column_mass!(backend,a,context)
        _forward_stage(context,"equilibrium done seconds=$(round(time()-started;digits=1)) valid=$valid reason=$reason")
        return EquilibriumOutcome(valid,reason,backend.config.model,backend.config.mode,0,time()-started,messages,nothing)
    end
    dims=_zyx_dims(a.temperature)
    lnT=_to_zyx!(_hsemhs_buffer!(backend,:lnT,dims),a.temperature,log)
    B=a.magnetic_field
    started=time()
    _forward_stage(context,"equilibrium begin mode=$(hsemhs_mode_name(backend.config.mode))")
    given=backend.ne_given ? (;lnne=_to_zyx!(_hsemhs_buffer!(backend,:lnne,dims),a.ne,log)) : (;)
    rec=backend.record && !backend.ne_given
    # model = "mhs": a field that is zero on every rank selects the column HSE (decided collectively, README rule 2)
    zero_field=backend.column_workspace!==nothing &&
        allreduce_max(B===nothing ? 0.0 : max(maximum(abs,B.Bx;init=0.0),maximum(abs,B.By;init=0.0),maximum(abs,B.Bz;init=0.0)),context)==0
    ws=zero_field ? backend.column_workspace : backend.workspace; mode=ws.mode
    start=HSEMHS.gn_mode(mode) ? (;start=backend.config.warm_start ? :previous : :column_hse) : (;)
    res=try
        if B===nothing
            # no magnetic data means B = 0 (the τ- and m-grid alignment then uses the gas pressure alone)
            zero_B=fill!(_hsemhs_buffer!(backend,:zero_B,dims),0.0)
            mode===:column_hse_z ? HSEMHS.solve_embedded!(ws,lnT;given...,record=rec) :
                HSEMHS.solve_embedded!(ws,lnT,zero_B,zero_B,zero_B;given...,start...,record=rec)
        else
            HSEMHS.solve_embedded!(ws,lnT,_to_zyx!(_hsemhs_buffer!(backend,:Bx,dims),B.Bx),
                _to_zyx!(_hsemhs_buffer!(backend,:By,dims),B.By),_to_zyx!(_hsemhs_buffer!(backend,:Bz,dims),B.Bz);given...,start...,
                record=rec)
        end
    catch e
        e isa WittBifrostEOS.InvalidInput ? throw(ArgumentError(e.msg)) : rethrow()
    end
    backend.active=ws
    st=res.status
    _forward_stage(context,"equilibrium done seconds=$(round(time()-started;digits=1)) valid=$(st.valid) reason=$(st.reason)"*
        (backend.column_workspace===nothing ? "" : " mode=$(hsemhs_mode_name(mode))$(zero_field ? " (zero field)" : "") steps=$(st.steps)"))
    valid=st.valid; reason=st.reason; messages=copy(st.messages)
    zero_field && push!(messages,"the field is zero everywhere: column HSE ($(hsemhs_mode_name(mode))) instead of $(hsemhs_mode_name(backend.config.mode))")
    if valid && HSEMHS.poisson_mode(mode) && st.reason!==:converged
        # a Poisson solve that did not converge: rejected as a trial, or the run stops ([equilibrium] on_nonconvergence)
        msg="$(hsemhs_mode_name(mode)) did not converge ($(st.reason) after $(st.steps) steps)"
        backend.config.on_nonconvergence===:abort && throw(ArgumentError(msg*"; [equilibrium] on_nonconvergence = \"abort\""))
        valid=false; reason=:not_converged; push!(messages,msg)
    end
    if valid
        _set_field_zyx!(a,:pgas,res.Pgas); _set_field_zyx!(a,:rho,res.rho)
        _set_field_zyx!(a,:ne,res.ne); _set_field_zyx!(a,:z,res.z)
        _set_field_zyx!(a,:logtau500,res.logtau500); _set_field_zyx!(a,:chi500,res.chi500)
        check_coordinate_consistency(a)
    end
    EquilibriumOutcome(valid,reason,backend.config.model,mode,st.steps,st.seconds,messages,deepcopy(st))
end

"""Whether reconstructions record what the equilibrium adjoint needs (HSEMHS backends; a no-op for the others)."""
set_equilibrium_record!(backend::HSEMHSBackend,on::Bool)=(backend.record=on; backend)
set_equilibrium_record!(backend,on::Bool)=backend
"""Whether reconstructions currently keep an adjoint record (only HSEMHS backends keep one)."""
equilibrium_recording(backend::HSEMHSBackend)=backend.record
equilibrium_recording(backend)=false
"""Whether a state reconstructed now is complete for the derivatives: true unless the backend keeps an adjoint record
and recording is off."""
equilibrium_recorded(backend::HSEMHSBackend)=backend.record
equilibrium_recorded(backend)=true
"""Whether `equilibrium_vjp!` can differentiate this backend (an HSEMHS backend without a given nₑ)."""
supports_equilibrium_adjoint(backend::HSEMHSBackend)=!backend.ne_given
supports_equilibrium_adjoint(backend)=false

"""
    equilibrium_vjp!(bar, backend, distributed, context) -> status or nothing

Pulls the cotangents of the equilibrium's outputs in `bar` (pgas, rho, ne, z, chi500) back to the temperature and, when
present, the magnetic field (added to `bar`), through `HSEMHS.adjoint_embedded!` at the last reconstruction, which must
have been recorded (`set_equilibrium_record!`). Collective. Returns HSEMHS's status (:exact, :stationary,
:not_stationary), or `nothing` for a backend without an adjoint (the caller then differentiates it otherwise).
"""
function equilibrium_vjp!(bar,backend::HSEMHSBackend,distributed::DistributedAtmosphere,context::ParallelContext)
    backend.ne_given && return nothing
    backend.closed && throw(ArgumentError("the equilibrium backend is closed"))
    a=distributed.local_atmosphere
    # the cotangent and the adjoint's arrays are the backend's (the cotangent's other fields stay zero)
    hb=get!(()->HSEMHS.EquilibriumCotangent(backend.active),backend.buffers,:cotangent)::HSEMHS.EquilibriumCotangent
    permutedims!(hb.Pgas,bar.pgas,(1,3,2)); permutedims!(hb.rho,bar.rho,(1,3,2)); permutedims!(hb.ne,bar.ne,(1,3,2))
    permutedims!(hb.chi500,bar.chi500,(1,3,2)); permutedims!(hb.z,bar.z,(1,3,2))
    out=get(backend.buffers,:adjoint,nothing)
    adj=try
        HSEMHS.adjoint_embedded!(backend.active,hb;out=out)
    catch e
        e isa WittBifrostEOS.InvalidInput ? throw(ArgumentError(e.msg)) : rethrow()
    end
    backend.buffers[:adjoint]=adj
    _add_zxy!(bar.temperature,adj.lnT,a.temperature)
    if bar.magnetic_field!==nothing && a.magnetic_field!==nothing
        _add_zxy!(bar.magnetic_field.Bx,adj.Bx); _add_zxy!(bar.magnetic_field.By,adj.By); _add_zxy!(bar.magnetic_field.Bz,adj.Bz)
    end
    adj.status
end
equilibrium_vjp!(bar,backend,distributed,context)=nothing

"""The synthesis's NLTE hydrogen (`build_synthesis_setup(...; nlte_hydrogen)`): the equilibrium's table with `eos_model = "nlte"`, else `nothing`
(Wittmann's LTE state). A given atmosphere with its own hydrogen populations keeps them."""
synthesis_hydrogen(backend::HSEMHSBackend)=backend.config.eos_model=="nlte" ? NLTEHydrogenState(backend.workspace.eos) : nothing
synthesis_hydrogen(backend::GivenAtmosphereBackend)=backend.hydrogen
synthesis_hydrogen(backend)=nothing

function close_equilibrium!(backend::HSEMHSBackend)
    backend.closed && return nothing
    HSEMHS.free_embedded!(backend.workspace); backend.closed=true
    backend.column_workspace===nothing || HSEMHS.free_embedded!(backend.column_workspace)
    nothing
end
