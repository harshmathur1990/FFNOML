# ---------------------------------------------------------------------------------------------------------------------
# DensityCorrectionBackend: the equilibrium of an atmosphere whose density and electron density are prescribed.
#
# Stages of every evaluation (each from immutable references, so nothing accumulates across trials):
#   controls (T) → reference ρ (prescribed) → correction (none in this version; the slot `correction` is for a later
#   δ log ρ) → P(T, ρ) (inverse EOS table, `pressure_from_density!`) → nₑ (prescribed) → χ₅₀₀ (`chi500_continuum!`,
#   Muspel's continuum at 500 nm with the prescribed nₑ; the EOS table's χ₅₀₀ only behind an explicit experimental flag)
#   → coordinates on the native axis (`reconstruct_vertical!`: z, τ₅₀₀, m).
#
# Data ownership. The backend owns, taken once at preparation and never changed:
#   rho_reference, ne_reference   copies of the input ρ [kg m⁻³] and nₑ [m⁻³]
#   the EOS table, the hydrogen state (Wittmann-Kurucz, or the NLTE table's) and the 500 nm continuum model
#   the anchor and its reference heights, m₁ (in `vertical.m_top`), g
# and, overwritten by every reconstruction, the partials (pressure.P_T, chi500.chi_T, chi500.chi_P), its own χ₅₀₀ (`chi`),
# the coordinates (`vertical`) and a copy of the temperature they belong to (`temperature_stamp`). A reconstruction
# copies rho_reference and ne_reference into `a.rho` and `a.ne`, and writes `a.pgas`, `a.chi500`, `a.z` and
# `a.logtau500` (τ mode: the axis, bitwise); `h_neutral` and `h_proton` stay `nothing`. The derivative calls read only
# the backend's arrays, so a field of the atmosphere changed between calls (for instance `_restore_trial_reference!`)
# cannot make them inconsistent; they check that `a.temperature` is still the stamped one.
#
# Derivatives (ρ and nₑ prescribed: δρ = δnₑ = 0). Partials of χ₅₀₀ are at fixed P (Thermodynamics.jl), so the pressure
# dependence enters once, through P_T = ∂P/∂T|ρ:
#   tangent   δP = P_T δT,  δρ = 0,  δnₑ = 0,  δχ = χ_T δT + χ_P δP,  δz = R_z(δχ) (reconstruct_vertical_jvp!)
#   adjoint   χ̄ = bar.chi500 + R_zᵀ(bar.z),  P̄ = bar.pgas + χ_P χ̄,  T̄ += χ_T χ̄ + P_T P̄
# R_z: τ mode, the height recurrence and the anchor; m mode, zero with a native-level (or top) anchor (z depends on ρ
# only), the τ = 1 crossing with TauUnityAnchor; z mode, zero (the grid). bar.rho and bar.ne are dropped: ρ and nₑ do not
# depend on the controls. τ off a τ axis and m are not in the tangent or cotangent (nothing in the spectrum uses them:
# the m-axis formal solution integrates in m with weight m/ρ, the z-axis one along z).
#
# Collectives: only the failure counts of every reconstruction and, once at preparation, the m-mode anchor level (the
# mean over all columns of all ranks). Everything else is column-local, so any decomposition (x slabs, 2-D) works.
# ---------------------------------------------------------------------------------------------------------------------

"""
    DensityBackendOptions(; kwargs...)

Settings of a `DensityCorrectionBackend` (what `[density]`, `[electron_density]`, `[geometry]` and `[equilibrium]` select):
- `eos_table_file` [path] or `eos_table` (a loaded `WittBifrostEOS.EOSTable`): the HSEMHS EOS table of P(T, ρ);
  `eos_model` "lte" (Wittmann-Kurucz hydrogen from the synthesis EOS) or "nlte" (the table's NLTE hydrogen).
- `gravity_m_s2` (274): g of the hydrostatic top column mass.
- `chi500`: `:continuum` (default; Muspel at 500 nm with the prescribed nₑ) or `:eos_table`, which needs
  `experimental_eos_table_chi500 = true` (it carries the EOS's own nₑ, not the prescribed one) and warns.
- `anchor`: `:default` (τ and m modes: native level; z mode: none), `:native_level`, `:tau_unity` or `:top`;
  `anchor_value`: the native level (log₁₀ τ₅₀₀ or log₁₀ m [kg m⁻²]); default τ mode 0, m mode the mean over all columns
  of log₁₀ m at the initial τ = 1 surface (reduced once over the ranks, then frozen).
- `reference_heights`: `:auto` (default: `:initial` if the input carries z, else `:zero`), `:initial`, `:zero`, or a
  matrix [m] (source `:dataset`): the global (nx, ny) map or this rank's tile.
- `top_column_mass` (τ and z modes): `:initial` (default: m₁ = P₁/(μ g) of the initial state, once, then frozen),
  `:hydrostatic` (m₁ = P₁/(μ g) of every reconstruction's own P₁), or a scalar or matrix [kg m⁻²] of the initial
  atmosphere (global map or tile; frozen). m₁ enters only m (and nothing on the τ or m axes' z, nor z mode's τ, whose top
  closure is a length), so neither policy changes the tangent or the adjoint.
- `anchor_value_source`, `reference_heights_source`: free text for the provenance and the log (the configuration's
  reason for the default it took), recorded as given.
- `reference = :prescribed`, `correction = :none`, `electron_density = :prescribed`: the only values of this version.
"""
Base.@kwdef struct DensityBackendOptions
    eos_table_file::String=""
    eos_table::Any=nothing
    eos_model::String="lte"
    gravity_m_s2::Float64=274.0
    chi500::Symbol=:continuum
    experimental_eos_table_chi500::Bool=false
    anchor::Symbol=:default
    anchor_value::Union{Nothing,Float64}=nothing
    reference_heights::Any=:auto
    top_column_mass::Any=:initial
    anchor_value_source::String=""
    reference_heights_source::String=""
    reference::Symbol=:prescribed
    correction::Symbol=:none
    electron_density::Symbol=:prescribed
end

"""
The equilibrium of an atmosphere with prescribed ρ and nₑ: P(T, ρ) from the EOS table, χ₅₀₀ from the continuum with the
prescribed nₑ, and z, τ₅₀₀, m on the native axis (file header). Built by `prepare_density_equilibrium`; implements
`reconstruct_equilibrium!`, `equilibrium_jvp!` and `equilibrium_vjp!` (exact) for temperature controls.
"""
mutable struct DensityCorrectionBackend{H,C,A<:Union{Nothing,VerticalAnchor}} <: AbstractEquilibriumBackend
    options::DensityBackendOptions
    mode::Symbol                                    # native coordinate (:log10tau500, :log10m, :z_m)
    axis::Vector{Float64}
    table::WittBifrostEOS.EOSTable
    hydrogen::H                                     # WittmannKuruczState or NLTEHydrogenState (χ₅₀₀'s and the synthesis's hydrogen)
    continuum::C                                    # MuspelContinuumModel at 500 nm, or nothing (EOS-table χ₅₀₀)
    gravity::Float64
    rho_reference::Array{Float64,3}                 # immutable after preparation
    ne_reference::Array{Float64,3}                  # immutable after preparation
    correction::Nothing                             # a later δ log ρ correction; none here
    pressure::PressureWorkspace
    chi500::Chi500Workspace
    chi::Array{Float64,3}                           # χ₅₀₀ of the last reconstruction (the derivatives' copy)
    vertical::VerticalReconstructionWorkspace{TrapezoidReconstruction}
    anchor::A                                       # concrete (a type parameter): the per-column calls dispatch statically
    temperature_stamp::Array{Float64,3}
    stamped::Bool                                   # the last reconstruction was valid and the partials belong to the stamp
    chi_bar::Array{Float64,3}                       # adjoint scratch: χ̄ total
    rho_bar::Nothing                                # ρ̄ of the reconstruction (dropped here: ρ prescribed)
    counts::Vector{Int}                             # out_of_table, not_converged, χ₅₀₀ out_of_range, hydrogen_failed
    provenance::Dict{String,Any}
end

const _DENSITY_MODE_NAMES=Dict(:log10tau500=>"density-ltau",:log10m=>"density-logm",:z_m=>"density-z")

"""Throws the same error on every rank when any rank's `f()` throws (the local message where it failed)."""
function _density_agree(f,context,what)
    message=try
        f(); ""
    catch e
        e isa InterruptException && rethrow()
        sprint(showerror,e)
    end
    failed=allreduce_max(isempty(message) ? 0 : 1,context)
    failed==0 && return nothing
    throw(ArgumentError(isempty(message) ? "$what failed on another rank" : message))
end

"""A per-column input: a scalar, the global (nx, ny) map (sliced to the tile) or the tile itself."""
function _tile_matrix(value,distributed,name)
    _,nx,ny=size(distributed.local_atmosphere.temperature); tile=distributed.tile
    value isa Real && return fill(Float64(value),nx,ny)
    value isa AbstractMatrix || throw(ArgumentError("$name must be a number or an (nx, ny) matrix"))
    size(value)==(nx,ny) && return Matrix{Float64}(value)
    size(value)==(tile.global_nx,tile.global_ny) && return Matrix{Float64}(value[tile.xrange,tile.yrange])
    throw(DimensionMismatch("$name has size $(size(value)); expected the global $((tile.global_nx,tile.global_ny)) or the tile $((nx,ny))"))
end

"""
    prepare_density_equilibrium(options, distributed, context; synthesis_eos=nothing) -> DensityCorrectionBackend

Collective, once. Takes immutable copies of the atmosphere's ρ and nₑ, loads the EOS table, the hydrogen state
(`synthesis_eos`, a `WittmannEOS`, for `eos_model = "lte"`) and the 500 nm continuum (the Muspel extension), solves the
initial state (an informative error, on every rank, when it is outside the EOS or continuum tables), freezes m₁, the
anchor level and the reference heights, and writes the initial equilibrium into the atmosphere.
"""
function prepare_density_equilibrium(opt::DensityBackendOptions,distributed::DistributedAtmosphere,context::ParallelContext;
        synthesis_eos=nothing)
    a=distributed.local_atmosphere
    nz,nx,ny=size(a.temperature)
    local table,hydrogen,continuum,provenance
    _density_agree(context,"preparing the density backend") do
        opt.reference===:prescribed || throw(ArgumentError("density reference \"$(opt.reference)\" is not available (only \"prescribed\")"))
        opt.correction===:none || throw(ArgumentError("density correction \"$(opt.correction)\" is not available (only \"none\")"))
        opt.electron_density===:prescribed || throw(ArgumentError("electron density source \"$(opt.electron_density)\" is not available (only \"prescribed\")"))
        eltype(a.temperature)===Float64 || throw(ArgumentError("the density backend needs a Float64 atmosphere"))
        for (name,v) in ((:rho,a.rho),(:ne,a.ne))
            v===nothing && throw(ArgumentError("a prescribed-density equilibrium needs the input's $name"))
            all(x->isfinite(x)&&x>0,v) || throw(ArgumentError("the prescribed $name must be finite and positive"))
        end
        opt.eos_model in EOS_MODELS || throw(ArgumentError("eos_model must be \"lte\" or \"nlte\", got \"$(opt.eos_model)\""))
        (isfinite(opt.gravity_m_s2) && opt.gravity_m_s2>0) || throw(ArgumentError("gravity_m_s2 must be positive"))
        opt.chi500 in (:continuum,:eos_table) || throw(ArgumentError("chi500 must be :continuum or :eos_table, got :$(opt.chi500)"))
        opt.chi500===:eos_table && !opt.experimental_eos_table_chi500 && throw(ArgumentError(
            "chi500 = \"eos_table\" carries the EOS's own electron density, not the prescribed one: it needs the explicit experimental flag"))
        opt.anchor in (:default,:native_level,:tau_unity,:top) || throw(ArgumentError("anchor must be native_level, tau_unity or top, got :$(opt.anchor)"))
        vertical_coordinate(a.grid)===:z_m && opt.anchor ∉ (:default,) && throw(ArgumentError("a z grid has no anchor: its heights are the grid"))
        opt.top_column_mass isa Union{Real,AbstractMatrix} || opt.top_column_mass in (:initial,:hydrostatic) || throw(ArgumentError(
            "top_column_mass must be :initial, :hydrostatic, a number or a matrix, got $(repr(opt.top_column_mass))"))
        table=if opt.eos_table isa WittBifrostEOS.EOSTable
            opt.eos_table
        else
            isfile(opt.eos_table_file) || throw(ArgumentError("EOS table not found: \"$(opt.eos_table_file)\""))
            WittBifrostEOS.load_table(opt.eos_table_file;model=opt.eos_model)
        end
        WittBifrostEOS.eos_model(table)==opt.eos_model || throw(ArgumentError(
            "the EOS table is of model \"$(WittBifrostEOS.eos_model(table))\", not eos_model = \"$(opt.eos_model)\""))
        provenance=_eos_provenance(table,synthesis_eos)
        hydrogen=if opt.eos_model=="nlte"
            NLTEHydrogenState(table)
        else
            synthesis_eos===nothing && throw(ArgumentError("eos_model = \"lte\": χ₅₀₀'s hydrogen needs the synthesis EOS (synthesis_eos)"))
            WittmannKuruczState(synthesis_eos)
        end
        continuum=if opt.chi500===:continuum
            isempty(methods(chi500_continuum!)) && throw(ArgumentError("χ₅₀₀ from the continuum needs the Muspel extension (import Muspel)"))
            build_muspel_continuum_model(500.0;eos=hydrogen)
        else
            nothing
        end
    end
    opt.chi500===:eos_table && isroot(context) && @warn "EXPERIMENTAL: chi500 from the EOS table carries the EOS's own electron density, not the prescribed one"
    mode=vertical_coordinate(a.grid); axis=Vector{Float64}(native_depth(a.grid))
    initial_z=a.z===nothing ? nothing : copy(a.z)
    column_z=mode===:z_m && a.column_heights ? a.z : nothing
    vertical=VerticalReconstructionWorkspace(mode,axis,nx,ny;mu=reconstruction_mu(a.grid.view),column_z)
    b=DensityCorrectionBackend(opt,mode,axis,table,hydrogen,continuum,opt.gravity_m_s2,copy(a.rho),copy(a.ne),nothing,
        PressureWorkspace(nz,nx,ny),Chi500Workspace(nz,nx,ny),fill(NaN,nz,nx,ny),vertical,nothing,fill(NaN,nz,nx,ny),false,
        zeros(nz,nx,ny),nothing,zeros(Int,4),provenance)
    # the initial state: outside the tables is an error here, not a rejected trial
    _density_state!(b,a.temperature)
    _density_reduce!(b.counts,context)
    any(!iszero,b.counts) && throw(ArgumentError("the initial atmosphere has no state with the prescribed density: "*
        join(_density_messages(b.counts),"; ")))
    # m₁ (τ and z modes), frozen
    top_source="axis"
    if mode!==:log10m
        if opt.top_column_mass===:initial
            hydrostatic_top_column_mass!(vertical,b.pressure.P,b.gravity); top_source="hydrostatic P1/(mu g) of the initial state, frozen"
        elseif opt.top_column_mass===:hydrostatic
            hydrostatic_top_column_mass!(vertical,b.pressure.P,b.gravity); top_source="hydrostatic P1/(mu g) of every reconstruction"
        else
            set_top_column_mass!(vertical,_tile_matrix(opt.top_column_mass,distributed,"top_column_mass")); top_source="the initial atmosphere"
        end
    end
    anchor=_density_anchor(b,opt,distributed,context,initial_z)
    b=DensityCorrectionBackend((n===:anchor ? anchor : getfield(b,n) for n in fieldnames(DensityCorrectionBackend))...)
    # the initial equilibrium into the atmosphere
    _density_finish!(b,a)
    provenance["mode"]=_DENSITY_MODE_NAMES[mode]; provenance["gravity_m_s2"]=b.gravity; provenance["eos_model"]=opt.eos_model
    provenance["density_reference"]="prescribed"; provenance["density_correction"]="none"; provenance["electron_density"]="prescribed"
    provenance["chi500_source"]=opt.chi500===:continuum ? "muspel_continuum_prescribed_ne" : "eos_table_experimental"
    provenance["anchor"]=describe_anchor(b.anchor); provenance["top_column_mass"]=top_source
    merge!(provenance,_density_anchor_provenance(b.anchor,opt))
    provenance["quadrature"]="trapezoid in z"
    provenance["mu"]=vertical.mu
    provenance["mu_convention"]="tau500 and m along the atmosphere's columns, cosine mu = $(vertical.mu) (the line of sight on "*
        "log tau500 and log m axes; vertical, mu = 1, on z): dz = -mu dtau/chi500, dm = rho |dz|/mu"
    isempty(opt.eos_table_file) || (provenance["eos_table_file"]=abspath(opt.eos_table_file))
    _log_line(context,"EQUILIBRIUM density backend $(provenance["mode"]): rho and ne prescribed, P from the EOS table, chi500 "*
        "$(provenance["chi500_source"]); $(provenance["anchor"])"*
        (isempty(opt.anchor_value_source) ? "" : " (anchor level: $(opt.anchor_value_source))")*
        (isempty(opt.reference_heights_source) ? "" : " (reference heights: $(opt.reference_heights_source))")*
        "; top column mass: $top_source")
    b
end

"""The anchor's provenance entries: type, level, where the level and the reference heights come from."""
function _density_anchor_provenance(anchor,opt)
    p=Dict{String,Any}()
    p["anchor_type"]=anchor===nothing ? "none" : anchor isa NativeLevelAnchor ? "native_level" : anchor isa TauUnityAnchor ? "tau_unity" : "top"
    p["anchor_value"]=anchor isa NativeLevelAnchor ? anchor.value : NaN
    p["anchor_value_source"]=anchor isa NativeLevelAnchor ? (isempty(opt.anchor_value_source) ?
        (opt.anchor_value===nothing ? "default" : "configured") : opt.anchor_value_source) : "none"
    p["reference_heights"]=anchor isa Union{NativeLevelAnchor,TopAnchor} ? string(anchor.source) : "none"
    p["reference_heights_source"]=anchor isa Union{NativeLevelAnchor,TopAnchor} ? (isempty(opt.reference_heights_source) ?
        _reference_source_text(anchor.source) : opt.reference_heights_source) : "none"
    p
end

"""The anchor (frozen): τ and m modes per `opt.anchor`; z mode none. Collective in m mode without `anchor_value`."""
function _density_anchor(b,opt,distributed,context,initial_z)
    mode=b.mode; mode===:z_m && return nothing
    _,nx,ny=size(b.chi); kind=opt.anchor===:default ? :native_level : opt.anchor
    kind===:tau_unity && return TauUnityAnchor()
    value=if kind===:native_level
        if opt.anchor_value!==nothing
            opt.anchor_value
        elseif mode===:log10tau500
            0.0
        else
            # the initial τ = 1 surface (τ does not depend on the anchor): the mean of log₁₀ m over all columns, once
            reconstruct_vertical!(b.vertical,mode,b.axis,b.chi,b.rho_reference,TopAnchor(zeros(nx,ny);source=:zero))
            level=tau_unity_log10m!(zeros(nx,ny),b.vertical)
            allreduce_sum(sum(level),context)/allreduce_sum(length(level),context)
        end
    else
        nothing
    end
    source=opt.reference_heights
    source===:auto && (source=initial_z===nothing ? :zero : :initial)
    zref,src=if source===:zero
        zeros(nx,ny),:zero
    elseif source===:initial
        initial_z===nothing && throw(ArgumentError("reference_heights = \"initial\" needs heights in the input atmosphere"))
        if kind===:native_level
            native_level_heights!(zeros(nx,ny),NativeLevelAnchor(mode,b.axis,value,zeros(nx,ny);source=:zero),initial_z),:initial
        else
            Matrix{Float64}(initial_z[1,:,:]),:initial
        end
    else
        _tile_matrix(source,distributed,"reference_heights"),:dataset
    end
    kind===:top && return TopAnchor(zref;source=src)
    try
        NativeLevelAnchor(mode,b.axis,value,zref;source=src)
    catch e
        e isa ArgumentError || rethrow()
        throw(ArgumentError("density backend anchor: $(e.msg); set anchor_value inside the axis, or another anchor"))
    end
end

"""P and χ₅₀₀ (with their partials) of temperature `T` at the prescribed ρ and nₑ, and the local failure counts in
`b.counts`. Column-local, no collective, no allocation."""
function _density_state!(b::DensityCorrectionBackend,T)
    pressure_from_density!(b.pressure,T,b.rho_reference;tab=b.table)
    if b.continuum===nothing
        chi500_table!(b.chi,b.chi500,b.table,T,b.pressure.P)
    else
        chi500_continuum!(b.chi,b.chi500,b.continuum,T,b.pressure.P,b.ne_reference)
    end
    out=0; failed=0; range=0; hydrogen=0
    ps=b.pressure.status; cs=b.chi500.status
    @inbounds for i in eachindex(ps,cs)
        p=ps[i]
        if p==THERMO_OUT_OF_TABLE
            out+=1
        elseif p==THERMO_NOT_CONVERGED
            failed+=1
        else                                     # χ₅₀₀ failures where P exists (a failed P fails χ₅₀₀ too)
            c=cs[i]; range+=c==CHI500_OUT_OF_RANGE; hydrogen+=c==CHI500_HYDROGEN_FAILED
        end
    end
    b.counts[1]=out; b.counts[2]=failed; b.counts[3]=range; b.counts[4]=hydrogen
    nothing
end

"""The counts summed over all ranks, in place (every rank then takes the same branch)."""
function _density_reduce!(counts::Vector{Int},context::ParallelContext)
    context.enabled && (_assert_mpi_thread(context); MPI.Allreduce!(counts,MPI.SUM,context.comm))
    counts
end

function _density_messages(c)
    m=String[]
    c[1]>0 && push!(m,"$(c[1]) points have a density the EOS table does not reach at their temperature (P out of table)")
    c[2]>0 && push!(m,"$(c[2]) points: the inverse EOS did not converge although the solution lies in the table (an algorithm failure, not a domain one)")
    c[3]>0 && push!(m,"$(c[3]) points have T or the prescribed ne outside the 500 nm continuum table")
    c[4]>0 && push!(m,"$(c[4]) points have no hydrogen state at (T, P)")
    m
end

_density_field!(a,name,like)=(getfield(a,name)===nothing && setfield!(a,name,similar(like)); getfield(a,name))

"""Coordinates and the atmosphere's fields from a valid state; stamps T. With `top_column_mass = :hydrostatic` m₁ is
first set from this state's P₁ (in place)."""
function _density_finish!(b::DensityCorrectionBackend,a)
    if b.mode!==:log10m && b.options.top_column_mass===:hydrostatic
        mt=b.vertical.m_top; P=b.pressure.P; s=1/(b.vertical.mu*b.gravity)
        @inbounds for y in axes(mt,2), x in axes(mt,1)
            mt[x,y]=P[1,x,y]*s
        end
    end
    reconstruct_vertical!(b.vertical,b.mode,b.axis,b.chi,b.rho_reference,b.anchor)
    T=a.temperature
    copyto!(_density_field!(a,:rho,T),b.rho_reference); copyto!(_density_field!(a,:ne,T),b.ne_reference)
    copyto!(_density_field!(a,:pgas,T),b.pressure.P); copyto!(_density_field!(a,:chi500,T),b.chi)
    copyto!(_density_field!(a,:z,T),b.vertical.z); logtau500!(_density_field!(a,:logtau500,T),b.vertical)
    copyto!(b.temperature_stamp,T); b.stamped=true
    nothing
end

"""
    reconstruct_equilibrium!(backend::DensityCorrectionBackend, distributed, context) -> EquilibriumOutcome

Collective. P, χ₅₀₀ and the coordinates of the current temperature from the immutable ρ and nₑ references (file
header). Outside the EOS or continuum tables anywhere (counted on every rank and summed) the outcome is
`valid = false`, reason `:eos_out_of_envelope`, identical on every rank, with the counts by cause in `messages` and
`detail` (an inverse EOS that did not converge is reported apart from a density out of the table); the atmosphere's
fields are then not to be used, and the solver rejects the trial (`equilibrium_rejects_trial`).
"""
function reconstruct_equilibrium!(b::DensityCorrectionBackend,distributed::DistributedAtmosphere,context::ParallelContext)
    started=time(); a=distributed.local_atmosphere
    size(a.temperature)==size(b.rho_reference) || throw(DimensionMismatch("atmosphere $(size(a.temperature)), backend $(size(b.rho_reference))"))
    _forward_stage(context,"equilibrium begin mode=$(_DENSITY_MODE_NAMES[b.mode])")
    _density_state!(b,a.temperature)
    _density_reduce!(b.counts,context)
    valid=all(iszero,b.counts)
    if valid
        _density_finish!(b,a)
    else
        b.stamped=false
    end
    reason=valid ? :converged : :eos_out_of_envelope
    _forward_stage(context,"equilibrium done seconds=$(round(time()-started;digits=1)) valid=$valid reason=$reason")
    detail=(out_of_table=b.counts[1],not_converged=b.counts[2],chi500_out_of_range=b.counts[3],hydrogen_failed=b.counts[4])
    EquilibriumOutcome(valid,reason,:density,b.mode,0,time()-started,valid ? String[] : _density_messages(b.counts),detail)
end

"""Whether an invalid outcome rejects the trial (infeasible, J = Inf) rather than stopping the run: outside the EOS or
continuum tables a temperature step is rejected, as a non-converged HSEMHS solve is."""
equilibrium_rejects_trial(::DensityCorrectionBackend,outcome::EquilibriumOutcome)=outcome.reason in (:eos_out_of_envelope,:not_converged)

@noinline _stale_stamp(i)=throw(ArgumentError("the density backend's partials belong to another temperature (first difference at "*
    "index $i): reconstruct_equilibrium! before equilibrium_jvp!/equilibrium_vjp!"))
@noinline _no_state()=throw(ArgumentError("the density backend has no valid reconstruction to differentiate (the last one was "*
    "outside the EOS or continuum tables)"))
"""Throws unless `T` is bitwise the temperature of the last valid reconstruction. No allocation."""
function _check_density_stamp(b::DensityCorrectionBackend,T)
    b.stamped || _no_state()
    S=b.temperature_stamp
    size(T)==size(S) || throw(DimensionMismatch("temperature $(size(T)), stamp $(size(S))"))
    @inbounds for i in eachindex(T,S)
        T[i]===S[i] || _stale_stamp(i)
    end
    nothing
end

supports_equilibrium_adjoint(::DensityCorrectionBackend)=true
supports_equilibrium_tangent(::DensityCorrectionBackend)=true

"""
    equilibrium_jvp!(d, backend::DensityCorrectionBackend, distributed, context) -> d

From `d.temperature` (δT): d.pgas = P_T δT, d.rho = d.ne = 0, d.chi500 = χ_T δT + χ_P δP (χ_T at fixed P; P enters once,
through δP), d.z = the coordinates' tangent of δχ (τ mode; m mode only with TauUnityAnchor, otherwise exactly 0; z mode 0).
Column-local, no allocation; throws if the temperature is not that of the last valid reconstruction.
"""
function equilibrium_jvp!(d,b::DensityCorrectionBackend,distributed,context)
    _check_density_stamp(b,distributed.local_atmosphere.temperature)
    dT=d.temperature
    pressure_jvp!(d.pgas,b.pressure,dT)
    fill!(d.rho,0); fill!(d.ne,0)
    chiT=b.chi500.chi_T; chiP=b.chi500.chi_P; dchi=d.chi500; dP=d.pgas
    @inbounds for i in eachindex(dchi,dT,dP)
        dchi[i]=chiT[i]*dT[i]+chiP[i]*dP[i]
    end
    reconstruct_vertical_jvp!(d.z,nothing,nothing,b.vertical,b.mode,b.axis,b.chi,b.rho_reference,dchi,nothing,b.anchor)
    d
end

"""
    equilibrium_vjp!(bar, backend::DensityCorrectionBackend, distributed, context) -> :exact

χ̄ = bar.chi500 + (coordinates' transpose of bar.z), P̄ = bar.pgas + χ_P χ̄, bar.temperature += χ_T χ̄ + P_T P̄. bar.rho and
bar.ne are dropped (prescribed, independent of the controls); bar itself is not changed but for its temperature.
Column-local, no allocation; throws if the temperature is not that of the last valid reconstruction.
"""
function equilibrium_vjp!(bar,b::DensityCorrectionBackend,distributed,context)
    _check_density_stamp(b,distributed.local_atmosphere.temperature)
    cb=copyto!(b.chi_bar,bar.chi500)
    reconstruct_vertical_vjp!(cb,b.rho_bar,b.vertical,b.mode,b.axis,b.chi,b.rho_reference,bar.z,nothing,nothing,b.anchor)
    chiT=b.chi500.chi_T; chiP=b.chi500.chi_P; PT=b.pressure.P_T; Tb=bar.temperature; Pb=bar.pgas
    @inbounds for i in eachindex(Tb,cb,Pb)
        c=cb[i]; Tb[i]+=chiT[i]*c+PT[i]*(Pb[i]+chiP[i]*c)
    end
    :exact
end

"""The synthesis's hydrogen: the NLTE table's state with eos_model = "nlte" (the one χ₅₀₀ used), else `nothing`
(the synthesis EOS's Wittmann-Kurucz state, the same library χ₅₀₀ used)."""
synthesis_hydrogen(b::DensityCorrectionBackend)=b.options.eos_model=="nlte" ? b.hydrogen : nothing

"""Persistent bytes of the backend's per-point arrays on this rank (workspaces, references, stamp, scratch)."""
function density_backend_bytes(b::DensityCorrectionBackend)
    arrays=(b.rho_reference,b.ne_reference,b.chi,b.temperature_stamp,b.chi_bar,b.pressure.P,b.pressure.P_T,b.pressure.P_rho,
        b.pressure.status,b.chi500.chi_T,b.chi500.chi_P,b.chi500.chi_ne,b.chi500.status,b.vertical.z,b.vertical.tau,b.vertical.m,
        b.vertical.m_top,b.vertical.top_length,b.vertical.anchor_level,b.vertical.scratch)
    sum(sizeof,arrays)+(b.anchor isa Union{NativeLevelAnchor,TopAnchor} ? sizeof(b.anchor.z_reference) : 0)
end

# ---------------------------------------------------------------------------------------------------------------------
# configuration, inputs and outputs: [density] (DensityConfig in EquilibriumConfig.density) to a prepared backend
# ---------------------------------------------------------------------------------------------------------------------

"""
    read_density_column_map(file, dataset, storage_order, time_index, label; shape=nothing, positive=false) -> Matrix{Float64}

A per-column map of the initial atmosphere file: (y, x), time optional first, as the atmosphere's 3-D fields are stored
(`storage_order = "python"` reverses the dimensions), returned as (x, y). Checks the global (nx, ny) `shape`, finiteness
and, with `positive`, positivity. The density backend's `z_reference_m` [m] and `top_column_mass` [kg m⁻²].
"""
function read_density_column_map(file::AbstractString,dataset::AbstractString,storage_order::Symbol,time_index::Integer,label::AbstractString;
        shape=nothing,positive::Bool=false)
    isfile(file) || throw(ArgumentError("initial atmosphere file not found: $file"))
    raw=h5open(f->_read_dataset(f,dataset),file,"r")
    m=Matrix{Float64}(permutedims(_time_slice(_from_atmosphere_storage(raw,storage_order),time_index,2,"$label ($dataset)"),(2,1)))
    shape===nothing || size(m)==Tuple(shape) || throw(DimensionMismatch(
        "$label ($dataset) covers (x, y) = $(size(m)) columns; the atmosphere has $(Tuple(shape)) (a (y, x) dataset, time optional first)"))
    all(isfinite,m) || throw(ArgumentError("$label ($dataset) must be finite"))
    positive && !all(>(0),m) && throw(ArgumentError("$label ($dataset) must be positive"))
    m
end

"""
    density_backend_options(eq::EquilibriumConfig, nx, ny) -> DensityBackendOptions

The backend's options of a `[density]` configuration (`eq.backend == "density"`) for an atmosphere of (nx, ny) columns
(the global map): the per-column maps read from the initial atmosphere file.
"""
function density_backend_options(eq::EquilibriumConfig,nx::Integer,ny::Integer)
    d=eq.density; d isa DensityConfig || throw(ArgumentError("the equilibrium configuration is not a [density] one"))
    reference=d.reference_heights===:dataset ? read_density_column_map(d.map_file,d.z_reference_dataset,d.storage_order,d.time_index,
        "reference heights z_reference_m";shape=(nx,ny)) : d.reference_heights===:initial ? :initial : :zero
    top=d.top_column_mass_dataset!==nothing ? read_density_column_map(d.map_file,d.top_column_mass_dataset,d.storage_order,d.time_index,
        "top column mass";shape=(nx,ny),positive=true) : d.top_column_mass===:hydrostatic ? :hydrostatic : :initial
    DensityBackendOptions(;eos_table_file=eq.eos_table_file,eos_model=eq.eos_model,gravity_m_s2=eq.gravity_m_s2,chi500=d.chi500,
        experimental_eos_table_chi500=d.chi500===:eos_table,anchor=d.anchor===:none ? :default : d.anchor,anchor_value=d.anchor_value,
        reference_heights=reference,top_column_mass=top,anchor_value_source=d.anchor_value_source,
        reference_heights_source=d.reference_heights_source,reference=d.reference,correction=d.correction,electron_density=d.electron_density)
end

"""
    prepare_density_equilibrium(eq::EquilibriumConfig, distributed, context; synthesis_eos=nothing) -> DensityCorrectionBackend

Collective: the backend of a `[density]` configuration (what `prepare_equilibrium` returns for it). Every rank reads the
per-column maps (small, global) and takes its tile.
"""
function prepare_density_equilibrium(eq::EquilibriumConfig,distributed::DistributedAtmosphere,context::ParallelContext;synthesis_eos=nothing)
    local options
    g=distributed.global_grid
    _density_agree(()->(options=density_backend_options(eq,length(g.x),length(g.y))),context,"reading the density backend's inputs")
    prepare_density_equilibrium(options,distributed,context;synthesis_eos)
end

"""
    check_density_inputs(config, atmosphere_file) -> nothing

The checks of a `[density]` run's inputs that need the atmosphere file and no EOS (the submission preflight and
`read_inversion_inputs` both run them, so they agree): `rho` and `ne` have the temperature's shape; the per-column maps
have its (y, x) shape and valid values; a native-level `anchor_value` lies inside the vertical axis.
"""
function check_density_inputs(config,atmosphere_file::AbstractString)
    eq=config.equilibrium; eq.backend=="density" || return nothing
    d=eq.density; a=config.atmosphere
    h5open(atmosphere_file,"r") do file
        haskey(file,a.temperature_dataset) || throw(ArgumentError("HDF5 dataset not found: $(a.temperature_dataset)"))
        storage(shape)=a.storage_order===:python ? Tuple(reverse(shape)) : Tuple(shape)
        selected(shape,n,label)=length(shape)==n ? shape : length(shape)==n+1 ? Base.tail(shape) :
            throw(DimensionMismatch("$label needs $n dimensions, optionally preceded by time; got $shape"))
        tshape=selected(storage(size(file[a.temperature_dataset])),3,"temperature")
        for (dataset,label) in ((a.rho_dataset,"mass density"),(a.ne_dataset,"electron density"))
            dataset===nothing && continue
            haskey(file,dataset) || throw(ArgumentError("HDF5 dataset not found: $dataset ($label)"))
            s=selected(storage(size(file[dataset])),3,label)
            s==tshape || throw(DimensionMismatch("$label $dataset has shape $s (z, y, x); the temperature has $tshape"))
        end
        if d.anchor===:native_level && d.anchor_value!==nothing
            axis=_read_native_axis(file,config)
            lo,hi=extrema(axis)
            lo<=d.anchor_value<=hi || throw(ArgumentError("[density.geometry] anchor_value = $(d.anchor_value) lies outside the "*
                "input's $(a.vertical_coordinate) axis [$lo, $hi]"))
        end
    end
    shape=h5open(file->begin
        s=size(file[a.temperature_dataset]); s=a.storage_order===:python ? Tuple(reverse(s)) : Tuple(s)
        (s[end],s[end-1])
    end,atmosphere_file,"r")
    d.z_reference_dataset===nothing || read_density_column_map(atmosphere_file,d.z_reference_dataset,a.storage_order,config.time_index,
        "reference heights z_reference_m";shape)
    d.top_column_mass_dataset===nothing || read_density_column_map(atmosphere_file,d.top_column_mass_dataset,a.storage_order,
        config.time_index,"top column mass";shape,positive=true)
    nothing
end

"""Fields of an equilibrium backend for the atmosphere output, gathered to rank 0 (collective): none by default; the
density backend's column mass [kg m⁻²]."""
gather_equilibrium_outputs(backend,distributed,context)=nothing
function gather_equilibrium_outputs(b::DensityCorrectionBackend,distributed,context)
    g=distributed.global_grid
    m=gather_field(DistributedField(b.vertical.m,(nlevels(g),length(g.x),length(g.y)),distributed.tile),context;tag=337)
    isroot(context) ? Dict{String,Any}("column_mass"=>m,"attributes"=>density_output_attributes(b.provenance)) : nothing
end

"""HDF5 attributes of a density-backend atmosphere output: where its coordinates come from."""
function density_output_attributes(p::AbstractDict)
    out=Dict{String,Any}("equilibrium_backend"=>"density")
    for key in ("mode","anchor_type","anchor_value","anchor_value_source","reference_heights","reference_heights_source",
            "chi500_source","quadrature","mu","mu_convention","top_column_mass","density_reference","electron_density","eos_model","gravity_m_s2")
        haskey(p,key) && (out["density_"*key]=p[key])
    end
    out
end
