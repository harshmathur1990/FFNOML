# ---------------------------------------------------------------------------------------------------------------------
# DensityCorrectionBackend: the equilibrium of an atmosphere whose density is prescribed (ρ_ref) or corrected from it by a
# control (ρ = ρ_ref 10^q), with its electron density prescribed or from the EOS.
#
# Stages of every evaluation (each from immutable references, so nothing accumulates across trials):
#   controls (T, and q = delta_logrho) → reference ρ (prescribed) → correction (ρ = ρ_ref 10^q into `correction`, or
#   none) → P(T, ρ) (inverse EOS table, `pressure_from_density!`) → nₑ (prescribed, or the table's nₑ(T, P),
#   `electron_density_from_table!`) → χ₅₀₀ (`chi500_continuum!`, Muspel's continuum at 500 nm with that nₑ; the EOS
#   table's χ₅₀₀ with the EOS's nₑ, or behind an explicit experimental flag with a prescribed one) → coordinates on the
#   native axis (`reconstruct_vertical!`: z, τ₅₀₀, m).
#
# Data ownership. The backend owns, taken once at preparation and never changed:
#   rho_reference, ne_reference   copies of the input ρ [kg m⁻³] and (prescribed) nₑ [m⁻³]
#   the EOS table, the hydrogen state (Wittmann-Kurucz, or the NLTE table's) and the 500 nm continuum model
#   the anchor and its reference heights (or, total-pressure anchor, P_ref and the gauge), m₁ (in `vertical.m_top`), g
# These frozen boundary values are written into every solver checkpoint (`equilibrium_run_state`) and set back from it on
# a restart (`restore_equilibrium_run_state!`), never recomputed from the restarted atmosphere.
# and, overwritten by every reconstruction, the partials (pressure.P_T, chi500.chi_T, chi500.chi_P, and with the EOS's
# nₑ electron.ne_T, electron.ne_P, chi500.chi_ne), the EOS's nₑ (`electron.ne`), its own χ₅₀₀ (`chi`), the coordinates
# (`vertical`) and a copy of the temperature they belong to (`temperature_stamp`). A reconstruction copies rho_reference
# and the run's nₑ into `a.rho` and `a.ne`, and writes `a.pgas`, `a.chi500`, `a.z` and
# `a.logtau500` (τ mode: the axis, bitwise); `h_neutral` and `h_proton` stay `nothing` (preparation refuses an
# atmosphere with either). The derivative calls read only the backend's arrays, so a field of the atmosphere changed
# between calls (for instance `_restore_trial_reference!`) cannot make them inconsistent; they check that
# `a.temperature` is still the stamped one.
#
# Derivatives. Partials of nₑ and χ₅₀₀ are at fixed P (Thermodynamics.jl), so the pressure dependence enters once,
# through P_T = ∂P/∂T|ρ and P_ρ = ∂P/∂ρ|T:
#   tangent   δρ = ρ ln 10 δq (0 without a correction),  δP = P_T δT + P_ρ δρ,  δnₑ = ne_T δT + ne_P δP (0 when prescribed),  δχ = χ_T δT + χ_P δP + χ_ne δnₑ,
#             δz = R_z(δχ, δρ) + A(δP, δB, δρ) (reconstruct_vertical_jvp!)
#   adjoint   χ̄ = bar.chi500 + R_zᵀ(bar.z),  n̄ₑ = bar.ne + χ_ne χ̄ (EOS nₑ; dropped when prescribed),
#             P̄ = bar.pgas + χ_P χ̄ + ne_P n̄ₑ + A_Pᵀ(bar.z),  T̄ += χ_T χ̄ + ne_T n̄ₑ + P_T P̄,  B̄ += A_Bᵀ(bar.z),
#             q̄ += ρ ln 10 (bar.rho + P_ρ P̄ + R_ρᵀ(bar.z))  (with a correction)
# R_z: τ mode, the height recurrence and the anchor; m mode, zero with a native-level (or top) anchor (z depends on ρ
# only), the τ = 1 crossing with TauUnityAnchor; z mode, zero (the grid). A: the total-pressure anchor's shift, through
# P_tot = P + B²/(2μ₀) at the crossing (TotalPressureAnchor; zero otherwise), so with that anchor a magnetic control gets
# its height derivative too. Without a correction bar.rho is dropped (ρ does not depend on the controls), and bar.ne with
# a prescribed nₑ. R_ρ: m mode, the height recurrence in ρ (and the τ = 1 crossing); τ mode, the total-pressure anchor's
# hydrostatic extrapolation below a column's bottom only.
# τ off a τ axis and m are not in the tangent or cotangent (nothing in the spectrum uses them: the m-axis formal solution
# integrates in m with weight m/ρ, the z-axis one along z).
#
# Collectives: only the failure counts of every reconstruction and, once at preparation, the m-mode anchor level (the
# mean over all columns of all ranks), P_ref (the median over all columns), the gauge (a mean over all columns) and the
# global maps a checkpoint keeps. Everything else is column-local, so any decomposition (x slabs, 2-D) works.
# ---------------------------------------------------------------------------------------------------------------------

"""
    DensityBackendOptions(; kwargs...)

Settings of a `DensityCorrectionBackend` (what `[density]`, `[electron_density]`, `[geometry]` and `[equilibrium]` select):
- `eos_table_file` [path] or `eos_table` (a loaded `WittBifrostEOS.EOSTable`): the HSEMHS EOS table of P(T, ρ);
  `eos_model` "lte" (Wittmann-Kurucz hydrogen from the synthesis EOS) or "nlte" (the table's NLTE hydrogen).
- `gravity_m_s2` (274): g of the hydrostatic top column mass.
- `electron_density`: `:prescribed` (the input's nₑ, immutable) or `:eos` (the table's nₑ(T, P) at the reconstructed P,
  recomputed with every reconstruction, with its derivatives; the input must not carry nₑ).
- `chi500`: `:continuum` (default; Muspel at 500 nm with the run's nₑ) or `:eos_table`; with a prescribed nₑ the latter
  needs `experimental_eos_table_chi500 = true` (it carries the EOS's own nₑ, not the prescribed one) and warns.
- `anchor`: `:default` (τ and m modes: `:native_level` when `reference_heights` is a matrix (the z_reference_m dataset),
  else `:total_pressure`; z mode: none), `:total_pressure`, `:native_level`, `:tau_unity` or `:top`;
  `anchor_value`: the native level (log₁₀ τ₅₀₀ or log₁₀ m [kg m⁻²]); default τ mode 0, m mode the mean over all columns
  of log₁₀ m at the initial τ = 1 surface (reduced once over the ranks, then frozen).
- `reference_heights` (native level and top anchors): `:auto` (default: `:initial`), `:initial` (the input's heights
  when it carries z, else the initial atmosphere's heights under the total-pressure alignment: source `:alignment`),
  `:zero`, or a matrix [m] (source `:dataset`): the global (nx, ny) map or this rank's tile.
- `top_column_mass` (τ and z modes): `:initial` (default: m₁ = P₁/(μ g) of the initial state, once), or a scalar or
  matrix [kg m⁻²] of the initial atmosphere (global map or tile); frozen either way, through every trial and restart.
  m₁ enters only m (and nothing on the τ or m axes' z, nor z mode's τ, whose top closure is a length), so it is not in the
  tangent or the adjoint (δm₁ = 0).
- `anchor_value_source`, `reference_heights_source`: free text for the provenance and the log (the configuration's
  reason for the default it took), recorded as given.
- `correction`: `:none` (ρ = ρ_ref) or `:delta_logrho` (ρ = ρ_ref 10^q with q = `atmosphere.delta_logrho`, the control,
  applied anew from the immutable ρ_ref at every reconstruction, so corrections never accumulate).
- `reference = :prescribed`: the backend itself always takes ρ_ref as given; `external_reference = true` marks a ρ_ref that
  an outer backend replaces before every reconstruction (`set_density_reference!`, the HSE/MHS reference of
  `ReferenceDensityBackend`), with its tangent in `rho_ref_tangent` and the adjoint's ρ̄_ref in `rho_ref_bar`.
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
    external_reference::Bool=false            # ρ_ref set by an outer backend before every reconstruction (HSE/MHS reference)
end

"""
The equilibrium of an atmosphere with prescribed ρ: P(T, ρ) from the EOS table, nₑ prescribed or the EOS's nₑ(T, P), χ₅₀₀
from the continuum with that nₑ, and z, τ₅₀₀, m on the native axis (file header). Built by `prepare_density_equilibrium`; implements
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
    ne_reference::Array{Float64,3}                  # immutable after preparation (prescribed nₑ; empty with the EOS's)
    electron::ElectronDensityWorkspace              # nₑ(T, P) of the EOS and its partials (empty with a prescribed nₑ)
    correction::Array{Float64,3}                    # ρ = ρ_ref 10^q of the last reconstruction (empty without a correction)
    correction_stamp::Array{Float64,3}              # q of the last valid reconstruction (empty without a correction)
    pressure::PressureWorkspace
    chi500::Chi500Workspace
    chi::Array{Float64,3}                           # χ₅₀₀ of the last reconstruction (the derivatives' copy)
    vertical::VerticalReconstructionWorkspace{TrapezoidReconstruction}
    anchor::A                                       # concrete (a type parameter): the per-column calls dispatch statically
    temperature_stamp::Array{Float64,3}
    stamped::Bool                                   # the last reconstruction was valid and the partials belong to the stamp
    chi_bar::Array{Float64,3}                       # adjoint scratch: χ̄ total
    rho_bar::Array{Float64,3}                       # adjoint scratch: the coordinates' ρ̄ (empty when ρ is fixed)
    rho_ref_tangent::Array{Float64,3}               # external reference: δρ_ref for the next equilibrium_jvp! (set by the outer backend)
    rho_ref_bar::Array{Float64,3}                   # external reference: ρ̄_ref of the last equilibrium_vjp! (overwritten)
    p_bar::Array{Float64,3}                         # adjoint scratch: the total-pressure anchor's P̄ (empty with other anchors)
    counts::Vector{Int}                             # out_of_table, not_converged, χ₅₀₀ out_of_range, hydrogen_failed
    provenance::Dict{String,Any}
    run_state::Any                                  # the frozen boundary values for checkpoints (`equilibrium_run_state`)
end

const _DENSITY_MODE_NAMES=Dict(:log10tau500=>"density-ltau",:log10m=>"density-logm",:z_m=>"density-z")

"""Throws on every rank when any rank's `f()` throws: the local message where it failed, elsewhere the message of the
highest failing rank, named. Collective: every rank must call it, whatever `f` does."""
function _density_agree(f,context,what)
    message=try
        f(); ""
    catch e
        e isa InterruptException && rethrow()
        sprint(showerror,e)
    end
    failed=allreduce_max(isempty(message) ? 0 : context.rank+1,context)
    failed==0 && return nothing
    relayed=context.enabled ? (_assert_mpi_thread(context); MPI.bcast(message,context.comm;root=failed-1)) : message
    isempty(message) || throw(ArgumentError(message))
    throw(ArgumentError("$what failed on rank $(failed-1): $relayed"))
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
        opt.correction in (:none,:delta_logrho) || throw(ArgumentError(
            "density correction \"$(opt.correction)\" is not available (\"none\" or \"delta_logrho\")"))
        if opt.correction===:delta_logrho
            a.delta_logrho===nothing && throw(ArgumentError("density correction \"delta_logrho\": the atmosphere has no delta_logrho "*
                "field (q, the control; zero at the start unless the input gives one)"))
            all(isfinite,a.delta_logrho) || throw(ArgumentError("delta_logrho must be finite"))
        else
            a.delta_logrho===nothing || throw(ArgumentError("the atmosphere carries delta_logrho but the density correction is \"none\""))
        end
        opt.electron_density in (:prescribed,:eos) || throw(ArgumentError(
            "electron density source \"$(opt.electron_density)\" is not available (\"prescribed\" or \"eos\")"))
        eltype(a.temperature)===Float64 || throw(ArgumentError("the density backend needs a Float64 atmosphere"))
        for (name,v) in (opt.electron_density===:prescribed ? ((:rho,a.rho),(:ne,a.ne)) : ((:rho,a.rho),))
            v===nothing && throw(ArgumentError("a prescribed-density equilibrium needs the input's $name"))
            all(x->isfinite(x)&&x>0,v) || throw(ArgumentError("the prescribed $name must be finite and positive"))
        end
        opt.electron_density===:eos && a.ne!==nothing && throw(ArgumentError("electron density source \"eos\": the input "*
            "carries nₑ, which would be replaced; remove it (or use source \"prescribed\")"))
        # χ₅₀₀ and the heights take hydrogen from the EOS, the synthesis would take the atmosphere's: refused until
        # prescribed hydrogen populations are supported throughout
        (a.h_neutral===nothing && a.h_proton===nothing) || throw(ArgumentError("the atmosphere holds hydrogen populations "*
            "(h_neutral or h_proton); the density backend takes hydrogen from the EOS and does not support given populations"))
        opt.eos_model in EOS_MODELS || throw(ArgumentError("eos_model must be \"lte\" or \"nlte\", got \"$(opt.eos_model)\""))
        (isfinite(opt.gravity_m_s2) && opt.gravity_m_s2>0) || throw(ArgumentError("gravity_m_s2 must be positive"))
        opt.chi500 in (:continuum,:eos_table) || throw(ArgumentError("chi500 must be :continuum or :eos_table, got :$(opt.chi500)"))
        opt.chi500===:eos_table && opt.electron_density===:prescribed && !opt.experimental_eos_table_chi500 && throw(ArgumentError(
            "chi500 = \"eos_table\" carries the EOS's own electron density, not the prescribed one: it needs the explicit experimental flag"))
        opt.anchor in (:default,:total_pressure,:native_level,:tau_unity,:top) || throw(ArgumentError(
            "anchor must be total_pressure, native_level, tau_unity or top, got :$(opt.anchor)"))
        a.magnetic_field===nothing || a.magnetic_field isa MagneticField3D{Float64,Array{Float64,3}} || throw(ArgumentError(
            "the density backend needs the magnetic field as Float64 arrays"))
        vertical_coordinate(a.grid)===:z_m && opt.anchor ∉ (:default,) && throw(ArgumentError("a z grid has no anchor: its heights are the grid"))
        opt.top_column_mass isa Union{Real,AbstractMatrix} || opt.top_column_mass===:initial || throw(ArgumentError(
            "top_column_mass must be :initial, a number or a matrix (m1 is frozen at preparation), got $(repr(opt.top_column_mass))"))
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
    opt.chi500===:eos_table && opt.electron_density===:prescribed && isroot(context) &&
        @warn "EXPERIMENTAL: chi500 from the EOS table carries the EOS's own electron density, not the prescribed one"
    mode=vertical_coordinate(a.grid); axis=Vector{Float64}(native_depth(a.grid))
    initial_z=a.z===nothing ? nothing : copy(a.z)
    column_z=mode===:z_m && a.column_heights ? a.z : nothing
    # Each rank-local stage below runs under _density_agree (a failure on one rank is the same error on all); the
    # collectives between them (the failure counts, the anchor's reductions) run outside, on every rank.
    local vertical
    _density_agree(()->(vertical=VerticalReconstructionWorkspace(mode,axis,nx,ny;mu=reconstruction_mu(a.grid.view),column_z)),
        context,"setting up the vertical reconstruction")
    eos_ne=opt.electron_density===:eos; corrected=opt.correction===:delta_logrho; external=opt.external_reference
    tile()=corrected ? fill(NaN,nz,nx,ny) : zeros(0,0,0)
    b=DensityCorrectionBackend(opt,mode,axis,table,hydrogen,continuum,opt.gravity_m_s2,copy(a.rho),eos_ne ? zeros(0,0,0) : copy(a.ne),
        eos_ne ? ElectronDensityWorkspace(nz,nx,ny) : ElectronDensityWorkspace(),tile(),tile(),
        PressureWorkspace(nz,nx,ny;density_partial=corrected||external),Chi500Workspace(nz,nx,ny;ne_partial=eos_ne),fill(NaN,nz,nx,ny),
        vertical,nothing,fill(NaN,nz,nx,ny),false,zeros(nz,nx,ny),corrected||external ? zeros(nz,nx,ny) : zeros(0,0,0),
        external ? zeros(nz,nx,ny) : zeros(0,0,0),external ? zeros(nz,nx,ny) : zeros(0,0,0),zeros(0,0,0),zeros(Int,4),provenance,nothing)
    # the initial state: outside the tables is an error here, not a rejected trial
    _density_agree(()->_density_state!(b,a.temperature,a.delta_logrho),context,"solving the initial state")
    _density_reduce!(b.counts,context)
    any(!iszero,b.counts) && throw(ArgumentError("the initial atmosphere has no state with the prescribed density: "*
        join(_density_messages(b.counts),"; ")))
    # m₁ (τ and z modes), frozen
    top_source="the axis (log10 m: m1 is the native coordinate)"
    if mode!==:log10m
        if opt.top_column_mass===:initial
            _density_agree(()->hydrostatic_top_column_mass!(vertical,b.pressure.P,b.gravity),context,"freezing the top column mass")
            top_source="P1/(mu g) of the initial state, frozen"
        else
            _density_agree(()->set_top_column_mass!(vertical,_tile_matrix(opt.top_column_mass,distributed,"top_column_mass")),
                context,"freezing the top column mass")
            top_source="the top_column_mass of the initial atmosphere, frozen"
        end
    end
    anchor,alignment=_density_anchor(b,opt,distributed,context,initial_z)
    b=DensityCorrectionBackend((n===:anchor ? anchor : n===:p_bar && anchor isa TotalPressureAnchor ? zeros(nz,nx,ny) : getfield(b,n)
        for n in fieldnames(DensityCorrectionBackend))...)
    # the initial equilibrium into the atmosphere
    _density_agree(()->_density_finish!(b,a),context,"writing the initial equilibrium")
    provenance["mode"]=_DENSITY_MODE_NAMES[mode]; provenance["gravity_m_s2"]=b.gravity; provenance["eos_model"]=opt.eos_model
    provenance["density_reference"]="prescribed"
    provenance["density_correction"]=corrected ? "delta_logrho: rho = rho_ref 10^q, q the control (atmosphere delta_logrho)" : "none"
    provenance["electron_density"]=eos_ne ? "eos: the EOS table's ne(T, P) at P(T, rho), recomputed with every reconstruction" : "prescribed"
    provenance["chi500_source"]=opt.chi500===:continuum ? (eos_ne ? "muspel_continuum_eos_ne" : "muspel_continuum_prescribed_ne") :
        (eos_ne ? "eos_table" : "eos_table_experimental")
    provenance["anchor"]=describe_anchor(b.anchor); provenance["top_column_mass"]=top_source
    merge!(provenance,_density_anchor_provenance(b.anchor,opt))
    alignment===nothing || merge!(provenance,alignment)
    b.run_state=_density_run_state(b,distributed,context)
    provenance["quadrature"]="trapezoid in z"
    provenance["mu"]=vertical.mu
    provenance["mu_convention"]="tau500 and m along the atmosphere's columns, cosine mu = $(vertical.mu) (the line of sight on "*
        "log tau500 and log m axes; vertical, mu = 1, on z): dz = -mu dtau/chi500, dm = rho |dz|/mu"
    isempty(opt.eos_table_file) || (provenance["eos_table_file"]=abspath(opt.eos_table_file))
    _log_line(context,"EQUILIBRIUM density backend $(provenance["mode"]): rho prescribed, ne $(eos_ne ? "from the EOS" : "prescribed"), "*
        "P from the EOS table, chi500 "*
        "$(provenance["chi500_source"]); $(provenance["anchor"])"*
        (alignment===nothing ? "" : " (P_ref: $(alignment["ptot_reference_source"]); columns with the reference below their "*
            "bottom: $(alignment["ptot_columns_below"]), above their top: $(alignment["ptot_columns_above"]))")*
        (isempty(opt.anchor_value_source) ? "" : " (anchor level: $(opt.anchor_value_source))")*
        (isempty(opt.reference_heights_source) ? "" : " (reference heights: $(opt.reference_heights_source))")*
        "; top column mass: $top_source")
    b
end

"""The anchor's provenance entries: type, level, where the level and the reference heights come from."""
function _density_anchor_provenance(anchor,opt)
    p=Dict{String,Any}()
    p["anchor_type"]=anchor===nothing ? "none" : anchor isa NativeLevelAnchor ? "native_level" : anchor isa TauUnityAnchor ? "tau_unity" :
        anchor isa TotalPressureAnchor ? "total_pressure" : "top"
    p["anchor_value"]=anchor isa NativeLevelAnchor ? anchor.value : NaN
    p["anchor_value_source"]=anchor isa NativeLevelAnchor ? (isempty(opt.anchor_value_source) ?
        (opt.anchor_value===nothing ? "default" : "configured") : opt.anchor_value_source) : "none"
    p["reference_heights"]=anchor isa Union{NativeLevelAnchor,TopAnchor} ? string(anchor.source) : "none"
    p["reference_heights_source"]=anchor isa Union{NativeLevelAnchor,TopAnchor} ? (isempty(opt.reference_heights_source) ?
        _reference_source_text(anchor.source) : opt.reference_heights_source*"; "*_reference_source_text(anchor.source)) : "none"
    p
end

"""The anchor kind `opt.anchor` selects (τ and m modes): the default is the native level when reference heights are given
as a map (the z_reference_m dataset), else the total-pressure alignment."""
_density_anchor_kind(opt)=opt.anchor===:default ? (opt.reference_heights isa AbstractMatrix ? :native_level : :total_pressure) : opt.anchor

"""Median of `v` (type 7, HSEMHS's `gquantiles` at p = 1/2)."""
function _density_median(v::AbstractVector{Float64})
    s=sort(v); n=length(s); h=(n-1)*0.5+1; k1=clamp(floor(Int,h),1,n); k2=min(k1+1,n)
    s[k1]+(h-k1)*(s[k2]-s[k1])
end

"""
    _total_pressure_alignment(b, distributed, context) -> (anchor, provenance)

Collective, once, from the initial state (P of `b.pressure`, ρ, the atmosphere's B): P_ref = the median over all columns
of all ranks of the bottom level's P_tot (HSEMHS's `align_reference = "initial"`), the alignment on it, then the gauge =
the mean over all columns of z(τ = 1) of the aligned heights (HSEMHS's `gauge!`), both frozen in the returned anchor. The
workspace holds the aligned, ungauged reconstruction afterwards.
"""
function _total_pressure_alignment(b,distributed,context)
    a=distributed.local_atmosphere; nz,nx,ny=size(b.chi); g=distributed.global_grid
    local anchor,bottom,heights
    _density_agree(context,"the bottom total pressure") do
        anchor=TotalPressureAnchor(nx,ny;ln_reference=0.0,gravity=b.gravity,pressure=b.pressure.P,rho=_density_rho(b),field=a.magnetic_field)
        bottom=[log(_ptot(anchor,nz,x,y)) for x in 1:nx, y in 1:ny]
    end
    all_bottoms=gather_field(DistributedField(bottom,(length(g.x),length(g.y)),distributed.tile),context;tag=338)
    lref=mpi_broadcast(isroot(context) ? _density_median(vec(all_bottoms)) : nothing,context)
    anchor.ln_reference=lref
    _density_agree(context,"the total-pressure alignment") do
        reconstruct_vertical!(b.vertical,b.mode,b.axis,b.chi,_density_rho(b),anchor)
        heights=tau_unity_heights!(zeros(nx,ny),b.vertical)
    end
    anchor.gauge=allreduce_sum(sum(heights),context)/allreduce_sum(nx*ny,context)
    below=allreduce_sum(count(==(nz+1),b.vertical.anchor_level),context); above=allreduce_sum(count(==(1),b.vertical.anchor_level),context)
    p=Dict{String,Any}("ptot_reference_pa"=>exp(lref),"ptot_reference_ln_pa"=>lref,"ptot_gauge_m"=>anchor.gauge,
        "ptot_reference_source"=>"the median bottom total pressure of the initial atmosphere ($(exp(lref)) Pa), frozen",
        "ptot_columns_below"=>below,"ptot_columns_above"=>above,"ptot_field"=>a.magnetic_field===nothing ? "none (B = 0)" : "the atmosphere's")
    anchor,p
end

"""The anchor (frozen) and the alignment's provenance (or nothing): τ and m modes per `opt.anchor`; z mode none.
Collective (the m-mode default level, P_ref and the gauge)."""
function _density_anchor(b,opt,distributed,context,initial_z)
    mode=b.mode; mode===:z_m && return nothing,nothing
    _,nx,ny=size(b.chi); kind=_density_anchor_kind(opt)
    kind===:tau_unity && return TauUnityAnchor(),nothing
    kind===:total_pressure && return _total_pressure_alignment(b,distributed,context)
    value=if kind===:native_level
        if opt.anchor_value!==nothing
            opt.anchor_value
        elseif mode===:log10tau500
            0.0
        else
            # the initial τ = 1 surface (τ does not depend on the anchor): the mean of log₁₀ m over all columns, once
            local level
            _density_agree(context,"the initial τ = 1 surface") do
                reconstruct_vertical!(b.vertical,mode,b.axis,b.chi,_density_rho(b),TopAnchor(zeros(nx,ny);source=:zero))
                level=tau_unity_log10m!(zeros(nx,ny),b.vertical)
            end
            allreduce_sum(sum(level),context)/allreduce_sum(length(level),context)
        end
    else
        nothing
    end
    source=opt.reference_heights
    source===:auto && (source=:initial)
    alignment=nothing
    level_heights(z)=kind===:native_level ? native_level_heights!(zeros(nx,ny),NativeLevelAnchor(mode,b.axis,value,zeros(nx,ny);source=:zero),z) :
        Matrix{Float64}(z[1,:,:])
    # no input heights: the initial atmosphere's heights under the total-pressure alignment (HSEMHS's), once (collective)
    source===:initial && initial_z===nothing && ((_,alignment)=_total_pressure_alignment(b,distributed,context))
    # rank-local from here: the reference heights (a map may be invalid on one rank only) and the anchor
    local anchor
    _density_agree(context,"the density backend's anchor") do
        zref,src=if source===:zero
            zeros(nx,ny),:zero
        elseif source===:initial
            if initial_z!==nothing
                level_heights(initial_z),:initial
            else
                ws=b.vertical; gauge=alignment["ptot_gauge_m"]
                for i in eachindex(ws.z); ws.z[i]-=gauge; end
                level_heights(ws.z),:alignment
            end
        else
            _tile_matrix(source,distributed,"reference_heights"),:dataset
        end
        anchor=if kind===:top
            TopAnchor(zref;source=src)
        else
            try
                NativeLevelAnchor(mode,b.axis,value,zref;source=src)
            catch e
                e isa ArgumentError || rethrow()
                throw(ArgumentError("density backend anchor: $(e.msg); set anchor_value inside the axis, or another anchor"))
            end
        end
    end
    anchor,alignment
end

"""P and χ₅₀₀ (with their partials) of temperature `T` at the prescribed ρ and nₑ, and the local failure counts in
`b.counts`. Column-local, no collective, no allocation."""
function _density_state!(b::DensityCorrectionBackend,T,q=nothing)
    if !isempty(b.correction)                    # ρ = ρ_ref 10^q, anew from the immutable reference
        q===nothing && throw(ArgumentError("the density backend has a correction but no delta_logrho was given"))
        size(q)==size(b.correction) || throw(DimensionMismatch("delta_logrho $(size(q)), tile $(size(b.correction))"))
        r=b.rho_reference; c=b.correction
        @inbounds for i in eachindex(c,r,q); c[i]=r[i]*exp10(q[i]); end
    end
    pressure_from_density!(b.pressure,T,_density_rho(b);tab=b.table)
    eos_ne=!isempty(b.electron)
    eos_ne && electron_density_from_table!(b.electron,b.table,T,b.pressure.P)
    if b.continuum===nothing
        chi500_table!(b.chi,b.chi500,b.table,T,b.pressure.P)
    else
        chi500_continuum!(b.chi,b.chi500,b.continuum,T,b.pressure.P,_density_ne(b))
    end
    out=0; failed=0; range=0; hydrogen=0
    ps=b.pressure.status; cs=b.chi500.status
    @inbounds for i in eachindex(ps,cs)
        p=ps[i]
        if p==THERMO_OUT_OF_TABLE || (eos_ne && p==THERMO_OK && b.electron.status[i]!=THERMO_OK)
            out+=1                               # no P, or no nₑ of the EOS at it
        elseif p==THERMO_NOT_CONVERGED
            failed+=1
        else                                     # χ₅₀₀ failures where P (and nₑ) exist (a failed P fails χ₅₀₀ too)
            c=cs[i]; range+=c==CHI500_OUT_OF_RANGE; hydrogen+=c==CHI500_HYDROGEN_FAILED
        end
    end
    b.counts[1]=out; b.counts[2]=failed; b.counts[3]=range; b.counts[4]=hydrogen
    nothing
end

"""The ρ of the last reconstruction: the corrected ρ_ref 10^q, or the prescribed reference."""
_density_rho(b::DensityCorrectionBackend)=isempty(b.correction) ? b.rho_reference : b.correction
"""The coordinates' ρ̄ scratch, or nothing when ρ is fixed."""
_density_rho_bar(b::DensityCorrectionBackend)=isempty(b.rho_bar) ? nothing : b.rho_bar

"""The nₑ of the last reconstruction: the EOS's or the prescribed reference."""
_density_ne(b::DensityCorrectionBackend)=isempty(b.electron) ? b.ne_reference : b.electron.ne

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

"""The total-pressure anchor reads the atmosphere's present field (the same object type as at preparation)."""
_bind_density_field!(anchor,a)=nothing
function _bind_density_field!(anchor::TotalPressureAnchor{F},a) where F
    B=a.magnetic_field
    B isa F || throw(ArgumentError("the atmosphere's magnetic field is $(B===nothing ? "absent" : "present") but was "*
        "$(F===Nothing ? "absent" : "present") when the density backend was prepared"))
    anchor.field=B
    nothing
end

"""Coordinates and the atmosphere's fields from a valid state; stamps T. m₁ is never changed here (frozen)."""
function _density_finish!(b::DensityCorrectionBackend,a)
    _bind_density_field!(b.anchor,a)
    reconstruct_vertical!(b.vertical,b.mode,b.axis,b.chi,_density_rho(b),b.anchor)
    T=a.temperature
    copyto!(_density_field!(a,:rho,T),_density_rho(b)); copyto!(_density_field!(a,:ne,T),_density_ne(b))
    copyto!(_density_field!(a,:pgas,T),b.pressure.P); copyto!(_density_field!(a,:chi500,T),b.chi)
    copyto!(_density_field!(a,:z,T),b.vertical.z); logtau500!(_density_field!(a,:logtau500,T),b.vertical)
    copyto!(b.temperature_stamp,T); isempty(b.correction_stamp) || copyto!(b.correction_stamp,a.delta_logrho); b.stamped=true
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
    _density_state!(b,a.temperature,a.delta_logrho)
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
"""Throws unless the atmosphere's temperature (and density correction) are bitwise those of the last valid
reconstruction. No allocation."""
function _check_density_stamp(b::DensityCorrectionBackend,a)
    b.stamped || _no_state()
    T=a.temperature; S=b.temperature_stamp
    size(T)==size(S) || throw(DimensionMismatch("temperature $(size(T)), stamp $(size(S))"))
    @inbounds for i in eachindex(T,S)
        T[i]===S[i] || _stale_stamp(i)
    end
    if !isempty(b.correction_stamp)
        q=a.delta_logrho; Q=b.correction_stamp
        @inbounds for i in eachindex(q,Q)
            q[i]===Q[i] || _stale_stamp(i)
        end
    end
    nothing
end

supports_equilibrium_adjoint(::DensityCorrectionBackend)=true
supports_equilibrium_tangent(::DensityCorrectionBackend)=true

"""
    equilibrium_jvp!(d, backend::DensityCorrectionBackend, distributed, context) -> d

From `d.temperature` (δT), with a density correction `d.delta_logrho` (δq), and with the total-pressure anchor
`d.magnetic_field` (δB): d.rho = ρ ln 10 δq (0 without a correction), d.pgas = P_T δT + P_ρ δρ, d.ne = ne_T δT + ne_P δP
(the EOS's nₑ; 0 when prescribed), d.chi500 = χ_T δT + χ_P δP + χ_ne δnₑ (partials at fixed P; P enters once, through δP), d.z = the coordinates' tangent of δχ (τ mode; m
mode only with TauUnityAnchor, otherwise exactly 0; z mode 0) plus the total-pressure anchor's shift tangent from δP and δB
(a uniform translation of each column). Column-local, no allocation; throws if the temperature is not that of the last
valid reconstruction.
"""
function equilibrium_jvp!(d,b::DensityCorrectionBackend,distributed,context)
    _check_density_stamp(b,distributed.local_atmosphere)
    dT=d.temperature
    corrected=!isempty(b.correction); external=!isempty(b.rho_ref_tangent)
    if !corrected && !external
        fill!(d.rho,0); pressure_jvp!(d.pgas,b.pressure,dT); drho=nothing
    else                                         # δρ = 10^q δρ_ref + ρ ln 10 δq, δP = P_T δT + P_ρ δρ
        drho=d.rho; r=b.rho_reference
        @inbounds for i in eachindex(drho)
            v=0.0
            external && (v+=(corrected ? b.correction[i]/r[i] : 1.0)*b.rho_ref_tangent[i])
            corrected && (v+=b.correction[i]*log(10.0)*d.delta_logrho[i])
            drho[i]=v
        end
        pressure_jvp!(d.pgas,b.pressure,dT,drho)
    end
    chiT=b.chi500.chi_T; chiP=b.chi500.chi_P; dchi=d.chi500; dP=d.pgas; dne=d.ne
    if isempty(b.electron)
        fill!(dne,0)
        @inbounds for i in eachindex(dchi,dT,dP)
            dchi[i]=chiT[i]*dT[i]+chiP[i]*dP[i]
        end
    else                                         # δnₑ = ne_T δT + ne_P δP, δχ += chi_ne δnₑ
        neT=b.electron.ne_T; neP=b.electron.ne_P; chine=b.chi500.chi_ne
        @inbounds for i in eachindex(dchi,dT,dP,dne)
            n=neT[i]*dT[i]+neP[i]*dP[i]; dne[i]=n
            dchi[i]=chiT[i]*dT[i]+chiP[i]*dP[i]+chine[i]*n
        end
    end
    reconstruct_vertical_jvp!(d.z,nothing,nothing,b.vertical,b.mode,b.axis,b.chi,_density_rho(b),dchi,drho,b.anchor;
        _anchor_tangent_inputs(b.anchor,d)...)
    d
end
_anchor_tangent_inputs(anchor,d)=(;)
_anchor_tangent_inputs(anchor::TotalPressureAnchor{Nothing},d)=(dpressure=d.pgas,)
_anchor_tangent_inputs(anchor::TotalPressureAnchor,d)=(dpressure=d.pgas,dfield=d.magnetic_field)

"""
    equilibrium_vjp!(bar, backend::DensityCorrectionBackend, distributed, context) -> :exact

χ̄ = bar.chi500 + (coordinates' transpose of bar.z); with the EOS's nₑ n̄ₑ = bar.ne + χ_ne χ̄ (a prescribed nₑ drops
bar.ne); P̄ = bar.pgas + χ_P χ̄ + ne_P n̄ₑ (+ the total-pressure anchor's P̄ from bar.z); bar.temperature += χ_T χ̄ +
ne_T n̄ₑ + P_T P̄, and with the total-pressure anchor and a field bar.magnetic_field += its B̄; with a density correction
bar.delta_logrho += ρ ln 10 (bar.rho + P_ρ P̄ + the coordinates' ρ̄), else bar.rho is dropped (ρ fixed); bar itself is not
changed but for its temperature, magnetic field and density correction. Column-local, no allocation; throws if the temperature is not that of the last valid reconstruction.
"""
function equilibrium_vjp!(bar,b::DensityCorrectionBackend,distributed,context)
    _check_density_stamp(b,distributed.local_atmosphere)
    cb=copyto!(b.chi_bar,bar.chi500); rb=_density_rho_bar(b); rb===nothing || fill!(rb,0.0)
    if b.anchor isa TotalPressureAnchor
        fill!(b.p_bar,0.0)
        reconstruct_vertical_vjp!(cb,rb,b.vertical,b.mode,b.axis,b.chi,_density_rho(b),bar.z,nothing,nothing,b.anchor;
            pressure_bar=b.p_bar,field_bar=b.anchor.field===nothing ? nothing : bar.magnetic_field)
        _density_temperature_bar!(bar.temperature,cb,bar.pgas,bar.ne,b.p_bar,b)
        rb===nothing || _density_rho_bar!(bar,cb,b.p_bar,b)
    else
        reconstruct_vertical_vjp!(cb,rb,b.vertical,b.mode,b.axis,b.chi,_density_rho(b),bar.z,nothing,nothing,b.anchor)
        _density_temperature_bar!(bar.temperature,cb,bar.pgas,bar.ne,nothing,b)
        rb===nothing || _density_rho_bar!(bar,cb,nothing,b)
    end
    :exact
end
"""ρ̄ = bar.rho + P_ρ P̄ + the coordinates' ρ̄ (P̄ = bar.pgas + χ_P χ̄ + ne_P n̄ₑ + the anchor's P̄, the temperature's), then
q̄ += ρ ln 10 ρ̄ (a correction) and, with an external reference, ρ̄_ref = 10^q ρ̄ into `rho_ref_bar` (overwritten). No
allocation."""
function _density_rho_bar!(bar,cb,Ab,b)
    corrected=!isempty(b.correction); external=!isempty(b.rho_ref_bar)
    rb=b.rho_bar; Prho=b.pressure.P_rho; chiP=b.chi500.chi_P; r=b.rho_reference
    eos_ne=!isempty(b.electron); neP=b.electron.ne_P; chine=b.chi500.chi_ne; Pb=bar.pgas; Nb=bar.ne; Rb=bar.rho
    @inbounds for i in eachindex(rb)
        cc=cb[i]; p=Pb[i]+chiP[i]*cc+(Ab===nothing ? 0.0 : Ab[i])
        eos_ne && (p+=neP[i]*(Nb[i]+chine[i]*cc))
        total=Rb[i]+Prho[i]*p+rb[i]
        corrected && (bar.delta_logrho[i]+=b.correction[i]*log(10.0)*total)
        external && (b.rho_ref_bar[i]=(corrected ? b.correction[i]/r[i] : 1.0)*total)
    end
    nothing
end

"""The reference density of an external-reference backend, replaced before a reconstruction (copied; no allocation)."""
function set_density_reference!(b::DensityCorrectionBackend,rho)
    isempty(b.rho_ref_bar) && throw(ArgumentError("the density backend's reference is its own (no external_reference)"))
    copyto!(b.rho_reference,rho); b
end
function _density_temperature_bar!(Tb,cb,Pb,Nb,Ab,b)
    chiT=b.chi500.chi_T; chiP=b.chi500.chi_P; PT=b.pressure.P_T
    if isempty(b.electron)
        @inbounds for i in eachindex(Tb,cb,Pb)
            c=cb[i]; Tb[i]+=chiT[i]*c+PT[i]*(Pb[i]+chiP[i]*c+(Ab===nothing ? 0.0 : Ab[i]))
        end
    else
        neT=b.electron.ne_T; neP=b.electron.ne_P; chine=b.chi500.chi_ne
        @inbounds for i in eachindex(Tb,cb,Pb,Nb)
            c=cb[i]; n=Nb[i]+chine[i]*c
            Tb[i]+=chiT[i]*c+neT[i]*n+PT[i]*(Pb[i]+chiP[i]*c+neP[i]*n+(Ab===nothing ? 0.0 : Ab[i]))
        end
    end
    nothing
end

"""The synthesis's hydrogen: the NLTE table's state with eos_model = "nlte" (the one χ₅₀₀ used), else `nothing`
(the synthesis EOS's Wittmann-Kurucz state, the same library χ₅₀₀ used)."""
synthesis_hydrogen(b::DensityCorrectionBackend)=b.options.eos_model=="nlte" ? b.hydrogen : nothing

# ---------------------------------------------------------------------------------------------------------------------
# frozen boundary values in solver checkpoints
# ---------------------------------------------------------------------------------------------------------------------

"""
    equilibrium_run_state(backend) -> NamedTuple or nothing

What a solver checkpoint keeps of an equilibrium backend so that a restart continues with the same frozen boundary values
rather than recomputing them from the restarted atmosphere: `nothing` for every backend but the density backend, whose
state (on rank 0, which writes checkpoints) holds the anchor (type, native level, the global reference-height map, or
ln P_ref and the gauge) and the global m₁ map. `restore_equilibrium_run_state!` sets them back.
"""
equilibrium_run_state(backend)=nothing
equilibrium_run_state(b::DensityCorrectionBackend)=b.run_state

_anchor_type_name(anchor)=anchor===nothing ? "none" : anchor isa NativeLevelAnchor ? "native_level" : anchor isa TauUnityAnchor ?
    "tau_unity" : anchor isa TotalPressureAnchor ? "total_pressure" : "top"

"""The backend's frozen boundary values with the per-column maps gathered to rank 0 (collective; `nothing` on other ranks)."""
function _density_run_state(b::DensityCorrectionBackend,distributed,context)
    g=distributed.global_grid; shape=(length(g.x),length(g.y))
    gathered(m,tag)=gather_field(DistributedField(m,shape,distributed.tile),context;tag)
    zref=b.anchor isa Union{NativeLevelAnchor,TopAnchor} ? gathered(b.anchor.z_reference,339) : nothing
    m1=b.mode===:log10m ? nothing : gathered(b.vertical.m_top,340)
    isroot(context) || return nothing
    (kind=:density_backend,version=1,mode=b.mode,anchor=_anchor_type_name(b.anchor),
        anchor_value=b.anchor isa NativeLevelAnchor ? b.anchor.value : NaN,
        ln_ptot_reference=b.anchor isa TotalPressureAnchor ? b.anchor.ln_reference : NaN,
        ptot_gauge_m=b.anchor isa TotalPressureAnchor ? b.anchor.gauge : NaN,
        z_reference=zref,z_reference_source=b.anchor isa Union{NativeLevelAnchor,TopAnchor} ? String(b.anchor.source) : "",
        top_column_mass=m1)
end

"""
    restore_equilibrium_run_state!(backend, state, distributed, context) -> Bool

Sets the frozen boundary values of a restarted run back from its checkpoint's `state` (`equilibrium_run_state`); every
rank takes its tile of the global maps. Returns whether anything was restored. A density backend refuses a checkpoint
without its state or with another mode or anchor; other backends refuse a checkpoint that has one.
"""
function restore_equilibrium_run_state!(backend,state,distributed,context)
    state===nothing && return false
    throw(ArgumentError("the checkpoint was written by a run with the prescribed-density backend ([density]); this run has none"))
end
function restore_equilibrium_run_state!(b::DensityCorrectionBackend,state,distributed,context)
    state===nothing && throw(ArgumentError("the checkpoint has no frozen boundary values of the density backend (P_ref, the "*
        "gauge, m1, the reference heights): it was written without [density] or before they were kept; start a fresh run"))
    hasproperty(state,:kind) && state.kind===:density_backend && state.version==1 || throw(ArgumentError(
        "the checkpoint's equilibrium state is not a density-backend state of version 1"))
    state.mode===b.mode || throw(ArgumentError("the checkpoint's density backend is on $(state.mode), this run's on $(b.mode)"))
    name=_anchor_type_name(b.anchor)
    state.anchor==name || throw(ArgumentError("the checkpoint's density backend has the $(state.anchor) anchor, this run the $name anchor"))
    before=(ln=b.anchor isa TotalPressureAnchor ? b.anchor.ln_reference : NaN,gauge=b.anchor isa TotalPressureAnchor ? b.anchor.gauge : NaN,
        m1=copy(b.vertical.m_top))
    if b.anchor isa TotalPressureAnchor
        b.anchor.ln_reference=state.ln_ptot_reference; b.anchor.gauge=state.ptot_gauge_m
    else
        # the reference heights keep the source they had in the checkpointed run (:checkpoint when it was not recorded)
        source=hasproperty(state,:z_reference_source) && !isempty(state.z_reference_source) ? Symbol(state.z_reference_source) : :checkpoint
        zref=b.anchor isa Union{NativeLevelAnchor,TopAnchor} ? _tile_matrix(state.z_reference,distributed,"the checkpoint's reference heights") : nothing
        b.anchor isa NativeLevelAnchor && (b.anchor=NativeLevelAnchor(b.mode,b.axis,state.anchor_value,zref;source))
        b.anchor isa TopAnchor && (b.anchor=TopAnchor(zref;source))
    end
    b.mode===:log10m || copyto!(b.vertical.m_top,_tile_matrix(state.top_column_mass,distributed,"the checkpoint's top column mass"))
    b.stamped=false
    b.run_state=isroot(context) ? state : nothing
    _restored_provenance!(b)
    dm1=b.mode===:log10m ? 0.0 : maximum(abs.(b.vertical.m_top./before.m1.-1))
    _log_line(context,"EQUILIBRIUM density backend: frozen boundary values restored from the checkpoint, not recomputed"*
        (b.anchor isa TotalPressureAnchor ? ": P_ref $(exp(state.ln_ptot_reference)) Pa (the initial atmosphere's: $(exp(before.ln)) Pa), "*
            "gauge $(state.ptot_gauge_m) m (initial: $(before.gauge) m)" : ": anchor $(state.anchor)")*
        (b.mode===:log10m ? "" : "; m1 (largest relative change from the initial atmosphere's on rank 0: $(dm1))"))
    true
end

"""The provenance of the frozen boundary values after a restore: the checkpoint's values (anchor, P_ref, gauge, level,
reference heights, m₁), marked as restored; the preparation's counts of columns beyond the alignment are dropped."""
function _restored_provenance!(b::DensityCorrectionBackend)
    p=b.provenance; a=b.anchor
    merge!(p,_density_anchor_provenance(a,b.options))
    p["anchor"]=describe_anchor(a)
    p["boundary_values_source"]="restored from the checkpoint (not recomputed from this run's initial atmosphere)"
    if a isa TotalPressureAnchor
        p["ptot_reference_pa"]=exp(a.ln_reference); p["ptot_reference_ln_pa"]=a.ln_reference; p["ptot_gauge_m"]=a.gauge
        p["ptot_reference_source"]="the checkpoint's frozen value ($(exp(a.ln_reference)) Pa)"
        delete!(p,"ptot_columns_below"); delete!(p,"ptot_columns_above")
    end
    a isa NativeLevelAnchor && (p["anchor_value_source"]="the checkpoint")
    a isa Union{NativeLevelAnchor,TopAnchor} && (p["reference_heights_source"]="the checkpoint's frozen map (in the checkpointed run: "*
        "$(_reference_source_text(a.source)))")
    b.mode===:log10m || (p["top_column_mass"]="the checkpoint's frozen m1")
    p
end

"""Persistent bytes of the backend's per-point arrays on this rank (workspaces, references, stamp, scratch)."""
function density_backend_bytes(b::DensityCorrectionBackend)
    arrays=(b.rho_reference,b.ne_reference,b.correction,b.correction_stamp,b.rho_bar,b.rho_ref_tangent,b.rho_ref_bar,b.electron.ne,b.electron.ne_T,b.electron.ne_P,b.electron.status,b.chi,b.temperature_stamp,
        b.chi_bar,b.pressure.P,b.pressure.P_T,b.pressure.P_rho,
        b.pressure.status,b.chi500.chi_T,b.chi500.chi_P,b.chi500.chi_ne,b.chi500.status,b.vertical.z,b.vertical.tau,b.vertical.m,
        b.vertical.m_top,b.vertical.top_length,b.vertical.anchor_level,b.vertical.scratch,b.p_bar)
    sum(sizeof,arrays)+(b.anchor isa Union{NativeLevelAnchor,TopAnchor} ? sizeof(b.anchor.z_reference) : 0)+
        (b.anchor isa TotalPressureAnchor ? sizeof(b.anchor.column) : 0)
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
        "reference heights z_reference_m";shape=(nx,ny)) : d.reference_heights===:zero ? :zero : :initial
    top=d.top_column_mass_dataset!==nothing ? read_density_column_map(d.map_file,d.top_column_mass_dataset,d.storage_order,d.time_index,
        "top column mass";shape=(nx,ny),positive=true) : :initial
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
function prepare_density_equilibrium(eq::EquilibriumConfig,distributed::DistributedAtmosphere,context::ParallelContext;synthesis_eos=nothing,
        view::ViewGeometry=distributed.global_grid.view)
    # an HSE or MHS reference density: the composite backend (ReferenceDensity.jl), HSEMHS with the run's view
    eq.density.reference in (:hse,:mhs) && return prepare_reference_density_equilibrium(eq,distributed,context;synthesis_eos,view)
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
        for (dataset,label) in ((a.rho_dataset,"mass density"),(a.ne_dataset,"electron density"),(a.delta_logrho_dataset,"delta_logrho"))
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
            "chi500_source","quadrature","mu","mu_convention","top_column_mass","density_reference","electron_density","eos_model","gravity_m_s2",
            "ptot_reference_pa","ptot_gauge_m","ptot_reference_source","ptot_columns_below","ptot_columns_above",
            "boundary_values_source","logtau500_correction","hsemhs_mode")
        haskey(p,key) && (out["density_"*key]=p[key])
    end
    out
end
