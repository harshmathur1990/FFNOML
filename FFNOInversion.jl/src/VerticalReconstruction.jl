# ---------------------------------------------------------------------------------------------------------------------
# Vertical reconstruction: the coordinates z, τ₅₀₀ and m of every column from χ₅₀₀ and ρ on the grid's native axis, with
# exact tangents and adjoints, and the anchors that fix the free height constant of the τ and m modes.
#
# Quantities and μ. A column is one of the grid's columns (index 1 at the top). z [m] is always VERTICAL height, positive
# upward. τ₅₀₀ and m [kg m⁻²] are always LINE-OF-SIGHT quantities: integrals along the column's line of sight, whose
# direction makes the angle arccos μ with the vertical (μ = the grid's `view.mu`). A line-of-sight path element is
# ds = |dz|/μ, so dτ = χ |dz|/μ and dm = ρ |dz|/μ; μ is applied exactly once, in that conversion:
#   - slanted columns (the main view's rays, `geometry = :inclined`, columns = "main": x = ξ + t z): the column IS the
#     ray, sampled at the native levels; τ and m run along it and dz = μ ds;
#   - plane-parallel columns with μ < 1 (`geometry = :plane_parallel`): the column is stored vertical but stands for the
#     line of sight through a horizontally homogeneous layer, with the same path |dz|/μ (no horizontal displacement), so
#     the per-column result is the same as for the slanted column with the same values; and
#   - vertical columns, μ = 1 (the default view; z grids, which HSEMHS also solves on vertical columns): the line of
#     sight is the vertical, τ and m are the vertical optical depth and column mass.
# Pass μ = 1 for vertical τ and m on any column. The reconstruction works on each column alone, along the column; the
# horizontal positions of its levels (t ≠ 0) never enter.
#
# Quadrature (`TrapezoidReconstruction`): the trapezoid in z, RH's `convertScales` and `given_geometry!`. With s the
# linear native coordinate (s = τ or m, s = 10^axis) and w its weight per length (w = χ₅₀₀ on τ, ρ on m):
#   height      ẑ₁ = 0,  ẑₖ = ẑₖ₋₁ − 2μ (sₖ − sₖ₋₁)/(wₖ + wₖ₋₁)                       (`cumulative_height!`)
#   trapezoid   q₁ given, qₖ = qₖ₋₁ + (wₖ + wₖ₋₁)/2 · (zₖ₋₁ − zₖ)/μ                     (`cumulative_trapezoid!`)
#   mode    z                         τ                                 m
#   τ       anchor(H(τ, χ))           the axis (bitwise)                Tr(ρ, z, m₁ frozen)
#   m       anchor(H(m, ρ))           Tr(χ, z, τ₁ = χ₁ m₁/ρ₁)           the axis (bitwise)
#   z       the axis or the column    Tr(χ, z, τ₁ = χ₁ L/μ)             Tr(ρ, z, m₁ frozen)
#           heights (immutable)
# The trapezoid uses only differences of z, so it is the same before and after the anchor's per-column shift.
#
# Top boundary. m₁ (τ and z modes) is a per-column constant frozen at preparation (`set_top_column_mass!`, or
# `hydrostatic_top_column_mass!`: m₁ = P₁/(μ g) from the initial state, once); it is never recomputed from a trial state,
# so ∂m₁/∂(χ, ρ) = 0. z mode, τ₁: the material above the top level is taken to have the top level's opacity χ₁ over a
# fixed vertical length L (default half the top cell, L = (z₁ − z₂)/2, per column, from the immutable z grid):
# τ₁ = χ₁ L/μ > 0, linear in χ₁ (δτ₁ = δχ₁ L/μ), never reset. This is `given_geometry!`'s z-mode value without its
# reset to 0 when it exceeds 1 (that reset is not differentiable).
#
# Anchors (τ and m modes; z mode has none, its z is the grid). Each is a per-column shift z = ẑ + c:
#   NativeLevelAnchor   the height of a fixed native level v (log₁₀ τ or log₁₀ m) is held at the column's reference height
#                       z_ref(x, y): z = (ẑ − ẑ_v) + z_ref, ẑ_v interpolated linearly in s = 10^axis between the two
#                       levels that bracket v, with weights fixed by the axis (exactly level j when v is axis[j]).
#                       The default: τ mode v = 0 (log τ = 0, which with z_ref = 0 is `given_geometry!`'s convention); m
#                       mode v given or taken once from the initial τ = 1 surface (`tau_unity_log10m!`), then frozen. In m
#                       mode ẑ depends on ρ alone, so with a prescribed ρ, ∂z/∂χ = ∂z/∂T = 0 exactly.
#   TauUnityAnchor      z(τ = 1) = 0 in every column, τ = 1 located by linear interpolation in τ between the levels that
#                       bracket it (constant extrapolation outside), as `given_geometry!`. In m mode τ depends on χ, so z
#                       does too, and the derivative has a KINK where τ = 1 crosses a level (the bracket changes): the
#                       tangent and adjoint are those of the current bracket (one-sided at a crossing). In τ mode it
#                       equals NativeLevelAnchor(log τ = 0, z_ref = 0).
#   TopAnchor           z₁ = z_ref(x, y): the top level at the reference height.
#   TotalPressureAnchor HSEMHS's `align_ptot!` with a fixed reference: every column is shifted so that the total pressure
#                       P_tot = P + B²/(2μ₀) equals P_ref at z = 0, then all columns by one frozen gauge g₀:
#                       z = ẑ − z_r − g₀. P_ref and g₀ are fixed once (the caller: P_ref the median bottom P_tot of the
#                       initial state, g₀ the mean initial z(τ = 1) after the alignment, as HSEMHS gauges) and never
#                       recomputed from a trial state. z_r is found as HSEMHS finds it, scanning UP from the bottom
#                       level n while P_tot(k − 1) ≥ P_ref, on ln P_tot:
#                         - the bottom already below P_ref (P_tot(n) < P_ref; the reference lies below the column):
#                           hydrostatic extrapolation with the bottom's gas scale height, z_r = z_n − (ln P_ref − ln
#                           P_tot,n) P_n/(g ρ_n)                                                        (level code n+1)
#                         - every level at or above P_ref (the reference lies above the column top): z_r = z₁ (code 1)
#                         - otherwise the crossing between k − 1 and k, linear in ln P_tot (code k, 2 ≤ k ≤ n). With
#                           several crossings this is the deepest one: the first met going up from the bottom.
#                       The alignment height is the vertical height of the point where the column (on slanted columns
#                       the ray, as HSEMHS's inclined τ and m columns) reaches P_ref, and g is vertical gravity, as in
#                       HSEMHS. The shift depends on P (hence on T through P(T, ρ)), on B, and on ρ_n (code n+1 only);
#                       it never changes ρ. Within one bracket the shift is smooth; it kinks where the crossing changes
#                       levels (as `TauUnityAnchor`), and the derivatives are those of the current bracket.
# z_ref is the per-column reference height of the anchored level (initial corrugation); where it comes from is recorded
# in the anchor (`source`: :dataset, :initial, :alignment or :zero) and reported by `describe_anchor`, so a flattened
# corrugation is never silent.
#
# Exact derivatives: the tangents of the height and trapezoid recurrences are prefix recurrences; their transposes are
# suffix sums (G_k = Σ_{j ≥ k} ẑ̄_j). Nothing is differentiated numerically.
# ---------------------------------------------------------------------------------------------------------------------

"""Discretization of the vertical reconstruction. Subtypes select the recurrences of `reconstruct_vertical!`; a later
operator (reference heights plus a reconstruction difference) adds a subtype without changing the entry points."""
abstract type AbstractVerticalReconstruction end
"""The trapezoid in z (RH's `convertScales`, `given_geometry!`); the file header gives the formulas."""
struct TrapezoidReconstruction <: AbstractVerticalReconstruction end

# --- primitives on one column (vectors, top first) -------------------------------------------------------------------

"""
    cumulative_height!(z, s, w, μ, z1=0.0) -> z

zₖ = zₖ₋₁ − 2μ (sₖ − sₖ₋₁)/(wₖ + wₖ₋₁) from z₁ = `z1`: the height [m] of a column on the line-of-sight coordinate `s`
(τ or m, increasing) with weight per length `w` (χ₅₀₀ or ρ). Trapezoid in z.
"""
function cumulative_height!(z::AbstractVector,s::AbstractVector,w::AbstractVector,mu::Real,z1::Real=0.0)
    n=length(z); z[1]=z1
    @inbounds for k in 2:n; z[k]=z[k-1]-2mu*(s[k]-s[k-1])/(w[k-1]+w[k]); end
    z
end

"""
    cumulative_height_jvp!(dz, s, w, dw, μ) -> dz

Tangent of `cumulative_height!` in `w` (s, μ and z₁ fixed): δz₁ = 0, δzₖ = δzₖ₋₁ + 2μ Δsₖ (δwₖ + δwₖ₋₁)/(wₖ + wₖ₋₁)².
`dw = nothing`: δw = 0. Overwrites `dz`.
"""
function cumulative_height_jvp!(dz::AbstractVector,s::AbstractVector,w::AbstractVector,dw,mu::Real)
    n=length(dz); dz[1]=0.0
    if dw===nothing
        @inbounds for k in 2:n; dz[k]=0.0; end
    else
        @inbounds for k in 2:n
            S=w[k-1]+w[k]; dz[k]=dz[k-1]+2mu*(s[k]-s[k-1])*(dw[k-1]+dw[k])/(S*S)
        end
    end
    dz
end

"""
    cumulative_height_vjp!(w_bar, s, w, z_bar, μ) -> Σ z̄

Transpose of `cumulative_height_jvp!`: with the suffix sums Gₖ = Σ_{j ≥ k} z̄ⱼ, cₖ = 2μ Δsₖ Gₖ/(wₖ + wₖ₋₁)² is added to
w̄ₖ and w̄ₖ₋₁ (accumulated). Returns G₁ = Σ z̄, the cotangent of z₁.
"""
function cumulative_height_vjp!(w_bar::AbstractVector,s::AbstractVector,w::AbstractVector,z_bar::AbstractVector,mu::Real)
    G=0.0
    @inbounds for k in length(z_bar):-1:2
        G+=z_bar[k]; S=w[k-1]+w[k]; c=2mu*(s[k]-s[k-1])*G/(S*S)
        w_bar[k]+=c; w_bar[k-1]+=c
    end
    G+z_bar[1]
end

"""
    cumulative_trapezoid!(q, w, z, μ, q1) -> q

qₖ = qₖ₋₁ + (wₖ + wₖ₋₁)/2 · (zₖ₋₁ − zₖ)/μ from q₁ = `q1`: the line-of-sight integral of `w` (χ₅₀₀ → τ, ρ → m) down a
column of heights `z` (decreasing). Trapezoid in z.
"""
function cumulative_trapezoid!(q::AbstractVector,w::AbstractVector,z::AbstractVector,mu::Real,q1::Real)
    n=length(q); q[1]=q1
    @inbounds for k in 2:n; q[k]=q[k-1]+(w[k-1]+w[k])/2*(z[k-1]-z[k])/mu; end
    q
end

"""
    cumulative_trapezoid_jvp!(dq, w, z, dw, dz, μ, dq1) -> dq

Tangent of `cumulative_trapezoid!`: δq₁ = `dq1`, δqₖ = δqₖ₋₁ + [(δwₖ + δwₖ₋₁)(zₖ₋₁ − zₖ) + (wₖ + wₖ₋₁)(δzₖ₋₁ − δzₖ)]/(2μ).
`dw` or `dz` = `nothing`: zero. Overwrites `dq`.
"""
function cumulative_trapezoid_jvp!(dq::AbstractVector,w::AbstractVector,z::AbstractVector,dw,dz,mu::Real,dq1::Real)
    n=length(dq); dq[1]=dq1
    @inbounds for k in 2:n
        t=0.0
        dw===nothing || (t+=(dw[k-1]+dw[k])*(z[k-1]-z[k]))
        dz===nothing || (t+=(w[k-1]+w[k])*(dz[k-1]-dz[k]))
        dq[k]=dq[k-1]+t/(2mu)
    end
    dq
end

"""
    cumulative_trapezoid_vjp!(w_bar, z_bar, w, z, q_bar, μ) -> q̄₁

Transpose of `cumulative_trapezoid_jvp!`: with Qₖ = Σ_{j ≥ k} q̄ⱼ and aₖ = Qₖ/(2μ), w̄ₖ and w̄ₖ₋₁ get aₖ (zₖ₋₁ − zₖ), z̄ₖ₋₁
gets +aₖ (wₖ + wₖ₋₁) and z̄ₖ −aₖ (wₖ + wₖ₋₁) (accumulated; `nothing` skips that cotangent). Returns Q₁ = Σ q̄, the
cotangent of q₁.
"""
function cumulative_trapezoid_vjp!(w_bar,z_bar,w::AbstractVector,z::AbstractVector,q_bar::AbstractVector,mu::Real)
    Q=0.0
    @inbounds for k in length(q_bar):-1:2
        Q+=q_bar[k]; a=Q/(2mu)
        if w_bar!==nothing
            c=a*(z[k-1]-z[k]); w_bar[k]+=c; w_bar[k-1]+=c
        end
        if z_bar!==nothing
            c=a*(w[k-1]+w[k]); z_bar[k-1]+=c; z_bar[k]-=c
        end
    end
    Q+q_bar[1]
end

# --- anchors ---------------------------------------------------------------------------------------------------------

"""The anchors of the τ and m modes (file header): each fixes the free constant of a column's height, z = ẑ + c."""
abstract type VerticalAnchor end

"""
    NativeLevelAnchor(kind, axis, value, z_reference; source=:dataset)

Holds the height of the native level `value` (log₁₀ τ₅₀₀ on a `:log10tau500` axis, log₁₀ m on `:log10m`) at
`z_reference[x, y]` [m] in every column of the tile: z = (ẑ − ẑ_v) + z_ref, ẑ_v = f_lo ẑ[j_lo] + f_hi ẑ[j_hi], interpolated
linearly in s = 10^axis between the bracketing levels (j_lo = j_hi = j, f_hi = 1 when `value == axis[j]`). The weights
depend only on the axis. `source` records where `z_reference` came from (:dataset, :initial or :zero, `describe_anchor`).
"""
struct NativeLevelAnchor <: VerticalAnchor
    kind::Symbol
    value::Float64
    j_lo::Int
    j_hi::Int
    f_lo::Float64
    f_hi::Float64
    z_reference::Matrix{Float64}
    source::Symbol
end
function NativeLevelAnchor(kind::Symbol,axis::AbstractVector{<:Real},value::Real,z_reference::AbstractMatrix{<:Real};source::Symbol=:dataset)
    kind in (:log10tau500,:log10m) || throw(ArgumentError("a native-level anchor needs a log10tau500 or log10m axis, got :$kind"))
    source in _REFERENCE_SOURCES || throw(ArgumentError("reference-height source must be one of $(_REFERENCE_SOURCES), got :$source"))
    v=Float64(value); n=length(axis)
    (isfinite(v) && axis[1]<=v<=axis[n]) || throw(ArgumentError(
        "anchor level $v [$(vertical_unit(kind))] lies outside the axis [$(axis[1]), $(axis[n])]"))
    all(isfinite,z_reference) || throw(ArgumentError("reference heights must be finite"))
    j=searchsortedfirst(axis,v)
    if axis[j]==v
        jl=j; jh=j; fl=0.0; fh=1.0
    else
        slo=exp10(Float64(axis[j-1])); shi=exp10(Float64(axis[j])); fh=(exp10(v)-slo)/(shi-slo)
        jl=j-1; jh=j; fl=1-fh
    end
    NativeLevelAnchor(kind,v,jl,jh,fl,fh,Matrix{Float64}(z_reference),source)
end

"""
    TauUnityAnchor()

z(τ₅₀₀ = 1) = 0 in every column (`given_geometry!`'s convention): τ = 1 located by linear interpolation in τ between the
first level with τ ≥ 1 and the one above it (z₁ when τ₁ ≥ 1, z_n when τ_n < 1). In m mode its derivative has a kink where
τ = 1 crosses a level (file header).
"""
struct TauUnityAnchor <: VerticalAnchor end

"""
    TopAnchor(z_reference; source=:dataset)

z₁ = `z_reference[x, y]` [m]: the top level of every column at its reference height.
"""
struct TopAnchor <: VerticalAnchor
    z_reference::Matrix{Float64}
    source::Symbol
end
function TopAnchor(z_reference::AbstractMatrix{<:Real};source::Symbol=:dataset)
    source in _REFERENCE_SOURCES || throw(ArgumentError("reference-height source must be one of $(_REFERENCE_SOURCES), got :$source"))
    all(isfinite,z_reference) || throw(ArgumentError("reference heights must be finite"))
    TopAnchor(Matrix{Float64}(z_reference),source)
end

"""μ₀ [N A⁻²] of the magnetic pressure B²/(2μ₀): HSEMHS's (CODATA 2018), so the alignment is HSEMHS's."""
const _PTOT_MU0=HSEMHS.MU0

"""
    TotalPressureAnchor(nx, ny; ln_reference, gravity, pressure, rho, field=nothing, gauge=0.0)

HSEMHS's total-pressure alignment with a fixed reference (file header): z = ẑ − z_r − `gauge`, z_r the height where
P_tot = P + B²/(2μ₀) reaches exp(`ln_reference`) [Pa] in the column. `pressure` (P [Pa]) and `rho` (ρ [kg m⁻³]) are the
caller's (nz, nx, ny) arrays of the state being reconstructed (read by `apply_anchor!`), `field` its
`MagneticField3D` [T] or `nothing` (B = 0); `gravity` [m s⁻²] the vertical g of the extrapolation below a column.
`ln_reference` and `gauge` [m] are frozen by the caller (set once; a restart sets them back). `apply_anchor!` keeps, per
column, P_tot and B at the bracket's two levels (`column`), so the tangent and adjoint are those of the last
reconstruction even if the caller's field changes afterwards.
"""
mutable struct TotalPressureAnchor{F<:Union{Nothing,MagneticField3D{Float64,Array{Float64,3}}}} <: VerticalAnchor
    ln_reference::Float64
    gravity::Float64
    gauge::Float64
    pressure::Array{Float64,3}
    rho::Array{Float64,3}
    field::F
    column::Array{Float64,3}         # (8, nx, ny): P_tot at the bracket's upper and lower level, B (3) at each
end
function TotalPressureAnchor(nx::Integer,ny::Integer;ln_reference::Real,gravity::Real,pressure::Array{Float64,3},rho::Array{Float64,3},
        field::Union{Nothing,MagneticField3D{Float64,Array{Float64,3}}}=nothing,gauge::Real=0.0)
    (isfinite(ln_reference) && isfinite(gravity) && gravity>0 && isfinite(gauge)) || throw(ArgumentError(
        "the total-pressure anchor needs a finite ln P_ref, a positive gravity and a finite gauge"))
    size(pressure)==size(rho) && size(pressure,2)==nx && size(pressure,3)==ny || throw(DimensionMismatch(
        "P $(size(pressure)), ρ $(size(rho)), tile $((nx,ny))"))
    field===nothing || size(field.Bx)==size(pressure) || throw(DimensionMismatch("B $(size(field.Bx)), P $(size(pressure))"))
    TotalPressureAnchor(Float64(ln_reference),Float64(gravity),Float64(gauge),pressure,rho,field,zeros(8,nx,ny))
end

"""P_tot = P + B²/(2μ₀) [Pa] at level k of column (x, y)."""
@inline _ptot(a::TotalPressureAnchor{Nothing},k,x,y)=@inbounds a.pressure[k,x,y]
@inline function _ptot(a::TotalPressureAnchor,k,x,y)
    B=a.field
    @inbounds a.pressure[k,x,y]+(B.Bx[k,x,y]^2+B.By[k,x,y]^2+B.Bz[k,x,y]^2)/(2_PTOT_MU0)
end
"""Keeps P_tot and B of level k in the column's bracket slot (1: the upper level, 2: the lower)."""
@inline function _keep_bracket!(a::TotalPressureAnchor,slot,k,x,y)
    o=slot==1 ? 0 : 1; b=slot==1 ? 3 : 6
    @inbounds begin
        a.column[1+o,x,y]=_ptot(a,k,x,y)
        if a.field===nothing
            a.column[b,x,y]=0.0; a.column[b+1,x,y]=0.0; a.column[b+2,x,y]=0.0
        else
            a.column[b,x,y]=a.field.Bx[k,x,y]; a.column[b+1,x,y]=a.field.By[k,x,y]; a.column[b+2,x,y]=a.field.Bz[k,x,y]
        end
    end
    nothing
end

const _REFERENCE_SOURCES=(:dataset,:initial,:alignment,:zero,:checkpoint)
_reference_source_text(s::Symbol)=s===:dataset ? "the z_reference_m dataset" : s===:checkpoint ?
    "a solver checkpoint that did not record where they came from" : s===:initial ?
    "the initial atmosphere's heights" : s===:alignment ? "the initial atmosphere's heights under the total-pressure alignment "*
    "(P_tot = P_ref at z = 0, mean z(tau500 = 1) = 0), once at preparation" :
    "zero in every column (no reference heights given: any input corrugation of this level is NOT kept)"
"""One line for the run log: the anchor, its level and where its reference heights come from."""
describe_anchor(a::NativeLevelAnchor)="native-level anchor at $(a.kind) = $(a.value); reference heights from $(_reference_source_text(a.source))"*
    " (range $(minimum(a.z_reference)) to $(maximum(a.z_reference)) m)"
describe_anchor(::TauUnityAnchor)="tau-unity anchor: z(tau500 = 1) = 0 in every column (derivative kinks where tau = 1 crosses a level)"
describe_anchor(a::TopAnchor)="top anchor: z at the top level from $(_reference_source_text(a.source))"*
    " (range $(minimum(a.z_reference)) to $(maximum(a.z_reference)) m)"
describe_anchor(a::TotalPressureAnchor)="total-pressure anchor: P + B^2/(2 mu0) = P_ref = $(exp(a.ln_reference)) Pa at z = 0 in every "*
    "column (HSEMHS's align_ptot!, deepest crossing; below the column: hydrostatic extrapolation; above: z1 = 0), then a "*
    "frozen gauge of $(a.gauge) m (the initial mean z(tau500 = 1)); B "*(a.field===nothing ? "= 0" : "from the atmosphere")
describe_anchor(::Nothing)="no anchor: the z grid (and any column heights) is kept exactly"

_check_anchor_tile(::TauUnityAnchor,nx,ny)=nothing
_check_anchor_tile(a::TotalPressureAnchor,nx,ny)=size(a.column,2)==nx && size(a.column,3)==ny || throw(DimensionMismatch(
    "the total-pressure anchor covers $(size(a.column)[2:3]) columns, the tile $((nx,ny))"))
_check_anchor_tile(a::Union{NativeLevelAnchor,TopAnchor},nx,ny)=size(a.z_reference)==(nx,ny) || throw(DimensionMismatch(
    "the anchor's reference heights cover $(size(a.z_reference)) columns, the tile $((nx,ny))"))

"""τ = 1 bracket of a column: j = the first level with τ ≥ 1 (1 when τ₁ ≥ 1, n+1 when none)."""
@inline function _tau_unity_level(tau::AbstractVector)
    n=length(tau); j=1
    @inbounds while j<=n && tau[j]<1.0; j+=1; end
    j
end

"""
    apply_anchor!(z, anchor, tau, x, y) -> level

Shifts the column `z` (holding ẑ) to the anchored heights; `tau` is the column's τ (used by `TauUnityAnchor` only).
Returns the level index the anchor used (`TauUnityAnchor`: the τ = 1 bracket, kept for the derivatives; others 0).
"""
function apply_anchor!(z::AbstractVector,a::NativeLevelAnchor,tau,x::Integer,y::Integer)
    @inbounds begin
        za=a.j_lo==a.j_hi ? z[a.j_hi] : a.f_lo*z[a.j_lo]+a.f_hi*z[a.j_hi]; zr=a.z_reference[x,y]
        for k in eachindex(z); z[k]=(z[k]-za)+zr; end
    end
    0
end
function apply_anchor!(z::AbstractVector,::TauUnityAnchor,tau::AbstractVector,x::Integer,y::Integer)
    n=length(z); j=_tau_unity_level(tau)
    @inbounds begin
        zero_level=j==1 ? z[1] : j>n ? z[n] : z[j-1]+(z[j]-z[j-1])*(1-tau[j-1])/(tau[j]-tau[j-1])
        for k in 1:n; z[k]-=zero_level; end
    end
    j
end
function apply_anchor!(z::AbstractVector,a::TopAnchor,tau,x::Integer,y::Integer)
    zr=a.z_reference[x,y]
    @inbounds for k in eachindex(z); z[k]+=zr; end
    0
end
function apply_anchor!(z::AbstractVector,a::TotalPressureAnchor,tau,x::Integer,y::Integer)
    n=length(z); lref=a.ln_reference
    @inbounds begin
        lb=log(_ptot(a,n,x,y))
        if lb<lref                                           # the reference below the column: hydrostatic extrapolation
            level=n+1; zr=z[n]-(lref-lb)*a.pressure[n,x,y]/(a.gravity*a.rho[n,x,y])
            _keep_bracket!(a,1,n,x,y); _keep_bracket!(a,2,n,x,y)
        else
            k=n
            while k>1 && log(_ptot(a,k-1,x,y))>=lref
                k-=1
            end
            level=k
            if k==1                                          # the reference above the column top
                zr=z[1]; _keep_bracket!(a,1,1,x,y); _keep_bracket!(a,2,1,x,y)
            else
                _keep_bracket!(a,1,k-1,x,y); _keep_bracket!(a,2,k,x,y)
                l0=log(a.column[1,x,y]); l1=log(a.column[2,x,y])
                zr=z[k-1]+(z[k]-z[k-1])*(lref-l0)/(l1-l0)
            end
        end
        c=zr+a.gauge
        for j in 1:n; z[j]-=c; end
    end
    level
end

"""δ ln P_tot at a kept bracket slot from δP at level k and δB (`nothing`: zero)."""
@inline function _dlnptot(a::TotalPressureAnchor,slot,k,x,y,dP,dB)
    o=slot==1 ? 0 : 1; b=slot==1 ? 3 : 6
    @inbounds begin
        d=dP===nothing ? 0.0 : dP[k,x,y]
        if dB!==nothing
            d+=(a.column[b,x,y]*dB.Bx[k,x,y]+a.column[b+1,x,y]*dB.By[k,x,y]+a.column[b+2,x,y]*dB.Bz[k,x,y])/_PTOT_MU0
        end
        d/a.column[1+o,x,y]
    end
end
"""Adds the cotangent `w` of ln P_tot at a kept bracket slot to P̄ and B̄ at level k (`nothing` skips one)."""
@inline function _lnptot_vjp!(Pb,Bb,a::TotalPressureAnchor,slot,k,x,y,w)
    o=slot==1 ? 0 : 1; b=slot==1 ? 3 : 6
    @inbounds begin
        s=w/a.column[1+o,x,y]
        Pb===nothing || (Pb[k,x,y]+=s)
        if Bb!==nothing
            Bb.Bx[k,x,y]+=s*a.column[b,x,y]/_PTOT_MU0; Bb.By[k,x,y]+=s*a.column[b+1,x,y]/_PTOT_MU0
            Bb.Bz[k,x,y]+=s*a.column[b+2,x,y]/_PTOT_MU0
        end
    end
    nothing
end

"""
    total_pressure_anchor_jvp(anchor, dz_hat, z, level, x, y, dP, dB, drho) -> δc

Tangent of the total-pressure anchor's shift c = −z_r − gauge (gauge and P_ref frozen) from δẑ, δP, δB and δρ (each
`nothing`: zero) of column (x, y); `z` the anchored heights and `level` the code `apply_anchor!` returned (file header).
"""
@inline function total_pressure_anchor_jvp(a::TotalPressureAnchor,dzh::AbstractVector,z::AbstractVector,level::Integer,x,y,dP,dB,dr)
    n=length(dzh); lref=a.ln_reference
    @inbounds if level==1
        dzr=dzh[1]
    elseif level>n
        P=a.pressure[n,x,y]; r=a.rho[n,x,y]; lb=log(a.column[1,x,y]); s=P/(a.gravity*r)
        dlnq=(dP===nothing ? 0.0 : dP[n,x,y]/P)-(dr===nothing ? 0.0 : dr[n,x,y]/r)    # δ ln(P/ρ)
        dzr=dzh[n]+s*(_dlnptot(a,1,n,x,y,dP,dB)-(lref-lb)*dlnq)
    else
        k=level; l0=log(a.column[1,x,y]); l1=log(a.column[2,x,y]); D=l1-l0; θ=(lref-l0)/D; dz=z[k]-z[k-1]
        dzr=(1-θ)*dzh[k-1]+θ*dzh[k]+dz*((θ-1)*_dlnptot(a,1,k-1,x,y,dP,dB)-θ*_dlnptot(a,2,k,x,y,dP,dB))/D
    end
    -dzr
end

"""
    total_pressure_anchor_vjp!(zh_bar, P_bar, B_bar, rho_bar, anchor, z, level, x, y, c_bar)

Transpose of `total_pressure_anchor_jvp`: the shift's cotangent c̄ (= Σ z̄) to ẑ̄, P̄, B̄ and ρ̄ (accumulated; `nothing`
skips one) of column (x, y).
"""
@inline function total_pressure_anchor_vjp!(zhb::AbstractVector,Pb,Bb,rb,a::TotalPressureAnchor,z::AbstractVector,level::Integer,x,y,cb::Real)
    n=length(zhb); lref=a.ln_reference; zrb=-cb
    @inbounds if level==1
        zhb[1]+=zrb
    elseif level>n
        P=a.pressure[n,x,y]; r=a.rho[n,x,y]; lb=log(a.column[1,x,y]); s=P/(a.gravity*r)
        zhb[n]+=zrb
        _lnptot_vjp!(Pb,Bb,a,1,n,x,y,zrb*s)
        Pb===nothing || (Pb[n,x,y]-=zrb*s*(lref-lb)/P)
        rb===nothing || (rb[n,x,y]+=zrb*s*(lref-lb)/r)
    else
        k=level; l0=log(a.column[1,x,y]); l1=log(a.column[2,x,y]); D=l1-l0; θ=(lref-l0)/D; dz=z[k]-z[k-1]
        zhb[k-1]+=(1-θ)*zrb; zhb[k]+=θ*zrb
        _lnptot_vjp!(Pb,Bb,a,1,k-1,x,y,zrb*dz*(θ-1)/D)
        _lnptot_vjp!(Pb,Bb,a,2,k,x,y,-zrb*dz*θ/D)
    end
    nothing
end

"""
    anchor_jvp(anchor, dz_hat, z, tau, dtau, level) -> δc

Tangent of the anchor's shift c (z = ẑ + c) from δẑ (`dz_hat`), the anchored heights `z`, τ and δτ (`dtau`, `nothing`:
zero) of the column; `level` as returned by `apply_anchor!`. The caller adds δc to δẑ.
"""
@inline anchor_jvp(a::NativeLevelAnchor,dzh::AbstractVector,z,tau,dtau,level::Integer)=
    @inbounds(a.j_lo==a.j_hi ? -dzh[a.j_hi] : -(a.f_lo*dzh[a.j_lo]+a.f_hi*dzh[a.j_hi]))
@inline anchor_jvp(::TopAnchor,dzh::AbstractVector,z,tau,dtau,level::Integer)=0.0
@inline function anchor_jvp(::TauUnityAnchor,dzh::AbstractVector,z::AbstractVector,tau::AbstractVector,dtau,j::Integer)
    n=length(dzh)
    j==1 && return -dzh[1]
    j>n && return -dzh[n]
    @inbounds begin
        dt=tau[j]-tau[j-1]; f=(1-tau[j-1])/dt; r=(z[j]-z[j-1])/dt
        dzc=(1-f)*dzh[j-1]+f*dzh[j]
        dtau===nothing || (dzc-=r*((1-f)*dtau[j-1]+f*dtau[j]))
    end
    -dzc
end

"""
    anchor_vjp!(zh_bar, tau_bar, anchor, z, tau, c_bar, level)

Transpose of `anchor_jvp`: c̄ = Σ z̄ (the cotangent of the shift) is sent to ẑ̄ (`zh_bar`) and, for `TauUnityAnchor`, to
τ̄ (`tau_bar`; `nothing` skips it: τ fixed). Accumulates.
"""
@inline function anchor_vjp!(zhb::AbstractVector,taub,a::NativeLevelAnchor,z,tau,cb::Real,level::Integer)
    @inbounds if a.j_lo==a.j_hi
        zhb[a.j_hi]-=cb
    else
        zhb[a.j_lo]-=a.f_lo*cb; zhb[a.j_hi]-=a.f_hi*cb
    end
    nothing
end
@inline anchor_vjp!(zhb::AbstractVector,taub,::TopAnchor,z,tau,cb::Real,level::Integer)=nothing
@inline function anchor_vjp!(zhb::AbstractVector,taub,::TauUnityAnchor,z::AbstractVector,tau::AbstractVector,cb::Real,j::Integer)
    n=length(zhb)
    j==1 && (zhb[1]-=cb; return nothing)
    j>n && (zhb[n]-=cb; return nothing)
    @inbounds begin
        dt=tau[j]-tau[j-1]; f=(1-tau[j-1])/dt; r=(z[j]-z[j-1])/dt
        zhb[j-1]-=(1-f)*cb; zhb[j]-=f*cb
        if taub!==nothing
            taub[j-1]+=r*(1-f)*cb; taub[j]+=r*f*cb
        end
    end
    nothing
end

# --- workspace -------------------------------------------------------------------------------------------------------

"""
    VerticalReconstructionWorkspace(mode, axis, nx, ny; mu, column_z=nothing, top_length=nothing,
                                    operator=TrapezoidReconstruction())
    VerticalReconstructionWorkspace(grid::Grid3D, nx, ny; kwargs...)

The coordinates of one rank's tile (nx × ny columns on the native `axis` of kind `mode`), allocated once and overwritten
by every `reconstruct_vertical!`: `z` [m, vertical], `tau` [line of sight] and `m` [kg m⁻², line of sight], (nz, nx, ny).
`mu` (the grid's `view.mu`) is the line of sight's cosine (file header). On a z grid `z` holds the axis, or the tile's
`column_z` heights, from here on: z mode never writes it. `top_length` [m] is the z-mode τ₁ closure length L (scalar or
(nx, ny); default (z₁ − z₂)/2 per column). `m_top` (τ and z modes) must be set once, before the first reconstruction, by
`set_top_column_mass!` or `hydrostatic_top_column_mass!`. Each column is written by one task; the derivative scratch is
one (nz, 2) block per chunk of columns, so the threaded entry points share nothing. Persistent memory: 24 bytes per point
(+ 20 per column, + 16 nz per thread).
"""
struct VerticalReconstructionWorkspace{R<:AbstractVerticalReconstruction}
    operator::R
    mode::Symbol
    axis::Vector{Float64}
    s::Vector{Float64}               # 10^axis on τ and m axes (τ or m itself); empty on z
    mu::Float64
    z::Array{Float64,3}
    tau::Array{Float64,3}
    m::Array{Float64,3}
    m_top::Matrix{Float64}           # frozen m₁ (τ and z modes); NaN until set
    top_length::Matrix{Float64}      # z-mode τ₁ closure length L
    anchor_level::Matrix{Int32}      # level returned by apply_anchor! (the τ = 1 bracket of TauUnityAnchor)
    scratch::Array{Float64,3}        # (nz, 2, chunks): derivative scratch per chunk of columns
end
function VerticalReconstructionWorkspace(mode::Symbol,axis::AbstractVector{<:Real},nx::Integer,ny::Integer;mu::Real,column_z=nothing,
        top_length=nothing,operator::AbstractVerticalReconstruction=TrapezoidReconstruction())
    VerticalAxis(mode,Float64.(axis))                                  # the axis checks: kind, orientation, finite
    (isfinite(mu) && 0<mu<=1) || throw(ArgumentError("mu must be in (0, 1], got $mu"))
    nz=length(axis); a=Vector{Float64}(axis)
    s=mode===:z_m ? Float64[] : exp10.(a)
    z=zeros(nz,nx,ny); tau=fill(NaN,nz,nx,ny); m=fill(NaN,nz,nx,ny); L=fill(NaN,nx,ny)
    if mode===:z_m
        if column_z===nothing
            for y in 1:ny, x in 1:nx; z[:,x,y].=a; end
        else
            size(column_z)==(nz,nx,ny) || throw(DimensionMismatch("column heights $(size(column_z)), tile $((nz,nx,ny))"))
            all(isfinite,column_z) && all(<(0),diff(column_z;dims=1)) || throw(ArgumentError(
                "column heights must be finite and strictly decreasing in each column"))
            z.=column_z
        end
        if top_length===nothing
            for y in 1:ny, x in 1:nx; L[x,y]=(z[1,x,y]-z[2,x,y])/2; end
        else
            L.=top_length
            all(l->isfinite(l)&&l>0,L) || throw(ArgumentError("the top closure length must be finite and positive"))
        end
        m_top=fill(NaN,nx,ny)
    else
        column_z===nothing || throw(ArgumentError("column heights exist only on a z grid"))
        top_length===nothing || throw(ArgumentError("the top closure length is a z-grid setting"))
        m_top=mode===:log10m ? fill(s[1],nx,ny) : fill(NaN,nx,ny)
    end
    chunks=max(1,min(Threads.nthreads(),nx*ny))
    VerticalReconstructionWorkspace(operator,mode,a,s,Float64(mu),z,tau,m,m_top,L,zeros(Int32,nx,ny),zeros(nz,2,chunks))
end
VerticalReconstructionWorkspace(grid::Grid3D,nx::Integer,ny::Integer;kwargs...)=
    VerticalReconstructionWorkspace(vertical_coordinate(grid),native_depth(grid),nx,ny;mu=reconstruction_mu(grid.view),kwargs...)

"""The μ of a reconstruction on columns of view `v`: the line of sight's cosine, the same for slanted (`:inclined`) and
plane-parallel columns (the reconstruction runs along each column; file header)."""
reconstruction_mu(v::ViewGeometry)=v.mu

"""
    set_top_column_mass!(ws, m1) -> ws

Freezes m₁ [kg m⁻², line of sight] of every column (τ and z modes; scalar or (nx, ny)): the initial atmosphere's. Call
once, at preparation.
"""
function set_top_column_mass!(ws::VerticalReconstructionWorkspace,m1)
    ws.mode===:log10m && throw(ArgumentError("on a column-mass axis m₁ is the axis"))
    ws.m_top.=m1
    all(v->isfinite(v)&&v>0,ws.m_top) || throw(ArgumentError("the top column mass must be finite and positive"))
    ws
end
"""
    hydrostatic_top_column_mass!(ws, P, g) -> ws

m₁ = P₁/(μ g) from the top level of `P` [Pa, (nz, nx, ny)] (hydrostatic material above the top, along the line of sight)
and gravity `g` [m s⁻²]: computed once from the initial state and frozen, never from a trial state.
"""
function hydrostatic_top_column_mass!(ws::VerticalReconstructionWorkspace,P::AbstractArray{<:Real,3},g::Real)
    size(P,2)==size(ws.m_top,1) && size(P,3)==size(ws.m_top,2) || throw(DimensionMismatch("P $(size(P)), tile $(size(ws.m_top))"))
    set_top_column_mass!(ws,@view(P[1,:,:])./(ws.mu*g))
end

function _check_reconstruction(ws,mode,axis,chi,rho,anchor)
    mode===ws.mode || throw(ArgumentError("the workspace is for a $(ws.mode) axis, not $mode"))
    nz,nx,ny=size(ws.z)
    length(axis)==nz || throw(DimensionMismatch("axis of $(length(axis)) levels, workspace $nz"))
    @inbounds for k in 1:nz
        axis[k]==ws.axis[k] || throw(ArgumentError("the axis differs from the workspace's at level $k"))
    end
    chi===nothing || size(chi)==(nz,nx,ny) || throw(DimensionMismatch("χ₅₀₀ $(size(chi)), tile $((nz,nx,ny))"))
    rho===nothing || size(rho)==(nz,nx,ny) || throw(DimensionMismatch("ρ $(size(rho)), tile $((nz,nx,ny))"))
    if mode===:z_m
        anchor===nothing || throw(ArgumentError("a z grid has no anchor: its heights are the grid"))
    else
        anchor isa VerticalAnchor || throw(ArgumentError("a $mode axis needs an anchor"))
        _check_anchor_tile(anchor,nx,ny)
        anchor isa NativeLevelAnchor && anchor.kind!==mode && throw(ArgumentError(
            "the native-level anchor is for a $(anchor.kind) axis, the workspace's is $mode"))
    end
    mode===:log10m || isnan(@inbounds ws.m_top[1]) && throw(ArgumentError(
        "set the top column mass (set_top_column_mass! or hydrostatic_top_column_mass!) before reconstructing"))
    nothing
end

_check_tile(ws,name,::Nothing)=nothing
_check_tile(ws,name,v)=size(v)==size(ws.z) || throw(DimensionMismatch("$name $(size(v)), tile $(size(ws.z))"))

# --- entry points ----------------------------------------------------------------------------------------------------

"""
    reconstruct_vertical!(ws, mode, axis, χ, ρ, anchor) -> ws

The coordinates of every column of the tile into `ws.z`, `ws.tau`, `ws.m` (file header): `mode` the native kind
(`:log10tau500`, `:log10m`, `:z_m`), `axis` its values (those of `ws`), χ₅₀₀ [m⁻¹] and ρ [kg m⁻³] as (nz, nx, ny),
`anchor` a `VerticalAnchor` (τ and m) or `nothing` (z). On τ, `ws.tau` is 10^axis and `logtau500!` writes the axis
itself; on m, `ws.m` is 10^axis; on z, `ws.z` is never written. Threaded over columns; no allocation.
"""
function reconstruct_vertical!(ws::VerticalReconstructionWorkspace,mode::Symbol,axis::AbstractVector,chi::AbstractArray{<:Real,3},
        rho::AbstractArray{<:Real,3},anchor)
    _check_reconstruction(ws,mode,axis,chi,rho,anchor)
    _,nx,ny=size(ws.z); n=nx*ny
    if Threads.nthreads()==1 || n==1
        for c in 1:n; _reconstruct_column!(ws.operator,ws,chi,rho,anchor,(c-1)%nx+1,(c-1)÷nx+1); end
    else
        Threads.@threads :static for c in 1:n
            _reconstruct_column!(ws.operator,ws,chi,rho,anchor,(c-1)%nx+1,(c-1)÷nx+1)
        end
    end
    ws
end

function _reconstruct_column!(::TrapezoidReconstruction,ws,chi,rho,anchor,x,y)
    z=@view ws.z[:,x,y]; tau=@view ws.tau[:,x,y]; m=@view ws.m[:,x,y]
    c=@view chi[:,x,y]; r=@view rho[:,x,y]; mu=ws.mu; s=ws.s
    if ws.mode===:log10tau500
        tau.=s
        cumulative_height!(z,s,c,mu)
        cumulative_trapezoid!(m,r,z,mu,ws.m_top[x,y])
        ws.anchor_level[x,y]=apply_anchor!(z,anchor,tau,x,y)
    elseif ws.mode===:log10m
        m.=s
        cumulative_height!(z,s,r,mu)
        cumulative_trapezoid!(tau,c,z,mu,c[1]/r[1]*s[1])
        ws.anchor_level[x,y]=apply_anchor!(z,anchor,tau,x,y)
    else
        cumulative_trapezoid!(tau,c,z,mu,c[1]*ws.top_length[x,y]/mu)
        cumulative_trapezoid!(m,r,z,mu,ws.m_top[x,y])
    end
    nothing
end

"""
    reconstruct_vertical_jvp!(dz, dtau, dm, ws, mode, axis, χ, ρ, dχ, dρ, anchor; dpressure=nothing, dfield=nothing) -> nothing

Tangent of `reconstruct_vertical!` at its last state (same χ, ρ, anchor): δz, δτ, δm (overwritten; `nothing` skips an
output) from δχ, δρ (`nothing`: zero), and for a `TotalPressureAnchor` δP (`dpressure`, (nz, nx, ny)) and δB (`dfield`,
a `MagneticField3D`; `nothing`: zero). τ mode δτ = 0, m mode δm = 0, z mode δz = 0 (written as zeros). m₁, the z-mode L,
P_ref and the gauge are frozen. Threaded over columns; no allocation.
"""
function reconstruct_vertical_jvp!(dz,dtau,dm,ws::VerticalReconstructionWorkspace,mode::Symbol,axis::AbstractVector,chi::AbstractArray{<:Real,3},
        rho::AbstractArray{<:Real,3},dchi,drho,anchor;dpressure=nothing,dfield=nothing)
    _check_reconstruction(ws,mode,axis,chi,rho,anchor)
    _check_tile(ws,:dz,dz); _check_tile(ws,:dtau,dtau); _check_tile(ws,:dm,dm); _check_tile(ws,:dchi,dchi); _check_tile(ws,:drho,drho)
    _check_tile(ws,:dpressure,dpressure); _check_tile(ws,:dfield,dfield===nothing ? nothing : dfield.Bx)
    ext=(dpressure,dfield)
    _,nx,ny=size(ws.z); n=nx*ny; chunks=size(ws.scratch,3)
    if Threads.nthreads()==1 || n==1
        for c in 1:n; _jvp_column!(ws.operator,dz,dtau,dm,ws,chi,rho,dchi,drho,anchor,ext,1,(c-1)%nx+1,(c-1)÷nx+1); end
    else
        Threads.@threads :static for chunk in 1:chunks
            for c in chunk:chunks:n
                _jvp_column!(ws.operator,dz,dtau,dm,ws,chi,rho,dchi,drho,anchor,ext,chunk,(c-1)%nx+1,(c-1)÷nx+1)
            end
        end
    end
    nothing
end

_column(a::Nothing,x,y)=nothing
_column(a,x,y)=@view a[:,x,y]
_zero!(::Nothing)=nothing
_zero!(v)=fill!(v,0.0)

# the anchors' shift tangent: the total-pressure anchor also takes δP and δB (`ext`) and the column's position
@inline _anchor_shift_jvp(anchor,dz,z,tau,dt,level,x,y,dr,ext)=anchor_jvp(anchor,dz,z,tau,dt,level)
@inline _anchor_shift_jvp(a::TotalPressureAnchor,dz,z,tau,dt,level,x,y,dr,ext)=total_pressure_anchor_jvp(a,dz,z,level,x,y,ext[1],ext[2],dr)
@inline _anchor_shift_vjp!(zhb,tt,anchor,z,tau,csum,level,x,y,rb,ext)=anchor_vjp!(zhb,tt,anchor,z,tau,csum,level)
@inline _anchor_shift_vjp!(zhb,tt,a::TotalPressureAnchor,z,tau,csum,level,x,y,rb,ext)=total_pressure_anchor_vjp!(zhb,ext[1],ext[2],rb,a,z,level,x,y,csum)

function _jvp_column!(::TrapezoidReconstruction,dz3,dtau3,dm3,ws,chi,rho,dchi,drho,anchor,ext,chunk,x,y)
    mu=ws.mu; s=ws.s; z=@view ws.z[:,x,y]; tau=@view ws.tau[:,x,y]
    c=@view chi[:,x,y]; r=@view rho[:,x,y]; dc=_column(dchi,x,y); dr=_column(drho,x,y)
    dz=dz3===nothing ? @view(ws.scratch[:,1,chunk]) : @view(dz3[:,x,y])
    dtau=_column(dtau3,x,y); dm=_column(dm3,x,y)
    if ws.mode===:log10tau500
        cumulative_height_jvp!(dz,s,c,dc,mu)
        dcs=_anchor_shift_jvp(anchor,dz,z,tau,nothing,ws.anchor_level[x,y],x,y,drho,ext)
        @inbounds for k in eachindex(dz); dz[k]+=dcs; end
        _zero!(dtau)
        dm===nothing || cumulative_trapezoid_jvp!(dm,r,z,dr,dz,mu,0.0)
    elseif ws.mode===:log10m
        cumulative_height_jvp!(dz,s,r,dr,mu)
        # δτ is needed by the τ = 1 anchor even when not asked for
        dt=dtau===nothing ? @view(ws.scratch[:,2,chunk]) : dtau
        @inbounds dt1=s[1]*((dc===nothing ? 0.0 : dc[1]/r[1])-(dr===nothing ? 0.0 : c[1]*dr[1]/(r[1]*r[1])))
        if dtau!==nothing || anchor isa TauUnityAnchor
            cumulative_trapezoid_jvp!(dt,c,z,dc,dz,mu,dt1)
        end
        dcs=_anchor_shift_jvp(anchor,dz,z,tau,dt,ws.anchor_level[x,y],x,y,drho,ext)
        @inbounds for k in eachindex(dz); dz[k]+=dcs; end
        _zero!(dm)
    else
        _zero!(dz3===nothing ? nothing : dz)
        dtau===nothing || cumulative_trapezoid_jvp!(dtau,c,z,dc,nothing,mu,dc===nothing ? 0.0 : dc[1]*ws.top_length[x,y]/mu)
        dm===nothing || cumulative_trapezoid_jvp!(dm,r,z,dr,nothing,mu,0.0)
    end
    nothing
end

"""
    reconstruct_vertical_vjp!(chi_bar, rho_bar, ws, mode, axis, χ, ρ, z_bar, tau_bar, m_bar, anchor;
                              pressure_bar=nothing, field_bar=nothing) -> nothing

Transpose of `reconstruct_vertical_jvp!`: χ̄ and ρ̄ (accumulated; `nothing` skips one) from z̄, τ̄, m̄ (`nothing`: zero);
with a `TotalPressureAnchor` also P̄ (`pressure_bar`) and B̄ (`field_bar`, a `MagneticField3D`), accumulated.
Per column: ẑ̄ = z̄ plus the anchor's transpose (and, for `TauUnityAnchor` in m mode, its τ̄), then the trapezoid's
transpose (τ̄ or m̄ → w̄, ẑ̄, q̄₁), then the height's (ẑ̄ → w̄). Threaded over columns; no allocation.
"""
function reconstruct_vertical_vjp!(chi_bar,rho_bar,ws::VerticalReconstructionWorkspace,mode::Symbol,axis::AbstractVector,chi::AbstractArray{<:Real,3},
        rho::AbstractArray{<:Real,3},z_bar,tau_bar,m_bar,anchor;pressure_bar=nothing,field_bar=nothing)
    _check_reconstruction(ws,mode,axis,chi,rho,anchor)
    _check_tile(ws,:chi_bar,chi_bar); _check_tile(ws,:rho_bar,rho_bar); _check_tile(ws,:z_bar,z_bar); _check_tile(ws,:tau_bar,tau_bar)
    _check_tile(ws,:m_bar,m_bar); _check_tile(ws,:pressure_bar,pressure_bar); _check_tile(ws,:field_bar,field_bar===nothing ? nothing : field_bar.Bx)
    ext=(pressure_bar,field_bar)
    _,nx,ny=size(ws.z); n=nx*ny; chunks=size(ws.scratch,3)
    if Threads.nthreads()==1 || n==1
        for c in 1:n; _vjp_column!(ws.operator,chi_bar,rho_bar,ws,chi,rho,z_bar,tau_bar,m_bar,anchor,ext,1,(c-1)%nx+1,(c-1)÷nx+1); end
    else
        Threads.@threads :static for chunk in 1:chunks
            for c in chunk:chunks:n
                _vjp_column!(ws.operator,chi_bar,rho_bar,ws,chi,rho,z_bar,tau_bar,m_bar,anchor,ext,chunk,(c-1)%nx+1,(c-1)÷nx+1)
            end
        end
    end
    nothing
end

function _vjp_column!(::TrapezoidReconstruction,chi_bar3,rho_bar3,ws,chi,rho,z_bar3,tau_bar3,m_bar3,anchor,ext,chunk,x,y)
    mu=ws.mu; s=ws.s; z=@view ws.z[:,x,y]; tau=@view ws.tau[:,x,y]
    c=@view chi[:,x,y]; r=@view rho[:,x,y]
    cb=_column(chi_bar3,x,y); rb=_column(rho_bar3,x,y)
    zb=_column(z_bar3,x,y); tb=_column(tau_bar3,x,y); mb=_column(m_bar3,x,y)
    if ws.mode===:z_m
        if tb!==nothing && cb!==nothing
            t1=cumulative_trapezoid_vjp!(cb,nothing,c,z,tb,mu)
            @inbounds cb[1]+=t1*ws.top_length[x,y]/mu
        end
        mb!==nothing && rb!==nothing && cumulative_trapezoid_vjp!(rb,nothing,r,z,mb,mu)
        return nothing
    end
    zhb=@view ws.scratch[:,1,chunk]
    if zb===nothing
        fill!(zhb,0.0); csum=0.0
    else
        csum=0.0
        @inbounds for k in eachindex(zhb); zhb[k]=zb[k]; csum+=zb[k]; end
    end
    level=ws.anchor_level[x,y]
    if ws.mode===:log10tau500
        _anchor_shift_vjp!(zhb,nothing,anchor,z,tau,csum,level,x,y,rho_bar3,ext)
        mb===nothing || cumulative_trapezoid_vjp!(rb,zhb,r,z,mb,mu)          # m̄₁ dropped: m₁ is frozen
        cb===nothing || cumulative_height_vjp!(cb,s,c,zhb,mu)
    else
        # τ̄ plus the τ = 1 anchor's share, in the second scratch column
        tt=@view ws.scratch[:,2,chunk]
        if tb===nothing
            fill!(tt,0.0)
        else
            @inbounds for k in eachindex(tt); tt[k]=tb[k]; end
        end
        _anchor_shift_vjp!(zhb,tt,anchor,z,tau,csum,level,x,y,rho_bar3,ext)
        t1=cumulative_trapezoid_vjp!(cb,zhb,c,z,tt,mu)
        @inbounds begin
            cb===nothing || (cb[1]+=t1*s[1]/r[1])
            rb===nothing || (rb[1]-=t1*c[1]*s[1]/(r[1]*r[1]))
        end
        rb===nothing || cumulative_height_vjp!(rb,s,r,zhb,mu)
    end
    nothing
end

# --- outputs and helpers ---------------------------------------------------------------------------------------------

"""
    logtau500!(dest, ws) -> dest

log₁₀ τ₅₀₀ of the last reconstruction into `dest` (nz, nx, ny): on a τ axis the axis values themselves (bitwise), else
log₁₀ of `ws.tau`.
"""
function logtau500!(dest::AbstractArray{<:Real,3},ws::VerticalReconstructionWorkspace)
    size(dest)==size(ws.tau) || throw(DimensionMismatch("destination $(size(dest)), tile $(size(ws.tau))"))
    if ws.mode===:log10tau500
        @inbounds for y in axes(dest,3), x in axes(dest,2), k in axes(dest,1); dest[k,x,y]=ws.axis[k]; end
    else
        @inbounds for i in eachindex(dest); dest[i]=log10(ws.tau[i]); end
    end
    dest
end

"""
    tau_unity_log10m!(dest, ws) -> dest

log₁₀ m [kg m⁻²] at τ₅₀₀ = 1 in every column of the last reconstruction (an (nx, ny) matrix), m interpolated linearly in τ
between the bracketing levels (constant outside): the initial τ = 1 surface, from which an m-mode `NativeLevelAnchor`
level is taken once (the caller reduces it over all ranks' columns) when none is given.
"""
function tau_unity_log10m!(dest::AbstractMatrix,ws::VerticalReconstructionWorkspace)
    nz,nx,ny=size(ws.tau)
    size(dest)==(nx,ny) || throw(DimensionMismatch("destination $(size(dest)), tile $((nx,ny))"))
    for y in 1:ny, x in 1:nx
        tau=@view ws.tau[:,x,y]; m=@view ws.m[:,x,y]; j=_tau_unity_level(tau)
        dest[x,y]=log10(j==1 ? m[1] : j>nz ? m[nz] : m[j-1]+(m[j]-m[j-1])*(1-tau[j-1])/(tau[j]-tau[j-1]))
    end
    dest
end

"""
    native_level_heights!(dest, anchor::NativeLevelAnchor, z) -> dest

The height of the anchor's native level in every column of the heights `z` (nz, nx, ny), with the anchor's fixed weights:
the reference heights an initial atmosphere with known z gives (`source = :initial`).
"""
function native_level_heights!(dest::AbstractMatrix,a::NativeLevelAnchor,z::AbstractArray{<:Real,3})
    size(dest)==(size(z,2),size(z,3)) || throw(DimensionMismatch("destination $(size(dest)), heights $(size(z))"))
    for y in axes(z,3), x in axes(z,2)
        dest[x,y]=a.j_lo==a.j_hi ? z[a.j_hi,x,y] : a.f_lo*z[a.j_lo,x,y]+a.f_hi*z[a.j_hi,x,y]
    end
    dest
end

"""
    tau_unity_heights!(dest, ws) -> dest

z [m] at τ₅₀₀ = 1 in every column of the last reconstruction (an (nx, ny) matrix), interpolated linearly in log₁₀ τ between
the two levels around it and extrapolated from the end segments, as HSEMHS's `interp_lt` (its gauge `gauge!`): the
initial mean of these heights is the total-pressure anchor's frozen gauge.
"""
function tau_unity_heights!(dest::AbstractMatrix,ws::VerticalReconstructionWorkspace)
    nz,nx,ny=size(ws.tau)
    size(dest)==(nx,ny) || throw(DimensionMismatch("destination $(size(dest)), tile $((nx,ny))"))
    for y in 1:ny, x in 1:nx
        lt(k)=ws.mode===:log10tau500 ? ws.axis[k] : log10(ws.tau[k,x,y])
        k=1
        while k<nz-1 && lt(k+1)<=0.0; k+=1; end                 # searchsortedlast(lt, 0) clamped to 1:nz-1
        t=(0.0-lt(k))/(lt(k+1)-lt(k))
        dest[x,y]=(1-t)*ws.z[k,x,y]+t*ws.z[k+1,x,y]
    end
    dest
end
