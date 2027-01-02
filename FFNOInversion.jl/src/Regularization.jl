const VERTICAL_PARAMETER_ORDER = (:temperature,:vlos,:vturb,:B,:inc,:azi,:pgas_boundary)

"""STiC-style seven-slot vertical regularization.

Types: 0 none, 1 first derivative, 2 deviation from depth mean,
3 deviation from zero, 4 second derivative. `regularize` multiplies all seven
relative `weights`. Temperature types 2/3 are normalized to 0.

Derivatives (types 1 and 4) are taken with respect to the native vertical
coordinate divided by a length scale, so the penalty does not depend on the
coordinate's unit: `length_scale_dex` (default 1, the historical log-tau
behaviour) on log10tau500 and log10m grids and `length_scale_m` on height grids, which has
no default here because metres and dex are not interchangeable (a TOML run defaults it to 100 km, IO.jl).
"""
struct VerticalRegularizationSpec{T<:AbstractFloat}
    types::NTuple{7,Int}
    regularize::T
    weights::NTuple{7,T}
    length_scale_m::Union{Nothing,T}
    length_scale_dex::T
    function VerticalRegularizationSpec(types,regularize::T,weights;length_scale_m=nothing,
                                        length_scale_dex=one(T)) where T<:AbstractFloat
        length(types) == 7 && length(weights) == 7 || throw(ArgumentError("vertical regularization needs seven types and seven weights"))
        normalized = ntuple(i -> begin
            typ = Int(types[i])
            0 <= typ <= 4 || throw(ArgumentError("vertical regularization type must be in 0:4"))
            i == 1 && typ in (2,3) ? 0 : typ
        end,7)
        w = ntuple(i -> T(weights[i]),7)
        regularize >= 0 && all(>=(zero(T)),w) || throw(ArgumentError("regularization strengths must be non-negative"))
        lm=length_scale_m===nothing ? nothing : T(length_scale_m); ld=T(length_scale_dex)
        (lm===nothing || (isfinite(lm) && lm>0)) || throw(ArgumentError("length_scale_m must be finite and positive"))
        isfinite(ld) && ld>0 || throw(ArgumentError("length_scale_dex must be finite and positive"))
        new{T}(normalized,regularize,w,lm,ld)
    end
end

"""The regularization of an inversion. Besides the seven STiC slots (`vertical`) and the horizontal weights by variable,
the density correction q = log₁₀(ρ/ρ_ref) has its own block (`[regularization.delta_logrho]`): `density_zero` λ_ρ of
its departure from zero (vertical type 3) and `density_vertical` λ_v of its second derivative along the native
coordinate (type 4, the seven slots' length scales), both on the native coordinate surfaces (never at common geometrical
heights); its horizontal weight λ_h is `horizontal[:delta_logrho]`."""
struct RegularizationSpec{T<:AbstractFloat}
    vertical::VerticalRegularizationSpec{T}
    horizontal::Dict{Symbol,T}
    scales::Dict{Symbol,T}
    horizontal_order::Int
    density_zero::T
    density_vertical::T
    function RegularizationSpec(vertical::VerticalRegularizationSpec{T},horizontal::Dict{Symbol,T},
                                scales::Dict{Symbol,T},horizontal_order::Int,density_zero::Real=zero(T),
                                density_vertical::Real=zero(T)) where T<:AbstractFloat
        horizontal_order in (1,2) || throw(ArgumentError("horizontal_order must be 1 or 2"))
        all(>=(zero(T)),values(horizontal)) || throw(ArgumentError("horizontal regularization weights must be non-negative"))
        all(>(zero(T)),values(scales)) || throw(ArgumentError("regularization scales must be positive"))
        (isfinite(density_zero) && density_zero>=0 && isfinite(density_vertical) && density_vertical>=0) ||
            throw(ArgumentError("density regularization weights must be finite and non-negative"))
        new{T}(vertical,horizontal,scales,horizontal_order,T(density_zero),T(density_vertical))
    end
end
"""`RegularizationSpec{T}(; vertical, horizontal, scales, horizontal_order = 1, density_zero = 0, density_vertical = 0)`: every
keyword optional (no regularization by default)."""
function RegularizationSpec{T}(;vertical=VerticalRegularizationSpec(ntuple(_->0,7),zero(T),ntuple(_->one(T),7)),
        horizontal=Dict{Symbol,T}(),scales=Dict{Symbol,T}(),horizontal_order::Integer=1,density_zero::Real=0,
        density_vertical::Real=0) where T<:AbstractFloat
    RegularizationSpec(vertical,Dict{Symbol,T}(horizontal),Dict{Symbol,T}(scales),Int(horizontal_order),density_zero,density_vertical)
end
"""`RegularizationSpec(; kwargs...)`: T from `vertical` (Float64 without one)."""
RegularizationSpec(;vertical=nothing,kwargs...)=vertical===nothing ? RegularizationSpec{Float64}(;kwargs...) :
    RegularizationSpec{_regularization_type(vertical)}(;vertical,kwargs...)
_regularization_type(::VerticalRegularizationSpec{T}) where T=T

"""Every vertical term as (variable, type, weight): the seven STiC slots, then the density correction's departure from
zero (type 3) and second derivative (type 4). A tuple (no allocation); a caller skips type 0, and a density term of
weight 0 (its variable exists only in a density-correction run)."""
_vertical_terms(spec::RegularizationSpec)=(ntuple(i->(VERTICAL_PARAMETER_ORDER[i],spec.vertical.types[i],
    spec.vertical.regularize*spec.vertical.weights[i]),7)...,(:delta_logrho,3,spec.density_zero),(:delta_logrho,4,spec.density_vertical))
"""Whether a vertical term is skipped: type 0, or a density term of weight 0."""
_skip_vertical_term(var,typ,weight)=typ==0 || (var===:delta_logrho && weight==0)

function _atmospheric_variable(atmosphere::Atmosphere3D, variable::Symbol)
    variable === :temperature && return atmosphere.temperature
    variable in VELOCITY_CONTROLS && return observer_velocity(atmosphere,variable)
    variable in (:vx,:vy,:vz,:vturb) && return getfield(atmosphere,variable)
    variable === :delta_logrho && return _density_correction_field(atmosphere)
    if variable in (:pgas,:rho,:ne,:z)
        value = getfield(atmosphere,variable)
        isnothing(value) && throw(ArgumentError("$variable is unavailable in atmosphere"))
        return value
    end
    if variable === :pgas_boundary
        isnothing(atmosphere.pgas) && throw(ArgumentError("pgas_boundary requested but pgas is unavailable"))
        return @view atmosphere.pgas[1:1,:,:]
    end
    # B, inc and azi in the observer's frame: inc from the line of sight, azi on the sky (ObserverFrame.jl)
    if variable in (:Bx,:By,:Bz,:B,:inc,:azi,:Blos,:Bhor)
        field = atmosphere.magnetic_field
        isnothing(field) && throw(ArgumentError("$variable requested but B is unavailable"))
        variable in (:Bx,:By,:Bz) && return getfield(field,variable)
        variable === :B && return sqrt.(field.Bx.^2 .+ field.By.^2 .+ field.Bz.^2)
        return observer_field_component(atmosphere,variable)
    end
    throw(ArgumentError("unsupported regularized variable $variable"))
end

# The azimuth is an angle: neighbours at +179° and −179° are 2° apart. Its differences take the shortest way round (the
# nearest multiple of 2π removed), in height by unwrapping each column and horizontally difference by difference. The
# removed multiple is constant, so tangents and cotangents are those of the plain differences; only the values need it.
"""The period of the horizontal differences of `variable` divided by `scale`: 2π/scale for the azimuth, else Inf."""
_difference_period(variable,scale) = variable===:azi ? 2pi/scale : Inf
@inline _shortest(d,period) = period==Inf ? d : d-period*round(d/period)
"""c − 2b + a, for a finite `period` as the difference of the two shortest differences."""
@inline _second_difference(a,b,c,period) = period==Inf ? c-2b+a : _shortest(c-b,period)-_shortest(b-a,period)
"""`values` of `variable` for the vertical regularization `typ`: the azimuth's columns unwrapped in place (not for type 3,
the deviation from zero), any other variable as it is."""
function _vertical_values!(values,variable,typ)
    variable===:azi && typ!=3 || return values
    @inbounds for j in axes(values,3),i in axes(values,2),k in 2:size(values,1)
        d=values[k,i,j]-values[k-1,i,j]; values[k,i,j]-=2pi*round(d/2pi)
    end
    values
end

_mean_square(a) = isempty(a) ? zero(eltype(a)) : sum(abs2,a)/length(a)

"""Native vertical coordinate divided by its regularization length scale, or
`nothing` on a height grid without `length_scale_m`."""
function _vertical_spacing_axis(grid::Grid3D,spec)
    v = spec isa RegularizationSpec ? spec.vertical : spec
    depth = native_depth(grid)
    vertical_coordinate(grid) !== :z_m && return depth ./ v.length_scale_dex
    v.length_scale_m === nothing && return nothing
    depth ./ v.length_scale_m
end

function _vertical_penalty(a,axis,typ)
    typ == 0 && return 0.0
    typ == 2 && return _mean_square(a .- sum(a,dims=1)./size(a,1))
    typ == 3 && return _mean_square(a)
    axis === nothing && throw(ArgumentError(
        "vertical regularization types 1 and 4 on a height grid need regularization.vertical.length_scale_m"))
    size(a,1) >= 2 || return 0.0
    spacing = reshape(diff(axis),:,1,1)
    slope = diff(a,dims=1) ./ spacing
    typ == 1 && return _mean_square(slope)
    size(a,1) >= 3 || return 0.0
    centers = (axis[1:end-1] .+ axis[2:end]) ./ 2
    _mean_square(diff(slope,dims=1) ./ reshape(diff(centers),:,1,1))
end

function _horizontal_penalty(a,dx,dy,order,period=Inf)
    gx = _shortest.(diff(a,dims=2),period) ./ dx; gy = _shortest.(diff(a,dims=3),period) ./ dy
    order == 1 && return _mean_square(gx)+_mean_square(gy)
    _mean_square(diff(gx,dims=2)./dx)+_mean_square(diff(gy,dims=3)./dy)
end

"""Return total and per-parameter regularization on the recovered atmosphere."""
function regularization_penalty(atmosphere::Atmosphere3D,spec::RegularizationSpec,dx_m::Real,dy_m::Real)
    dx_m > 0 && dy_m > 0 || throw(ArgumentError("dx_m and dy_m must be positive"))
    terms = Dict{Symbol,Float64}()
    for (variable,typ,weight) in _vertical_terms(spec)
        _skip_vertical_term(variable,typ,weight) && continue
        a = _vertical_values!(_atmospheric_variable(atmosphere,variable),variable,typ)
        scale = get(spec.scales,variable,one(eltype(a)))
        penalty = if variable === :pgas_boundary && typ == 1
            _mean_square(a./scale .- 1) # STiC-style boundary enhancement relative to its reference scale
        else
            _vertical_penalty(a./scale,_vertical_spacing_axis(atmosphere.grid,spec),typ)
        end
        terms[variable] = get(terms,variable,0.0)+weight*penalty
    end
    for (variable,weight) in spec.horizontal
        a = _atmospheric_variable(atmosphere,variable)
        scale = get(spec.scales,variable,one(eltype(a)))
        terms[variable] = get(terms,variable,0.0)+weight*_horizontal_penalty(a./scale,dx_m,dy_m,spec.horizontal_order,
            _difference_period(variable,scale))
    end
    (total=sum(values(terms);init=0.0),terms=terms)
end
