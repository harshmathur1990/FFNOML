const VALID_STOKES = (:I, :Q, :U, :V)

const VERTICAL_KINDS = (:z_m, :log10tau500, :log10m)

"""Unit of a vertical coordinate kind, for messages and file attributes."""
vertical_unit(kind::Symbol) = kind === :z_m ? "m" : kind === :log10tau500 ? "dex" : kind === :log10m ? "dex of kg m^-2" :
    throw(ArgumentError("unknown vertical coordinate kind :$kind; expected one of $(VERTICAL_KINDS)"))

"""Native vertical coordinate of a grid, stored top first (index 1 is the top).

`:z_m` is geometrical height in metres, positive upward, so its values strictly
decrease; `:log10tau500` is log10 of the 500 nm optical depth and `:log10m` log10
of the column mass [kg m^-2], so their values strictly increase. Inputs in the other order are reversed, together with every
field, by the readers that hold those fields; this type never reorders.
"""
struct VerticalAxis{T<:AbstractFloat}
    kind::Symbol
    values::Vector{T}
    function VerticalAxis(kind::Symbol, values::AbstractVector{T}) where {T<:AbstractFloat}
        unit = vertical_unit(kind)
        length(values) >= 2 || throw(ArgumentError("vertical axis :$kind needs at least two levels"))
        all(isfinite, values) || throw(ArgumentError("vertical axis :$kind [$unit] must be finite"))
        d = diff(values)
        if kind === :z_m
            all(<(zero(T)), d) || throw(ArgumentError(
                "height axis [m] must strictly decrease (top first); reverse the axis and every field together, or read through read_inversion_inputs, which normalizes"))
        else
            all(>(zero(T)), d) || throw(ArgumentError(
                "$kind axis [$unit] must strictly increase (top first); reverse the axis and every field together, or read through read_inversion_inputs, which normalizes"))
        end
        new{T}(kind, collect(values))
    end
end

"""
A view (docs/views.md): `mu` = cos θ, `azimuth_deg` = φ from +x toward +y, `geometry` :plane_parallel
(vertical columns, path dz/μ) or :inclined (rays x = ξ + t_x (z − z_ref), y = η + t_y (z − z_ref) through each ray
origin (ξ, η), t = tan θ (cos φ, sin φ), z_ref = 0). The atmosphere itself is always vertical columns (the default
view, μ = 1); an atmosphere with another view holds the rays of that view, sampled from the columns by
`MultiViewSynthesizer`.
"""
struct ViewGeometry
    mu::Float64
    azimuth_deg::Float64
    geometry::Symbol
    function ViewGeometry(mu::Real, azimuth_deg::Real, geometry::Symbol)
        isfinite(mu) && 0 < mu <= 1 || throw(ArgumentError("view mu must be in (0, 1], got $mu"))
        isfinite(azimuth_deg) || throw(ArgumentError("view azimuth_deg must be finite"))
        geometry in (:plane_parallel, :inclined) || throw(ArgumentError(
            "view geometry must be :plane_parallel or :inclined, got :$geometry"))
        new(Float64(mu), Float64(azimuth_deg), geometry)
    end
end
ViewGeometry(; mu=1.0, azimuth_deg=0.0, geometry=:plane_parallel) = ViewGeometry(mu, azimuth_deg, Symbol(geometry))

"""True for μ = 1: no projection, no path factor, no shear (either geometry)."""
is_vertical(v::ViewGeometry) = v.mu == 1.0
"""True when the rays are slanted through the cube (inclined geometry, μ < 1)."""
is_slanted(v::ViewGeometry) = v.geometry === :inclined && !is_vertical(v)
"""Direction to the observer n = (sin θ cos φ, sin θ sin φ, μ)."""
view_direction(v::ViewGeometry) = (s = sqrt(1 - v.mu^2); (s * cosd(v.azimuth_deg), s * sind(v.azimuth_deg), v.mu))
"""Slant vector t = tan θ (cos φ, sin φ) of the rays; (0, 0) unless `is_slanted`."""
slant(v::ViewGeometry) = is_slanted(v) ? (s = sqrt(1 - v.mu^2) / v.mu; (s * cosd(v.azimuth_deg), s * sind(v.azimuth_deg))) :
    (0.0, 0.0)
Base.:(==)(a::ViewGeometry, b::ViewGeometry) = a.mu == b.mu && a.azimuth_deg == b.azimuth_deg && a.geometry === b.geometry

"""The frame of an observer whose direction differs from column to column (a spherical run's reference observer,
`_reference_frame`): n toward the observer and the image axes e1, e2 at each column's photosphere, in the local box basis,
their components as (1, nx, ny) arrays so that they broadcast over the fields; `log10mu`, log₁₀ of n's vertical component μ
(at least `NODE_MU_FLOOR`), the shift between a depth along the line of sight and the column's own; `reference`, whose."""
struct ColumnFrame
    n::NTuple{3,Array{Float64,3}}
    e1::NTuple{3,Array{Float64,3}}
    e2::NTuple{3,Array{Float64,3}}
    log10mu::Matrix{Float64}
    reference::String
end
const ObserverFrame=Union{ViewGeometry,ColumnFrame}
"""The part of a frame on the columns (`xrange`, `yrange`)."""
tile_frame(v::ViewGeometry,xrange,yrange)=v
function tile_frame(f::ColumnFrame,xrange,yrange)
    cut(u)=map(a->a[:,xrange,yrange],u)
    ColumnFrame(cut(f.n),cut(f.e1),cut(f.e2),f.log10mu[xrange,yrange],f.reference)
end

"""Three-dimensional inversion grid: a native vertical axis plus horizontal pixel
coordinates. x and y must be finite and strictly increasing (one point allowed).
`view` is the direction the columns run along (default: vertical): the Doppler shift and the path of their formal
solution. `frame` is the observer's: the main view (`[observation] view`), whose line of sight and sky axes the
velocity and field controls, their regularization and the outputs use (`observer_axes`); by default `view`, and per column
(`ColumnFrame`) in a spherical run."""
struct Grid3D{T<:AbstractFloat}
    vertical::VerticalAxis{T}
    x::Vector{T}
    y::Vector{T}
    view::ViewGeometry
    frame::ObserverFrame
    function Grid3D(vertical::VerticalAxis{T}, x::AbstractVector{T}, y::AbstractVector{T},
                    view::ViewGeometry=ViewGeometry(), frame::ObserverFrame=view) where {T<:AbstractFloat}
        length(x) >= 1 && length(y) >= 1 || throw(ArgumentError("x and y cannot be empty"))
        all(isfinite, x) && all(isfinite, y) || throw(ArgumentError("grid values must be finite"))
        all(>(zero(T)), diff(x)) || throw(ArgumentError("x must be strictly increasing; decreasing horizontal axes are not normalized"))
        all(>(zero(T)), diff(y)) || throw(ArgumentError("y must be strictly increasing; decreasing horizontal axes are not normalized"))
        frame isa ColumnFrame && size(frame.log10mu) != (length(x), length(y)) && throw(DimensionMismatch(
            "the observer's frame has $(size(frame.log10mu)) columns, the grid $((length(x), length(y)))"))
        new{T}(vertical, collect(x), collect(y), view, frame)
    end
end

"""Legacy constructor: a log10tau500 axis, which must already be top first (increasing)."""
Grid3D(log_tau500::AbstractVector{T}, x::AbstractVector{T}, y::AbstractVector{T}) where {T<:AbstractFloat} =
    Grid3D(VerticalAxis(:log10tau500, log_tau500), x, y)

"""Kind of the grid's native vertical coordinate (`:z_m`, `:log10tau500` or `:log10m`)."""
vertical_coordinate(grid::Grid3D) = grid.vertical.kind
"""Values of the native vertical coordinate, top first, in its own unit."""
native_depth(grid::Grid3D) = grid.vertical.values
"""Number of vertical levels."""
nlevels(grid::Grid3D) = length(grid.vertical.values)

function _axis_of_kind(grid::Grid3D, kind::Symbol, name)
    actual = vertical_coordinate(grid)
    actual === kind || throw(ArgumentError(
        "$name requested, but the grid's native vertical coordinate is :$actual [$(vertical_unit(actual))]"))
    native_depth(grid)
end
"""The native log10tau500 axis [dex]; throws on a height grid."""
log_tau500_axis(grid::Grid3D) = _axis_of_kind(grid, :log10tau500, "log10tau500 axis [dex]")
"""The native height axis [m]; throws on an optical-depth grid."""
z_axis(grid::Grid3D) = _axis_of_kind(grid, :z_m, "height axis [m]")
"""The native log10 column-mass axis [dex of kg m^-2]; throws on any other grid."""
log10m_axis(grid::Grid3D) = _axis_of_kind(grid, :log10m, "log10m axis [dex of kg m^-2]")

struct MagneticField3D{T<:AbstractFloat,A<:AbstractArray{T,3}}
    Bx::A
    By::A
    Bz::A
    function MagneticField3D(Bx::A, By::A, Bz::A) where {T<:AbstractFloat,A<:AbstractArray{T,3}}
        size(Bx) == size(By) == size(Bz) || throw(DimensionMismatch("Bx, By and Bz shapes differ"))
        all(isfinite, Bx) && all(isfinite, By) && all(isfinite, Bz) || throw(ArgumentError("B must be finite"))
        new{T,A}(Bx, By, Bz)
    end
end

"""Atmosphere arrays use `(nz,nx,ny)`, vertical index 1 at the top. SI units: K, m/s, Pa, kg/m^3, m^-3, m, tesla.

`z` (m) and `logtau500` are full 3-D coordinate fields. The one matching the
grid's native axis equals that axis broadcast over columns (see
`check_coordinate_consistency`); the other is derived and may vary by column. On a native column-mass grid
both are derived; the axis itself is the only record of m.
`chi500` (m^-1) is the equilibrium's extinction per length at 5000 A that defines `logtau500`; with a native
log-tau grid, synthesis integrates the optical depth on that grid with it, and on a native column-mass grid
with `rho` (`formal_column!`).
"""
mutable struct Atmosphere3D{T<:AbstractFloat,A<:AbstractArray{T,3},BM}
    grid::Grid3D{T}
    temperature::A
    vx::A
    vy::A
    vz::A
    vturb::A
    magnetic_field::BM
    pgas::Union{Nothing,A}
    rho::Union{Nothing,A}
    ne::Union{Nothing,A}
    z::Union{Nothing,A}
    logtau500::Union{Nothing,A}
    chi500::Union{Nothing,A}
    h_neutral::Union{Nothing,A}   # a given atmosphere's neutral hydrogen and protons (m^-3): the continuum and broadening use them
    h_proton::Union{Nothing,A}
    column_heights::Bool
    delta_logrho::Union{Nothing,A}  # q = log₁₀(ρ/ρ_ref) of a `[density] correction = "delta_logrho"` run (the control), else nothing
end

function Atmosphere3D(grid::Grid3D{T}, temperature::A, vx::A, vy::A, vz::A, vturb::A;
                      magnetic_field=nothing, pgas=nothing, rho=nothing, ne=nothing, z=nothing,
                      logtau500=nothing, chi500=nothing, h_neutral=nothing, h_proton=nothing, column_heights::Bool=false,
                      delta_logrho=nothing) where {T<:AbstractFloat,A<:AbstractArray{T,3}}
    expected = (nlevels(grid), length(grid.x), length(grid.y))
    for (name, value) in ((:temperature,temperature),(:vx,vx),(:vy,vy),(:vz,vz),(:vturb,vturb))
        size(value) == expected || throw(DimensionMismatch("$name has size $(size(value)); expected $expected"))
        all(isfinite, value) || throw(ArgumentError("$name must be finite"))
    end
    minimum(temperature) > 0 || throw(ArgumentError("temperature must be positive"))
    magnetic_field === nothing || size(magnetic_field.Bx) == expected || throw(DimensionMismatch("magnetic field shape differs from grid"))
    for (name, value) in ((:pgas,pgas),(:rho,rho),(:ne,ne),(:z,z),(:logtau500,logtau500),(:chi500,chi500),(:h_neutral,h_neutral),(:h_proton,h_proton),
            (:delta_logrho,delta_logrho))
        value === nothing && continue
        size(value) == expected || throw(DimensionMismatch("$name shape differs from grid"))
        all(isfinite, value) || throw(ArgumentError("$name must be finite"))
    end
    Atmosphere3D{T,A,typeof(magnetic_field)}(grid, temperature, vx, vy, vz, vturb, magnetic_field, pgas, rho, ne, z, logtau500, chi500, h_neutral, h_proton, column_heights,
        delta_logrho)
end

"""The density correction q = log₁₀(ρ/ρ_ref) of an atmosphere (or of a tangent or cotangent of one); an error when it has
none (no `[density] correction = "delta_logrho"`)."""
function _density_correction_field(x)
    q=x.delta_logrho
    q===nothing && throw(ArgumentError("delta_logrho needs [density] correction = \"delta_logrho\" (the atmosphere has no density correction)"))
    q
end

"""Throw unless the 3-D coordinate field of the native kind (`z` for a height
grid, `logtau500` for an optical-depth grid) is absent or equals the native axis
broadcast over every column. A column-mass grid has no such field."""
function check_coordinate_consistency(atmosphere::Atmosphere3D)
    grid = atmosphere.grid; kind = vertical_coordinate(grid); axis = native_depth(grid)
    if atmosphere.column_heights
        kind === :z_m || throw(ArgumentError("column heights require a height axis"))
        atmosphere.z === nothing && throw(ArgumentError("column heights require z"))
        all(isfinite,atmosphere.z) && all(<(0),diff(atmosphere.z;dims=1)) ||
            throw(ArgumentError("column heights must be finite and strictly decreasing in each column"))
        return true
    end
    kind === :log10m && return true
    field = kind === :z_m ? atmosphere.z : atmosphere.logtau500
    field === nothing && return true
    for k in axes(field,1)
        all(==(axis[k]), @view field[k,:,:]) || throw(ArgumentError(
            "native $(kind) field differs from the grid axis at level $k; the native coordinate cannot vary by column"))
    end
    true
end

struct StokesSet
    components::Tuple{Vararg{Symbol}}
    function StokesSet(components::Tuple{Vararg{Symbol}})
        isempty(components) && throw(ArgumentError("at least one Stokes component is required"))
        all(c -> c in VALID_STOKES, components) || throw(ArgumentError("valid Stokes components are I,Q,U,V"))
        length(unique(components)) == length(components) || throw(ArgumentError("duplicate Stokes component"))
        order = map(c -> something(findfirst(==(c), VALID_STOKES), 0), components)
        issorted(order) || throw(ArgumentError("Stokes components must follow I,Q,U,V order"))
        new(components)
    end
end
StokesSet(component::Symbol) = StokesSet((component,))

struct SpectralCube{T<:AbstractFloat,A<:AbstractArray{T,4}}
    data::A
    wavelength_m::Vector{T}
    stokes::StokesSet
    function SpectralCube(data::A, wavelength_m::AbstractVector{T}, stokes::StokesSet) where {T<:AbstractFloat,A<:AbstractArray{T,4}}
        size(data,1) == length(wavelength_m) || throw(DimensionMismatch("wavelength axis mismatch"))
        size(data,2) == length(stokes.components) || throw(DimensionMismatch("Stokes axis mismatch"))
        all(isfinite, data) && all(isfinite, wavelength_m) || throw(ArgumentError("spectral cube must be finite"))
        new{T,A}(data, collect(wavelength_m), stokes)
    end
end

struct ObservationCube{T<:AbstractFloat,A<:AbstractArray{T,4}}
    spectrum::SpectralCube{T,A}
    sigma::A
    inversion_weights::A
    function ObservationCube(spectrum::SpectralCube{T,A}, sigma::A, inversion_weights::A) where {T<:AbstractFloat,A<:AbstractArray{T,4}}
        size(sigma) == size(inversion_weights) == size(spectrum.data) || throw(DimensionMismatch("observation arrays differ"))
        all(>(zero(T)), sigma) || throw(ArgumentError("sigma must be positive"))
        all(>=(zero(T)), inversion_weights) || throw(ArgumentError("inversion weights must be non-negative"))
        new{T,A}(spectrum, sigma, inversion_weights)
    end
end
ObservationCube(spectrum::SpectralCube{T,A}, sigma::A) where {T<:AbstractFloat,A<:AbstractArray{T,4}} = ObservationCube(spectrum,sigma,ones(T,size(sigma)))

Base.@kwdef struct CapabilityManifest
    prd::Bool = false
    stokes::Tuple{Vararg{Symbol}} = (:I,)
    schema_version::VersionNumber = v"1.0.0"
end
