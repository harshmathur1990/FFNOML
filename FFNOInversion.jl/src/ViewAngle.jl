"""
Views: the line-of-sight velocity and the slanted path length of a ray atmosphere, the per-level shift of the rays of an
inclined view, and the view attributes of the outputs.

Every function here is the identity, or reads the same array as before, for a vertical view (μ = 1), so the normal
view is the vertical code path bit for bit.
"""

const VIEW_Z_REF_M = 0.0              # ray origin: x = ξ + t_x (z − z_ref); the run's height origin (HSEMHS gauge)
const VIEW_DOPPLER_SIGN = "positive v_los toward the observer: line centre at lambda0*(1 - v_los/c), blue shift"

"""Line-of-sight velocity n·v at point (k, x, y); exactly `vz` for a vertical view."""
@inline function los_velocity(atmosphere, k, x, y)
    v = atmosphere.grid.view
    is_vertical(v) && return atmosphere.vz[k, x, y]
    n = view_direction(v)
    oftype(atmosphere.vz[k, x, y], n[1] * atmosphere.vx[k, x, y] + n[2] * atmosphere.vy[k, x, y] + n[3] * atmosphere.vz[k, x, y])
end

"""n·v on the whole grid (a new array; `vz` itself is returned for a vertical view, not a copy)."""
function los_velocity_field(atmosphere)
    v = atmosphere.grid.view
    is_vertical(v) && return atmosphere.vz
    n = view_direction(v)
    eltype(atmosphere.vz).(n[1] .* atmosphere.vx .+ n[2] .* atmosphere.vy .+ n[3] .* atmosphere.vz)
end

"""Adjoint of `los_velocity`: adds `value` = ∂/∂v_los at (k, x, y) to the velocity cotangents of `bar`."""
@inline function add_los_cotangent!(bar, atmosphere, k, x, y, value)
    v = atmosphere.grid.view
    if is_vertical(v)
        bar.vz[k, x, y] += value
    else
        n = view_direction(v)
        bar.vx[k, x, y] += n[1] * value; bar.vy[k, x, y] += n[2] * value; bar.vz[k, x, y] += n[3] * value
    end
    bar
end

"""Path-length factor 1/μ of the geometric (native-z) formal solution; 1 for a vertical view."""
path_factor(v::ViewGeometry) = is_vertical(v) ? 1.0 : 1 / v.mu

"""File attributes recording the view (design §8)."""
function view_attributes(v::ViewGeometry, columns::AbstractString)
    t = slant(v)
    Dict{String,Any}("view_mu" => v.mu, "view_azimuth_deg" => v.azimuth_deg, "view_geometry" => String(v.geometry),
        "view_tx" => t[1], "view_ty" => t[2], "view_z_ref_m" => VIEW_Z_REF_M, "view_doppler_sign" => VIEW_DOPPLER_SIGN,
        "view_columns" => columns)
end

# ---------------------------------------------------------------------------------------------------------------------
# Per-level shift of the rays of an inclined view
# ---------------------------------------------------------------------------------------------------------------------

"""
Per-level shift of a periodic bilinear shear: level k is read at the fractional cell offset
s·(t_x (z_k − z_ref)/dx, t_y (z_k − z_ref)/dy), HSEMHS `ViewTau.shear_levels` convention:
    out[k, i, j] = A(k, i − 1 + f_x, j − 1 + f_y)   (0-based fractional indices, periodic).
s = +1 maps Cartesian values to the rays (ray (ξ, η) at height z sits at ξ + t z); s = −1 maps back.
The four weights of a level are the same for every cell, so they are computed once.
"""
struct ShearPlan
    i0::Vector{Int}
    j0::Vector{Int}
    wx::Vector{Float64}
    wy::Vector{Float64}
end

function ShearPlan(z::AbstractVector, dx::Real, dy::Real, t::NTuple{2,Float64}, s::Real)
    nz = length(z); i0 = zeros(Int, nz); j0 = zeros(Int, nz); wx = zeros(nz); wy = zeros(nz)
    for k in 1:nz
        fx = s * t[1] * (z[k] - VIEW_Z_REF_M) / dx; fy = s * t[2] * (z[k] - VIEW_Z_REF_M) / dy
        i0[k] = floor(Int, fx); j0[k] = floor(Int, fy); wx[k] = fx - i0[k]; wy[k] = fy - j0[k]
    end
    ShearPlan(i0, j0, wx, wy)
end

"""Horizontal travel of the rays of `grid.view` over the heights `z` [m] and whether it exceeds the box (repeated
periodic wraps)."""
function view_travel(grid::Grid3D, z::AbstractVector)
    t = slant(grid.view); span = maximum(z) - minimum(z)
    travel = span * hypot(t...)
    lx = length(grid.x) * (length(grid.x) > 1 ? grid.x[2] - grid.x[1] : 0.0)
    ly = length(grid.y) * (length(grid.y) > 1 ? grid.y[2] - grid.y[1] : 0.0)
    wraps = abs(t[1]) * span > lx || abs(t[2]) * span > ly
    (travel_m = travel, wraps = wraps)
end

"""Warn (once per call) when the rays travel more than a box length over `z`, whatever μ (design §7)."""
function warn_view_travel(grid::Grid3D, z::AbstractVector, label)
    is_slanted(grid.view) || return nothing
    tr = view_travel(grid, z)
    tr.wraps && @warn "inclined view: $label rays travel $(round(tr.travel_m / 1e3; digits=1)) km horizontally, more " *
        "than the box: the periodic shear wraps them around more than once" maxlog=1
    grid.view.mu < 0.2 && @warn "inclined view at mu = $(grid.view.mu) < 0.2: rays are nearly horizontal" maxlog=1
    nothing
end
