"""
Solar geometry of the spherical formal solution (docs/views.md).

Frames follow SunPy: heliographic Stonyhurst (HGS: Sun centre, +Z north, +X the Sun–Earth line projected on the
equator), heliocentric Cartesian (HCC: +Z toward the observer, +Y projected north, +X west) and helioprojective (HPC:
Tx west, Ty north, seen from the observer). Points on the Sun and ray directions are kept in HGS Cartesian [m]; HCC and
HPC are only the observer's description. The atmosphere box is placed on the sphere with the stereographic projection
(FITS WCS `STG`) about its centre. Everything here is pure geometry: no atmosphere, no interpolation.
"""

const SOLAR_RADIUS_M = 6.957e8          # SunPy rsun (IAU 2015 nominal)
const ASTRONOMICAL_UNIT_M = 1.495978707e11
const ARCSEC = pi / (180 * 3600)
const POLE_REFUSAL_RAD = 1e-9           # HPC-given box centres this close to a pole have no defined orientation
const SAMPLE_MERGE_M = 1e-6             # ray samples closer than this along the ray are one sample

const Vec3 = NTuple{3,Float64}
@inline _dot(a::Vec3, b::Vec3) = a[1] * b[1] + a[2] * b[2] + a[3] * b[3]
@inline _cross(a::Vec3, b::Vec3) = (a[2] * b[3] - a[3] * b[2], a[3] * b[1] - a[1] * b[3], a[1] * b[2] - a[2] * b[1])
@inline _norm(a::Vec3) = sqrt(_dot(a, a))
@inline _scale(s, a::Vec3) = (s * a[1], s * a[2], s * a[3])
@inline _add(a::Vec3, b::Vec3) = (a[1] + b[1], a[2] + b[2], a[3] + b[3])
@inline _sub(a::Vec3, b::Vec3) = (a[1] - b[1], a[2] - b[2], a[3] - b[3])
@inline _unit(a::Vec3) = _scale(1 / _norm(a), a)
"""Angle between two vectors, accurate at small angles."""
@inline _angle(a::Vec3, b::Vec3) = atan(_norm(_cross(a, b)), _dot(a, b))

"""Unit vector of (lon, lat) [rad] on a sphere: (cos lat cos lon, cos lat sin lon, sin lat)."""
@inline sphere_vector(lon, lat) = (cos(lat) * cos(lon), cos(lat) * sin(lon), sin(lat))
"""(lon, lat) [rad] of a vector; lon in (−π, π]."""
@inline sphere_angles(v::Vec3) = (atan(v[2], v[1]), atan(v[3], hypot(v[1], v[2])))
"""Local west (increasing longitude) and north at longitude `lon` and the unit vector `c`; defined at the poles too."""
@inline function west_north(lon, c::Vec3)
    w = (-sin(lon), cos(lon), 0.0)
    w, _cross(c, w)
end

# ---------------------------------------------------------------------------------------------------------------------
# Observer, HGS, HCC, HPC
# ---------------------------------------------------------------------------------------------------------------------

"""The observer in HGS: longitude and latitude [rad] and distance from Sun centre [m]."""
struct SolarObserver
    lon::Float64
    lat::Float64
    distance_m::Float64
    # HCC axes in HGS Cartesian: x̂ west, ŷ projected north, ẑ toward the observer
    x::Vec3
    y::Vec3
    z::Vec3
    function SolarObserver(lon::Real, lat::Real, distance_m::Real)
        distance_m > 0 && isfinite(distance_m) || throw(ArgumentError("observer distance must be positive"))
        abs(lat) <= pi / 2 || throw(ArgumentError("observer latitude must be within ±90°"))
        z = sphere_vector(lon, lat); x, y = west_north(lon, z)
        new(lon, lat, distance_m, x, y, z)
    end
end
SolarObserver(; lon_deg::Real=0.0, lat_deg::Real=0.0, distance_m::Real=ASTRONOMICAL_UNIT_M) =
    SolarObserver(deg2rad(lon_deg), deg2rad(lat_deg), distance_m)

"""HGS Cartesian [m] of (lon, lat) [rad] at radius r [m]."""
hgs_cartesian(lon, lat, r) = _scale(r, sphere_vector(lon, lat))
"""HGS (lon, lat) [rad] and radius [m] of an HGS Cartesian point."""
hgs_spherical(p::Vec3) = (sphere_angles(p)..., _norm(p))

hgs_to_hcc(o::SolarObserver, p::Vec3) = (_dot(o.x, p), _dot(o.y, p), _dot(o.z, p))
hcc_to_hgs(o::SolarObserver, p::Vec3) = _add(_add(_scale(p[1], o.x), _scale(p[2], o.y)), _scale(p[3], o.z))

"""HPC (Tx, Ty) [rad] and distance from the observer [m] of an HCC point (SunPy: Tx = atan2(x, D − z),
Ty = asin(y/d))."""
function hcc_to_hpc(o::SolarObserver, p::Vec3)
    q = (p[1], p[2], o.distance_m - p[3]); d = _norm(q)
    atan(q[1], q[3]), atan(q[2], hypot(q[1], q[3])), d
end
hgs_to_hpc(o::SolarObserver, p::Vec3) = hcc_to_hpc(o, hgs_to_hcc(o, p))

"""Unit direction in HCC from the observer toward HPC (Tx, Ty)."""
@inline hpc_direction(tx, ty) = (cos(ty) * sin(tx), sin(ty), -cos(ty) * cos(tx))

"""
    hpc_to_hgs_surface(o, tx, ty; radius_m=SOLAR_RADIUS_M) -> HGS point or `nothing`

Where the line of sight (Tx, Ty) first meets the sphere of radius `radius_m` (SunPy's near root), or `nothing` when
it misses.
"""
function hpc_to_hgs_surface(o::SolarObserver, tx, ty; radius_m=SOLAR_RADIUS_M)
    r = SolarRay(o, tx, ty)
    r.b < radius_m || return nothing
    ray_point(r, chord_half_length(radius_m, r.b))
end

# ---------------------------------------------------------------------------------------------------------------------
# Rays
# ---------------------------------------------------------------------------------------------------------------------

"""
A straight ray from the observer, written about its closest approach to Sun centre:
P(s) = pca + s n̂, where n̂ points toward the observer (n̂ = −d̂) and s is the distance from the closest approach toward
the observer. b = |pca| is the impact parameter. μ(s) = n̂·r̂ = s/|P(s)|. All vectors are HGS Cartesian. `e1`, `e2`
are the ray's Q/U reference axes, the observer's +Tx and +Ty at the ray (e1 × e2 = n̂).
"""
struct SolarRay
    pca::Vec3
    n::Vec3
    b::Float64
    tx::Float64
    ty::Float64
    e1::Vec3
    e2::Vec3
end

"""The ray of HPC (Tx, Ty) [rad]. The closest approach is formed without cancellation, so that D ≫ R loses no
precision: in HCC, pca = D cos Ty cos Tx (cos Ty sin Tx, sin Ty, ·) with z = D (sin²Ty + cos²Ty sin²Tx)."""
function SolarRay(o::SolarObserver, tx::Real, ty::Real)
    d = hpc_direction(tx, ty); D = o.distance_m; c = D * cos(ty) * cos(tx)
    pca = (c * d[1], c * d[2], D * (sin(ty)^2 + cos(ty)^2 * sin(tx)^2))
    p = hcc_to_hgs(o, pca); n = hcc_to_hgs(o, _scale(-1.0, d))
    # ∂d/∂Tx and ∂d/∂Ty, normalised: the sky axes at the ray
    sx, cx = sincos(tx); sy, cy = sincos(ty)
    SolarRay(p, n, _norm(p), Float64(tx), Float64(ty), hcc_to_hgs(o, (cx, 0.0, sx)), hcc_to_hgs(o, (-sy * sx, cy, sy * cx)))
end

@inline ray_point(r::SolarRay, s) = _add(r.pca, _scale(s, r.n))
@inline ray_radius(r::SolarRay, s) = hypot(r.b, s)
@inline ray_mu(r::SolarRay, s) = s / ray_radius(r, s)
"""Half the chord of the sphere of radius `radius` at impact parameter b: √(radius² − b²), formed as a product."""
@inline chord_half_length(radius, b) = sqrt((radius - b) * (radius + b))

"""
Ray classes (§4.2), with r_b, R, r_t the bottom shell, the photosphere and the top shell:
`:miss` b ≥ r_t (masked), `:deep` b < r_b (I = S at the bottom crossing), `:grazing` r_b ≤ b < R (on-disc; the whole
chord, I = 0 incident), `:off_limb` R ≤ b < r_t (masked, out of scope).
"""
function ray_class(b::Real, r_bottom::Real, rsun::Real, r_top::Real)
    r_bottom < rsun < r_top || throw(ArgumentError("need bottom shell < photosphere < top shell"))
    b >= r_top && return :miss
    b < r_bottom && return :deep
    b < rsun && return :grazing
    :off_limb
end

# ---------------------------------------------------------------------------------------------------------------------
# Samples along a ray (§4.3): recomputed from the ray and the mesh, never stored
# ---------------------------------------------------------------------------------------------------------------------

"""
A reusable sample buffer for one ray. `s` runs from the observer side inward (decreasing). `lower[i]` is the mesh
interval [z_k, z_{k+1}] that holds sample i; `shell[i]` is k when sample i lies exactly on shell k, otherwise 0.
`empty!` keeps the capacity, so no allocation happens once the longest ray has been seen.
"""
struct RaySamples
    s::Vector{Float64}
    lower::Vector{Int}
    shell::Vector{Int}
end
RaySamples() = RaySamples(Float64[], Int[], Int[])
Base.length(w::RaySamples) = length(w.s)
function Base.empty!(w::RaySamples)
    empty!(w.s); empty!(w.lower); empty!(w.shell); w
end

"""The shell radii r_k = R + z_k of an ascending height mesh `z` [m]."""
function shell_radii(z::AbstractVector, rsun::Real=SOLAR_RADIUS_M)
    issorted(z; lt=<=) || throw(ArgumentError("the height mesh must be strictly ascending"))
    length(z) >= 2 || throw(ArgumentError("the height mesh needs at least two heights"))
    z[1] < 0 < z[end] || throw(ArgumentError("the height mesh must bracket the photosphere z = 0"))
    rsun .+ Float64.(z)
end

function _push_sample!(w::RaySamples, s, lower, shell)
    if !isempty(w.s) && abs(w.s[end] - s) < SAMPLE_MERGE_M
        shell > 0 && w.shell[end] == 0 && (w.shell[end] = shell)
        return w
    end
    push!(w.s, s); push!(w.lower, lower); push!(w.shell, shell); w
end

# Subdivides (s0, s1) so that the great-circle distance at z = 0 between consecutive samples is ≤ max_step, then adds
# s1. A ray stays in the plane through Sun centre, where the polar angle of P(s) is ψ = atan(s, b); the samples are
# uniform in ψ (s = b tan ψ), so every step is exactly R Δψ.
function _push_interval!(w::RaySamples, r::SolarRay, s0, s1, lower, shell1, rsun, max_step)
    ψ0 = atan(s0, r.b); ψ1 = atan(s1, r.b)
    m = r.b > 0 ? max(1, ceil(Int, rsun * abs(ψ1 - ψ0) / max_step)) : 1
    for q in 1:m-1
        _push_sample!(w, r.b * tan(ψ0 + (ψ1 - ψ0) * q / m), lower, 0)
    end
    _push_sample!(w, s1, lower, shell1)
end

"""
    ray_samples!(w, ray, radii; rsun=SOLAR_RADIUS_M, max_step_m) -> w

The samples of an on-disc ray (§4.3): its crossing of every shell, the tangent point for a grazing ray, and
subdivisions so that the horizontal displacement between consecutive samples (great-circle distance at z = 0) does not
exceed `max_step_m`. Coincident samples (closer than 10⁻⁶ m, or a tangent point on a shell) are merged, so consecutive
samples always have Δs > 0. Masked classes give no samples.
"""
function ray_samples!(w::RaySamples, r::SolarRay, radii::AbstractVector; rsun::Real=SOLAR_RADIUS_M, max_step_m::Real)
    max_step_m > 0 || throw(ArgumentError("max_step_m must be positive"))
    empty!(w); nz = length(radii); b = r.b
    class = ray_class(b, radii[1], rsun, radii[end])
    class in (:deep, :grazing) || return w
    # deepest shell the ray crosses (deep: the bottom shell); for grazing rays the shell just below the tangent point
    j = class === :deep ? 0 : searchsortedlast(radii, b)
    _push_sample!(w, chord_half_length(radii[nz], b), nz - 1, nz)
    for k in nz-1:-1:max(j, 1)
        k == j && break
        _push_interval!(w, r, w.s[end], chord_half_length(radii[k], b), k, k, rsun, max_step_m)
    end
    class === :deep && return w
    # grazing: through the tangent point (s = 0, on shell j when b == r_j) and out through the far half
    _push_interval!(w, r, w.s[end], 0.0, j, radii[j] == b ? j : 0, rsun, max_step_m)
    for k in j+1:nz
        _push_interval!(w, r, w.s[end], -chord_half_length(radii[k], b), k - 1, k, rsun, max_step_m)
    end
    w
end

# ---------------------------------------------------------------------------------------------------------------------
# The box on the sphere: stereographic projection about its centre (§3)
# ---------------------------------------------------------------------------------------------------------------------

"""
The atmosphere box on the Sun. Box coordinates (x, y) [m] are measured from the box centre along the box axes at
z = 0; the STG map places them on the sphere, with dx and dy exact at the centre. Cell i (1-based) has its centre at
x = (i − (nx + 1)/2) dx, and likewise for y.
"""
struct SphericalBox
    lon::Float64            # HGS centre [rad]
    lat::Float64
    rotation::Float64       # box +x from local west toward local north [rad]
    rsun_m::Float64
    dx_m::Float64
    dy_m::Float64
    nx::Int
    ny::Int
    c::Vec3                 # centre unit vector
    xc::Vec3                # box axes at the centre
    yc::Vec3
    function SphericalBox(lon::Real, lat::Real; rotation::Real=0.0, rsun_m::Real=SOLAR_RADIUS_M, dx_m::Real,
                          dy_m::Real, nx::Integer, ny::Integer)
        abs(lat) <= pi / 2 || throw(ArgumentError("box latitude must be within ±90°"))
        rsun_m > 0 && dx_m > 0 && dy_m > 0 || throw(ArgumentError("rsun_m, dx_m and dy_m must be positive"))
        nx > 0 && ny > 0 || throw(ArgumentError("nx and ny must be positive"))
        c = sphere_vector(lon, lat); w, n = west_north(lon, c)
        xc = _add(_scale(cos(rotation), w), _scale(sin(rotation), n))
        yc = _add(_scale(-sin(rotation), w), _scale(cos(rotation), n))
        new(lon, lat, rotation, rsun_m, dx_m, dy_m, nx, ny, c, xc, yc)
    end
end

"""
    spherical_box_from_hpc(o, tx, ty; kwargs...) -> SphericalBox

A box centred where the line of sight (Tx, Ty) [rad] meets the photosphere. A centre within 10⁻⁹ rad of a pole is
refused: its longitude, and with it the box orientation, would be arbitrary; give such a box in HGS.
"""
function spherical_box_from_hpc(o::SolarObserver, tx, ty; rsun_m::Real=SOLAR_RADIUS_M, kwargs...)
    p = hpc_to_hgs_surface(o, tx, ty; radius_m=rsun_m)
    p === nothing && throw(ArgumentError("box centre (Tx, Ty) = ($(tx / ARCSEC)″, $(ty / ARCSEC)″) is off the disc"))
    lon, lat, _ = hgs_spherical(p)
    pi / 2 - abs(lat) < POLE_REFUSAL_RAD && throw(ArgumentError(
        "box centre maps to a pole, where its orientation is undefined; give it as center_hgs_deg = [lon, ±90]"))
    SphericalBox(lon, lat; rsun_m, kwargs...)
end

"""Box coordinates [m] of the centre of cell (i, j)."""
cell_center(box::SphericalBox, i, j) = ((i - (box.nx + 1) / 2) * box.dx_m, (j - (box.ny + 1) / 2) * box.dy_m)

@inline _t2(box::SphericalBox, x, y) = (x^2 + y^2) / (4 * box.rsun_m^2)

"""
Unit radial vector at box coordinates (x, y), the stereographic map written without division by √(x² + y²):
r̂ = [(1 − t²) ĉ + (x x̂_c + y ŷ_c)/R] / (1 + t²), t² = (x² + y²)/(4R²).
"""
function box_direction(box::SphericalBox, x, y)
    t2 = _t2(box, x, y); R = box.rsun_m
    _scale(1 / (1 + t2), _add(_scale(1 - t2, box.c), _add(_scale(x / R, box.xc), _scale(y / R, box.yc))))
end
"""HGS point [m] at box coordinates (x, y) and height z."""
box_point(box::SphericalBox, x, y, z) = _scale(box.rsun_m + z, box_direction(box, x, y))

"""Box coordinates (x, y, z) [m] of an HGS point (the inverse map; singular only at the antipode of the centre)."""
function box_coordinates(box::SphericalBox, p::Vec3)
    r = _norm(p); u = _scale(1 / r, p); q = 1 + _dot(u, box.c)
    2box.rsun_m * _dot(u, box.xc) / q, 2box.rsun_m * _dot(u, box.yc) / q, r - box.rsun_m
end

"""Local scale at z = 0: |∂r̂/∂x| R = |∂r̂/∂y| R = 1/(1 + t²). dx_phys = dx (1 + z/R) × this."""
box_scale(box::SphericalBox, x, y) = 1 / (1 + _t2(box, x, y))
"""Geometric distortion 1 − 1/(1 + t²) at box coordinates (x, y)."""
stg_distortion(box::SphericalBox, x, y) = (t2 = _t2(box, x, y); t2 / (1 + t2))

"""
Local box basis (x̂, ŷ, r̂) at box coordinates (x, y): x̂ and ŷ are ∂r̂/∂x and ∂r̂/∂y, normalised by their exact
length 1/(R(1 + t²)), so the basis is orthonormal and right-handed (x̂ × ŷ = r̂) wherever the map is defined.
"""
function box_basis(box::SphericalBox, x, y)
    R = box.rsun_m; t2 = _t2(box, x, y); g = 1 + t2
    rhat = box_direction(box, x, y)
    # ∂r̂/∂x = [−x/(2R²) ĉ + x̂_c/R]/g − r̂ x/(2R² g); times R g
    xhat = _sub(_add(_scale(-x / (2R), box.c), box.xc), _scale(x / (2R), rhat))
    yhat = _sub(_add(_scale(-y / (2R), box.c), box.yc), _scale(y / (2R), rhat))
    xhat, yhat, rhat
end
"""∂r̂/∂x and ∂r̂/∂y [1/m] themselves (for the scale identities)."""
function box_direction_derivatives(box::SphericalBox, x, y)
    xhat, yhat, _ = box_basis(box, x, y); s = box_scale(box, x, y) / box.rsun_m
    _scale(s, xhat), _scale(s, yhat)
end

"""
FITS WCS of the box grid, `HGLN-STG / HGLT-STG` (§3). The pixel-to-plane map is a CD matrix that scales the cells
first and then rotates them: CD = (180/π)/R · Rot(ϱ) · diag(dx, dy) [deg]. (`CDELT` with a PC rotation would shear
cells when dx ≠ dy.) LONPOLE = 180 is written explicitly, because the FITS default is 0 at an exact pole.
"""
function box_wcs_header(box::SphericalBox)
    k = rad2deg(1.0) / box.rsun_m; c = cos(box.rotation); s = sin(box.rotation)
    Dict{String,Any}("CTYPE1" => "HGLN-STG", "CTYPE2" => "HGLT-STG", "CUNIT1" => "deg", "CUNIT2" => "deg",
        "CRPIX1" => (box.nx + 1) / 2, "CRPIX2" => (box.ny + 1) / 2,
        "CRVAL1" => rad2deg(box.lon), "CRVAL2" => rad2deg(box.lat), "LONPOLE" => 180.0,
        "CD1_1" => k * c * box.dx_m, "CD1_2" => -k * s * box.dy_m,
        "CD2_1" => k * s * box.dx_m, "CD2_2" => k * c * box.dy_m, "RSUN_REF" => box.rsun_m)
end

# ---------------------------------------------------------------------------------------------------------------------
# Zenithal FITS WCS: TAN (detectors, HPC) and STG (the box, HGS)
# ---------------------------------------------------------------------------------------------------------------------

"""
A zenithal celestial FITS WCS with LONPOLE = 180: `TAN` (detector pointing, HPLN/HPLT) or `STG` (the box,
HGLN/HGLT). `cd` maps 1-based pixel offsets from CRPIX to intermediate coordinates [rad].
"""
struct ZenithalWCS
    projection::Symbol      # :TAN or :STG
    frame::Symbol           # :hpc or :hgs
    crpix::NTuple{2,Float64}
    crval::NTuple{2,Float64}  # [rad]
    cd::NTuple{4,Float64}     # CD1_1, CD1_2, CD2_1, CD2_2 [rad/pixel]
    c::Vec3
    e_lon::Vec3
    e_lat::Vec3
end

const _WCS_UNITS = Dict("deg" => pi / 180, "arcsec" => ARCSEC, "arcmin" => pi / (180 * 60), "rad" => 1.0)
_header_value(h, key, default) = haskey(h, key) ? h[key] : default
function _header_unit(h, i)
    u = strip(String(_header_value(h, "CUNIT$i", "deg")))
    haskey(_WCS_UNITS, u) || throw(ArgumentError("unsupported CUNIT$i = $u"))
    _WCS_UNITS[u]
end

"""
    ZenithalWCS(header)

Reads CTYPE, CUNIT, CRPIX, CRVAL and the linear transformation as FITS defines it: a CD matrix, else `PCi_j` with
`CDELTi`, else `CROTA2` with `CDELTi`. Only LONPOLE = 180 is supported, and distortion keywords are refused.
"""
function ZenithalWCS(h::AbstractDict)
    t1 = strip(String(h["CTYPE1"])); t2 = strip(String(h["CTYPE2"]))
    frame, projection = if (t1, t2) == ("HPLN-TAN", "HPLT-TAN"); (:hpc, :TAN)
    elseif (t1, t2) == ("HPLN-STG", "HPLT-STG"); (:hpc, :STG)
    elseif (t1, t2) == ("HGLN-STG", "HGLT-STG"); (:hgs, :STG)
    elseif (t1, t2) == ("HGLN-TAN", "HGLT-TAN"); (:hgs, :TAN)
    else throw(ArgumentError("unsupported CTYPE ($t1, $t2): need HPLN/HPLT or HGLN/HGLT with TAN or STG"))
    end
    any(k -> occursin(r"^(PV\d|A_|B_|AP_|BP_|DP\d|DQ\d)", k), keys(h)) &&
        throw(ArgumentError("WCS distortion keywords (SIP, PVi_m, DPj) are not supported"))
    Float64(_header_value(h, "LONPOLE", 180.0)) == 180 || throw(ArgumentError("only LONPOLE = 180 is supported"))
    u1 = _header_unit(h, 1); u2 = _header_unit(h, 2)
    cd = if any(k -> occursin(r"^CD\d_\d$", k), keys(h))
        (Float64(_header_value(h, "CD1_1", 0.0)) * u1, Float64(_header_value(h, "CD1_2", 0.0)) * u1,
         Float64(_header_value(h, "CD2_1", 0.0)) * u2, Float64(_header_value(h, "CD2_2", 0.0)) * u2)
    else
        s1 = Float64(_header_value(h, "CDELT1", 1.0)) * u1; s2 = Float64(_header_value(h, "CDELT2", 1.0)) * u2
        if any(k -> occursin(r"^PC\d_\d$", k), keys(h))
            (s1 * Float64(_header_value(h, "PC1_1", 1.0)), s1 * Float64(_header_value(h, "PC1_2", 0.0)),
             s2 * Float64(_header_value(h, "PC2_1", 0.0)), s2 * Float64(_header_value(h, "PC2_2", 1.0)))
        else
            ρ = deg2rad(Float64(_header_value(h, "CROTA2", 0.0)))
            (s1 * cos(ρ), -s2 * sin(ρ), s1 * sin(ρ), s2 * cos(ρ))
        end
    end
    det = cd[1] * cd[4] - cd[2] * cd[3]
    det != 0 && all(isfinite, cd) || throw(ArgumentError("singular WCS linear transformation"))
    crval = (Float64(h["CRVAL1"]) * u1, Float64(h["CRVAL2"]) * u2)
    c = sphere_vector(crval...); e_lon, e_lat = west_north(crval[1], c)
    ZenithalWCS(projection, frame, (Float64(h["CRPIX1"]), Float64(h["CRPIX2"])), crval, cd, c, e_lon, e_lat)
end

"""Intermediate coordinates (ξ, η) [rad] → unit vector on the WCS sphere."""
function _deproject(w::ZenithalWCS, ξ, η)
    if w.projection === :TAN
        _unit(_add(w.c, _add(_scale(ξ, w.e_lon), _scale(η, w.e_lat))))
    else
        t2 = (ξ^2 + η^2) / 4
        _scale(1 / (1 + t2), _add(_scale(1 - t2, w.c), _add(_scale(ξ, w.e_lon), _scale(η, w.e_lat))))
    end
end
"""Unit vector on the WCS sphere → intermediate coordinates (ξ, η) [rad]."""
function _project(w::ZenithalWCS, v::Vec3)
    q = _dot(v, w.c)
    if w.projection === :TAN
        q > 0 || throw(DomainError(q, "point on the far hemisphere of a TAN projection"))
        _dot(v, w.e_lon) / q, _dot(v, w.e_lat) / q
    else
        2_dot(v, w.e_lon) / (1 + q), 2_dot(v, w.e_lat) / (1 + q)
    end
end

"""World (lon, lat) [rad] of 1-based pixel (p1, p2): (Tx, Ty) for HPLN/HPLT, HGS (lon, lat) for HGLN/HGLT."""
function pixel_to_world(w::ZenithalWCS, p1, p2)
    d1 = p1 - w.crpix[1]; d2 = p2 - w.crpix[2]
    sphere_angles(_deproject(w, w.cd[1] * d1 + w.cd[2] * d2, w.cd[3] * d1 + w.cd[4] * d2))
end
"""1-based pixel (p1, p2) of world (lon, lat) [rad]."""
function world_to_pixel(w::ZenithalWCS, lon, lat)
    ξ, η = _project(w, sphere_vector(lon, lat)); det = w.cd[1] * w.cd[4] - w.cd[2] * w.cd[3]
    w.crpix[1] + (w.cd[4] * ξ - w.cd[2] * η) / det, w.crpix[2] + (-w.cd[3] * ξ + w.cd[1] * η) / det
end

# ---------------------------------------------------------------------------------------------------------------------
# Diagnostics
# ---------------------------------------------------------------------------------------------------------------------

"""
    geometry_distortion(box, rays, radii; max_step_m) -> maximum over every sample of every on-disc ray

The STG distortion is evaluated over the full, unwrapped extent of the rays, not only the box (§3).
"""
function geometry_distortion(box::SphericalBox, rays, radii; max_step_m)
    w = RaySamples(); worst = 0.0
    for r in rays
        ray_samples!(w, r, radii; rsun=box.rsun_m, max_step_m)
        for s in w.s
            x, y, _ = box_coordinates(box, ray_point(r, s)); worst = max(worst, stg_distortion(box, x, y))
        end
    end
    worst
end

"""Logs the distortion: a warning above 1%, a strong warning above 5%."""
function report_distortion(d::Real)
    if d > 0.05
        @warn "STRONG WARNING: stereographic box distortion $(round(100d; sigdigits=3))% exceeds 5%; dx and dy differ by that much from their nominal values across the rays (consider a smaller box)"
    elseif d > 0.01
        @warn "stereographic box distortion $(round(100d; sigdigits=3))% exceeds 1%"
    else
        @info "stereographic box distortion $(round(100d; sigdigits=3))%"
    end
    d
end
