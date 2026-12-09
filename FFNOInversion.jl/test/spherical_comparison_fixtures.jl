# Fixtures of the geometry comparison (test/spherical_geometry_comparison.jl, test/scripts/geometry_difference_table.jl):
# a continuum with one Doppler-shifted line, an exponential atmosphere whose heights scale with the mesh top, and the
# spherical-planar difference of a box.
import FFNOInversion as SG

"""χ = κρ (1 + A exp(−u²)), u = (λ − λ₀(1 − v/c))/Δλ, S = T: a continuum and one Doppler-shifted line (v the
line-of-sight velocity, positive toward the observer)."""
struct _LineTestOpacity <: SG.AbstractLineOpacityModel
    kappa::Float64
    strength::Float64
    center::Float64
    width::Float64
end
function SG.add_opacity_emissivity!(χ, η, m::_LineTestOpacity, wavelength, a, x, y, populations=nothing)
    for k in axes(χ, 1), l in axes(χ, 2)
        u = (wavelength[l] - m.center * (1 - a.vz[k, x, y] / 299_792_458.0)) / m.width
        c = m.kappa * a.rho[k, x, y] * (1 + m.strength * exp(-u^2)); χ[k, l] += c; η[k, l] += c * a.temperature[k, x, y]
    end
end

const _CENTER = 656.28e-9
const _WIDTH = _CENTER * 5e3 / 299_792_458.0
const _LAMBDA = [_CENTER .+ _WIDTH .* collect(range(-3.0, 3.0; length=13)); _CENTER + 20_WIDTH]

"""
The atmosphere of a mesh of top `H` (heights −H/4 … H, `nz` shells): ρ exponential with scale height H/8, so that the
continuum forms at z = 0 at μ = 1 and the line near 0.86 H, and every height scales with H; T rising and vz growing
with height. `structure` adds horizontal structure of period `period` (default the box) to T, ρ and v.
"""
function _comparison_atmosphere(box, H; nz=41, structure=0.0, period=box.nx * box.dx_m)
    z = collect(range(-H / 4, H; length=nz)); h = H / 8; ρ0 = 1e-4; k = 2pi / period
    f(g) = [g((i - (box.nx + 1) / 2) * box.dx_m, (j - (box.ny + 1) / 2) * box.dy_m, z[q])
            for q in eachindex(z), i in 1:box.nx, j in 1:box.ny]
    T = f((x, y, zz) -> 5000 + 3000zz / H + 300structure * sin(k * x) * cos(k * y))
    ρ = f((x, y, zz) -> ρ0 * exp(-zz / h) * (1 + 0.2structure * cos(k * x) * sin(k * y)))
    vx = f((x, y, zz) -> 1e3structure * cos(k * y)); vz = f((x, y, zz) -> 2e3zz / H + 5e2structure * sin(k * x))
    m = SG.SphericalMeshAtmosphere(z, T, vx, zero(vx), vz, fill(1e3, size(ρ)), 1e9 .* ρ, ρ, fill(1e17, size(ρ)))
    model = SG.MixedIntensitySynthesizer([SG.OpacityContributor(_LineTestOpacity(1 / (ρ0 * h), 1e3, _CENTER, _WIDTH))])
    m, model
end

"""The rays through the box points (x, y, 0) for x, y in `fractions` of the box size."""
function _box_rays(o, box; fractions=(-0.4, 0.0, 0.4))
    Lx = box.nx * box.dx_m; Ly = box.ny * box.dy_m
    [SG.SolarRay(o, SG.hgs_to_hpc(o, SG.box_point(box, a * Lx, b * Ly, 0.0))[1:2]...) for a in fractions for b in fractions]
end

"""The relative spherical-planar difference of a box of size `L` with `n` cells centred at (lon, lat)."""
function _difference(o, lon, lat, L, H; n=16, rotation=0.0, rsun=SG.SOLAR_RADIUS_M, kwargs...)
    box = SG.SphericalBox(lon, lat; rsun_m=rsun, rotation, dx_m=L / n, dy_m=L / n, nx=n, ny=n)
    m, model = _comparison_atmosphere(box, H; kwargs...)
    SG.geometry_difference(model, m, box, _box_rays(o, box), _LAMBDA; max_step_m=box.dx_m).difference
end

"""The order of convergence of `e` between the last two `x` (decreasing toward the limit)."""
_order(e, x) = (log(e[end]) - log(e[end-1])) / (log(x[end]) - log(x[end-1]))

"""The floor of an inclined view, the difference extrapolated to L → 0 from boxes of 1 and 0.5 Mm (first order in L)."""
_floor(o, lon, H; kwargs...) = 2_difference(o, lon, 0.0, 0.5e6, H; kwargs...) - _difference(o, lon, 0.0, 1e6, H; kwargs...)

"""The order of convergence of `e` over every `x`: the least-squares slope of log e against log x."""
function _fitted_order(e, x)
    u = log.(x) .- sum(log.(x)) / length(x); v = log.(e) .- sum(log.(e)) / length(e)
    sum(u .* v) / sum(u .^ 2)
end

"""
The normal view of the horizontally uniform `_comparison_atmosphere` of top `H`: one column on its native log τ500 axis,
from the top (z = H) to the bottom (z = −H/4) in steps of `dex`, with τ500 = exp(−z/h) and χ500 = κρ (the continuum).
"""
function _normal_view_column(H; dex=0.1)
    h = H / 8; ρ0 = 1e-4; top = -(H / h) / log(10); bottom = (H / 4 / h) / log(10)
    n = round(Int, (bottom - top) / dex) + 1; logτ = collect(range(top, bottom; length=n)); z = -h * log(10) .* logτ
    col(f) = reshape(f.(z), n, 1, 1); ρ = col(zz -> ρ0 * exp(-zz / h))
    grid = SG.Grid3D(SG.VerticalAxis(:log10tau500, logτ), [0.0], [0.0])
    SG.Atmosphere3D(grid, col(zz -> 5000 + 3000zz / H), zeros(n, 1, 1), zeros(n, 1, 1), col(zz -> 2e3zz / H),
        fill(1e3, n, 1, 1); pgas=1e9 .* ρ, rho=ρ, ne=fill(1e17, n, 1, 1), logtau500=reshape(logτ, n, 1, 1),
        chi500=ρ ./ (ρ0 * h))
end

"""Stokes I of the normal view of `_normal_view_column`, as `synthesize!` makes it."""
function _normal_view(model, a)
    cube = SG.SpectralCube(zeros(length(_LAMBDA), 1, 1, 1), _LAMBDA, SG.StokesSet(:I))
    vec(SG.synthesize!(cube, model, SG.NonPRD(), a).data)
end
