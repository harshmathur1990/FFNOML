using Test
using Random
import FFNOInversion as SG

# Spherical geometry, Phase 3 (docs/spherical-geometry/implementation.md §4.2, §12): the formal solution along rays.
# The solver's incident-intensity option (default unchanged; its JVP/VJP), zero-length steps, the linear source
# function on real chords (deep: I = S at the bottom shell; grazing: I = 0 incident), the whole ray pipeline on a
# uniform atmosphere, and convergence for an exponential atmosphere under mesh refinement and the ray step.

"""A gray test opacity: χ = κρ and S = T, so that intensities have closed forms."""
struct _GrayTestOpacity <: SG.AbstractLineOpacityModel
    kappa::Float64
end
function SG.add_opacity_emissivity!(χ, η, m::_GrayTestOpacity, wavelength, a, x, y, populations=nothing)
    for k in axes(χ, 1), l in axes(χ, 2)
        c = m.kappa * a.rho[k, x, y]; χ[k, l] += c; η[k, l] += c * a.temperature[k, x, y]
    end
end

const _SYNTHESIS_OBSERVER = SG.SolarObserver(lon_deg=0.0, lat_deg=0.0)
const _R = SG.SOLAR_RADIUS_M

"""The ray of impact parameter `b` (Ty = 0: b = D sin Tx)."""
_ray_at(b) = SG.SolarRay(_SYNTHESIS_OBSERVER, asin(b / _SYNTHESIS_OBSERVER.distance_m), 0.0)

"""A mesh atmosphere from f(x, y, z) for T, ρ, and the velocity (vx, vy, vz); pgas and nₑ are positive fillers."""
function _mesh(box, z; T, rho, v=(x, y, zz) -> (0.0, 0.0, 0.0), populations=nothing)
    g(f) = [f(((i - (box.nx + 1) / 2) * box.dx_m), ((j - (box.ny + 1) / 2) * box.dy_m), z[k])
            for k in eachindex(z), i in 1:box.nx, j in 1:box.ny]
    vel = g(v); ρ = g(rho)
    SG.SphericalMeshAtmosphere(z, g(T), first.(vel), getindex.(vel, 2), last.(vel), fill(1e3, size(ρ)), 1e9 .* ρ, ρ,
        fill(1e17, size(ρ)); populations)
end

@testset "spherical synthesis: zero-length steps" begin
    @test SG._formal_weights(0.0) == (1.0, 0.0, 0.0)
    @test SG._formal_weights_derivative(0.0)[1:3] == (1.0, 0.0, 0.0)
    # a repeated point (Δτ = 0) changes neither the intensity nor, summed over the pair, the cotangents
    rng = MersenneTwister(5); nλ = 3
    z = [4e5, 3e5, 2e5, 1e5, 0.0]; χ = 1e-5 .* (1 .+ 0.2rand(rng, 5, nλ)); η = χ .* (5000 .+ 500rand(rng, 5, nλ))
    zz = [z[1:3]; z[3]; z[4:5]]; χχ = [χ[1:3, :]; χ[3:3, :]; χ[4:5, :]]; ηη = [η[1:3, :]; η[3:3, :]; η[4:5, :]]
    solver = SG.ScalarFormalSolver()
    @test SG.formal_solve!(zeros(nλ), solver, χχ, ηη, zz) == SG.formal_solve!(zeros(nλ), solver, χ, η, z)
    g = randn(rng, nλ)
    cb, eb, zb = SG._formal_solve_vjp!(zeros(5, nλ), zeros(5, nλ), zeros(5), solver, χ, η, z, g)
    cc, ee, zzb = SG._formal_solve_vjp!(zeros(6, nλ), zeros(6, nλ), zeros(6), solver, χχ, ηη, zz, g)
    @test [cc[1:2, :]; cc[3:3, :] .+ cc[4:4, :]; cc[5:6, :]] ≈ cb rtol = 1e-13
    @test [ee[1:2, :]; ee[3:3, :] .+ ee[4:4, :]; ee[5:6, :]] ≈ eb rtol = 1e-13
    @test [zzb[1:2]; zzb[3] + zzb[4]; zzb[5:6]] ≈ zb rtol = 1e-12
end

@testset "spherical synthesis: incident intensity (default unchanged, JVP, VJP)" begin
    rng = MersenneTwister(9); nz, nλ = 40, 4; solver = SG.ScalarFormalSolver()
    z = collect(range(2e6, 0.0; length=nz))
    χ = 1e-8 .* exp.(range(0, 6; length=nz)) .* (1 .+ 0.1rand(rng, nz, nλ)); η = χ .* (4000 .+ 2000rand(rng, nz, nλ))
    default = SG.formal_solve!(zeros(nλ), solver, χ, η, z)
    @test SG.formal_solve!(zeros(nλ), solver, χ, η, z; incident=nothing) == default
    @test all(SG.formal_solve!(zeros(nλ), solver, χ, η, z; incident=0.0) .< default)
    D = SG.Differential{1}
    χd = χ .* randn(rng, nz, nλ) .* 0.1; ηd = η .* randn(rng, nz, nλ) .* 0.1; zd = 1e3 .* randn(rng, nz)
    for incident in (nothing, 0.0, 1234.5)
        dual = SG.formal_solve!(Vector{D}(undef, nλ), solver, D.(χ, tuple.(χd)), D.(η, tuple.(ηd)), D.(z, tuple.(zd));
            incident)
        @test [d.value for d in dual] == SG.formal_solve!(zeros(nλ), solver, χ, η, z; incident)
        jvp = [d.partials[1] for d in dual]
        ε = 1e-6
        fd = (SG.formal_solve!(zeros(nλ), solver, χ .+ ε .* χd, η .+ ε .* ηd, z .+ ε .* zd; incident) .-
              SG.formal_solve!(zeros(nλ), solver, χ .- ε .* χd, η .- ε .* ηd, z .- ε .* zd; incident)) ./ 2ε
        @test maximum(abs.(fd .- jvp)) <= 1e-6 * maximum(abs.(jvp))
        g = randn(rng, nλ)
        cb, eb, zb = SG._formal_solve_vjp!(zeros(nz, nλ), zeros(nz, nλ), zeros(nz), solver, χ, η, z, g; incident)
        @test isapprox(sum(g .* jvp), sum(cb .* χd) + sum(eb .* ηd) + sum(zb .* zd); rtol=1e-11)
    end
end

@testset "spherical synthesis: linear source function on real chords ($class)" for (class, b) in
        ((:deep, 0.6_R), (:grazing, _R - 0.75e6))
    # constant χ, S = a + bτ (τ from the observer) along a chord of the mesh shells, where the short characteristic is
    # exact: on the shell crossings (every Δτ > 0.01, the closed-form weights) and subdivided (Δτ < 0.01, the series)
    z = collect(range(-1e6, 14e6; length=31)); radii = SG.shell_radii(z); r = _ray_at(b)
    @test SG.ray_class(r.b, radii[1], _R, radii[end]) === class
    w = SG.ray_samples!(SG.RaySamples(), r, radii; max_step_m=1e12); s = w.s; n = length(s)
    half(rr) = sqrt(rr^2 - r.b^2)
    L = class === :deep ? half(radii[end]) - half(radii[1]) : 2half(radii[end])
    @test isapprox(s[1] - s[end], L; rtol=1e-13)
    incident = SG._ray_incident(class)
    fine = SG.ray_samples!(SG.RaySamples(), r, radii; max_step_m=class === :deep ? 1e3 : 2e4).s
    for T in (3.0, 8.0, 25.0), path in (s, fine)
        χ0 = T / L; a0, b0 = 5000.0, 700.0
        path === s && @test minimum(χ0 .* (s[1:end-1] .- s[2:end])) > 0.01
        χ = fill(χ0, length(path), 1); η = χ .* (a0 .+ b0 .* χ0 .* (path[1] .- path))
        I = SG.formal_solve!(zeros(1), SG.ScalarFormalSolver(), χ, η, path; incident)[1]
        exact = class === :deep ? a0 + b0 * (1 - exp(-T)) : a0 * (1 - exp(-T)) + b0 * (1 - (1 + T) * exp(-T))
        @test isapprox(I, exact; rtol=1e-12)
    end
    @test maximum(25 / L .* (fine[1:end-1] .- fine[2:end])) < 0.01
end

@testset "spherical synthesis: the ray pipeline on a uniform atmosphere" begin
    # T and ρ uniform: deep rays give I = S; grazing rays I = S (1 − e^(−κρL)) over the whole chord; vz = μ(s) v0
    z = collect(range(-1e6, 14e6; length=31)); radii = SG.shell_radii(z)
    box = SG.SphericalBox(0.0, 0.0; dx_m=1e6, dy_m=1e6, nx=8, ny=8)
    m = _mesh(box, z; T=(x, y, zz) -> 6000.0, rho=(x, y, zz) -> 1e-6, v=(x, y, zz) -> (0.0, 0.0, 2e3))
    κ = 3.0 / 1e-6 / 3e8; model = SG.MixedIntensitySynthesizer([SG.OpacityContributor(_GrayTestOpacity(κ))])
    λ = [500e-9, 501e-9]; rw = SG.RayColumnWorkspace(); w = rw.geometry
    for (b, class) in ((0.6_R, :deep), (_R - 0.75e6, :grazing))
        r = _ray_at(b)
        L = class === :deep ? sqrt(radii[end]^2 - r.b^2) - sqrt(radii[1]^2 - r.b^2) : 2sqrt(radii[end]^2 - r.b^2)
        exact = class === :deep ? 6000.0 : 6000.0 * (1 - exp(-κ * 1e-6 * L))
        # on the shell crossings alone (every Δτ > 0.01) and subdivided to the cell size (Δτ ≈ 0.008, the series weights)
        @test all(isapprox.(SG.synthesize_ray!(zeros(2), model, m, box, r, λ; max_step_m=1e12, workspace=rw), exact;
            rtol=1e-12))
        out = SG.synthesize_ray!(zeros(2), model, m, box, r, λ; max_step_m=box.dx_m, workspace=rw)
        @test all(isapprox.(out, exact; rtol=1e-12))
        a, p = SG.ray_atmosphere(m, w)
        @test p === nothing && all(a.temperature .≈ 6000.0) && vec(a.z) == w.samples.s
        @test maximum(abs.(vec(a.vz) .- 2e3 .* SG.ray_mu.(Ref(r), w.samples.s))) < 1e-9
    end
    # masked rays: NaN
    @test all(isnan, SG.synthesize_ray!(zeros(2), model, m, box, _ray_at(_R + 1e6), λ; max_step_m=1e6))
    @test all(isnan, SG.synthesize_ray!(zeros(2), model, m, box, _ray_at(1.1_R), λ; max_step_m=1e6))
end

@testset "spherical synthesis: populations re-bound to the ray" begin
    # an FFNO transition reads the populations of the call: the ray's, sampled in their log
    z = collect(range(-1e6, 4e6; length=26)); box = SG.SphericalBox(deg2rad(20), 0.0; dx_m=5e5, dy_m=5e5, nx=8, ny=8)
    pops = cat(fill(1e16, 26, 8, 8), fill(1e14, 26, 8, 8); dims=4) .* exp.(-reshape(z, :, 1, 1) ./ 5e5)
    m = _mesh(box, z; T=(x, y, zz) -> 6000.0 - 1e-4zz, rho=(x, y, zz) -> 1e-4exp(-zz / 1.5e5),
        v=(x, y, zz) -> (1e3sin(x / 1e6), 0.0, 1e3), populations=pops)
    line = SG.FFNOTransition(:H, 656.28e-9, 1, 2, 0.64, 1.67e-27, 0.0)
    model = SG.MixedIntensitySynthesizer([SG.OpacityContributor(_GrayTestOpacity(1 / (1e-4 * 1.5e5))),
        SG.OpacityContributor(line)])
    r = SG.SolarRay(_SYNTHESIS_OBSERVER, SG.hgs_to_hpc(_SYNTHESIS_OBSERVER, SG.box_point(box, 0.0, 0.0, 0.0))[1:2]...)
    λ = collect(range(656.2e-9, 656.36e-9; length=9)); rw = SG.RayColumnWorkspace(); w = rw.geometry
    out = SG.synthesize_ray!(zeros(9), model, m, box, r, λ; max_step_m=box.dx_m, workspace=rw)
    a, p = SG.ray_atmosphere(m, w)
    @test size(p) == (length(w), 1, 1, 2)
    χ = zeros(length(w), 9); η = zeros(length(w), 9)
    for c in model.contributors; SG.add_opacity_emissivity!(χ, η, c.model, λ, a, 1, 1, p); end
    @test out == SG.formal_solve!(zeros(9), SG.ScalarFormalSolver(), χ, η, vec(a.z))
    @test all(isfinite, out) && out[5] != out[1]          # the line is there
end

"""Emergent intensity of two slanted rays (μ ≈ 0.5) through an exponential atmosphere, with horizontal structure
unless `horizontal = false`."""
function _exponential_intensities(q; H=1.5e5, dz=1e5, step_fraction=1.0, nx0=8, horizontal=true)
    L = 8e6; n = nx0 * q; box = SG.SphericalBox(deg2rad(60), 0.0; dx_m=L / n, dy_m=L / n, nx=n, ny=n)
    z = collect(range(-5e5, 3e6; length=round(Int, 3.5e6 / (dz / q)) + 1))
    ρ0 = 1e-4; h = horizontal ? 1.0 : 0.0
    m = _mesh(box, z; T=(x, y, zz) -> 5000 + 1500exp(-zz / 6e5) + 300h * sin(2pi * x / L) * cos(2pi * y / L),
        rho=(x, y, zz) -> ρ0 * exp(-zz / H) * (1 + 0.2h * cos(2pi * x / L) * sin(2pi * y / L)))
    model = SG.MixedIntensitySynthesizer([SG.OpacityContributor(_GrayTestOpacity(1 / (ρ0 * H)))])
    w = SG.RayColumnWorkspace()
    [SG.synthesize_ray!(zeros(1), model, m, box, SG.SolarRay(_SYNTHESIS_OBSERVER,
        SG.hgs_to_hpc(_SYNTHESIS_OBSERVER, SG.box_point(box, x, y, 0.0))[1:2]...), [500e-9];
        max_step_m=step_fraction * box.dx_m, workspace=w)[1] for (x, y) in ((0.0, 0.0), (1.3e6, -0.7e6))]
end

@testset "spherical synthesis: convergence under mesh refinement" begin
    # box, mesh and step refined together. Without horizontal structure the order is 2 (1.97, 1.99 measured). With it,
    # the bilinear kinks at cell faces make a ray's error non-monotone (2.27, 1.57 measured), so each ray's mean order
    # is gated, with a floor on every step.
    for horizontal in (false, true)
        I = [_exponential_intensities(q; horizontal) for q in (1, 2, 4, 8)]
        changes = [abs.(I[i] .- I[i+1]) for i in 1:3]; orders = [log2.(changes[i] ./ changes[i+1]) for i in 1:2]
        @info "exponential atmosphere, box + mesh + step refined together" horizontal changes orders
        if horizontal
            @test all(1.8 .<= (orders[1] .+ orders[2]) ./ 2 .<= 2.2) && all(o -> all(o .>= 1.4), orders)
        else
            @test all(o -> all(1.9 .<= o .<= 2.1), orders)
        end
    end
end

@testset "spherical synthesis: ray step h, h/2, h/4" begin
    # a mesh whose shell crossings are coarser than the step (H = 1.5 Mm, Δz = 500 km), so the step sets the sampling
    f(fraction) = _exponential_intensities(4; H=1.5e6, dz=2e6, step_fraction=fraction)
    reference = f(1 / 64); changes = [maximum(abs.(f(1 / q) .- reference)) for q in (1, 2, 4)]
    orders = log2.(changes[1:2] ./ changes[2:3])
    @info "ray step" changes relative = changes ./ maximum(abs.(reference)) orders
    @test changes[1] / maximum(abs.(reference)) < 1e-3
    @test all(orders .>= 1.0)
end
