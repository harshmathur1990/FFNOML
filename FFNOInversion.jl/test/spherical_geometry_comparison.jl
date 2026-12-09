using Test
import FFNOInversion as SG

# Spherical geometry, Phase 6 (docs/spherical-geometry/implementation.md §12): the spherical geometry against the planar
# reference geometry on the same mesh, with the same sampler and solver, so that only the curvature differs. The
# planar rays themselves; small boxes at disc centre; inclined views, where the difference levels off at a floor set by
# the rays' horizontal travel ℓ = H tan θ; the full planar limit R → ∞; and the normal view, whose difference is one of
# discretisation (native log τ against the mesh).

include("spherical_comparison_fixtures.jl")

@testset "geometry comparison: planar rays" begin
    z = collect(range(-1e6, 4e6; length=26)); box = SG.SphericalBox(0.0, 0.0; dx_m=2e5, dy_m=2e5, nx=8, ny=8)
    # vertical: one sample per shell, on the shells; slanted: the horizontal step bounded, positions on the line
    w = SG.planar_ray_geometry!(SG.RayWorkspace(), box, SG.PlanarRay(1e5, -3e5, (0.0, 0.0, 1.0)), z; max_step_m=1e5)
    @test w.samples.s == reverse(z) && w.samples.shell == collect(26:-1:1) && all(==((0.0, 0.0, 1.0)), w.n)
    n = (0.6, -0.48, 0.64); p = SG.PlanarRay(1e5, -3e5, n)
    w = SG.planar_ray_geometry!(SG.RayWorkspace(), box, p, z; max_step_m=1e5); s = w.samples.s
    @test all(diff(s) .< 0) && s[1] ≈ z[end] / 0.64 && s[end] ≈ z[1] / 0.64
    @test maximum(-diff(s)) * hypot(0.6, 0.48) <= 1e5 * (1 + 1e-12)
    @test count(>(0), w.samples.shell) == length(z) && w.wrapped
    # on a field linear in (x, y, z) the bilinear and linear weights reproduce it along the line (away from the wrap)
    g = [3.0 + 2e-6x - 1e-6y + 4e-6zz for zz in z, x in ((1:8) .- 4.5) .* 2e5, y in ((1:8) .- 4.5) .* 2e5]
    q = SG.PlanarRay(0.0, 0.0, (0.1, 0.05, 1.0)); w = SG.planar_ray_geometry!(SG.RayWorkspace(), box, q, z; max_step_m=1e5)
    @test !w.wrapped
    @test all(abs(SG._sample(g, w, i) - (3.0 + 2e-6s * q.n[1] - 1e-6s * q.n[2] + 4e-6s * q.n[3])) < 1e-12
              for (i, s) in enumerate(w.samples.s))
    # the planar counterpart of a spherical ray: through its photosphere crossing, along the centre direction
    o = SG.SolarObserver(lon_deg=0.0, lat_deg=0.0); b = SG.SphericalBox(deg2rad(50), deg2rad(-10); rotation=0.3,
        dx_m=1e5, dy_m=1e5, nx=8, ny=8)
    r = SG.SolarRay(o, SG.hgs_to_hpc(o, SG.box_point(b, 2e5, -1e5, 0.0))[1:2]...); pr = SG.planar_ray(b, r)
    @test abs(pr.x0 - 2e5) < 1e-6 && abs(pr.y0 + 1e5) < 1e-6
    @test pr.n[3] ≈ SG._dot(r.n, b.c) && pr.n[1] ≈ SG._dot(r.n, b.xc)
    @test_throws ArgumentError SG.PlanarRay(0.0, 0.0, (1.0, 0.0, -0.1))
    @test_throws ArgumentError SG.planar_ray(b, SG.SolarRay(o, 1.1 * SG.SOLAR_RADIUS_M / o.distance_m, 0.0))
end

@testset "geometry comparison: the planar rays on uniform atmospheres" begin
    # horizontally uniform, T and ρ exponential-linear in z: a planar ray at μ gives the column at μ exactly as a
    # vertical column on the path z/μ does (same samples, same solver)
    box = SG.SphericalBox(0.0, 0.0; dx_m=1e5, dy_m=1e5, nx=8, ny=8); H = 4e6
    m, model = _comparison_atmosphere(box, H)
    for μ in (1.0, 0.5, 0.2)
        p = SG.PlanarRay(0.0, 0.0, (sqrt(1 - μ^2), 0.0, μ)); out = zeros(length(_LAMBDA)); rw = SG.RayColumnWorkspace()
        SG.synthesize_planar_ray!(out, model, m, box, p, _LAMBDA; max_step_m=1e12, workspace=rw)
        a, _ = SG.ray_atmosphere(m, rw.geometry)
        @test length(rw.geometry) == length(m.z) && vec(a.vz) ≈ μ .* 2e3 .* reverse(m.z) ./ H
        χ = zeros(length(m.z), length(_LAMBDA)); η = zero(χ)
        SG.add_opacity_emissivity!(χ, η, model.contributors[1].model, _LAMBDA, a, 1, 1)
        # the direction is normalised in the constructor, so the path agrees to round-off
        @test out ≈ SG.formal_solve!(zeros(length(_LAMBDA)), SG.ScalarFormalSolver(), χ, η, reverse(m.z) ./ μ) rtol = 1e-13
    end
end

@testset "geometry comparison: small boxes at disc centre" begin
    # real R and D, the box at disc centre, rays through 9 points of the box (the central one is the same ray in both).
    # Horizontally uniform, only the rays' tilt from the local vertical remains: second order in L. With horizontal
    # structure (period 4 Mm), a ray drifts across the radial columns by z x/R: first order, reached once L ≪ 4 Mm.
    o = SG.SolarObserver(lon_deg=0.0, lat_deg=0.0); Ls = [4e6, 2e6, 1e6, 0.5e6]
    for H in (2e6, 8e6)
        d = [_difference(o, 0.0, 0.0, L, H) for L in Ls]
        println("disc centre, uniform: H = $H, differences $d, orders $([_order(d[i:i+1], Ls[i:i+1]) for i in 1:3])")
        @test all(1.99 <= _order(d[i:i+1], Ls[i:i+1]) <= 2.01 for i in 1:3)
        @test d[3] < 1e-5
        fine = [Ls; 0.25e6; 0.125e6; 0.0625e6]
        s = [_difference(o, 0.0, 0.0, L, H; structure=1.0, period=4e6) for L in fine]
        println("disc centre, structured: H = $H, differences $s, orders $([_order(s[i:i+1], fine[i:i+1]) for i in 1:6])")
        @test 0.95 <= _order(s[end-1:end], fine[end-1:end]) <= 1.05
        @test all(diff(s) .< 0)
    end
end

@testset "geometry comparison: inclined views, the floor set by ℓ" begin
    # horizontally uniform, so that only the curvature along the ray counts. The floor (L → 0) converges as O(ℓ/R)
    # with ℓ = H tan θ, toward first order as ℓ/R falls; the box adds at most L/ℓ of the floor.
    o = SG.SolarObserver(lon_deg=0.0, lat_deg=0.0); R = SG.SOLAR_RADIUS_M
    for μ in (0.5, 0.2)
        θ = acos(μ); Hs = [15e6, 8e6, 4e6, 2e6, 1e6]; ℓ = Hs .* tan(θ)
        floors = [_floor(o, θ, H) for H in Hs]
        orders = [_order(floors[i:i+1], Hs[i:i+1]) for i in 1:4]
        println("inclined μ = $μ: floors $floors, orders $orders, fitted (2-15 Mm) $(_fitted_order(floors[1:4], Hs[1:4])), ",
            "C = floor R/ℓ $(floors .* R ./ ℓ)")
        @test 0.85 <= _fitted_order(floors[1:4], Hs[1:4]) <= 1.15
        @test all(diff(orders) .> 0) && 0.9 <= orders[end] <= 1.05
        Ls = [8e6, 4e6, 2e6, 1e6]; byL = [_difference(o, θ, 0.0, L, 15e6) for L in Ls]
        println("inclined μ = $μ, H = 15 Mm: by L $byL, box term / floor $((byL .- floors[1]) ./ floors[1]), L/ℓ $(Ls ./ ℓ[1])")
        @test all(0 .< (byL .- floors[1]) ./ floors[1] .<= Ls ./ ℓ[1])
    end
end

@testset "geometry comparison: the full planar limit R → ∞" begin
    # Phase 1's case (L = 4 Mm, H = 15 Mm, the box at (40°, 10°), rotation 25°, D = 2R), with horizontal structure:
    # the spectra converge to the planar reference at first order
    Rs = [1e9, 1e10, 1e11, 1e12, 1e13]; L = 4e6; H = 15e6
    d = [_difference(SG.SolarObserver(0.0, 0.0, 2R), deg2rad(40), deg2rad(10), L, H; rotation=deg2rad(25), rsun=R,
        structure=1.0) for R in Rs]
    orders = [_order(d[i:i+1], 1 ./ Rs[i:i+1]) for i in 1:4]
    println("planar limit: differences $d, orders $orders, d R $(d .* Rs)")
    @test 0.95 <= orders[end] <= 1.05
    @test abs(d[end] * Rs[end] / (d[end-1] * Rs[end-1]) - 1) < 0.01
    @test d[end] < 1e-5
end

@testset "geometry comparison: the normal view (discretisation, not geometry)" begin
    # The normal view integrates its column on the native log τ500 axis; a ray at μ = 1 (the central ray of a box at
    # disc centre, radial in both geometries) integrates the mesh. Their difference is discretisation: the mesh
    # converges at second order under refinement, the native axis too, toward the same intensity.
    H = 4e6; o = SG.SolarObserver(lon_deg=0.0, lat_deg=0.0)
    box = SG.SphericalBox(0.0, 0.0; dx_m=1e5, dy_m=1e5, nx=8, ny=8)
    r = SG.SolarRay(o, SG.hgs_to_hpc(o, SG.box_point(box, 0.0, 0.0, 0.0))[1:2]...)
    _, model = _comparison_atmosphere(box, H)
    reference = _normal_view(model, _normal_view_column(H; dex=0.1 / 64))
    nzs = [21, 41, 81, 161, 321]
    mesh = [SG.synthesize_ray!(zeros(length(_LAMBDA)), model, first(_comparison_atmosphere(box, H; nz)), box, r,
        _LAMBDA; max_step_m=box.dx_m) for nz in nzs]
    dexes = [0.2, 0.1, 0.05, 0.025]; native = [_normal_view(model, _normal_view_column(H; dex)) for dex in dexes]
    rel(a, b) = maximum(abs.(a .- b) ./ b)
    em = [rel(m, reference) for m in mesh]; en = [rel(n, reference) for n in native]
    normal = [rel(m, native[2]) for m in mesh]
    println("normal view: mesh $nzs against the reference $em (orders $([_order(em[i:i+1], 1 ./ nzs[i:i+1]) for i in 1:4])); ",
        "native $dexes dex $en (orders $([_order(en[i:i+1], dexes[i:i+1]) for i in 1:3])); mesh against the 0.1 dex normal ",
        "view $normal")
    @test all(1.8 <= _order(em[i:i+1], 1 ./ nzs[i:i+1]) <= 2.2 for i in 2:4)
    @test all(1.8 <= _order(en[i:i+1], dexes[i:i+1]) <= 2.2 for i in 1:3)
    # the difference from the normal view tends to the normal view's own discretisation error
    @test abs(normal[end] / en[2] - 1) < 0.1
end
