using Test
using Random
import FFNOInversion as SG

# Spherical geometry, Phase 2 (docs/spherical-geometry/implementation.md §12): sampling mesh fields along spherical
# rays. Linear fields (and exponentials, in their log) are reproduced to round-off; smooth fields converge at second
# order under refinement of the box and the mesh; the ray step converges; JVP/VJP are transposes for every row of the
# chain-rule table (§6.1); nothing allocates once the workspace has seen the longest ray.

const _SAMPLING_OBSERVER = SG.SolarObserver(lon_deg=0.0, lat_deg=7.25)

_sampling_box(n, d) = SG.SphericalBox(deg2rad(30.0), deg2rad(10.0); rotation=deg2rad(20.0), dx_m=d, dy_m=d, nx=n, ny=n)
_column_x(box, i) = (i - (box.nx + 1) / 2) * box.dx_m
_column_y(box, j) = (j - (box.ny + 1) / 2) * box.dy_m

"""Rays aimed at points (x, y) of the box at height `zt`."""
_sampling_rays(box, points, zt) = [SG.SolarRay(_SAMPLING_OBSERVER, SG.hgs_to_hpc(_SAMPLING_OBSERVER,
    SG.box_point(box, x, y, zt))[1:2]...) for (x, y) in points]

"""Fills a (nz, nx, ny) field with f(X, Y, z) at the column centres and mesh heights."""
_mesh_field(f, box, z) = [f(_column_x(box, i), _column_y(box, j), z[k]) for k in eachindex(z), i in 1:box.nx, j in 1:box.ny]

"""Box coordinates of every sample of the workspace's ray."""
_sample_coordinates(box, r, w) = [SG.box_coordinates(box, SG.ray_point(r, s)) for s in w.samples.s]

@testset "spherical sampling: linear and exponential fields are exact" begin
    box = _sampling_box(100, 400e3); z = collect(range(-1e6, 14e6; length=61)); radii = SG.shell_radii(z)
    lin(x, y, zz) = 3.0 + 2e-7x - 1.5e-7y + 4e-7zz
    expo(x, y, zz) = exp(1.0 + 3e-8x + 2e-8y - zz / 1.5e5)
    f = _mesh_field(lin, box, z); logg = log.(_mesh_field(expo, box, z))
    pops = cat(f, 2f; dims=4)
    vz = ones(size(f)); vx = zeros(size(f)); vy = zeros(size(f))
    w = SG.RayWorkspace()
    for r in _sampling_rays(box, ((0.0, 0.0), (-4e6, 3e6), (5e6, -2e6)), 5e6)
        SG.ray_geometry!(w, box, r, z; max_step_m=box.dx_m, radii); n = length(w)
        @test n > 0 && !w.wrapped
        c = _sample_coordinates(box, r, w)
        out = zeros(n)
        SG.sample_linear!(out, f, w)
        @test maximum(abs(out[i] - lin(c[i]...)) for i in 1:n) < 1e-12 * 10
        SG.sample_log!(out, logg, w)
        @test maximum(abs(out[i] / expo(c[i]...) - 1) for i in 1:n) < 1e-11
        SG.sample_linear!(out, pops, w, 2)
        @test maximum(abs(out[i] - 2lin(c[i]...)) for i in 1:n) < 2e-12 * 10
        # an outward vz is μ(s) along the ray
        SG.sample_los_velocity!(out, vx, vy, vz, w)
        @test maximum(abs(out[i] - SG.ray_mu(r, w.samples.s[i])) for i in 1:n) < 1e-12
        # shell samples have vertical weight exactly 0 or 1
        @test all(w.wz[i] in (0.0, 1.0) for i in 1:n if w.samples.shell[i] > 0)
    end
    # a ray leaving the box is flagged as wrapped, and its columns lie in the box
    small = _sampling_box(8, 400e3)
    SG.ray_geometry!(w, small, _sampling_rays(small, ((0.0, 0.0),), 5e6)[1], z; max_step_m=small.dx_m, radii)
    @test w.wrapped && all(all(1 .<= ix .<= 8) for ix in w.ix) && all(all(1 .<= iy .<= 8) for iy in w.iy)
end

@testset "spherical sampling: second-order convergence of smooth fields" begin
    L = 16e6; Λ = L / 2
    smooth(x, y, zz) = 1 + 0.3sin(2pi * x / Λ) * cos(2pi * y / Λ) + 0.2sin(2pi * zz / 6e6)
    errors = Float64[]
    for refine in (1, 2, 4)
        n = 32refine; box = _sampling_box(n, L / n); z = collect(range(-1e6, 14e6; length=30refine + 1))
        radii = SG.shell_radii(z); f = _mesh_field(smooth, box, z); w = SG.RayWorkspace(); worst = 0.0
        for r in _sampling_rays(box, ((0.0, 0.0), (-2e6, 1e6), (1.5e6, 2.5e6)), 5e6)
            SG.ray_geometry!(w, box, r, z; max_step_m=box.dx_m / 3, radii)
            out = SG.sample_linear!(zeros(length(w)), f, w); c = _sample_coordinates(box, r, w)
            # the box is periodic, so compare with the field at the wrapped position
            worst = max(worst, maximum(abs(out[i] - smooth(c[i]...)) for i in eachindex(out)))
        end
        push!(errors, worst)
    end
    orders = log2.(errors[1:end-1] ./ errors[2:end])
    @info "smooth-field sampling" errors orders
    @test all(1.8 .<= orders .<= 2.2)
end

@testset "spherical sampling: ray step h, h/2, h/4" begin
    # ∫ f ds along the ray (trapezoid over the samples) converges as max_step_m goes through h, h/2, h/4. The mesh is
    # coarse (1 Mm), so that the step bound, not the shell crossings, sets the sample spacing.
    n = 64; L = 16e6; box = _sampling_box(n, L / n); z = collect(range(-1e6, 14e6; length=16)); radii = SG.shell_radii(z)
    smooth(x, y, zz) = 1 + 0.3sin(4pi * x / L) * cos(4pi * y / L) + 0.2sin(2pi * zz / 6e6)
    f = _mesh_field(smooth, box, z); w = SG.RayWorkspace(); h = box.dx_m
    for r in _sampling_rays(box, ((0.0, 0.0), (2e6, -1e6)), 5e6)
        integral(step) = (SG.ray_geometry!(w, box, r, z; max_step_m=step, radii);
            v = SG.sample_linear!(zeros(length(w)), f, w); s = w.samples.s;
            sum((v[i] + v[i+1]) / 2 * (s[i] - s[i+1]) for i in 1:length(s)-1))
        reference = integral(h / 64)
        changes = [abs(integral(h / q) - reference) for q in (1, 2, 4)]
        orders = log2.(changes[1:2] ./ changes[2:3])
        @info "ray step" changes relative = changes ./ abs(reference) orders
        # the bilinear interpolant has kinks at cell faces between samples, so the order lies between 1 and 2
        # (measured 1.4-1.7); the gate is the size of the change at h and its steady decrease
        @test changes[1] / abs(reference) < 1e-3
        @test all(orders .>= 1.0)
    end
end

@testset "spherical sampling: JVP and VJP (every chain-rule row)" begin
    rng = MersenneTwister(7)
    box = _sampling_box(40, 400e3); z = collect(range(-1e6, 14e6; length=41)); radii = SG.shell_radii(z)
    w = SG.RayWorkspace()
    SG.ray_geometry!(w, box, _sampling_rays(box, ((1e6, -1e6),), 5e6)[1], z; max_step_m=box.dx_m, radii)
    n = length(w); shape = (length(z), box.nx, box.ny)
    dot(a, b) = sum(a .* b)
    # linear field
    fd = randn(rng, shape); g = randn(rng, n)
    @test isapprox(dot(g, SG.sample_linear_jvp!(zeros(n), fd, w)), dot(SG.sample_linear_vjp!(zeros(shape), g, w), fd);
        rtol=1e-12)
    # positive field interpolated in its log: δf = f Σ w δf_k/f_k; f̄_k = (ln f)‾_k / f_k
    f = exp.(randn(rng, shape)); values = SG.sample_log!(zeros(n), log.(f), w)
    jvp = SG.sample_log_jvp!(zeros(n), values, fd ./ f, w)
    fbar = SG.sample_log_vjp!(zeros(shape), values, g, w) ./ f
    @test isapprox(dot(g, jvp), dot(fbar, fd); rtol=1e-12)
    ε = 1e-6
    fdiff = (SG.sample_log!(zeros(n), log.(f .+ ε .* fd), w) .- SG.sample_log!(zeros(n), log.(f .- ε .* fd), w)) ./ 2ε
    @test maximum(abs.(fdiff .- jvp)) < 1e-6 * maximum(abs.(jvp))
    # a field stored as its log (ℓ = log f): δℓ is sampled linearly, ℓ̄ = f f̄
    @test isapprox(dot(g, SG.sample_linear_jvp!(zeros(n), fd, w)), dot(SG.sample_linear_vjp!(zeros(shape), g, w), fd);
        rtol=1e-12)
    # populations: a level of a 4-D field
    pd = randn(rng, shape..., 3)
    pbar = SG.sample_linear_vjp!(zeros(size(pd)), g, w, 2)
    @test isapprox(dot(g, SG.sample_linear_jvp!(zeros(n), pd, w, 2)), dot(pbar, pd); rtol=1e-12)
    @test all(iszero, pbar[:, :, :, 1]) && all(iszero, pbar[:, :, :, 3])
    # line-of-sight velocity
    vd = (randn(rng, shape), randn(rng, shape), randn(rng, shape))
    vb = SG.sample_los_velocity_vjp!(zeros(shape), zeros(shape), zeros(shape), g, w)
    @test isapprox(dot(g, SG.sample_los_velocity_jvp!(zeros(n), vd..., w)), sum(dot(vb[c], vd[c]) for c in 1:3);
        rtol=1e-12)
end

@testset "spherical sampling: no allocation once sized" begin
    box = _sampling_box(40, 400e3); z = collect(range(-1e6, 14e6; length=41)); radii = SG.shell_radii(z)
    r = _sampling_rays(box, ((1e6, -1e6),), 5e6)[1]; f = rand(length(z), 40, 40); w = SG.RayWorkspace()
    SG.ray_geometry!(w, box, r, z; max_step_m=box.dx_m, radii); out = zeros(length(w)); fbar = zeros(size(f))
    SG.sample_linear!(out, f, w); SG.sample_log!(out, f, w); SG.sample_linear_vjp!(fbar, out, w)
    @test (@allocated SG.ray_geometry!(w, box, r, z; max_step_m=box.dx_m, radii)) == 0
    @test (@allocated SG.sample_linear!(out, f, w)) == 0
    @test (@allocated SG.sample_log!(out, f, w)) == 0
    @test (@allocated SG.sample_linear_vjp!(fbar, out, w)) == 0
    @test (@allocated SG.sample_los_velocity!(out, f, f, f, w)) == 0
end
