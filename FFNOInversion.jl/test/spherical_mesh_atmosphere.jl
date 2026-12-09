using Test
using Random
using FFNOInversion
import FFNOInversion as SG
import WittBifrostEOS

# Spherical geometry, Phase 2 (docs/spherical-geometry/implementation.md §5, §12): the mesh atmosphere carries every
# synthesis field; its JVP matches finite differences and its VJP is the JVP's transpose, for linear and cubic
# column <-> mesh interpolation; adaptive meshes and given hydrogen on per-column heights are refused.

isdefined(Main, :SmoothMeshTestPopulations) || include(joinpath(@__DIR__, "population_mesh.jl"))

"""The population-mesh test atmosphere (log τ500, HSE-like heights per column) with vturb and B. Its τ = 1 heights
(2×10⁴ y) fall exactly on 20 km mesh heights, where linear interpolation has a kink and a central difference averages
the two one-sided slopes; the heights are therefore moved 3.7 m off the mesh."""
function _spherical_test_atmosphere(; magnetic=true)
    a = mesh_test_atmosphere(); nz, nx, ny = size(a.temperature)
    f(g) = [g(k, x, y) for k in 1:nz, x in 1:nx, y in 1:ny]
    B = magnetic ? MagneticField3D(f((k, x, y) -> 120cos(0.1k - y)), f((k, x, y) -> -80sin(0.2k + x)),
        f((k, x, y) -> 300 + 50cos(0.15k + x - y))) : nothing
    Atmosphere3D(a.grid, a.temperature, a.vx, a.vy, a.vz, f((k, x, y) -> 1500 + 300sin(0.2k + x)); magnetic_field=B,
        rho=a.rho, ne=a.ne, z=a.z .+ 3.7, logtau500=a.logtau500)
end

"""The same atmosphere moved along the column tangents by ε (features in their units: T, v, log10 nₑ, log10 ρ)."""
function _moved(a, ε, fd, zd, vtd, Bd)
    B = a.magnetic_field === nothing ? nothing : MagneticField3D(a.magnetic_field.Bx .+ ε .* Bd[1],
        a.magnetic_field.By .+ ε .* Bd[2], a.magnetic_field.Bz .+ ε .* Bd[3])
    Atmosphere3D(a.grid, a.temperature .+ ε .* fd[1, :, :, :], a.vx .+ ε .* fd[2, :, :, :], a.vy .+ ε .* fd[3, :, :, :],
        a.vz .+ ε .* fd[4, :, :, :], a.vturb .+ ε .* vtd; magnetic_field=B, rho=a.rho .* exp10.(ε .* fd[6, :, :, :]),
        ne=a.ne .* exp10.(ε .* fd[5, :, :, :]), z=a.z .+ ε .* zd, logtau500=a.logtau500)
end

const _SPHERICAL_FIELDS = (:temperature, :vx, :vy, :vz, :vturb, :pgas, :rho, :ne, :populations)

function _spherical_test_model(interpolation)
    eos = WittBifrostEOS.load_table(MESH_EOS_TABLE)
    config = PopulationMeshConfig(bottom_m=-1e6, top_m=3e6, spacing_m=2e4, uniform_top_m=2e6, stretch=1.05,
        max_spacing_m=5e4, interpolation=interpolation)
    inner = SmoothMeshTestPopulations([0.8 0.1 -0.2 0.3 1.1 0.9; -0.5 0.2 0.1 -0.4 0.7 1.3], [0.4, -0.6])
    MeshPopulationModel(inner, config, eos, 274.0; log=false), eos, config
end

@testset "spherical mesh atmosphere: every synthesis field" begin
    model, eos, _ = _spherical_test_model(:linear); a = _spherical_test_atmosphere(); nz, nx, ny = size(a.temperature)
    m = SG.spherical_mesh_atmosphere(model, a; levels=2)
    @test m.z == reverse(model.mesh) && issorted(m.z)
    f = SG._mesh_features(model, a); up(x) = reverse(x; dims=1)
    # T, v, nₑ, ρ are the FFNO features (with the corona and the deep extension); the populations the mesh prediction
    @test m.temperature == up(f[1, :, :, :]) && m.vx == up(f[2, :, :, :]) && m.vy == up(f[3, :, :, :]) &&
          m.vz == up(f[4, :, :, :])
    @test m.ne == exp10.(up(f[5, :, :, :])) && m.rho == exp10.(up(f[6, :, :, :]))
    @test m.populations ≈ up(Float64.(model.last_populations)) rtol = 1e-15
    # P = P_EOS(T, ρ) everywhere on the mesh
    @test maximum(abs(WittBifrostEOS.state(eos, log(m.temperature[I]), log(m.pgas[I]))[1] - log(m.rho[I]))
                  for I in CartesianIndices(m.pgas)) < 1e-10
    # vturb and B: held above each column's top and below its bottom
    for x in 1:nx, y in 1:ny
        @test m.vturb[end, x, y] == a.vturb[1, x, y] && m.vturb[1, x, y] == a.vturb[nz, x, y]
        @test m.magnetic[3][end, x, y] == a.magnetic_field.Bz[1, x, y] && m.magnetic[1][1, x, y] == a.magnetic_field.Bx[nz, x, y]
    end
    # log copies
    @test m.log_temperature == log.(m.temperature) && m.log_pgas == log.(m.pgas) && m.log_populations == log.(m.populations)
    @test m.h_neutral === nothing
    # without B
    @test SG.spherical_mesh_atmosphere(model, _spherical_test_atmosphere(magnetic=false); levels=2).magnetic === nothing
end

@testset "spherical mesh atmosphere: JVP against finite differences, VJP its transpose ($interp)" for interp in (:linear, :cubic)
    model, _, _ = _spherical_test_model(interp); a = _spherical_test_atmosphere(); nz, nx, ny = size(a.temperature)
    rng = MersenneTwister(11); shape = (nz, nx, ny)
    fd = zeros(6, shape...)
    fd[1, :, :, :] .= 50 .* randn(rng, shape); for c in 2:4; fd[c, :, :, :] .= 100 .* randn(rng, shape); end
    fd[5, :, :, :] .= 0.01 .* randn(rng, shape); fd[6, :, :, :] .= 0.01 .* randn(rng, shape)
    zd = 1e3 .* randn(rng, shape); vtd = 100 .* randn(rng, shape); Bd = ntuple(_ -> 10 .* randn(rng, shape), 3)
    jvp = SG.spherical_mesh_jvp(model, a, fd, zd, vtd, Bd; levels=2)
    ε = 1e-4
    plus = SG.spherical_mesh_atmosphere(model, _moved(a, ε, fd, zd, vtd, Bd); levels=2)
    minus = SG.spherical_mesh_atmosphere(model, _moved(a, -ε, fd, zd, vtd, Bd); levels=2)
    for name in _SPHERICAL_FIELDS
        difference = (getfield(plus, name) .- getfield(minus, name)) ./ 2ε; tangent = getfield(jvp, name)
        @test maximum(abs.(difference .- tangent)) <= 1e-5 * max(maximum(abs.(tangent)), 1e-300)
    end
    for i in 1:3
        difference = (plus.magnetic[i] .- minus.magnetic[i]) ./ 2ε
        @test maximum(abs.(difference .- jvp.magnetic[i])) <= 1e-6 * maximum(abs.(jvp.magnetic[i]))
    end
    # transpose: ⟨bar, J t⟩ = ⟨Jᵀ bar, t⟩
    nm = length(model.mesh); r(dims...) = randn(rng, dims...)
    bar = (temperature=r(nm, nx, ny), vx=r(nm, nx, ny), vy=r(nm, nx, ny), vz=r(nm, nx, ny), vturb=r(nm, nx, ny),
           pgas=r(nm, nx, ny) ./ maximum(abs.(jvp.pgas)), rho=r(nm, nx, ny) ./ maximum(abs.(jvp.rho)),
           ne=r(nm, nx, ny) ./ maximum(abs.(jvp.ne)), magnetic=ntuple(_ -> r(nm, nx, ny), 3), populations=r(nm, nx, ny, 2))
    lhs = sum(sum(getfield(bar, n) .* getfield(jvp, n)) for n in _SPHERICAL_FIELDS) +
          sum(sum(bar.magnetic[i] .* jvp.magnetic[i]) for i in 1:3)
    feature_bar, z_bar, vturb_bar, B_bar = SG.spherical_mesh_vjp(model, a, bar; levels=2)
    rhs = sum(feature_bar .* fd) + sum(z_bar .* zd) + sum(vturb_bar .* vtd) + sum(sum(B_bar[i] .* Bd[i]) for i in 1:3)
    @test isapprox(lhs, rhs; rtol=1e-10)
end

@testset "spherical mesh atmosphere: refusals and shared height grids" begin
    model, eos, config = _spherical_test_model(:linear); a = _spherical_test_atmosphere()
    # an adaptive mesh changes with the state
    adaptive = MeshPopulationModel(model.inner, PopulationMeshConfig(bottom_m=-1e6, top_m=3e6, spacing_m=2e4,
        uniform_top_m=2e6, stretch=1.05, max_spacing_m=5e4, adaptive=true), eos, 274.0; log=false)
    @test_throws ArgumentError SG.spherical_mesh_atmosphere(adaptive, a; levels=2)
    # given hydrogen on columns with their own heights: no rule above or below a column
    given = Atmosphere3D(a.grid, a.temperature, a.vx, a.vy, a.vz, a.vturb; rho=a.rho, ne=a.ne, z=a.z,
        logtau500=a.logtau500, h_neutral=a.rho .* 1e26, h_proton=a.ne)
    err = try SG.spherical_mesh_atmosphere(model, given; levels=2); nothing catch e; e end
    @test err isa ArgumentError && occursin("own heights", err.msg) && occursin("hydrogen", err.msg)
    @test_throws ArgumentError SG.spherical_mesh_atmosphere(a)      # log τ500 columns go through the mesh
    # a native height grid shared by every column (top first, as in MULTI3D files): used as it is, ascending
    nz, nx, ny = 20, 3, 2; z = collect(range(2e6, -5e5; length=nz)); f(g) = [g(k, x, y) for k in 1:nz, x in 1:nx, y in 1:ny]
    grid = Grid3D(VerticalAxis(:z_m, z), collect(0.0:nx-1) .* 4.8e4, collect(0.0:ny-1) .* 4.8e4)
    T = f((k, x, y) -> 4000.0 + 100k + x); pos = f((k, x, y) -> exp(-0.3k + 0.1x * y))
    native = Atmosphere3D(grid, T, f((k, x, y) -> sin(k)), f((k, x, y) -> cos(k)), f((k, x, y) -> k * 1.0), f((k, x, y) -> 1e3);
        pgas=1e4 .* pos, rho=1e-4 .* pos, ne=1e18 .* pos, z=repeat(reshape(z, nz, 1, 1), 1, nx, ny),
        h_neutral=1e22 .* pos, h_proton=1e18 .* pos)
    pops = rand(MersenneTwister(3), nz, nx, ny, 3) .+ 0.1
    m = SG.spherical_mesh_atmosphere(native, pops)
    @test m.z == reverse(z) && m.temperature == reverse(T; dims=1) && m.vz == reverse(native.vz; dims=1)
    @test m.h_neutral == reverse(native.h_neutral; dims=1) && m.log_h_proton == log.(reverse(native.h_proton; dims=1))
    @test m.populations == reverse(pops; dims=1) && m.log_populations == log.(m.populations)
    # one array per species, as a run with several atoms gathers them
    species = SG.spherical_mesh_atmosphere(native, Dict{Symbol,Any}(:H => pops, :CA => 2 .* pops))
    @test species.populations[:H] == m.populations && species.populations[:CA] == 2 .* m.populations
    @test species.log_populations[:CA] == log.(species.populations[:CA])
    perheight = Atmosphere3D(grid, T, native.vx, native.vy, native.vz, native.vturb; pgas=native.pgas, rho=native.rho,
        ne=native.ne, z=native.z, column_heights=true)
    @test_throws ArgumentError SG.spherical_mesh_atmosphere(perheight)
end
