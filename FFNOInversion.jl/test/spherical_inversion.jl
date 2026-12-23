using Test
using LinearAlgebra
using Random
import FFNOInversion as SG

# Spherical geometry, Phase 7 (docs/views.md): inversions with spherical datasets. The
# full residual's JVP and VJP through the spherical views (the column tangent onto the mesh atmosphere, the rays, the
# detector images) against each other and against finite differences, alone and mixed with Cartesian views.
# Ranks: test/mpi_spherical_inversion_worker.jl.

isdefined(Main, :_spherical_inversion_problem) || include("spherical_inversion_fixtures.jl")

@testset "spherical inversion: the full residual's JVP and VJP ($(mixed ? "mixed with Cartesian views" : "spherical"))" for
        mixed in (false, true)
    mktempdir() do dir
        f = _spherical_inversion_problem(dir; mixed, horizontal=1e-3)
        @test f.problem.model.synthesizer isa SG.SphericalViewsSynthesizer
        @test SG.supports_analytic_derivatives(f.problem.model.synthesizer)
        p = SG.initial_parameters(f.layout); x = SG.scaled_parameters(f.layout, p); rng = MersenneTwister(31)
        linear = SG.coupled_residual_linearization(f.problem, f.layout, p, f.context)
        v = randn(rng, length(p)); w = randn(rng, length(linear.residual))
        jv = SG.residual_jvp(linear, v); jtw = SG.residual_vjp(linear, w)
        @test dot(jv, w) ≈ dot(v, jtw) rtol = 1e-10
        # the data rows against central differences of the residuals themselves
        n = linear.data_length; h = 1e-5
        fd = (_data_residual(f, x .+ h .* v) .- _data_residual(f, x .- h .* v)) ./ 2h
        lin = SG.coupled_residual_linearization(f.problem, f.layout, p, f.context)
        jv = SG.residual_jvp(lin, v)
        println("spherical inversion ($(mixed ? "mixed" : "spherical")): |Jv| = $(norm(jv[1:n])), ",
            "|Jv - FD| / |Jv| = $(norm(jv[1:n] .- fd) / norm(jv[1:n]))")
        @test norm(jv[1:n] .- fd) <= 1e-6 * norm(jv[1:n])
        # the spherical dataset's rows respond (they hold most of the data)
        @test norm(jv[1:n]) > 0
        # the objective along v against 2 Jᵀr · v
        ep = SG.evaluate_objective!(f.problem, f.layout, SG._physical_from_scaled(f.layout, x .+ h .* v), f.context)
        em = SG.evaluate_objective!(f.problem, f.layout, SG._physical_from_scaled(f.layout, x .- h .* v), f.context)
        lin = SG.coupled_residual_linearization(f.problem, f.layout, p, f.context)
        @test dot(2SG.residual_vjp(lin, lin.residual), v) ≈ (ep.components.total - em.components.total) / 2h rtol = 1e-6
    end
end

@testset "spherical inversion: a trial outside the EOS table is rejected" begin
    mktempdir() do dir
        problem, layout, context, _ = _spherical_inversion_problem(dir)
        forward() = SG.forward!(problem.workspace, problem.model, problem.distributed, context)
        a = problem.distributed.local_atmosphere; T0 = copy(a.temperature)
        first_ = forward(); @test first_.valid; spectrum = copy(first_.spectrum.data)
        table = SG.WittBifrostEOS.load_table(MESH_EOS_TABLE)
        @test_throws SG.NonFiniteFeaturesError SG._mesh_lnP(table, log(300.0), log(3e-4))
        cold = findfirst(>(-0.5), SG.native_depth(a.grid)); nz = size(T0, 1)
        for k in (cold, nz)                         # inside a column (its P on the mesh), and at its bottom (the deep extension)
            a.temperature .= T0; a.temperature[k, 3, 4] = 300.0
            r = forward(); @test !r.valid && r.reason === :nonfinite_features
            a.temperature .= T0; r = forward(); @test r.valid && r.spectrum.data == spectrum
        end
        # the objective of such a trial is Inf, and the next one is not affected
        p = SG.initial_parameters(layout); J = SG.evaluate_objective!(problem, layout, p, context).components.total
        @test isfinite(J) && SG.evaluate_objective!(problem, layout, p, context).components.total == J
        # a checkpoint's operator identity holds a spherical dataset's spectral response
        sub = mkpath(joinpath(dir, "narrow"))
        other, _, _, _ = _spherical_inversion_problem(sub; edit! = d -> (d["datasets"][1]["spectral_response"] =
            Dict{String,Any}("type" => "gaussian", "fwhm_angstrom" => 0.02)))
        @test SG._camera_checkpoint_signature(problem.model; data=false) != SG._camera_checkpoint_signature(other.model; data=false)
    end
end

@testset "spherical inversion: controls no valid sample reaches are held" begin
    mktempdir() do dir
        f = _spherical_inversion_problem(dir; hold=true, horizontal=1e-2, controls=(12, 10), pixel=0.02, detector=(6, 4))
        held = f.layout.held; p = SG.initial_parameters(f.layout)
        # the detector (6 × 4 pixels of 0.02″) sees part of the 12 × 10 box: some columns are reached, some not
        @test 0 < count(held) < length(held)
        # the same nodes for each variable and vertical node, from the coverage of the valid pixels' rays
        o = f.problem.model.observation; d = only(o.datasets); v = d.view
        covered = SG.spherical_coverage(v, SG.pixel_rays(v, d.table, [d.op.kernel]); weak_rays=1).covered
        reached = SG.control_columns(SG.SphericalCoverage(zeros(Int32, 0, 0, 0), zeros(Int32, 0, 0), zeros(0, 0), covered,
            fill(false, size(covered)), 1, 0.0), 12, 10)
        @test reached == covered
        for range in f.layout.ranges
            @test reshape(held[range], 3, 12, 10) == repeat(reshape(.!reached, 1, 12, 10), 3, 1, 1)
        end
        # held nodes have no tangent and no cotangent, here with horizontal regularisation coupling them to the others
        linear = SG.coupled_residual_linearization(f.problem, f.layout, p, f.context); rng = MersenneTwister(5)
        @test all(iszero, SG.residual_jvp(linear, randn(rng, length(p)) .* held))
        g = SG.residual_vjp(linear, randn(rng, length(linear.residual)))
        @test all(iszero, g[held]) && !all(iszero, g[.!held])
        # an LM step moves the reached nodes and none of the held ones
        result = SG.lm_invert!(f.problem, f.layout, f.context; initial=p, options=f.config.solver)
        q = result.state.parameters
        @test maximum(abs.(q[held] .- p[held])) <= 1e-12 * maximum(abs, p)        # the scaling's round-off
        @test maximum(abs.(q[.!held] .- p[.!held])) > 1
    end
end

@testset "spherical inversion: synthetic recovery (well covered, weak and unreached columns)" begin
    # The truth is the start moved by node corrections of the control layout, observed only through its spherical
    # detector image; the start is the prior through the value nodes, no truth. The toy line is opaque over ±0.2 Å, so
    # the image is measured out to ±3 Å: its wings see the deeper temperature nodes. The deeper vz nodes have no Doppler
    # signal in any of it and are not perturbed (T ± 150 K at every node, vz ± 600 m/s at the top node). The three
    # temperature nodes respond alike, so the data fix some of their combinations only weakly: the gate is the error in
    # the combinations they determine (right singular vectors of the data Jacobian above 1% of the largest), with the
    # error in the columns of each coverage class reported. The horizontal weight is per (gradient per metre)²:
    # 10⁹ ≈ dx² weighs a step of one scale between neighbours as one.
    mktempdir() do dir
        # 72 controls (4 × 3 nodes, 3 heights, T and vlos), 48 of them seen, against 336 data (8 × 6 pixels of 0.03″,
        # 7 wavelengths)
        kw = (controls=(4, 3), pixel=0.03, detector=(8, 6), measured=[6559.7, 6561.2, 6562.2, 6562.7, 6563.2, 6564.2, 6565.7],
            line=(6559.7, 0.5, 13))
        mkpath(joinpath(dir, "truth")); f0 = _spherical_inversion_problem(joinpath(dir, "truth"); kw...)
        p0 = SG.initial_parameters(f0.layout); δ = zero(p0); n = 3
        for (spec, range) in zip(f0.layout.specs, f0.layout.ranges), b in 1:3, a in 1:4, node in 1:n
            spec.variable === :vlos && node > 1 && continue
            amplitude = spec.variable === :temperature ? 150.0 : 600.0
            δ[range[node+(a-1)*n+(b-1)*n*4]] = amplitude * sin(2pi * a / 4 + node) * cos(2pi * b / 3 + 0.5)
        end
        # the data Jacobian at the start, in scaled controls, and its well-determined right singular vectors
        lin = SG.coupled_residual_linearization(f0.problem, f0.layout, p0, f0.context); N = length(p0)
        J = reduce(hcat, (SG.residual_jvp(lin, (e = zeros(N); e[i] = 1.0; e))[1:lin.data_length] for i in 1:N))
        F = svd(J); V = F.V[:, F.S .> 1e-2 * F.S[1]]
        determined(p) = norm(V' * (SG.scaled_parameters(f0.layout, p) .- SG.scaled_parameters(f0.layout, p0 .+ δ)))
        SG.apply_control_maps!(f0.problem, f0.layout, p0); start = deepcopy(f0.problem.distributed.local_atmosphere)
        SG.apply_control_maps!(f0.problem, f0.layout, p0 .+ δ); truth = deepcopy(f0.problem.distributed.local_atmosphere)
        for horizontal in (0.0, 1e7)
            sub = joinpath(dir, "h$horizontal"); mkpath(sub)
            f = _spherical_inversion_problem(sub; kw..., truth, hold=true, horizontal, iterations=6)
            o = f.problem.model.observation; d = only(o.datasets); v = d.view
            c = SG.spherical_coverage(v, SG.pixel_rays(v, d.table, [d.op.kernel]); weak_rays=4)
            classes = (well=c.covered .& .!c.weak, weak=c.weak, unreached=.!c.covered)
            t = @elapsed result = SG.lm_invert!(f.problem, f.layout, f.context; initial=SG.initial_parameters(f.layout),
                options=f.config.solver)
            q = result.state.parameters
            SG.apply_control_maps!(f.problem, f.layout, q); a = f.problem.distributed.local_atmosphere
            report = Dict(k => (T=(_column_rms(start.temperature, truth.temperature, m), _column_rms(a.temperature, truth.temperature, m)),
                vz=(_column_rms(start.vz, truth.vz, m), _column_rms(a.vz, truth.vz, m)), columns=count(m)) for (k, m) in pairs(classes))
            e = (determined(p0), determined(q))
            println("spherical recovery, horizontal = $horizontal, $(round(t; digits=1)) s, held $(count(f.layout.held)), ",
                "objective $(result.state.objective), $(size(V, 2)) determined combinations, error (start, final) ",
                "$(round.(e; sigdigits=3)): ", join(("$k: $(r.columns) columns, T rms $(round.(r.T; sigdigits=3)) K, " *
                    "vz rms $(round.(r.vz; sigdigits=3)) m/s" for (k, r) in report), "; "))
            @test e[2] < 0.1 * e[1]
        end
    end
end
