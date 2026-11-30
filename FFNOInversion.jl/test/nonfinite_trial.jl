# A trial atmosphere whose FFNO input holds NaN or Inf is an infeasible trial (objective Inf, rejected by the line
# search), not an error: a regularized FALC run died on one (stic10_reg01_rh_cool, 30 Nov 2026). Uses phase5_fixture,
# phase5_layout, phase5_problem (phase5_inversion.jl) and phase6_observation (phase6_gradients_solver.jl).

"""The phase 5 mock populations, raising NonFiniteFeaturesError (as population_features does on NaN/Inf input) where
the temperature exceeds `limit`."""
struct HotNaNPopulations <: AbstractPopulationModel
    limit::Float64
end
function FFNOInversion.predict_populations!(out::AbstractArray{T,4},model::HotNaNPopulations,a::Atmosphere3D,
        cache=nothing) where T
    maximum(a.temperature)>model.limit && throw(NonFiniteFeaturesError("FFNO features contain NaN or Inf"))
    predict_populations!(out,MockPopulationModel(1e10),a)
end

@testset "A non-finite FFNO input is an infeasible trial, not an error" begin
    a=phase5_fixture().distributed.local_atmosphere      # built finite (the constructor checks), then corrupted
    bad=Atmosphere3D(a.grid,copy(a.temperature),a.vx,a.vy,a.vz,a.vturb;rho=fill(1e-5,size(a.temperature)),
        ne=fill(1e17,size(a.temperature)),z=zeros(size(a.temperature)))
    bad.temperature[1]=NaN
    @test_throws NonFiniteFeaturesError population_features(bad)

    fixture=phase5_fixture(); m=fixture.model
    model=HybridForwardModel(LocalDistributedPopulationModel(HotNaNPopulations(7000.0),1),m.redistribution,m.synthesizer,
        m.observation,m.equilibrium,m.capabilities)
    fixture=merge(fixture,(model=model,)); problem=phase5_problem(fixture,phase6_observation())
    hot=phase5_layout(fill(7500.0,4),[0.0,0.0])
    @test isinf(evaluate_objective!(problem,hot,initial_parameters(hot),fixture.context).components.total)
    result=forward!(fixture.workspace,model,fixture.distributed,fixture.context)
    @test !result.valid && result.reason===:nonfinite_features
    cool=phase5_layout(fill(5500.0,4),[0.0,0.0])
    @test isfinite(evaluate_objective!(problem,cool,initial_parameters(cool),fixture.context).components.total)
    @test forward!(fixture.workspace,model,fixture.distributed,fixture.context).reason===:none

    # L-BFGS from below the limit towards a truth above it: trials past the limit are rejected, the run continues
    fixture=phase5_fixture(); fixture=merge(fixture,(model=model,))
    result=lbfgs_invert!(phase5_problem(fixture,phase6_observation()),phase5_layout(fill(5000.0,4),[0.0,0.0]),
        Phase6RecoveryVJP(),fixture.context;options=LBFGSSolverOptions(max_iterations=5,initial_step=50.0))
    @test result.state.iteration>=1 && isfinite(result.state.objective)
    @test maximum(result.state.parameters[1:4])<=7000.0
end
