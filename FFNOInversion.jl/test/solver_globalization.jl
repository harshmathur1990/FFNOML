# Regressions for projected descent, capped preconditioned steps, metric reuse, and clamped regularization.
mutable struct RecoveryProbeGradient <: AbstractObjectiveGradient
    probes::Int
end

include(joinpath(@__DIR__,"..","scripts","compare_global_solvers.jl"))

@testset "Global LM reference uses one coupled objective and complete regularization residuals" begin
    B=GlobalSolverComparison
    @test B.zero_regularization().vertical.regularize==0.0
    # Off-diagonal coupling: independent per-coordinate acceptance is not a valid substitute.
    residual(x)=[x[1]+2x[2]-3,2x[1]-x[2]-1,0.1x[1]]
    x=[0.0,0.0]; lower=fill(-5.0,2); upper=fill(5.0,2)
    r,J=B.dense_jacobian(residual,x,lower,upper;step=1e-4)
    @test J≈[1 2;2 -1;0.1 0] atol=1e-10
    result=B.global_lm(residual,x,lower,upper;iterations=8,step=1e-4)
    @test result.objective<0.02
    accepted=filter(row->row.accepted,result.history)
    @test !isempty(accepted)
    @test all(row->row.trial_objective<row.objective && row.predicted>0,accepted)
    @test all(row->row.step<=1.0+1e-12,result.history)
    # Production penalties, including the boundary enhancement, reproduced without sqrt(aggregate R).
    f=phase6_mixed_fixture([4900.0,6100.0],[-300.0,500.0])
    evaluate_objective!(f.problem,f.layout,initial_parameters(f.layout),f.context)
    rr=B.regularization_residuals(f.problem)
    penalty=regularization_penalty(f.distributed.local_atmosphere,f.problem.regularization,40e3,40e3).total
    @test sum(abs2,rr)≈penalty rtol=1e-12
    full=B.residual_function(f.problem,f.layout,f.context)
    xx=scaled_parameters(f.layout,initial_parameters(f.layout))
    @test sum(abs2,full(xx))≈evaluate_objective!(f.problem,f.layout,initial_parameters(f.layout),f.context).components.total
end
function FFNOInversion.objective_gradient!(backend::RecoveryProbeGradient,problem,layout,parameters,context;probe=nothing)
    probe===nothing && return objective_gradient!(Phase6RecoveryVJP(),problem,layout,parameters,context)
    backend.probes+=1
    ObjectiveGradientEvaluation(nothing,fill(1e-9,layout.parameter_count),1)
end

@testset "Projected descent and scaled step limits" begin
    F=FFNOInversion
    direction=[1e10,-2e9]
    F._limit_direction!(direction,2.0,0.3)
    @test norm(2direction,Inf)≈0.3
    @test direction[2]/direction[1]≈-0.2
    @test F._limit_direction!([1.0,-2.0],1.0,Inf)==[1.0,-2.0]
    @test_throws ArgumentError F._limit_direction!([Inf],1.0,1.0)

    # An initially descending direction can become ascending after clipping to the box.
    x=[0.0,0.99]; gradient=[1.0,1.0]; direction=[10.0,-11.0]
    delta=clamp.(x.+direction,0.0,1.0).-x
    @test dot(gradient,direction)<0 && dot(gradient,delta)>0
    @test !F._projected_armijo(1.0,1.0000001,gradient,delta,1e-4)
    @test !F._projected_armijo(1.0,1.0,gradient,zeros(2),1e-4)
    @test F._projected_armijo(1.0,0.9,gradient,[-0.1,-0.1],1e-4)
    @test !F._projected_armijo(1.0,Inf,gradient,[-0.1,-0.1],1e-4)
    @test F._gradient_mapping([0.0,1.0],[2.0,-3.0],zeros(2),ones(2))==zeros(2)
    @test F._lbfgs_solver(Dict{String,Any}("preconditioner_max_step"=>0.25)).preconditioner_max_step==0.25
    @test_throws ArgumentError F._validate(LBFGSSolverOptions(preconditioner_max_step=NaN))
    @test_throws ArgumentError F._validate(LBFGSSolverOptions(preconditioner_floor=1.1))
end

@testset "Recovery keeps the diagonal and tries an independent gradient" begin
    f=phase5_fixture(); layout=phase5_layout(fill(4500.0,4),[0.0,0.0])
    problem=phase5_problem(f,phase6_observation()); backend=RecoveryProbeGradient(0)
    result,log=_captured_stdout(()->lbfgs_invert!(problem,layout,backend,f.context;
        options=LBFGSSolverOptions(max_iterations=1,maximum_line_search_trials=6,
            preconditioner=:gauss_newton_diagonal,preconditioner_min_probes=2,preconditioner_max_probes=2,
            preconditioner_max_step=1e6,objective_tolerance=0.0)))
    @test backend.probes==2
    @test occursin("retaining curvature diagonal; retrying without diagonal scaling",log)
    @test !result.state.history[1].accepted
    @test result.state.history[end].accepted
    @test result.state.objective<result.state.history[1].total

    # Resource limits are checked inside probing, not only after the whole probe batch.
    for budget in (1,2)
        f=phase5_fixture(); problem=phase5_problem(f,phase6_observation()); backend=RecoveryProbeGradient(0)
        result=lbfgs_invert!(problem,layout,backend,f.context;
            options=LBFGSSolverOptions(max_iterations=2,maximum_forward_evaluations=budget,
                preconditioner=:gauss_newton_diagonal,preconditioner_min_probes=2,preconditioner_max_probes=32))
        @test result.state.termination===:maximum_forward_evaluations
        @test !result.state.converged
        @test result.state.forward_evaluations==budget
        @test backend.probes==budget-1
    end
end

@testset "Curvature provenance and interruption" begin
    f=phase6_mixed_fixture([4900.0,6100.0],[-300.0,500.0])
    parameters=initial_parameters(f.layout)
    mock=ProbeMockGradient(ones(length(parameters)),k->1.0)
    estimate=curvature_diagonal(mock,f.problem,f.layout,parameters,f.context;
        min_probes=2,max_probes=4,regularization=false)
    @test estimate.reason===:tolerance
    @test estimate.raw==estimate.data+estimate.regularization
    @test all(iszero,estimate.regularization)
    stopped=curvature_diagonal(mock,f.problem,f.layout,parameters,f.context;
        stop=()->:stop_requested,regularization=false)
    @test stopped.reason===:stop_requested && stopped.probes==0 && stopped.diagonal===nothing
end

@testset "Regularization pullback respects full-field clamps" begin
    F=FFNOInversion
    truth=phase6_mixed_fixture([5200.0,6400.0],[-600.0,900.0])
    f=phase6_mixed_fixture([4900.0,6100.0],[-300.0,500.0];observation=truth.observation)
    f.distributed.local_atmosphere.temperature[2,:,:].+=200
    problem=DistributedInversionProblem(f.model,f.workspace,f.distributed,f.observation,
        f.problem.regularization,40e3,40e3,f.context;control_layout=f.layout,reference_id="regularization-clamp")
    parameters=initial_parameters(f.layout); parameters[f.layout.ranges[1]].=7950
    x=scaled_parameters(f.layout,parameters)
    evaluate_objective!(problem,f.layout,parameters,f.context)
    analytic=F._regularization_gradient(problem,f.layout,parameters,f.context)
    penalty(y)=begin
        F.apply_control_maps!(problem,f.layout,F._physical_from_scaled(f.layout,y))
        F.distributed_regularization_penalty(problem.distributed,problem.regularization,40e3,40e3,f.context).total
    end
    h=1e-4
    finite=[(penalty(x.+h.*(1:length(x).==j))-penalty(x.-h.*(1:length(x).==j)))/(2h) for j in eachindex(x)]
    @test analytic≈finite rtol=1e-5 atol=1e-8
    regularization_curvature(problem,f.layout,parameters,f.context;probes=4)
    expected=copy(problem.distributed.local_atmosphere.temperature)
    F.apply_control_maps!(problem,f.layout,parameters)
    @test problem.distributed.local_atmosphere.temperature==expected
end
