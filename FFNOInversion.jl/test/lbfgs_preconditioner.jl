# solver.preconditioner = "gauss_newton_diagonal": the probes Jᵀz of the production adjoint, the Hutchinson estimate of
# diag(2/N JᵀJ), the adaptive number of probes, the per-(variable, node) grouping and floor, and L-BFGS on a badly
# scaled problem. The Bifrost jobs
# 3220736-3220740 (30 Nov 2026) left the chromosphere, vz and vturb where they started after 100 iterations: one
# scalar H0 for 3.2 M parameters whose curvatures differ by orders of magnitude. Uses phase6_mixed_fixture
# (phase6_production_gradient.jl).

"""Probe backend for the grouping and stopping tests: Jᵀz = f(probe) x a fixed vector."""
struct ProbeMockGradient <: AbstractObjectiveGradient
    v::Vector{Float64}
    f::Function
end
ProbeMockGradient(v)=ProbeMockGradient(v,k->Float64(k))
FFNOInversion.objective_gradient!(backend::ProbeMockGradient,problem,layout,parameters,context;probe=nothing)=
    ObjectiveGradientEvaluation(nothing,backend.f(probe)*backend.v,1)

"""Weighted residuals w (I - I_obs)/σ of the last evaluation, as one vector."""
_weighted_residuals(problem)=vec(problem.observation.inversion_weights.*(problem.workspace.output.data.-
    problem.observation.spectrum.data)./problem.observation.sigma)

@testset "L-BFGS: diagonal Gauss-Newton preconditioner" begin
    truth=phase6_mixed_fixture([5200.0,6400.0],[-600.0,900.0])
    fixture=phase6_mixed_fixture([4900.0,6100.0],[-300.0,500.0];observation=truth.observation)
    problem,layout,context=fixture.problem,fixture.layout,fixture.context
    parameters=initial_parameters(layout)
    backend=HybridAdjointObjectiveGradient(force_balance_step=2e-5)

    # a probe is Jᵀz of the weighted residuals, without the regularization: the adjoint against finite differences
    adjoint_probe=objective_gradient!(backend,problem,layout,parameters,context;probe=3).gradient
    fd_probe=objective_gradient!(FiniteDifferenceObjectiveGradient(step=2e-5),problem,layout,parameters,context;
        probe=3).gradient
    @test norm(adjoint_probe-fd_probe)/norm(fd_probe)<5e-3
    @test probe_signs(Float64,(3,4),7,context)==probe_signs(Float64,(3,4),7,context)
    @test probe_signs(Float64,(3,4),7,context)!=probe_signs(Float64,(3,4),8,context)
    @test all(s->abs(s)==1,probe_signs(Float64,(50,),1,context))
    # independent probes: neither equal nor negated, and balanced (a hash-parity generator gave both)
    signs=[probe_signs(Float64,(10000,),k,context) for k in 1:4]
    for i in 1:4, j in i+1:4
        @test abs(sum(signs[i].*signs[j]))<400
    end
    @test all(s->abs(sum(s))<400,signs)

    # Hutchinson: the probe mean approaches diag(2/N JᵀJ), J by central differences of the weighted residuals
    center=scaled_parameters(layout,parameters); h=1e-4; J=zeros(problem.active_residual_count,length(center))
    for j in eachindex(center)
        plus=copy(center); plus[j]+=h; minus=copy(center); minus[j]-=h
        evaluate_objective!(problem,layout,FFNOInversion._physical_from_scaled(layout,plus),context); rp=_weighted_residuals(problem)
        evaluate_objective!(problem,layout,FFNOInversion._physical_from_scaled(layout,minus),context); rm=_weighted_residuals(problem)
        J[:,j]=(rp-rm)/(2h)
    end
    exact=2/problem.active_residual_count*vec(sum(abs2,J;dims=1))
    estimate=curvature_diagonal(backend,problem,layout,parameters,context;min_probes=200,max_probes=200,
        grouping=:parameter,floor=1e-12,regularization=false)
    @test estimate.probes==200 && all(abs.(estimate.diagonal./exact.-1).<0.35)
    @test evaluate_objective!(problem,layout,parameters,context).components.total ≈
        objective_gradient!(backend,problem,layout,parameters,context).evaluation.components.total

    # the regularization's curvature: its probes against second differences of the penalty (quadratic in the fields;
    # pgas held, as in the probes)
    penalty(p)=(FFNOInversion.apply_control_maps!(problem,layout,FFNOInversion._physical_from_scaled(layout,p));
        FFNOInversion.distributed_regularization_penalty(problem.distributed,problem.regularization,problem.dx_m,
            problem.dy_m,context).total)
    hr=1e-2; exact_regularization=[(penalty(center.+hr.*(1:length(center).==j))-2penalty(center)+
        penalty(center.-hr.*(1:length(center).==j)))/hr^2 for j in eachindex(center)]
    probed=regularization_curvature(problem,layout,parameters,context;probes=400)
    @test all(exact_regularization.>0) && all(abs.(probed./exact_regularization.-1).<0.3)
    @test evaluate_objective!(problem,layout,parameters,context).components.total ≈
        objective_gradient!(backend,problem,layout,parameters,context).evaluation.components.total   # fields restored
    with=curvature_diagonal(backend,problem,layout,parameters,context;min_probes=4,max_probes=4,grouping=:parameter,floor=1e-12)
    without=curvature_diagonal(backend,problem,layout,parameters,context;min_probes=4,max_probes=4,grouping=:parameter,
        floor=1e-12,regularization=false)
    @test with.diagonal≈without.diagonal.+regularization_curvature(problem,layout,parameters,context)

    # grouping: per (variable, node) means over the columns, then the floor
    turbulence=NodeField(reshape([1.0,2.0,3.0,4.0],2,2,1),[-5.0,-1.0])
    wide=ControlMapLayout(ControlMapSpec(:vturb,turbulence;lower=0.0,upper=10.0,scale=1.0))
    mock=ProbeMockGradient([1.0,10.0,3.0,30.0])        # node 1: columns 1.0 and 3.0; node 2: 10.0 and 30.0
    scale=2/problem.active_residual_count*(1+4)/2      # 2/N x mean of probe² over probes 1, 2
    two=(min_probes=2,max_probes=2,regularization=false)
    grouped=curvature_diagonal(mock,problem,wide,initial_parameters(wide),context;two...,grouping=:node,floor=1e-9).diagonal
    @test grouped≈scale*[5.0,500.0,5.0,500.0]
    single=curvature_diagonal(mock,problem,wide,initial_parameters(wide),context;two...,grouping=:parameter,floor=1e-9).diagonal
    @test single≈scale*[1.0,100.0,9.0,900.0]
    floored=curvature_diagonal(mock,problem,wide,initial_parameters(wide),context;two...,grouping=:parameter,floor=0.5).diagonal
    @test floored≈max.(single,0.5*maximum(single))                # the floor: a fraction of the largest

    # adaptive stopping: probes that agree stop at min_probes; probes that keep disagreeing run to max_probes
    errors=Float64[]
    steady=curvature_diagonal(ProbeMockGradient([1.0,2.0,3.0,4.0],k->1.0),problem,wide,initial_parameters(wide),context;
        min_probes=3,max_probes=32,tolerance=0.1,report=(k,e)->push!(errors,e),regularization=false)
    @test steady.probes==3 && steady.error==0 && isinf(errors[1]) && length(errors)==3
    noisy=curvature_diagonal(ProbeMockGradient([1.0,2.0,3.0,4.0],k->isodd(k) ? 1.0 : 3.0),problem,wide,
        initial_parameters(wide),context;min_probes=2,max_probes=7,tolerance=0.01,regularization=false)
    @test noisy.probes==7 && noisy.error>0.01
    # its error shrinks as 1/sqrt(k): squares alternating 1, 9 have relative standard error 0.8/sqrt(k-1) at even k,
    # first below 0.2 at k = 18
    @test curvature_diagonal(ProbeMockGradient([1.0,2.0,3.0,4.0],k->isodd(k) ? 1.0 : 3.0),problem,wide,
        initial_parameters(wide),context;min_probes=2,max_probes=64,tolerance=0.2,regularization=false).probes==18
    @test_throws ArgumentError curvature_diagonal(mock,problem,wide,initial_parameters(wide),context;min_probes=5,max_probes=4,
        regularization=false)

    # L-BFGS on a badly scaled layout (vz in units of 10 m/s): the preconditioned run gets further in the same iterations
    temperature=NodeField(reshape([4900.0,6100.0],2,1,1),[-5.0,-1.0]); vz=NodeField(reshape([-300.0,500.0],2,1,1),[-5.0,-1.0])
    skewed=ControlMapLayout(ControlMapSpec(:temperature,temperature;lower=3500.0,upper=8000.0,scale=1000.0),
        ControlMapSpec(:vz,vz;lower=-5000.0,upper=5000.0,scale=10.0))
    # Isolate curvature scaling here; step-budget/recovery behavior has its own regressions.
    base=(max_iterations=4,history_length=3,gradient_tolerance=1e-12,objective_tolerance=0.0,initial_step=1.0,
        preconditioner_max_step=Inf,
        maximum_line_search_trials=20)
    plain=lbfgs_invert!(problem,skewed,backend,context;options=LBFGSSolverOptions(;base...))
    preconditioned,log=_captured_stdout(()->lbfgs_invert!(problem,skewed,backend,context;
        options=LBFGSSolverOptions(;base...,preconditioner=:gauss_newton_diagonal,preconditioner_max_probes=8)))
    @test preconditioned.state.objective<plain.state.objective
    @test occursin("LBFGS preconditioner probe=1 relative_error=Inf tolerance=0.2",log)
    @test occursin(r"LBFGS preconditioner probes=[2-8] seconds=",log) && occursin("log10 curvature per node: temperature=[",log)
    println("LBFGS_PRECONDITIONER plain=$(plain.state.objective) preconditioned=$(preconditioned.state.objective)")

    # adaptive: plain L-BFGS until it stalls, then per node, then per parameter. On the badly scaled layout plain L-BFGS
    # stalls at an objective ~3e3 (iteration 5); the adaptive run switches twice and reaches ~1e-3 (probe on hyades14)
    stall=(;base...,max_iterations=40,objective_tolerance=1e-2,objective_patience=2)
    stuck=lbfgs_invert!(problem,skewed,backend,context;options=LBFGSSolverOptions(;stall...))
    @test stuck.state.termination===:objective_tolerance
    mktempdir() do directory
        checkpoint=joinpath(directory,"inversion.checkpoint")
        adaptive,adaptive_log=_captured_stdout(()->lbfgs_invert!(problem,skewed,backend,context;
            options=LBFGSSolverOptions(;stall...,preconditioner=:adaptive,preconditioner_max_probes=8,checkpoint_path=checkpoint)))
        @test adaptive.state.termination===:objective_tolerance && !adaptive.state.converged
        @test adaptive.state.objective<1e-3*stuck.state.objective
        @test occursin("stalled (objective_patience) with preconditioner=none: switching to the diagonal Gauss-Newton "*
            "preconditioner, grouping=node",adaptive_log)
        @test occursin("with preconditioner=node: switching to the diagonal Gauss-Newton preconditioner, grouping=parameter",
            adaptive_log)
        @test findfirst("grouping=node",adaptive_log)[1]<findfirst("grouping=parameter",adaptive_log)[1]
        @test !occursin("preconditioner probe=",split(adaptive_log,"grouping=node")[1])   # no probes before the first stall
        @test read(checkpoint*".preconditioner",String)=="parameter"
        # a resumed run continues at the stage it reached: probes at once, per parameter
        _,resumed_log=_captured_stdout(()->lbfgs_invert!(problem,skewed,backend,context;restart=true,
            options=LBFGSSolverOptions(;stall...,max_iterations=adaptive.state.iteration,preconditioner=:adaptive,
                preconditioner_max_probes=8,checkpoint_path=checkpoint)))
        @test !occursin("switching",resumed_log)
    end
    @test FFNOInversion._lbfgs_solver(Dict{String,Any}("preconditioner"=>"adaptive")).preconditioner===:adaptive

    # the TOML keys
    solver=FFNOInversion._lbfgs_solver(Dict{String,Any}("preconditioner"=>"gauss_newton_diagonal",
        "preconditioner_min_probes"=>3,"preconditioner_max_probes"=>16,"preconditioner_tolerance"=>0.1,
        "preconditioner_grouping"=>"parameter","preconditioner_floor"=>0.1,"preconditioner_refresh"=>20))
    @test solver.preconditioner===:gauss_newton_diagonal && solver.preconditioner_min_probes==3 &&
        solver.preconditioner_max_probes==16 && solver.preconditioner_tolerance==0.1 &&
        solver.preconditioner_grouping===:parameter && solver.preconditioner_floor==0.1 && solver.preconditioner_refresh==20
    defaults=FFNOInversion._lbfgs_solver(Dict{String,Any}())
    @test defaults.preconditioner===:none && defaults.preconditioner_min_probes==2 && defaults.preconditioner_max_probes==32
    @test_throws ArgumentError FFNOInversion._lbfgs_solver(Dict{String,Any}("preconditioner"=>"bfgs"))
    @test_throws ArgumentError FFNOInversion._validate(LBFGSSolverOptions(preconditioner_min_probes=0))
    @test_throws ArgumentError FFNOInversion._validate(LBFGSSolverOptions(preconditioner_min_probes=8,preconditioner_max_probes=4))
end
