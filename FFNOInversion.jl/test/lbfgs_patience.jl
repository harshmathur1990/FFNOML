# solver.objective_patience: objective_tolerance ends the run only after that many consecutive accepted iterations each
# meet it, so one slow iteration does not stop it (the Bifrost H-alpha job 3220517 stopped on a single half step at
# chi2 84, 30 Nov 2026). Uses phase5_fixture/phase6_observation (phase 5/6 tests) and _captured_stdout
# (soft_stop_resume.jl). With objective_tolerance = 0.02 the phase 5 recovery's relative changes are 0.037 at
# iteration 4, then 0.010, 2.7e-5, 4.7e-6, ... from iteration 5.

_patience_record(iteration,total,accepted=true)=
    FFNOInversion.LBFGSIterationRecord(iteration,iteration,total,total,0.0,1.0,1.0,1,0,accepted)

@testset "L-BFGS: objective_patience needs consecutive small changes" begin
    streak=FFNOInversion._objective_streak
    records=[_patience_record(1,100.0),_patience_record(2,50.0),_patience_record(3,49.99),_patience_record(4,49.98)]
    @test streak(records,1e-3)==2                                  # 50 -> 49.99 -> 49.98; 100 -> 50 is not small
    @test streak(records,0.0)==0
    @test streak(records[1:1],1e-3)==0 && streak(eltype(records)[],1e-3)==0
    failed=[records[1:2];_patience_record(3,50.0,false);_patience_record(3,49.99);_patience_record(4,49.98)]
    @test streak(failed,1e-3)==1                                   # a failed line search ends the count

    observation=phase6_observation(); layout=phase5_layout(fill(4500.0,4),[0.0,0.0])
    base=(history_length=4,gradient_tolerance=1e-12,objective_tolerance=0.02,max_iterations=25)
    run(options;restart=false)=(fixture=phase5_fixture();
        lbfgs_invert!(phase5_problem(fixture,observation),layout,Phase6RecoveryVJP(),fixture.context;
            restart=restart,options=options))
    one=run(LBFGSSolverOptions(;base...))                          # the default: the first small change stops
    @test one.state.termination===:objective_tolerance && one.state.iteration==5
    three,log=_captured_stdout(()->run(LBFGSSolverOptions(;base...,objective_patience=3)))
    @test three.state.termination===:objective_tolerance && three.state.iteration==7
    @test three.state.objective<one.state.objective
    @test streak(three.state.history,0.02)==3
    @test occursin("LBFGS iteration=5 objective change below objective_tolerance (1 of objective_patience=3)",log)
    @test occursin("LBFGS iteration=6 objective change below objective_tolerance (2 of objective_patience=3)",log)

    # a restart continues the count from the checkpoint's history: stopped after iteration 6 (count 2), it ends at 7
    mktempdir() do directory
        checkpoint=joinpath(directory,"inversion.checkpoint")
        first=run(LBFGSSolverOptions(;base...,objective_patience=3,max_iterations=6,checkpoint_path=checkpoint))
        @test first.state.termination===:maximum_iterations && !first.state.converged
        resumed=run(LBFGSSolverOptions(;base...,objective_patience=3,checkpoint_path=checkpoint);restart=true)
        @test resumed.state.termination===:objective_tolerance && resumed.state.iteration==7
    end

    # the TOML key
    @test FFNOInversion._lbfgs_solver(Dict{String,Any}()).objective_patience==1
    @test FFNOInversion._lbfgs_solver(Dict{String,Any}("objective_patience"=>5)).objective_patience==5
    @test_throws ArgumentError FFNOInversion._validate(LBFGSSolverOptions(objective_patience=0))
end
