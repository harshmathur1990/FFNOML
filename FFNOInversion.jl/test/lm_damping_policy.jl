using Test, FFNOInversion, LinearAlgebra
if !isdefined(Main,:analytic_lm_fixture)
    withenv("FFNO_ANALYTIC_FIXTURES_ONLY"=>"1") do
        include("analytic_lm.jl")
    end
end
if !isdefined(Main,:MF_FIXTURES_LOADED)
    withenv("FFNO_MF_FIXTURES_ONLY"=>"1") do
        include("matrix_free_lm.jl")
    end
    const MF_FIXTURES_LOADED=true
end

@testset "LM damping update after an accepted trial" begin
    F=FFNOInversion
    legacy=LMSolverOptions(minimum_damping=1e-4,maximum_damping=1.0)
    aware=F._with_options(legacy;damping_policy=:cg_aware)
    # legacy: halve above 0.75 whether or not the solve converged, otherwise hold; floored at the minimum
    @test F._accepted_damping(legacy,0.01,0.9,false)==(0.005,:high_ratio)
    @test F._accepted_damping(legacy,0.01,0.9,true)==(0.005,:high_ratio)
    @test F._accepted_damping(legacy,0.01,0.75,true)==(0.01,:hold)
    @test F._accepted_damping(legacy,0.01,0.1,true)==(0.01,:hold)
    @test F._accepted_damping(legacy,1.5e-4,0.9,true)==(1e-4,:high_ratio)
    # legacy reproduces the former inline rule exactly
    for damping in (1e-3,0.37,2e-4), ratio in (0.01,0.5,0.75,0.76,0.99)
        @test first(F._accepted_damping(legacy,damping,ratio,false))==max(1e-4,damping*(ratio>0.75 ? 0.5 : 1.0))
    end
    # cg_aware: halve only after a converged solve, hold after a capped one or a moderate ratio, double below 0.25
    @test F._accepted_damping(aware,0.01,0.9,true)==(0.005,:high_ratio)
    @test F._accepted_damping(aware,0.01,0.9,false)==(0.01,:high_ratio_unsolved)
    @test F._accepted_damping(aware,0.01,0.75,true)==(0.01,:moderate_ratio)
    @test F._accepted_damping(aware,0.01,0.25,true)==(0.01,:moderate_ratio)
    @test F._accepted_damping(aware,0.01,0.2499,true)==(0.02,:low_ratio)
    # bounds apply to every branch
    @test F._accepted_damping(aware,1.5e-4,0.9,true)==(1e-4,:high_ratio)
    @test F._accepted_damping(aware,0.7,0.1,false)==(1.0,:low_ratio)
    @test F._accepted_damping(aware,1e-5,0.5,false)==(1e-4,:moderate_ratio)
    # continuous: λ max(1/3, 1-(2ρ-1)^3) after every accepted trial, never lower after a capped solve or a shortened
    # trial, within the bounds
    smooth=F._with_options(legacy;damping_policy=:continuous)
    for ratio in (0.01,0.1,0.25,0.3,0.5,0.6,0.85,0.99,1.0,3.0)
        factor=max(1/3,1-(2ratio-1)^3)
        @test first(F._accepted_damping(smooth,0.01,ratio,true))≈0.01factor
        @test first(F._accepted_damping(smooth,0.01,ratio,false))≈0.01max(factor,1)
        @test first(F._accepted_damping(smooth,0.01,ratio,true,true))≈0.01max(factor,1)
    end
    @test F._accepted_damping(smooth,0.01,0.1,true)[2]===:increase
    @test F._accepted_damping(smooth,0.01,0.5,true)==(0.01,:hold)
    @test F._accepted_damping(smooth,0.01,0.9,true)[2]===:decrease
    @test F._accepted_damping(smooth,0.01,0.9,false)==(0.01,:hold_unsolved)
    @test F._accepted_damping(smooth,0.01,0.9,true,true)==(0.01,:hold_shortened)
    # an increase after a capped or shortened trial still applies
    @test F._accepted_damping(smooth,0.01,0.1,false,true)[1]≈0.01*1.512
    # no jump at the thresholds of the other policies, monotone in the ratio
    ratios=range(0.001,1.2;length=400)
    factors=[first(F._accepted_damping(smooth,1.0,ratio,true)) for ratio in ratios]
    @test issorted(factors;rev=true)
    @test maximum(abs.(diff(factors)))<0.02
    # bounds
    @test first(F._accepted_damping(smooth,0.9,0.01,true))==1.0
    @test first(F._accepted_damping(smooth,1.2e-4,1.0,true))==1e-4
    @test F._damping_share(0.5,4.0,1.0)==1.0
    @test F._damping_share(0.5,4.0,0.0)==Inf
    @test_throws ArgumentError F._validate(F._with_options(legacy;damping_policy=:stic))
    @test F._solver(Dict("method"=>"lm","linear_solver"=>"krylov")).damping_policy===:legacy
    @test F._solver(Dict("method"=>"lm","linear_solver"=>"krylov","damping_policy"=>"cg_aware")).damping_policy===:cg_aware
    @test F._solver(Dict("method"=>"lm","linear_solver"=>"krylov","damping_policy"=>"continuous")).damping_policy===:continuous
    @test_throws ArgumentError F._solver(Dict("method"=>"lm","damping_policy"=>"stic"))
end

# damping each accepted iteration used, in order
_accepted_dampings(result)=[r.damping for r in result.state.history if r.accepted]

@testset "Matrix-free LM damping policies" begin
    F=FFNOInversion;f=analytic_lm_fixture()
    base=LMSolverOptions(linear_solver=:krylov,max_iterations=5,curvature_probes=2,initial_damping=0.1,
        objective_tolerance=0.,gradient_tolerance=1e-14,minimum_damping=1e-6)
    # one CG step at a tight tolerance: every solve stops at its work limit
    capped=F._with_options(base;cg_max_iterations=1,cg_relative_tolerance=1e-12)
    legacy=lm_invert!(f.problem,f.layout,f.context;options=capped)
    aware=lm_invert!(f.problem,f.layout,f.context;options=F._with_options(capped;damping_policy=:cg_aware))
    @test count(r->r.accepted,aware.state.history)>=2
    @test all(r->!r.accepted || r.actual_decrease>0,aware.state.history)
    # capped solves never lower the damping under cg_aware; under legacy high ratios still halve it
    @test issorted(_accepted_dampings(aware))
    @test aware.state.damping>=base.initial_damping
    any(r->r.accepted && r.ratio>0.75,legacy.state.history) && @test legacy.state.damping<base.initial_damping
    # converged solves still let cg_aware lower the damping after a high ratio
    solved=F._with_options(base;cg_max_iterations=40,cg_relative_tolerance=1e-10,damping_policy=:cg_aware)
    converged=lm_invert!(f.problem,f.layout,f.context;options=solved)
    any(r->r.accepted && r.ratio>0.75,converged.state.history) && @test converged.state.damping<base.initial_damping
    # continuous: capped solves never lower the damping; converged solves can, after a high ratio; every accepted
    # trial still decreases the objective
    smooth=lm_invert!(f.problem,f.layout,f.context;options=F._with_options(capped;damping_policy=:continuous))
    @test count(r->r.accepted,smooth.state.history)>=2
    @test all(r->!r.accepted || r.actual_decrease>0,smooth.state.history)
    @test issorted(_accepted_dampings(smooth))
    converged=lm_invert!(f.problem,f.layout,f.context;options=F._with_options(solved;damping_policy=:continuous))
    @test all(r->!r.accepted || r.actual_decrease>0,converged.state.history)
    any(r->r.accepted && r.ratio>0.5,converged.state.history) && @test converged.state.damping<base.initial_damping
    # the policy only sets the next damping: one iteration costs the same derivative work under both policies
    single=F._with_options(capped;max_iterations=1)
    a=lm_invert!(f.problem,f.layout,f.context;options=single)
    for policy in (:cg_aware,:continuous)
        b=lm_invert!(f.problem,f.layout,f.context;options=F._with_options(single;damping_policy=policy))
        @test a.state.parameters==b.state.parameters
        @test (a.state.forward_evaluations,a.state.jvp_evaluations,a.state.adjoint_evaluations)==
            (b.state.forward_evaluations,b.state.jvp_evaluations,b.state.adjoint_evaluations)
    end
    # resuming continues the cg_aware trajectory exactly
    mktempdir() do directory
        checkpoint=joinpath(directory,"policy.checkpoint")
        for policy in (:cg_aware,:continuous)
            options=F._with_options(capped;damping_policy=policy,checkpoint_path=checkpoint)
            full=lm_invert!(f.problem,f.layout,f.context;options=F._with_options(options;checkpoint_path=""))
            lm_invert!(f.problem,f.layout,f.context;options=F._with_options(options;max_iterations=2))
            continued=lm_invert!(f.problem,f.layout,f.context;options,restart=true)
            @test continued.state.parameters≈full.state.parameters rtol=1e-11
            @test continued.state.damping==full.state.damping
            rm(checkpoint;force=true)
        end
    end
end

# a resume whose damping band excludes the checkpoint's damping starts at the nearest bound: every trial after it lies
# in the band, under every policy and both backends
function _resume_within_bounds(f,options)
    F=FFNOInversion
    mktempdir() do directory
        checkpoint=joinpath(directory,"bounds.checkpoint")
        saved=lm_invert!(f.problem,f.layout,f.context;options=F._with_options(options;max_iterations=2,checkpoint_path=checkpoint)).state.damping
        for (low,high) in ((saved/4,saved/2),(2saved,4saved))
            band=F._with_options(options;max_iterations=3,checkpoint_path=checkpoint,minimum_damping=low,maximum_damping=high,
                initial_damping=clamp(options.initial_damping,low,high))
            cp(checkpoint,checkpoint*".copy";force=true)
            continued=lm_invert!(f.problem,f.layout,f.context;options=band,restart=true)
            resumed=[r for r in continued.state.history if r.iteration>2]
            @test !isempty(resumed)
            @test first(resumed).damping==clamp(saved,low,high)
            @test all(r->low<=r.damping<=high,resumed)
            @test low<=continued.state.damping<=high
            cp(checkpoint*".copy",checkpoint;force=true)
        end
    end
end

@testset "LM resume clamps the damping to the present bounds" begin
    F=FFNOInversion;f=analytic_lm_fixture()
    krylov=LMSolverOptions(linear_solver=:krylov,max_iterations=5,curvature_probes=2,initial_damping=0.1,
        objective_tolerance=0.,gradient_tolerance=1e-14,minimum_damping=1e-6,cg_max_iterations=1,cg_relative_tolerance=1e-12)
    dense=LMSolverOptions(linear_solver=:dense,max_iterations=4,objective_tolerance=0.,gradient_tolerance=1e-14,minimum_damping=1e-6)
    for options in (krylov,dense),policy in (:legacy,:cg_aware,:continuous)
        _resume_within_bounds(f,F._with_options(options;damping_policy=policy))
    end
end

@testset "Dense LM damping policies" begin
    F=FFNOInversion;f=analytic_lm_fixture()
    options=LMSolverOptions(linear_solver=:dense,max_iterations=4,objective_tolerance=0.,gradient_tolerance=1e-14)
    legacy=lm_invert!(f.problem,f.layout,f.context;options)
    aware=lm_invert!(f.problem,f.layout,f.context;options=F._with_options(options;damping_policy=:cg_aware))
    smooth=lm_invert!(f.problem,f.layout,f.context;options=F._with_options(options;damping_policy=:continuous))
    @test all(r->!r.accepted || r.actual_decrease>0,smooth.state.history)
    @test smooth.state.objective<lm_invert!(f.problem,f.layout,f.context;options=F._with_options(options;max_iterations=0)).state.objective
    # a factorized solve is exact, so cg_aware differs from legacy only after a ratio below 0.25
    if all(r->!r.accepted || r.ratio>=0.25,aware.state.history)
        @test aware.state.parameters==legacy.state.parameters
        @test aware.state.damping==legacy.state.damping
    end
end

# no allocation per call: _median_free! runs every Krylov LM iteration
_median_free_allocations(scratch,diagonal,active)=@allocated FFNOInversion._median_free!(scratch,diagonal,active)

@testset "Krylov LM damping floor rule" begin
    F=FFNOInversion
    @test LMSolverOptions().damping_floor_rule===:median
    @test F._solver(Dict("method"=>"lm","linear_solver"=>"krylov")).damping_floor_rule===:median
    @test F._solver(Dict("method"=>"lm","linear_solver"=>"krylov","damping_floor_rule"=>"max")).damping_floor_rule===:max
    @test_throws ArgumentError F._solver(Dict("method"=>"lm","damping_floor_rule"=>"p99"))
    # the median is the ceil(n/2)-th smallest free entry, ties and repeated pivots included; D itself is unchanged
    for n in (1,2,3,7,64,1001), trial in 1:5
        diagonal=trial==5 ? rand([1.0,2.0,3.0],n) : exp.(4 .*randn(n))
        active=rand(n).<0.3;active[1]=false
        free=sort(diagonal[.!active]);saved=copy(diagonal)
        @test F._median_free!(zeros(n),diagonal,active)==free[cld(length(free),2)]
        @test diagonal==saved
    end
    @test F._median_free!(zeros(3),[1.0,2.0,3.0],trues(3))==0.0
    # one outlier entry: max floors almost every entry at 1e-3 of it, median keeps the spread of the rest
    diagonal=vcat(exp.(range(log(1e-3),log(10.0);length=999)),2.5e4);active=falses(1000)
    @test count(<(1e-3*maximum(diagonal)),diagonal)>=900
    @test 0.05<F._median_free!(zeros(1000),diagonal,active)<0.2
    scratch=zeros(1000);_median_free_allocations(scratch,diagonal,active)
    @test _median_free_allocations(scratch,diagonal,active)==0
    # both rules run the Krylov LM and decrease the objective; they differ only in D
    f=analytic_lm_fixture()
    options=LMSolverOptions(linear_solver=:krylov,max_iterations=3,curvature_probes=2,objective_tolerance=0.,
        gradient_tolerance=1e-14)
    start=lm_invert!(f.problem,f.layout,f.context;options=F._with_options(options;max_iterations=0)).state.objective
    for rule in (:max,:median)
        result=lm_invert!(f.problem,f.layout,f.context;options=F._with_options(options;damping_floor_rule=rule))
        @test result.state.objective<start
    end
end
