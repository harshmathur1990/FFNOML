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

# populations exponential in temperature, so long steps leave the quadratic model and get rejected. The tangent and
# pullback read the workspace atmosphere: a product taken after a trial forward without restoring the base point is wrong.
struct ExponentialAnalyticPopulation <: AbstractPopulationModel end
FFNOInversion.supports_analytic_derivatives(::ExponentialAnalyticPopulation)=true
function FFNOInversion.predict_populations!(out,::ExponentialAnalyticPopulation,a,cache=nothing)
    out[:,:,:,1].=exp.((a.temperature.-5000)./1000) .+sum(a.temperature)/(2000length(a.temperature))
    out
end
function FFNOInversion.population_vjp!(feature_bar,z_bar,::ExponentialAnalyticPopulation,a,population_bar)
    fill!(feature_bar,0);fill!(z_bar,0)
    feature_bar[1,:,:,:].=population_bar[:,:,:,1].*exp.((a.temperature.-5000)./1000)./1000 .+sum(population_bar)/(2000length(a.temperature))
    feature_bar,z_bar
end
function FFNOInversion.population_jvp_geometry!(out,::ExponentialAnalyticPopulation,a,features,z_direction)
    out[:,:,:,1].=features[1,:,:,:].*exp.((a.temperature.-5000)./1000)./1000 .+sum(@view(features[1,:,:,:]))/(2000length(a.temperature))
    out
end
function exponential_lm_fixture(;lower=3000.,upper=8000.,start=[3700.,6300.,3900.,6500.,4100.,6700.,4300.,6900.])
    context=serial_context(options=ParallelOptions(threads_per_rank=Threads.nthreads()))
    grid=Grid3D([-5.0,-3.0,-1.0],[0.0,40e3],[0.0,40e3]);shape=(3,2,2)
    a=Atmosphere3D(grid,fill(5000.0,shape),zeros(shape),zeros(shape),zeros(shape),zeros(shape))
    dist=distribute_atmosphere(Float64,a,context)
    wave=collect(range(656.27e-9,656.29e-9;length=3))
    ws=HybridForwardWorkspace(Float64,dist,wave,StokesSet(:I),1)
    pops=RootDistributedPopulationModel(ExponentialAnalyticPopulation(),1)
    model=HybridForwardModel(pops,NonPRD(),MockIntensitySynthesizer(),IdentityObservation(),
        AnalyticFixtureEquilibrium(),CapabilityManifest())
    nodes=NodeField(reshape(start,2,2,2),[-5.,-1.])
    layout=ControlMapLayout(ControlMapSpec(:temperature,nodes;lower,upper,scale=1000.))
    forward!(ws,model,dist,context)
    observation=ObservationCube(SpectralCube(copy(ws.output.data),wave,StokesSet(:I)),ones(size(ws.output.data)),ones(size(ws.output.data)))
    reg=RegularizationSpec(VerticalRegularizationSpec((1,0,0,0,0,0,0),1e-3,ntuple(_->1.,7)),
        Dict(:temperature=>0.1),Dict(:temperature=>1000.),1)
    problem=DistributedInversionProblem(model,ws,dist,observation,reg,40e3,40e3,context)
    (;problem,layout,context)
end

# run quietly, returning the result and everything the solver logged
function _logged_lm(f,options;kwargs...)
    mktemp() do path,io
        result=redirect_stdout(io) do
            lm_invert!(f.problem,f.layout,f.context;options,kwargs...)
        end
        flush(io);result,read(path,String)
    end
end
_count(text,pattern)=count(_->true,eachmatch(pattern,text))

@testset "LM step limit updates" begin
    F=FFNOInversion
    fixed=LMSolverOptions(maximum_scaled_step=1.0)
    adaptive=F._with_options(fixed;step_limit_policy=:adaptive,maximum_step_radius=4.0,minimum_step_radius=0.25)
    # the cut step is a copy, rescaled from the raw solve, with the same arithmetic as the former in-place limit
    raw=[3.0,-0.5,1.5];kept=copy(raw)
    step,alpha=F._radius_step(raw,1.0)
    @test raw==kept && alpha==1/3 && norm(step,Inf)≈1.0
    @test step==F._limit_direction!(copy(raw),1.0,1.0)
    short,beta=F._radius_step(raw,0.5)
    @test short≈raw.*(0.5/3) && beta==0.5/3
    @test F._radius_step([0.2,-0.1],1.0)==([0.2,-0.1],1.0)
    @test F._radius_step(zeros(3),1.0)==(zeros(3),1.0)
    @test_throws ArgumentError F._radius_step([1.0,NaN],1.0)
    @test_throws ArgumentError F._radius_step([Inf,0.0],1.0)
    # what set the step length
    @test F._step_limit(1.0,0.4,1.0)===:none
    @test F._step_limit(0.5,1.0,1.0)===:radius
    @test F._step_limit(0.5,1.0-1e-12,1.0)===:radius
    @test F._step_limit(0.5,0.7,1.0)===:bounds
    # fixed never changes the radius; adaptive grows it only when the radius set the step and the ratio is high
    for ratio in (0.1,0.5,0.9), limit in (:none,:radius,:bounds)
        @test F._accepted_radius(fixed,1.0,ratio,limit)==(1.0,:fixed)
    end
    @test F._rejected_radius(fixed,1.0)==(1.0,:fixed)
    @test F._accepted_radius(adaptive,1.0,0.9,:radius)==(1.5,:grow)
    @test F._accepted_radius(adaptive,3.0,0.9,:radius)==(4.0,:grow)
    @test F._accepted_radius(adaptive,1.0,0.9,:bounds)==(1.0,:hold_bounds)
    @test F._accepted_radius(adaptive,1.0,0.9,:none)==(1.0,:hold_short)
    @test F._accepted_radius(adaptive,1.0,0.75,:radius)==(1.0,:hold)
    @test F._accepted_radius(adaptive,1.0,0.25,:radius)==(1.0,:hold)
    @test F._accepted_radius(adaptive,1.0,0.2499,:radius)==(0.5,:shrink)
    @test F._accepted_radius(adaptive,0.3,0.1,:radius)==(0.25,:shrink)
    @test F._rejected_radius(adaptive,1.0)==(0.5,:shrink)
    @test F._rejected_radius(adaptive,0.3)==(0.25,:shrink)
    # options and TOML
    @test F._validate(adaptive)===adaptive
    @test_throws ArgumentError F._validate(F._with_options(fixed;step_limit_policy=:trust_region))
    @test_throws ArgumentError F._validate(F._with_options(adaptive;maximum_step_radius=0.5))
    @test_throws ArgumentError F._validate(F._with_options(adaptive;minimum_step_radius=2.0))
    @test_throws ArgumentError F._validate(F._with_options(adaptive;minimum_step_radius=1e-12))
    @test_throws ArgumentError F._validate(F._with_options(adaptive;step_contractions=-1))
    # the fixed policy ignores the adaptive bounds, so existing configurations stay valid
    @test F._validate(F._with_options(fixed;maximum_scaled_step=10.0))isa LMSolverOptions
    parsed=F._solver(Dict("method"=>"lm","linear_solver"=>"krylov","step_limit_policy"=>"adaptive",
        "maximum_step_radius"=>3.0,"minimum_step_radius"=>0.1,"step_contractions"=>1))
    @test parsed.step_limit_policy===:adaptive && parsed.maximum_step_radius==3.0 && parsed.minimum_step_radius==0.1 &&
        parsed.step_contractions==1
    @test F._solver(Dict("method"=>"lm")).step_limit_policy===:fixed
    @test_throws ArgumentError F._solver(Dict("method"=>"lm","step_limit_policy"=>"global"))
end

@testset "LM raw step report" begin
    F=FFNOInversion;f=analytic_lm_fixture()
    raw=[0.1,-0.2,0.3,-2.5,0.0,0.4,0.05,-0.6]
    text=F._raw_step_report(f.layout,raw,1.0)
    # index 4 of a (node, x, y)=(2,2,2) map is node 2, x 2, y 1
    @test occursin(r"largest variable=temperature node=2 \S+=-1.0 control_x=2 control_y=1",text)
    @test occursin("scaled=-2.5 physical=-2500.0 above_radius=1/8",text)
    @test occursin("temperature=[median=0.2 p90=2.5 p99=2.5 max=2.5]",text)
end

@testset "Matrix-free LM adaptive step limit" begin
    F=FFNOInversion;f=analytic_lm_fixture()
    # a radius far below the distance to the solution, so the limit shortens every early step
    base=LMSolverOptions(linear_solver=:krylov,max_iterations=6,curvature_probes=2,cg_relative_tolerance=1e-10,
        cg_max_iterations=20,objective_tolerance=0.,gradient_tolerance=1e-14,maximum_scaled_step=0.05)
    fixed,fixed_text=_logged_lm(f,base)
    @test fixed.step_radius==0.05
    @test all(r->r.step_norm<=0.05+1e-12,fixed.state.history)
    @test occursin("LM raw_step largest variable=temperature",fixed_text)
    @test occursin("radius_update=fixed",fixed_text) && !occursin("damping_update=contraction",fixed_text)
    adaptive=F._with_options(base;step_limit_policy=:adaptive,maximum_step_radius=1.0,minimum_step_radius=0.01)
    grown,grown_text=_logged_lm(f,adaptive)
    @test occursin("radius_update=grow",grown_text)
    @test grown.step_radius>0.05
    @test maximum(r->r.step_norm,grown.state.history)>0.05+1e-12
    @test all(r->r.step_norm<=1.0+1e-12,grown.state.history)
    @test grown.state.objective<fixed.state.objective
    # a degenerate adaptive range (one radius, no retries) follows the fixed trajectory exactly
    pinned,_=_logged_lm(f,F._with_options(base;step_limit_policy=:adaptive,maximum_step_radius=0.05,
        minimum_step_radius=0.05,step_contractions=0))
    @test pinned.state.parameters==fixed.state.parameters && pinned.state.damping==fixed.state.damping
    @test (pinned.state.forward_evaluations,pinned.state.jvp_evaluations,pinned.state.adjoint_evaluations)==
        (fixed.state.forward_evaluations,fixed.state.jvp_evaluations,fixed.state.adjoint_evaluations)
    # resuming continues the adaptive radius and trajectory exactly
    mktempdir() do directory
        checkpoint=joinpath(directory,"adaptive.checkpoint")
        options=F._with_options(adaptive;checkpoint_path=checkpoint)
        _logged_lm(f,F._with_options(options;max_iterations=3))
        continued,text=_logged_lm(f,options;restart=true)
        @test occursin("from the checkpoint",text)
        @test continued.state.parameters≈grown.state.parameters rtol=1e-11
        @test continued.step_radius==grown.step_radius
        # a checkpoint written before the radius was saved (schema 1.0.0) resumes from maximum_scaled_step
        payload=F.restore_checkpoint(checkpoint)
        old=payload.state;legacy=(kind=old.kind,schema_version=v"1.0.0",layout_signature=old.layout_signature,
            control_mapping=old.control_mapping,state=old.state)
        F.checkpoint!(checkpoint,legacy;manifest=payload.manifest)
        migrated,text=_logged_lm(f,options;restart=true)
        @test occursin("radius=0.05 from the options (checkpoint policy fixed, no saved radius)",text)
        @test migrated.step_radius==0.05
        # a fixed-policy checkpoint resumed as adaptive starts from maximum_scaled_step, and says so
        _logged_lm(f,F._with_options(base;checkpoint_path=checkpoint,max_iterations=2))
        switched,text=_logged_lm(f,F._with_options(options;max_iterations=2);restart=true)
        @test occursin("from the options (checkpoint policy fixed)",text) && switched.step_radius==0.05
        # a restart file stops after the iteration's checkpoint; the next run starts afresh from its controls
        restart_file=joinpath(directory,"RESTART");touch(restart_file)
        restarted,_=_logged_lm(f,F._with_options(base;checkpoint_path=checkpoint,restart_file))
        @test restarted.state.termination===:restart_requested && restarted.state.iteration==1
        @test F._lm_initial_controls(checkpoint,f.layout,f.problem,f.context)==restarted.state.parameters
    end
end

# the start sits above the solution near the lower bound: the downward steps of the first iteration clip
const NEAR_BOUND=(;lower=5300.,start=[7300.,5600.,7400.,5700.,7500.,5650.,7600.,5500.])

@testset "A trial forward invalidates the base-point products" begin
    F=FFNOInversion;f=exponential_lm_fixture(;NEAR_BOUND...);p=initial_parameters(f.layout)
    linear=F.coupled_residual_linearization(f.problem,f.layout,p,f.context)
    v=collect(range(-1.,1.;length=length(p)));before=F.residual_jvp(linear,v)
    evaluate_objective!(f.problem,f.layout,p.+200,f.context)
    @test !isapprox(F.residual_jvp(linear,v),before;rtol=1e-6)
    again=F.coupled_residual_linearization(f.problem,f.layout,p,f.context)
    @test F.residual_jvp(again,v)≈before rtol=1e-12
end

@testset "Matrix-free LM shorter retries of a rejected direction" begin
    F=FFNOInversion
    # a near-1 acceptance ratio rejects long steps whose quadratic model is merely good: shorter retries then follow
    options=LMSolverOptions(linear_solver=:krylov,max_iterations=3,curvature_probes=2,cg_relative_tolerance=1e-10,
        cg_max_iterations=20,objective_tolerance=0.,gradient_tolerance=1e-14,maximum_scaled_step=1.0,
        acceptance_ratio=0.999,step_limit_policy=:adaptive,maximum_step_radius=2.0,minimum_step_radius=1e-3)
    for fixture in ((;),NEAR_BOUND)
        f=exponential_lm_fixture(;fixture...)
        result,text=_logged_lm(f,options)
        @test _count(text,r"damping_update=contraction")>0
        @test all(r->!r.accepted || r.actual_decrease>0,result.state.history)
        # damping is held while a direction is retried shorter, and never more retries than allowed
        for m in eachmatch(r"damping=(\S+) next_damping=(\S+) damping_update=contraction",text)
            @test m[1]==m[2]
        end
        @test maximum(parse.(Int,getindex.(collect(eachmatch(r"contraction=(\d+)",text)),1)))<=options.step_contractions
        # every CG product and every new trial product is taken at the base point: after a trial forward the base
        # point is restored first. A rescaled product needs no restoration.
        dirty=false;clean=true;ordered=true
        for line in split(text,'\n')
            if occursin("LM restore_base_point",line) || occursin("LM backend=krylov objective=",line)
                dirty=false
            elseif occursin("LM cg_iterations",line)
                ordered&=!dirty
            elseif occursin("LM backend=krylov trial=",line)
                clean=!dirty;dirty=true
            elseif occursin("jvp=new",line)
                ordered&=clean
            end
        end
        @test ordered
        # exact accounting: every JVP is a CG product or a new trial product, and every forward run is the start,
        # a linearization, a restoration of the base point, a trial, or the return to the base after no acceptance
        cg_products=sum(parse.(Int,getindex.(collect(eachmatch(r"LM cg_iterations=(\d+)",text)),1)))
        @test result.state.jvp_evaluations==cg_products+_count(text,r"jvp=new")
        @test _count(text,r"jvp=rescaled")>0
        trials=count(r->r.predicted_decrease>0,result.state.history)
        iterations=unique(r.iteration for r in result.state.history)
        unaccepted=count(i->!any(r->r.iteration==i && r.accepted,result.state.history),iterations)
        @test result.state.forward_evaluations==1+_count(text,r"LM backend=krylov objective=")+
            _count(text,r"LM restore_base_point")+trials+unaccepted
        # with no retries allowed every rejection asks for a new solve at higher damping
        _,none_text=_logged_lm(f,F._with_options(options;step_contractions=0))
        @test !occursin("damping_update=contraction",none_text)
    end
    # clipped retries need a new product at the restored base point
    _,text=_logged_lm(exponential_lm_fixture(;NEAR_BOUND...),options)
    @test occursin(r"clipped_controls=[1-9][^\n]*damping_update=contraction",text)
    @test occursin("jvp=new restored_base=true",text)
end

@testset "Dense LM adaptive step limit" begin
    F=FFNOInversion;f=analytic_lm_fixture()
    base=LMSolverOptions(linear_solver=:dense,max_iterations=6,objective_tolerance=0.,gradient_tolerance=1e-14,
        maximum_scaled_step=0.05)
    fixed,_=_logged_lm(f,base)
    grown,text=_logged_lm(f,F._with_options(base;step_limit_policy=:adaptive,maximum_step_radius=1.0,minimum_step_radius=0.01))
    @test fixed.step_radius==0.05 && grown.step_radius>0.05
    @test occursin("radius_update=grow",text)
    @test grown.state.objective<fixed.state.objective
    strict,text=_logged_lm(exponential_lm_fixture(),F._with_options(base;maximum_scaled_step=1.0,acceptance_ratio=0.999,
        step_limit_policy=:adaptive,maximum_step_radius=1.0,minimum_step_radius=1e-3))
    @test occursin("damping_update=contraction",text)
    @test all(r->!r.accepted || r.actual_decrease>0,strict.state.history)
    mktempdir() do directory
        checkpoint=joinpath(directory,"dense.checkpoint")
        options=F._with_options(base;step_limit_policy=:adaptive,maximum_step_radius=1.0,minimum_step_radius=0.01,
            checkpoint_path=checkpoint)
        _logged_lm(f,F._with_options(options;max_iterations=3))
        continued,_=_logged_lm(f,options;restart=true)
        @test continued.state.parameters≈grown.state.parameters rtol=1e-12
        @test continued.step_radius==grown.step_radius
    end
end

@testset "Matrix-free LM line search" begin
    F=FFNOInversion;f=analytic_lm_fixture()
    # a radius far below the distance to the solution: the full-radius step is accepted and doubling it gains more
    base=LMSolverOptions(linear_solver=:krylov,max_iterations=6,curvature_probes=2,cg_relative_tolerance=1e-10,
        cg_max_iterations=20,objective_tolerance=0.,gradient_tolerance=1e-14,maximum_scaled_step=0.05)
    fixed,_=_logged_lm(f,base)
    search=F._with_options(base;step_limit_policy=:line_search)
    longer,text=_logged_lm(f,search)
    @test occursin("line_search steps=[0.015625, 8.0] x radius",text)
    @test occursin(r"LM line_search step=0\.1 [^\n]*kept=true",text)
    @test longer.state.objective<fixed.state.objective
    # never past line_search_max_step radii, and every iteration starts again from maximum_scaled_step
    steps=parse.(Float64,getindex.(collect(eachmatch(r"LM line_search step=(\S+)",text)),1))
    @test maximum(steps)<=8*0.05+1e-12
    @test all(m->parse(Float64,m[1])==0.05,eachmatch(r"LM step_limit policy=line_search radius=(\S+)",text))
    @test longer.step_radius==0.05
    # every forward run is the start, a linearization, a restoration, a trial, or a longer line-search step
    trials=count(r->r.predicted_decrease>0,longer.state.history)
    @test longer.state.forward_evaluations==1+_count(text,r"LM backend=krylov objective=")+
        _count(text,r"LM restore_base_point")+trials+length(steps)
    # no longer step allowed (line_search_max_step = 1) and no rejection: the fixed trajectory exactly
    @test all(r->r.accepted,fixed.state.history)
    pinned,pinned_text=_logged_lm(f,F._with_options(search;line_search_max_step=1.0))
    @test !occursin("LM line_search step=",pinned_text)
    @test pinned.state.parameters==fixed.state.parameters && pinned.state.forward_evaluations==fixed.state.forward_evaluations
    # a rejected full-radius step is halved at the same damping down to line_search_min_step, then the damping rises
    options=LMSolverOptions(linear_solver=:krylov,max_iterations=3,curvature_probes=2,cg_relative_tolerance=1e-10,
        cg_max_iterations=20,objective_tolerance=0.,gradient_tolerance=1e-14,maximum_scaled_step=1.0,
        acceptance_ratio=0.999,step_limit_policy=:line_search,line_search_min_step=1/8)
    result,short=_logged_lm(exponential_lm_fixture(),options)
    @test _count(short,r"damping_update=contraction")>0
    for m in eachmatch(r"damping=(\S+) next_damping=(\S+) damping_update=contraction",short)
        @test m[1]==m[2]
    end
    radii=parse.(Float64,getindex.(collect(eachmatch(r"LM step_limit policy=line_search radius=(\S+)",short)),1))
    @test minimum(radii)>=1/8-1e-12
    @test all(r->!r.accepted || r.actual_decrease>0,result.state.history)
    # options and TOML
    @test F._validate(search)===search
    for bad in ((line_search_max_step=0.5,),(line_search_max_step=Inf,),(line_search_min_step=0.0,),
                (line_search_min_step=2.0,),(line_search_min_gain=1.0,),(line_search_min_gain=-0.1,))
        @test_throws ArgumentError F._validate(F._with_options(search;bad...))
    end
    parsed=F._solver(Dict("method"=>"lm","linear_solver"=>"krylov","step_limit_policy"=>"line_search",
        "line_search_max_step"=>4.0,"line_search_min_step"=>0.25,"line_search_min_gain"=>0.05))
    @test parsed.step_limit_policy===:line_search && parsed.line_search_max_step==4.0 &&
        parsed.line_search_min_step==0.25 && parsed.line_search_min_gain==0.05
    # the dense solver has no line search
    @test_throws ArgumentError lm_invert!(f.problem,f.layout,f.context;
        options=F._with_options(search;linear_solver=:dense,maximum_parameters=10^6))
end
