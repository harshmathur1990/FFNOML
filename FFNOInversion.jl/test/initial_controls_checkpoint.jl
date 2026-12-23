using Test, FFNOInversion, LinearAlgebra
if !isdefined(Main,:analytic_lm_fixture)
    withenv("FFNO_ANALYTIC_FIXTURES_ONLY"=>"1") do
        include("analytic_lm.jl")
    end
end

# a minimal LM run configuration (the analytic fixture's 2x2 map, two temperature nodes) in `directory`
function _start_controls_document(directory;solver=Dict{String,Any}())
    F=FFNOInversion
    document=F.TOML.parsefile(joinpath(@__DIR__,"configs","example_intensity_nonprd.toml"))
    document["solver"]=merge(Dict{String,Any}("method"=>"lm","max_iterations"=>1,
        "checkpoint_path"=>joinpath(directory,"lm.checkpoint")),solver)
    document["regions"]=[Dict("start_angstrom"=>6562.7,"step_angstrom"=>0.1,"count"=>3,
        "normalization"=>1.0,"psf_type"=>"none","sources"=>[Dict("mode"=>"ffno")])]
    document["inversion"]=Dict("node_model"=>"value","controls"=>[Dict("variable"=>"temperature",
        "log_tau_nodes"=>[-5.,-1.],"control_nx"=>2,"control_ny"=>2,"lower"=>3000.,"upper"=>8000.,"scale"=>1000.)])
    document["regularization"]=Dict("vertical"=>Dict("types"=>zeros(Int,7),"regularize"=>0.0))
    document["parallel"]=Dict("enabled"=>false,"threads_per_rank"=>Threads.nthreads())
    document["outputs"]=Dict("synthesis_file"=>joinpath(directory,"synthesis.h5"),
        "atmosphere_file"=>joinpath(directory,"atmosphere.h5"))
    document
end
function _write_document(document,path)
    open(io->FFNOInversion.TOML.print(io,document),path,"w");path
end
function _quiet(f)
    mktemp() do path,io
        result=redirect_stdout(f,io);flush(io);result,read(path,String)
    end
end

@testset "initial_controls_checkpoint configuration" begin
    F=FFNOInversion
    mktempdir() do directory
        document=_start_controls_document(directory)
        @test FFNOInversion.load_expanded_config(_write_document(document,joinpath(directory,"plain.toml"))).initial_controls_checkpoint===nothing
        document["inputs"]["initial_controls_checkpoint"]="../previous/outputs/inversion.checkpoint"
        config=FFNOInversion.load_expanded_config(_write_document(document,joinpath(directory,"start.toml")))
        @test config.initial_controls_checkpoint=="../previous/outputs/inversion.checkpoint"
        @test occursin("initial_controls_checkpoint=../previous/outputs/inversion.checkpoint",dry_run_summary(config))
        document["inputs"]["initial_controls_checkpoint"]=" "
        @test_throws ArgumentError FFNOInversion.load_expanded_config(_write_document(document,joinpath(directory,"empty.toml")))
        document["inputs"]["initial_controls_checkpoint"]="previous.checkpoint"
        lbfgs=deepcopy(document);lbfgs["solver"]=Dict("method"=>"lbfgs","max_iterations"=>1)
        @test_throws ArgumentError FFNOInversion.load_expanded_config(_write_document(lbfgs,joinpath(directory,"lbfgs.toml")))
        forward=deepcopy(document);forward["mode"]="forward"
        @test_throws ArgumentError FFNOInversion.load_expanded_config(_write_document(forward,joinpath(directory,"forward.toml")))
    end
end

@testset "A run restarted in its allocation starts afresh from the copied checkpoint" begin
    F=FFNOInversion
    mktempdir() do directory
        document=_start_controls_document(directory;solver=Dict{String,Any}("resume"=>"if_present"))
        config=FFNOInversion.load_expanded_config(_write_document(document,joinpath(directory,"run.toml")))
        @test F._with_restart_segment(config,Dict{String,String}())===config
        segment=F._with_restart_segment(config,Dict("FFNO_INITIAL_CONTROLS_CHECKPOINT"=>"/run/restart/s1.checkpoint",
            "FFNO_RESTART_FILE"=>"/run/outputs/RESTART"))
        @test segment.initial_controls_checkpoint=="/run/restart/s1.checkpoint"
        @test segment.solver.resume===:never && segment.solver.restart_file=="/run/outputs/RESTART"
        @test segment.solver.checkpoint_path==config.solver.checkpoint_path
        # the batch script's file replaces the configured one; without a checkpoint_path it is refused
        document["solver"]["restart_file"]="RESTART"
        configured=FFNOInversion.load_expanded_config(_write_document(document,joinpath(directory,"restart.toml")))
        @test configured.solver.restart_file=="RESTART"
        @test F._with_restart_segment(configured,Dict("FFNO_RESTART_FILE"=>"/run/outputs/RESTART")).solver.restart_file=="/run/outputs/RESTART"
        delete!(document["solver"],"checkpoint_path")
        @test_throws ArgumentError FFNOInversion.load_expanded_config(_write_document(document,joinpath(directory,"nocheckpoint.toml")))
        lbfgs=deepcopy(document);lbfgs["solver"]=Dict("method"=>"lbfgs","max_iterations"=>1)
        config=FFNOInversion.load_expanded_config(_write_document(lbfgs,joinpath(directory,"lbfgs.toml")))
        @test_throws ArgumentError F._with_restart_segment(config,Dict("FFNO_INITIAL_CONTROLS_CHECKPOINT"=>"x"))
    end
end

@testset "LM start controls from another run's checkpoint" begin
    F=FFNOInversion;f=analytic_lm_fixture()
    options=LMSolverOptions(max_iterations=2,objective_tolerance=0.0,gradient_tolerance=1e-12,step_limit_policy=:adaptive,
        maximum_scaled_step=0.2,minimum_step_radius=0.01)
    mktempdir() do directory
        path=joinpath(directory,"previous.checkpoint")
        previous,_=_quiet(()->lm_invert!(f.problem,f.layout,f.context;options=F._with_options(options;checkpoint_path=path)))
        @test previous.state.parameters!=initial_parameters(f.layout)
        start,text=_quiet(()->F._lm_initial_controls(path,f.layout,f.problem,f.context))
        @test start==previous.state.parameters
        @test occursin("LM start controls from $path (its iteration 2, objective $(previous.state.objective))",text)
        # a fresh run from those controls: it begins at the previous objective, with the configured damping and radius
        fresh,text=_quiet(()->lm_invert!(f.problem,f.layout,f.context;initial=start,options=F._with_options(options;max_iterations=1)))
        @test occursin("iteration=0 total=$(previous.state.objective)",text)
        @test first(fresh.state.history).damping==options.initial_damping
        @test fresh.state.iteration==1 && fresh.state.objective<previous.state.objective
        # every checkpoint kind and layout is checked before its controls are used
        @test_throws ArgumentError F._lm_initial_controls(joinpath(directory,"missing.checkpoint"),f.layout,f.problem,f.context)
        other=ControlMapLayout(ControlMapSpec(:temperature,NodeField(fill(5000.,3,2,2),[-5.,-3.,-1.]);lower=3000.,upper=8000.,scale=1000.))
        @test_throws ArgumentError F._lm_initial_controls(path,other,f.problem,f.context)
        payload=F.restore_checkpoint(path)
        foreign=joinpath(directory,"lbfgs.checkpoint")
        F.checkpoint!(foreign,merge(payload.state,(kind=:lbfgs,));manifest=payload.manifest)
        @test_throws ArgumentError F._lm_initial_controls(foreign,f.layout,f.problem,f.context)
        moved=joinpath(directory,"moved.checkpoint")
        F.checkpoint!(moved,merge(payload.state,(control_mapping=(mapping=:other,reference_id="elsewhere"),));manifest=payload.manifest)
        @test_throws ArgumentError F._lm_initial_controls(moved,f.layout,f.problem,f.context)
    end
end

if isdefined(Main,:fake_fsdp_population_backend)
@testset "initial_controls_checkpoint reaches the LM through execution" begin
    F=FFNOInversion;f=analytic_lm_fixture()
    mktempdir() do directory
        server=Ref{Any}()
        factory=InversionModelFactory(1,(cfg,dist,ws,context)->begin
            backend,task=fake_fsdp_population_backend(value=1.0f0);server[]=task
            HybridForwardModel(backend,NonPRD(),MockIntensitySynthesizer(),IdentityObservation(),
                AnalyticFixtureEquilibrium(),CapabilityManifest())
        end)
        inputs=F.InversionInputBundle(f.problem.distributed.local_atmosphere,f.problem.observation)
        first_config=FFNOInversion.load_expanded_config(_write_document(_start_controls_document(directory),joinpath(directory,"first.toml")))
        result=run_inversion!(first_config,inputs,factory,f.context;gradient_backend=ForbiddenForwardGradient())
        wait(server[])
        # move the saved controls, so that a second run starting from them is distinguishable from one that sampled the atmosphere
        payload=F.restore_checkpoint(first_config.solver.checkpoint_path)
        saved=payload.state.state;shifted=saved.parameters.+[100.,-50.,25.,-75.,60.,-40.,15.,-90.]
        state=LMSolverState(saved.schema_version,saved.iteration,saved.forward_evaluations,saved.jacobian_evaluations,
            saved.adjoint_evaluations,saved.jvp_evaluations,saved.linear_solver,shifted,saved.gradient,saved.objective,
            saved.data_term,saved.regularization_term,saved.damping,saved.objective_streak,saved.history,saved.converged,saved.termination)
        source=joinpath(directory,"previous.checkpoint")
        F.checkpoint!(source,merge(payload.state,(state=state,));manifest=payload.manifest)
        document=_start_controls_document(directory;solver=Dict("checkpoint_path"=>joinpath(directory,"second.checkpoint")))
        document["inputs"]["initial_controls_checkpoint"]=source
        second_config=FFNOInversion.load_expanded_config(_write_document(document,joinpath(directory,"second.toml")))
        second,text=_quiet(()->run_inversion!(second_config,inputs,factory,f.context;gradient_backend=ForbiddenForwardGradient()))
        wait(server[])
        @test occursin("LM start controls from $source",text)
        # the fake backend's objective has no gradient: the run stops at once, on the controls it started from
        @test second.solver.state.termination===:gradient_tolerance
        @test second.solver.state.parameters==shifted
        @test result.solver.state.parameters!=shifted
        # resuming its own checkpoint ignores the start controls, and says so
        document["solver"]["resume"]=true
        resumed_config=FFNOInversion.load_expanded_config(_write_document(document,joinpath(directory,"resume.toml")))
        resumed,text=_quiet(()->run_inversion!(resumed_config,inputs,factory,f.context;gradient_backend=ForbiddenForwardGradient()))
        wait(server[])
        @test occursin("initial_controls_checkpoint $source is not used",text)
        @test resumed.solver.state.parameters==shifted
    end
end
end

@testset "Checkpoints of the old velocity names and of runs without camera datasets" begin
    F=FFNOInversion
    nodes=NodeField(zeros(2,2,2),[-5.,-1.])
    layout=ControlMapLayout(ControlMapSpec(:temperature,NodeField(fill(5000.,2,2,2),[-5.,-1.]);lower=3000.,upper=8000.,scale=1000.),
        ControlMapSpec(:vlos,nodes;lower=-3e4,upper=3e4,scale=1000.),ControlMapSpec(:vx_sky,nodes;lower=-3e4,upper=3e4,scale=1000.),
        ControlMapSpec(:vy_sky,nodes;lower=-3e4,upper=3e4,scale=1000.))
    present=F._layout_signature(layout)
    # the same layout as a checkpoint written before the observer-frame controls names it
    legacy=replace(present,"vlos|"=>"vz|","vx_sky|"=>"vx|","vy_sky|"=>"vy|")
    at(frame)=(distributed=(global_grid=(frame=frame,),),)
    @test legacy!=present && F._same_layout(present,layout,at(ViewGeometry()))
    # at mu = 1 vz, vx, vy are vlos, vx_sky, vy_sky; on an inclined observer's frame they are not
    @test F._same_layout(legacy,layout,at(ViewGeometry()))
    @test !F._same_layout(legacy,layout,at(ViewGeometry(0.8,30.0,:inclined)))
    @test !F._same_layout(legacy,layout,(;))
    # a layout that still names vz, vx, vy (a run's own restart) compares as written, also at mu = 1
    named=ControlMapLayout(layout.specs[1],(ControlMapSpec(v,nodes;lower=-3e4,upper=3e4,scale=1000.) for v in (:vz,:vx,:vy))...)
    @test F._layout_signature(named)==legacy && F._same_layout(legacy,named,at(ViewGeometry()))
    # the correction mapping holds the layout signature: the same reading
    corrections(frame,signature)=merge(at(frame),(model=(observation=nothing,),correction_signature="corrections-v1:"*signature,reference_id="r"))
    old=(control_mapping=(mapping="corrections-v1:"*legacy,reference_id="r"),)
    @test F._check_checkpoint_mapping(old,corrections(ViewGeometry(),present))
    @test_throws ArgumentError F._check_checkpoint_mapping(old,corrections(ViewGeometry(0.8,30.0,:inclined),present))
    @test F._check_checkpoint_mapping(old,corrections(ViewGeometry(),legacy))
    # a checkpoint of a run without camera datasets (the old observation file) carries no data or operator record: a camera
    # run takes it, for a restart and a fresh start, when the reference and the control representation agree
    camera=(model=(synthesizer=nothing,observation=F.CameraObservation(F.AbstractCameraDataset[],(1,1,2,2);data_signature="d")),
        correction_signature="absolute-v1",reference_id="r")
    plain=(control_mapping=(mapping="absolute-v1",reference_id="r"),)
    @test F._check_checkpoint_mapping(plain,camera)
    @test F._check_checkpoint_mapping(plain,camera;observations=false)
    @test_throws ArgumentError F._check_checkpoint_mapping((control_mapping=(mapping="absolute-v1",reference_id="other"),),camera)
    # a camera checkpoint is still checked for its data and its operator
    saved=(control_mapping=F._checkpoint_mapping(camera),)
    other=merge(camera,(model=(synthesizer=nothing,observation=F.CameraObservation(F.AbstractCameraDataset[],(1,1,2,2);data_signature="e")),))
    @test_throws ArgumentError F._check_checkpoint_mapping(saved,other)
    @test F._check_checkpoint_mapping(saved,other;observations=false)
end
