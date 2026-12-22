using Test, FFNOInversion, LinearAlgebra

struct AnalyticFixtureEquilibrium <: AbstractEquilibriumBackend end
FFNOInversion.supports_equilibrium_adjoint(::AnalyticFixtureEquilibrium)=true
function FFNOInversion.reconstruct_equilibrium!(::AnalyticFixtureEquilibrium,distributed,context)
    a=distributed.local_atmosphere; shape=size(a.temperature)
    a.pgas=ones(shape); a.rho=2 .*a.temperature; a.ne=3 .*a.temperature
    a.z=repeat(reshape(collect(range(200e3,0;length=shape[1])),:,1,1),1,shape[2],shape[3])
    a.logtau500=repeat(reshape(native_depth(a.grid),:,1,1),1,shape[2],shape[3])
    EquilibriumOutcome(true,:converged,:column_hse,:analytic_fixture,0,0.0,String[],nothing)
end
function FFNOInversion.equilibrium_vjp!(bar,::AnalyticFixtureEquilibrium,distributed,context)
    bar.temperature.+=2 .*bar.rho.+3 .*bar.ne
    :exact
end
struct CoupledAnalyticPopulation <: AbstractPopulationModel end
FFNOInversion.supports_analytic_derivatives(::CoupledAnalyticPopulation)=true
# population predictions so far: the tests count the forward runs that reach the population model
if !isdefined(@__MODULE__,:ANALYTIC_PREDICTIONS)
    const ANALYTIC_PREDICTIONS=Ref(0)
end
function FFNOInversion.predict_populations!(out,::CoupledAnalyticPopulation,a,cache=nothing)
    ANALYTIC_PREDICTIONS[]+=1
    # Every output column depends on every input column; a block-diagonal Jacobian is incorrect.
    out[:,:,:,1].=a.temperature./1000 .+ sum(a.temperature)/(2000length(a.temperature))
    out
end
function FFNOInversion.population_vjp!(feature_bar,z_bar,::CoupledAnalyticPopulation,a,population_bar)
    fill!(feature_bar,0); fill!(z_bar,0)
    @views feature_bar[1,:,:,:].=population_bar[:,:,:,1]./1000 .+ sum(population_bar)/(2000length(a.temperature))
    feature_bar,z_bar
end

function analytic_lm_fixture(context=serial_context(options=ParallelOptions(threads_per_rank=Threads.nthreads())))
    grid=Grid3D([-5.0,-3.0,-1.0],[0.0,40e3],[0.0,40e3]); shape=(3,2,2)
    a=Atmosphere3D(grid,fill(5000.0,shape),zeros(shape),zeros(shape),zeros(shape),zeros(shape))
    dist=distribute_atmosphere(Float64,isroot(context) ? a : nothing,context)
    wave=collect(range(656.27e-9,656.29e-9;length=3))
    ws=HybridForwardWorkspace(Float64,dist,wave,StokesSet(:I),1)
    pops=RootDistributedPopulationModel(isroot(context) ? CoupledAnalyticPopulation() : nothing,1)
    model=HybridForwardModel(pops,NonPRD(),MockIntensitySynthesizer(),IdentityObservation(),
        AnalyticFixtureEquilibrium(),CapabilityManifest())
    nodes=NodeField(reshape([4700.,5300.,4900.,5500.,5100.,5700.,5300.,5900.],2,2,2),[-5.,-1.])
    layout=ControlMapLayout(ControlMapSpec(:temperature,nodes;lower=3000.,upper=8000.,scale=1000.))
    forward!(ws,model,dist,context)
    observation=ObservationCube(SpectralCube(copy(ws.output.data),wave,StokesSet(:I)),ones(size(ws.output.data)),ones(size(ws.output.data)))
    reg=RegularizationSpec(VerticalRegularizationSpec((1,0,0,0,0,0,0),1e-3,ntuple(_->1.,7)),
        Dict(:temperature=>0.1),Dict(:temperature=>1000.),1)
    problem=DistributedInversionProblem(model,ws,dist,observation,reg,40e3,40e3,context)
    (;problem,layout,context)
end

if get(ENV,"FFNO_ANALYTIC_FIXTURES_ONLY","0")!="1"
@testset "Full analytic Jacobian and globally coupled LM" begin
    f=analytic_lm_fixture(); F=FFNOInversion; p=initial_parameters(f.layout); x=scaled_parameters(f.layout,p)
    linear=analytic_residual_jacobian(f.problem,f.layout,p,f.context)
    @test linear.reason===:complete && linear.rows==length(linear.residual)
    @test sum(abs2,linear.residual)≈linear.evaluation.components.total
    @test all(!iszero,linear.jacobian[1,:]) # the first output responds to other spatial columns
    function residual(v)
        e=evaluate_objective!(f.problem,f.layout,F._physical_from_scaled(f.layout,v),f.context)
        data=vec((f.problem.workspace.output.data.-f.problem.observation.spectrum.data)./sqrt(f.problem.active_residual_count))
        blocks=F.regularization_residual_blocks(f.problem.distributed.local_atmosphere,f.problem.regularization,40e3,40e3)
        vcat(data,(b.residual for b in blocks)...)
    end
    direction=sin.(1:length(x)); h=1e-4
    @test linear.jacobian*direction≈(residual(x.+h.*direction).-residual(x.-h.*direction))./(2h) rtol=1e-8 atol=1e-9
    @test F._solver(Dict("method"=>"lm")) isa LMSolverOptions
    @test_throws ArgumentError F._solver(Dict("method"=>"lm","jacobian"=>"finite_difference"))
    @test_throws ArgumentError analytic_residual_jacobian(f.problem,f.layout,p,f.context;maximum_parameters=1)
    @test_throws ArgumentError analytic_residual_jacobian(f.problem,f.layout,p,f.context;maximum_bytes=1)
    stopped=analytic_residual_jacobian(f.problem,f.layout,p,f.context;stop=()->:stop_requested)
    @test stopped.jacobian===nothing && stopped.reason===:stop_requested
    # Different variables, derivative orders and boundary shapes must retain independent pullback closures.
    a=deepcopy(f.problem.distributed.local_atmosphere)
    a.temperature.+=reshape(sin.(1:length(a.temperature)),size(a.temperature))
    a.vz.=reshape(cos.(1:length(a.vz)),size(a.vz)); a.vturb.=400; a.pgas.=2
    spec=RegularizationSpec(VerticalRegularizationSpec((4,1,3,0,0,0,1),0.1,ntuple(_->1.,7)),
        Dict(:temperature=>0.2,:vlos=>0.1),Dict(:temperature=>1000.,:vlos=>1000.,:vturb=>1000.),2)
    blocks=F.regularization_residual_blocks(a,spec,40e3,40e3)
    @test sum(sum(abs2,b.residual) for b in blocks)≈regularization_penalty(a,spec,40e3,40e3).total
    for (i,block) in enumerate(blocks)
        field=F._atmospheric_variable(a,block.variable); delta=reshape(sin.(1:length(field)),size(field))
        seed=cos.(1:length(block.residual)); expected=sum(block.pullback(seed).*delta)
        saved=copy(field); field.=saved.+h.*delta
        plus=dot(seed,F.regularization_residual_blocks(a,spec,40e3,40e3)[i].residual)
        field.=saved.-h.*delta
        minus=dot(seed,F.regularization_residual_blocks(a,spec,40e3,40e3)[i].residual)
        field.=saved
        @test expected≈(plus-minus)/(2h) rtol=1e-6 atol=1e-10
    end
    options=LMSolverOptions(max_iterations=4,objective_tolerance=0.0,gradient_tolerance=1e-12)
    result=lm_invert!(f.problem,f.layout,f.context;options)
    @test result.state.objective<1e-4*linear.evaluation.components.total
    @test all(r->!r.accepted || (r.actual_decrease>0 && r.predicted_decrease>0),result.state.history)
    @test all(r->r.step_norm<=options.maximum_scaled_step+1e-12,result.state.history)
    mktempdir() do directory
        path=joinpath(directory,"lm.checkpoint")
        first=lm_invert!(f.problem,f.layout,f.context;options=F._with_options(options;max_iterations=2,checkpoint_path=path))
        resumed=lm_invert!(f.problem,f.layout,f.context;restart=true,options=F._with_options(options;checkpoint_path=path))
        @test resumed.state.parameters≈result.state.parameters rtol=1e-12
        @test resumed.state.damping==result.state.damping
        finished=lm_invert!(f.problem,f.layout,f.context;restart=true,iterate=false,
            options=F._with_options(options;checkpoint_path=path))
        @test finished.state.parameters==resumed.state.parameters
        write_lm_diagnostics(directory,result,f.layout,f.context)
        @test isfile(joinpath(directory,"summary.toml"))
        stop_file=joinpath(directory,"STOP"); touch(stop_file)
        stop=lm_invert!(f.problem,f.layout,f.context;options=F._with_options(options;stop_file))
        @test stop.state.termination===:stop_requested && stop.state.jacobian_evaluations==0
        # a restart file stops after the iteration's checkpoint; the next run starts afresh from its controls
        rm(stop_file); restart_file=joinpath(directory,"RESTART"); touch(restart_file)
        @test_throws ArgumentError F._validate(F._with_options(options;restart_file))
        restarted=lm_invert!(f.problem,f.layout,f.context;options=F._with_options(options;restart_file,checkpoint_path=path))
        @test restarted.state.termination===:restart_requested && restarted.state.iteration==1
        @test F._lm_initial_controls(path,f.layout,f.problem,f.context)==restarted.state.parameters
    end
end
if isdefined(Main,:fake_fsdp_population_backend)
@testset "TOML LM selection reaches execution and HDF5 outputs" begin
    F=FFNOInversion; f=analytic_lm_fixture()
    mktempdir() do directory
        document=F.TOML.parsefile(joinpath(@__DIR__,"configs","example_intensity_nonprd.toml"))
        document["solver"]=Dict("method"=>"lm","max_iterations"=>1,
            "checkpoint_path"=>joinpath(directory,"lm.checkpoint"))
        document["regions"]=[Dict("start_angstrom"=>6562.7,"step_angstrom"=>0.1,"count"=>3,
            "normalization"=>1.0,"psf_type"=>"none","sources"=>[Dict("mode"=>"ffno")])]
        document["inversion"]=Dict("node_model"=>"value","controls"=>[Dict("variable"=>"temperature",
            "log_tau_nodes"=>[-5.,-1.],"control_nx"=>2,"control_ny"=>2,"lower"=>3000.,"upper"=>8000.,"scale"=>1000.)])
        document["regularization"]=Dict("vertical"=>Dict("types"=>zeros(Int,7),"regularize"=>0.0))
        document["parallel"]=Dict("enabled"=>false,"threads_per_rank"=>Threads.nthreads())
        document["outputs"]=Dict("synthesis_file"=>joinpath(directory,"synthesis.h5"),
            "atmosphere_file"=>joinpath(directory,"atmosphere.h5"))
        path=joinpath(directory,"run.toml"); open(io->F.TOML.print(io,document),path,"w")
        config=FFNOInversion.load_expanded_config(path)
        @test config.solver isa LMSolverOptions
        @test occursin("solver=lm",dry_run_summary(config))
        server=Ref{Any}()
        factory=InversionModelFactory(1,(cfg,dist,ws,context)->begin
            backend,task=fake_fsdp_population_backend(value=1.0f0);server[]=task
            HybridForwardModel(backend,NonPRD(),MockIntensitySynthesizer(),IdentityObservation(),
                AnalyticFixtureEquilibrium(),CapabilityManifest())
        end)
        inputs=F.InversionInputBundle(f.problem.distributed.local_atmosphere,f.problem.observation)
        result=run_inversion!(config,inputs,factory,f.context;gradient_backend=ForbiddenForwardGradient())
        wait(server[])
        @test result.solver isa LMInversionResult
        @test result.solver.state.termination===:gradient_tolerance
        write_inversion_outputs(config,result)
        F.HDF5.h5open(config.outputs.atmosphere_file,"r") do file
            @test read(F.HDF5.attributes(file)["solver_method"])=="lm"
        end
        finished=run_inversion!(config,inputs,factory,f.context;finish=true,
            gradient_backend=ForbiddenForwardGradient())
        wait(server[])
        @test finished.solver.state.parameters==result.solver.state.parameters
    end
end
end
end
