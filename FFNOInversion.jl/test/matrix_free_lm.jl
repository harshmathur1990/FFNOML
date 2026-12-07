using Test, FFNOInversion, LinearAlgebra, Random
if !isdefined(Main,:analytic_lm_fixture)
    withenv("FFNO_ANALYTIC_FIXTURES_ONLY"=>"1") do
        include("analytic_lm.jl")
    end
end
FFNOInversion.supports_equilibrium_tangent(::AnalyticFixtureEquilibrium)=true
function FFNOInversion.equilibrium_jvp!(d,::AnalyticFixtureEquilibrium,distributed,context)
    d.rho.=2 .*d.temperature;d.ne.=3 .*d.temperature;fill!(d.z,0);fill!(d.pgas,0);d
end
function FFNOInversion.population_jvp_geometry!(out,::CoupledAnalyticPopulation,a,features,z_direction)
    @views out[:,:,:,1].=features[1,:,:,:]./1000 .+ sum(features[1,:,:,:])/(2000length(a.temperature))
    out
end

# Hermite controls on T and vlos, vertical types 4, 1 and a pgas boundary, second-order horizontal smoothing: every
# product path that keeps buffers, on an nx × nx map
function buffered_lm_fixture(nx;context=serial_context(options=ParallelOptions(threads_per_rank=Threads.nthreads())))
    nz=20;grid=Grid3D(collect(range(-6.0,1.0;length=nz)),collect(0:nx-1).*40e3,collect(0:nx-1).*40e3);shape=(nz,nx,nx)
    a=Atmosphere3D(grid,fill(5000.0,shape),zeros(shape),zeros(shape),zeros(shape),fill(1e3,shape))
    dist=distribute_atmosphere(Float64,isroot(context) ? a : nothing,context)
    wave=collect(range(656.27e-9,656.29e-9;length=11))
    ws=HybridForwardWorkspace(Float64,dist,wave,StokesSet(:I),1)
    pops=RootDistributedPopulationModel(isroot(context) ? CoupledAnalyticPopulation() : nothing,1)
    model=HybridForwardModel(pops,NonPRD(),MockIntensitySynthesizer(),IdentityObservation(),
        AnalyticFixtureEquilibrium(),CapabilityManifest())
    node(v)=NodeField(v.+reshape(100 .*sin.(1:45),5,3,3),[-6.,-4.,-2.,0.,1.],:log10tau500,:hermite)
    layout=ControlMapLayout(ControlMapSpec(:temperature,node(4800.);lower=3000.,upper=9000.,scale=1000.),
        ControlMapSpec(:vlos,node(0.);lower=-2e4,upper=2e4,scale=1000.))
    forward!(ws,model,dist,context)
    observation=ObservationCube(SpectralCube(1.01 .*ws.output.data,wave,StokesSet(:I)),ones(size(ws.output.data)),ones(size(ws.output.data)))
    reg=RegularizationSpec(VerticalRegularizationSpec((4,1,0,0,0,0,1),0.3,ntuple(_->1.,7)),
        Dict(:temperature=>0.1,:vlos=>0.05),Dict(:temperature=>1000.,:vlos=>1000.,:pgas_boundary=>0.1),2)
    (;problem=DistributedInversionProblem(model,ws,dist,observation,reg,40e3,40e3,context),layout,context)
end

if get(ENV,"FFNO_MF_FIXTURES_ONLY","0")!="1"
@testset "Matrix-free coupled residual products and LM" begin
    F=FFNOInversion;f=analytic_lm_fixture();p=initial_parameters(f.layout);rng=MersenneTwister(37)
    dense=analytic_residual_jacobian(f.problem,f.layout,p,f.context)
    linear=F.coupled_residual_linearization(f.problem,f.layout,p,f.context)
    v=randn(rng,length(p));w=randn(rng,length(linear.residual))
    jv=F.residual_jvp(linear,v);jtw=F.residual_vjp(linear,w)
    @test dot(jv,w)≈dot(v,jtw) rtol=1e-11 atol=1e-12
    @test F.residual_vjp(linear,jv)≈dense.jacobian'*(dense.jacobian*v) rtol=1e-11 atol=1e-11
    @test F.residual_vjp(linear,linear.residual)≈dense.jacobian'*dense.residual rtol=1e-11 atol=1e-11
    @test sum(abs2,linear.residual)≈dense.evaluation.components.total
    lambda=0.3;matrix=2dense.jacobian'dense.jacobian+lambda*I;rhs=randn(rng,length(p))
    product(v)=2 .*F.residual_vjp(linear,F.residual_jvp(linear,v)).+lambda.*v
    cg=F.lm_pcg(product,rhs,diag(matrix),f.context;relative_tolerance=1e-11,max_iterations=30)
    @test cg.reason===:tolerance
    @test cg.step≈matrix\rhs rtol=1e-9 atol=1e-9
    @test F._solver(Dict("method"=>"lm","linear_solver"=>"krylov")) isa LMSolverOptions
    options=LMSolverOptions(linear_solver=:krylov,max_iterations=4,curvature_probes=2,
        cg_relative_tolerance=1e-9,cg_max_iterations=20,objective_tolerance=0.,gradient_tolerance=1e-12)
    result=lm_invert!(f.problem,f.layout,f.context;options)
    @test result.state.linear_solver===:krylov
    @test result.state.jvp_evaluations>0 && result.state.adjoint_evaluations>0
    @test result.state.objective<1e-3*dense.evaluation.components.total
    @test all(record->!record.accepted || record.actual_decrease>0,result.state.history)
    mktempdir() do directory
        checkpoint=joinpath(directory,"mf.checkpoint")
        short=F._with_options(options;max_iterations=2,checkpoint_path=checkpoint)
        partial=lm_invert!(f.problem,f.layout,f.context;options=short)
        continued=lm_invert!(f.problem,f.layout,f.context;options=F._with_options(options;checkpoint_path=checkpoint),restart=true)
        @test continued.state.parameters≈result.state.parameters rtol=1e-11
        @test continued.state.damping==result.state.damping
    end
    auto=lm_invert!(f.problem,f.layout,f.context;options=F._with_options(options;linear_solver=:auto,maximum_parameters=1,max_iterations=1))
    @test auto.state.linear_solver===:krylov
end

@testset "Matrix-free LM reuses the evaluation the workspace holds" begin
    F=FFNOInversion;f=analytic_lm_fixture();p=initial_parameters(f.layout)
    first=evaluate_objective!(f.problem,f.layout,p,f.context)
    n=ANALYTIC_PREDICTIONS[]
    linear=F.coupled_residual_linearization(f.problem,f.layout,p,f.context)
    @test ANALYTIC_PREDICTIONS[]==n
    @test linear.evaluation===first
    q=copy(p);q[1]+=50.0
    evaluate_objective!(f.problem,f.layout,q,f.context)
    @test F.last_evaluation(f.problem,p)===nothing
    n=ANALYTIC_PREDICTIONS[]
    again=F.coupled_residual_linearization(f.problem,f.layout,p,f.context)
    @test ANALYTIC_PREDICTIONS[]==n+1
    @test again.evaluation.components.total==first.components.total
    @test again.residual==linear.residual
    # a control change without an evaluation: the workspace no longer holds an evaluation
    apply_control_maps!(f.problem,f.layout,q)
    @test F.last_evaluation(f.problem,q)===nothing

    # a whole LM: every forward evaluation the solver counts is either a prediction or a reuse, and every iteration's
    # linearization reuses the evaluation before it (iteration 0, or the accepted trial)
    options=LMSolverOptions(linear_solver=:krylov,max_iterations=3,curvature_probes=2,
        cg_relative_tolerance=1e-9,cg_max_iterations=20,objective_tolerance=0.,gradient_tolerance=1e-12)
    g=analytic_lm_fixture();before=ANALYTIC_PREDICTIONS[]
    result,text=mktemp() do path,io
        r=redirect_stdout(io) do
            lm_invert!(g.problem,g.layout,g.context;options)
        end
        flush(io);(r,read(path,String))
    end
    reused=count("FORWARD event=reuse_evaluation",text)
    @test result.state.iteration==3
    @test reused>=result.state.iteration
    @test ANALYTIC_PREDICTIONS[]-before+reused==result.state.forward_evaluations
    # the final output evaluation finds the solver's parameters in the workspace
    @test F.last_evaluation(g.problem,result.state.parameters)!==nothing
end

@testset "Matrix-free products keep their buffers" begin
    F=FFNOInversion
    function product_bytes(nx)
        f=buffered_lm_fixture(nx);p=initial_parameters(f.layout)
        linear=F.coupled_residual_linearization(f.problem,f.layout,p,f.context)
        v=sin.(1:length(p));w=cos.(1:length(linear.residual))
        F.residual_vjp(linear,F.residual_jvp(linear,v))          # the first products allocate the buffers
        (jvp=(@allocated F.residual_jvp(linear,v))-sizeof(linear.residual),vjp=(@allocated F.residual_vjp(linear,w)),
            field=8*length(f.problem.distributed.local_atmosphere.temperature),buffers=f.problem.workspace.derivatives)
    end
    small=product_bytes(6);large=product_bytes(24)
    @test large.buffers isa F.DerivativeBuffers && haskey(large.buffers.regularization.halos,2)
    # beyond the J v vector it returns, no product allocates anything that grows with the map (16 times more columns):
    # cotangents, spectra, the population exchange and the regularization halos are the problem's buffers
    @test large.jvp-small.jvp<large.field/8
    @test large.vjp-small.vjp<large.field/8
end
end
