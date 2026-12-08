using Test, LinearAlgebra, Random, FFNOInversion
const MC=FFNOInversion
@testset "Camera geometry: area integration and exact transpose" begin
    rng=MersenneTwister(451);x=collect(0.:5.);y=collect(0.:3.);input=randn(rng,3,1,6,4)
    identity=CameraMap(x,y,1.,1.,ViewGeometry(),CameraGeometry(pixel_m=1.))
    @test camera_apply(identity,input)==input
    @test identity.coverage≈ones(6,4)
    for (mu,azimuth,roll,flip) in ((0.7,0.,0.,:none),(0.3,30.,17.,:x),(0.9,90.,-12.,:y))
        map=CameraMap(x,y,1.,1.,ViewGeometry(mu,azimuth,:inclined),CameraGeometry(pixel_m=1.,roll_deg=roll,flip=flip))
        out=camera_apply(map,input);seed=randn(rng,size(out))
        @test dot(out,seed)≈dot(input,camera_adjoint(map,seed)) rtol=1e-12 atol=1e-12
        @test camera_apply(map,ones(size(input)))≈ones(size(out)) atol=1e-12
        @test all(0 .<=map.coverage.<=1)
    end
    map=CameraMap(collect(0.:251.),collect(0.:251.),1.,1.,ViewGeometry(.3,0.,:inclined),CameraGeometry(pixel_m=1.))
    @test map.output_shape==(76,252)
    # Exactly matching projected area at mu=0.5, preserving the integral.
    map=CameraMap(x,y,1.,1.,ViewGeometry(.5,0.,:inclined),CameraGeometry(pixel_m=1.))
    @test sum(camera_apply(map,input))≈.5sum(input) atol=1e-12
    @test_throws ArgumentError MC._camera_geometry(Dict("pixel_arcsec"=>.059))
    geom=MC._camera_geometry(Dict("pixel_arcsec"=>.059,"observer_distance_au"=>1.))
    @test geom.pixel_m≈42790.98568432708 rtol=1e-5
end

@testset "Finer detector pixels: conservative resampling without per-call buffers" begin
    x=collect(0.:5.);y=collect(0.:3.);rng=MersenneTwister(452)
    input=randn(rng,3,1,6,4)
    for mu in (1.0,0.5)
        map=CameraMap(x,y,1.,1.,ViewGeometry(mu,0.,:inclined),CameraGeometry(pixel_m=0.25))
        out=zeros(3,1,map.output_shape...);bar=zeros(size(input));seed=randn(rng,size(out))
        MC.camera_apply!(out,map,input);MC.camera_adjoint!(bar,map,seed)
        @test map.output_shape==(round(Int,6mu/0.25),16)
        @test all(isapprox.(map.coverage,1;atol=1e-12))
        @test sum(out)*0.25^2≈mu*sum(input) atol=1e-12
        @test dot(out,seed)≈dot(input,bar) atol=1e-12
        @test camera_apply(map,ones(size(input)))≈ones(size(out)) atol=1e-12
        # Warmed in-place calls must not allocate image-sized temporaries.
        @test (@allocated MC.camera_apply!(out,map,input))<1024
        @test (@allocated MC.camera_adjoint!(bar,map,seed))<1024
    end
end

@testset "Spectral and spatial instrument response" begin
    wave=[1.,1.2,1.7,2.,2.1].*1e-6;measured=[1.3,1.8].*1e-6
    R=spectral_response(wave,measured)
    @test R*wave≈measured
    for type in (:gaussian,:fpi,:file,:filters)
        trans=type in (:file,:filters) ? [1. 2 3 4 5;5 4 3 2 1] : nothing
        R=spectral_response(wave,measured;type,fwhm_m=2e-7,finesse=12.,free_spectral_range_m=1e-6,transmission=trans)
        @test R*ones(5)≈ones(2)
        @test minimum(R)>=0
    end
    rng=MersenneTwister(4);a=randn(rng,4,1,5,7);b=randn(rng,size(a));kernel=[1. 2 3;4 5 6;7 8 9];kernel./=sum(kernel)
    @test dot(MC._sky_psf(a,kernel),b)≈dot(a,MC._sky_psf(b,kernel;transpose=true)) atol=1e-12
    @test MC._sky_psf(ones(size(a)),kernel)≈ones(size(a))
    airy=MC.camera_psf(Dict("psf"=>"airy","wavelength_m"=>6e-7,"aperture_m"=>1.,"observer_distance_m"=>1.5e11),4e4)
    @test sum(airy)≈1
    @test maximum(airy)==airy[(size(airy,1)+1)÷2,(size(airy,2)+1)÷2]
    camera=CameraMap(collect(0.:4.),collect(0.:6.),1.,1.,ViewGeometry(.7,30.,:inclined),CameraGeometry(pixel_m=.5,nx=6,ny=8))
    d=CameraDataset("a",1,[1,2,3,4],rand(rng,2,4),camera,kernel,2,[1.,2.],ones(4))
    op=CameraObservation([d],size(a));out=MC._camera_forward(op,a);seed=randn(rng,size(out))
    @test dot(out,seed)≈dot(a,MC._camera_transpose(op,seed)) rtol=1e-12 atol=1e-12
end

@testset "Ray sampling: moving column heights and their transpose" begin
    rng=MersenneTwister(27);z=[3.,2.,1.,0.];x=collect(0.:2.);y=collect(0.:3.);shape=(4,3,4)
    heights=repeat(reshape(z,:,1,1),1,3,4);heights.+=reshape(collect(0.:.01:.11),1,3,4)
    grid=Grid3D(VerticalAxis(:log10tau500,[-5.,-3.,-1.,1.]),x,y)
    a=Atmosphere3D(grid,5000 .+rand(rng,shape...),zeros(shape),zeros(shape),zeros(shape),zeros(shape);z=heights)
    za=[2.7,2.2,1.7,.7];v=ViewGeometry(.7,33.,:inclined);plan=MC.RaySamplingPlan(a,za,v,1.,1.)
    f=rand(rng,shape...).+2;df=randn(rng,shape);dz=.01randn(rng,shape);seed=randn(rng,plan.shape)
    for logarithmic in (false,true)
        jv=MC._ray_field_jvp(plan,f,df,dz;logarithmic)
        fb,zb=MC._ray_field_vjp(plan,f,seed;logarithmic)
        @test dot(jv,seed)≈dot(df,fb)+dot(dz,zb) rtol=1e-11 atol=1e-12
        h=1e-5;ap=deepcopy(a);am=deepcopy(a);ap.z.+=h.*dz;am.z.-=h.*dz
        fp=MC._ray_field(MC.RaySamplingPlan(ap,za,v,1.,1.),f.+h.*df;logarithmic)
        fm=MC._ray_field(MC.RaySamplingPlan(am,za,v,1.,1.),f.-h.*df;logarithmic)
        @test jv≈(fp.-fm)./(2h) rtol=1e-7 atol=1e-9
    end
end

if !isdefined(Main,:analytic_lm_fixture)
    withenv("FFNO_ANALYTIC_FIXTURES_ONLY"=>"1") do
        include("analytic_lm.jl")
    end
end
MC.supports_equilibrium_tangent(::AnalyticFixtureEquilibrium)=true
function MC.equilibrium_jvp!(d,::AnalyticFixtureEquilibrium,distributed,context)
    d.rho.=2 .*d.temperature;d.ne.=3 .*d.temperature;fill!(d.z,0);fill!(d.pgas,0);d
end
function MC.population_jvp_geometry!(out,::CoupledAnalyticPopulation,a,features,z_direction)
    out[:,:,:,1].=features[1,:,:,:]./1000 .+sum(@view(features[1,:,:,:]))/(2000length(a.temperature));out
end

function camera_solver_fixture(context=serial_context(options=ParallelOptions(threads_per_rank=Threads.nthreads())))
    f=analytic_lm_fixture(context);base=f.problem;dist=base.distributed;grid=dist.global_grid
    views=[ViewGeometry(.7,0.,:inclined),ViewGeometry(.9,40.,:inclined)]
    wave=base.workspace.intrinsic.wavelength_m;n=length(wave)
    synth=MC.MultiViewSynthesizer(base.model.synthesizer,dist,context,views,wave,[200e3,100e3,0.],40e3,40e3)
    nx,ny=size(dist.local_atmosphere.temperature)[2:3];intrinsic=SpectralCube(zeros(2n,1,nx,ny),repeat(wave,2),StokesSet(:I))
    datasets=CameraDataset[]
    for (i,v) in enumerate(views)
        map=CameraMap(grid.x,grid.y,40e3,40e3,v,CameraGeometry(pixel_m=40e3))
        R=[.2 .6 .2; .5 .3 .2]
        push!(datasets,CameraDataset("camera$i",i,collect((i-1)*n+1:i*n),R,map,ones(1,1),1,wave[1:2],ones(n)))
    end
    op=CameraObservation(datasets,(2n,1,length(grid.x),length(grid.y)))
    output=SpectralCube(zeros(op.packed_shape[1],1,nx,ny),collect(Float64,1:op.packed_shape[1]),StokesSet(:I))
    ws=HybridForwardWorkspace(base.workspace.populations,intrinsic,output,base.workspace.synthesis_cache)
    model=HybridForwardModel(base.model.populations,NonPRD(),synth,op,base.model.equilibrium,CapabilityManifest())
    before=ANALYTIC_PREDICTIONS[];forward!(ws,model,dist,context)
    @test ANALYTIC_PREDICTIONS[]-before==(isroot(context) ? 1 : 0)
    obs=ObservationCube(SpectralCube(copy(output.data),output.wavelength_m,output.stokes),ones(size(output.data)),ones(size(output.data)))
    # Internal padding must not participate in the objective.
    packedweights=zeros(op.packed_shape)
    for r in op.ranges;packedweights[r].=1;end
    localweights=distribute_field(Float64,isroot(context) ? packedweights : nothing,op.packed_shape,context;tag=1950).values
    obs=ObservationCube(obs.spectrum,obs.sigma,localweights)
    problem=DistributedInversionProblem(model,ws,dist,obs,base.regularization,40e3,40e3,context)
    (;problem,layout=f.layout,context)
end

@testset "Multiple camera residuals: analytic LM, L-BFGS and one population call" begin
    f=camera_solver_fixture();p=initial_parameters(f.layout);rng=MersenneTwister(342)
    before=ANALYTIC_PREDICTIONS[];linear=MC.coupled_residual_linearization(f.problem,f.layout,p,f.context)
    @test ANALYTIC_PREDICTIONS[]-before==1
    v=randn(rng,length(p));w=randn(rng,length(linear.residual))
    @test dot(MC.residual_jvp(linear,v),w)≈dot(v,MC.residual_vjp(linear,w)) rtol=1e-10 atol=1e-11
    @test ANALYTIC_PREDICTIONS[]-before==1 # products reuse the populations at this state
    dense=analytic_residual_jacobian(f.problem,f.layout,p,f.context)
    @test dense.jacobian'*(dense.jacobian*v)≈MC.residual_vjp(linear,MC.residual_jvp(linear,v)) rtol=1e-10 atol=1e-11
    x=scaled_parameters(f.layout,p);h=1e-5
    ep=evaluate_objective!(f.problem,f.layout,MC._physical_from_scaled(f.layout,x.+h.*v),f.context)
    em=evaluate_objective!(f.problem,f.layout,MC._physical_from_scaled(f.layout,x.-h.*v),f.context)
    @test dot(2dense.jacobian'*dense.residual,v)≈(ep.components.total-em.components.total)/(2h) rtol=1e-6 atol=1e-9
    opts=LMSolverOptions(linear_solver=:krylov,max_iterations=3,cg_max_iterations=20,cg_relative_tolerance=1e-9,curvature_probes=0)
    lm=lm_invert!(f.problem,f.layout,f.context;options=opts)
    @test lm.state.objective<dense.evaluation.components.total
    lb=lbfgs_invert!(f.problem,f.layout,HybridAdjointObjectiveGradient(),f.context;options=LBFGSSolverOptions(max_iterations=3))
    @test lb.state.objective<dense.evaluation.components.total
end
