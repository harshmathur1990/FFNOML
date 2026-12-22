# Two views and their cameras across MPI ranks: the in-place gathers and scatters of the multi-view rays and the
# camera operator must give the serial result.
# `mpiexec -n R julia --project test/mpi_camera_worker.jl OUT` (R = 1, 2); compare the serialized results.
using FFNOInversion, Serialization, LinearAlgebra
ENV["FFNO_ANALYTIC_FIXTURES_ONLY"]="1"
include("analytic_lm.jl")
FFNOInversion.supports_equilibrium_tangent(::AnalyticFixtureEquilibrium)=true
function FFNOInversion.equilibrium_jvp!(d,::AnalyticFixtureEquilibrium,distributed,context)
    d.rho.=2 .*d.temperature;d.ne.=3 .*d.temperature;fill!(d.z,0);fill!(d.pgas,0);d
end
function FFNOInversion.population_jvp_geometry!(out,::CoupledAnalyticPopulation,a,features,z_direction)
    out[:,:,:,1].=features[1,:,:,:]./1000 .+sum(@view(features[1,:,:,:]))/(2000length(a.temperature));out
end
const F=FFNOInversion
context=initialize_parallel(options=ParallelOptions(enabled=true,threads_per_rank=Threads.nthreads()))
try
    f=analytic_lm_fixture(context);base=f.problem;dist=base.distributed;grid=dist.global_grid
    views=[ViewGeometry(0.7,0.0,:inclined),ViewGeometry(0.9,40.0,:inclined)]
    if get(ENV,"FFNO_CAMERA_TEST_MAIN_VIEW","0")=="1"
        # columns along the first view (an inclined main view): it is synthesized on them, the other sampled along rays
        a=gather_atmosphere(dist,context)
        tilted=isroot(context) ? Atmosphere3D(Grid3D(a.grid.vertical,a.grid.x,a.grid.y,views[1]),a.temperature,a.vx,a.vy,a.vz,a.vturb) : nothing
        dist=distribute_atmosphere(Float64,tilted,context);grid=dist.global_grid
        reconstruct_equilibrium!(base.model.equilibrium,dist,context)
    end
    wave=base.workspace.intrinsic.wavelength_m;n=length(wave)
    synth=F.MultiViewSynthesizer(base.model.synthesizer,dist,context,views,wave,[200e3,100e3,0.],40e3,40e3)
    nx,ny=size(dist.local_atmosphere.temperature)[2:3]
    # Finer detector sampling exercises the same MPI packing and transpose.
    pixel_m=parse(Float64,get(ENV,"FFNO_CAMERA_TEST_PIXEL_M","40000"))
    datasets=[CameraDataset("camera$i",i,collect((i-1)*n+1:i*n),[.2 .6 .2;.5 .3 .2],
        CameraMap(grid.x,grid.y,40e3,40e3,v,CameraGeometry(pixel_m=pixel_m)),ones(1,1),1,wave[1:2],ones(n)) for (i,v) in enumerate(views)]
    op=CameraObservation(datasets,(2n,1,length(grid.x),length(grid.y)))
    ws=HybridForwardWorkspace(base.workspace.populations,SpectralCube(zeros(2n,1,nx,ny),repeat(wave,2),StokesSet(:I)),
        SpectralCube(zeros(op.packed_shape[1],1,nx,ny),collect(Float64,1:op.packed_shape[1]),StokesSet(:I)),base.workspace.synthesis_cache)
    model=HybridForwardModel(base.model.populations,NonPRD(),synth,op,base.model.equilibrium,CapabilityManifest())
    forward!(ws,model,dist,context)
    weights=zeros(op.packed_shape);for r in op.ranges;weights[r].=1;end
    localweights=distribute_field(Float64,isroot(context) ? weights : nothing,op.packed_shape,context;tag=1950).values
    obs=ObservationCube(SpectralCube(1.01 .*ws.output.data,ws.output.wavelength_m,ws.output.stokes),ones(size(ws.output.data)),localweights)
    problem=DistributedInversionProblem(model,ws,dist,obs,base.regularization,40e3,40e3,context)
    p=initial_parameters(f.layout)
    start=evaluate_objective!(problem,f.layout,p,context).components.total
    linear=F.coupled_residual_linearization(problem,f.layout,p,context)
    v=sin.(1:length(p));jv=F.residual_jvp(linear,v)
    vj=F.residual_vjp(linear,jv)                          # J'J v: the same on every rank count
    fit=lm_invert!(problem,f.layout,context;options=LMSolverOptions(linear_solver=:krylov,max_iterations=2,cg_max_iterations=20,
        cg_relative_tolerance=1e-9,curvature_probes=0))
    if isroot(context)
        open(ARGS[1],"w") do io
            serialize(io,(start=start,jtjv=vj,objective=fit.state.objective,parameters=fit.state.parameters))
        end
        println("CAMERA_MPI_OK ranks=$(context.size) start=$start objective=$(fit.state.objective)")
    end
finally
    finalize_parallel!(context)
end
