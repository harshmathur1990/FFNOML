# The camera operator and its transpose with four Stokes components on this many ranks: gathered, they are the serial
# operator's. Run with mpiexec -n 1, 2, 3 (run_regression.sh).
using Test, LinearAlgebra, Random, FFNOInversion
const F=FFNOInversion
context=initialize_parallel(options=ParallelOptions(enabled=parse(Int,get(ENV,"PMI_SIZE",get(ENV,"OMPI_COMM_WORLD_SIZE","1")))>1,threads_per_rank=Threads.nthreads()))
nz,nx,ny,nl,S=3,9,6,7,4; stokes=StokesSet((:I,:Q,:U,:V)); x=collect(0:nx-1).*4e4; y=collect(0:ny-1).*4e4
grid=Grid3D(VerticalAxis(:z_m,[2e5,1e5,0.0]),x,y,ViewGeometry())
f()=fill(5e3,nz,nx,ny)
a=isroot(context) ? Atmosphere3D(grid,f(),f(),f(),f(),f()) : nothing
distributed=distribute_atmosphere(Float64,a,context); tile=distributed.tile
wave=collect(range(6562e-10,6563e-10;length=nl)); view=ViewGeometry(mu=0.8,azimuth_deg=30.0,geometry=:inclined)
dataset(name,pixel,roll)=CameraDataset(name,1,collect(1:nl),F.spectral_response(wave,wave[2:2:6];type=:gaussian,fwhm_m=2e-11),
    CameraMap(x,y,4e4,4e4,view,CameraGeometry(pixel_m=pixel,nx=5,ny=4,roll_deg=roll)),ones(1,1),1,wave[2:2:6],ones(nl);stokes)
operator()=CameraObservation([dataset("a",5e4,0.0),dataset("b",6e4,25.0)],(nl,S,nx,ny))
rng=MersenneTwister(3); global_in=randn(rng,nl,S,nx,ny); serial=operator(); reference=F._camera_forward(serial,global_in)
seed=randn(rng,size(reference)); reference_bar=F._camera_transpose(serial,seed)
part(g)=g[:,:,tile.xrange,tile.yrange]
cube(d)=SpectralCube(d,collect(Float64,1:size(d,1)),stokes)
model=operator(); out=cube(zeros(size(reference,1),S,length(tile.xrange),length(tile.yrange))); bar=zeros(size(part(global_in)))
F._distributed_observation!(out,cube(part(global_in)),model,distributed,context)
F.observation_vjp!(bar,part(seed),model,cube(part(global_in)),distributed,context)
@test out.data==part(reference) && bar==part(reference_bar)
isroot(context) && println("CAMERA_STOKES_MPI_OK ranks=$(context.size)")
F.MPI.Initialized() && F.MPI.Barrier(F.MPI.COMM_WORLD)
