using Test, FFNOInversion, Random

# The azimuth is an angle: its regularization takes the shortest way round, so it does not depend on where the ±180° cut
# falls. A field whose azimuth crosses the cut, and the same field turned away from it, have the same penalty and, turned
# back, the same gradient, on every route (the reference penalty, the distributed one and its gradient, the residual
# blocks of dense and matrix-free LM).
@testset "azimuth regularization: no jump at ±180° (type $typ, order $order)" for typ in (1,2,4), order in (1,2)
    F=FFNOInversion; context=initialize_parallel(options=ParallelOptions(threads_per_rank=Threads.nthreads())); rng=MersenneTwister(5)
    nz,nx,ny=9,6,5; dx,dy=4e4,5e4
    grid=Grid3D(VerticalAxis(:log10tau500,collect(range(-6.0,1.0;length=nz))),dx.*(0:nx-1),dy.*(0:ny-1),ViewGeometry())
    # around 180°, varying by up to ±0.5 rad; |B⊥| near 0.05 T
    phi=pi .+ [0.25sin(0.7k+0.9i)+0.25cos(0.8j) for k in 1:nz,i in 1:nx,j in 1:ny]; h=0.05 .+0.01 .*rand(rng,nz,nx,ny)
    function field(turn)
        B=MagneticField3D(h.*cos.(phi.+turn),h.*sin.(phi.+turn),fill(0.02,nz,nx,ny)); u()=fill(1e3,nz,nx,ny)
        distribute_atmosphere(Float64,Atmosphere3D(grid,fill(5e3,nz,nx,ny),u(),u(),u(),u();magnetic_field=B,pgas=u()),context)
    end
    types=zeros(Int,7); types[6]=typ
    spec=RegularizationSpec(vertical=VerticalRegularizationSpec(Tuple(types),0.7,ntuple(_->1.0,7)),horizontal=Dict(:azi=>1e8),
        scales=Dict(:azi=>0.5),horizontal_order=order)
    cut=field(0.0); away=field(-pi+0.3)
    az=F.observer_field_component(cut.local_atmosphere,:azi); @test maximum(az)>3 && minimum(az)< -3     # it crosses the cut
    penalty(d)=distributed_regularization_penalty(d,spec,dx,dy,context).total
    @test penalty(cut)≈penalty(away) rtol=1e-10
    @test regularization_penalty(cut.local_atmosphere,spec,dx,dy).total≈penalty(cut) rtol=1e-12
    blocks=F.regularization_residual_blocks(cut.local_atmosphere,spec,dx,dy)
    @test sum(b->sum(abs2,b.residual),blocks)≈penalty(cut) rtol=1e-12
    problem=(distributed=cut,regularization=spec,dx_m=dx,dy_m=dy); distributed_blocks=F._distributed_residual_blocks(problem,context)
    @test sum(b->sum(abs2,b.residual),distributed_blocks)≈penalty(cut) rtol=1e-12
    bar(d)=(b=AtmosphereCotangent(d.local_atmosphere); distributed_regularization_vjp!(b,d,spec,dx,dy,context); b.magnetic_field)
    g,ga=bar(cut),bar(away); c,s=cos(-pi+0.3),sin(-pi+0.3)
    @test c.*g.Bx.-s.*g.By≈ga.Bx rtol=1e-9
    @test s.*g.Bx.+c.*g.By≈ga.By rtol=1e-9
    jt=AtmosphereCotangent(cut.local_atmosphere); foreach(b->F._block_vjp!(jt,b,2 .*b.residual,problem,context),distributed_blocks)
    @test jt.magnetic_field.Bx≈g.Bx rtol=1e-10
    # the gradient at the cut against central differences
    d1,d2=randn(rng,nz,nx,ny),randn(rng,nz,nx,ny); B=cut.local_atmosphere.magnetic_field; x0,y0=copy(B.Bx),copy(B.By)
    at(e)=(B.Bx.=x0.+e.*d1; B.By.=y0.+e.*d2; penalty(cut)); e=1e-7
    @test (at(e)-at(-e))/2e≈sum(g.Bx.*d1)+sum(g.By.*d2) rtol=1e-6
end
