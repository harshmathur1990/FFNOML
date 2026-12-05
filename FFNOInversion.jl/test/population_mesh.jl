using Test
using FFNOInversion
using LinearAlgebra
import HSEMHS

import WittBifrostEOS
const MESH_EOS_TABLE=get(ENV,"HSEMHS_EOS_TABLE","/mn/stornext/d9/data/harshm/data/hsemhs/cache/eos_table_fullz.h5")

"""CPU population model with an exact VJP: ln p_l = sum_c A[l,c] phi_c + B[l] z/1e6, phi from the FFNO features."""
struct SmoothMeshTestPopulations <: AbstractPopulationModel
    A::Matrix{Float64}
    B::Vector{Float64}
end
_mesh_test_phi(a,k,x,y)=(a.temperature[k,x,y]/5000,a.vx[k,x,y]/1e4,a.vy[k,x,y]/1e4,a.vz[k,x,y]/1e4,
    log10(a.ne[k,x,y])/20,log10(a.rho[k,x,y])/10)
const _MESH_TEST_SCALE=(1/5000,1e-4,1e-4,1e-4,1/20,1/10)
function FFNOInversion.predict_populations!(out,m::SmoothMeshTestPopulations,a::Atmosphere3D,cache=nothing)
    for I in CartesianIndices(a.temperature), l in axes(out,4)
        k,x,y=Tuple(I); phi=_mesh_test_phi(a,k,x,y)
        out[k,x,y,l]=exp(sum(m.A[l,c]*phi[c] for c in 1:6)+m.B[l]*a.z[k,x,y]/1e6)
    end
    out
end
function FFNOInversion.population_vjp!(feature_bar,z_bar,m::SmoothMeshTestPopulations,a::Atmosphere3D,population_bar)
    p=zeros(size(population_bar)); FFNOInversion.predict_populations!(p,m,a)
    fill!(feature_bar,0); fill!(z_bar,0)
    for I in CartesianIndices(a.temperature), l in axes(p,4)
        k,x,y=Tuple(I); g=population_bar[k,x,y,l]*p[k,x,y,l]
        for c in 1:6; feature_bar[c,k,x,y]+=g*m.A[l,c]*_MESH_TEST_SCALE[c]; end
        z_bar[k,x,y]+=g*m.B[l]/1e6
    end
    feature_bar,z_bar
end

"""Counts the VJPs asked for without a height cotangent."""
mutable struct FixedHeightsProbe <: AbstractPopulationModel
    inner::SmoothMeshTestPopulations
    fixed::Int
end
FFNOInversion.predict_populations!(out,m::FixedHeightsProbe,a::Atmosphere3D,cache=nothing)=predict_populations!(out,m.inner,a)
FFNOInversion.population_vjp!(fb,zb,m::FixedHeightsProbe,a::Atmosphere3D,pb)=population_vjp!(fb,zb,m.inner,a,pb)
FFNOInversion.population_vjp_fixed_heights!(fb,zb,m::FixedHeightsProbe,a,pb)=(m.fixed+=1; population_vjp!(fb,zb,m.inner,a,pb))

"""Log-tau atmosphere (top first) with photosphere-like T and rho and HSE-like heights varying by column."""
function mesh_test_atmosphere(;nx=3,ny=2,lt=collect(range(-6.0,1.4,length=38)))
    nz=length(lt); tau=exp10.(lt); f(g)=[g(k,x,y) for k in 1:nz, x in 1:nx, y in 1:ny]
    T=f((k,x,y)->(4300+1700*tau[k]^0.25)*(1+0.02x-0.03y))
    rho=f((k,x,y)->3e-4*tau[k]^0.45*(1+0.05y))
    ne=f((k,x,y)->1e19*tau[k]^0.6*(1+0.1x))
    z=f((k,x,y)->-1.2e5*log(tau[k])*(1+0.03x)+2e4*y)
    v(s)=f((k,x,y)->s*sin(0.3k+x-y))
    grid=Grid3D(VerticalAxis(:log10tau500,lt),collect(0.0:nx-1).*4.8e4,collect(0.0:ny-1).*4.8e4)
    Atmosphere3D(grid,T,v(1e3),v(-7e2),v(2e3),zeros(nz,nx,ny);rho=rho,ne=ne,z=z,
        logtau500=repeat(reshape(lt,nz,1,1),1,nx,ny))
end

@testset "Population mesh for native log-tau atmospheres" begin
    mesh=population_mesh(PopulationMeshConfig())
    @test issorted(mesh;rev=true) && mesh[1]==1.4e7 && mesh[end]==-1.0e6
    @test all(abs.(diff(mesh[end-200:end]).+2e4).<1e-6)                     # 20 km through the lower atmosphere
    @test maximum(-diff(mesh))<=1e5*1.5 && 300<length(mesh)<500
    @test_throws ArgumentError PopulationMeshConfig(bottom_m=5e6)
    @test FFNOInversion._population_mesh(Dict{String,Any}(),:log10tau500) isa PopulationMeshConfig
    @test FFNOInversion._population_mesh(Dict{String,Any}(),:z_m) isa PopulationMeshConfig
    @test FFNOInversion._population_mesh(Dict{String,Any}("mesh"=>Dict{String,Any}("enabled"=>false)),:log10tau500)===nothing
    @test FFNOInversion._population_mesh(Dict{String,Any}("mesh"=>Dict{String,Any}("spacing_m"=>1.5e4)),:log10tau500).spacing_m==1.5e4
    # an inversion runs FFNO only on a mesh that stays fixed: fixed by default, neither off nor adaptive
    inv(m)=FFNOInversion._population_mesh(Dict{String,Any}("mesh"=>Dict{String,Any}(m...)),:log10tau500;inversion=true)
    @test !inv(()).adaptive && FFNOInversion._population_mesh(Dict{String,Any}(),:log10tau500).adaptive
    @test !inv(("refinement"=>"fixed",)).adaptive
    @test_throws ArgumentError inv(("enabled"=>false,))
    @test_throws ArgumentError inv(("refinement"=>"adaptive",))
    @test_throws ArgumentError FFNOInversion._population_mesh(Dict{String,Any}("mesh"=>Dict{String,Any}("dz"=>1)),:log10tau500)

    eos=WittBifrostEOS.load_table(MESH_EOS_TABLE)
    config=PopulationMeshConfig(bottom_m=-1e6,top_m=3e6,spacing_m=2e4,uniform_top_m=2e6,stretch=1.05,max_spacing_m=5e4)
    inner=SmoothMeshTestPopulations([0.8 0.1 -0.2 0.3 1.1 0.9; -0.5 0.2 0.1 -0.4 0.7 1.3],[0.4,-0.6])
    model=MeshPopulationModel(inner,config,eos,274.0)
    atmos=mesh_test_atmosphere(); nz,nx,ny=size(atmos.temperature)

    # inside a column the interpolation is exact for variables linear in z
    lin=deepcopy(atmos)
    for x in 1:nx, y in 1:ny, k in 1:nz
        zz=lin.z[k,x,y]/1e6
        lin.temperature[k,x,y]=exp(8.6-0.2zz); lin.vx[k,x,y]=100+50zz; lin.ne[k,x,y]=exp10(18-zz); lin.rho[k,x,y]=exp10(-4-0.8zz)
    end
    f=FFNOInversion._mesh_features(model,lin); m=model.mesh
    for x in 1:nx, y in 1:ny
        inside=findall(z->lin.z[end,x,y]<=z<=lin.z[1,x,y],m)
        @test isapprox(log.(f[1,inside,x,y]),8.6 .- 0.2 .* m[inside]./1e6;rtol=1e-12)
        @test isapprox(f[2,inside,x,y],100 .+ 50 .* m[inside]./1e6;rtol=1e-12)
        @test isapprox(f[5,inside,x,y],18 .- m[inside]./1e6;rtol=1e-12)
        @test isapprox(f[6,inside,x,y],-4 .- 0.8 .* m[inside]./1e6;rtol=1e-12)
    end

    # below the column: hydrostatic equilibrium with d ln T / d ln P = nabla, velocities held
    f=FFNOInversion._mesh_features(model,atmos); x,y=2,1
    deep=findall(<(atmos.z[end,x,y]),m); @test length(deep)>20
    lnT=log.(f[1,deep,x,y]); lnrho=f[6,deep,x,y].*log(10)
    lnP=[FFNOInversion._mesh_lnP(eos,lnT[i],lnrho[i]) for i in eachindex(deep)]
    lnPb=FFNOInversion._mesh_lnP(eos,log(atmos.temperature[end,x,y]),log(atmos.rho[end,x,y]))
    @test all(isapprox.(lnT.-log(atmos.temperature[end,x,y]),0.13 .* (lnP.-lnPb);rtol=1e-8))
    dlnP=diff(lnP)./(-diff(m[deep]))
    rate=[(exp(lnrho[i])*274/exp(lnP[i])+exp(lnrho[i+1])*274/exp(lnP[i+1]))/2 for i in 1:length(deep)-1]
    @test maximum(abs.(dlnP./rate.-1))<1e-3
    @test all(f[2,deep,x,y].==atmos.vx[end,x,y])

    # back to the column: exact for populations log-linear in z
    loglin=MeshPopulationModel(SmoothMeshTestPopulations(zeros(2,6),[0.4,-0.6]),config,eos,274.0)
    out=zeros(nz,nx,ny,2); predict_populations!(out,loglin,atmos)
    @test isapprox(out[:,:,:,1],exp.(0.4 .* atmos.z ./ 1e6);rtol=1e-12)
    @test isapprox(out[:,:,:,2],exp.(-0.6 .* atmos.z ./ 1e6);rtol=1e-12)

    # the mesh's heights are fixed, so it asks its inner model for the VJP without a height cotangent
    probe=MeshPopulationModel(FixedHeightsProbe(SmoothMeshTestPopulations(zeros(2,6),[0.4,-0.6]),0),config,eos,274.0)
    predict_populations!(out,probe,atmos)
    population_vjp!(zeros(6,nz,nx,ny),zeros(nz,nx,ny),probe,atmos,ones(nz,nx,ny,2)); @test probe.inner.fixed==1

    # VJP against central differences in every input (temperature, velocities, ne, rho and heights)
    bar=reshape(cos.(1:nz*nx*ny*2),nz,nx,ny,2)
    objective(a)=(p=zeros(nz,nx,ny,2); predict_populations!(p,model,a); sum(bar.*p))
    feature_bar=zeros(6,nz,nx,ny); z_bar=zeros(nz,nx,ny)
    objective(atmos); population_vjp!(feature_bar,z_bar,model,atmos,bar)
    dT=0.01 .* sin.(1:nz*nx*ny); dv=reshape(cos.(2.0 .* (1:nz*nx*ny)),nz,nx,ny); dL=0.02 .* cos.(1:nz*nx*ny)
    dR=0.03 .* sin.(3.0 .* (1:nz*nx*ny)); dz=reshape(5.0 .* sin.(0.7 .* (1:nz*nx*ny)),nz,nx,ny)
    function moved(h)
        a=deepcopy(atmos)
        a.temperature.*=1 .+ h.*reshape(dT,nz,nx,ny); a.vx.+=h.*1e2 .* dv; a.vz.-=h.*3e2 .* dv
        a.ne.*=exp10.(h.*reshape(dL,nz,nx,ny)); a.rho.*=exp10.(h.*reshape(dR,nz,nx,ny)); a.z.+=h.*dz
        a
    end
    h=1e-4
    fd=(objective(moved(h))-objective(moved(-h)))/(2h)
    predicted=sum(feature_bar[1,:,:,:].*atmos.temperature.*reshape(dT,nz,nx,ny))+
        sum(feature_bar[2,:,:,:].*1e2 .* dv)-sum(feature_bar[4,:,:,:].*3e2 .* dv)+
        sum(feature_bar[5,:,:,:].*reshape(dL,nz,nx,ny))+sum(feature_bar[6,:,:,:].*reshape(dR,nz,nx,ny))+sum(z_bar.*dz)
    @test isapprox(predicted,fd;rtol=1e-5)
    @test any(!iszero,z_bar) && any(!iszero,feature_bar[6,end,:,:])          # heights and the deep extension enter

    # a native height grid bypasses the mesh
    zgrid=Grid3D(VerticalAxis(:z_m,collect(range(1e6,-1e5,length=5))),[0.0,4.8e4],[0.0])
    za=Atmosphere3D(zgrid,fill(5000.0,5,2,1),zeros(5,2,1),zeros(5,2,1),zeros(5,2,1),zeros(5,2,1);
        rho=fill(1e-5,5,2,1),ne=fill(1e17,5,2,1),z=repeat(reshape(collect(range(1e6,-1e5,length=5)),5,1,1),1,2,1))
    direct=zeros(5,2,1,2); wrapped=zeros(5,2,1,2)
    predict_populations!(direct,inner,za); predict_populations!(wrapped,model,za)
    @test wrapped==direct
end

@testset "Explicit and adaptive population meshes" begin
    parse(mesh)=FFNOInversion._population_mesh(Dict{String,Any}("mesh"=>mesh),:log10tau500)
    c=parse(Dict{String,Any}("heights_m"=>[2e6,1e6,0.0,-5e5]))
    @test population_mesh(c)==[2e6,1e6,0.0,-5e5] && !c.adaptive
    @test_throws ArgumentError parse(Dict{String,Any}("heights_m"=>[0.0,1e6]))
    @test_throws ArgumentError parse(Dict{String,Any}("refinement"=>"dynamic"))
    @test_throws ArgumentError parse(Dict{String,Any}("refinement"=>"adaptive","growth"=>1.0))
    c=parse(Dict{String,Any}("refinement"=>"adaptive","lnT_step"=>0.1,"min_spacing_m"=>5e3))
    @test c.adaptive && c.lnT_step==0.1 && c.min_spacing_m==5e3 && c.corona_temperature_k==1e6
    c=parse(Dict{String,Any}()); @test c.adaptive && c.extend && c.max_spacing_m==2e5 && c.min_spacing_m==1e4   # the default
    c=parse(Dict{String,Any}("refinement"=>"fixed")); @test !c.adaptive && c.max_spacing_m==1e5
    @test !parse(Dict{String,Any}("extend"=>false)).extend

    eos=WittBifrostEOS.load_table(MESH_EOS_TABLE)
    inner=SmoothMeshTestPopulations([0.8 0.1 -0.2 0.3 1.1 0.9; -0.5 0.2 0.1 -0.4 0.7 1.3],[0.4,-0.6])
    settings=(bottom_m=-1e6,top_m=3e6,uniform_top_m=2e6,max_spacing_m=1e5,min_spacing_m=5e3,growth=1.2)
    model=MeshPopulationModel(inner,PopulationMeshConfig(;settings...,adaptive=true),eos,274.0)
    atmos=mesh_test_atmosphere(); nz,nx,ny=size(atmos.temperature)
    out=zeros(nz,nx,ny,2); predict_populations!(out,model,atmos); m=model.mesh
    @test all(FFNOInversion.adaptive_population_mesh(model,atmos)==m for _ in 1:4)     # deterministic
    @test m[1]==3e6 && m[end]==-1e6 && issorted(m;rev=true)
    d=-diff(m)
    @test all(5e3*(1-1e-9) .<= d[1:end-1] .<= 1e5*(1+1e-9))
    @test maximum(d[2:end-1]./d[1:end-2])<=1.2*1.01 && maximum(d[1:end-2]./d[2:end-1])<=1.2*1.01
    # the criterion holds on every step that is not at the minimum spacing (to the probe's resolution)
    f=FFNOInversion._mesh_features(model,atmos); c=model.adaptive
    for i in findall(>(1.01*5e3),d[1:end-1])
        @test maximum(abs.(log.(f[1,i,:,:]./f[1,i+1,:,:])))<=1.5c.lnT_step
        @test maximum(abs.(f[6,i,:,:].-f[6,i+1,:,:]))<=1.5c.log_rho_step
    end
    # a steeper atmosphere gets more heights; a twice looser criterion fewer
    steep=deepcopy(atmos)             # T, nₑ and ρ changing 1.5 times as fast, the bottom (and the deep extension) kept
    for a in (steep.temperature,steep.ne,steep.rho); b=a[end:end,:,:]; a.=b.*(a./b).^1.5; end
    predict_populations!(out,model,steep); @test length(model.mesh)>length(m)
    loose=MeshPopulationModel(inner,PopulationMeshConfig(;settings...,adaptive=true,lnT_step=0.1,log_ne_step=0.2,
        log_rho_step=0.2,velocity_step_m_s=2e3),eos,274.0)
    predict_populations!(out,loose,atmos); @test length(loose.mesh)<length(m)
    # the VJP sees the mesh of the prediction (one mesh per atmosphere)
    predict_populations!(out,model,atmos); m=copy(model.mesh)
    population_vjp!(zeros(6,nz,nx,ny),zeros(nz,nx,ny),model,atmos,ones(nz,nx,ny,2)); @test model.mesh==m
    # extend = false: only between the columns' own lowest and highest point
    inside=MeshPopulationModel(inner,PopulationMeshConfig(;settings...,adaptive=true,extend=false),eos,274.0)
    predict_populations!(out,inside,atmos); mi=inside.mesh
    @test mi[1]==maximum(atmos.z[1,:,:]) && mi[end]==minimum(atmos.z[end,:,:]) && length(mi)<length(m)
    @test all(5e3*(1-1e-9) .<= -diff(mi)[1:end-1])
    # an explicit mesh equal to the adaptive one gives the same populations
    fixed=MeshPopulationModel(inner,PopulationMeshConfig(;settings...,heights_m=m),eos,274.0)
    ref=zeros(nz,nx,ny,2); predict_populations!(ref,fixed,atmos); predict_populations!(out,model,atmos)
    @test ref==out
end

function FFNOInversion.population_jvp!(population_dot,m::SmoothMeshTestPopulations,a::Atmosphere3D,feature_dot)
    p=zeros(size(population_dot)); FFNOInversion.predict_populations!(p,m,a)
    for I in CartesianIndices(a.temperature), l in axes(p,4)
        k,x,y=Tuple(I)
        population_dot[k,x,y,l]=p[k,x,y,l]*sum(m.A[l,c]*_MESH_TEST_SCALE[c]*feature_dot[c,k,x,y] for c in 1:6)
    end
    population_dot
end

@testset "Cubic column <-> mesh interpolation" begin
    F=FFNOInversion
    parse(mesh)=F._population_mesh(Dict{String,Any}("mesh"=>mesh),:log10tau500)
    @test parse(Dict{String,Any}()).interpolation===:linear
    @test parse(Dict{String,Any}("interpolation"=>"cubic")).interpolation===:cubic
    @test_throws ArgumentError parse(Dict{String,Any}("interpolation"=>"spline"))
    @test_throws ArgumentError PopulationMeshConfig(interpolation=:quadratic)

    # the spline: through the knots, the second derivatives of a dense solve, natural ends, exact for straight lines
    x=[3.0,2.6,1.9,1.5,0.7,0.2,-0.4,-1.3]; n=length(x); Y=[sin(1.3x[i]+c) for c in 1:2, i in 1:n]
    M=F._spline_second(x,Y)
    h=diff(x); T=zeros(n-2,n-2); R=zeros(2,n-2)
    for i in 2:n-1
        T[i-1,i-1]=2(h[i-1]+h[i]); i>2 && (T[i-1,i-2]=h[i-1]); i<n-1 && (T[i-1,i]=h[i])
        R[:,i-1]=6 .* ((Y[:,i+1]-Y[:,i])/h[i]-(Y[:,i]-Y[:,i-1])/h[i-1])
    end
    @test M[:,2:n-1]≈(T\R')' && all(M[:,[1,n]].==0)
    @test all(F._spline_value(x,Y,M,c,k,0.0)≈Y[c,k] && F._spline_value(x,Y,M,c,k,1.0)≈Y[c,k+1] for c in 1:2, k in 1:n-1)
    line=reshape(2.0 .- 0.7 .* x,1,n)
    @test all(isapprox(F._spline_value(x,line,F._spline_second(x,line),1,k,0.3),2.0-0.7*(x[k]+0.3*(x[k+1]-x[k]));atol=1e-12) for k in 1:n-1)
    # slope against differences; the transpose against differences in the values and the knots
    s(z)=(k=searchsortedlast(-x,-z); k=clamp(k,1,n-1); F._spline_value(x,Y,M,2,k,(z-x[k])/(x[k+1]-x[k])))
    @test isapprox(F._spline_slope(x,Y,M,2,3,0.4),(s(x[3]+0.4h[3]+1e-6)-s(x[3]+0.4h[3]-1e-6))/2e-6;rtol=1e-6)
    zeta=[(1,0.25,[0.3,-1.1]),(3,0.7,[1.2,0.4]),(4,0.1,[-0.6,0.9]),(7,0.55,[0.8,0.2])]    # (k, B on x, G): fixed heights
    zeta=[(k,x[k]+B*(x[k+1]-x[k]),G) for (k,B,G) in zeta]
    J(xx,YY)=(MM=F._spline_second(xx,YY); sum(G[c]*F._spline_value(xx,YY,MM,c,k,(z-xx[k])/(xx[k+1]-xx[k])) for (k,z,G) in zeta for c in 1:2))
    Ybar=zeros(2,n); xbar=zeros(n); F._spline_vjp!(Ybar,xbar,x,Y,M,[(k,(z-x[k])/(x[k+1]-x[k]),G) for (k,z,G) in zeta])
    dY=reshape(cos.(1:2n),2,n); dx=0.03 .* sin.(1:n); e=1e-6
    @test isapprox(sum(Ybar.*dY),(J(x,Y+e*dY)-J(x,Y-e*dY))/2e;rtol=1e-7)
    @test isapprox(sum(xbar.*dx),(J(x+e*dx,Y)-J(x-e*dx,Y))/2e;rtol=1e-6)

    eos=WittBifrostEOS.load_table(MESH_EOS_TABLE)
    config=PopulationMeshConfig(bottom_m=-1e6,top_m=3e6,spacing_m=2e4,uniform_top_m=2e6,stretch=1.05,max_spacing_m=5e4,
        interpolation=:cubic)
    inner=SmoothMeshTestPopulations([0.8 0.1 -0.2 0.3 1.1 0.9; -0.5 0.2 0.1 -0.4 0.7 1.3],[0.4,-0.6])
    model=MeshPopulationModel(inner,config,eos,274.0); @test model.interpolation===:cubic
    atmos=mesh_test_atmosphere(); nz,nx,ny=size(atmos.temperature); m=model.mesh

    # still exact for variables linear in z (log-linear for T, nₑ, ρ) and for populations log-linear in z
    lin=deepcopy(atmos)
    for x in 1:nx, y in 1:ny, k in 1:nz
        zz=lin.z[k,x,y]/1e6
        lin.temperature[k,x,y]=exp(8.6-0.2zz); lin.vx[k,x,y]=100+50zz; lin.ne[k,x,y]=exp10(18-zz); lin.rho[k,x,y]=exp10(-4-0.8zz)
    end
    f=F._mesh_features(model,lin)
    for x in 1:nx, y in 1:ny
        inside=findall(z->lin.z[end,x,y]<=z<=lin.z[1,x,y],m)
        @test isapprox(log.(f[1,inside,x,y]),8.6 .- 0.2 .* m[inside]./1e6;rtol=1e-12)
        @test isapprox(f[2,inside,x,y],100 .+ 50 .* m[inside]./1e6;rtol=1e-12)
        @test isapprox(f[6,inside,x,y],-4 .- 0.8 .* m[inside]./1e6;rtol=1e-12)
    end
    loglin=MeshPopulationModel(SmoothMeshTestPopulations(zeros(2,6),[0.4,-0.6]),config,eos,274.0)
    out=zeros(nz,nx,ny,2); predict_populations!(out,loglin,atmos)
    @test isapprox(out[:,:,:,1],exp.(0.4 .* atmos.z ./ 1e6);rtol=1e-10)
    # close to the linear map on a smooth atmosphere
    linear=MeshPopulationModel(inner,PopulationMeshConfig(bottom_m=-1e6,top_m=3e6,spacing_m=2e4,uniform_top_m=2e6,stretch=1.05,
        max_spacing_m=5e4),eos,274.0)
    pc=zeros(nz,nx,ny,2); pl=zeros(nz,nx,ny,2); predict_populations!(pc,model,atmos); predict_populations!(pl,linear,atmos)
    @test maximum(abs.(log.(pc./pl)))<1e-2

    # VJP and JVP against central differences in every input
    bar=reshape(cos.(1:nz*nx*ny*2),nz,nx,ny,2)
    objective(a)=(p=zeros(nz,nx,ny,2); predict_populations!(p,model,a); sum(bar.*p))
    feature_bar=zeros(6,nz,nx,ny); z_bar=zeros(nz,nx,ny)
    objective(atmos); population_vjp!(feature_bar,z_bar,model,atmos,bar)
    dT=reshape(0.01 .* sin.(1:nz*nx*ny),nz,nx,ny); dv=reshape(cos.(2.0 .* (1:nz*nx*ny)),nz,nx,ny)
    dL=reshape(0.02 .* cos.(1:nz*nx*ny),nz,nx,ny); dR=reshape(0.03 .* sin.(3.0 .* (1:nz*nx*ny)),nz,nx,ny)
    dz=reshape(5.0 .* sin.(0.7 .* (1:nz*nx*ny)),nz,nx,ny)
    function moved(h;z=true)
        a=deepcopy(atmos)
        a.temperature.*=1 .+ h.*dT; a.vx.+=h.*1e2 .* dv; a.vz.-=h.*3e2 .* dv
        a.ne.*=exp10.(h.*dL); a.rho.*=exp10.(h.*dR); z && (a.z.+=h.*dz)
        a
    end
    e=1e-4
    fd=(objective(moved(e))-objective(moved(-e)))/(2e)
    predicted=sum(feature_bar[1,:,:,:].*atmos.temperature.*dT)+sum(feature_bar[2,:,:,:].*1e2 .* dv)-
        sum(feature_bar[4,:,:,:].*3e2 .* dv)+sum(feature_bar[5,:,:,:].*dL)+sum(feature_bar[6,:,:,:].*dR)+sum(z_bar.*dz)
    @test isapprox(predicted,fd;rtol=1e-5)
    feature_dot=zeros(6,nz,nx,ny); feature_dot[1,:,:,:].=atmos.temperature.*dT; feature_dot[2,:,:,:].=1e2 .* dv
    feature_dot[4,:,:,:].=-3e2 .* dv; feature_dot[5,:,:,:].=dL; feature_dot[6,:,:,:].=dR
    population_dot=zeros(nz,nx,ny,2); population_jvp!(population_dot,model,atmos,feature_dot)
    @test isapprox(sum(bar.*population_dot),(objective(moved(e;z=false))-objective(moved(-e;z=false)))/(2e);rtol=1e-5)

    # a column point crossing a mesh height: linear has a kink there, cubic none
    x,y=2,1; k=nz÷2; j=findfirst(<(atmos.z[k,x,y]),m)
    function at(model,t)
        a=deepcopy(atmos); a.z[k,x,y]=m[j]+t; p=zeros(nz,nx,ny,2); predict_populations!(p,model,a); sum(bar.*p)
    end
    kink(model,h)=abs(at(model,h)-2at(model,0.0)+at(model,-h))/abs(at(model,h)-at(model,-h))
    @test kink(linear,1.0)>1e-2 && kink(model,1.0)<1e-4
end
