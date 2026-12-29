using Test, Random
using FFNOInversion
import Muspel

@testset "Phase 3 production Muspel adapter" begin
    T=Float32; nz,nx,ny=5,1,1
    grid=Grid3D(T[-5,-4,-3,-2,-1],T[0],T[0])
    shape=(nz,nx,ny); temp=reshape(T[5000,5250,5500,5750,6000],shape)
    z=reshape(T[4e5,3e5,2e5,1e5,0],shape); ne=reshape(T[5e16,7e16,1e17,1.5e17,2e17],shape); rho=fill(T(1e-7),shape)
    atmos=FFNOInversion.Atmosphere3D(grid,temp,zeros(T,shape),zeros(T,shape),zeros(T,shape),fill(T(1e3),shape);
        pgas=fill(T(100),shape),rho=rho,ne=ne,z=z)
    hp=fill(T(1e10),nz,nx,ny,6); hp[:,:,:,1].=T(1e16); hp[:,:,:,2].=T(2e14); hp[:,:,:,3].=T(1e10); hp[:,:,:,6].=T(1e15)
    muspel_atmos=Muspel.Atmosphere3D(nx,ny,nz,T[0],T[0],copy(z),temp,zeros(T,shape),
        zeros(T,shape),zeros(T,shape),ne,dropdims(sum(hp[:,:,:,1:5],dims=4),dims=4),
        Array(@view(hp[:,:,:,6])))
    @test muspel_atmos.z isa AbstractArray{T,3}
    atom_dir=get(ENV,"FFNO_ATOM_DIR",joinpath(@__DIR__,"..","..","inputs","atoms"))
    atom_path=joinpath(atom_dir,"atom.h6_tiago2.yaml")
    cfg=(a_min=1f-4,a_max=1f1,a_n=300,v_min=0f0,v_max=5f2,v_n=2500)
    # neutral H of the line's broadening given with the atmosphere, as Muspel's reference column has it
    hi=dropdims(sum(hp[:,:,:,1:5],dims=4),dims=4)
    atmos.h_neutral=hi; atmos.h_proton=hp[:,:,:,6]
    model=build_muspel_line_model(atmos,atom_path,5,2,3;voigt=cfg)
    wave=T.(model.line.λ).*T(1e-9)

    ext=Base.get_extension(FFNOInversion,:FFNOInversionMuspelExt)
    ma=Muspel.Atmosphere3D(1,1,nz,T[0],T[0],vec(z),temp,zeros(T,shape),zeros(T,shape),zeros(T,shape),ne,hi,Array(@view(hp[:,:,:,6])))
    col=ma[:,1,1]; buf=Muspel.RTBuffer(nz,length(wave),T)
    σ=Muspel.get_σ_itp(muspel_atmos,model.line.λ0,[joinpath(Muspel.AtomicData.get_atom_dir(),name) for name in ext._CONTINUUM_ATOMS])
    Muspel.calc_line_prep!(model.line,buf,col,σ)
    # the line has no continuum of its own: Muspel's (α at λ₀, source B(λ₀)) is a separate contributor, as a region's
    continuum=FFNOInversion.TabulatedOpacityModel(repeat(Float64.(buf.α_c),1,length(wave)),repeat(Float64.(buf.j_c),1,length(wave)))
    cube=SpectralCube(zeros(T,length(wave),1,1,1),wave,StokesSet(:I))
    synthesize!(cube,MixedIntensitySynthesizer([OpacityContributor(continuum),OpacityContributor(model,hp)],MuspelFormalSolver()),
        NonPRD(),atmos)
    # Muspel's linear table on a fine grid (0.02 Doppler widths, 1e-4 accurate): the reference for our Hermite table
    itp=Muspel.create_voigt_itp(LinRange(cfg.a_min,cfg.a_max,2000),LinRange(0f0,100f0,5001))
    Muspel.calc_line_1D!(model.line,buf,model.line.λ,col,vec(hp[:,:,:,3]),vec(hp[:,:,:,2]),itp)
    @test isapprox(cube.data[:,1,1,1],buf.intensity;rtol=5e-4,atol=2e-6)

    # Outside the table the Voigt function is exact (Faddeeva) instead of the linear extrapolation, which went
    # negative for damping a > a_max and gave negative line opacity in HSE-collapsed columns.
    exact(a,v)=real(Muspel.erfcx(complex(Float64(a),-Float64(v))))
    @test real(model.voigt(2f0,3f0))≈exact(2,3) rtol=1e-3
    for (a,v) in ((25f0,0f0),(25f0,40f0),(300f0,2f0),(1f0,800f0),(1f-6,0.5f0))
        @test real(model.voigt(a,v))≈exact(a,v) rtol=1e-12
        @test real(model.voigt(a,v))>0
    end
    @test real(itp(40f0,1f0))<0   # the extrapolation this replaces (exact: +0.0141)

    # Inside the table: the table's values at its nodes, and the interpolant's gradient its own (finite differences)
    f=model.voigt; rng=MersenneTwister(3)
    @test all(isapprox(f(f.a[i],f.v[j]),real(Muspel.erfcx(complex(Float64(f.a[i]),-Float64(f.v[j]))));rtol=1e-6)    # Float32 tables
        for i in (1,2,150,cfg.a_n-1,cfg.a_n) for j in (1,2,250,cfg.v_n-1))
    for _ in 1:200
        x=cfg.a_min+0.01+rand(rng)*(cfg.a_max-cfg.a_min-0.02); y=0.01+rand(rng)*(cfg.v_max-0.02)
        ga,gv=ext._voigt_table_gradient(f,x,y); h=1e-6
        @test ga≈(f(x+h,y)-f(x-h,y))/2h rtol=1e-3 atol=1e-9
        @test gv≈(f(x,y+h)-f(x,y-h))/2h rtol=1e-3 atol=1e-9
    end
end
