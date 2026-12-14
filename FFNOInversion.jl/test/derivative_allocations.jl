using Test
using FFNOInversion
using Libdl
import Muspel
import WittBifrostEOS
isdefined(Main,:SmoothMeshTestPopulations) || include("population_mesh_fixtures.jl")

# Allocations per cell that the production derivative products must not bring back. Both regressions were the compiler
# no longer inlining small helpers in the production compilation (views of the workspace, the production line models),
# so that every call in an inner loop boxed its arguments and results; both are measured on that compilation. Bytes per
# cell come from the difference between two column counts, after warm-up calls, so the fixed costs (threaded task setup,
# array wrappers) cancel.

# The line tangent in the synthesis JVP, built as build_synthesis_setup builds the production synthesis: the EOS
# continuum, Hα and Ca II 8542 with neutral hydrogen from the Wittmann EOS and the FFNO population limit, through the
# region setups (views of the output and of the column workspaces). Without the inlined opacity closure and Voigt
# differential every wavelength boxed its argument, result, the closure and the line model: 1227 bytes per cell and
# wavelength here, as in the en024048 inversion (9.9 GiB per residual JVP on a 21 x 21 crop); 26 bytes with them.
@testset "Synthesis JVP and VJP: no allocation per wavelength in the line terms" begin
    F=FFNOInversion
    atoms=get(ENV,"FFNO_ATOM_DIR",joinpath(@__DIR__,"..","..","inputs","atoms"))
    mktempdir() do dir
        lib=joinpath(dir,"libwitt_jvp_allocations.$(Libdl.dlext)")
        run(`$(Base.julia_cmd()) --project=$(joinpath(@__DIR__,"..")) $(joinpath(@__DIR__,"..","scripts","build_wittmann_backend.jl")) $lib`)
        eos=WittmannEOS(lib,joinpath(@__DIR__,"..","..","scripts","pf_Kurucz.input"))
        nz=8; nl=101
        function product_bytes(nx,ny,product)
            zs=collect(range(2e6,0.0;length=nz))
            grid=Grid3D(VerticalAxis(:z_m,zs),collect(0:nx-1).*4e4,collect(0:ny-1).*4e4,ViewGeometry())
            T=[8000.0*(5000.0/8000.0)^((k-1)/(nz-1))*(1+0.01x+0.02y) for k in 1:nz,x in 1:nx,y in 1:ny]
            a=Atmosphere3D(grid,T,zeros(nz,nx,ny),zeros(nz,nx,ny),fill(500.0,nz,nx,ny),fill(1e3,nz,nx,ny);
                z=repeat(reshape(zs,nz,1,1),1,nx,ny))
            a.rho=[exp10(-9+4(k-1)/(nz-1)) for k in 1:nz,x in 1:nx,y in 1:ny]; a.pgas=a.rho.*3e4
            a.ne=[exp10(16+4(k-1)/(nz-1)) for k in 1:nz,x in 1:nx,y in 1:ny]
            nh=a.rho./F._GIVEN_MASS_PER_H_KG
            pH=[nh[k,x,y]*f for k in 1:nz,x in 1:nx,y in 1:ny,f in (0.7,1e-6,1e-7,1e-8,1e-9,0.3)]
            pC=[nh[k,x,y]*2e-6*f for k in 1:nz,x in 1:nx,y in 1:ny,f in (1e-3,0.5,0.3,1e-3,1e-3,0.2)]
            state=F.WittmannKuruczState(eos)
            line(atom,index,lower,upper)=build_muspel_line_model(a,pH,joinpath(atoms,atom),index,lower,upper;
                include_continuum=false,neutral_hydrogen=state,population_limit=1.09)
            region(w,model,populations)=F.RegionSynthesisSetup(w,w,MixedIntensitySynthesizer(OpacityContributor[
                OpacityContributor(build_muspel_continuum_model(w[(nl+1)÷2]*1e9;eos=state)),OpacityContributor(model,populations)]))
            wh=collect(range(656.1e-9,656.6e-9;length=nl)); wc=collect(range(854.0e-9,854.4e-9;length=nl))
            setups=[region(wh,line("atom.h6_tiago2.yaml",5,2,3),pH),region(wc,line("atom.ca2.yaml",5,3,5),pC)]
            d=F.AtmosphereCotangent(a); d.temperature.=1.0; d.ne.=1e15; d.vz.=10.0
            p=Dict(:H=>pH,:CA=>pC); pd=Dict(:H=>fill(1e3,size(pH)),:CA=>fill(1e-3,size(pC)))
            w=vcat(wh,wc); out=zeros(length(w),1,nx,ny)
            cube=synthesize!(SpectralCube(zeros(length(w),1,nx,ny),w,StokesSet(:I)),setups,NonPRD(),a,p)
            seed=reshape(sin.(1:length(out)),size(out)); bar=F.AtmosphereCotangent(a)
            call=product===:jvp ? ()->F.synthesis_jvp!(out,setups,a,p,d,pd,w) :
                ()->F.synthesis_vjp!(bar,setups,NonPRD(),a,p,cube,seed)
            call(); call()
            minimum(@allocated(call()) for _ in 1:3)
        end
        per_cell(product)=(product_bytes(8,8,product)-product_bytes(4,4,product))/(48*nz)
        @test per_cell(:jvp)/(2nl)<200 # bytes per cell and wavelength: 26 (1227 when the closure is not inlined)
        @test per_cell(:vjp)/(2nl)<200
    end
end

# The population mesh features: production fills each column of the feature array through a view, first compiled in
# a forward run's threaded _mesh_features, and without the inlined _mesh_locate and _spline_value every mesh point
# boxed their arguments and results: 219 kB per column of the en024048 inversion's 452-point mesh instead of 35 kB;
# here 578 bytes per mesh point instead of 122. A direct first call compiles them inlined either way, so the forward
# run comes first, as in production.
@testset "Population mesh: no allocation per mesh point" begin
    F=FFNOInversion
    eos=WittBifrostEOS.load_table(MESH_EOS_TABLE)
    inner=SmoothMeshTestPopulations([0.8 0.1 -0.2 0.3 1.1 0.9; -0.5 0.2 0.1 -0.4 0.7 1.3],[0.4,-0.6])
    atmos=mesh_test_atmosphere(lt=collect(range(-6.0,1.4,length=96))); nz,nx,ny=size(atmos.temperature)
    model=MeshPopulationModel(inner,PopulationMeshConfig(bottom_m=-1e6,top_m=3e6,spacing_m=2e4,uniform_top_m=2e6,
        stretch=1.05,max_spacing_m=1e5,interpolation=:cubic),eos,274.0)
    predict_populations!(zeros(nz,nx,ny,2),model,atmos)
    nm=length(model.mesh); @test nm>100
    f=zeros(6,nm,2,2); column=@view f[:,:,1,1]
    F._mesh_column!(column,model,atmos,1,1)
    bytes=minimum(@allocated(F._mesh_column!(column,model,atmos,1,1)) for _ in 1:3)
    @test bytes/nm<300                 # bytes per mesh point
end
