using Test
using FFNOInversion
using LinearAlgebra
using HDF5
import HSEMHS
import WittBifrostEOS
import Muspel

# Views: geometry, the line-of-sight Doppler shift and the slanted path length of a ray atmosphere, the configuration of
# the views (the normal view always, [[views]] inclined), and that the normal view is the vertical code path.

include(joinpath(@__DIR__,"test_equilibrium.jl"))
isdefined(Main,:SmoothMeshTestPopulations) || include(joinpath(@__DIR__,"population_mesh.jl"))
isdefined(Main,:Phase6TwoLevelPopulation) || include(joinpath(@__DIR__,"phase6_production_gradient.jl"))

"""Exact JVP of the smooth test model (used by z_mesh.jl): ṗ_l = p_l Σ_c A[l,c] scale_c ḟ_c (feature units: T, v, log10 nₑ, log10 ρ)."""
function FFNOInversion.population_jvp!(out,m::SmoothMeshTestPopulations,a::Atmosphere3D,feature_dot)
    p=zeros(size(out)); FFNOInversion.predict_populations!(p,m,a)
    for I in CartesianIndices(a.temperature), l in axes(p,4)
        k,x,y=Tuple(I)
        out[k,x,y,l]=p[k,x,y,l]*sum(m.A[l,c]*_MESH_TEST_SCALE[c]*feature_dot[c,k,x,y] for c in 1:6)
    end
    out
end

with_view(a::Atmosphere3D,view)=Atmosphere3D(Grid3D(a.grid.vertical,a.grid.x,a.grid.y,view),a.temperature,a.vx,a.vy,a.vz,
    a.vturb;magnetic_field=a.magnetic_field,pgas=a.pgas,rho=a.rho,ne=a.ne,z=a.z,logtau500=a.logtau500,chi500=a.chi500)

@testset "viewing angle: geometry" begin
    v=ViewGeometry(mu=0.8,azimuth_deg=30.0,geometry=:inclined)
    n=view_direction(v); t=slant(v)
    @test isapprox(norm(collect(n)),1;rtol=1e-15) && n[3]==0.8
    @test isapprox(collect(t),[0.75*cosd(30),0.75*sind(30)];rtol=1e-14)
    @test slant(ViewGeometry(mu=0.8,azimuth_deg=30.0,geometry=:plane_parallel))==(0.0,0.0)
    @test is_vertical(ViewGeometry(mu=1.0,geometry=:inclined)) && slant(ViewGeometry(mu=1.0,geometry=:inclined))==(0.0,0.0)
    @test_throws ArgumentError ViewGeometry(mu=0.0)
    @test_throws ArgumentError ViewGeometry(mu=1.2)
    @test_throws ArgumentError ViewGeometry(mu=0.5,geometry=:slanted)
    g=Grid3D([-1.0,0.0],[0.0,1.0],[0.0])
    @test g.view==ViewGeometry() && is_vertical(g.view)
    attrs=view_attributes(v,"rays")
    @test attrs["view_mu"]==0.8 && attrs["view_geometry"]=="inclined" && attrs["view_z_ref_m"]==0.0
    @test HSEMHS.slant(HSEMHS.ViewOptions(mu=0.8,azimuth_deg=30.0,geometry=:inclined))==t   # HSEMHS's convention
end

@testset "viewing angle: line-of-sight Doppler shift" begin
    grid=Grid3D([-2.0,-1.0],[0.0,1e4],[0.0])
    shape=(2,2,1); w=collect(range(656.20e-9,656.36e-9,length=41))
    line=FFNOTransition(:H,656.28e-9,1,2,0.64,1.6735575e-27,1e8)
    populations=cat(fill(1e12,shape...),fill(1e11,shape...);dims=4)
    opacity(a)=(c=zeros(2,length(w)); e=zeros(2,length(w)); add_opacity_emissivity!(c,e,line,w,a,1,1,populations); c)
    base=Atmosphere3D(grid,fill(6000.0,shape),zeros(shape),zeros(shape),zeros(shape),fill(1e3,shape))
    # vertical: exactly vz
    a=deepcopy(base); a.vz.=3e3
    @test los_velocity(a,1,1,1)===a.vz[1,1,1]
    for φ in (0.0,90.0,180.0,270.0,45.0), component in (:vx,:vy,:vz)
        view=ViewGeometry(mu=0.8,azimuth_deg=φ,geometry=:inclined)
        a=with_view(deepcopy(base),view); getfield(a,component).=4e3
        n=view_direction(view); expected=4e3*n[component===:vx ? 1 : component===:vy ? 2 : 3]
        @test isapprox(los_velocity(a,1,1,1),expected;atol=1e-9)
        # the opacity equals that of a vertical atmosphere moving at n·v
        b=deepcopy(base); b.vz.=expected
        @test isapprox(opacity(a),opacity(b);rtol=1e-12)
    end
    # the adjoint distributes v̄_los over vx, vy, vz along n
    view=ViewGeometry(mu=0.6,azimuth_deg=120.0,geometry=:plane_parallel)
    a=with_view(deepcopy(base),view); bar=AtmosphereCotangent(a)
    FFNOInversion.add_los_cotangent!(bar,a,1,1,1,2.0)
    @test isapprox([bar.vx[1,1,1],bar.vy[1,1,1],bar.vz[1,1,1]],2.0 .* collect(view_direction(view));rtol=1e-15)
end

@testset "viewing angle: slanted path of a ray atmosphere (height mesh)" begin
    # exact formal solution for a source linear in τ along the ray: τ = χ (z_top − z)/μ
    nz=30; z=collect(range(2e5,0.0,length=nz)); χ0=3e-5; S0=2.0; S1=0.7
    for mu in (1.0,0.8,0.45), geometry in (:plane_parallel,:inclined)
        view=ViewGeometry(mu=mu,azimuth_deg=20.0,geometry=geometry)
        grid=Grid3D(VerticalAxis(:z_m,z),[0.0,1e4],[0.0,1e4],view)
        shape=(nz,2,2); a=Atmosphere3D(grid,fill(6000.0,shape),zeros(shape),zeros(shape),zeros(shape),zeros(shape);
            z=repeat(reshape(z,nz,1,1),1,2,2))
        τ=χ0 .* (z[1] .- z) ./ mu; S=S0 .+ S1 .* τ
        model=MixedIntensitySynthesizer([OpacityContributor(TabulatedOpacityModel(fill(χ0,nz,1),reshape(χ0 .* S,nz,1)))])
        cube=SpectralCube(zeros(1,1,2,2),[500e-9],StokesSet(:I))
        synthesize!(cube,model,NonPRD(),a)
        τb=τ[end]
        exact=S0*(1-exp(-τb))+S1*(1-exp(-τb)*(1+τb))+S[end]*exp(-τb)
        @test isapprox(cube.data[1,1,1,1],exact;rtol=1e-10)
    end
end

@testset "viewing angle: configuration" begin
    v=FFNOInversion._view(Dict{String,Any}("mu"=>0.6,"azimuth_deg"=>90.0,"geometry"=>"Inclined"))
    @test v==ViewGeometry(mu=0.6,azimuth_deg=90.0,geometry=:inclined)
    @test FFNOInversion._view(Dict{String,Any}())==ViewGeometry()
    @test_throws ArgumentError FFNOInversion._view(Dict{String,Any}("mu"=>0.6,"tilt"=>3))
    @test_throws ArgumentError FFNOInversion._view(Dict{String,Any}("mu"=>1.5))
    # vlos and Cartesian velocities are one velocity described twice
    @test_throws ArgumentError FFNOInversion._check_velocity_controls([:temperature,:vlos,:vz])
    @test FFNOInversion._check_velocity_controls([:temperature,:vlos])===nothing
    # the views of a run: the normal view always, [[views]] inclined; [view] and [outputs.camera] are gone
    config(extra...;forward=true)=FFNOInversion._multi_camera_config!(merge(Dict{String,Any}("regions"=>[Dict{String,Any}()]),
        Dict{String,Any}(extra...)),"/tmp";forward_only=forward)
    @test config()===nothing
    @test_throws ArgumentError config("view"=>Dict("mu"=>0.8))
    @test_throws ArgumentError config("outputs"=>Dict("camera"=>Dict("pixel_m"=>4e4)))
    views=["views"=>[Dict{String,Any}("name"=>"limb","mu"=>0.5,"azimuth_deg"=>30.0)]]
    mc=config(views...)
    @test mc.view_names==["normal","limb"] && mc.views[1]==ViewGeometry() && mc.views[2]==ViewGeometry(mu=0.5,azimuth_deg=30.0,geometry=:inclined)
    @test FFNOInversion.has_inclined_views(mc) && !FFNOInversion.has_datasets(mc)
    @test !mc.normal_output                                   # a forward run on the inclined view alone
    @test config(views...,"outputs"=>Dict("normal_view"=>true)).normal_output
    @test config(views...;forward=false).normal_output        # an inversion of the observation file fits the normal view
    @test_throws ArgumentError config(views...,"outputs"=>Dict("normal_view"=>false);forward=false)
    @test_throws ArgumentError config("views"=>[Dict{String,Any}("name"=>"top","mu"=>1.0)])
    @test_throws ArgumentError config("views"=>[Dict{String,Any}("name"=>"normal","mu"=>0.5)])
    @test_throws ArgumentError config("views"=>[Dict{String,Any}("name"=>"a","mu"=>0.5),Dict{String,Any}("name"=>"a","mu"=>0.6)])
end

@testset "viewing angle: μ = 1 is the vertical code path" begin
    spectra=map((nothing,ViewGeometry(mu=1.0,azimuth_deg=40.0,geometry=:inclined),
                 ViewGeometry(mu=1.0,azimuth_deg=40.0,geometry=:plane_parallel))) do view
        fixture=view===nothing ? phase6_mixed_fixture([5200.0,6400.0],[-600.0,900.0]) : begin
            f=phase6_mixed_fixture([5200.0,6400.0],[-600.0,900.0])
            a=f.distributed.local_atmosphere
            d=distribute_atmosphere(Float64,with_view(a,view),f.context)
            ws=HybridForwardWorkspace(Float64,d,f.workspace.intrinsic.wavelength_m,StokesSet(:I),Dict(:H=>2,:CA=>2))
            # rebuild the synthesizer on this workspace's arrays
            c=f.model.synthesizer.contributors
            synth=MixedIntensitySynthesizer([c[1],OpacityContributor(c[2].model,ws.populations[:H]),
                OpacityContributor(c[3].model,ws.populations[:CA]),c[4]])
            m=HybridForwardModel(f.model.populations,NonPRD(),synth,f.model.observation,TestHydrostaticEquilibrium(),
                CapabilityManifest())
            (model=m,workspace=ws,distributed=d,context=f.context)
        end
        forward!(fixture.workspace,fixture.model,fixture.distributed,fixture.context).spectrum.data
    end
    @test spectra[1]==spectra[2]==spectra[3]
end

@testset "Doppler sign: positive v (toward the observer, up at μ = 1) is a blue shift in every line model" begin
    nz=2; grid=Grid3D([-2.0,-1.0],[0.0],[0.0]); shape=(nz,1,1)
    atmos(v)=Atmosphere3D(grid,reshape([5800.0,6200.0],shape),zeros(shape),zeros(shape),fill(v,shape),fill(1e3,shape);
        rho=fill(1e-4,shape),ne=reshape([1e19,2e19],shape),pgas=fill(1e4,shape),z=reshape([1e5,0.0],shape))
    centre(model,λ0,pops,a=atmos(5e3))=begin
        w=collect(range(λ0-0.1e-9,λ0+0.1e-9,length=2001))
        χ=zeros(nz,length(w)); η=zeros(nz,length(w))
        add_opacity_emissivity!(χ,η,model,w,a,1,1,pops)
        w[argmax(χ[1,:])]
    end
    pops=cat(fill(1e12,shape...),fill(1e11,shape...);dims=4)
    line=FFNOTransition(:H,656.28e-9,1,2,0.64,1.6735575e-27,1e8)
    @test isapprox(centre(line,656.28e-9,pops),656.28e-9*(1-5e3/299792458.0);atol=2e-13)
    kurucz=KuruczLTEModel([KuruczLine(630.25e-9,"FeI",-1.0,3.6*1.602176634e-19,5.6*1.602176634e-19,1e8)])
    @test isapprox(centre(kurucz,630.25e-9,nothing),630.25e-9*(1-5e3/299792458.0);atol=2e-13)
    atom=joinpath(get(ENV,"FFNO_ATOM_DIR",joinpath(@__DIR__,"..","..","inputs","atoms")),"atom.h6_tiago2.yaml")
    if isfile(atom) && isdefined(Main,:Muspel)
        hp=fill(1e10,nz,1,1,6); hp[:,:,:,1].=1e16; hp[:,:,:,2].=2e14; hp[:,:,:,6].=1e15
        # neutral H of the broadening given with the atmosphere
        given(v)=(a=atmos(v); a.h_neutral=dropdims(sum(hp[:,:,:,1:5];dims=4);dims=4); a.h_proton=hp[:,:,:,6]; a)
        m=build_muspel_line_model(given(0.0),atom,5,2,3;voigt=(a_min=1f-4,a_max=1f1,a_n=300,v_min=0f0,v_max=5f2,v_n=500))
        λ0=Float64(m.line.λ0)*1e-9
        @test isapprox(centre(m,λ0,hp,given(5e3)),λ0*(1-5e3/299792458.0);atol=2e-13)
    end
end
