using Test, FFNOInversion, LinearAlgebra, Random, Libdl, TOML
import Muspel

# Stokes phase 6: full Stokes in configured runs. `[physics] formal_solver` and the observation's Stokes set; the region
# setups with Zeeman lines; camera datasets with Q/U turned by roll and flip; spherical views with Stokes rays, the
# field in the units' mesh columns and in the mesh tangent and pullback.
const _P6=FFNOInversion

@testset "Stokes configuration" begin
    base=TOML.parsefile(joinpath(@__DIR__,"configs","example_intensity_nonprd.toml"))
    function load(stokes;solver=nothing)
        doc=deepcopy(base); doc["observation"]["stokes"]=stokes
        solver===nothing || (doc["physics"]["formal_solver"]=solver)
        path=joinpath(@__DIR__,"configs","_stokes_plumbing_$(getpid()).toml")
        try
            open(io->TOML.print(io,doc),path,"w"); FFNOInversion.load_expanded_config(path)
        finally
            rm(path;force=true)
        end
    end
    # Stokes I alone: the scalar solver unless asked; Q, U or V: a Stokes solver
    @test load(["I"]).formal_solver isa ScalarFormalSolver
    @test load(["I"];solver="delo-linear").formal_solver isa DELOLinearSolver
    full=load(["I","Q","U","V"]); @test full.formal_solver isa DELOLinearSolver && full.stokes.components==(:I,:Q,:U,:V)
    @test load(["I","V"]).formal_solver isa DELOLinearSolver
    @test_throws ArgumentError load(["I","Q","U","V"];solver="scalar")
    @test_throws ArgumentError load(["I"];solver="bezier")
    @test_throws ArgumentError load(["V","I"])
    @test occursin("formal_solver=delo-linear",dry_run_summary(full))
    @test occursin("formal_solver=scalar",dry_run_summary(load(["I"])))
    @test _P6._synthesis_capabilities(full)==["stokes=I,Q,U,V","formal_solver=delo-linear"]
    @test _P6._synthesis_capabilities(load(["I"]))==["intensity"]
    bezier=load(["I","Q","U","V"];solver="delo-bezier")
    @test bezier.formal_solver isa DELOBezierSolver && load(["I"];solver="DELO-Bezier").formal_solver isa DELOBezierSolver
    @test occursin("formal_solver=delo-bezier",dry_run_summary(bezier))
    @test _P6._synthesis_capabilities(bezier)==["stokes=I,Q,U,V","formal_solver=delo-bezier"]
end

@testset "Region setups with a Stokes solver" begin
    mktempdir() do dir
        lib=joinpath(dir,"libwitt_stokes.$(Libdl.dlext)")
        run(`$(Base.julia_cmd()) --project=$(joinpath(@__DIR__,"..")) $(joinpath(@__DIR__,"..","scripts","build_wittmann_backend.jl")) $lib`)
        eos=WittmannEOS(lib,joinpath(@__DIR__,"..","..","scripts","pf_Kurucz.input"))
        nz,nx,ny=5,2,1; shape=(nz,nx,ny); z=[8e5,5e5,2e5,5e4,0.0]; f(v)=repeat(reshape(Float64.(v),nz,1,1),1,nx,ny)
        atmosphere(B)=Atmosphere3D(Grid3D(VerticalAxis(:z_m,z),[0.0,1e5],[0.0]),f([5000,4600,4700,5400,6400]),zeros(shape),
            zeros(shape),zeros(shape),fill(1e3,shape);pgas=f([20,200,3e3,8e3,1.1e4]),rho=f([7e-7,7e-6,8e-5,2e-4,2.6e-4]),
            ne=f([1e17,3e17,2e18,1e19,1e20]),z=f(z),magnetic_field=B)
        H=fill(1.0,nz,nx,ny,6); H[:,:,:,1].=1e22; H[:,:,:,2].=1e15; H[:,:,:,3].=1e11; H[:,:,:,6].=1e20; pops=Dict(:H=>H)
        atom=joinpath(get(ENV,"FFNO_ATOM_DIR",joinpath(@__DIR__,"..","..","inputs","atoms")),"atom.h6_tiago2.yaml")
        kurucz=SpectralSourceConfig(:kurucz_lte,joinpath(@__DIR__,"..","..","inputs","kurucz_6302.list"))
        regions=[SpectralRegionConfig(656.20e-9,0.01e-9,21,1.0,:none,nothing,[SpectralSourceConfig(:ffno,nothing)]),
                 SpectralRegionConfig(630.22e-9,0.002e-9,31,1.0,:none,nothing,[kurucz])]
        scalar=build_synthesis_setup((regions=regions,),atmosphere(nothing),pops,eos;atom_files=Dict(:H=>atom))
        halpha=only(l for l in _P6.ffno_atom_lines(Dict(:H=>atom)) if 656e-9<l.atom_vacuum_nm*1e-9<657e-9)
        build()=build_synthesis_setup((regions=regions,formal_solver=DELOLinearSolver()),atmosphere(nothing),pops,eos;
            atom_files=Dict(:H=>atom))
        # the lines with their Zeeman patterns (an FFNO line without Landé factors is unpolarized, with a warning)
        stokes=_P6.splits(halpha) ? build() : (@test_logs (:warn,r"without Landé") match_mode=:any build())
        @test all(s.synthesizer.solver isa DELOLinearSolver for s in stokes)
        @test any(c.model isa ZeemanLine{<:MuspelLineOpacityModel} for c in stokes[1].synthesizer.contributors)
        @test any(c.model isa ZeemanLine{<:KuruczLTEModel} for c in stokes[2].synthesizer.contributors)
        @test all(s.synthesizer.solver isa ScalarFormalSolver for s in scalar)
        wave=vcat((s.wavelength_air_m for s in scalar)...); nλ=length(wave)
        synth(setup,a,s)=synthesize!(SpectralCube(zeros(nλ,length(s),nx,ny),wave,StokesSet(s)),setup,NonPRD(),a,pops,
            ThreadedSynthesisCache(Float64,nz,nλ)).data
        # without a field: the scalar Stokes I bit for bit, nothing polarized
        I0=synth(scalar,atmosphere(nothing),(:I,)); S0=synth(stokes,atmosphere(nothing),(:I,:Q,:U,:V))
        @test S0[:,1:1,:,:]==I0 && all(iszero,S0[:,2:4,:,:])
        # a field: Fe I 6302.5 (g_eff 2.5) polarized in V and in Q, U
        B=MagneticField3D(fill(0.05,shape),fill(0.02,shape),fill(0.1,shape))
        S=synth(stokes,atmosphere(B),(:I,:Q,:U,:V)); fe=regions[1].count+1:nλ
        @test maximum(abs,S[fe,4,:,:])>1e-3maximum(S[fe,1,:,:]) && maximum(abs,S[fe,2,:,:])>1e-5maximum(S[fe,1,:,:])
        # the same setups give each subset of components (here I and V) as their columns of the full set
        @test synth(stokes,atmosphere(B),(:I,:V))==S[:,[1,4],:,:]
    end
end

@testset "Camera datasets: every Stokes parameter, Q and U to the camera's axes" begin
    rng=MersenneTwister(6); MC=FFNOInversion
    kernel=[1. 2 3;4 5 6;7 8 9]; kernel./=sum(kernel); R=rand(rng,2,4)
    for (roll,flip) in ((0.0,:none),(30.0,:none),(-55.0,:x))
        camera=CameraMap(collect(0.:4.),collect(0.:6.),1.,1.,ViewGeometry(.7,30.,:inclined),
            CameraGeometry(pixel_m=.5,nx=6,ny=8,roll_deg=roll,flip=flip))
        full=StokesSet((:I,:Q,:U,:V))
        d=CameraDataset("a",1,[1,2,3,4],R,camera,kernel,2,[1.,2.],ones(4);stokes=full)
        a=randn(rng,4,4,5,7)
        out=copy(MC._dataset_forward!(d,a)); @test size(out)==MC._dataset_shape(d)==(2,4,size(out,3),size(out,4))
        # each parameter through the Stokes I operator, then (Q, U) turned by 2 roll and U negated by a flip
        single=CameraDataset("a",1,[1,2,3,4],R,camera,kernel,2,[1.,2.],ones(4))
        expected=cat((copy(MC._dataset_forward!(single,a[:,s:s,:,:])) for s in 1:4)...;dims=2)
        camera_stokes!(expected,full,camera.geometry)
        @test out≈expected rtol=1e-13
        roll==0 && flip===:none && @test out==expected
        # the transpose, through the packed operator
        op=CameraObservation([d],size(a)); packed=MC._camera_forward(op,a); seed=randn(rng,size(packed))
        @test dot(packed,seed)≈dot(a,MC._camera_transpose(op,seed)) rtol=1e-12
        @test size(packed,2)==4
    end
end

# A Zeeman test line with its polarized terms' tangent and pullback in dual numbers: Gaussian absorption profile
# (Faraday part u e^{-u²}), opacity `strength` ρ, source function 1.2 T, Doppler shifted by the line-of-sight velocity.
struct _ZeemanViewLine <: _P6.AbstractLineOpacityModel
    center_m::Float64; width_m::Float64; strength::Float64
end
const _VIEW_PATTERN=ZeemanPattern(1.0,2.5,0.0,0.0)
_gauss(a,u)=(exp(-u^2),u*exp(-u^2))
function _P6.add_opacity_emissivity!(χ,η,m::_ZeemanViewLine,wavelength,a,x,y,populations=nothing)
    for k in axes(χ,1), l in axes(χ,2)
        u=(wavelength[l]*(1+_P6.los_velocity(a,k,x,y)/299792458.0)-m.center_m)/m.width_m
        c=m.strength*a.rho[k,x,y]*exp(-u^2); χ[k,l]+=c; η[k,l]+=c*1.2a.temperature[k,x,y]
    end
end
"""The terms at level k and wavelength λ from (ρ, T, v_los, b1, b2, b3), generic over Real."""
function _view_terms(m,λ,rho,T,v,b1,b2,b3)
    g=ray_field(b1,b2,b3); absorb=m.strength*rho
    p=zeeman_profiles(_gauss,_VIEW_PATTERN,0.0,(λ*(1+v/299792458.0)-m.center_m)/m.width_m,
        LARMOR_COEFFICIENT*m.center_m^2/m.width_m*g.B,g)
    absorb,absorb*1.2T,p
end
_view_values(a,k,x,y,b)=(a.rho[k,x,y],a.temperature[k,x,y],_P6.los_velocity(a,k,x,y),b[1],b[2],b[3])
function _P6.add_polarized_opacity!(P,zl::ZeemanLine{_ZeemanViewLine},wavelength,a,x,y,populations,field;work=nothing)
    for k in axes(P,2)
        g=field[k]
        for l in eachindex(wavelength)
            u=(wavelength[l]*(1+_P6.los_velocity(a,k,x,y)/299792458.0)-zl.model.center_m)/zl.model.width_m
            absorb=zl.model.strength*a.rho[k,x,y]
            _P6._add_polarized_terms!(P,k,l,absorb,absorb*1.2a.temperature[k,x,y],
                zeeman_profiles(_gauss,_VIEW_PATTERN,0.0,u,LARMOR_COEFFICIENT*zl.model.center_m^2/zl.model.width_m*g.B,g))
        end
    end
end
function _P6.add_polarized_opacity_jvp!(Pd,zl::ZeemanLine{_ZeemanViewLine},wavelength,a,p,d,pd,x,y,lookup,b,bd;work=nothing)
    n=_P6.view_direction(a.grid.view); D=_P6.Differential{1}
    for k in axes(Pd,2)
        vd=n[1]*d.vx[k,x,y]+n[2]*d.vy[k,x,y]+n[3]*d.vz[k,x,y]
        dots=(d.rho[k,x,y],d.temperature[k,x,y],vd,bd[1,k],bd[2,k],bd[3,k]); vals=_view_values(a,k,x,y,b[:,k])
        args=ntuple(i->D(Float64(vals[i]),(Float64(dots[i]),)),6)
        for l in eachindex(wavelength)
            absorb,emit,ph=_view_terms(zl.model,wavelength[l],args...)
            terms=(absorb .* ph[1:7]...,emit .* ph[1:4]...)
            for j in 1:11; Pd[j,k,l]+=terms[j].partials[1]; end
        end
    end
end
function _P6.add_polarized_opacity_vjp!(bar,pbar,lookup,Pbar,zl::ZeemanLine{_ZeemanViewLine},wavelength,a,x,y,populations,b,bbar;
        work=nothing)
    for k in axes(Pbar,2)
        vals=_view_values(a,k,x,y,b[:,k]); args=ntuple(i->_P6._seed(vals[i],Val(6),i),Val(6))
        total=zero(args[1])
        for l in eachindex(wavelength)
            absorb,emit,ph=_view_terms(zl.model,wavelength[l],args...)
            terms=(absorb .* ph[1:7]...,emit .* ph[1:4]...)
            for j in 1:11; total+=Pbar[j,k,l]*terms[j]; end
        end
        g=total.partials
        bar.rho[k,x,y]+=g[1]; bar.temperature[k,x,y]+=g[2]; _P6.add_los_cotangent!(bar,a,k,x,y,g[3])
        bbar[1,k]+=g[4]; bbar[2,k]+=g[5]; bbar[3,k]+=g[6]
    end
end

isdefined(Main,:_test_view) || include("spherical_view_fixtures.jl")

@testset "Camera Stokes: one of Q, U alone when the roll or flip does not mix them" begin
    F=FFNOInversion
    data()=reshape(collect(1.0:2*2*3),2,2,3,1)
    for (roll,flip,stokes,factor) in ((90.0,:none,(:I,:Q),-1.0),(90.0,:none,(:I,:U),-1.0),(0.0,:x,(:I,:U),-1.0),
            (0.0,:x,(:I,:Q),1.0),(180.0,:none,(:I,:Q),1.0))
        d=data(); F._turn_stokes!(d,StokesSet(stokes),F.camera_stokes_matrix(CameraGeometry(pixel_m=1.0,roll_deg=roll,flip=flip)))
        @test d[:,1,:,:]==data()[:,1,:,:] && d[:,2,:,:]≈factor.*data()[:,2,:,:]
    end
    @test_throws ArgumentError F._turn_stokes!(data(),StokesSet((:I,:Q)),F.camera_stokes_matrix(CameraGeometry(pixel_m=1.0,roll_deg=30.0)))
end

@testset "Spherical views: Stokes rays through the engine" begin
    rng=MersenneTwister(9)
    box=SG.SphericalBox(deg2rad(40),0.0;dx_m=4e5,dy_m=4e5,nx=16,ny=16)
    z=collect(range(-5e5,2.5e6;length=25)); f=_view_fields(box,z)
    g(fn)=[fn(i,j,k) for k in eachindex(z), i in 1:box.nx, j in 1:box.ny]
    Bm=(g((i,j,k)->0.05+0.01sin(i/3)),g((i,j,k)->-0.03+0.01cos(j/2)),g((i,j,k)->0.08+0.002k))
    mesh(B)=SG.SphericalMeshAtmosphere(z,f.T,f.vx,f.vy,f.vz,f.vturb,f.pgas,f.rho,f.ne;populations=f.populations,magnetic=B)
    m=mesh(Bm); det=_detector_at(box,8,8)
    v=SG.SphericalView(_VIEW_OBSERVER,box,z,[det];periodic=[true])
    line=_ZeemanViewLine(656.28e-9,3e-12,3e3)
    model=MixedIntensitySynthesizer([OpacityContributor(_GrayViewOpacity(1/(1e-4*1.5e5))),
        OpacityContributor(ZeemanLine(line,_VIEW_PATTERN))],DELOLinearSolver())
    λ=collect(range(656.26e-9,656.30e-9;length=9)); R=SG.spectral_response(λ,[656.27e-9,656.28e-9,656.29e-9])
    for components in ([1,2,3,4],[1,4])
        ds=SG.SphericalRayDataset(model,λ,R,fill(1e-3,length(λ)),components); S=length(components)
        @test SG.measured_length(ds)==3S
        e=SG.SphericalViewEngine(v,[ds],SG.serial_context();levels=2,hydrogen=false,derivatives=true,size_cells=4,magnetic=true)
        arrays()=[zeros(SG.measured_length(ds),prod(SG.fine_shape(det)))]
        out=SG.spherical_forward!(arrays(),e,m,f.populations)
        # each ray's measured spectra: response × scaled (I, Q, U, V) of the plain Stokes ray, the components in turn
        rw=SG.RayColumnWorkspace(); St=zeros(length(λ),4); valid=e.table.valid
        same=all(1:SG.ray_count(v)) do r
            valid[r] || return all(iszero,out[1][:,r])
            incident=SG.ray_trace!(rw,box,SG.solar_ray(v,r),z;max_step_m=v.max_step_m)
            SG.ray_forward!(St,rw,model,m,λ,incident)
            isapprox(out[1][:,r],vcat((R*(ds.scale.*St[:,c]) for c in components)...);rtol=1e-14)
        end
        @test same
        @test maximum(abs,out[1][end-2:end,:])>0                       # V
        # tangent against differences of the forward, the field's included; the pullback its transpose
        t=_random_dual(m,rng); foreach(b->b.=0.02 .* randn(rng,size(b)...),t.magnetic)
        jvp=SG.spherical_jvp!(arrays(),e,m,t,f.populations)
        # the field's tangent alone against differences (the other fields' are checked by spherical_views.jl)
        moved(ε)=SG.spherical_forward!(arrays(),e,mesh(map((b,d)->b.+ε.*d,Bm,t.magnetic)),f.populations)
        fd(ε)=(moved(ε)[1]-moved(-ε)[1])/2ε
        tB=SG.SphericalMeshDual(m); foreach((x,y)->x.=y,tB.magnetic,t.magnetic)
        jB=SG.spherical_jvp!(arrays(),e,m,tB,f.populations)
        println("spherical Stokes rays $components: field tangent against differences ",
            [norm(jB[1]-fd(ε))/norm(fd(ε)) for ε in (1e-3,1e-4,1e-5,1e-6)])
        @test norm(jB[1]-fd(1e-4))<=1e-6norm(fd(1e-4))
        seed=[randn(rng,size(x)).*reshape(valid,1,:) for x in jvp]
        bar=SG.SphericalMeshDual(m); SG.spherical_vjp!(bar,e,m,seed,f.populations)
        lhs=sum(sum(a.*b) for (a,b) in zip(seed,jvp)); scale=sum(sum(abs.(a.*b)) for (a,b) in zip(seed,jvp))
        println("spherical Stokes rays $components: dot test ",lhs," ",_dot(bar,t)+sum(dot.(bar.magnetic,t.magnetic))," (Σ|terms| $scale)")
        @test isapprox(lhs,_dot(bar,t)+sum(dot.(bar.magnetic,t.magnetic));atol=1e-12scale)
        @test maximum(abs,bar.magnetic[3])>0
        # the memory model counts the field's columns
        model_=e.decomposition.models[e.decomposition.kind]; held=SG.engine_bytes(e)
        @test held.columns==model_.owned[1]+model_.halo[1]
    end
end
