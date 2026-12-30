using Test
using FFNOInversion
using Libdl
import Muspel

# One continuum for every region: Wittmann's, with hydrogen from the EOS. It does not read FFNO populations and does not
# depend on the order of the region's sources.
@testset "Continuum opacity does not use FFNO hydrogen" begin
    mktempdir() do dir
        lib=joinpath(dir,"libwitt_continuum.$(Libdl.dlext)")
        run(`$(Base.julia_cmd()) --project=$(joinpath(@__DIR__,"..")) $(joinpath(@__DIR__,"..","scripts","build_wittmann_backend.jl")) $lib`)
        eos=WittmannEOS(lib,joinpath(@__DIR__,"..","..","scripts","pf_Kurucz.input"))
        nz,nx,ny=5,1,1; shape=(nz,nx,ny); z=[8e5,5e5,2e5,5e4,0.0]
        field(v)=reshape(Float64.(v),shape)
        grid=Grid3D(VerticalAxis(:z_m,z),[0.0],[0.0])
        atmosphere=FFNOInversion.Atmosphere3D(grid,field([5000,4600,4700,5400,6400]),zeros(shape),zeros(shape),zeros(shape),zeros(shape);
            pgas=field([20,200,3e3,8e3,1.1e4]),rho=field([7e-7,7e-6,8e-5,2e-4,2.6e-4]),ne=field([1e17,3e17,2e18,1e19,1e20]),z=field(z))
        function hydrogen(neutral,proton)
            p=fill(1.0,nz,nx,ny,6); p[:,:,:,1].=neutral; p[:,:,:,2].=1.0; p[:,:,:,3].=1.0; p[:,:,:,6].=proton; p
        end
        fe=joinpath(dir,"fe.list")
        write(fe,"  656.9214 -0.420 26.00   53393.669  4.0 (4F)4d g5F   38175.352  3.0 (4F)4p y3D  8.36 -4.38 -7.70FMW  0 0  0 0.000  0 0.000    0    0           1287 1324\n")
        ffno=SpectralSourceConfig(:ffno,nothing); kurucz=SpectralSourceConfig(:kurucz_lte,fe)
        atom=joinpath(get(ENV,"FFNO_ATOM_DIR",joinpath(@__DIR__,"..","..","inputs","atoms")),"atom.h6_tiago2.yaml")
        function spectrum(sources,H)
            region=SpectralRegionConfig(656.38e-9,0.01e-9,63,1.0,:none,nothing,sources)
            pops=Dict(:H=>H)
            setup=build_synthesis_setup((regions=[region],),atmosphere,pops,eos;atom_files=Dict(:H=>atom))
            wave=setup[1].wavelength_air_m
            cube=SpectralCube(zeros(length(wave),1,nx,ny),wave,StokesSet(:I))
            synthesize!(cube,setup,NonPRD(),atmosphere,pops,ThreadedSynthesisCache(Float64,nz,length(wave)))
            cube.data[:,1,1,1],setup,pops,cube
        end
        base,setup,pops,cube=spectrum([ffno],hydrogen(1e23,1e20))
        # exactly one source of continuum: Muspel's with EOS hydrogen, in every region; FFNO neutral H and protons do not change it
        continua=[c.model for c in setup[1].synthesizer.contributors if c.model isa MuspelContinuumModel]
        @test length(continua)==1 && only(continua).eos!==nothing
        @test !any(c.model isa FFNOInversion.KuruczLTEModel && c.model.include_continuum for c in setup[1].synthesizer.contributors)
        # an FFNO line has no continuum of its own and holds no H populations
        @test !hasfield(MuspelLineOpacityModel,:continuum) && !hasfield(MuspelLineOpacityModel,:hydrogen_populations)
        @test all(>(0),base)
        @test spectrum([ffno],hydrogen(1e24,1e22))[1]≈base rtol=1e-5
        # the order of the sources does not matter
        @test spectrum([ffno,kurucz],hydrogen(1e23,1e20))[1]≈spectrum([kurucz,ffno],hydrogen(1e23,1e20))[1] rtol=1e-12
        # the continuum has the same value with or without an FFNO source, away from the lines
        @test spectrum([kurucz],hydrogen(1e23,1e20))[1][1]≈base[1] rtol=1e-3
        # a region with no FFNO source has the same continuum; "ffno" is refused
        lte=spectrum([kurucz],hydrogen(1e23,1e20))[2]
        @test only(c.model for c in lte[1].synthesizer.contributors if c.model isa MuspelContinuumModel).eos!==nothing
        @test FFNOInversion._continuum_populations(Dict{String,Any}())===:eos
        @test FFNOInversion._continuum_populations(Dict{String,Any}("continuum_populations"=>"eos"))===:eos
        @test_throws ArgumentError FFNOInversion._continuum_populations(Dict{String,Any}("continuum_populations"=>"ffno"))
        # nothing but the line's own two levels comes from the FFNO: neutral H in broadening does not either
        core(H)=begin
            region=SpectralRegionConfig(656.20e-9,0.01e-9,21,1.0,:none,nothing,[ffno])
            pops=Dict(:H=>H); built=build_synthesis_setup((regions=[region],),atmosphere,pops,eos;atom_files=Dict(:H=>atom))
            wave=built[1].wavelength_air_m; c=SpectralCube(zeros(length(wave),1,nx,ny),wave,StokesSet(:I))
            synthesize!(c,built,NonPRD(),atmosphere,pops,ThreadedSynthesisCache(Float64,nz,length(wave))); c.data[:,1,1,1]
        end
        levels(neutral)=(p=fill(1.0,nz,nx,ny,6); p[:,:,:,1].=neutral; p[:,:,:,2].=1e15; p[:,:,:,3].=1e11; p[:,:,:,6].=1e20; p)
        @test core(levels(1e22))==core(levels(1e24))
        # [physics] line_center: the laboratory (air) wavelength by default, or the atom's own; the profile peaks there
        lc(mode)=only(c.model for c in build_synthesis_setup((regions=[SpectralRegionConfig(656.20e-9,0.01e-9,21,1.0,:none,nothing,[ffno])],line_center=mode),
            atmosphere,Dict(:H=>levels(1e23)),eos;atom_files=Dict(:H=>atom))[1].synthesizer.contributors if c.model isa MuspelLineOpacityModel)
        @test lc(:air).center_nm≈FFNOInversion._air_to_vacuum_nm(656.28)
        @test lc(:atom).center_nm==Float64(lc(:atom).line.λ0)
        @test lc(:air).center_nm!=lc(:atom).center_nm
        @test lc(:reference).center_nm==lc(:air).center_nm                                          # the former name, from Julia
        for mode in (:air,:atom)
            m=lc(mode); chi=zeros(nz,3); eta=zeros(nz,3)
            FFNOInversion.add_opacity_emissivity!(chi,eta,m,(m.center_nm.+[-0.01,0.0,0.01]).*1e-9,atmosphere,1,1,levels(1e23))
            @test all(chi[:,2].>chi[:,1])
            @test chi[:,1]≈chi[:,3] rtol=1e-2
        end
        @test FFNOInversion._line_center(Dict{String,Any}())===:air
        @test FFNOInversion._line_center(Dict{String,Any}("line_center"=>"atom"))===:atom
        @test FFNOInversion._line_center(Dict{String,Any}("line_center"=>"reference"))===:air       # its former name
        @test_throws ArgumentError FFNOInversion._line_center(Dict{String,Any}("line_center"=>"vacuum"))
        # the line adjoint carries the EOS neutral H: against centred differences in T and P
        lp=levels(1e23); line_model=build_muspel_line_model(atmosphere,atom,5,2,3;neutral_hydrogen=FFNOInversion.WittmannKuruczState(eos))
        lw=collect(range(656.40e-9,656.52e-9;length=7)); cb=Float32.(reshape(sin.(1:nz*7),nz,7)); eb=Float32.(reshape(cos.(1:nz*7),nz,7))
        function linepair(a)
            ch=zeros(Float32,nz,7); et=zeros(Float32,nz,7); add_opacity_emissivity!(ch,et,line_model,lw,a,1,1,lp)
            sum(Float64.(cb).*Float64.(ch))+sum(Float64.(eb).*Float64.(et))
        end
        lb=FFNOInversion.AtmosphereCotangent(atmosphere); FFNOInversion.add_opacity_emissivity_vjp!(lb,zeros(size(lp)),_->zeros(size(lp)),cb,eb,line_model,lw,atmosphere,1,1,lp)
        for (name,bar,h) in ((:temperature,lb.temperature,5.0),(:pgas,lb.pgas,nothing))
            k=3; f=getfield(atmosphere,name); v=f[k,1,1]; δ=h===nothing ? 2e-2*v : h
            f[k,1,1]=v+δ; up=linepair(atmosphere); f[k,1,1]=v-δ; dn=linepair(atmosphere); f[k,1,1]=v
            @test bar[k,1,1]≈(up-dn)/(2δ) rtol=0.05
        end
        # the adjoint sees the continuum: temperature and pressure cotangents are finite and not all zero
        bar=FFNOInversion.AtmosphereCotangent(atmosphere); weights=ones(size(cube.data))
        FFNOInversion.synthesis_vjp!(bar,setup,NonPRD(),atmosphere,pops,cube,weights)
        @test all(isfinite,bar.temperature) && any(!iszero,bar.temperature) && any(!iszero,bar.pgas)
        println("CONTINUUM_VJP_SECONDS_PER_COLUMN_5_LEVELS_21_WAVELENGTHS=",@elapsed FFNOInversion.synthesis_vjp!(bar,setup,NonPRD(),atmosphere,pops,cube,weights))

        # a Ca II line needs no H populations: a Ca-only setup synthesizes, and its spectrum and gradient do not change when H
        # populations (of any values) are given as well; neutral H of the broadening is the EOS's
        ca=joinpath(get(ENV,"FFNO_ATOM_DIR",joinpath(@__DIR__,"..","..","inputs","atoms")),"atom.ca2.yaml")
        nh=atmosphere.rho./FFNOInversion._GIVEN_MASS_PER_H_KG
        pC=[nh[k,1,1]*2e-6*f for k in 1:nz,_ in 1:nx,_ in 1:ny,f in (0.5,0.2,0.2,0.05,0.05,1e-3)]
        caregion=SpectralRegionConfig(854.10e-9,0.005e-9,41,1.0,:none,nothing,[ffno])
        function casynth(pops,files)
            built=build_synthesis_setup((regions=[caregion],),atmosphere,pops,eos;atom_files=files)
            wave=built[1].wavelength_air_m; c=SpectralCube(zeros(length(wave),1,nx,ny),wave,StokesSet(:I))
            synthesize!(c,built,NonPRD(),atmosphere,pops,ThreadedSynthesisCache(Float64,nz,length(wave)))
            b=FFNOInversion.AtmosphereCotangent(atmosphere); w=reshape(sin.(1:length(c.data)),size(c.data))
            FFNOInversion.synthesis_vjp!(b,built,NonPRD(),atmosphere,pops,c,w)
            c.data[:,1,1,1],b,built
        end
        caonly,cabar,cabuilt=casynth(Dict(:CA=>pC),Dict(:CA=>ca))
        @test count(c->c.model isa MuspelLineOpacityModel,cabuilt[1].synthesizer.contributors)==1
        @test all(>(0),caonly)
        @test maximum(abs,casynth(Dict(:CA=>2 .* pC),Dict(:CA=>ca))[1].-caonly)>1e-3*maximum(caonly)   # the line is there
        for H in (hydrogen(1e23,1e20),hydrogen(1e25,1e22))
            withH,withbar,_=casynth(Dict(:H=>H,:CA=>pC),Dict(:H=>atom,:CA=>ca))
            @test withH==caonly
            @test all(getfield(withbar,f)==getfield(cabar,f) for f in (:temperature,:pgas,:ne,:rho,:vz,:vturb))
        end
        # the line's adjoint looks up no populations but its own, and agrees with differences and with its tangent
        camodel=build_muspel_line_model(atmosphere,ca,5,3,5;neutral_hydrogen=FFNOInversion.WittmannKuruczState(eos))
        @test_throws ArgumentError build_muspel_line_model(atmosphere,ca,5,3,5)            # no neutral H for the broadening
        cw=collect(range(camodel.center_nm-0.05,camodel.center_nm+0.05;length=9)).*1e-9
        ccb=reshape(sin.(1:nz*9),nz,9).*1e3; ceb=reshape(cos.(1:nz*9),nz,9).*1e-9
        function capair(a,q)
            ch=zeros(nz,9); et=zeros(nz,9); add_opacity_emissivity!(ch,et,camodel,cw,a,1,1,q)
            sum(ccb.*ch)+sum(ceb.*et)
        end
        cpbar=zeros(size(pC)); only_ca(q)=q===pC ? cpbar : error("the Ca line looked up other populations")
        cab=FFNOInversion.AtmosphereCotangent(atmosphere)
        FFNOInversion.add_opacity_emissivity_vjp!(cab,cpbar,only_ca,ccb,ceb,camodel,cw,atmosphere,1,1,pC)
        # steps as for the H line above: the opacity is Float32
        for (name,h) in ((:temperature,5.0),(:pgas,nothing),(:ne,nothing)), k in (3,4)
            f=getfield(atmosphere,name); v=f[k,1,1]; δ=h===nothing ? 2e-2*v : h
            f[k,1,1]=v+δ; up=capair(atmosphere,pC); f[k,1,1]=v-δ; dn=capair(atmosphere,pC); f[k,1,1]=v
            println("Ca line adjoint, $name level $k: ",getfield(cab,name)[k,1,1]," differences ",(up-dn)/(2δ))
            @test getfield(cab,name)[k,1,1]≈(up-dn)/(2δ) rtol=0.05
        end
        for k in (2,4), l in (3,5)
            δ=1e-2*pC[k,1,1,l]; q=copy(pC); q[k,1,1,l]+=δ; up=capair(atmosphere,q); q[k,1,1,l]-=2δ; dn=capair(atmosphere,q)
            @test cpbar[k,1,1,l]≈(up-dn)/(2δ) rtol=1e-3
        end
        d=FFNOInversion.AtmosphereCotangent(atmosphere); d.temperature.=reshape(1.0:nz,shape); d.pgas.=atmosphere.pgas.*1e-3
        d.ne.=atmosphere.ne.*1e-3; pd=pC.*reshape([0.0,0.0,0.01,0.0,-0.02,0.0],1,1,1,6)
        cd=zeros(nz,9); ed=zeros(nz,9)
        FFNOInversion.add_opacity_emissivity_jvp!(cd,ed,camodel,cw,atmosphere,pC,d,pd,1,1,q->q===pC ? pd : error("the Ca line looked up other populations"))
        @test sum(ccb.*cd)+sum(ceb.*ed)≈sum(cab.temperature.*d.temperature)+sum(cab.pgas.*d.pgas)+sum(cab.ne.*d.ne)+sum(cpbar.*pd) rtol=1e-6
    end
end
