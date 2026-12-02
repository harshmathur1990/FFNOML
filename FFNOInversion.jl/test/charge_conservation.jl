using Test
using FFNOInversion

include(joinpath(@__DIR__,"charge_conservation_setup.jl"))

@testset "Charge conservation with FFNO hydrogen" begin
    F=FFNOInversion
    @testset "configuration" begin
        @test F._charge_conservation(nothing,true,"/") === nothing
        @test F._charge_conservation(Dict{String,Any}("enabled"=>false),true,"/") === nothing
        cc=F._charge_conservation(Dict{String,Any}(),true,"/base")
        @test cc.max_iterations==15 && cc.tolerance_dex==1e-3 && cc.damping==0.5 && cc.acceleration===:secant &&
            cc.max_step_dex==0.5 && cc.checkpoint_directory==""
        @test F._charge_conservation(Dict{String,Any}("checkpoint_directory"=>"cc"),true,"/base").checkpoint_directory=="/base/cc"
        @test_throws ArgumentError F._charge_conservation(Dict{String,Any}(),false,"/")                 # inversion
        @test_throws ArgumentError F._charge_conservation(Dict{String,Any}("tolerance"=>1e-3),true,"/")  # unknown key
        @test cc.method===:balance
        atomfile=joinpath(get(ENV,"FFNO_ATOM_DIR","/mn/stornext/u3/harshm/Documents/WorkRepo/multi3d/input/atoms"),"atom.h6_tiago2.yaml")
        re=F._charge_conservation(Dict{String,Any}("method"=>"rate_equations","hydrogen_atom_file"=>atomfile,"j_mu"=>2),true,"/")
        @test re.method===:rate_equations && re.hydrogen_atom_file==atomfile && re.j_mu==2 && re.j_azimuths==4
        @test_throws ArgumentError F._charge_conservation(Dict{String,Any}("method"=>"rate_equations"),true,"/")     # no atom
        for (k,v) in (("max_iterations",0),("tolerance_dex",0.0),("damping",0.0),("damping",1.5),("max_step_dex",-1.0),
                      ("acceleration","anderson"),("method","mali"),("j_mu",0))
            @test_throws ArgumentError F._charge_conservation(Dict{String,Any}(k=>v),true,"/")
        end
        given=F._given_equilibrium_config(Dict{String,Any}(),:z_m,"")
        @test F._check_charge_conservation(cc,given,ViewGeometry(),nothing)===cc
        # HSEMHS: its column HSE on heights sets ρ once (T alone given); other HSEMHS modes are refused
        @test F._check_charge_conservation(cc,(backend="HSEMHS",model=:column_hse,mode=:column_hse_z),ViewGeometry(),nothing)===cc
        for (model,mode) in ((:column_hse,:column_hse_ltau),(:column_hse,:column_hse_logm),(:mhs,:mhs_poisson_z))
            @test_throws ArgumentError F._check_charge_conservation(cc,(backend="HSEMHS",model=model,mode=mode),ViewGeometry(),nothing)
        end
        @test_throws ArgumentError F._check_charge_conservation(cc,given,ViewGeometry(mu=0.8),nothing)
        @test_throws ArgumentError F._check_charge_conservation(cc,given,ViewGeometry(),(files=Dict("H"=>"x"),))
        @test F._check_charge_conservation(cc,given,ViewGeometry(),(files=Dict("CA"=>"x"),))===cc
    end

    dir=mktempdir(); eos=charge_test_library(dir)
    context=serial_context(options=ParallelOptions(threads_per_rank=Threads.nthreads()))
    local_models(h)=CompositeDistributedPopulationModel(Dict(:H=>LocalDistributedPopulationModel(h,6),
        :CA=>LocalDistributedPopulationModel(ChargeTestCalcium(),6)))

    @testset "charge_balance" begin
        T=[4500.0,6500.0,1.0e4,2.0e4]; nh=[1e22,1e19,1e17,1e16]; r=[1e-6,1e-2,1.0,100.0]
        b=charge_balance(eos,T,r,nh)
        @test all(isapprox.(b.protons./b.neutral,r;rtol=1e-12))
        @test all(isapprox.(b.neutral.+b.protons.+b.hminus.+2b.h2.+2b.h2plus,nh;rtol=1e-9))
        @test all(b.ne.>=b.protons.-b.hminus) && all(b.pgas.>0)
        @test charge_balance(eos,T,r,nh;ne_guess=10 .*b.ne,threads=1).ne≈b.ne rtol=1e-10
        @test_throws ErrorException charge_balance(eos,T,[1.0,1.0,-1.0,1.0],nh)
        @test_throws DimensionMismatch charge_balance(eos,T,r[1:3],nh)
    end

    @testset "an LTE atmosphere is already charge-conserving" begin
        distributed,backend,workspace=charge_test_state(charge_test_atmosphere(),eos,context)
        ne=copy(distributed.local_atmosphere.ne)
        hydrogen=ChargeLTEHydrogen(WittBifrostEOS.WittCtx(CHARGE_PF))
        charge_conservation!(workspace,local_models(hydrogen),backend,distributed,context,charge_test_config(),eos)
        summary=backend.provenance["charge_conservation"]
        @test summary["converged"] && summary["iterations"]==1 && summary["history"][1]["max_step_dex"]<1e-6
        @test maximum(abs.(log10.(distributed.local_atmosphere.ne./ne)))<1e-6
    end

    @testset "iteration, final state and outputs" begin
        root=charge_test_atmosphere()
        distributed,backend,workspace=charge_test_state(root,eos,context)
        a=distributed.local_atmosphere; ne0=copy(a.ne); p0=copy(a.pgas)
        hydrogen=ChargeTestHydrogen(30.0,1.0,1.3)
        out=charge_conservation!(workspace,local_models(hydrogen),backend,distributed,context,charge_test_config(),eos)
        summary=backend.provenance["charge_conservation"]
        @test summary["converged"] && 2<=summary["iterations"]<=15
        @test summary["history"][end]["max_step_dex"]<=1e-3
        @test maximum(abs.(log10.(a.ne./ne0)))>0.1                          # nₑ really moved
        # a fixed point: H predicted at the final nₑ balances to it
        check=zeros(size(out[:H])); FFNOInversion.predict_populations!(check,hydrogen,a)
        bound=dropdims(sum(check[:,:,:,1:5];dims=4);dims=4)
        again=charge_balance(eos,a.temperature,check[:,:,:,6]./bound,a.rho./F._GIVEN_MASS_PER_H_KG)
        @test maximum(abs.(log10.(again.ne./a.ne)))<=5e-3
        # H rescaled to the balance's H I and H⁺ (they hold less than ρ/m_H: H⁻ and molecules), the continuum reads them
        @test dropdims(sum(out[:H][:,:,:,1:5];dims=4);dims=4)≈a.h_neutral rtol=1e-12
        @test out[:H][:,:,:,6]==a.h_proton
        @test all(a.h_neutral.+a.h_proton.<=a.rho./F._GIVEN_MASS_PER_H_KG.*(1+1e-12))
        @test out[:H][:,:,:,2]./out[:H][:,:,:,1]≈fill(0.05/0.9,size(a.ne)) rtol=1e-12   # the FFNO's level shares kept
        # nₑ, P, χ₅₀₀ and log τ₅₀₀ are the balance's
        final=charge_balance(eos,a.temperature,a.h_proton./a.h_neutral,a.rho./F._GIVEN_MASS_PER_H_KG)
        @test a.ne≈final.ne rtol=1e-8
        @test a.pgas≈final.pgas rtol=1e-8
        @test a.pgas!=p0
        @test a.chi500==F.given_chi500(a.temperature,a.ne,a.h_neutral,a.h_proton)
        @test all(diff(a.logtau500;dims=1).>0)
        # every other species at the final nₑ
        @test out[:CA][:,:,:,3]≈a.ne.*0.3 rtol=1e-14
        @test backend.hydrogen===nothing
        @test backend.charge.ne_initial==ne0 && all(backend.charge.converged.==1) && maximum(backend.charge.last_step_dex)<=1e-3
        fields=F._gather_charge_fields(backend,distributed,context)
        @test fields["ne_initial"]==ne0 && size(fields["charge_conservation_converged"])==size(ne0)
    end

    @testset "a map the plain update cannot follow" begin
        hydrogen=ChargeTestHydrogen(30.0,3.0,1.0)                           # d log nₑ* / d log nₑ near -3 where H dominates
        damped=charge_test_state(charge_test_atmosphere(),eos,context)
        charge_conservation!(damped[3],local_models(hydrogen),damped[2],damped[1],context,
            charge_test_config(acceleration=:none,max_iterations=12),eos)
        @test !damped[2].provenance["charge_conservation"]["converged"]
        @test any(damped[2].charge.converged.==0)
        secant=charge_test_state(charge_test_atmosphere(),eos,context)
        charge_conservation!(secant[3],local_models(hydrogen),secant[2],secant[1],context,charge_test_config(),eos)
        @test secant[2].provenance["charge_conservation"]["converged"]
    end

    @testset "cached mesh predictor equals the full prediction" begin
        table=WittBifrostEOS.load_table(CHARGE_EOS_TABLE); hydrogen=ChargeTestHydrogen(30.0,1.0,1.3)
        results=map((:local,:root)) do kind
            mesh=MeshPopulationModel(hydrogen,charge_test_mesh_config(),table,274.0;native_z=true)
            h=kind===:local ? LocalDistributedPopulationModel(mesh,6) : RootDistributedPopulationModel(mesh,6)
            models=CompositeDistributedPopulationModel(Dict(:H=>h,:CA=>LocalDistributedPopulationModel(ChargeTestCalcium(),6)))
            distributed,backend,workspace=charge_test_state(charge_test_atmosphere(),eos,context)
            @test (F._charge_predictor(h,distributed,context) isa F._ChargeMeshPredictor)==(kind===:root)
            out=charge_conservation!(workspace,models,backend,distributed,context,charge_test_config(),eos)
            (ne=copy(distributed.local_atmosphere.ne),H=copy(out[:H]),iterations=backend.provenance["charge_conservation"]["iterations"])
        end
        @test results[1].iterations==results[2].iterations
        @test results[1].ne==results[2].ne && results[1].H==results[2].H
    end

    @testset "checkpoint and resume" begin
        hydrogen=ChargeTestHydrogen(30.0,3.0,1.0); directory=joinpath(dir,"checkpoint")
        whole=charge_test_state(charge_test_atmosphere(),eos,context)
        charge_conservation!(whole[3],local_models(hydrogen),whole[2],whole[1],context,charge_test_config(),eos)
        first=charge_test_state(charge_test_atmosphere(),eos,context)
        charge_conservation!(first[3],local_models(hydrogen),first[2],first[1],context,
            charge_test_config(max_iterations=3,checkpoint_directory=directory),eos)
        @test isfile(joinpath(directory,"rank_00000.jls"))
        resumed=charge_test_state(charge_test_atmosphere(),eos,context)
        charge_conservation!(resumed[3],local_models(hydrogen),resumed[2],resumed[1],context,
            charge_test_config(checkpoint_directory=directory),eos)
        @test resumed[2].provenance["charge_conservation"]["history"][1]["iteration"]==2
        @test resumed[2].provenance["charge_conservation"]["resumed_after"]==1
        @test resumed[2].provenance["charge_conservation"]["iterations"]==whole[2].provenance["charge_conservation"]["iterations"]
        @test resumed[1].local_atmosphere.ne==whole[1].local_atmosphere.ne
        @test resumed[2].charge.ne_initial==whole[2].charge.ne_initial
        # another atmosphere does not resume from it
        other=charge_test_atmosphere(); other.temperature.*=1.01; other=charge_test_state(other,eos,context)
        charge_conservation!(other[3],local_models(hydrogen),other[2],other[1],context,
            charge_test_config(checkpoint_directory=directory),eos)
        @test other[2].provenance["charge_conservation"]["history"][1]["iteration"]==0
    end

    @testset "rate equations in the loop" begin
        atomfile=joinpath(get(ENV,"FFNO_ATOM_DIR","/mn/stornext/u3/harshm/Documents/WorkRepo/multi3d/input/atoms"),"atom.h6_tiago2.yaml")
        cc=ChargeConservationConfig(15,1e-3,0.5,:secant,0.5,"",:rate_equations,atomfile,2,2)
        distributed,backend,workspace=charge_test_state(charge_test_atmosphere(nx=3,ny=2),eos,context)
        a=distributed.local_atmosphere; ne0=copy(a.ne)
        out=charge_conservation!(workspace,local_models(ChargeTestHydrogen(30.0,1.0,1.3)),backend,distributed,context,cc,eos)
        summary=backend.provenance["charge_conservation"]
        @test summary["converged"] && all(h["newton_failed_cells"]==0 for h in summary["history"])
        nh=a.rho./F._GIVEN_MASS_PER_H_KG
        @test dropdims(sum(out[:H];dims=4);dims=4)≈nh rtol=1e-10            # the rate equations' populations hold n_H
        @test vec(a.ne)≈vec(out[:H][:,:,:,6]).+vec(nh).*metal_electrons(eos,vec(a.temperature),vec(a.ne)) rtol=1e-8   # charge
        @test a.h_proton==out[:H][:,:,:,6] && maximum(abs.(log10.(a.ne./ne0)))>0.01
        @test out[:CA][:,:,:,1]≈a.ne.*0.1 rtol=1e-14
    end

    @testset "the factory must run it" begin
        @test !charge_conservation_enabled((charge_conservation=nothing,))
        @test charge_conservation_enabled((charge_conservation=charge_test_config(),))
    end
end
