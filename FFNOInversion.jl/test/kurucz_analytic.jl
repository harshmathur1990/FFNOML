using Test, FFNOInversion, LinearAlgebra, Libdl
import WittBifrostEOS
# measured inside functions, after a warm-up call: neither globals nor compilation count
_kurucz_vjp_bytes(bar,cb,eb,model,wave,a)=(FFNOInversion._analytic_wittmann_vjp!(bar,cb,eb,model,wave,a,1,1);
    @allocated FFNOInversion._analytic_wittmann_vjp!(bar,cb,eb,model,wave,a,1,1))
_kurucz_jvp_bytes(j,k,model,wave,a,d)=(FFNOInversion._analytic_wittmann_jvp!(j,k,model,wave,a,d,1,1);
    @allocated FFNOInversion._analytic_wittmann_jvp!(j,k,model,wave,a,d,1,1))
@testset "Production Wittmann/Kurucz analytic opacity products" begin
    F=FFNOInversion
    mktempdir() do dir
        lib=WittBifrostEOS.build_libwitt(dir)
        eos=WittmannEOS(lib,joinpath(@__DIR__,"..","..","scripts","pf_Kurucz.input"))
        file=joinpath(dir,"fe.list")
        write(file,"  617.3340 -0.420 26.00   53393.669  4.0 (4F)4d g5F   38175.352  3.0 (4F)4p y3D  8.36 -4.38 -7.70FMW  0 0  0 0.000  0 0.000    0    0           1287 1324\n")
        lines=load_kurucz_linelist(file).lines;lambda=only(lines).wavelength0_m
        wave=lambda.+[-1e-10,-2e-11,0.,3e-11,1e-10]
        z=[2e5,1e5,0.];shape=(3,1,1);f(v)=reshape(Float64.(v),shape)
        a=Atmosphere3D(Grid3D(VerticalAxis(:z_m,z),[0.],[0.],ViewGeometry(.7,33.,:inclined,true)),
            f([4800.7,5800.3,7000.9]),f([100.,300.,-200.]),f([200.,-100.,400.]),f([-300.,800.,-500.]),fill(1300.,shape);
            pgas=f([10.,100.,1000.]),rho=ones(shape),ne=ones(shape),z=f(z))
        thermodynamics!(a.rho,a.ne,eos,a.temperature,a.pgas)
        d=F.AtmosphereCotangent(a)
        d.temperature.=100;d.pgas.=a.pgas.*.1;d.ne.=a.ne.*.1;d.vturb.=200;d.vx.=300;d.vy.=-200;d.vz.=100
        models=Any[KuruczLTEModel(lines,eos;include_continuum=false),KuruczLTEModel(lines,eos;include_continuum=true),
            KuruczLTEModel(KuruczLine{Float64}[],eos;include_continuum=true)]
        table=get(ENV,"HSEMHS_NLTE_EOS_TABLE","/mn/stornext/d9/data/harshm/data/hsemhs/cache/eos_table_nlte.h5")
        if isfile(table)
            hydrogen=NLTEHydrogenState(WittBifrostEOS.load_table(table;model="nlte"))
            push!(models,KuruczLTEModel(lines,eos,hydrogen;include_continuum=false))
        end
        for model in models
            @test F.supports_analytic_derivatives(model)
            c=zeros(3,length(wave));e=zero(c);F.add_opacity_emissivity!(c,e,model,wave,a,1,1)
            cd,ed=F._kurucz_column_differentials(model,wave,a,1,1)
            @test getfield.(cd,:value)≈c rtol=1e-10 atol=1e-30
            @test getfield.(ed,:value)≈e rtol=1e-10 atol=1e-30
            j=zeros(size(c));k=zero(j);F._analytic_wittmann_jvp!(j,k,model,wave,a,d,1,1)
            cb=reshape(cos.(1:length(c)),size(c))./maximum(c);eb=reshape(sin.(1:length(e)),size(e))./maximum(e)
            bar=F.AtmosphereCotangent(a);F._analytic_wittmann_vjp!(bar,cb,eb,model,wave,a,1,1)
            rhs=sum(dot(getfield(d,n),getfield(bar,n)) for n in (:temperature,:pgas,:ne,:vturb,:vx,:vy,:vz))
            @test dot(j,cb)+dot(k,eb)≈rhs rtol=1e-11 atol=1e-12
            # one small sink object per column and nothing per level (boxed duals once cost 87 MiB per 200 × 161 column)
            @test _kurucz_vjp_bytes(F.AtmosphereCotangent(a),cb,eb,model,wave,a)<=128
            @test _kurucz_jvp_bytes(zeros(size(c)),zeros(size(c)),model,wave,a,d)<=128
            function perturb(sign,h)
                b=deepcopy(a)
                for name in (:temperature,:pgas,:ne,:vturb,:vx,:vy,:vz);getfield(b,name).+=sign*h.*getfield(d,name);end
                ch=zeros(size(c));em=zero(ch);F.add_opacity_emissivity!(ch,em,model,wave,b,1,1);ch,em
            end
            h=1e-5;cp,ep=perturb(1,h);cm,em=perturb(-1,h)
            @test j≈(cp.-cm)./(2h) rtol=2e-5 atol=1e-12*maximum(c)
            @test k≈(ep.-em)./(2h) rtol=2e-5 atol=1e-12*maximum(e)
        end
    end
end

# End-to-end products and an LM step with a production Kurucz line and an
# independent FFNO-transition population path, through two viewing directions.
# The population/equilibrium fixtures are deterministic; real neural networks
# are covered by their existing service derivative suites.
struct JointCameraPopulation <: AbstractPopulationModel end
FFNOInversion.supports_analytic_derivatives(::JointCameraPopulation)=true
function FFNOInversion.predict_populations!(out,::JointCameraPopulation,a,cache=nothing)
    out[:,:,:,1].=2e8.*a.temperature./5000;out[:,:,:,2].=2e4.*a.temperature./5000;out
end
function FFNOInversion.population_vjp!(features,zbar,::JointCameraPopulation,a,pbar)
    fill!(features,0);fill!(zbar,0)
    features[1,:,:,:].=(2e8.*pbar[:,:,:,1].+2e4.*pbar[:,:,:,2])./5000
    features,zbar
end
function FFNOInversion.population_jvp_geometry!(out,::JointCameraPopulation,a,features,z)
    out[:,:,:,1].=2e8.*features[1,:,:,:]./5000;out[:,:,:,2].=2e4.*features[1,:,:,:]./5000;out
end

if isdefined(Main,:analytic_lm_fixture)
@testset "Joint Kurucz/FFNO cameras support analytic LM" begin
    F=FFNOInversion;f=analytic_lm_fixture();dist=f.problem.distributed;ctx=f.context;wave=[617.4e-9,617.5e-9,617.6e-9,656.4e-9,656.46e-9,656.5e-9]
    mktempdir() do dir
        lib=WittBifrostEOS.build_libwitt(dir);eos=WittmannEOS(lib,joinpath(@__DIR__,"..","..","scripts","pf_Kurucz.input"))
        path=joinpath(dir,"fe.list");write(path,"  617.3340 -0.420 26.00   53393.669  4.0 (4F)4d g5F   38175.352  3.0 (4F)4p y3D  8.36 -4.38 -7.70FMW  0 0  0 0.000  0 0.000    0    0           1287 1324\n")
        p=zeros(3,2,2,2)
        base=MixedIntensitySynthesizer([OpacityContributor(KuruczLTEModel(load_kurucz_linelist(path).lines,eos;include_continuum=true)),
            OpacityContributor(FFNOTransition(:H,656.46e-9,1,2,.64,1.6735575e-27,1e8),p)])
        views=[ViewGeometry(.7,0.,:inclined),ViewGeometry(.9,35.,:inclined)]
        synth=F.MultiViewSynthesizer(base,dist,ctx,views,wave,[200e3,100e3,0.],40e3,40e3)
        ds=CameraDataset[]
        for (i,v) in enumerate(views)
            camera=CameraMap(dist.global_grid.x,dist.global_grid.y,40e3,40e3,v,CameraGeometry(pixel_m=40e3))
            push!(ds,CameraDataset("joint$i",i,collect((i-1)*6+1:i*6),Matrix{Float64}(I,6,6),camera,ones(1,1),1,wave,ones(6)))
        end
        op=CameraObservation(ds,(12,1,2,2));intrinsic=SpectralCube(zeros(12,1,2,2),repeat(wave,2),StokesSet(:I))
        out=SpectralCube(zeros(op.packed_shape),collect(Float64,1:op.packed_shape[1]),StokesSet(:I))
        ws=HybridForwardWorkspace(p,intrinsic,out,ThreadedSynthesisCache(Float64,3,6))
        pop=RootDistributedPopulationModel(JointCameraPopulation(),2)
        model=HybridForwardModel(pop,NonPRD(),synth,op,f.problem.model.equilibrium,CapabilityManifest())
        forward!(ws,model,dist,ctx)
        weights=zeros(op.packed_shape);for r in op.ranges;weights[r].=1;end
        obs=ObservationCube(SpectralCube(copy(out.data),out.wavelength_m,out.stokes),max.(abs.(out.data).*.01,1e-12),weights)
        problem=DistributedInversionProblem(model,ws,dist,obs,f.problem.regularization,40e3,40e3,ctx)
        params=initial_parameters(f.layout);lin=F.coupled_residual_linearization(problem,f.layout,params,ctx)
        v=sin.(1:length(params));w=cos.(1:length(lin.residual))
        @test dot(F.residual_jvp(lin,v),w)≈dot(v,F.residual_vjp(lin,w)) rtol=1e-9 atol=1e-10
        x=scaled_parameters(f.layout,params);h=1e-5
        ep=evaluate_objective!(problem,f.layout,F._physical_from_scaled(f.layout,x.+h.*v),ctx)
        em=evaluate_objective!(problem,f.layout,F._physical_from_scaled(f.layout,x.-h.*v),ctx)
        lin=F.coupled_residual_linearization(problem,f.layout,params,ctx)
        @test dot(2F.residual_vjp(lin,lin.residual),v)≈(ep.components.total-em.components.total)/(2h) rtol=1e-5 atol=1e-7
        fit=lm_invert!(problem,f.layout,ctx;options=LMSolverOptions(linear_solver=:krylov,max_iterations=2,cg_max_iterations=20,curvature_probes=0))
        @test fit.state.objective<lin.evaluation.components.total
    end
end
end
