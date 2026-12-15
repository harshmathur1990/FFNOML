using Test, FFNOInversion, LinearAlgebra, HDF5
isdefined(Main,:exponential_lm_fixture) || include("lm_step_limit.jl")

# every identity the dump promises, for every file and trial of a dump directory; returns the trial count
function check_lm_debug_dump(directory,result,layout)
    F=FFNOInversion;lower,upper=F._scaled_bounds(layout);trials=0;evaluated=0
    near(a,b;rtol=1e-9)=isapprox(a,b;rtol,atol=1e-12*max(1,abs(a),abs(b)))
    files=sort(filter(endswith(".h5"),readdir(directory)))
    @test files==["iteration_$(lpad(i,4,'0')).h5" for i in 1:result.state.iteration]
    for name in files
        h5open(joinpath(directory,name),"r") do f
            a=attributes(f);x=read(f["x"]);g=read(f["gradient"])
            @test length(x)==length(g)==length(read(f["diagonal"]))==length(read(f["active"]))==layout.parameter_count
            @test read(f["lower"])==lower && read(f["upper"])==upper
            @test read(a["accepted"]) in (0,1) && read(a["termination"]) isa String
            spec=read(attributes(f["layout/temperature"]),"shape")
            @test spec==collect(size(layout.specs[1].initial)) && read(attributes(f["layout/temperature"]),"offset")==0
            base=read(f["chi2_base"])
            @test near(sum(base),read(a["data_before"])) && near(sum(read(f["chi2_base_profile"])),sum(base))
            for trial in filter(startswith("trial_"),keys(f))
                t=attributes(f[trial]);v(k)=read(t[k]);trials+=1
                m(k)=read(f[trial][k])
                raw=read(f["solve_$(v("solve"))/raw"])
                candidate=clamp.(x.+v("alpha").*raw,lower,upper);delta=candidate.-x
                @test -dot(g,delta)==v("linear")
                @test norm(delta,Inf)==v("step") && count(candidate.!=x.+v("alpha").*raw)==v("clipped")
                @test near(sum(m("linear_map"))+v("linear_regularization"),v("linear");rtol=1e-8)
                @test near(sum(m("linear_profile")),sum(m("linear_map")))
                @test near(sum(m("curvature_map"))+v("curvature_regularization"),v("curvature"))
                @test near(sum(m("curvature_profile")),sum(m("curvature_map")))
                @test near(sum(m("linear_map")-m("curvature_map"))+v("linear_regularization")-v("curvature_regularization"),
                    v("predicted");rtol=1e-8)
                if v("evaluated")==1
                    evaluated+=1;chi2=m("chi2_trial")
                    @test near(sum(chi2),v("data")) && near(sum(m("chi2_trial_profile")),sum(chi2))
                    @test near(sum(base.-chi2)+v("actual_regularization"),v("actual");rtol=1e-8)
                else
                    @test all(isnan,m("chi2_trial")) && isnan(v("actual_regularization"))
                end
            end
        end
    end
    @test evaluated>0
    trials
end

@testset "Matrix-free LM debug dump" begin
    F=FFNOInversion
    fixtures=((analytic_lm_fixture,LMSolverOptions(linear_solver=:krylov,max_iterations=2,curvature_probes=2,
            cg_relative_tolerance=1e-9,cg_max_iterations=20,objective_tolerance=0.,gradient_tolerance=1e-12)),
        # rejections, shorter retries with rescaled products, bound clipping and restored base points
        (()->exponential_lm_fixture(;NEAR_BOUND...),LMSolverOptions(linear_solver=:krylov,max_iterations=3,curvature_probes=2,
            cg_relative_tolerance=1e-10,cg_max_iterations=20,objective_tolerance=0.,gradient_tolerance=1e-14,maximum_scaled_step=1.0,
            acceptance_ratio=0.999,step_limit_policy=:adaptive,maximum_step_radius=2.0,minimum_step_radius=1e-3)))
    for (fixture,options) in fixtures
        mktempdir() do directory
            plain,_=_logged_lm(fixture(),options)
            f=fixture();dumped,text=_logged_lm(f,F._with_options(options;debug_dump=joinpath(directory,"dump")))
            @test occursin("LM debug_dump=",text)
            # observational only: identical iterates and decisions
            @test dumped.state.parameters==plain.state.parameters && dumped.state.objective==plain.state.objective
            @test [(r.total,r.predicted_decrease,r.actual_decrease,r.accepted) for r in dumped.state.history]==
                [(r.total,r.predicted_decrease,r.actual_decrease,r.accepted) for r in plain.state.history]
            @test dumped.state.forward_evaluations==plain.state.forward_evaluations
            @test check_lm_debug_dump(joinpath(directory,"dump"),dumped,f.layout)==length(dumped.state.history)
        end
    end
    # the clipped trials of the near-bound run are in the dump
    mktempdir() do directory
        options=LMSolverOptions(linear_solver=:krylov,max_iterations=1,curvature_probes=2,cg_relative_tolerance=1e-10,
            acceptance_ratio=0.999,step_limit_policy=:adaptive,maximum_step_radius=2.0,minimum_step_radius=1e-3,
            gradient_tolerance=1e-14,debug_dump=directory)
        _logged_lm(exponential_lm_fixture(;NEAR_BOUND...),options)
        clipped=h5open(f->[read(attributes(f[k]),"clipped") for k in keys(f) if startswith(k,"trial_")],joinpath(directory,"iteration_0001.h5"))
        @test any(>(0),clipped)
    end
    @test F._solver(Dict("method"=>"lm","linear_solver"=>"krylov","debug_dump"=>"out/dump")).debug_dump=="out/dump"
    f=analytic_lm_fixture()
    @test_throws ArgumentError lm_invert!(f.problem,f.layout,f.context;options=LMSolverOptions(linear_solver=:dense,debug_dump="x"))
end
