"""
Small-problem reference comparison of global damped Gauss–Newton and production L-BFGS.

Usage:
  julia --project=FFNOInversion.jl compare_global_solvers.jl CONFIG FACTORY OUTDIR self|observations [ITERATIONS] [FD_STEP]

Uses the factory's persistent GPU service. One Julia rank and at most 128 controls; never a production dense solver.
CONFIG is in the internal form (F.load_expanded_config), with its data on the model grid ([inputs] observation_file).
The self target is generated from an exact control vector, with regularization disabled. The observations mode
retains the configured data and regularization. A complete residual includes each regularization residual, not
the square root of its aggregate penalty. No column coloring or per-column acceptance is used.
"""
module GlobalSolverComparison
using FFNOInversion, LinearAlgebra, TOML, SHA
const F=FFNOInversion

zero_regularization()=RegularizationSpec(
    VerticalRegularizationSpec(ntuple(_->0,7),0.0,ntuple(_->1.0,7)),
    Dict{Symbol,Float64}(),Dict{Symbol,Float64}(),1)

function append_penalty!(residual,values,weight)
    weight==0 || isempty(values) || append!(residual,sqrt(weight/length(values)).*vec(values))
end

"""Regularization residuals whose squared norm equals the serial atmospheric penalty."""
function regularization_residuals(problem)
    a=problem.distributed.local_atmosphere; spec=problem.regularization
    residual=Float64[]; axis=F._vertical_spacing_axis(a.grid,spec)
    for (i,variable) in enumerate(F.VERTICAL_PARAMETER_ORDER)
        typ=spec.vertical.types[i]; weight=spec.vertical.regularize*spec.vertical.weights[i]
        (typ==0 || weight==0) && continue
        v=F._atmospheric_variable(a,variable)./get(spec.scales,variable,1.0)
        values=if variable===:pgas_boundary && typ==1
            v.-1
        elseif typ==2
            v.-sum(v,dims=1)./size(v,1)
        elseif typ==3
            v
        else
            axis===nothing && error("vertical derivative regularization needs a coordinate length scale")
            slope=diff(v,dims=1)./reshape(diff(axis),:,1,1)
            typ==1 ? slope : diff(slope,dims=1)./reshape(diff((axis[1:end-1].+axis[2:end])./2),:,1,1)
        end
        append_penalty!(residual,values,weight)
    end
    for variable in sort!(collect(keys(spec.horizontal));by=string)
        v=F._atmospheric_variable(a,variable)./get(spec.scales,variable,1.0)
        for (dim,spacing) in ((2,problem.dx_m),(3,problem.dy_m))
            values=diff(v,dims=dim)./spacing
            spec.horizontal_order==2 && (values=diff(values,dims=dim)./spacing)
            append_penalty!(residual,values,spec.horizontal[variable])
        end
    end
    residual
end

function residual_function(problem,layout,context;counter=Ref(0))
    function residual(x)
        p=F._physical_from_scaled(layout,x)
        evaluation=evaluate_objective!(problem,layout,p,context); counter[]+=1
        isfinite(evaluation.components.total) || error("infeasible benchmark residual evaluation")
        observation=problem.observation
        r=vec(observation.inversion_weights.*(problem.workspace.output.data.-observation.spectrum.data)./
            observation.sigma)./sqrt(problem.active_residual_count)
        append!(r,regularization_residuals(problem))
        isapprox(sum(abs2,r),evaluation.components.total;rtol=2e-9,atol=1e-10) ||
            error("benchmark residual norm does not reproduce the production objective")
        r
    end
end

"""Complete residual Jacobian in scaled controls, using central or bound-aware one-sided differences."""
function dense_jacobian(residual,x,lower,upper;step=1e-2)
    step>0 && isfinite(step) || throw(ArgumentError("finite-difference step must be finite and positive"))
    r=residual(x); J=zeros(length(r),length(x))
    try
        for j in eachindex(x)
            hp=min(step,upper[j]-x[j]); hm=min(step,x[j]-lower[j])
            plus=copy(x); minus=copy(x)
            if hp>=step && hm>=step
                plus[j]+=step; minus[j]-=step
                J[:,j]=(residual(plus).-residual(minus))./(2step)
            elseif hp>=hm && hp>0
                plus[j]+=hp; J[:,j]=(residual(plus).-r)./hp
            elseif hm>0
                minus[j]-=hm; J[:,j]=(r.-residual(minus))./hm
            else
                error("no feasible perturbation for control $j")
            end
        end
    finally
        residual(x)
    end
    r,J
end

"""Projected global LM reference, with damping reused across rejected trials at one linearization."""
function global_lm(residual,x,lower,upper;iterations=5,step=1e-2,max_step=1.0,gradient_tolerance=1e-6)
    x=copy(x); damping=1e-2; history=NamedTuple[]; spectrum_singular_values=Float64[]
    for iteration in 1:iterations
        r,J=dense_jacobian(residual,x,lower,upper;step=step)
        iteration==1 && (spectrum_singular_values=svdvals(J))
        objective=sum(abs2,r); gradient=2J'r; H=2J'J
        pg=F._projected_gradient(x,gradient,lower,upper)
        norm(pg,Inf)<=gradient_tolerance && break
        free=findall(.!F._active_bounds(x,gradient,lower,upper,0.0))
        diagonal=max.(diag(H),max(maximum(diag(H))*1e-3,eps()))
        accepted=false
        for trial in 1:12
            d=zeros(length(x)); d[free]=-(H[free,free]+damping*Diagonal(diagonal[free]))\gradient[free]
            F._limit_direction!(d,1.0,max_step)
            candidate=clamp.(x.+d,lower,upper); delta=candidate.-x
            predicted=-dot(gradient,delta)-dot(delta,H*delta)/2
            next_objective=predicted>0 ? sum(abs2,residual(candidate)) : Inf
            actual=objective-next_objective; ratio=predicted>0 ? actual/predicted : -Inf
            accepted=isfinite(next_objective) && actual>0 && ratio>1e-3
            push!(history,(iteration=iteration,trial=trial,objective=objective,trial_objective=next_objective,
                projected_gradient=norm(pg,Inf),damping=damping,predicted=predicted,ratio=ratio,
                step=norm(delta,Inf),accepted=accepted))
            if accepted
                x=candidate; damping=max(damping*(ratio>0.75 ? 0.5 : 1.0),1e-12); break
            end
            damping=min(4damping,1e12)
        end
        accepted || break
    end
    r=residual(x)
    (x=x,objective=sum(abs2,r),history=history,singular_values=spectrum_singular_values)
end

function directional_checks(residual,problem,layout,parameters,context;steps=(1e-2,3e-3,1e-3))
    x=scaled_parameters(layout,parameters); lower,upper=F._scaled_bounds(layout)
    analytical=objective_gradient!(HybridAdjointObjectiveGradient(),problem,layout,parameters,context).gradient
    result=NamedTuple[]
    for (spec,range) in zip(layout.specs,layout.ranges)
        direction=zeros(length(x)); direction[range].=sin.(collect(1:length(range)))
        for i in range
            x[i]<=lower[i]+1e-10 && (direction[i]=abs(direction[i]))
            x[i]>=upper[i]-1e-10 && (direction[i]=-abs(direction[i]))
        end
        direction./=norm(direction)
        for h in steps
            plus=x.+h.*direction; minus=x.-h.*direction
            plus_ok=all(lower.<=plus.<=upper); minus_ok=all(lower.<=minus.<=upper)
            mode=plus_ok && minus_ok ? "central" : plus_ok ? "forward" : minus_ok ? "backward" : "unavailable"
            mode=="unavailable" && continue
            finite=mode=="central" ? (sum(abs2,residual(plus))-sum(abs2,residual(minus)))/(2h) :
                mode=="forward" ? (sum(abs2,residual(plus))-sum(abs2,residual(x)))/h :
                (sum(abs2,residual(x))-sum(abs2,residual(minus)))/h
            expected=dot(analytical,direction)
            push!(result,(variable=string(spec.variable),step=h,mode=mode,adjoint=expected,finite=finite,
                relative_error=abs(expected-finite)/max(abs(expected),abs(finite),1e-12)))
        end
    end
    residual(x)
    result
end

function write_rows(path,rows)
    isempty(rows) && return
    open(path,"w") do io
        println(io,join(string.(keys(first(rows))),','))
        for row in rows
            println(io,join(values(row),','))
        end
    end
end

function run_comparison(config,factory,outdir;target=:self,iterations=5,step=1e-2,provenance=Dict{String,Any}(),
        interpolation=:configured,check_only=false,analytic_lm_only=false,active_samples=0)
    target in (:self,:observations) || error("target must be self or observations")
    iterations>0 || error("comparison iteration budget must be positive")
    interpolation in (:configured,:linear) || error("benchmark interpolation must be configured or linear")
    ispath(outdir) && error("benchmark output already exists: $outdir")
    mkpath(outdir)
    context=initialize_parallel(options=config.parallel)
    model=nothing
    try
        context.size==1 || error("dense comparison supports exactly one Julia MPI rank")
        inputs=read_inversion_inputs(config)
        inputs.observation===nothing && error("benchmark needs an inversion configuration")
        if active_samples>0
            weights=inputs.observation.inversion_weights; available=findall(>(0),vec(weights))
            chosen=available[unique(round.(Int,range(1,length(available);length=min(active_samples,length(available)))))]
            retained=copy(weights); fill!(weights,0); weights[chosen].=retained[chosen]
        end
        distributed=distribute_atmosphere(Float64,inputs.atmosphere,context)
        layout=build_control_layout(inputs.atmosphere,config.controls)
        if get(ENV,"FFNO_BENCHMARK_PER_PIXEL_CONTROLS","0")=="1"
            nx=length(inputs.atmosphere.grid.x);ny=length(inputs.atmosphere.grid.y)
            all(s->size(s.initial)[2:3]==(1,1),layout.specs) || error("per-pixel benchmark expansion requires one-column initial controls")
            layout=ControlMapLayout([ControlMapSpec(s.variable,
                NodeField(repeat(s.initial,1,nx,ny),s.nodes,s.kind,s.interpolation);
                lower=s.lower,upper=s.upper,scale=s.scale) for s in layout.specs])
        end
        if interpolation===:linear
            layout=ControlMapLayout([ControlMapSpec(spec.variable,
                NodeField(copy(spec.initial),spec.nodes,spec.kind,:linear);
                lower=spec.lower,upper=spec.upper,scale=spec.scale) for spec in layout.specs])
        end
        (analytic_lm_only || layout.parameter_count<=128) || error("dense reference benchmark is limited to 128 controls")
        workspace=HybridForwardWorkspace(Float64,distributed,config.synthesis.wavelength_m,config.stokes,
            F._factory_levels(factory,config))
        model=factory.build_model(config,distributed,workspace,context)
        F._require_production_population_backend(model.populations,context)
        reg=target===:self ? zero_regularization() : config.regularization
        problem=DistributedInversionProblem(model,workspace,distributed,inputs.observation,reg,
            config.synthesis.dx_m,config.synthesis.dy_m,context;
            control_layout=F._node_model(config.controls)===:value ? nothing : layout)
        initial=initial_parameters(layout); x=scaled_parameters(layout,initial); lower,upper=F._scaled_bounds(layout)
        if analytic_lm_only
            F.set_equilibrium_record!(model.equilibrium,true)
            problem.prepared_initial_available[]=false
        end
        target_x=Float64[]
        if target===:self
            target_x=clamp.(x.+0.2.*sin.(collect(1:length(x))),lower,upper)
            evaluation=evaluate_objective!(problem,layout,F._physical_from_scaled(layout,target_x),context)
            isfinite(evaluation.components.total) || error("self target is infeasible")
            problem.observation.spectrum.data.=workspace.output.data
            exact=evaluate_objective!(problem,layout,F._physical_from_scaled(layout,target_x),context)
            exact.components.data<=1e-16 || error("synthetic target is not reachable to numerical precision")
            println("SELF_TARGET data=",exact.components.data," controls=",length(target_x)); flush(stdout)
        end
        counter=Ref(0); residual=residual_function(problem,layout,context;counter=counter)
        checks=get(ENV,"FFNO_BENCHMARK_SKIP_DIRECTIONAL_CHECKS","0")=="1" ? NamedTuple[] :
            directional_checks(residual,problem,layout,initial,context)
        write_rows(joinpath(outdir,"directional_checks.csv"),checks)
        if check_only
            open(joinpath(outdir,"manifest.toml"),"w") do io
                TOML.print(io,Dict("target"=>string(target),"interpolation"=>string(interpolation),
                    "parameters"=>length(x),"provenance"=>provenance))
            end
            println("DIRECTIONAL_CHECK_COMPLETE ",abspath(outdir)); flush(stdout)
            return checks
        end
        if analytic_lm_only
            started=time()
            options=config.solver isa LMSolverOptions ? F._with_options(config.solver;max_iterations=iterations,
                checkpoint_path="",resume=:never) : LMSolverOptions(max_iterations=iterations,objective_tolerance=0.0)
            options=F._with_options(options;
                linear_solver=Symbol(get(ENV,"FFNO_BENCHMARK_LM_LINEAR_SOLVER",string(options.linear_solver))),
                cg_max_iterations=parse(Int,get(ENV,"FFNO_BENCHMARK_CG_ITERATIONS",string(options.cg_max_iterations))))
            if options.linear_solver===:krylov || layout.parameter_count>options.maximum_parameters
                linear=F.coupled_residual_linearization(problem,layout,initial,context)
                v=sin.(1:layout.parameter_count);v./=norm(v)
                w=cos.(1:length(linear.residual));w./=sqrt(F.residual_dot(linear,w,w))
                jv=F.residual_jvp(linear,v);jtw=F.residual_vjp(linear,w)
                lhs=F.residual_dot(linear,jv,w);rhs=dot(v,jtw)
                relative=abs(lhs-rhs)/max(abs(lhs),abs(rhs),1e-12)
                write_rows(joinpath(outdir,"transpose_check.csv"),[(left=lhs,right=rhs,relative_error=relative)])
                relative<=2e-3 || error("real-network matrix-free transpose check failed: $relative")
                println("MATRIX_FREE_TRANSPOSE_OK relative_error=",relative);flush(stdout)
            end
            started=time()
            fit=lm_invert!(problem,layout,context;options,initial=initial)
            write_lm_diagnostics(outdir,fit,layout,context)
            rows=[(method="lm_analytic",objective=fit.state.objective,data=fit.state.data_term,
                regularization=fit.state.regularization_term,forward_evaluations=fit.state.forward_evaluations,
                seconds=time()-started,termination=string(fit.state.termination))]
            write_rows(joinpath(outdir,"comparison.csv"),rows)
            open(joinpath(outdir,"manifest.toml"),"w") do io
                TOML.print(io,Dict("target"=>string(target),"parameters"=>length(x),"iterations"=>iterations,
                    "jacobian"=>(fit.state.linear_solver===:krylov ? "analytic_matrix_free" : "analytic_adjoint"),
                    "linear_solver"=>string(fit.state.linear_solver),"active_data_residuals"=>problem.active_residual_count,
                    "initial_scaled_controls"=>x,"target_scaled_controls"=>target_x,
                    "final_scaled_controls"=>scaled_parameters(layout,fit.state.parameters),"provenance"=>provenance))
            end
            println("ANALYTIC_LM_COMPLETE ",abspath(outdir)); flush(stdout)
            return rows
        end
        rows=NamedTuple[]
        for mode in (:none,:gauss_newton_diagonal)
            started=time()
            options=LBFGSSolverOptions(max_iterations=iterations,objective_tolerance=0.0,
                gradient_tolerance=1e-7,preconditioner=mode,preconditioner_min_probes=4,
                preconditioner_max_probes=4,preconditioner_max_step=1.0)
            fit=lbfgs_invert!(problem,layout,HybridAdjointObjectiveGradient(),context;initial=initial,options=options)
            push!(rows,(method=string(mode),objective=fit.state.objective,data=fit.state.data_term,
                regularization=fit.state.regularization_term,forward_evaluations=fit.state.forward_evaluations,
                seconds=time()-started,termination=string(fit.state.termination)))
            write_lbfgs_diagnostics(joinpath(outdir,string(mode)),fit,layout,context)
            write_rows(joinpath(outdir,"comparison.csv"),rows)
            println("METHOD_COMPLETE ",last(rows)); flush(stdout)
        end
        before=counter[]; started=time()
        lm=global_lm(residual,x,lower,upper;iterations=iterations,step=step)
        final=evaluate_objective!(problem,layout,F._physical_from_scaled(layout,lm.x),context)
        push!(rows,(method="global_lm",objective=lm.objective,data=final.components.data,
            regularization=final.components.regularization,forward_evaluations=counter[]-before,
            seconds=time()-started,termination="reference_budget"))
        write_rows(joinpath(outdir,"global_lm_history.csv"),lm.history)
        write_rows(joinpath(outdir,"comparison.csv"),rows)
        open(joinpath(outdir,"manifest.toml"),"w") do io
            TOML.print(io,Dict("target"=>string(target),"parameters"=>length(x),"iterations"=>iterations,
                "fd_step"=>step,"initial_scaled_controls"=>x,"target_scaled_controls"=>target_x,
                "interpolation"=>string(interpolation),
                "lm_scaled_controls"=>lm.x,"initial_jacobian_singular_values"=>lm.singular_values,
                "provenance"=>provenance))
        end
        println("COMPARISON_COMPLETE ",abspath(outdir))
        rows
    finally
        model===nothing || close_model_resources!(model.populations,model.equilibrium,context)
        finalize_parallel!(context)
    end
end
end

if abspath(PROGRAM_FILE)==@__FILE__
    length(ARGS) in 4:6 || error("usage: compare_global_solvers.jl CONFIG FACTORY OUTDIR self|observations [ITERATIONS] [FD_STEP]")
    using FFNOInversion
    config_path=abspath(ARGS[1]); factory_path=abspath(ARGS[2]); output_path=abspath(ARGS[3])
    cd(get(ENV,"FFNOML_RUN_DIR",dirname(config_path)))
    config=F.load_expanded_config(config_path); include(factory_path)
    GlobalSolverComparison.run_comparison(config,FFNO_INVERSION_FACTORY,output_path;target=Symbol(ARGS[4]),
        iterations=length(ARGS)>=5 ? parse(Int,ARGS[5]) : 5,step=length(ARGS)>=6 ? parse(Float64,ARGS[6]) : 1e-2,
        interpolation=Symbol(get(ENV,"FFNO_BENCHMARK_NODE_INTERPOLATION","configured")),
        check_only=get(ENV,"FFNO_BENCHMARK_CHECK_ONLY","0")=="1",
        analytic_lm_only=get(ENV,"FFNO_BENCHMARK_ANALYTIC_LM_ONLY","0")=="1",
        active_samples=parse(Int,get(ENV,"FFNO_BENCHMARK_ACTIVE_SAMPLES","0")),
        provenance=Dict("config"=>config_path,"factory"=>factory_path,
            "config_sha256"=>bytes2hex(open(GlobalSolverComparison.SHA.sha256,config_path)),
            "factory_sha256"=>bytes2hex(open(GlobalSolverComparison.SHA.sha256,factory_path))))
end
