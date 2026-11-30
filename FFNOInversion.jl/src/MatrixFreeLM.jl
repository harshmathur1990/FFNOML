"""Dot product for replicated controls: root decides, without an erroneous MPI sum over copies."""
_control_dot(a,b,context)=mpi_broadcast(isroot(context) ? dot(a,b) : nothing,context)

"""Preconditioned CG on a fixed free subspace, returning a usable truncated step at its work limit."""
function lm_pcg(action,rhs,diagonal,context;relative_tolerance=0.1,max_iterations=20,stop=()->:none)
    x=zeros(eltype(rhs),length(rhs));r=copy(rhs);z=r./diagonal;p=copy(z)
    rr=_control_dot(r,r,context);initial=sqrt(rr)
    initial==0 && return (step=x,iterations=0,relative_residual=0.0,reason=:tolerance)
    rz=_control_dot(r,z,context)
    for iteration in 1:max_iterations
        reason=stop();reason===:none || return (step=x,iterations=iteration-1,relative_residual=sqrt(rr)/initial,reason=reason)
        ap=action(p);denominator=_control_dot(p,ap,context)
        isfinite(denominator) && denominator>0 || return (step=x,iterations=iteration-1,
            relative_residual=sqrt(rr)/initial,reason=:nonpositive_curvature)
        alpha=rz/denominator
        x.+=alpha.*p;r.-=alpha.*ap
        rr=_control_dot(r,r,context);relative=sqrt(rr)/initial
        isfinite(relative) || return (step=x,iterations=iteration,relative_residual=relative,reason=:nonfinite)
        relative<=relative_tolerance && return (step=x,iterations=iteration,relative_residual=relative,reason=:tolerance)
        z.=r./diagonal;next=_control_dot(r,z,context)
        p.=z.+(next/rz).*p;rz=next
    end
    (step=x,iterations=max_iterations,relative_residual=sqrt(rr)/initial,reason=:maximum_iterations)
end

function _coupled_probe_signs(linear,probe)
    problem=linear.problem;tile=problem.distributed.tile;grid=problem.distributed.global_grid
    nx=length(grid.x);ny=length(grid.y);shape=size(problem.workspace.output.data)
    stream=_splitmix64(UInt64(probe));data=zeros(shape)
    for I in CartesianIndices(data)
        l,s,x,y=Tuple(I);gx=first(tile.xrange)+x-1;gy=first(tile.yrange)+y-1
        index=l+shape[1]*((s-1)+shape[2]*((gx-1)+nx*(gy-1)))
        data[I]=_splitmix64(stream⊻UInt64(index))>>63==1 ? 1.0 : -1.0
    end
    values=vec(data)
    for (number,block) in enumerate(linear.regularization)
        signs=zeros(block.shape);salt=_splitmix64(UInt64(number)<<32)
        for I in CartesianIndices(signs)
            k,x,y=Tuple(I);gx=first(tile.xrange)+x-1;gy=first(tile.yrange)+y-1
            index=k+block.shape[1]*((gx-1)+nx*(gy-1))
            signs[I]=_splitmix64(stream⊻salt⊻UInt64(index))>>63==1 ? 1.0 : -1.0
        end
        append!(values,vec(signs))
    end
    values
end

function matrix_free_lm_invert!(problem,layout::ControlMapLayout{T},context;
        initial=initial_parameters(layout),options=LMSolverOptions(linear_solver=:krylov),restart=false,iterate=true,
        manifest=problem.model.capabilities) where T
    _validate(options);common=_lm_common(options);lower,upper=_scaled_bounds(layout)
    require_analytic_jacobian(problem)
    set_equilibrium_record!(problem.model.equilibrium,true)
    problem.prepared_initial_available[]=false
    supports_equilibrium_tangent(problem.model.equilibrium) || throw(ArgumentError("Krylov LM requires an analytic equilibrium tangent"))
    iterate || restart || throw(ArgumentError("LM finish requires a checkpoint"))
    _log_section(context,restart ? "Restart matrix-free LM" : "Matrix-free LM iteration 0")
    state,current=if restart
        saved=_restore_lm(options,layout,manifest,context,problem)
        saved.linear_solver===:krylov || throw(ArgumentError("LM checkpoint uses a different linear solver"))
        evaluated=evaluate_objective!(problem,layout,saved.parameters,context)
        isapprox(evaluated.components.total,saved.objective;rtol=1e-10,atol=1e-12) || error("matrix-free LM restart objective differs")
        saved,evaluated
    else
        parameters=mpi_broadcast(isroot(context) ? project_parameters!(T.(initial),layout) : nothing,context)
        evaluated=evaluate_objective!(problem,layout,parameters,context)
        isfinite(evaluated.components.total) || throw(ArgumentError("initial LM atmosphere is infeasible"))
        LMSolverState(v"1.0.0",0,1,0,0,0,:krylov,parameters,zeros(T,layout.parameter_count),
            T(evaluated.components.total),T(evaluated.components.data),T(evaluated.components.regularization),
            T(options.initial_damping),0,LMIterationRecord{T}[],false,:running),evaluated
    end
    state.iteration<=options.max_iterations || throw(ArgumentError("checkpoint iteration exceeds max_iterations"))
    _log_line(context,"LM backend=krylov iteration=$(state.iteration) total=$(state.objective) data=$(state.data_term) regularization=$(state.regularization_term)")
    if !iterate
        state.termination===:running && (state.termination=:incomplete_checkpoint)
        _end_log_section();return LMInversionResult(state,current)
    end
    state.converged || (state.termination=:running);longest=0.0
    for iteration in (state.converged ? (1:0) : state.iteration+1:options.max_iterations)
        reason=_soft_stop(common,longest,context)
        if reason!==:none || state.forward_evaluations>=options.maximum_forward_evaluations
            state.termination=reason!==:none ? reason : :maximum_forward_evaluations;break
        end
        _log_section(context,"Matrix-free LM iteration $iteration");started=time()
        linear=coupled_residual_linearization(problem,layout,state.parameters,context)
        state.forward_evaluations+=1;state.jacobian_evaluations+=1;current=linear.evaluation
        x=scaled_parameters(layout,state.parameters)
        gradient=2 .*residual_vjp(linear,linear.residual);state.adjoint_evaluations+=1;state.gradient=T.(gradient)
        pg=mpi_broadcast(isroot(context) ? norm(_projected_gradient(x,gradient,lower,upper),Inf) : nothing,context)
        _log_line(context,"LM backend=krylov objective=$(state.objective) projected_gradient=$pg controls=$(length(x))")
        if pg<=options.gradient_tolerance
            state.converged=true;state.termination=:gradient_tolerance;break
        end
        stop=()->_soft_stop(common,max(longest,time()-started),context)
        diagonal=options.curvature_probes==0 ? ones(T,length(x)) : zeros(T,length(x))
        for probe in 1:options.curvature_probes
            reason=stop()
            if reason!==:none;state.termination=reason;break;end
            value=residual_vjp(linear,_coupled_probe_signs(linear,probe));state.adjoint_evaluations+=1
            diagonal.+=2 .*value.^2 ./options.curvature_probes
        end
        state.termination===:running || break
        floor=max(maximum(diagonal)*options.damping_floor,eps(T));diagonal.=max.(diagonal,floor)
        active=_active_bounds(x,gradient,lower,upper,0.0);rhs=-gradient;rhs[active].=0
        accepted=false;previous=state.objective;dirty=false
        for trial in 1:options.maximum_damping_trials
            reason=stop()
            if reason!==:none || state.forward_evaluations>=options.maximum_forward_evaluations
                state.termination=reason!==:none ? reason : :maximum_forward_evaluations;break
            end
            if dirty
                linear=coupled_residual_linearization(problem,layout,state.parameters,context)
                state.forward_evaluations+=1;dirty=false
                if state.forward_evaluations>=options.maximum_forward_evaluations
                    state.termination=:maximum_forward_evaluations;break
                end
            end
            function normal(direction)
                v=copy(direction);v[active].=0
                jv=residual_jvp(linear,v);state.jvp_evaluations+=1
                result=2 .*residual_vjp(linear,jv);state.adjoint_evaluations+=1
                result.+=state.damping.*diagonal.*v;result[active].=0;result
            end
            cg=lm_pcg(normal,rhs,(1+state.damping).*diagonal,context;
                relative_tolerance=options.cg_relative_tolerance,max_iterations=options.cg_max_iterations,stop=stop)
            _log_line(context,"LM cg_iterations=$(cg.iterations) relative_residual=$(cg.relative_residual) reason=$(cg.reason) damping=$(state.damping)")
            if cg.reason in (:walltime,:stop_requested)
                state.termination=cg.reason;break
            elseif cg.reason in (:nonpositive_curvature,:nonfinite)
                state.damping=min(T(options.maximum_damping),4state.damping);continue
            end
            direction=mpi_broadcast(isroot(context) ? _limit_direction!(cg.step,1.,options.maximum_scaled_step) : nothing,context)
            candidate=clamp.(x.+direction,lower,upper);delta=candidate.-x;step=norm(delta,Inf)
            if step<=options.step_tolerance;state.termination=:step_tolerance;break;end
            jdelta=residual_jvp(linear,delta);state.jvp_evaluations+=1
            predicted=-_control_dot(gradient,delta,context)-residual_dot(linear,jdelta,jdelta)
            parameters=_physical_from_scaled(layout,candidate)
            evaluated=predicted>0 ? evaluate_objective!(problem,layout,parameters,context) : nothing
            if evaluated!==nothing;state.forward_evaluations+=1;dirty=true;end
            actual=evaluated===nothing ? -T(Inf) : previous-evaluated.components.total
            ratio=predicted>0 ? actual/predicted : -T(Inf)
            accepted=mpi_broadcast(isroot(context) ? isfinite(actual) && actual>0 && ratio>options.acceptance_ratio : nothing,context)
            total=evaluated===nothing ? T(Inf) : T(evaluated.components.total)
            data=evaluated===nothing ? T(Inf) : T(evaluated.components.data)
            reg=evaluated===nothing ? T(Inf) : T(evaluated.components.regularization)
            push!(state.history,LMIterationRecord(iteration,trial,state.forward_evaluations,total,data,reg,state.damping,
                T(predicted),T(actual),T(ratio),T(step),accepted))
            _log_line(context,"LM backend=krylov trial=$trial total=$total data=$data regularization=$reg ratio=$ratio accepted=$accepted")
            if accepted
                state.parameters=parameters;current=evaluated;state.objective=total;state.data_term=data;state.regularization_term=reg
                state.damping=max(T(options.minimum_damping),state.damping*(ratio>0.75 ? T(0.5) : one(T)));break
            end
            state.damping=min(T(options.maximum_damping),4state.damping)
        end
        state.iteration=iteration;longest=max(longest,time()-started)
        if !accepted
            current=evaluate_objective!(problem,layout,state.parameters,context);state.forward_evaluations+=1
            state.termination===:running && (state.termination=:damping_trials_exhausted)
        else
            small=abs(previous-state.objective)<=options.objective_tolerance*max(abs(previous),one(T))
            state.objective_streak=small ? state.objective_streak+1 : 0
            small && state.objective_streak>=options.objective_patience && (state.termination=:objective_tolerance)
        end
        log_memory(context,problem.model.populations)
        iteration%options.checkpoint_every==0 && _lm_checkpoint(options,layout,state,manifest,context,problem)
        state.termination===:running || break
    end
    state.termination===:running && (state.termination=:maximum_iterations)
    _lm_checkpoint(options,layout,state,manifest,context,problem)
    _end_log_section();_log_line(context,"LM backend=krylov done iteration=$(state.iteration) termination=$(state.termination)")
    LMInversionResult(state,current)
end
