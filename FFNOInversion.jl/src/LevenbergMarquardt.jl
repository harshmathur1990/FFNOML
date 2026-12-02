Base.@kwdef struct LMSolverOptions
    linear_solver::Symbol=:auto
    max_iterations::Int=20
    gradient_tolerance::Float64=1e-6
    step_tolerance::Float64=1e-10
    objective_tolerance::Float64=1e-12
    objective_patience::Int=1
    initial_damping::Float64=1e-2
    minimum_damping::Float64=1e-12
    maximum_damping::Float64=1e12
    damping_floor::Float64=1e-3
    acceptance_ratio::Float64=1e-3
    maximum_damping_trials::Int=12
    maximum_scaled_step::Float64=1.0
    maximum_parameters::Int=256
    maximum_jacobian_bytes::Int=1_000_000_000
    cg_max_iterations::Int=20
    cg_relative_tolerance::Float64=0.1
    curvature_probes::Int=2
    preconditioner::Symbol=:block_diagonal
    preconditioner_block_shape::NTuple{3,Int}=(7,7,7) # x, y, native-depth node planes; 0 depth means all
    preconditioner_block_size::Int=2048
    preconditioner_shrinkage::Float64=0.5
    maximum_forward_evaluations::Int=typemax(Int)
    checkpoint_every::Int=1
    checkpoint_path::String=""
    stop_file::String=""
    deadline::Float64=Inf
    walltime_margin::Float64=1.5
    walltime_reserve_seconds::Float64=600.0
    resume::Symbol=:never
end

_lm_common(o::LMSolverOptions)=LBFGSSolverOptions(max_iterations=o.max_iterations,
    gradient_tolerance=o.gradient_tolerance,step_tolerance=o.step_tolerance,
    objective_tolerance=o.objective_tolerance,objective_patience=o.objective_patience,
    maximum_forward_evaluations=o.maximum_forward_evaluations,checkpoint_every=o.checkpoint_every,
    checkpoint_path=o.checkpoint_path,stop_file=o.stop_file,deadline=o.deadline,
    walltime_margin=o.walltime_margin,walltime_reserve_seconds=o.walltime_reserve_seconds,resume=o.resume)
_with_options(o::LMSolverOptions;changes...)=LMSolverOptions(;(n=>getfield(o,n) for n in fieldnames(LMSolverOptions))...,changes...)
_resume_requested(o::LMSolverOptions,context)=_resume_requested(_lm_common(o),context)
function _lm_block_shape(raw)
    (raw isa Tuple || raw isa AbstractVector) && length(raw)==3 &&
        all(v->v isa Integer && !(v isa Bool),raw) || throw(ArgumentError(
        "LM preconditioner_block_shape must be three integers [x, y, depth]"))
    shape=(Int(raw[1]),Int(raw[2]),Int(raw[3]))
    shape[1]>0 && shape[2]>0 && shape[3]>=0 || throw(ArgumentError(
        "LM preconditioner_block_shape needs positive x/y and non-negative depth (0 means all planes)"))
    shape
end
function _validate(o::LMSolverOptions)
    _validate(_lm_common(o))
    o.linear_solver in (:auto,:dense,:krylov) || throw(ArgumentError("LM linear_solver must be auto, dense or krylov"))
    o.preconditioner in (:diagonal,:block_diagonal) || throw(ArgumentError("LM preconditioner must be diagonal or block_diagonal"))
    o.preconditioner_block_size>0 || throw(ArgumentError("LM preconditioner_block_size must be positive"))
    _lm_block_shape(o.preconditioner_block_shape)
    0<=o.preconditioner_shrinkage<1 || throw(ArgumentError("LM preconditioner_shrinkage must be in [0,1)"))
    o.cg_max_iterations>0 && 0<o.cg_relative_tolerance<1 && o.curvature_probes>=0 ||
        throw(ArgumentError("invalid LM Krylov iteration, tolerance or probe options"))
    0<o.minimum_damping<=o.initial_damping<=o.maximum_damping<Inf || throw(ArgumentError("LM damping bounds must be finite, positive and ordered"))
    isfinite(o.damping_floor) && 0<o.damping_floor<=1 || throw(ArgumentError("LM damping_floor must be in (0,1]"))
    0<o.acceptance_ratio<1 || throw(ArgumentError("LM acceptance_ratio must be in (0,1)"))
    o.maximum_damping_trials>0 && o.maximum_parameters>0 && o.maximum_jacobian_bytes>0 ||
        throw(ArgumentError("LM trial, control and memory limits must be positive"))
    isfinite(o.maximum_scaled_step) && o.maximum_scaled_step>0 || throw(ArgumentError("LM maximum_scaled_step must be finite and positive"))
    o
end

struct LMIterationRecord{T}
    iteration::Int
    trial::Int
    forward_evaluations::Int
    total::T
    data::T
    regularization::T
    damping::T
    predicted_decrease::T
    actual_decrease::T
    ratio::T
    step_norm::T
    accepted::Bool
end
mutable struct LMSolverState{T<:AbstractFloat}
    schema_version::VersionNumber
    iteration::Int
    forward_evaluations::Int
    jacobian_evaluations::Int
    adjoint_evaluations::Int
    jvp_evaluations::Int
    linear_solver::Symbol
    parameters::Vector{T}
    gradient::Vector{T}
    objective::T
    data_term::T
    regularization_term::T
    damping::T
    objective_streak::Int
    history::Vector{LMIterationRecord{T}}
    converged::Bool
    termination::Symbol
end
struct LMInversionResult{T,E}
    state::LMSolverState{T}
    evaluation::E
end

function _lm_checkpoint(options,layout,state,manifest,context,problem)
    isempty(options.checkpoint_path) && return
    if isroot(context)
        mkpath(dirname(abspath(options.checkpoint_path)))
        checkpoint!(options.checkpoint_path,(kind=:lm_analytic,schema_version=v"1.0.0",
            layout_signature=_layout_signature(layout),control_mapping=_checkpoint_mapping(problem),state=state);manifest)
    end
    barrier(context)
end
function _restore_lm(options,layout,manifest,context,problem)
    isempty(options.checkpoint_path) && throw(ArgumentError("LM restart requires checkpoint_path"))
    _checkpoint_read_collectively(context) do
        payload=restore_checkpoint(options.checkpoint_path;expected=manifest).state
        payload.kind===:lm_analytic && payload.schema_version==v"1.0.0" || throw(ArgumentError("checkpoint is not an analytic LM state"))
        payload.layout_signature==_layout_signature(layout) || throw(ArgumentError("LM checkpoint control layout differs"))
        _check_checkpoint_mapping(payload,problem)
        payload.state
    end
end

"""Bounded LM using the complete analytic residual Jacobian and one global damping/acceptance decision.

The dense matrix and factorization live on root; every rank participates in each global residual pullback.
This explicit-Jacobian solver is for small control maps, with enforced control/memory limits.
"""
function lm_invert!(problem,layout::ControlMapLayout{T},context;
        initial=initial_parameters(layout),options=LMSolverOptions(),restart=false,iterate=true,
        manifest=problem.model.capabilities) where T
    _validate(options); common=_lm_common(options); lower,upper=_scaled_bounds(layout)
    backend=options.linear_solver===:auto ? (layout.parameter_count>options.maximum_parameters ? :krylov : :dense) : options.linear_solver
    backend===:krylov && return matrix_free_lm_invert!(problem,layout,context;initial,options,restart,iterate,manifest)
    iterate || restart || throw(ArgumentError("LM finish requires a checkpoint"))
    layout.parameter_count<=options.maximum_parameters || throw(ArgumentError("LM control count exceeds maximum_parameters"))
    require_analytic_jacobian(problem)
    set_equilibrium_record!(problem.model.equilibrium,true)
    problem.prepared_initial_available[]=false
    _log_section(context,restart ? "Restart analytic LM" : "LM iteration 0")
    state,current=if restart
        saved=_restore_lm(options,layout,manifest,context,problem)
        saved.linear_solver===:dense || throw(ArgumentError("LM checkpoint uses a different linear solver"))
        evaluated=evaluate_objective!(problem,layout,saved.parameters,context)
        isapprox(evaluated.components.total,saved.objective;rtol=1e-10,atol=1e-12) || error("LM restart objective differs from checkpoint")
        saved,evaluated
    else
        parameters=mpi_broadcast(isroot(context) ? project_parameters!(T.(initial),layout) : nothing,context)
        evaluated=evaluate_objective!(problem,layout,parameters,context)
        isfinite(evaluated.components.total) || throw(ArgumentError("initial LM atmosphere is infeasible"))
        created=LMSolverState(v"1.0.0",0,1,0,0,0,:dense,parameters,zeros(T,layout.parameter_count),
            T(evaluated.components.total),T(evaluated.components.data),T(evaluated.components.regularization),
            T(options.initial_damping),0,LMIterationRecord{T}[],false,:running)
        created,evaluated
    end
    state.iteration<=options.max_iterations || throw(ArgumentError("LM checkpoint iteration exceeds max_iterations"))
    _log_line(context,"LM backend=dense iteration=$(state.iteration) total=$(state.objective) data=$(state.data_term) regularization=$(state.regularization_term)")
    if !iterate
        state.termination===:running && (state.termination=:incomplete_checkpoint)
        _end_log_section(); return LMInversionResult(state,current)
    end
    state.converged || (state.termination=:running)
    streak=state.objective_streak; longest=0.0
    for iteration in (state.converged ? (1:0) : state.iteration+1:options.max_iterations)
        reason=_soft_stop(common,longest,context)
        if reason!==:none || state.forward_evaluations>=options.maximum_forward_evaluations
            state.termination=reason!==:none ? reason : :maximum_forward_evaluations; break
        end
        _log_section(context,"LM iteration $iteration"); started=time(); x=scaled_parameters(layout,state.parameters)
        linear=analytic_residual_jacobian(problem,layout,state.parameters,context;
            maximum_parameters=options.maximum_parameters,maximum_bytes=options.maximum_jacobian_bytes,
            stop=()->_soft_stop(common,max(longest,time()-started),context))
        current=linear.evaluation; state.forward_evaluations+=1; state.adjoint_evaluations+=linear.rows
        if linear.reason!==:complete
            state.termination=linear.reason; break
        end
        state.jacobian_evaluations+=1
        gradient,H,diagonal=_checkpoint_read_collectively(context) do
            J=linear.jacobian; g=2J'linear.residual; h=2J'J
            all(isfinite,h) || error("LM normal matrix is non-finite")
            d=max.(diag(h),max(maximum(diag(h))*options.damping_floor,eps(T)))
            g,h,d
        end
        state.gradient=T.(gradient)
        pg=norm(_projected_gradient(x,gradient,lower,upper),Inf)
        _log_line(context,"LM objective=$(state.objective) projected_gradient=$pg jacobian_rows=$(linear.rows)")
        if pg<=options.gradient_tolerance
            state.converged=true; state.termination=:gradient_tolerance; break
        end
        accepted=false; previous=state.objective
        for trial in 1:options.maximum_damping_trials
            reason=_soft_stop(common,max(longest,time()-started),context)
            if reason!==:none || state.forward_evaluations>=options.maximum_forward_evaluations
                state.termination=reason!==:none ? reason : :maximum_forward_evaluations; break
            end
            candidate,predicted,step=_checkpoint_read_collectively(context) do
                free=findall(.!_active_bounds(x,gradient,lower,upper,0.0))
                direction=zeros(T,length(x))
                direction[free]=-(H[free,free]+state.damping*Diagonal(diagonal[free]))\gradient[free]
                _limit_direction!(direction,1.0,options.maximum_scaled_step)
                next=clamp.(x.+direction,lower,upper); delta=next.-x
                next,-dot(gradient,delta)-dot(delta,H*delta)/2,norm(delta,Inf)
            end
            if step<=options.step_tolerance
                state.termination=:step_tolerance; break
            end
            parameters=_physical_from_scaled(layout,candidate)
            evaluation=predicted>0 ? evaluate_objective!(problem,layout,parameters,context) : nothing
            evaluation===nothing || (state.forward_evaluations+=1)
            actual=evaluation===nothing ? -T(Inf) : previous-evaluation.components.total
            ratio=predicted>0 ? actual/predicted : -T(Inf)
            accepted=mpi_broadcast(isroot(context) ? isfinite(actual) && actual>0 && ratio>options.acceptance_ratio : nothing,context)
            total=evaluation===nothing ? T(Inf) : T(evaluation.components.total)
            data=evaluation===nothing ? T(Inf) : T(evaluation.components.data)
            reg=evaluation===nothing ? T(Inf) : T(evaluation.components.regularization)
            push!(state.history,LMIterationRecord(iteration,trial,state.forward_evaluations,total,data,reg,
                state.damping,T(predicted),T(actual),T(ratio),T(step),accepted))
            _log_line(context,"LM trial=$trial damping=$(state.damping) total=$total data=$data regularization=$reg predicted=$predicted actual=$actual ratio=$ratio accepted=$accepted")
            if accepted
                state.parameters=parameters; current=evaluation; state.objective=total
                state.data_term=data; state.regularization_term=reg
                state.damping=max(T(options.minimum_damping),state.damping*(ratio>0.75 ? T(0.5) : one(T)))
                break
            end
            state.damping=min(T(options.maximum_damping),4state.damping)
        end
        state.iteration=iteration; longest=max(longest,time()-started)
        if !accepted
            current=evaluate_objective!(problem,layout,state.parameters,context); state.forward_evaluations+=1
            state.termination===:running && (state.termination=:damping_trials_exhausted)
        else
            small=abs(previous-state.objective)<=options.objective_tolerance*max(abs(previous),one(T))
            streak=small ? streak+1 : 0
            state.objective_streak=streak
            streak>=options.objective_patience && small && (state.termination=:objective_tolerance)
        end
        iteration%options.checkpoint_every==0 && _lm_checkpoint(options,layout,state,manifest,context,problem)
        state.termination===:running || break
    end
    state.termination===:running && (state.termination=:maximum_iterations)
    _lm_checkpoint(options,layout,state,manifest,context,problem)
    _end_log_section(); _log_line(context,"LM done iteration=$(state.iteration) termination=$(state.termination) converged=$(state.converged)")
    LMInversionResult(state,current)
end

function write_lm_diagnostics(directory,result::LMInversionResult,layout,context;metadata=Dict())
    isroot(context) || return nothing
    mkpath(directory); state=result.state
    open(joinpath(directory,"summary.toml"),"w") do io
        TOML.print(io,Dict("method"=>"lm","jacobian"=>(state.linear_solver===:krylov ? "analytic_matrix_free" : "analytic_adjoint"),"iteration"=>state.iteration,
            "objective"=>state.objective,"data_term"=>state.data_term,"regularization_term"=>state.regularization_term,
            "forward_evaluations"=>state.forward_evaluations,"jacobian_evaluations"=>state.jacobian_evaluations,
            "adjoint_evaluations"=>state.adjoint_evaluations,"termination"=>string(state.termination),
            "jvp_evaluations"=>state.jvp_evaluations,"linear_solver"=>string(state.linear_solver),
            "converged"=>state.converged,"damping"=>state.damping,"mpi_ranks"=>context.size,
            "controls"=>[Dict("variable"=>string(spec.variable),"shape"=>collect(size(spec.initial)),
                "nodes"=>spec.nodes,"scale"=>spec.scale,"lower"=>spec.lower,"upper"=>spec.upper,
                "final_values"=>state.parameters[range]) for (spec,range) in zip(layout.specs,layout.ranges)],
            "metadata"=>Dict(string(k)=>v for (k,v) in metadata)))
    end
    open(joinpath(directory,"objective_history.csv"),"w") do io
        names=fieldnames(LMIterationRecord{eltype(state.parameters)}); println(io,join(names,','))
        for record in state.history
            println(io,join((getfield(record,n) for n in names),','))
        end
    end
    directory
end
