Base.@kwdef struct LBFGSSolverOptions
    max_iterations::Int=50
    history_length::Int=10
    gradient_tolerance::Float64=1e-6
    step_tolerance::Float64=1e-10
    objective_tolerance::Float64=1e-12
    objective_patience::Int=1                # stop on objective_tolerance only after this many consecutive accepted
                                             # iterations each change the objective by less than it
    initial_step::Float64=1.0
    backtracking_factor::Float64=0.5
    armijo_coefficient::Float64=1e-4
    maximum_line_search_trials::Int=20
    reset_history::Bool=true                 # a failed line search clears the history and retries along the gradient
    active_set_tolerance::Float64=1e-3       # scaled units: a parameter this close to a bound, pushed out, counts as at it
    maximum_forward_evaluations::Int=typemax(Int)
    curvature_tolerance::Float64=1e-10
    checkpoint_every::Int=1
    checkpoint_path::String=""
    # soft stops: both end the run cleanly at an iteration boundary, so the outputs are written
    stop_file::String=""                     # stop when this file exists
    deadline::Float64=Inf                    # unix time by which the outputs must be written (the job's end)
    walltime_margin::Float64=1.5             # stop when less than margin x the longest iteration ...
    walltime_reserve_seconds::Float64=600.0  # ... plus this reserve for the final outputs is left
    resume::Symbol=:never                    # :never, :always, or :if_present (resume when the checkpoint exists)
    # diagonal Gauss-Newton preconditioner (H0 of the two-loop recursion): :none, :gauss_newton_diagonal from
    # curvature probes (curvature_diagonal), averaged over the columns per (variable, node) (:node) or kept per
    # parameter (:parameter), floored at `preconditioner_floor` x its maximum; retained across history resets and
    # recomputed every `preconditioner_refresh` iterations (0: only at the start of a stage). :adaptive starts without it and
    # escalates each time the run stalls (the objective_patience stop, or a line search failed along the gradient):
    # none -> node -> parameter; a stall at parameter ends the run. The stage is kept next to the checkpoint.
    preconditioner::Symbol=:none
    preconditioner_min_probes::Int=2         # the probes are added one at a time until the estimate's relative error
    preconditioner_max_probes::Int=32        # is at most preconditioner_tolerance, or max_probes are drawn
    preconditioner_tolerance::Float64=0.2
    preconditioner_grouping::Symbol=:node
    preconditioner_floor::Float64=1e-3        # bounds the inverse-diagonal ratio, not the physical step ratio
    preconditioner_refresh::Int=0
    preconditioner_max_step::Float64=1.0     # maximum initial projected displacement in scaled controls; Inf disables
end

function _validate(options::LBFGSSolverOptions)
    options.max_iterations>=0 || throw(ArgumentError("max_iterations must be non-negative"))
    options.history_length>0 || throw(ArgumentError("history_length must be positive"))
    options.gradient_tolerance>=0 || throw(ArgumentError("gradient_tolerance must be non-negative"))
    options.step_tolerance>=0 || throw(ArgumentError("step_tolerance must be non-negative"))
    options.objective_tolerance>=0 || throw(ArgumentError("objective_tolerance must be non-negative"))
    options.objective_patience>0 || throw(ArgumentError("objective_patience must be positive"))
    options.initial_step>0 || throw(ArgumentError("initial_step must be positive"))
    0<options.backtracking_factor<1 || throw(ArgumentError("backtracking_factor must be between zero and one"))
    0<options.armijo_coefficient<1 || throw(ArgumentError("armijo_coefficient must be between zero and one"))
    options.maximum_line_search_trials>0 || throw(ArgumentError("maximum_line_search_trials must be positive"))
    options.active_set_tolerance>=0 || throw(ArgumentError("active_set_tolerance must be non-negative"))
    options.maximum_forward_evaluations>0 || throw(ArgumentError("maximum_forward_evaluations must be positive"))
    options.curvature_tolerance>=0 || throw(ArgumentError("curvature_tolerance must be non-negative"))
    options.checkpoint_every>0 || throw(ArgumentError("checkpoint_every must be positive"))
    !isnan(options.deadline) || throw(ArgumentError("deadline must be a unix time or Inf"))
    options.walltime_margin>0 || throw(ArgumentError("walltime_margin must be positive"))
    options.walltime_reserve_seconds>=0 || throw(ArgumentError("walltime_reserve_seconds must be non-negative"))
    options.resume in (:never,:always,:if_present) || throw(ArgumentError("resume must be never, always or if_present"))
    options.resume===:never || !isempty(options.checkpoint_path) || throw(ArgumentError("resume requires checkpoint_path"))
    options.preconditioner in (:none,:gauss_newton_diagonal,:adaptive) || throw(ArgumentError(
        "preconditioner must be none, gauss_newton_diagonal or adaptive"))
    1<=options.preconditioner_min_probes<=options.preconditioner_max_probes || throw(ArgumentError(
        "need 1 <= preconditioner_min_probes <= preconditioner_max_probes"))
    options.preconditioner_tolerance>0 || throw(ArgumentError("preconditioner_tolerance must be positive"))
    options.preconditioner_grouping in (:node,:parameter) || throw(ArgumentError(
        "preconditioner_grouping must be node or parameter"))
    isfinite(options.preconditioner_floor) && 0<options.preconditioner_floor<=1 || throw(ArgumentError(
        "preconditioner_floor must be finite and in (0, 1]"))
    options.preconditioner_refresh>=0 || throw(ArgumentError("preconditioner_refresh must be non-negative"))
    options.preconditioner_max_step>0 || throw(ArgumentError("preconditioner_max_step must be positive"))
    options
end

"""Return a copy of `options` with the given fields replaced."""
_with_options(options::LBFGSSolverOptions;changes...)=
    LBFGSSolverOptions(;(name=>getfield(options,name) for name in fieldnames(LBFGSSolverOptions))...,changes...)

"""Whether to resume from the checkpoint; collective, decided on rank 0."""
function _resume_requested(options::LBFGSSolverOptions,context)
    options.resume===:always && return true
    options.resume===:never && return false
    mpi_broadcast(isroot(context) ? isfile(options.checkpoint_path) : nothing,context)
end

"""Rank 0's soft-stop verdict before an iteration: `:stop_requested`, `:walltime`, or `:none`; collective."""
function _soft_stop(options::LBFGSSolverOptions,longest_iteration,context)
    mpi_broadcast(if isroot(context)
        if !isempty(options.stop_file) && isfile(options.stop_file)
            :stop_requested
        elseif time()+options.walltime_margin*longest_iteration+options.walltime_reserve_seconds>options.deadline
            :walltime
        else
            :none
        end
    else
        nothing
    end,context)
end

struct LBFGSIterationRecord{T<:AbstractFloat}
    iteration::Int
    forward_evaluations::Int
    total::T
    data::T
    regularization::T
    projected_gradient_norm::T
    accepted_step::T
    line_search_trials::Int
    rejected_trials::Int
    accepted::Bool
end

mutable struct LBFGSSolverState{T<:AbstractFloat}
    schema_version::VersionNumber
    iteration::Int
    forward_evaluations::Int
    parameters::Vector{T}
    gradient::Vector{T}
    objective::T
    data_term::T
    regularization_term::T
    s_history::Vector{Vector{T}}
    y_history::Vector{Vector{T}}
    history::Vector{LBFGSIterationRecord{T}}
    converged::Bool
    termination::Symbol
end

"""Consecutive accepted iterations, counted back from the last record, that changed the objective by at most
`tolerance` x max(|objective|, 1); a record of a failed line search ends the count. A restart continues it from here."""
function _objective_streak(history,tolerance)
    streak=0
    for i in length(history):-1:2
        current,previous=history[i],history[i-1]
        current.accepted && previous.accepted || break
        abs(previous.total-current.total)<=tolerance*max(abs(previous.total),one(previous.total)) || break
        streak+=1
    end
    streak
end

struct LBFGSInversionResult{T<:AbstractFloat,E}
    state::LBFGSSolverState{T}
    evaluation::E
end

function _save_lbfgs_checkpoint(path,layout,state,manifest,history_length,context,problem)
    isempty(path) && return nothing
    if isroot(context)
        mkpath(dirname(abspath(path)))
        checkpoint!(path,(kind=:phase6_lbfgs,layout_signature=_layout_signature(problem,layout),
            control_mapping=_checkpoint_mapping(problem),history_length=history_length,state=state,
            equilibrium_state=_checkpoint_equilibrium_state(problem));manifest=manifest)
    end
    barrier(context); path
end

function _restore_lbfgs_checkpoint(path,layout,manifest,history_length,context,problem)
    isempty(path) && throw(ArgumentError("restart requires checkpoint_path"))
    payload=_checkpoint_read_collectively(context) do
        restored=restore_checkpoint(path;expected=manifest); state_payload=restored.state
        _check_checkpoint_mapping(state_payload,problem)
        state_payload.kind===:phase6_lbfgs || throw(ArgumentError("checkpoint is not a Phase 6 L-BFGS state"))
        _same_layout(state_payload.layout_signature,layout,problem) || throw(ArgumentError(
            "checkpoint control-map layout differs from requested layout"))
        state_payload.history_length==history_length || throw(ArgumentError(
            "checkpoint L-BFGS history length differs from requested solver"))
        state_payload
    end
    _restore_checkpoint_equilibrium!(problem,payload,context)
    payload.state
end

function _projected_gradient(x,g,lower,upper)
    projected=copy(g)
    for i in eachindex(projected)
        tolerance=eps(eltype(x))*max(abs(x[i]),abs(lower[i]),abs(upper[i]),one(eltype(x)))*20
        if (x[i]<=lower[i]+tolerance && g[i]>0) || (x[i]>=upper[i]-tolerance && g[i]<0)
            projected[i]=zero(eltype(projected))
        end
    end
    projected
end

"""Diagonal of the Gauss-Newton Hessian of the data term, 2/N JᵀJ in scaled units, by Hutchinson's estimator
diag JᵀJ = E[(Jᵀz)²] over Rademacher probes z (each one forward model and one adjoint at `parameters`). The probes are
drawn one at a time; after each, from `min_probes` on, the estimate's relative standard error is measured (from the
spread of the probes' squares) and the probing stops once it is at most `tolerance`, or after `max_probes`. With
`grouping = :node` the estimate, and its error, is the mean over the columns of each (variable, node) and the error is
the largest over those; with `:parameter` each parameter keeps its own and the error is the 90th percentile over the
parameters. The regularization's approximate curvature is added (`regularization_curvature`; without it a parameter the data
barely see, but the regularization holds, looked free and took huge steps). Then the diagonal is floored at `floor` x
its largest entry, bounding the inverse-diagonal ratio. `report(k, error)` is called after each probe. An optional
collective `stop()` callback returns a reason other than `:none` to stop probing between calls. The workspace is
left at `parameters`. Returns the floored diagonal, raw data/regularization diagonals, probe count/error and reason.
With no completed probe the diagonal is `nothing`."""
function curvature_diagonal(backend::AbstractObjectiveGradient,problem::DistributedInversionProblem,
        layout::ControlMapLayout{T},parameters,context;min_probes::Integer=2,max_probes::Integer=32,
        tolerance::Real=0.2,grouping::Symbol=:node,floor::Real=1e-3,first_probe::Integer=1,report=nothing,
        regularization::Bool=true,regularization_probes::Integer=64,stop=()->:none) where T
    1<=min_probes<=max_probes || throw(ArgumentError("need 1 <= min_probes <= max_probes"))
    grouping in (:node,:parameter) || throw(ArgumentError("grouping must be node or parameter"))
    isfinite(floor) && 0<floor<=1 || throw(ArgumentError("floor must be finite and in (0, 1]"))
    groups=grouping===:node ? [range[node:length(spec.nodes):end] for (spec,range) in zip(layout.specs,layout.ranges)
        for node in 1:length(spec.nodes)] : nothing
    # running sums of the probes' squares a = (Jᵀz)² and of a², per parameter (:parameter) or per group mean (:node)
    n=groups===nothing ? layout.parameter_count : length(groups)
    s1=zeros(Float64,layout.parameter_count); g1=zeros(Float64,n); g2=zeros(Float64,n)
    probes=0; error=Inf; reason=:maximum_probes
    for k in 1:max_probes
        stopped=stop()
        if stopped!==:none
            reason=stopped; break
        end
        v=objective_gradient!(backend,problem,layout,parameters,context;probe=first_probe+k-1).gradient
        all(isfinite,v) || throw(ArgumentError("curvature probe produced a non-finite derivative"))
        a=Float64.(v).^2; s1.+=a; probes=k
        x=groups===nothing ? a : [sum(a[g])/length(g) for g in groups]
        g1.+=x; g2.+=x.^2
        error=k<2 ? Inf : _relative_standard_error(g1,g2,k,groups===nothing ? 0.9 : 1.0)
        report===nothing || report(k,error)
        if k>=min_probes && error<=tolerance
            reason=:tolerance; break
        end
    end
    probes==0 && return (diagonal=nothing,data=nothing,regularization=nothing,raw=nothing,
        probes=0,error=error,reason=reason)
    data=T.(s1.*(2/(problem.active_residual_count*probes)))
    reg=regularization ? regularization_curvature(problem,layout,parameters,context;probes=regularization_probes) : zeros(T,length(data))
    if groups!==nothing
        for g in groups
            data[g].=sum(data[g])/length(g)
            reg[g].=sum(reg[g])/length(g)
        end
    end
    d=data.+reg
    all(isfinite,d) || throw(ArgumentError("curvature diagonal is non-finite"))
    largest=maximum(d)
    largest>0 || throw(ErrorException("the curvature probes found no sensitivity of the data to the controls"))
    (diagonal=max.(d,T(floor)*largest),data=data,regularization=reg,raw=d,probes=probes,error=error,reason=reason)
end

"""Rademacher signs ±1 over the `n` controls, k-th probe: the same on every rank (the controls are replicated)."""
_control_signs(::Type{T},n,probe) where T=
    [_splitmix64(_splitmix64(UInt64(probe)⊻0x5ca1ab1e)⊻UInt64(i))>>63==1 ? one(T) : -one(T) for i in 1:n]

"""Gradient of the regularization alone with respect to the scaled controls, through the control maps (the fields
set from `parameters`; pgas and the other derived fields held). Collective."""
function _regularization_gradient(problem,layout::ControlMapLayout{T},parameters,context) where T
    apply_control_maps!(problem,layout,parameters)
    bar=AtmosphereCotangent(problem.distributed.local_atmosphere)
    distributed_regularization_vjp!(bar,problem.distributed,problem.regularization,problem.dx_m,problem.dy_m,context;
        work=_regularization_work(problem,context))
    gradient=zeros(T,layout.parameter_count)
    for spec in layout.specs
        cotangent=_masked_control_bar(bar,spec,problem,layout,parameters)
        accumulate_control_vjp!(gradient,layout,spec.variable,cotangent,problem.distributed,context;parameters)
    end
    gradient
end

"""Diagonal of the regularization's Hessian in scaled controls, by Hutchinson: E[z ∘ H z], H z from the difference of
the regularization gradient at x ± ε z. Quadratic field penalties are not generally quadratic in Hermite controls.
This is a local finite-difference approximation; negative estimates are clipped for a positive diagonal metric.
Collective; the control fields are restored even if a gradient evaluation fails."""
function regularization_curvature(problem,layout::ControlMapLayout{T},parameters,context;probes::Integer=64,
        step::Real=1e-3) where T
    probes>0 && isfinite(step) && step>0 || throw(ArgumentError("regularization probes and step must be positive"))
    x=scaled_parameters(layout,parameters); d=zeros(T,layout.parameter_count)
    try
        for k in 1:probes
            z=_control_signs(T,layout.parameter_count,k)
            plus=_regularization_gradient(problem,layout,_physical_from_scaled(layout,x.+T(step).*z),context)
            minus=_regularization_gradient(problem,layout,_physical_from_scaled(layout,x.-T(step).*z),context)
            d.+=z.*(plus.-minus)./(2*T(step))
        end
    finally
        apply_control_maps!(problem,layout,parameters)
    end
    max.(d./probes,zero(T))
end

"""Relative standard error of the mean of k samples per entry (sums `s1`, `s2` of the samples and their squares), over
the entries with a positive mean: its `q` quantile (1: the largest)."""
function _relative_standard_error(s1,s2,k,q)
    errors=Float64[]
    for i in eachindex(s1)
        mean=s1[i]/k; mean>0 || continue
        variance=max(s2[i]-k*mean^2,0.0)/(k-1)
        push!(errors,sqrt(variance/k)/mean)
    end
    isempty(errors) && return Inf
    q>=1 ? maximum(errors) : sort(errors)[clamp(ceil(Int,q*length(errors)),1,length(errors))]
end

"""One log line per control variable: log10 of the (variable, node) curvature, node by node (the spread is the
conditioning the preconditioner removes)."""
function _log_curvature(context,layout,d,seconds,probes;kind="")
    parts=String[]
    for (spec,range) in zip(layout.specs,layout.ranges)
        n=length(spec.nodes); g=[sum(d[range[node:n:end]])/length(range[node:n:end]) for node in 1:n]
        push!(parts,"$(spec.variable)=["*join(string.(round.(log10.(g);digits=1)),",")*"]")
    end
    _lbfgs_progress(context,"preconditioner probes=$probes seconds=$(round(seconds;digits=1)) "*
        "log10 $(kind)curvature per node: "*join(parts," "))
end

function _lbfgs_direction(gradient,s_history,y_history,inverse_diagonal=nothing)
    q=copy(gradient); count=length(s_history); alpha=zeros(eltype(q),count); rho=similar(alpha)
    for i in count:-1:1
        curvature=dot(y_history[i],s_history[i])
        curvature>0 || throw(ErrorException("L-BFGS history has non-positive curvature"))
        rho[i]=inv(curvature); alpha[i]=rho[i]*dot(s_history[i],q)
        q.-=alpha[i].*y_history[i]
    end
    # H0: the identity scaled by sᵀy/yᵀy, or the inverse curvature diagonal D⁻¹ scaled by sᵀy/yᵀD⁻¹y
    if inverse_diagonal===nothing
        r=count==0 ? q : (dot(s_history[end],y_history[end])/dot(y_history[end],y_history[end])).*q
    else
        r=inverse_diagonal.*q
        count==0 || (r.*=dot(s_history[end],y_history[end])/dot(y_history[end],inverse_diagonal.*y_history[end]))
    end
    for i in 1:count
        beta=rho[i]*dot(y_history[i],r)
        r.+=s_history[i].*(alpha[i]-beta)
    end
    -r
end

"""Bertsekas' ε-active set: the parameters within ε = min(`tolerance`, ‖x − P(x − g)‖∞) of a bound with the gradient
pushing them out. The direction holds them at that bound (−g, which the projection clips there), so that a parameter
a hair above its bound does not cut every step to that hair."""
function _active_bounds(x,g,lower,upper,tolerance)
    e=min(tolerance,norm(x.-clamp.(x.-g,lower,upper),Inf))
    [(x[i]-lower[i]<=e && g[i]>0) || (upper[i]-x[i]<=e && g[i]<0) for i in eachindex(x)]
end

function _feasible_direction!(direction,x,lower,upper)
    for i in eachindex(direction)
        if (x[i]<=lower[i] && direction[i]<0) || (x[i]>=upper[i] && direction[i]>0)
            direction[i]=zero(eltype(direction))
        end
    end
    direction
end

function _append_history!(state,s,y,options)
    curvature=dot(s,y)
    threshold=options.curvature_tolerance*max(norm(s)*norm(y),eps(eltype(s)))
    curvature>threshold || return false
    push!(state.s_history,copy(s)); push!(state.y_history,copy(y))
    if length(state.s_history)>options.history_length
        popfirst!(state.s_history); popfirst!(state.y_history)
    end
    true
end

"""Scale one entire direction, preserving its relative components, to respect the initial trial-step budget."""
function _limit_direction!(direction,initial_step,maximum_step)
    magnitude=norm(direction,Inf)
    isfinite(magnitude) || throw(ArgumentError("search direction is non-finite"))
    if magnitude>0 && magnitude>maximum_step/initial_step
        direction.*=(maximum_step/initial_step)/magnitude
    end
    direction
end

"""Armijo uses the actual displacement after projection; a non-descent displacement cannot be accepted."""
function _projected_armijo(objective,trial_objective,gradient,delta,coefficient)
    prediction=dot(gradient,delta)
    isfinite(prediction) && prediction<0 && isfinite(trial_objective) &&
        trial_objective<=objective+coefficient*prediction
end

"""Bound-aware displacement diagnostic in the explicitly chosen unit metric (not a domain-normalized KKT test)."""
_gradient_mapping(x,g,lower,upper)=x.-clamp.(x.-g,lower,upper)

function _log_solver_step(context,layout,x,next_x,previous_gradient,gradient,lower,upper,previous_objective,objective)
    isroot(context) || return nothing
    delta=next_x.-x
    _lbfgs_progress(context,"step slope=$(dot(previous_gradient,delta)) actual_decrease=$(previous_objective-objective) "*
        "gradient_mapping=$(norm(_gradient_mapping(next_x,gradient,lower,upper),Inf))")
    for (spec,range) in zip(layout.specs,layout.ranges)
        change=delta[range].*spec.scale
        _lbfgs_progress(context,"control=$(spec.variable) scaled_gradient_inf=$(norm(gradient[range],Inf)) "*
            "physical_step_max=$(norm(change,Inf)) physical_step_rms=$(sqrt(sum(abs2,change)/length(change))) "*
            "bound_fraction=$(count(i->next_x[i]<=lower[i] || next_x[i]>=upper[i],range)/length(range))")
    end
    nothing
end

"""One backtracking line search from `x`: along the L-BFGS direction, or along the projected gradient when the history
is empty or gives no descent. `status` is `:accepted`, `:failed`, or `:step_tolerance` (the direction is negligible);
`from_history` says whether the direction came from the L-BFGS history."""
function _lbfgs_line_search(problem,layout,state,current,x,projected,lower,upper,options,context;
        inverse_diagonal=nothing,gradient_only::Bool=false,limit_step::Bool=false)
    T=eltype(x)
    direction,from_history=mpi_broadcast(if isroot(context)
        active=_active_bounds(x,projected,lower,upper,options.active_set_tolerance)
        free=copy(projected); free[active].=zero(T)
        proposed=gradient_only ? -free : _lbfgs_direction(free,state.s_history,state.y_history,inverse_diagonal)
        proposed[active].=-projected[active]
        _feasible_direction!(proposed,x,lower,upper)
        descent=dot(projected,proposed)<0
        fallback=-projected
        descent || (proposed.=fallback; _feasible_direction!(proposed,x,lower,upper))
        (inverse_diagonal!==nothing || limit_step) &&
            _limit_direction!(proposed,options.initial_step,options.preconditioner_max_step)
        (proposed,!gradient_only && descent && !isempty(state.s_history))
    else
        nothing
    end,context)
    norm(direction,Inf)<=options.step_tolerance && return (status=:step_tolerance,from_history=from_history,
        step=zero(T),trials=0,rejected=0,parameters=state.parameters,evaluation=current,x=x)
    trials=0; rejected=0; step=T(options.initial_step)
    for line_trial in 1:options.maximum_line_search_trials
        state.forward_evaluations>=options.maximum_forward_evaluations && break
        candidate_x=clamp.(x.+step.*direction,lower,upper); delta=candidate_x.-x
        norm(delta,Inf)>options.step_tolerance || break
        # Projection can remove the components that made the original direction descend. Do not run an expensive
        # forward model, or permit objective increase in Armijo, for such a displacement.
        projected_descent=mpi_broadcast(isroot(context) ? dot(state.gradient,delta)<0 : nothing,context)
        if !projected_descent
            rejected+=1; trials=line_trial; step*=T(options.backtracking_factor)
            continue
        end
        candidate_parameters=mpi_broadcast(isroot(context) ?
            _physical_from_scaled(layout,candidate_x) : nothing,context)
        evaluation=evaluate_objective!(problem,layout,candidate_parameters,context)
        state.forward_evaluations+=1; trials=line_trial
        decision=mpi_broadcast(isroot(context) ?
            _projected_armijo(state.objective,evaluation.components.total,state.gradient,delta,options.armijo_coefficient) :
            nothing,context)
        decision && return (status=:accepted,from_history=from_history,step=step,trials=trials,rejected=rejected,
            parameters=candidate_parameters,evaluation=evaluation,x=candidate_x)
        rejected+=1; step*=T(options.backtracking_factor)
    end
    (status=:failed,from_history=from_history,step=zero(T),trials=trials,rejected=rejected,
        parameters=state.parameters,evaluation=current,x=x)
end

"""The adaptive preconditioner's stage beside the checkpoint (`<checkpoint>.preconditioner`): :none, :node or
:parameter; :none when there is no file. Collective: rank 0 reads, all ranks get the value."""
function _load_preconditioner_stage(path,context)
    mpi_broadcast(isroot(context) ? (isempty(path) || !isfile(path*".preconditioner") ? :none :
        Symbol(strip(read(path*".preconditioner",String)))) : nothing,context)
end
_save_preconditioner_stage(path,stage,context)=
    (isempty(path) || !isroot(context)) || write(path*".preconditioner",string(stage))

"""Run synchronized bounded limited-memory BFGS on the distributed objective.

Controls and solver history are the only replicated arrays.  Rank 0 forms the
search direction and accepts/rejects trials; all ranks execute every objective
and VJP through the existing hybrid runtime.  Every rejected line-search path
explicitly restores the last accepted atmosphere before returning. When every trial
along the L-BFGS direction fails, the history is cleared and the line search is tried
once more along the projected gradient (`options.reset_history`); the run ends with
`:line_search_failed` only when that also fails.

Before each iteration rank 0 checks the soft stops (`options.stop_file` exists, or
less than `walltime_margin` x the longest iteration plus `walltime_reserve_seconds`
is left before `options.deadline`); either ends the run with termination
`:stop_requested` or `:walltime` and the checkpoint saved. `iterate=false` (with
`restart=true`) only restores the checkpoint, so the caller can write its outputs.
"""
function lbfgs_invert!(problem::DistributedInversionProblem,layout::ControlMapLayout{T},
        gradient_backend::AbstractObjectiveGradient,context::ParallelContext;
        initial=initial_parameters(layout),options::LBFGSSolverOptions=LBFGSSolverOptions(),
        restart::Bool=false,iterate::Bool=true,manifest::CapabilityManifest=problem.model.capabilities) where T
    _validate(options); lower,upper=_scaled_bounds(layout)
    iterate || restart || throw(ArgumentError("iterate=false needs restart=true: there is no checkpoint to finish"))
    started=time()
    # the run log: "Iteration 0" (the first forward model and gradient, or the restart evaluation), then one section
    # per iteration, each with its forward-model and gradient lines, its objective and the memory
    _log_section(context,restart ? "Restart from the checkpoint" : "Iteration 0")
    state,current=if restart
        restored=_restore_lbfgs_checkpoint(options.checkpoint_path,layout,manifest,
            options.history_length,context,problem)
        restored.schema_version==v"1.0.0" || throw(ArgumentError(
            "unsupported L-BFGS checkpoint schema $(restored.schema_version)"))
        evaluation=evaluate_objective!(problem,layout,restored.parameters,context)
        isapprox(evaluation.components.total,restored.objective;rtol=1e-12,atol=1e-12) ||
            throw(ErrorException("restart objective differs from checkpointed objective"))
        (restored,evaluation)
    else
        parameters=mpi_broadcast(isroot(context) ? collect(initial) : nothing,context)
        _check_parameter_length(layout,parameters); project_parameters!(parameters,layout)
        result=objective_gradient!(gradient_backend,problem,layout,parameters,context)
        length(result.gradient)==layout.parameter_count || throw(DimensionMismatch(
            "objective gradient length differs from control layout"))
        created=LBFGSSolverState(v"1.0.0",0,result.forward_evaluations,parameters,
            T.(result.gradient),T(result.evaluation.components.total),T(result.evaluation.components.data),
            T(result.evaluation.components.regularization),Vector{T}[],Vector{T}[],
            LBFGSIterationRecord{T}[],false,:running)
        (created,result.evaluation)
    end
    _check_parameter_length(layout,state.parameters); _check_parameter_length(layout,state.gradient)
    state.iteration<=options.max_iterations || throw(ArgumentError(
        "checkpoint iteration $(state.iteration) exceeds requested max_iterations $(options.max_iterations)"))
    length(state.s_history)==length(state.y_history)<=options.history_length || throw(ArgumentError(
        "invalid L-BFGS checkpoint history"))
    _lbfgs_summary(context,problem,state,state.iteration,lower,upper,layout,time()-started)
    if !iterate
        state.termination===:running && (state.termination=:incomplete_checkpoint)
        _lbfgs_progress(context,"finish from checkpoint iteration=$(state.iteration) termination=$(state.termination)")
        _end_log_section()
        return LBFGSInversionResult(state,current)
    end
    # Older checkpoints marked objective/step stalls as converged. Reassess those flags with the present KKT test.
    if state.termination in (:objective_tolerance,:step_tolerance)
        state.converged=false
    end
    if !state.converged && state.iteration<options.max_iterations
        state.termination=:running
    end
    # An already stationary state needs no expensive curvature probes (and may have an identically zero data Jacobian).
    initial_stop=_soft_stop(options,time()-started,context)
    if initial_stop===:none && norm(_projected_gradient(scaled_parameters(layout,state.parameters),state.gradient,lower,upper),Inf)<=options.gradient_tolerance
        state.converged=true; state.termination=:gradient_tolerance
    end

    # the setup (first gradient, or the restart evaluation) stands in for an iteration until one is timed
    longest_iteration=time()-started
    streak=_objective_streak(state.history,options.objective_tolerance)
    # Keep the metric across history resets. Stage changes and explicit refreshes estimate new curvature.
    probes_drawn=0; preconditioned_at=state.iteration
    # the grouping in use (:none, :node, :parameter): fixed by the options, or the adaptive stage
    stage=options.preconditioner===:gauss_newton_diagonal ? options.preconditioner_grouping :
        options.preconditioner===:adaptive && restart ? _load_preconditioner_stage(options.checkpoint_path,context) : :none
    options.preconditioner===:adaptive && !restart && _save_preconditioner_stage(options.checkpoint_path,stage,context)
    probe_stop=Ref(:none)
    function precondition()
        stage===:none && return nothing
        t=time(); completed=Ref(0)
        estimate=curvature_diagonal(gradient_backend,problem,layout,state.parameters,context;
            min_probes=options.preconditioner_min_probes,max_probes=options.preconditioner_max_probes,
            tolerance=options.preconditioner_tolerance,grouping=stage,
            floor=options.preconditioner_floor,first_probe=probes_drawn+1,
            report=(k,e)->begin
                completed[]=k
                _lbfgs_progress(context,"preconditioner probe=$k relative_error=$(round(e;sigdigits=3)) "*
                    "tolerance=$(options.preconditioner_tolerance)")
            end,
            stop=()->begin
                state.forward_evaluations+completed[]>=options.maximum_forward_evaluations &&
                    return :maximum_forward_evaluations
                _soft_stop(options,max(longest_iteration,(time()-t)/max(completed[],1)),context)
            end)
        probes_drawn+=estimate.probes; state.forward_evaluations+=estimate.probes
        estimate.reason in (:maximum_probes,:tolerance) || (probe_stop[]=estimate.reason)
        _lbfgs_progress(context,"preconditioner stop=$(estimate.reason) probes=$(estimate.probes)")
        estimate.diagonal===nothing && return nothing
        preconditioned_at=state.iteration
        _log_curvature(context,layout,estimate.data,time()-t,estimate.probes;kind="raw data ")
        _log_curvature(context,layout,estimate.regularization,0.0,0;kind="raw regularization ")
        floored=count(estimate.raw.<estimate.diagonal)/length(estimate.diagonal)
        _lbfgs_progress(context,"preconditioner floored_fraction=$floored max_scaled_step=$(options.preconditioner_max_step)")
        _log_curvature(context,layout,estimate.diagonal,time()-t,estimate.probes)
        inv.(estimate.diagonal)
    end
    inverse_diagonal=state.converged || initial_stop!==:none ? nothing : precondition()
    # :adaptive: a stall moves to the next stage (new curvature, history cleared) instead of ending the run
    can_escalate()=options.preconditioner===:adaptive && stage!==:parameter
    function escalate(iteration,reason)
        previous=stage; stage=stage===:none ? :node : :parameter
        _lbfgs_progress(context,"iteration=$iteration stalled ($reason) with preconditioner=$previous: "*
            "switching to the diagonal Gauss-Newton preconditioner, grouping=$stage")
        empty!(state.s_history); empty!(state.y_history)
        _save_preconditioner_stage(options.checkpoint_path,stage,context)
        precondition()
    end
    # a converged checkpoint is finished: resuming it must not iterate again
    for iteration in (state.converged ? (1:0) : (state.iteration+1:options.max_iterations))
        if probe_stop[]!==:none
            state.termination=probe_stop[]; break
        end
        stop=_soft_stop(options,longest_iteration,context)
        if stop!==:none
            state.termination=stop
            _lbfgs_progress(context,"stop reason=$stop before iteration=$iteration longest_iteration_seconds=$(round(longest_iteration;digits=1))")
            break
        end
        _log_section(context,"Iteration $iteration")
        iteration_started=time()
        if state.forward_evaluations>=options.maximum_forward_evaluations
            state.termination=:maximum_forward_evaluations; break
        end
        x=scaled_parameters(layout,state.parameters)
        projected=_projected_gradient(x,state.gradient,lower,upper)
        gradient_norm=norm(projected,Inf)
        if gradient_norm<=options.gradient_tolerance
            state.converged=true; state.termination=:gradient_tolerance; break
        end
        if inverse_diagonal!==nothing && options.preconditioner_refresh>0 &&
                state.iteration-preconditioned_at>=options.preconditioner_refresh
            inverse_diagonal=precondition()
            if probe_stop[]!==:none
                state.termination=probe_stop[]; break
            end
        end
        search=_lbfgs_line_search(problem,layout,state,current,x,projected,lower,upper,options,context;
            inverse_diagonal)
        # a line search that fails along the L-BFGS direction clears the history and is tried once more along the
        # projected gradient; the run stops only when that also fails
        if search.status===:failed && (search.from_history || inverse_diagonal!==nothing) && options.reset_history &&
                state.forward_evaluations<options.maximum_forward_evaluations
            push!(state.history,LBFGSIterationRecord(iteration,state.forward_evaluations,state.objective,
                state.data_term,state.regularization_term,T(gradient_norm),zero(T),search.trials,search.rejected,false))
            _lbfgs_progress(context,"iteration=$iteration line search failed after $(search.trials) trials along the "*
                "L-BFGS direction; history cleared, retrying along the projected gradient")
            empty!(state.s_history); empty!(state.y_history); streak=0
            inverse_diagonal===nothing || _lbfgs_progress(context,
                "iteration=$iteration retaining curvature diagonal; retrying without diagonal scaling")
            search=_lbfgs_line_search(problem,layout,state,current,x,projected,lower,upper,options,context;
                gradient_only=true,limit_step=inverse_diagonal!==nothing)
        end
        if search.status===:step_tolerance
            # A preceding failed history search may have left all mutable workspaces at a rejected trial.
            current=evaluate_objective!(problem,layout,state.parameters,context)
            state.forward_evaluations+=1
            state.converged=false; state.termination=:step_tolerance; break
        end
        accepted=search.status===:accepted; accepted_step=search.step; trials=search.trials; rejected=search.rejected
        trial_parameters=search.parameters; trial_evaluation=search.evaluation; trial_x=search.x

        if !accepted
            # A rejected trial leaves mutable forward workspaces at that trial.
            # Re-evaluate the accepted point before checkpointing or returning.
            current=evaluate_objective!(problem,layout,state.parameters,context)
            state.forward_evaluations+=1; state.iteration=iteration
            state.termination=state.forward_evaluations>=options.maximum_forward_evaluations ?
                :maximum_forward_evaluations : :line_search_failed
            push!(state.history,LBFGSIterationRecord(iteration,state.forward_evaluations,state.objective,
                state.data_term,state.regularization_term,T(gradient_norm),zero(T),trials,rejected,false))
            _lbfgs_progress(context,"iteration=$iteration line search failed after $trials trials ($(state.termination))")
            log_memory(context,problem.model.populations)
            if state.termination===:line_search_failed && can_escalate()
                state.termination=:running; streak=0
                inverse_diagonal=escalate(iteration,"line search failed")
                _save_lbfgs_checkpoint(options.checkpoint_path,layout,state,manifest,options.history_length,context,problem)
                continue
            end
            _save_lbfgs_checkpoint(options.checkpoint_path,layout,state,manifest,options.history_length,context,problem)
            break
        end

        previous_objective=state.objective; previous_gradient=copy(state.gradient)
        gradient_result=objective_gradient!(gradient_backend,problem,layout,trial_parameters,context)
        state.forward_evaluations+=gradient_result.forward_evaluations
        length(gradient_result.gradient)==layout.parameter_count || throw(DimensionMismatch(
            "objective gradient length differs from control layout"))
        isapprox(gradient_result.evaluation.components.total,trial_evaluation.components.total;
            rtol=1e-10,atol=1e-12) || throw(ErrorException(
            "objective changed between accepted trial and gradient pullback"))
        new_gradient=T.(gradient_result.gradient)
        pair_accepted=_append_history!(state,trial_x.-x,new_gradient.-previous_gradient,options)
        _lbfgs_progress(context,"curvature_pair iteration=$iteration curvature_pair_accepted=$pair_accepted "*
            "s_dot_y=$(dot(trial_x.-x,new_gradient.-previous_gradient))")
        state.parameters=collect(trial_parameters); state.gradient=new_gradient
        current=gradient_result.evaluation; state.objective=T(current.components.total)
        state.data_term=T(current.components.data); state.regularization_term=T(current.components.regularization)
        state.iteration=iteration
        projected_new=_projected_gradient(trial_x,state.gradient,lower,upper)
        projected_norm=T(norm(projected_new,Inf))
        push!(state.history,LBFGSIterationRecord(iteration,state.forward_evaluations,state.objective,
            state.data_term,state.regularization_term,projected_norm,accepted_step,trials,rejected,true))
        seconds=time()-iteration_started; longest_iteration=max(longest_iteration,seconds)
        _lbfgs_progress(context,"iteration=$iteration forward_evaluations=$(state.forward_evaluations) "*
            "total=$(state.objective) data=$(state.data_term) regularization=$(state.regularization_term) "*
            "projected_gradient=$projected_norm step=$accepted_step trials=$trials seconds=$(round(seconds;digits=1))")
        _log_solver_step(context,layout,x,trial_x,previous_gradient,new_gradient,lower,upper,previous_objective,state.objective)
        log_memory(context,problem.model.populations)

        parameter_step=norm(trial_x.-x,Inf)
        objective_change=abs(previous_objective-state.objective)
        small_change=objective_change<=options.objective_tolerance*max(abs(previous_objective),one(T))
        streak=small_change ? streak+1 : 0
        if projected_norm<=options.gradient_tolerance
            state.converged=true; state.termination=:gradient_tolerance
        elseif parameter_step<=options.step_tolerance
            state.converged=false; state.termination=:step_tolerance
        elseif small_change && streak>=options.objective_patience && can_escalate()
            streak=0; inverse_diagonal=escalate(iteration,"objective_patience")
        elseif small_change && streak>=options.objective_patience
            state.converged=false; state.termination=:objective_tolerance
        elseif small_change
            _lbfgs_progress(context,"iteration=$iteration objective change below objective_tolerance "*
                "($streak of objective_patience=$(options.objective_patience))")
        end
        if iteration%options.checkpoint_every==0 || state.termination!==:running
            _save_lbfgs_checkpoint(options.checkpoint_path,layout,state,manifest,options.history_length,context,problem)
        end
        state.termination!==:running && break
    end
    if !state.converged && state.termination===:running && state.iteration>=options.max_iterations
        state.termination=:maximum_iterations
    end
    isempty(options.checkpoint_path) ||
        _save_lbfgs_checkpoint(options.checkpoint_path,layout,state,manifest,options.history_length,context,problem)
    _end_log_section()
    _lbfgs_progress(context,"done iteration=$(state.iteration) termination=$(state.termination) converged=$(state.converged)")
    LBFGSInversionResult(state,current)
end

"""The line and memory closing the starting section (iteration 0, or the restored checkpoint's iteration)."""
function _lbfgs_summary(context,problem,state,iteration,lower,upper,layout,seconds)
    projected=norm(_projected_gradient(scaled_parameters(layout,state.parameters),state.gradient,lower,upper),Inf)
    _lbfgs_progress(context,"iteration=$iteration forward_evaluations=$(state.forward_evaluations) "*
        "total=$(state.objective) data=$(state.data_term) regularization=$(state.regularization_term) "*
        "projected_gradient=$projected seconds=$(round(seconds;digits=1))")
    log_memory(context,problem.model.populations)
end

_lbfgs_progress(context,message)=_log_line(context,"LBFGS "*message)

"""Write rank-0 Phase 6 convergence diagnostics without gathering model cubes."""
function write_lbfgs_diagnostics(directory::AbstractString,result::LBFGSInversionResult,
        layout::ControlMapLayout,context::ParallelContext;metadata::AbstractDict=Dict())
    isroot(context) || return nothing
    root=abspath(directory); mkpath(root)
    summary_path=joinpath(root,"summary.toml"); history_path=joinpath(root,"objective_history.csv")
    controls=[Dict{String,Any}("variable"=>string(spec.variable),"shape"=>collect(size(spec.initial)),
        "nodes"=>spec.nodes,"node_kind"=>string(spec.kind),"node_unit"=>vertical_unit(spec.kind),"lower"=>spec.lower,"upper"=>spec.upper,
        "scale"=>spec.scale,"final_values"=>collect(result.state.parameters[range]))
        for (spec,range) in zip(layout.specs,layout.ranges)]
    summary=Dict{String,Any}("schema_version"=>string(result.state.schema_version),
        "method"=>"bounded_lbfgs","iteration"=>result.state.iteration,
        "forward_evaluations"=>result.state.forward_evaluations,"converged"=>result.state.converged,
        "termination"=>string(result.state.termination),"objective"=>result.state.objective,
        "data_term"=>result.state.data_term,"regularization_term"=>result.state.regularization_term,
        "mpi_ranks"=>context.size,"threads_per_rank"=>Threads.nthreads(),"controls"=>controls,
        "metadata"=>Dict(string(k)=>v for (k,v) in metadata))
    open(summary_path,"w") do io; TOML.print(io,summary;sorted=true); end
    open(history_path,"w") do io
        println(io,"iteration,forward_evaluations,total,data,regularization,projected_gradient_norm,accepted_step,line_search_trials,rejected_trials,accepted")
        for record in result.state.history
            println(io,join((record.iteration,record.forward_evaluations,record.total,record.data,
                record.regularization,record.projected_gradient_norm,record.accepted_step,
                record.line_search_trials,record.rejected_trials,record.accepted),','))
        end
    end
    (summary=summary_path,history=history_path)
end
