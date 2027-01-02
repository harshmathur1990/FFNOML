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
    damping_policy::Symbol=:legacy
    damping_floor::Float64=1e-3
    damping_floor_rule::Symbol=:median # Krylov LM: median floors D at its median over the free controls, so one outlier
                                       # control cannot flatten D everywhere; max at damping_floor x its largest entry
    acceptance_ratio::Float64=1e-3
    maximum_damping_trials::Int=12
    maximum_scaled_step::Float64=1.0
    step_limit_policy::Symbol=:fixed  # fixed: maximum_scaled_step every trial; adaptive: it is the starting radius;
                                      # line_search: maximum_scaled_step first, then doubled or halved along the direction
    maximum_step_radius::Float64=4.0
    minimum_step_radius::Float64=1e-2
    step_contractions::Int=2          # adaptive: shorter retries of a rejected direction before a new solve
    line_search_max_step::Float64=8.0     # line_search: longest step, in units of maximum_scaled_step (never past the raw step)
    line_search_min_step::Float64=1/64    # line_search: shortest step before the damping rises, same unit
    line_search_min_gain::Float64=0.01    # line_search: a doubling is kept when it adds this share of the gain so far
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
    restart_file::String=""
    deadline::Float64=Inf
    walltime_margin::Float64=1.5
    walltime_reserve_seconds::Float64=600.0
    resume::Symbol=:never
    debug_dump::String=""   # Krylov only: directory for per-iteration diagnostics (iteration_NNNN.h5); empty: off
end

_lm_common(o::LMSolverOptions)=LBFGSSolverOptions(max_iterations=o.max_iterations,
    gradient_tolerance=o.gradient_tolerance,step_tolerance=o.step_tolerance,
    objective_tolerance=o.objective_tolerance,objective_patience=o.objective_patience,
    maximum_forward_evaluations=o.maximum_forward_evaluations,checkpoint_every=o.checkpoint_every,
    checkpoint_path=o.checkpoint_path,stop_file=o.stop_file,deadline=o.deadline,
    walltime_margin=o.walltime_margin,walltime_reserve_seconds=o.walltime_reserve_seconds,resume=o.resume)
_with_options(o::LMSolverOptions;changes...)=LMSolverOptions(;(n=>getfield(o,n) for n in fieldnames(LMSolverOptions))...,changes...)
_resume_requested(o::LMSolverOptions,context)=_resume_requested(_lm_common(o),context)
"""Whether `restart_file` exists after an iteration (rank 0's verdict; collective). The run then ends with termination
`:restart_requested` after its checkpoint, and run_slurm_inversion.sbatch, finding the file, starts a fresh run from that
checkpoint in the same allocation, with the code now checked out."""
_restart_requested(o::LMSolverOptions,context)=!isempty(o.restart_file) &&
    mpi_broadcast(isroot(context) ? isfile(o.restart_file) : nothing,context)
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
    isempty(o.restart_file) || !isempty(o.checkpoint_path) || throw(ArgumentError("LM restart_file needs a checkpoint_path"))
    o.linear_solver in (:auto,:dense,:krylov) || throw(ArgumentError("LM linear_solver must be auto, dense or krylov"))
    o.preconditioner in (:diagonal,:block_diagonal) || throw(ArgumentError("LM preconditioner must be diagonal or block_diagonal"))
    o.preconditioner_block_size>0 || throw(ArgumentError("LM preconditioner_block_size must be positive"))
    _lm_block_shape(o.preconditioner_block_shape)
    0<=o.preconditioner_shrinkage<1 || throw(ArgumentError("LM preconditioner_shrinkage must be in [0,1)"))
    o.cg_max_iterations>0 && 0<o.cg_relative_tolerance<1 && o.curvature_probes>=0 ||
        throw(ArgumentError("invalid LM Krylov iteration, tolerance or probe options"))
    0<o.minimum_damping<=o.initial_damping<=o.maximum_damping<Inf || throw(ArgumentError("LM damping bounds must be finite, positive and ordered"))
    isfinite(o.damping_floor) && 0<o.damping_floor<=1 || throw(ArgumentError("LM damping_floor must be in (0,1]"))
    o.damping_floor_rule in (:max,:median) || throw(ArgumentError("LM damping_floor_rule must be max or median"))
    0<o.acceptance_ratio<1 || throw(ArgumentError("LM acceptance_ratio must be in (0,1)"))
    o.damping_policy in (:legacy,:cg_aware,:continuous) ||
        throw(ArgumentError("LM damping_policy must be legacy, cg_aware or continuous"))
    o.maximum_damping_trials>0 && o.maximum_parameters>0 && o.maximum_jacobian_bytes>0 ||
        throw(ArgumentError("LM trial, control and memory limits must be positive"))
    isfinite(o.maximum_scaled_step) && o.maximum_scaled_step>0 || throw(ArgumentError("LM maximum_scaled_step must be finite and positive"))
    o.step_limit_policy in (:fixed,:adaptive,:line_search) || throw(ArgumentError("LM step_limit_policy must be fixed, adaptive or line_search"))
    o.step_limit_policy!==:adaptive || o.step_tolerance<o.minimum_step_radius<=o.maximum_scaled_step<=o.maximum_step_radius<Inf ||
        throw(ArgumentError("adaptive LM step limit needs step_tolerance < minimum_step_radius <= maximum_scaled_step <= maximum_step_radius < Inf"))
    o.step_contractions>=0 || throw(ArgumentError("LM step_contractions must be non-negative"))
    1<=o.line_search_max_step<Inf && 0<o.line_search_min_step<=1 && 0<=o.line_search_min_gain<1 || throw(ArgumentError(
        "LM line search needs 1 <= line_search_max_step < Inf, 0 < line_search_min_step <= 1 and 0 <= line_search_min_gain < 1"))
    o
end

"""Damping after an accepted trial and the reason for it. `legacy` halves it at a gain ratio above 0.75. `cg_aware`
halves it only when the linear solve also met its tolerance: a high ratio says the quadratic model fits along the step,
not that the system was solved, and halving after every capped CG solve drives the damping towards zero. It holds the
damping after a capped solve or a ratio from 0.25 to 0.75 and doubles it below 0.25, which leaves the trial accepted.
`continuous` scales it by max(1/3, 1 - (2 ratio - 1)^3) after every accepted trial (Nielsen): x1.5 at a ratio of 0.1,
x1.06 at 0.3, unchanged at 0.5, /1.6 at 0.85, /3 at 1, with no thresholds, so a run whose ratios stay in a narrow
band neither doubles nor halves the damping at every step. It never lowers the damping after a capped solve or a
`shortened` trial (one the line search or a contraction accepted only after a longer one was rejected): there the
model was not trusted at the full step."""
function _accepted_damping(options::LMSolverOptions,damping::T,ratio,solved::Bool,shortened::Bool=false) where T
    low,high=T(options.minimum_damping),T(options.maximum_damping)
    options.damping_policy===:legacy && return ratio>0.75 ? (max(low,damping*T(0.5)),:high_ratio) : (max(low,damping),:hold)
    if options.damping_policy===:continuous
        factor=max(T(1)/3,1-(2T(ratio)-1)^3)
        factor<1 && !(solved && !shortened) && return clamp(damping,low,high),solved ? :hold_shortened : :hold_unsolved
        return clamp(damping*factor,low,high),factor<1 ? :decrease : factor>1 ? :increase : :hold
    end
    next,reason=ratio>0.75 ? (solved ? (damping*T(0.5),:high_ratio) : (damping,:high_ratio_unsolved)) :
        ratio>=0.25 ? (damping,:moderate_ratio) : (2damping,:low_ratio)
    clamp(next,low,high),reason
end
# damping along the accepted or tried step relative to its Gauss-Newton curvature: lambda s'Ds/(2||Js||^2)
_damping_share(damping,sds,jsjs)=jsjs>0 ? damping*sds/(2jsjs) : oftype(float(damping),Inf)

"""The raw solve cut to the scaled infinity-norm `radius`, and the factor used. Always a copy: a shorter retry rescales
the solve itself, never an already shortened step. The same arithmetic as `_limit_direction!`, so the fixed limit is
unchanged."""
function _radius_step(raw::AbstractVector{T},radius) where T
    magnitude=norm(raw,Inf)
    isfinite(magnitude) || throw(ArgumentError("search direction is non-finite"))
    magnitude>0 && magnitude>radius ? (raw.*(T(radius)/magnitude),T(radius)/magnitude) : (copy(raw),one(T))
end
"""What set the length of a trial: `:none` when the raw step fit inside the radius, `:radius` when the cut step still
reaches the radius after projection onto the bounds, `:bounds` when projection shortened the component that set it."""
function _step_limit(alpha,step,radius)
    alpha<1 || return :none
    step>=radius*(1-sqrt(eps(float(radius)))) ? :radius : :bounds
end
"""Radius after an accepted trial. `fixed` never changes it, `line_search` starts every iteration from
`maximum_scaled_step`. `adaptive` grows it by 1.5 (up to `maximum_step_radius`)
after a gain ratio above 0.75 only when the radius itself set the step length, holds it after a shorter step, a step
the bounds shortened, or a ratio from 0.25 to 0.75, and halves it below 0.25."""
function _accepted_radius(options::LMSolverOptions,radius::T,ratio,limit::Symbol) where T
    options.step_limit_policy===:fixed && return radius,:fixed
    options.step_limit_policy===:line_search && return T(options.maximum_scaled_step),:line_search
    ratio>0.75 || return ratio>=0.25 ? (radius,:hold) : (max(T(options.minimum_step_radius),radius/2),:shrink)
    limit===:radius ? (min(T(options.maximum_step_radius),T(1.5)*radius),:grow) : (radius,limit===:bounds ? :hold_bounds : :hold_short)
end
_rejected_radius(options::LMSolverOptions,radius::T) where T=options.step_limit_policy===:fixed ? (radius,:fixed) :
    (max(T(options.minimum_step_radius),radius/2),:shrink)

"""Largest raw-step component (variable, node, control x/y, scaled and physical change), the count above `radius`,
and per variable the median, p90, p99 and maximum of |raw step|. On root only."""
function _raw_step_report(layout::ControlMapLayout,raw,radius)
    r(v)=round(v;sigdigits=4)
    magnitude=abs.(raw);k=argmax(magnitude);s=findfirst(range->k in range,layout.ranges);spec=layout.specs[s]
    node,cx,cy=Tuple(CartesianIndices(size(spec.initial))[k-first(layout.ranges[s])+1])
    parts=["LM raw_step largest variable=$(spec.variable) node=$node $(spec.kind)=$(spec.nodes[node]) control_x=$cx control_y=$cy",
        "scaled=$(r(raw[k])) physical=$(r(raw[k]*spec.scale)) above_radius=$(count(>(radius),magnitude))/$(length(raw))"]
    for (spec,range) in zip(layout.specs,layout.ranges)
        a=sort!(magnitude[range]);q(p)=r(a[clamp(ceil(Int,p*length(a)),1,length(a))])
        push!(parts,"$(spec.variable)=[median=$(q(0.5)) p90=$(q(0.9)) p99=$(q(0.99)) max=$(r(last(a)))]")
    end
    join(parts,' ')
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
    step_radius::T     # radius of the step limit for the next trial; maximum_scaled_step under the fixed policy
end

# schema 1.1.0 adds the step-limit policy and radius beside the state; 1.0.0 checkpoints have neither
function _lm_checkpoint(options,layout,state,manifest,context,problem,radius)
    isempty(options.checkpoint_path) && return
    if isroot(context)
        mkpath(dirname(abspath(options.checkpoint_path)))
        checkpoint!(options.checkpoint_path,(kind=:lm_analytic,schema_version=v"1.1.0",
            layout_signature=_layout_signature(problem,layout),control_mapping=_checkpoint_mapping(problem),state=state,
            step_limit_policy=options.step_limit_policy,step_radius=radius,equilibrium_state=_checkpoint_equilibrium_state(problem));manifest)
    end
    barrier(context)
end
function _restore_lm(options,layout,manifest,context,problem)
    isempty(options.checkpoint_path) && throw(ArgumentError("LM restart requires checkpoint_path"))
    restored=_checkpoint_read_collectively(context) do
        payload=restore_checkpoint(options.checkpoint_path;expected=manifest).state
        payload.kind===:lm_analytic && payload.schema_version in (v"1.0.0",v"1.1.0") || throw(ArgumentError("checkpoint is not an analytic LM state"))
        _same_layout(payload.layout_signature,layout,problem) || throw(ArgumentError("LM checkpoint control layout differs"))
        _check_checkpoint_mapping(payload,problem)
        saved=payload.schema_version==v"1.1.0"
        (state=payload.state,step_limit_policy=saved ? payload.step_limit_policy : :fixed,step_radius=saved ? payload.step_radius : nothing,
            equilibrium_state=hasproperty(payload,:equilibrium_state) ? payload.equilibrium_state : nothing)
    end
    _restore_checkpoint_equilibrium!(problem,restored,context)
    restored
end
"""Start controls for a fresh LM run from another LM run's checkpoint at `path`: its accepted parameters, after checking that
the control layout and the atmosphere reference/control representation match this problem. Nothing else of its state
is used. Collective; logs the source."""
function _lm_initial_controls(path,layout,problem,context)
    saved=_checkpoint_read_collectively(context) do
        isfile(path) || throw(ArgumentError("initial controls checkpoint does not exist: $path"))
        payload=restore_checkpoint(path).state
        hasproperty(payload,:kind) && payload.kind===:lm_analytic && payload.schema_version in (v"1.0.0",v"1.1.0") ||
            throw(ArgumentError("initial controls checkpoint is not an LM checkpoint: $path"))
        _same_layout(payload.layout_signature,layout,problem) || throw(ArgumentError("initial controls checkpoint control layout differs: $path"))
        _check_checkpoint_mapping(payload,problem;observations=false)          # a fresh fit: the data may be new
        (parameters=payload.state.parameters,iteration=payload.state.iteration,objective=payload.state.objective)
    end
    _log_line(context,"LM start controls from $path (its iteration $(saved.iteration), objective $(saved.objective)); damping, step radius and history start afresh")
    saved.parameters
end

"""Radius to resume with: the saved one when the checkpoint and the options are both adaptive (kept within the
configured bounds), otherwise `maximum_scaled_step`. Logs which, and any change of policy."""
function _resumed_radius(options,saved,::Type{T},context) where T
    start=T(options.maximum_scaled_step)
    options.step_limit_policy===:adaptive && saved.step_limit_policy===:adaptive && saved.step_radius!==nothing ||
        return (_log_line(context,"LM step_limit_policy=$(options.step_limit_policy) radius=$start from the options (checkpoint policy $(saved.step_limit_policy)$(saved.step_radius===nothing ? ", no saved radius" : ""))");start)
    radius=clamp(T(saved.step_radius),T(options.minimum_step_radius),T(options.maximum_step_radius))
    _log_line(context,"LM step_limit_policy=adaptive radius=$radius from the checkpoint");radius
end
"""The checkpoint's damping within the present `minimum_damping` and `maximum_damping`: a resume with a narrower band
starts inside it, so the first solve and the updates after it obey the configured bounds."""
function _resume_damping!(state,options,context)
    low,high=options.minimum_damping,options.maximum_damping
    low<=state.damping<=high && return state
    _log_line(context,"LM checkpoint damping=$(state.damping) outside bounds=[$low, $high]: clamped to $(clamp(state.damping,low,high))")
    state.damping=clamp(state.damping,low,high);state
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
    options.step_limit_policy===:line_search && throw(ArgumentError(
        "LM step_limit_policy = \"line_search\" needs the matrix-free solver (linear_solver = \"krylov\")"))
    isempty(options.debug_dump) || throw(ArgumentError("LM debug_dump needs the matrix-free solver (linear_solver = \"krylov\")"))
    iterate || restart || throw(ArgumentError("LM finish requires a checkpoint"))
    layout.parameter_count<=options.maximum_parameters || throw(ArgumentError("LM control count exceeds maximum_parameters"))
    require_analytic_jacobian(problem)
    set_equilibrium_record!(problem.model.equilibrium,true)
    problem.prepared_initial_available[]=false
    _log_section(context,restart ? "Restart analytic LM" : "LM iteration 0")
    radius=T(options.maximum_scaled_step)
    state,current=if restart
        restored=_restore_lm(options,layout,manifest,context,problem);saved=restored.state
        saved.linear_solver===:dense || throw(ArgumentError("LM checkpoint uses a different linear solver"))
        evaluated=evaluate_objective!(problem,layout,saved.parameters,context)
        isapprox(evaluated.components.total,saved.objective;rtol=1e-10,atol=1e-12) || error("LM restart objective differs from checkpoint")
        radius=_resumed_radius(options,restored,T,context)
        _resume_damping!(saved,options,context),evaluated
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
        _end_log_section(); return LMInversionResult(state,current,radius)
    end
    state.converged || (state.termination=:running)
    streak=state.objective_streak; longest=0.0
    for iteration in (state.converged ? (1:0) : state.iteration+1:options.max_iterations)
        reason=_soft_stop(common,longest,context)
        if reason!==:none || state.forward_evaluations>=options.maximum_forward_evaluations
            state.termination=reason!==:none ? reason : :maximum_forward_evaluations; break
        end
        _log_section(context,"LM iteration $iteration"); started=time(); churn=Base.gc_num(); x=scaled_parameters(layout,state.parameters)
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
        raw=nothing; contractions=0   # the factorized solve a shorter retry rescales, and the retries made of it
        for trial in 1:options.maximum_damping_trials
            reason=_soft_stop(common,max(longest,time()-started),context)
            if reason!==:none || state.forward_evaluations>=options.maximum_forward_evaluations
                state.termination=reason!==:none ? reason : :maximum_forward_evaluations; break
            end
            if raw===nothing
                raw=_checkpoint_read_collectively(context) do
                    free=findall(.!_active_bounds(x,gradient,lower,upper,0.0))
                    direction=zeros(T,length(x))
                    direction[free]=-(H[free,free]+state.damping*Diagonal(diagonal[free]))\gradient[free]
                    _log_line(context,_raw_step_report(layout,direction,radius))
                    direction
                end
            end
            candidate,predicted,step,share,limited,alpha=_checkpoint_read_collectively(context) do
                direction,alpha=_radius_step(raw,radius)
                next=clamp.(x.+direction,lower,upper); delta=next.-x; curvature=dot(delta,H*delta)/2
                next,-dot(gradient,delta)-curvature,norm(delta,Inf),_damping_share(state.damping,dot(delta,diagonal.*delta),curvature),
                    norm(direction,Inf),alpha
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
            # a factorized solve is exact: the dense path always counts as solved
            limit=_step_limit(alpha,step,radius)
            next_radius,radius_update=accepted ? _accepted_radius(options,radius,ratio,limit) : _rejected_radius(options,radius)
            # adaptive: a rejected direction is retried shorter, at the same damping, while that shortens it
            retry=!accepted && options.step_limit_policy===:adaptive && contractions<options.step_contractions && next_radius<limited
            next,update=accepted ? _accepted_damping(options,state.damping,ratio,true,contractions>0) :
                retry ? (state.damping,:contraction) : (min(T(options.maximum_damping),4state.damping),:rejected)
            _log_line(context,"LM trial=$trial damping=$(state.damping) next_damping=$next damping_update=$update damping_share=$share total=$total data=$data regularization=$reg predicted=$predicted actual=$actual ratio=$ratio accepted=$accepted")
            options.step_limit_policy===:adaptive && _log_line(context,"LM step_limit radius=$radius alpha=$alpha limited=$limited projected=$step limit=$limit next_radius=$next_radius radius_update=$radius_update contraction=$contractions")
            state.damping=next; radius=next_radius
            retry ? (contractions+=1) : (raw=nothing; contractions=0)
            if accepted
                state.parameters=parameters; current=evaluation; state.objective=total
                state.data_term=data; state.regularization_term=reg
                break
            end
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
        _log_line(context,"LM iteration=$iteration seconds=$(round(time()-started;digits=1)) $(_churn_since(churn,context))")
        iteration%options.checkpoint_every==0 && _lm_checkpoint(options,layout,state,manifest,context,problem,radius)
        state.termination===:running && _restart_requested(options,context) && (state.termination=:restart_requested)
        state.termination===:running || break
    end
    state.termination===:running && (state.termination=:maximum_iterations)
    _lm_checkpoint(options,layout,state,manifest,context,problem,radius)
    _end_log_section(); _log_line(context,"LM done iteration=$(state.iteration) termination=$(state.termination) converged=$(state.converged)")
    LMInversionResult(state,current,radius)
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
