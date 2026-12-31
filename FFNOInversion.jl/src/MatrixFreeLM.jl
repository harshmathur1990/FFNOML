"""Dot product for replicated controls: root decides, without an erroneous MPI sum over copies."""
_control_dot(a,b,context)=mpi_broadcast(isroot(context) ? dot(a,b) : nothing,context)

"""The root's radius-limited step of `raw` (`_radius_step`) on every rank, in `out`: the scale factor first, through an
object broadcast (a non-finite direction then fails on every rank, none left in the vector's broadcast), then the step,
filled on the root and sent with DistributedBridge's buffer broadcast, without serializing it. `raw` is used on the root
only. Returns `(out, alpha)`; `out` holds the step until the next call."""
function _broadcast_radius_step!(out::Vector{T},raw,radius,context::ParallelContext) where T
    root=isroot(context)
    magnitude=root ? norm(raw,Inf) : zero(T)
    alpha=mpi_broadcast(root ? (isfinite(magnitude) ? (magnitude>0 && magnitude>radius ? T(radius)/magnitude : one(T)) :
        T(NaN)) : nothing,context)
    isfinite(alpha) || throw(ArgumentError("search direction is non-finite"))
    root && (out.=raw.*alpha)              # alpha = 1 copies raw exactly, as _radius_step does
    DistributedBridge.broadcast_buffer!(out,context.bridge;root=context.root)
    return out,alpha
end

struct LMBlockFamily
    members::Vector{Int}
    nx::Int
    ny::Int
    node_groups::Vector{Vector{Vector{Int}}} # depth tiles -> members -> original node indices
end

"""Split `1:n` into the fewest ranges of at most `step` items, with sizes differing by at most one."""
function _balanced_ranges(n::Int,step::Int)
    parts=cld(n,step);small,extra=divrem(n,parts)
    stops=cumsum(i<=extra ? small+1 : small for i in 1:parts)
    [(i==1 ? 1 : stops[i-1]+1):stops[i] for i in 1:parts]
end

"""Plan tiles from metadata alone, also used by configuration/preflight validation.

Variables on different horizontal control grids or native coordinate kinds form
separate families. Within each family the sorted union of native node positions
defines depth planes, so unequal node lists are grouped by position, not index.
A dimension the shape does not divide is balanced rather than given a small remainder tile.
"""
function _lm_block_families(metadata,shape,limit::Int)
    shape=_lm_block_shape(shape);bx,by,bz=shape
    limit>0 || throw(ArgumentError("block size must be positive"))
    grids=unique((s.kind,s.nx,s.ny) for s in metadata)
    families=LMBlockFamily[]
    for (kind,nx,ny) in grids
        members=findall(s->(s.kind,s.nx,s.ny)==(kind,nx,ny),metadata)
        coordinate(v)=iszero(v) ? zero(v) : v
        planes=sort!(unique(coordinate.(vcat([metadata[m].nodes for m in members]...))))
        ordinal=Dict(v=>i for (i,v) in enumerate(planes))
        depth_step=bz==0 ? length(planes) : bz
        groups=Vector{Vector{Int}}[]
        tile_x=maximum(length,_balanced_ranges(nx,bx));tile_y=maximum(length,_balanced_ranges(ny,by))
        for plane_range in _balanced_ranges(length(planes),depth_step)
            nodes=[findall(v->ordinal[coordinate(v)] in plane_range,metadata[m].nodes) for m in members]
            count=sum(length,nodes)*tile_x*tile_y
            # Keep the previous column splitting only in explicit legacy mode.
            if shape!=(1,1,0) && count>limit
                throw(ArgumentError("LM spatial tile $(shape) contains up to $count controls, exceeding preconditioner_block_size=$limit; increase the cap or reduce the tile shape"))
            end
            push!(groups,nodes)
        end
        push!(families,LMBlockFamily(members,nx,ny,groups))
    end
    families
end

"""Pack non-overlapping control-grid tiles, including all variables at their nodes.

Shape is `(x, y, depth planes)`. The two-argument form preserves legacy whole-column
grouping; production passes its configured shape (default `(7,7,7)`). Spatial tiles
are never silently flattened or split to meet the size cap.
"""
function _lm_control_blocks(layout::ControlMapLayout,limit::Int;shape=(1,1,0))
    shape=_lm_block_shape(shape);bx,by,_=shape
    metadata=[(kind=s.kind,nx=size(s.initial,2),ny=size(s.initial,3),nodes=s.nodes) for s in layout.specs]
    families=_lm_block_families(metadata,shape,limit)
    blocks=Vector{Int}[]
    for family in families
        nx,ny=family.nx,family.ny
        for nodes in family.node_groups, ys in _balanced_ranges(ny,by), xs in _balanced_ranges(nx,bx)
            count=sum(length,nodes)*length(xs)*length(ys)
            indices=Vector{Int}(undef,count);cursor=0
            for y in ys, x in xs
                for (j,member) in enumerate(family.members)
                    nz=length(layout.specs[member].nodes)
                    offset=first(layout.ranges[member])+nz*((x-1)+nx*(y-1))-1
                    for k in nodes[j]
                        cursor+=1;indices[cursor]=offset+k
                    end
                end
            end
            if shape==(1,1,0) && length(indices)>limit
                for start in 1:limit:length(indices)
                    push!(blocks,indices[start:min(start+limit-1,length(indices))])
                end
            else
                push!(blocks,indices)
            end
        end
    end
    blocks
end

"""SPD block curvature sketch, stored with small Woodbury inverse factors.

`sketch[:,k] = sqrt(2/K) J' z_k`. Each free-control block represents
`(1 + damping - shrinkage) D + shrinkage * sketch * sketch'`.
The actual normal operator remains `2 J'J + damping D`.
"""
struct LMBlockPreconditioner{T}
    blocks::Vector{Vector{Int}}
    inverse_diagonal::Vector{T}
    sketch::Matrix{T}
    inverse_small::Array{T,3}
    shrinkage::T
end

function _lm_block_preconditioner(blocks,diagonal::Vector{T},sketch::Matrix{T},active,damping,shrinkage) where T
    length(active)==length(diagonal)==size(sketch,1) || throw(DimensionMismatch("LM preconditioner controls differ"))
    damping>=0 && 0<=shrinkage<1 || throw(ArgumentError("invalid block preconditioner damping/shrinkage"))
    all(d->isfinite(d) && d>0,diagonal) || throw(ArgumentError("block diagonal must be finite and positive"))
    all(isfinite,sketch) || throw(ArgumentError("nonfinite LM curvature sketch"))
    rho=T(shrinkage); inverse=inv.((1+T(damping)-rho).*diagonal);inverse[active].=0
    k=size(sketch,2);small=zeros(T,k,k,length(blocks))
    Threads.@threads for b in eachindex(blocks)
        gram=Matrix{T}(I,k,k)
        for j in 1:k, l in 1:j
            value=zero(T)
            for i in blocks[b]
                value+=sketch[i,j]*inverse[i]*sketch[i,l]
            end
            gram[j,l]+=rho*value
            j!=l && (gram[l,j]+=rho*value)
        end
        if k>0
            small[:,:,b].=cholesky!(Hermitian(gram))\Matrix{T}(I,k,k)
        end
    end
    LMBlockPreconditioner(blocks,inverse,sketch,small,rho)
end

_lm_precondition!(out,diagonal::AbstractVector,rhs)=(out.=rhs./diagonal)
function _lm_precondition!(out,m::LMBlockPreconditioner{T},rhs) where T
    out.=m.inverse_diagonal.*rhs
    k=size(m.sketch,2);k==0 && return out
    # Each task owns its scratch; disjoint blocks write disjoint controls.
    chunks=min(Threads.nthreads(),length(m.blocks))
    Threads.@threads for chunk in 1:chunks
        v=zeros(T,k);w=similar(v)
        for b in chunk:chunks:length(m.blocks)
            fill!(v,0)
            for j in 1:k, i in m.blocks[b]
                v[j]+=m.sketch[i,j]*out[i]
            end
            mul!(w,@view(m.inverse_small[:,:,b]),v)
            for i in m.blocks[b]
                correction=zero(T)
                for j in 1:k
                    correction+=m.sketch[i,j]*w[j]
                end
                out[i]-=m.shrinkage*m.inverse_diagonal[i]*correction
            end
        end
    end
    out
end

"""Median of `diagonal` over the controls not in `active`, through `scratch` (no allocation); 0 when all are active."""
function _median_free!(scratch,diagonal,active)
    n=0
    @inbounds for i in eachindex(diagonal)
        active[i] && continue
        n+=1;scratch[n]=diagonal[i]
    end
    n==0 ? zero(eltype(diagonal)) : _select!(scratch,1,n,cld(n,2))
end

# the k-th smallest of v[lo:hi], reordering v in place (quickselect, median-of-three pivot); Base.partialsort! allocates
# scratch on every call
function _select!(v,lo,hi,k)
    @inbounds while lo<hi
        mid=(lo+hi)>>>1
        v[mid]<v[lo] && ((v[mid],v[lo])=(v[lo],v[mid]))
        v[hi]<v[lo] && ((v[hi],v[lo])=(v[lo],v[hi]))
        v[hi]<v[mid] && ((v[hi],v[mid])=(v[mid],v[hi]))
        pivot=v[mid];i=lo;j=hi
        while i<=j
            while v[i]<pivot;i+=1;end
            while pivot<v[j];j-=1;end
            if i<=j
                v[i],v[j]=v[j],v[i];i+=1;j-=1
            end
        end
        k<=j ? (hi=j) : k>=i ? (lo=i) : return v[k]
    end
    v[k]
end

"""Preconditioned CG on a fixed free subspace, returning a usable truncated step at its work limit."""
function lm_pcg(action,rhs,preconditioner,context;relative_tolerance=0.1,max_iterations=20,stop=()->:none)
    x=zeros(eltype(rhs),length(rhs));r=copy(rhs);z=similar(r);_lm_precondition!(z,preconditioner,r);p=copy(z)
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
        _lm_precondition!(z,preconditioner,r);next=_control_dot(r,z,context)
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
    use_blocks=iterate && options.preconditioner===:block_diagonal && options.curvature_probes>0
    blocks=use_blocks ? _lm_control_blocks(layout,options.preconditioner_block_size;
        shape=options.preconditioner_block_shape) : Vector{Int}[]
    require_analytic_jacobian(problem)
    # recording on: iteration 0 may still reuse the factory's prepared populations (the equilibrium is redone)
    set_equilibrium_record!(problem.model.equilibrium,true)
    supports_equilibrium_tangent(problem.model.equilibrium) || throw(ArgumentError("Krylov LM requires an analytic equilibrium tangent"))
    iterate || restart || throw(ArgumentError("LM finish requires a checkpoint"))
    _log_section(context,restart ? "Restart matrix-free LM" : "Matrix-free LM iteration 0")
    radius=T(options.maximum_scaled_step)
    state,current=if restart
        restored=_restore_lm(options,layout,manifest,context,problem);saved=restored.state
        saved.linear_solver===:krylov || throw(ArgumentError("LM checkpoint uses a different linear solver"))
        evaluated=evaluate_objective!(problem,layout,saved.parameters,context)
        isapprox(evaluated.components.total,saved.objective;rtol=1e-10,atol=1e-12) || error("matrix-free LM restart objective differs")
        radius=_resumed_radius(options,restored,T,context)
        _resume_damping!(saved,options,context),evaluated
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
        _end_log_section();return LMInversionResult(state,current,radius)
    end
    state.converged || (state.termination=:running);longest=0.0
    # damping_floor_rule = median: the free entries of D are copied here and partially sorted, allocated once per run
    floor_scratch=options.damping_floor_rule===:median ? Vector{T}(undef,layout.parameter_count) : T[]
    # the radius-limited step of every trial and line-search doubling, broadcast from the root into this vector, allocated
    # once per run: an object broadcast of a vector of millions of controls serializes it on every call
    step_buffer=Vector{T}(undef,layout.parameter_count)
    debug=_lm_debug_dump(options,problem,layout,context)
    block_min=isempty(blocks) ? 0 : minimum(length,blocks)
    block_max=isempty(blocks) ? 0 : maximum(length,blocks)
    _log_line(context,"LM preconditioner=$(options.preconditioner) block_shape=$(options.preconditioner_block_shape) blocks=$(length(blocks)) block_controls_min=$block_min block_controls_max=$block_max block_limit=$(options.preconditioner_block_size) shrinkage=$(options.preconditioner_shrinkage) curvature_probes=$(options.curvature_probes)")
    options.curvature_probes==0 && _log_line(context,"LM curvature_probes=0: using identity curvature and scalar preconditioning")
    _log_line(context,"LM damping_policy=$(options.damping_policy) damping_floor_rule=$(options.damping_floor_rule) damping=$(state.damping)$(restart ? " (from the checkpoint)" : "") bounds=[$(options.minimum_damping), $(options.maximum_damping)]")
    _log_line(context,"LM step_limit_policy=$(options.step_limit_policy) radius=$radius"*(options.step_limit_policy===:adaptive ?
        " bounds=[$(options.minimum_step_radius), $(options.maximum_step_radius)] contractions=$(options.step_contractions)" :
        options.step_limit_policy===:line_search ? " line_search steps=[$(options.line_search_min_step), "*
        "$(options.line_search_max_step)] x radius min_gain=$(options.line_search_min_gain)" : ""))
    for iteration in (state.converged ? (1:0) : state.iteration+1:options.max_iterations)
        reason=_soft_stop(common,longest,context)
        if reason!==:none || state.forward_evaluations>=options.maximum_forward_evaluations
            state.termination=reason!==:none ? reason : :maximum_forward_evaluations;break
        end
        _log_section(context,"Matrix-free LM iteration $iteration");started=time();churn=Base.gc_num()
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
        sketch=Matrix{T}(undef,length(x),use_blocks ? options.curvature_probes : 0)
        for probe in 1:options.curvature_probes
            reason=stop()
            if reason!==:none;state.termination=reason;break;end
            value=residual_vjp(linear,_coupled_probe_signs(linear,probe));state.adjoint_evaluations+=1
            diagonal.+=2 .*value.^2 ./options.curvature_probes
            use_blocks && (sketch[:,probe].=sqrt(T(2)/options.curvature_probes).*value)
        end
        state.termination===:running || break
        active=_active_bounds(x,gradient,lower,upper,0.0);rhs=-gradient;rhs[active].=0
        scale=options.damping_floor_rule===:median ? _median_free!(floor_scratch,diagonal,active) : zero(T)
        scale>0 || (scale=maximum(diagonal)*options.damping_floor)
        floor=max(scale,eps(T));diagonal.=max.(diagonal,floor)
        debug===nothing || _lm_dump_base!(debug,problem,layout,linear,iteration,state,x,gradient,diagonal,active,lower,upper,context)
        accepted=false;previous=state.objective;dirty=false
        # the CG solve a shorter retry rescales, whether it met its tolerance, the retries made of it, and the factor,
        # bound clipping and J times the displacement of the last trial along it (taken at this iteration's base point)
        raw=nothing;solved=false;contractions=0;alpha_tried=one(T);clipped_tried=0;jtried=T[]
        # a trial forward overwrites the workspace the linearization reads: linearize again at the base point first
        function restore!()
            dirty || return false
            _log_line(context,"LM restore_base_point (a trial forward overwrote the workspace)")
            linear=coupled_residual_linearization(problem,layout,state.parameters,context)
            state.forward_evaluations+=1;dirty=false;true
        end
        for trial in 1:options.maximum_damping_trials
            reason=stop()
            if reason!==:none || state.forward_evaluations>=options.maximum_forward_evaluations
                state.termination=reason!==:none ? reason : :maximum_forward_evaluations;break
            end
            contracting=raw!==nothing
            if !contracting
                if restore!() && state.forward_evaluations>=options.maximum_forward_evaluations
                    state.termination=:maximum_forward_evaluations;break
                end
                function normal(direction)
                    v=copy(direction);v[active].=0
                    jv=residual_jvp(linear,v);state.jvp_evaluations+=1
                    result=2 .*residual_vjp(linear,jv);state.adjoint_evaluations+=1
                    result.+=state.damping.*diagonal.*v;result[active].=0;result
                end
                preconditioner=use_blocks ? _lm_block_preconditioner(blocks,diagonal,sketch,active,
                    state.damping,options.preconditioner_shrinkage) : (1+state.damping).*diagonal
                cg=lm_pcg(normal,rhs,preconditioner,context;
                    relative_tolerance=options.cg_relative_tolerance,max_iterations=options.cg_max_iterations,stop=stop)
                _log_line(context,"LM cg_iterations=$(cg.iterations) relative_residual=$(cg.relative_residual) tolerance=$(options.cg_relative_tolerance) reason=$(cg.reason) damping=$(state.damping)")
                debug===nothing || _lm_dump_solve!(debug,cg,state.damping,context)
                if cg.reason in (:walltime,:stop_requested)
                    state.termination=cg.reason;break
                elseif cg.reason in (:nonpositive_curvature,:nonfinite)
                    state.damping=min(T(options.maximum_damping),4state.damping);continue
                end
                raw=cg.step;solved=cg.reason===:tolerance
                isroot(context) && _log_line(context,_raw_step_report(layout,raw,radius))
            end
            rawnorm=norm(raw,Inf)
            direction,alpha=_broadcast_radius_step!(step_buffer,raw,radius,context)
            candidate=clamp.(x.+direction,lower,upper);delta=candidate.-x;step=norm(delta,Inf)
            limited=norm(direction,Inf);clipped=count(candidate.!=x.+direction)
            if step<=options.step_tolerance;state.termination=:step_tolerance;break;end
            # a shorter retry with no bound clipping in it or the trial before is a multiple of that trial: its J delta is
            # the base-point product rescaled, with no new JVP and no second linearization
            reused=contracting && clipped==0 && clipped_tried==0
            restored=false
            if reused
                jdelta=(alpha/alpha_tried).*jtried
            else
                restored=restore!()
                if restored && state.forward_evaluations>=options.maximum_forward_evaluations
                    state.termination=:maximum_forward_evaluations;break
                end
                jdelta=residual_jvp(linear,delta);state.jvp_evaluations+=1
            end
            jtried=jdelta;alpha_tried=alpha;clipped_tried=clipped
            curvature=residual_dot(linear,jdelta,jdelta)
            linear_term=-_control_dot(gradient,delta,context);predicted=linear_term-curvature
            debug===nothing || _lm_dump_model!(debug,problem,linear,jdelta,trial,context)
            share=_damping_share(state.damping,_control_dot(delta,diagonal.*delta,context),curvature)
            projection=mpi_broadcast(isroot(context) ? (limited>0 ? norm(delta.-direction)/norm(direction) : zero(T)) : nothing,context)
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
            limit=_step_limit(alpha,step,radius)
            next_radius,radius_update=accepted ? _accepted_radius(options,radius,ratio,limit) : _rejected_radius(options,radius)
            # adaptive: a rejected direction is retried shorter, at the same damping, while that shortens it; line_search:
            # halved down to line_search_min_step, then the damping rises and the next solve starts at maximum_scaled_step
            shortest=T(options.line_search_min_step*options.maximum_scaled_step)*(1-sqrt(eps(T)))
            retry=!accepted && next_radius<limited && (options.step_limit_policy===:adaptive && contractions<options.step_contractions ||
                options.step_limit_policy===:line_search && next_radius>=shortest)
            options.step_limit_policy===:line_search && !accepted && !retry && (next_radius=T(options.maximum_scaled_step))
            next,update=accepted ? _accepted_damping(options,state.damping,ratio,solved,contractions>0) :
                retry ? (state.damping,:contraction) : (min(T(options.maximum_damping),4state.damping),:rejected)
            _log_line(context,"LM backend=krylov trial=$trial total=$total data=$data regularization=$reg ratio=$ratio accepted=$accepted")
            _log_line(context,"LM step raw=$rawnorm limited=$limited projected=$step clipped_controls=$clipped predicted=$predicted actual=$actual damping=$(state.damping) next_damping=$next damping_update=$update damping_share=$share")
            _log_line(context,"LM step_limit policy=$(options.step_limit_policy) radius=$radius alpha=$alpha limit=$limit projection_change=$projection next_radius=$next_radius radius_update=$radius_update contraction=$contractions jvp=$(reused ? "rescaled" : "new") restored_base=$restored")
            debug===nothing || _lm_dump_trial!(debug,problem,evaluated,(;trial,radius,alpha,raw=rawnorm,limited,step,clipped,
                linear=linear_term,curvature,predicted,actual,ratio,accepted,total,data,regularization=reg,damping=state.damping,
                next_damping=next,damping_share=share,projection_change=projection,step_limit=limit,jvp=reused ? :rescaled : :new,
                restored_base=restored),context)
            # line_search: the raw direction of a step accepted at the full radius (before it is reset below)
            expand=accepted && options.step_limit_policy===:line_search && contractions==0 ? raw : nothing
            state.damping=next;radius=next_radius
            retry ? (contractions+=1) : (raw=nothing;contractions=0)
            if accepted
                state.parameters=parameters;current=evaluated;state.objective=total;state.data_term=data;state.regularization_term=reg
                # line_search: a step accepted at the full radius is doubled along the raw direction (never past the raw step
                # or line_search_max_step radii) while each doubling adds line_search_min_gain of the gain so far
                if expand!==nothing
                    s=T(options.maximum_scaled_step);longest_step=min(T(options.line_search_max_step)*s,rawnorm)
                    while 2s<=longest_step*(1+sqrt(eps(T))) && stop()===:none &&
                            state.forward_evaluations<options.maximum_forward_evaluations
                        s*=2;longer,_=_broadcast_radius_step!(step_buffer,expand,s,context)    # direction is not used past here
                        trial_parameters=_physical_from_scaled(layout,clamp.(x.+longer,lower,upper))
                        trial=evaluate_objective!(problem,layout,trial_parameters,context);state.forward_evaluations+=1
                        trial_total=T(trial.components.total)
                        better=mpi_broadcast(isroot(context) ? isfinite(trial_total) &&
                            state.objective-trial_total>=options.line_search_min_gain*(previous-state.objective) : nothing,context)
                        _log_line(context,"LM line_search step=$s total=$trial_total gain=$(previous-trial_total) kept=$better")
                        better || break
                        state.parameters=trial_parameters;current=trial;state.objective=trial_total
                        state.data_term=T(trial.components.data);state.regularization_term=T(trial.components.regularization)
                    end
                end
                break
            end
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
        debug===nothing || _lm_dump_close!(debug,state,accepted,context)
        log_memory(context,problem.model.populations)
        _log_line(context,"LM iteration=$iteration seconds=$(round(time()-started;digits=1)) $(_churn_since(churn,context))")
        iteration%options.checkpoint_every==0 && _lm_checkpoint(options,layout,state,manifest,context,problem,radius)
        state.termination===:running && _restart_requested(options,context) && (state.termination=:restart_requested)
        state.termination===:running || break
    end
    state.termination===:running && (state.termination=:maximum_iterations)
    _lm_checkpoint(options,layout,state,manifest,context,problem,radius)
    _end_log_section();_log_line(context,"LM backend=krylov done iteration=$(state.iteration) termination=$(state.termination)")
    LMInversionResult(state,current,radius)
end
