const PROTOTYPE_CONTROL_VARIABLES = (:temperature,:vx,:vy,:vz,:vlos,:vx_sky,:vy_sky,:vturb,:Bx,:By,:Bz,:Blos,:Bhor,:azi,:delta_logrho)
"""Velocity and field controls in the observer's frame (ObserverFrame.jl): each sets one component and keeps the others."""
_observer_control(variable::Symbol)=variable in VELOCITY_CONTROLS || variable in FIELD_CONTROLS

"""One bounded atmospheric control map.

`initial` has shape `(vertical-node, control-x, control-y)`. Bounds and `scale`
are physical values in the units of the associated atmospheric variable.
"""
struct ControlMapSpec{T<:AbstractFloat}
    variable::Symbol
    initial::Array{T,3}
    nodes::Vector{T}
    kind::Symbol
    lower::T
    upper::T
    scale::T
    interpolation::Symbol     # in depth, as NodeField
end

function ControlMapSpec(variable::Symbol,field::NodeField{T};lower::Real,upper::Real,
                        scale::Real) where T<:AbstractFloat
    variable in PROTOTYPE_CONTROL_VARIABLES || throw(ArgumentError(
        "unsupported Phase 5 control variable $variable"))
    length(field.nodes)>=2 || throw(ArgumentError("control maps require at least two vertical nodes"))
    lo,hi,s=T(lower),T(upper),T(scale)
    isfinite(lo) && isfinite(hi) && lo<hi || throw(ArgumentError("control-map bounds must be finite and increasing"))
    isfinite(s) && s>0 || throw(ArgumentError("control-map scale must be finite and positive"))
    all(v->lo<=v<=hi,field.values) || throw(ArgumentError("initial $variable controls violate bounds [$lo,$hi]"))
    variable===:temperature && lo<=0 && throw(ArgumentError("temperature lower bound must be positive"))
    variable===:vturb && lo<0 && throw(ArgumentError("vturb lower bound must be non-negative"))
    variable===:Bhor && lo<0 && throw(ArgumentError("Bhor lower bound must be non-negative"))
    ControlMapSpec{T}(variable,Array(field.values),copy(field.nodes),field.kind,lo,hi,s,field.interpolation)
end

"""Deterministic packing layout for the small global control maps.

Only these coarse maps are replicated. Atmospheric, population, and spectral
payloads remain rank-owned distributed tiles.
"""
struct ControlMapLayout{T<:AbstractFloat}
    specs::Vector{ControlMapSpec{T}}
    ranges::Vector{UnitRange{Int}}
    parameter_count::Int
    # packed controls held at their start, which no data reaches (spherical views: `hold_uncovered_controls`); empty:
    # none. Their tangent and cotangent are zero, so no solver moves them.
    held::Vector{Bool}
end
ControlMapLayout{T}(specs,ranges,count) where T<:AbstractFloat=ControlMapLayout{T}(specs,ranges,count,Bool[])

function ControlMapLayout(specs::AbstractVector{ControlMapSpec{T}}) where T<:AbstractFloat
    isempty(specs) && throw(ArgumentError("at least one control map is required"))
    variables=getfield.(specs,:variable)
    length(unique(variables))==length(variables) || throw(ArgumentError("control-map variables must be unique"))
    ranges=UnitRange{Int}[]; first_index=1
    for spec in specs
        last_index=first_index+length(spec.initial)-1
        push!(ranges,first_index:last_index); first_index=last_index+1
    end
    ControlMapLayout{T}(collect(specs),ranges,first_index-1)
end
ControlMapLayout(specs::ControlMapSpec{T}...) where T<:AbstractFloat=ControlMapLayout(collect(specs))

"""`layout` with the packed controls `held` (length `parameter_count`) held at their start."""
function hold_controls(layout::ControlMapLayout{T},held::AbstractVector{Bool}) where T
    length(held)==layout.parameter_count || throw(DimensionMismatch("held controls differ in length from the layout"))
    ControlMapLayout{T}(layout.specs,layout.ranges,layout.parameter_count,any(held) ? collect(Bool,held) : Bool[])
end
"""The packed vector `v` at `range` with the held controls set to zero (`v[range]` itself when none are held)."""
_free_controls(layout::ControlMapLayout,v,range)=isempty(layout.held) ? v[range] : v[range].*.!view(layout.held,range)

"""Pack the configured initial physical controls in layout order."""
function initial_parameters(layout::ControlMapLayout{T}) where T
    out=Vector{T}(undef,layout.parameter_count)
    for (spec,range) in zip(layout.specs,layout.ranges)
        out[range].=vec(spec.initial)
    end
    out
end

function _check_parameter_length(layout,parameters)
    length(parameters)==layout.parameter_count || throw(DimensionMismatch(
        "parameter vector has length $(length(parameters)); expected $(layout.parameter_count)"))
end

"""Project a physical parameter vector onto all declared block bounds."""
function project_parameters!(parameters::AbstractVector,layout::ControlMapLayout)
    _check_parameter_length(layout,parameters)
    for (spec,range) in zip(layout.specs,layout.ranges)
        @views clamp!(parameters[range],spec.lower,spec.upper)
        # held controls (fixed nodes, spherical coverage) back at their start, whatever a solver proposed
        isempty(layout.held) || for (k,i) in enumerate(range); layout.held[i] && (parameters[i]=spec.initial[k]); end
    end
    parameters
end

"""Return dimensionless optimizer coordinates (`physical_value / block_scale`)."""
function scaled_parameters(layout::ControlMapLayout{T},parameters::AbstractVector) where T
    _check_parameter_length(layout,parameters); out=T.(parameters)
    for (spec,range) in zip(layout.specs,layout.ranges)
        @views out[range]./=spec.scale
    end
    out
end

function _physical_from_scaled(layout::ControlMapLayout{T},scaled::AbstractVector) where T
    _check_parameter_length(layout,scaled); out=T.(scaled)
    for (spec,range) in zip(layout.specs,layout.ranges)
        @views out[range].*=spec.scale
    end
    project_parameters!(out,layout)
end

"""View one parameter block as a `NodeField` in physical units."""
function parameter_nodefield(layout::ControlMapLayout{T},parameters::AbstractVector,
                             variable::Symbol) where T
    _check_parameter_length(layout,parameters)
    index=findfirst(spec->spec.variable===variable,layout.specs)
    index===nothing && throw(KeyError(variable))
    spec=layout.specs[index]; values=reshape(T.(parameters[layout.ranges[index]]),size(spec.initial))
    NodeField(values,spec.nodes,spec.kind,spec.interpolation)
end

"""Interpolate a solved set of controls onto a finer control-map layout."""
function refine_control_maps(layout::ControlMapLayout{T},parameters::AbstractVector;
        shapes::AbstractDict{Symbol,<:Tuple}=Dict{Symbol,Tuple{Int,Int}}(),
        nodes::AbstractDict{Symbol,<:AbstractVector}=Dict{Symbol,Vector{T}}()) where T
    _check_parameter_length(layout,parameters); refined=ControlMapSpec{T}[]
    for spec in layout.specs
        ncx,ncy=get(shapes,spec.variable,size(spec.initial)[2:3])
        ncx>0 && ncy>0 || throw(ArgumentError("refined control dimensions must be positive"))
        new_nodes=T.(get(nodes,spec.variable,spec.nodes))
        length(new_nodes)>=2 || throw(ArgumentError("refined controls require at least two vertical nodes"))
        x=ncx==1 ? T[0] : collect(range(zero(T),one(T),length=ncx))
        y=ncy==1 ? T[0] : collect(range(zero(T),one(T),length=ncy))
        # interpolate in the controls' own coordinate; a target grid needs top-first order, so sort the
        # new node positions for the expansion and return values in the requested node order
        top_first=spec.kind===:z_m ? sortperm(new_nodes;rev=true) : sortperm(new_nodes)
        target=Grid3D(VerticalAxis(spec.kind,new_nodes[top_first]),x,y)
        sorted_values=expand_nodes(parameter_nodefield(layout,parameters,spec.variable),target)
        values=similar(sorted_values); values[top_first,:,:].=sorted_values
        field=NodeField(values,new_nodes,spec.kind,spec.interpolation)
        push!(refined,ControlMapSpec(spec.variable,field;lower=spec.lower,upper=spec.upper,scale=spec.scale))
    end
    new_layout=ControlMapLayout(refined)
    (layout=new_layout,parameters=initial_parameters(new_layout))
end

function _control_destination(atmosphere::Atmosphere3D,variable::Symbol)
    variable===:temperature && return atmosphere.temperature
    if variable===:vlos
        is_vertical(atmosphere.grid.view) && return atmosphere.vz
        throw(ArgumentError("vlos off the vertical is n·v, not one stored field: use _control_values/_set_vlos!"))
    end
    variable in (:vx,:vy,:vz,:vturb) && return getfield(atmosphere,variable)
    variable===:delta_logrho && return _density_correction_field(atmosphere)      # q, which the density backend applies
    if variable in (:Bx,:By,:Bz)
        atmosphere.magnetic_field===nothing && throw(ArgumentError("$variable control requested but B is unavailable"))
        return getfield(atmosphere.magnetic_field,variable)
    end
    throw(ArgumentError("unsupported control variable $variable"))
end

"""Values of a control variable: an observer-frame velocity or field component (ObserverFrame.jl), else the stored
field itself."""
function _control_values(atmosphere::Atmosphere3D,variable::Symbol)
    variable in VELOCITY_CONTROLS && return observer_velocity(atmosphere,variable)
    variable in FIELD_CONTROLS && return observer_field_component(atmosphere,variable)
    _control_destination(atmosphere,variable)
end

"""The local velocity component an observer-frame component lies along exactly (μ = 1: vlos is vz), or `nothing`."""
function _aligned_velocity(atmosphere,variable)
    u=velocity_axis(atmosphere.grid.frame,variable)
    u==(1.0,0.0,0.0) ? atmosphere.vx : u==(0.0,1.0,0.0) ? atmosphere.vy : u==(0.0,0.0,1.0) ? atmosphere.vz : nothing
end

"""Set an observer-frame velocity component to `values`, keeping the others: v ← v + (values − u·v) u (in place)."""
function _set_vlos!(atmosphere::Atmosphere3D,values,variable::Symbol=:vlos)
    aligned=_aligned_velocity(atmosphere,variable); aligned===nothing || return copyto!(aligned,values)
    _add_along!(atmosphere,velocity_axis(atmosphere.grid.frame,variable),values,true)
    atmosphere
end
"""v += (values − u·v) u when `replace`, else v += values u, point by point (`u`'s components numbers, or (1, nx, ny) per
column)."""
function _add_along!(a,u,values,replace::Bool)
    vx,vy,vz=a.vx,a.vy,a.vz
    @inbounds for i in CartesianIndices(vx)
        e1=_component_at(u[1],i); e2=_component_at(u[2],i); e3=_component_at(u[3],i)
        d=replace ? values[i]-(e1*vx[i]+e2*vy[i]+e3*vz[i]) : values[i]
        vx[i]+=e1*d; vy[i]+=e2*d; vz[i]+=e3*d
    end
    a
end
@inline _component_at(x::Real,i)=x
@inline _component_at(x::AbstractArray,i::CartesianIndex{3})=@inbounds x[1,i[2],i[3]]

"""The local field of the observer-frame components: those in `values` (a Dict of fields) replace the field's own,
point by point; `prior` (Blos, Bhor, azi fields), when given, takes the field's place. Records the components in `state`
(the derivatives' Bhor and azi), when given."""
function _set_observer_field!(atmosphere::Atmosphere3D,values;prior=nothing,state=nothing)
    B=atmosphere.magnetic_field; B===nothing && throw(ArgumentError("field controls requested but B is unavailable"))
    _set_field_components!(B,observer_axes(atmosphere.grid.frame),get(values,:Blos,nothing),get(values,:Bhor,nothing),
        get(values,:azi,nothing),prior,state)
    atmosphere
end
"""`_set_observer_field!` of the components given apart (`nothing`: the field's own), without a container for them."""
function _set_observer_field!(atmosphere::Atmosphere3D,l0,h0,a0;prior=nothing,state=nothing)
    B=atmosphere.magnetic_field; B===nothing && throw(ArgumentError("field controls requested but B is unavailable"))
    _set_field_components!(B,observer_axes(atmosphere.grid.frame),l0,h0,a0,prior,state)
    atmosphere
end
function _set_field_components!(B,frame_axes,l0,h0,a0,prior,state)
    @inbounds for i in CartesianIndices(B.Bx)
        axes=_axes_at(frame_axes,i)
        l,h,az=prior===nothing ? observer_field(axes,B.Bx[i],B.By[i],B.Bz[i]) : (prior[1][i],prior[2][i],prior[3][i])
        l0===nothing || (l=l0[i]); h0===nothing || (h=h0[i]); a0===nothing || (az=a0[i])
        B.Bx[i],B.By[i],B.Bz[i]=local_field(axes,l,h,az)
        state===nothing || (state[1][i]=h; state[2][i]=az)
    end
    nothing
end

"""A control and a local component describe one vector twice: reject vlos, vx_sky, vy_sky with vx, vy, vz, and Blos,
Bhor, azi with Bx, By, Bz (design §4)."""
function _check_velocity_controls(variables)
    any(v->v in variables,VELOCITY_CONTROLS) && any(v->v in variables,(:vx,:vy,:vz)) && throw(ArgumentError(
        "observer-frame velocity controls (vlos, vx_sky, vy_sky) overlap the vx/vy/vz controls; control one set"))
    any(v->v in variables,FIELD_CONTROLS) && any(v->v in variables,(:Bx,:By,:Bz)) && throw(ArgumentError(
        "observer-frame field controls (Blos, Bhor, azi) overlap the Bx/By/Bz controls; control one set"))
    nothing
end

"""Apply global coarse controls directly to the current rank-owned tile."""
function apply_control_maps!(distributed::DistributedAtmosphere,layout::ControlMapLayout,
                             parameters::AbstractVector;work=nothing,field_reference=nothing)
    _check_parameter_length(layout,parameters)
    l0=h0=a0=nothing
    for spec in layout.specs
        field=parameter_nodefield(layout,parameters,spec.variable)
        # `work(variable)`: a tile-sized field to expand into (the problem's), else a new one
        expanded=work===nothing ? expand_nodes(field,distributed.global_grid,distributed.tile) :
            expand_nodes!(work(spec.variable),field,distributed.global_grid,distributed.tile)
        if spec.variable in VELOCITY_CONTROLS
            _set_vlos!(distributed.local_atmosphere,expanded,spec.variable)
        elseif spec.variable===:Blos
            l0=expanded
        elseif spec.variable===:Bhor
            h0=expanded
        elseif spec.variable===:azi
            a0=expanded
        else
            copyto!(_control_destination(distributed.local_atmosphere,spec.variable),expanded)
        end
    end
    ref=field_reference
    (l0===nothing && h0===nothing && a0===nothing) || _set_observer_field!(distributed.local_atmosphere,l0,h0,a0;
        prior=ref===nothing ? nothing : (ref[:Blos_prior],ref[:Bhor_prior],ref[:azi_prior]),
        state=ref===nothing ? nothing : (ref[:Bhor_state],ref[:azi_state]))
    all(isfinite,distributed.local_atmosphere.temperature) || throw(ArgumentError("control expansion produced invalid temperature"))
    minimum(distributed.local_atmosphere.temperature)>0 || throw(ArgumentError("control expansion produced non-positive temperature"))
    distributed
end

struct _ThermodynamicTrialReference{A,C}
    pgas::A; rho::A; ne::A; z::A; logtau500::A; chi500::C   # chi500 is absent without an HSEMHS equilibrium
end
_trial_copy(value)=value===nothing ? nothing : copy(value)

"""Distributed Phase 5 objective and reusable forward workspace."""
struct DistributedInversionProblem{M,W,D,O,R,T,A}
    model::M
    workspace::W
    distributed::D
    observation::O
    regularization::R
    dx_m::T
    dy_m::T
    thermodynamic_reference::A
    active_residual_count::Int
    control_reference::Dict{Symbol,Array{T,3}}
    reference_id::String
    correction_signature::String
    prepared_initial_available::Base.RefValue{Bool}
    # what the workspace holds: the parameters of the last complete `evaluate_objective!`, whether the equilibrium
    # recorded, and that evaluation; cleared by every change of the controls (`apply_control_maps!`)
    evaluated::Base.RefValue{Any}
    # tile-sized fields of the control maps (expanded values, clamp masks, masked cotangents, tangents), by role and
    # variable (`_control_work`): made by the first use and reused, so that no control step allocates them
    control_work::Dict{Tuple{Symbol,Symbol},Array{T,3}}
    # (layout, its signature) of the last layout serialized: the same layout object is not serialized again (the signature
    # lists every initial node value), so evaluations and checkpoints do not allocate for it; nothing before the first
    checked_layout::Base.RefValue{Any}
end
"""The problem's tile-sized work field for (`role`, `variable`), made by its first use (contents: the caller's)."""
_control_work(problem::DistributedInversionProblem,role::Symbol,variable::Symbol)=
    get!(()->similar(problem.distributed.local_atmosphere.temperature),problem.control_work,(role,variable))

function DistributedInversionProblem(model,workspace,distributed::DistributedAtmosphere,
        observation::ObservationCube,regularization::RegularizationSpec,dx_m::Real,dy_m::Real,
        context::ParallelContext;control_layout=nothing,reference_id="")
    size(workspace.output.data)==size(observation.spectrum.data) || throw(DimensionMismatch(
        "rank-local synthesis and observation shapes differ"))
    dx_m>0 && dy_m>0 || throw(ArgumentError("objective pixel spacings must be positive"))
    local_count=count(>(0),observation.inversion_weights)
    active=allreduce_sum(local_count,context)
    active>0 || throw(ArgumentError("at least one inversion weight must be positive"))
    a=distributed.local_atmosphere
    reference=_ThermodynamicTrialReference(_trial_copy(a.pgas),_trial_copy(a.rho),_trial_copy(a.ne),_trial_copy(a.z),
        _trial_copy(a.logtau500),_trial_copy(a.chi500))
    T=eltype(a.temperature)
    controls=Dict{Symbol,Array{T,3}}()
    if control_layout!==nothing
        _check_velocity_controls([spec.variable for spec in control_layout.specs])
        for spec in control_layout.specs
            controls[spec.variable]=copy(_control_values(a,spec.variable))
            if spec.variable in VELOCITY_CONTROLS && _aligned_velocity(a,spec.variable)===nothing
                # immutable prior of every component: each trial is v_prior + Σ δ_c u_c (design §4)
                controls[:vlos_prior_vx]=copy(a.vx); controls[:vlos_prior_vy]=copy(a.vy); controls[:vlos_prior_vz]=copy(a.vz)
            end
        end
        if any(spec->spec.variable in FIELD_CONTROLS,control_layout.specs)
            # the start's field in the observer's frame: the components no control sets stay at it; Bhor and azi of the
            # current state for the derivatives
            for q in FIELD_CONTROLS; controls[Symbol(q,:_prior)]=_control_values(a,q); end
            controls[:Bhor_state]=copy(controls[:Bhor_prior]); controls[:azi_state]=copy(controls[:azi_prior])
        end
        valid=all(all(v->isfinite(v)&&spec.lower<=v<=spec.upper,controls[spec.variable]) for spec in control_layout.specs)
        allreduce_sum(valid ? 1 : 0,context)==context.size || throw(ArgumentError(
            "starting atmosphere violates physical control bounds; it will not be clipped"))
        isempty(reference_id) && throw(ArgumentError("correction mapping requires a reference atmosphere ID"))
    end
    layout_signature=control_layout===nothing ? "" : _layout_signature(control_layout)
    signature=control_layout===nothing ? "absolute-v1" : "corrections-v1:" * layout_signature
    DistributedInversionProblem{typeof(model),typeof(workspace),typeof(distributed),typeof(observation),
        typeof(regularization),T,typeof(reference)}(model,workspace,distributed,observation,regularization,
        T(dx_m),T(dy_m),reference,active,controls,String(reference_id),signature,
        Ref(control_layout!==nothing && hasproperty(model,:prepared_equilibrium) &&
            model.prepared_equilibrium[]!==nothing),Ref{Any}(nothing),Dict{Tuple{Symbol,Symbol},Array{T,3}}(),
        Ref{Any}(control_layout===nothing ? nothing : (control_layout,layout_signature)))
end

"""The evaluation the workspace still holds at `parameters`: that of the last complete `evaluate_objective!`, when no
control changed since and, with `recorded`, the equilibrium recorded its adjoint state. `nothing` otherwise. The same
on every rank (the parameters are replicated)."""
function last_evaluation(problem::DistributedInversionProblem,parameters;recorded::Bool=false)
    held=problem.evaluated[]
    held===nothing || held.parameters!=parameters || (recorded && !held.recorded) ? nothing : held.evaluation
end

function _restore_trial_reference!(problem::DistributedInversionProblem)
    atmosphere=problem.distributed.local_atmosphere; ref=problem.thermodynamic_reference
    for name in (:pgas,:rho,:ne,:z,:logtau500,:chi500)
        source=getfield(ref,name)
        if source===nothing
            setfield!(atmosphere,name,nothing)
        else
            destination=getfield(atmosphere,name)
            destination===nothing ? setfield!(atmosphere,name,copy(source)) : copyto!(destination,source)
        end
    end
    atmosphere
end

"""Whether the problem's controls are corrections to the start (`node_model = "correction"`) rather than the values."""
_correction_model(problem)=startswith(problem.correction_signature,"corrections")

"""
The value model's field state when it has field controls: the start's components in the observer's frame (the components
no control sets stay at them, so that a zero Bhor does not lose the azimuth) and the state's Bhor and azi (the derivatives'),
made at the first control step, on the start atmosphere, and kept in `control_reference`. `nothing` without field controls.
"""
function _field_reference!(problem,layout)
    any(spec->spec.variable in FIELD_CONTROLS,layout.specs) || return nothing
    ref=problem.control_reference; haskey(ref,:Bhor_state) && return ref
    a=problem.distributed.local_atmosphere
    for q in FIELD_CONTROLS; ref[Symbol(q,:_prior)]=_control_values(a,q); end
    ref[:Bhor_state]=copy(ref[:Bhor_prior]); ref[:azi_state]=copy(ref[:azi_prior])
    ref
end

"""Apply node *increments* to an immutable rank-owned starting field.

The packed coordinates retain physical node units for solver scaling/bounds;
`parameters - spec.initial` are the corrections and are initially zero.
The bare distributed overload remains an absolute-field interpolation utility.

The bounds bind the nodes and also every point of the interpolated field: a point the corrections carry past
`spec.lower`/`spec.upper` is held at the bound (`_control_clamp_mask` gives the matching gradient), so one point at a
bound never blocks the step of every other control.
"""
function apply_control_maps!(problem::DistributedInversionProblem,layout::ControlMapLayout,parameters)
    problem.evaluated[]=nothing
    !_correction_model(problem) && return apply_control_maps!(problem.distributed,layout,parameters;
        work=v->_control_work(problem,:values,v),field_reference=_field_reference!(problem,layout))
    # the problem's own layout matches by construction (its signature was made from it); any other is compared once
    held=problem.checked_layout[]
    if held===nothing || first(held)!==layout
        sig=_layout_signature(layout)
        (startswith(problem.correction_signature,"corrections-v1:") && endswith(problem.correction_signature,sig) &&
            ncodeunits(problem.correction_signature)==15+ncodeunits(sig)) || throw(ArgumentError(
            "correction layout changed; start a fresh problem and optimizer history when refining nodes"))
        problem.checked_layout[]=(layout,sig)             # cached only once it matched
    end
    _check_parameter_length(layout,parameters)
    a=problem.distributed.local_atmosphere; ref=problem.control_reference
    haskey(ref,:vlos_prior_vx) && (a.vx.=ref[:vlos_prior_vx]; a.vy.=ref[:vlos_prior_vy]; a.vz.=ref[:vlos_prior_vz])
    l0=h0=a0=nothing                                   # the field components controlled, if any
    for (spec,indices) in zip(layout.specs,layout.ranges)
        values=clamp!(_unclamped_control_values(problem,spec,indices,parameters),spec.lower,spec.upper)
        if spec.variable in VELOCITY_CONTROLS && _aligned_velocity(a,spec.variable)===nothing
            values.-=ref[spec.variable]                # the correction, in the control's own work field
            _add_along!(a,velocity_axis(a.grid.frame,spec.variable),values,false)
        elseif spec.variable in VELOCITY_CONTROLS
            copyto!(_aligned_velocity(a,spec.variable),values)
        elseif spec.variable===:Blos
            l0=values
        elseif spec.variable===:Bhor
            h0=values
        elseif spec.variable===:azi
            a0=values
        else
            copyto!(_control_destination(a,spec.variable),values)
        end
    end
    (l0===nothing && h0===nothing && a0===nothing) || _set_observer_field!(a,l0,h0,a0;
        prior=(ref[:Blos_prior],ref[:Bhor_prior],ref[:azi_prior]),state=(ref[:Bhor_state],ref[:azi_state]))
    problem.distributed
end

"""The rank-local field of control `spec` (packed at `indices` of `parameters`) before the bounds: start plus correction,
into `out` (by default the problem's work field of this control's values)."""
function _unclamped_control_values(problem::DistributedInversionProblem,spec,indices,parameters;
        out=_control_work(problem,:values,spec.variable))
    # the corrections in the problem's node-sized buffer of this control (no copy of the parameters per call)
    delta=get!(()->similar(spec.initial),problem.control_work,(:nodes,spec.variable))
    size(delta)==size(spec.initial) || (delta=problem.control_work[(:nodes,spec.variable)]=similar(spec.initial))
    @views delta.=reshape(parameters[indices],size(spec.initial)).-spec.initial
    expand_nodes!(out,NodeField(delta,spec.nodes,spec.kind),problem.distributed.global_grid,problem.distributed.tile)
    out.+=problem.control_reference[spec.variable]
end

"""1 where control `spec`'s field is inside its bounds before clamping, 0 where `apply_control_maps!` holds it at a
bound: the derivative of the clamp, applied to the field cotangent (the problem's work field of this control's mask)."""
function _control_clamp_mask(problem::DistributedInversionProblem,layout::ControlMapLayout,spec,parameters)
    index=findfirst(s->s===spec,layout.specs)
    values=_unclamped_control_values(problem,spec,layout.ranges[index],parameters;out=_control_work(problem,:mask,spec.variable))
    T=eltype(values)
    map!(v->spec.lower<=v<=spec.upper ? one(T) : zero(T),values,values)
end

"""The cotangent of control `spec`'s field from the atmosphere cotangent `bar`, times its clamp mask in the correction
model, in the problem's work field (`bar`'s own fields are never changed)."""
function _masked_control_bar(bar,spec,problem,layout,parameters)
    out=_control_work(problem,:bar,spec.variable)
    field=_control_bar(bar,spec.variable,problem;out)
    !_correction_model(problem) && return field
    out.=field.*_control_clamp_mask(problem,layout,spec,parameters)
end

function _physical_controls_valid(problem,layout,context)
    !_correction_model(problem) && return true
    valid=all(all(v->isfinite(v)&&spec.lower<=v<=spec.upper,
        _control_values(problem.distributed.local_atmosphere,spec.variable)) for spec in layout.specs)
    allreduce_sum(valid ? 1 : 0,context)==context.size
end

# Camera datasets are part of the mapping, so a restart with other datasets, views or data is rejected: `camera` holds the
# operator and the data, `camera_operator` the operator alone.
"""The problem's equilibrium backend, or nothing."""
_problem_equilibrium(problem)=hasproperty(problem,:model) && hasproperty(problem.model,:equilibrium) ? problem.model.equilibrium : nothing
"""What every solver checkpoint keeps of the equilibrium backend (`equilibrium_run_state`; only rank 0 writes)."""
_checkpoint_equilibrium_state(problem)=equilibrium_run_state(_problem_equilibrium(problem))
"""A restart (collective, after the checkpoint is read and broadcast): the equilibrium backend's frozen boundary values
back from the checkpoint's `payload` (`restore_equilibrium_run_state!`). The prepared initial equilibrium and the last
evaluation are then not reused."""
function _restore_checkpoint_equilibrium!(problem,payload,context)
    state=hasproperty(payload,:equilibrium_state) ? payload.equilibrium_state : nothing
    backend=_problem_equilibrium(problem)
    restore_equilibrium_run_state!(backend,state,problem.distributed,context) || return false
    problem.prepared_initial_available[]=false; problem.evaluated[]=nothing
    true
end

function _checkpoint_mapping(problem)
    m=(mapping=problem.correction_signature,reference_id=problem.reference_id)
    problem.model.observation isa CameraObservation || return m
    merge(m,(camera=_camera_checkpoint_signature(problem.model),camera_operator=_camera_checkpoint_signature(problem.model;data=false)))
end
"""Refuses a checkpoint of another atmosphere reference, control representation or camera operator, and with `observations`
(a restart) of other observed data; without (a fresh start from its controls, `initial_controls_checkpoint`) the data may
differ. A checkpoint of a run without camera datasets (an observation file of the old form) records neither: it is
checked, as by the run that wrote it, for its atmosphere reference and control representation alone."""
function _check_checkpoint_mapping(payload,problem;observations::Bool=true)
    hasproperty(payload,:control_mapping) || throw(ArgumentError("checkpoint has no control mapping; old checkpoints require a fresh run"))
    saved=payload.control_mapping;now=_checkpoint_mapping(problem)
    hasproperty(saved,:mapping) && saved.mapping!=now.mapping &&
        (saved=merge(saved,(mapping=_present_velocity_names(saved.mapping,_problem_frame(problem)),)))
    hasproperty(saved,:camera) || (now=Base.structdiff(now,NamedTuple{(:camera,:camera_operator)}))
    # a camera checkpoint of before camera_operator keeps its operator in one hash with the data: it cannot be checked alone
    !observations && hasproperty(now,:camera_operator) && !hasproperty(saved,:camera_operator) && throw(ArgumentError(
        "the checkpoint was written before observations and the camera operator were told apart: its operator cannot be "*
        "checked; start without initial_controls_checkpoint"))
    without(m)=Base.structdiff(m,NamedTuple{(:camera,)})
    (observations ? saved==now : without(saved)==without(now)) || throw(ArgumentError(observations ?
        "checkpoint atmosphere reference, control representation, camera operator or observed data differ; old checkpoints require a fresh run" :
        "checkpoint atmosphere reference, control representation or camera operator differ"))
end

struct ObjectiveComponents{T<:AbstractFloat}
    total::T
    data::T
    regularization::T
    regularization_terms::Dict{Symbol,T}
end

struct ObjectiveEvaluation{T<:AbstractFloat,F,G}
    components::ObjectiveComponents{T}
    equilibrium::F
    timings::G
end

"""Evaluate normalized chi-square plus the configured 3D regularization.

All ranks call this function. Spectral and regularization terms are reduced
over MPI; the returned components are therefore identical on every rank.
"""
function evaluate_objective!(problem::DistributedInversionProblem,layout::ControlMapLayout,
        parameters::AbstractVector,context::ParallelContext)
    trial=collect(parameters); project_parameters!(trial,layout)
    trial==parameters || throw(ArgumentError("objective parameters violate declared bounds"))
    _restore_trial_reference!(problem)
    apply_control_maps!(problem,layout,trial)
    if !_physical_controls_valid(problem,layout,context)
        T=eltype(parameters)
        return ObjectiveEvaluation(ObjectiveComponents(T(Inf),T(Inf),zero(T),Dict{Symbol,T}()),nothing,nothing)
    end
    reuse_prepared=problem.prepared_initial_available[] && trial==initial_parameters(layout)
    problem.prepared_initial_available[]=false
    # a recording solver (LM) needs the equilibrium's adjoint record: redo the equilibrium, keep the prepared populations
    forward_result=forward!(problem.workspace,problem.model,problem.distributed,context;
        reuse_prepared=reuse_prepared,
        reconstruct_prepared=reuse_prepared && equilibrium_recording(problem.model.equilibrium))
    # a trial whose FFNO input is not finite is infeasible: Inf, which every line search rejects (collective)
    if !forward_result.valid && forward_result.reason===:nonfinite_features
        T=eltype(parameters)
        return ObjectiveEvaluation(ObjectiveComponents(T(Inf),T(Inf),zero(T),Dict{Symbol,T}()),forward_result.equilibrium,
            forward_result.timings)
    end
    # an MHS solve that did not converge ([equilibrium] on_nonconvergence = "reject_trial"), or a prescribed-density state
    # outside the EOS tables: an infeasible trial (`equilibrium_rejects_trial`)
    if !forward_result.valid && forward_result.reason===:equilibrium &&
            equilibrium_rejects_trial(problem.model.equilibrium,forward_result.equilibrium)
        T=eltype(parameters)
        return ObjectiveEvaluation(ObjectiveComponents(T(Inf),T(Inf),zero(T),Dict{Symbol,T}()),forward_result.equilibrium,
            forward_result.timings)
    end
    # any other invalid equilibrium is a collective error
    forward_result.valid || throw(ArgumentError("equilibrium reconstruction failed: $(forward_result.equilibrium.reason); "*
        join(forward_result.equilibrium.messages,"; ")))
    data=distributed_chi2(forward_result.spectrum,problem.observation,context)/problem.active_residual_count
    reg=distributed_regularization_penalty(problem.distributed,problem.regularization,
        problem.dx_m,problem.dy_m,context;work=_regularization_work(problem,context))
    T=promote_type(typeof(data),typeof(reg.total))
    terms=Dict{Symbol,T}(key=>T(value) for (key,value) in reg.terms)
    components=ObjectiveComponents(T(data+reg.total),T(data),T(reg.total),terms)
    # a trial whose synthesis or penalty is not finite (a degenerate formal solution, a pathological atmosphere) is
    # infeasible: Inf, which every line search rejects; the sums are global, so every rank agrees
    if !all(isfinite,(components.total,components.data,components.regularization))
        _forward_stage(context,"event=nonfinite_objective data=$(components.data) regularization=$(components.regularization)")
        return ObjectiveEvaluation(ObjectiveComponents(T(Inf),T(Inf),zero(T),Dict{Symbol,T}()),forward_result.equilibrium,
            forward_result.timings)
    end
    _log_dataset_chi2(problem.model.observation,forward_result.spectrum.data,problem.observation,problem.distributed,
        problem.active_residual_count,context)
    evaluation=ObjectiveEvaluation(components,forward_result.equilibrium,forward_result.timings)
    problem.evaluated[]=(parameters=copy(trial),recorded=equilibrium_recorded(problem.model.equilibrium),
        evaluation=evaluation)
    evaluation
end

Base.@kwdef struct PrototypeSolverOptions
    max_iterations::Int=20
    initial_step::Float64=0.25
    step_shrink::Float64=0.5
    minimum_step::Float64=1e-3
    improvement_tolerance::Float64=1e-8
    maximum_evaluations::Int=typemax(Int)
    checkpoint_every::Int=1
    checkpoint_path::String=""
end

function _validate(options::PrototypeSolverOptions)
    options.max_iterations>=0 || throw(ArgumentError("max_iterations must be non-negative"))
    options.initial_step>0 || throw(ArgumentError("initial_step must be positive"))
    0<options.step_shrink<1 || throw(ArgumentError("step_shrink must be between zero and one"))
    options.minimum_step>0 || throw(ArgumentError("minimum_step must be positive"))
    options.improvement_tolerance>=0 || throw(ArgumentError("improvement_tolerance must be non-negative"))
    options.maximum_evaluations>0 || throw(ArgumentError("maximum_evaluations must be positive"))
    options.checkpoint_every>0 || throw(ArgumentError("checkpoint_every must be positive"))
    options
end

struct PrototypeIterationRecord{T<:AbstractFloat}
    iteration::Int
    evaluations::Int
    total::T
    data::T
    regularization::T
    maximum_scaled_step::T
    accepted::Bool
    accepted_coordinate::Int
    accepted_direction::Int
end

mutable struct PrototypeSolverState{T<:AbstractFloat}
    schema_version::VersionNumber
    iteration::Int
    evaluations::Int
    parameters::Vector{T}
    scaled_steps::Vector{T}
    objective::T
    data_term::T
    regularization_term::T
    history::Vector{PrototypeIterationRecord{T}}
    converged::Bool
end

struct PrototypeInversionResult{T<:AbstractFloat,E}
    state::PrototypeSolverState{T}
    evaluation::E
end

"""Write the rank-0 Phase 5 convergence bundle as TOML plus CSV history."""
function write_prototype_diagnostics(directory::AbstractString,result::PrototypeInversionResult,
        layout::ControlMapLayout,context::ParallelContext;metadata::AbstractDict=Dict())
    isroot(context) || return nothing
    root=abspath(directory); mkpath(root)
    summary_path=joinpath(root,"summary.toml")
    history_path=joinpath(root,"objective_history.csv")
    controls=[Dict{String,Any}(
        "variable"=>string(spec.variable),"shape"=>collect(size(spec.initial)),
        "nodes"=>spec.nodes,"node_kind"=>string(spec.kind),"node_unit"=>vertical_unit(spec.kind),"lower"=>spec.lower,"upper"=>spec.upper,
        "scale"=>spec.scale,"final_values"=>collect(result.state.parameters[range]))
        for (spec,range) in zip(layout.specs,layout.ranges)]
    summary=Dict{String,Any}(
        "schema_version"=>string(result.state.schema_version),
        "iteration"=>result.state.iteration,"evaluations"=>result.state.evaluations,
        "converged"=>result.state.converged,"objective"=>result.state.objective,
        "data_term"=>result.state.data_term,"regularization_term"=>result.state.regularization_term,
        "mpi_ranks"=>context.size,"threads_per_rank"=>Threads.nthreads(),
        "controls"=>controls,"metadata"=>Dict(string(k)=>v for (k,v) in metadata))
    open(summary_path,"w") do io; TOML.print(io,summary;sorted=true); end
    open(history_path,"w") do io
        println(io,"iteration,evaluations,total,data,regularization,maximum_scaled_step,accepted,coordinate,direction")
        for record in result.state.history
            println(io,join((record.iteration,record.evaluations,record.total,record.data,
                record.regularization,record.maximum_scaled_step,record.accepted,
                record.accepted_coordinate,record.accepted_direction),','))
        end
    end
    (summary=summary_path,history=history_path)
end

"""The layout's signature: the problem's cached one for its checked layout (`checked_layout`, set only by a successful
check in `apply_control_maps!` or at construction), else serialized anew."""
function _layout_signature(problem::DistributedInversionProblem,layout::ControlMapLayout)
    held=problem.checked_layout[]
    held!==nothing && first(held)===layout ? last(held) : _layout_signature(layout)
end
_layout_signature(problem,layout::ControlMapLayout)=_layout_signature(layout)
function _layout_signature(layout::ControlMapLayout)
    signature=join((string(spec.variable,"|",size(spec.initial),"|",spec.kind,"[",vertical_unit(spec.kind),"]:",join(repr.(spec.nodes),","),
        "|",repr(spec.lower),"|",repr(spec.upper),"|",repr(spec.scale),"|",join(repr.(vec(spec.initial)),",")) for spec in layout.specs),";")
    # the held controls belong to the mapping (a checkpoint with other fixed nodes is another problem); none: as before
    isempty(layout.held) ? signature : signature*";held:"*join(findall(layout.held),",")
end
"""A checkpoint's layout (or correction-mapping) signature in the present control names. Checkpoints written before the
observer-frame controls name the velocity controls vz, vx, vy; on an observer frame of the box's own axes (ẑ, x̂, ŷ: μ = 1)
those are vlos, vx_sky, vy_sky exactly and are read as such. On any other frame the signature is left as it is."""
function _present_velocity_names(signature::AbstractString,frame)
    frame isa ViewGeometry && observer_axes(frame)==((0.0,0.0,1.0),(1.0,0.0,0.0),(0.0,1.0,0.0)) || return String(signature)
    # a variable name begins a control's entry (after ";", or "corrections-v1:") and ends at its "|"
    replace(signature,r"(^|;|:)vz\|"=>s"\1vlos|",r"(^|;|:)vx\|"=>s"\1vx_sky|",r"(^|;|:)vy\|"=>s"\1vy_sky|")
end
_problem_frame(problem)=hasproperty(problem,:distributed) ? problem.distributed.global_grid.frame : nothing
"""Whether a checkpoint's control layout is `layout`, as written or read in the present control names on the problem's
frame (a layout that still names vz, vx, vy compares as written)."""
_same_layout(saved::AbstractString,layout,problem)=(now=_layout_signature(layout);
    saved==now || _present_velocity_names(saved,_problem_frame(problem))==now)

function _save_prototype_checkpoint(path,layout,state,manifest,context,problem)
    isempty(path) && return nothing
    if isroot(context)
        mkpath(dirname(abspath(path)))
        checkpoint!(path,(kind=:phase5_prototype,layout_signature=_layout_signature(problem,layout),control_mapping=_checkpoint_mapping(problem),state=state,
            equilibrium_state=_checkpoint_equilibrium_state(problem));
            manifest=manifest)
    end
    barrier(context); path
end

function _restore_prototype_checkpoint(path,layout,manifest,context,problem)
    isempty(path) && throw(ArgumentError("restart requires checkpoint_path"))
    payload=_checkpoint_read_collectively(context) do
        restored=restore_checkpoint(path;expected=manifest)
        state_payload=restored.state
        _check_checkpoint_mapping(state_payload,problem)
        state_payload.kind===:phase5_prototype || throw(ArgumentError("checkpoint is not a Phase 5 prototype state"))
        _same_layout(state_payload.layout_signature,layout,problem) || throw(ArgumentError(
            "checkpoint control-map layout differs from requested layout"))
        state_payload
    end
    _restore_checkpoint_equilibrium!(problem,payload,context)
    payload.state
end

function _candidate(layout,state,coordinate,direction)
    scaled=scaled_parameters(layout,state.parameters)
    scaled[coordinate]+=direction*state.scaled_steps[coordinate]
    _physical_from_scaled(layout,scaled)
end

"""Run the deterministic bounded Phase 5 pattern-search prototype.

Rank 0 proposes and accepts trials; every rank evaluates the same distributed
objective. `restart=true` resumes a completed-iteration checkpoint and can use
a different compatible MPI/thread topology.
"""
function prototype_invert!(problem::DistributedInversionProblem,layout::ControlMapLayout,
        context::ParallelContext;initial=initial_parameters(layout),
        options::PrototypeSolverOptions=PrototypeSolverOptions(),restart::Bool=false,
        manifest::CapabilityManifest=problem.model.capabilities)
    _validate(options)
    state,current=if restart
        restored=_restore_prototype_checkpoint(options.checkpoint_path,layout,manifest,context,problem)
        restored_current=evaluate_objective!(problem,layout,restored.parameters,context)
        isapprox(restored_current.components.total,restored.objective;rtol=1e-12,atol=1e-12) ||
            throw(ErrorException("restart objective differs from checkpointed objective"))
        (restored,restored_current)
    else
        parameters=mpi_broadcast(isroot(context) ? collect(initial) : nothing,context)
        _check_parameter_length(layout,parameters); project_parameters!(parameters,layout)
        evaluation=evaluate_objective!(problem,layout,parameters,context)
        T=eltype(parameters)
        created=PrototypeSolverState(v"1.0.0",0,1,parameters,fill(T(options.initial_step),length(parameters)),
            T(evaluation.components.total),T(evaluation.components.data),T(evaluation.components.regularization),
            PrototypeIterationRecord{T}[],false)
        (created,evaluation)
    end
    _check_parameter_length(layout,state.parameters)
    state.schema_version==v"1.0.0" || throw(ArgumentError("unsupported prototype checkpoint schema $(state.schema_version)"))
    state.iteration<=options.max_iterations || throw(ArgumentError(
        "checkpoint iteration $(state.iteration) exceeds requested max_iterations $(options.max_iterations)"))
    for iteration in state.iteration+1:options.max_iterations
        state.evaluations>=options.maximum_evaluations && break
        best_total=state.objective; best_evaluation=current; best_parameters=state.parameters
        best_coordinate=0; best_direction=0
        for coordinate in eachindex(state.parameters),direction in (-1,1)
            state.evaluations>=options.maximum_evaluations && break
            candidate=mpi_broadcast(isroot(context) ? _candidate(layout,state,coordinate,direction) : nothing,context)
            candidate==state.parameters && continue
            evaluation=evaluate_objective!(problem,layout,candidate,context); state.evaluations+=1
            threshold=options.improvement_tolerance*max(abs(best_total),1.0)
            if evaluation.components.total<best_total-threshold
                best_total=evaluation.components.total; best_evaluation=evaluation
                best_parameters=candidate; best_coordinate=coordinate; best_direction=direction
            end
        end
        decision=mpi_broadcast(isroot(context) ? (parameters=best_parameters,coordinate=best_coordinate,
            direction=best_direction,total=best_total) : nothing,context)
        accepted=decision.coordinate!=0
        if accepted
            state.parameters=decision.parameters; current=best_evaluation
            state.objective=current.components.total; state.data_term=current.components.data
            state.regularization_term=current.components.regularization
        else
            state.scaled_steps.*=options.step_shrink
            current=evaluate_objective!(problem,layout,state.parameters,context); state.evaluations+=1
        end
        state.iteration=iteration
        push!(state.history,PrototypeIterationRecord(iteration,state.evaluations,state.objective,
            state.data_term,state.regularization_term,maximum(state.scaled_steps),accepted,
            decision.coordinate,decision.direction))
        state.converged=maximum(state.scaled_steps)<=options.minimum_step
        if iteration%options.checkpoint_every==0 || state.converged
            _save_prototype_checkpoint(options.checkpoint_path,layout,state,manifest,context,problem)
        end
        state.converged && break
    end
    current=evaluate_objective!(problem,layout,state.parameters,context)
    isempty(options.checkpoint_path) || _save_prototype_checkpoint(options.checkpoint_path,layout,state,manifest,context,problem)
    PrototypeInversionResult(state,current)
end

struct DirectionalDerivativeEstimate{T<:AbstractFloat}
    step::T
    fplus::T
    fminus::T
    derivative::T
end

struct DirectionalDerivativeReport{T<:AbstractFloat}
    estimates::Vector{DirectionalDerivativeEstimate{T}}
    relative_change::T
end

"""Centered finite-difference validation in scaled optimizer coordinates.

The direction is normalized internally. Every `x +/- h*d` point must remain
inside the declared bounds; clipping would invalidate the centered estimate.
The central atmosphere is restored before returning.
"""
function centered_directional_validation(problem::DistributedInversionProblem,
        layout::ControlMapLayout{T},parameters::AbstractVector,direction::AbstractVector,
        context::ParallelContext;steps=(1e-3,5e-4)) where T
    _check_parameter_length(layout,parameters); _check_parameter_length(layout,direction)
    all(>(0),steps) || throw(ArgumentError("finite-difference steps must be positive"))
    norm_direction=norm(direction); norm_direction>0 || throw(ArgumentError("direction cannot be zero"))
    d=T.(direction)./T(norm_direction); center=scaled_parameters(layout,parameters)
    estimates=DirectionalDerivativeEstimate{T}[]
    for raw_h in steps
        h=T(raw_h); plus=_physical_from_scaled(layout,center.+h.*d); minus=_physical_from_scaled(layout,center.-h.*d)
        isapprox(scaled_parameters(layout,plus),center.+h.*d;rtol=1e-12,atol=10eps(T)) ||
            throw(ArgumentError("positive directional trial crosses a bound"))
        isapprox(scaled_parameters(layout,minus),center.-h.*d;rtol=1e-12,atol=10eps(T)) ||
            throw(ArgumentError("negative directional trial crosses a bound"))
        fplus=evaluate_objective!(problem,layout,plus,context).components.total
        fminus=evaluate_objective!(problem,layout,minus,context).components.total
        push!(estimates,DirectionalDerivativeEstimate(h,T(fplus),T(fminus),T((fplus-fminus)/(2h))))
    end
    evaluate_objective!(problem,layout,parameters,context)
    relative=length(estimates)<2 ? zero(T) : abs(estimates[end].derivative-estimates[end-1].derivative)/
        max(abs(estimates[end].derivative),abs(estimates[end-1].derivative),eps(T))
    DirectionalDerivativeReport(estimates,T(relative))
end

function _checkpoint_read_collectively(read_state,context)
    result=mpi_broadcast(if isroot(context)
        try
            (ok=true,value=read_state(),message="")
        catch exception
            (ok=false,value=nothing,message=sprint(showerror,exception))
        end
    else
        nothing
    end,context)
    result.ok || throw(ArgumentError(result.message))
    result.value
end

"""Start a refined correction stage from the accepted full atmosphere.

This preserves unresolved structure exactly. Pass the returned problem/layout
into a fresh solver; optimizer history and old checkpoints are not transferable.
"""
function refine_control_maps(problem::DistributedInversionProblem,layout::ControlMapLayout,
        parameters::AbstractVector,context::ParallelContext;kwargs...)
    !_correction_model(problem) && throw(ArgumentError("refinement stage requires a correction-based problem"))
    accepted=evaluate_objective!(problem,layout,parameters,context)
    isfinite(accepted.components.total) || throw(ArgumentError("cannot refine an infeasible atmosphere"))
    refined=refine_control_maps(layout,parameters;kwargs...)
    reference_id=bytes2hex(SHA.sha256(problem.reference_id * ":" * _layout_signature(layout) * ":" * join(repr.(parameters),",")))
    next_problem=DistributedInversionProblem(problem.model,problem.workspace,problem.distributed,
        problem.observation,problem.regularization,problem.dx_m,problem.dy_m,context;
        control_layout=refined.layout,reference_id=reference_id)
    (problem=next_problem,layout=refined.layout,parameters=refined.parameters)
end
