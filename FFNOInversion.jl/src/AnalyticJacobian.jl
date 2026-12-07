"""Capability contract: an analytic pullback must never invoke numerical perturbations."""
supports_analytic_derivatives(model)=false
supports_analytic_derivatives(::MockPopulationModel)=true
supports_analytic_derivatives(model::FSDPFFNOModel)=model.service.backend in (:FULL_SHARD_H_SLAB,:BATCHED_AD)
supports_analytic_derivatives(model::MeshPopulationModel)=model.adaptive===nothing && supports_analytic_derivatives(model.inner)
supports_analytic_derivatives(model::LocalDistributedPopulationModel)=supports_analytic_derivatives(model.model)
supports_analytic_derivatives(model::RootDistributedPopulationModel)=model.root_model===nothing || supports_analytic_derivatives(model.root_model)
supports_analytic_derivatives(model::CompositeDistributedPopulationModel)=all(supports_analytic_derivatives,values(model.models))
supports_analytic_derivatives(::TabulatedOpacityModel)=true
supports_analytic_derivatives(::FFNOTransition)=true
supports_analytic_derivatives(model::KuruczLTEModel)=_kurucz_supported_eos(model.eos)
supports_analytic_derivatives(::MockIntensitySynthesizer)=true
supports_analytic_derivatives(model::MixedIntensitySynthesizer)=model.solver isa ScalarFormalSolver &&
    all(c->supports_analytic_derivatives(c.model),model.contributors)
supports_analytic_derivatives(model::AbstractVector{<:RegionSynthesisSetup})=all(s->supports_analytic_derivatives(s.synthesizer),model)

function require_analytic_jacobian(problem)
    supports_equilibrium_adjoint(problem.model.equilibrium) || throw(ArgumentError(
        "LM requires an equilibrium adjoint; finite-difference fallback is prohibited"))
    supports_analytic_derivatives(problem.model.populations) || throw(ArgumentError(
        "LM requires analytic population derivatives and a fixed population mesh"))
    supports_analytic_derivatives(problem.model.synthesizer) || throw(ArgumentError(
        "LM synthesis includes a backend without analytic derivatives"))
    nothing
end

function _controls_pullback(problem,layout,parameters,bar,context)
    status=equilibrium_vjp!(bar,problem.model.equilibrium,problem.distributed,context)
    status in (:exact,:stationary) || error("analytic equilibrium pullback is unavailable or not stationary: $status")
    gradient=zeros(eltype(parameters),layout.parameter_count)
    for spec in layout.specs
        field=_direct_bar(bar,spec.variable,problem.distributed.global_grid.view)
        isempty(problem.control_reference) || (field=field.*_control_clamp_mask(problem,layout,spec,parameters))
        accumulate_control_vjp!(gradient,layout,spec.variable,field,problem.distributed,context;parameters)
    end
    all(isfinite,gradient) || error("analytic residual pullback produced non-finite derivatives")
    gradient
end

"""Pull back an arbitrary spectrum cotangent through the recorded forward state, without a new forward call. The
returned cotangent is the problem's reused `DerivativeBuffers.bar`: valid until the next derivative product."""
_spectrum_fields_pullback(problem,output_bar,context)=
    _spectrum_fields_pullback(problem,output_bar,context,_derivative_buffers(problem,context))
function _spectrum_fields_pullback(problem,output_bar,context,buffers::DerivativeBuffers)
    intrinsic_bar=buffers.intrinsic
    observation_vjp!(intrinsic_bar,output_bar,problem.model.observation,problem.workspace.intrinsic,
        problem.distributed,context)
    bar=_zero_cotangent!(buffers.bar)
    if problem.workspace.footprint===nothing
        populations_bar=synthesis_vjp!(bar,problem.model.synthesizer,problem.model.redistribution,
            problem.distributed.local_atmosphere,problem.workspace.populations,
            problem.workspace.intrinsic,intrinsic_bar,problem.workspace.synthesis_cache;population_bar=buffers.population)
    else
        footprint_bar=AtmosphereCotangent(problem.workspace.footprint.atmosphere)
        fp_populations=synthesis_vjp!(footprint_bar,problem.model.synthesizer,problem.model.redistribution,
            problem.workspace.footprint.atmosphere,problem.workspace.populations,
            problem.workspace.intrinsic,intrinsic_bar,problem.workspace.synthesis_cache)
        populations_bar=footprint_vjp!(bar,footprint_bar,fp_populations,problem.workspace,problem.distributed,context)
    end
    predict_distributed_populations_vjp!(bar,problem.model.populations,problem.distributed,populations_bar,context;
        exchange=_population_exchange(buffers))
    bar
end
function spectrum_pullback(problem,layout,parameters,output_bar,context)
    _controls_pullback(problem,layout,parameters,_spectrum_fields_pullback(problem,output_bar,context),context)
end

function _difference_transpose(values,shape,dimension,spacing)
    out=zeros(eltype(values),shape)
    a=ntuple(d->d==dimension ? (1:shape[d]-1) : Colon(),3)
    b=ntuple(d->d==dimension ? (2:shape[d]) : Colon(),3)
    out[a...].-=values./spacing; out[b...].+=values./spacing
    out
end

"""Individual regularization residual blocks and their exact field pullbacks."""
function regularization_residual_blocks(a,spec,dx,dy)
    blocks=NamedTuple[]; axis=_vertical_spacing_axis(a.grid,spec)
    function add(variable,value,weight,pullback)
        (weight==0 || isempty(value)) && return
        scale=get(spec.scales,variable,1.0); factor=sqrt(weight/length(value))
        push!(blocks,(variable=variable,residual=factor.*vec(value),shape=size(value),
            pullback=seed->pullback(reshape(seed,size(value)).*factor)./scale))
    end
    for (i,variable) in enumerate(VERTICAL_PARAMETER_ORDER)
        typ=spec.vertical.types[i]; weight=spec.vertical.regularize*spec.vertical.weights[i]
        (typ==0 || weight==0) && continue
        v=_atmospheric_variable(a,variable)./get(spec.scales,variable,1.0); shape=size(v)
        if variable===:pgas_boundary && typ==1
            add(variable,v.-1,weight,identity)
        elseif typ==2
            add(variable,v.-sum(v,dims=1)./shape[1],weight,g->g.-sum(g,dims=1)./shape[1])
        elseif typ==3
            add(variable,v,weight,identity)
        elseif shape[1]>=2
            axis===nothing && error("derivative regularization needs a coordinate scale")
            spacing=reshape(diff(axis),:,1,1); slopes=diff(v,dims=1)./spacing
            if typ==1
                add(variable,slopes,weight,g->_difference_transpose(g,shape,1,spacing))
            elseif shape[1]>=3
                centers=reshape(diff((axis[1:end-1].+axis[2:end])./2),:,1,1)
                add(variable,diff(slopes,dims=1)./centers,weight,
                    g->_difference_transpose(_difference_transpose(g,size(slopes),1,centers),shape,1,spacing))
            end
        end
    end
    for variable in sort!(collect(keys(spec.horizontal));by=string)
        v=_atmospheric_variable(a,variable)./get(spec.scales,variable,1.0); shape=size(v)
        for (dim,spacing) in ((2,dx),(3,dy))
            first=diff(v,dims=dim)./spacing
            if spec.horizontal_order==1
                add(variable,first,spec.horizontal[variable],g->_difference_transpose(g,shape,dim,spacing))
            else
                add(variable,diff(first,dims=dim)./spacing,spec.horizontal[variable],
                    g->_difference_transpose(_difference_transpose(g,size(first),dim,spacing),shape,dim,spacing))
            end
        end
    end
    blocks
end

function _regularization_seed(problem,atmosphere,block,coordinate)
    seed=zeros(length(block.residual)); seed[coordinate]=1
    global_bar=AtmosphereCotangent(atmosphere)
    _add_variable_cotangent!(global_bar,atmosphere,block.variable,block.pullback(seed))
    bar=AtmosphereCotangent(problem.distributed.local_atmosphere); tile=problem.distributed.tile
    for name in (:temperature,:vx,:vy,:vz,:vturb,:pgas,:rho,:ne,:z,:chi500)
        getfield(bar,name).=getfield(global_bar,name)[:,tile.xrange,tile.yrange]
    end
    if bar.magnetic_field!==nothing
        for name in (:Bx,:By,:Bz)
            getfield(bar.magnetic_field,name).=getfield(global_bar.magnetic_field,name)[:,tile.xrange,tile.yrange]
        end
    end
    bar
end

function _gather_spectral_array(problem,value,context)
    tile=problem.distributed.tile; grid=problem.distributed.global_grid
    shape=(size(value,1),size(value,2),length(grid.x),length(grid.y))
    gathered=gather_field(_field(value,tile,shape),context;tag=867)
    mpi_broadcast(gathered,context)
end

"""Full, globally coupled residual Jacobian in scaled controls, assembled by analytic adjoint rows.

The first rows are active whitened data residuals divided by sqrt(N); subsequent rows are individual
regularization residuals. All ranks execute every pullback; only root stores J. No input perturbation occurs.
`stop` is checked between rows. A stopped assembly never returns a usable partial Jacobian.
"""
function analytic_residual_jacobian(problem,layout,parameters,context;maximum_parameters=256,
        maximum_bytes=1_000_000_000,stop=()->:none)
    require_analytic_jacobian(problem)
    layout.parameter_count<=maximum_parameters || throw(ArgumentError(
        "dense LM has $(layout.parameter_count) controls, above maximum_parameters=$maximum_parameters; use L-BFGS for large maps"))
    minimum_bytes=big(problem.active_residual_count)*layout.parameter_count*sizeof(eltype(parameters))
    minimum_bytes<=maximum_bytes || throw(ArgumentError(
        "active data alone need at least $minimum_bytes Jacobian bytes, above maximum_jacobian_bytes=$maximum_bytes"))
    set_equilibrium_record!(problem.model.equilibrium,true); problem.prepared_initial_available[]=false
    evaluation=evaluate_objective!(problem,layout,parameters,context)
    isfinite(evaluation.components.total) || error("cannot linearize an infeasible atmosphere")
    observation=problem.observation; normalization=sqrt(problem.active_residual_count)
    local_residual=observation.inversion_weights.*(problem.workspace.output.data.-observation.spectrum.data)./
        observation.sigma./normalization
    residual_data=_gather_spectral_array(problem,local_residual,context)
    weights=_gather_spectral_array(problem,observation.inversion_weights./observation.sigma./normalization,context)
    indices=findall(!iszero,vec(weights))
    atmosphere=mpi_broadcast(gather_atmosphere(problem.distributed,context),context)
    blocks=regularization_residual_blocks(atmosphere,problem.regularization,problem.dx_m,problem.dy_m)
    residual=vcat(vec(residual_data)[indices],(block.residual for block in blocks)...)
    isapprox(sum(abs2,residual),evaluation.components.total;rtol=2e-9,atol=1e-10) ||
        error("analytic residual norm differs from the production objective")
    bytes=big(length(residual))*layout.parameter_count*sizeof(eltype(parameters))
    bytes<=maximum_bytes || throw(ArgumentError("dense LM Jacobian needs $bytes bytes, above maximum_jacobian_bytes=$maximum_bytes"))
    J=isroot(context) ? zeros(eltype(parameters),length(residual),layout.parameter_count) : nothing
    tile=problem.distributed.tile; coordinates=CartesianIndices(size(weights))
    output_bar=zeros(eltype(parameters),size(problem.workspace.output.data)); row=0
    function stopped()
        reason=stop()
        reason===:none ? nothing : (residual=residual,jacobian=nothing,evaluation=evaluation,rows=row,reason=reason)
    end
    for index in indices
        interrupted=stopped(); interrupted===nothing || return interrupted
        fill!(output_bar,0); I=coordinates[index]
        if I[3] in tile.xrange && I[4] in tile.yrange
            output_bar[I[1],I[2],I[3]-first(tile.xrange)+1,I[4]-first(tile.yrange)+1]=weights[index]
        end
        gradient=spectrum_pullback(problem,layout,parameters,output_bar,context)
        row+=1; isroot(context) && (J[row,:].=gradient)
        (row==1 || row%100==0) && _log_line(context,"JACOBIAN rows=$row/$(length(residual)) method=analytic_adjoint")
    end
    for block in blocks, coordinate in eachindex(block.residual)
        interrupted=stopped(); interrupted===nothing || return interrupted
        gradient=_controls_pullback(problem,layout,parameters,_regularization_seed(problem,atmosphere,block,coordinate),context)
        row+=1; isroot(context) && (J[row,:].=gradient)
    end
    (residual=residual,jacobian=J,evaluation=evaluation,rows=row,reason=:complete)
end
