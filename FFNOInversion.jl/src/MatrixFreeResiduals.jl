"""A distributed residual linearization at one recorded accepted atmosphere; controls remain replicated."""
struct CoupledResidualLinearization{P,L,X,C,E,R}
    problem::P
    layout::L
    parameters::X
    context::C
    evaluation::E
    residual::Vector{Float64}
    regularization::R
    data_length::Int
end

function _variable_tangent(a,d,variable)
    variable===:vlos && return view_direction(a.grid.view)[1].*d.vx.+
        view_direction(a.grid.view)[2].*d.vy.+view_direction(a.grid.view)[3].*d.vz
    variable===:pgas_boundary && return @view(d.pgas[1:1,:,:])
    variable in (:temperature,:vx,:vy,:vz,:vturb,:pgas,:rho,:ne,:z) && return getfield(d,variable)
    variable in (:Bx,:By,:Bz) && return getfield(d.magnetic_field,variable)
    if variable in (:B,:inc,:azi)
        b=a.magnetic_field;bd=d.magnetic_field
        magnitude=sqrt.(b.Bx.^2 .+b.By.^2 .+b.Bz.^2)
        md=ifelse.(magnitude.>0,(b.Bx.*bd.Bx.+b.By.*bd.By.+b.Bz.*bd.Bz)./max.(magnitude,eps()),0.)
        variable===:B && return md
        if variable===:inc
            cosine=b.Bz./max.(magnitude,eps())
            return ifelse.((magnitude.>0).&(abs.(cosine).<1),
                -(bd.Bz.-cosine.*md)./(max.(magnitude,eps()).*sqrt.(max.(1 .-cosine.^2,eps()))),0.)
        end
        horizontal=b.Bx.^2 .+b.By.^2
        return ifelse.(horizontal.>0,(b.Bx.*bd.By.-b.By.*bd.Bx)./max.(horizontal,eps()),0.)
    end
    throw(ArgumentError("matrix-free regularization tangent is unavailable for $variable"))
end

function _vertical_residual_map(v,typ,axis;boundary=false,linear=false)
    boundary && return linear ? v : v.-1
    typ==2 && return v.-sum(v,dims=1)./size(v,1)
    typ==3 && return v
    slope=diff(v,dims=1)./reshape(diff(axis),:,1,1)
    typ==1 ? slope : diff(slope,dims=1)./reshape(diff((axis[1:end-1].+axis[2:end])./2),:,1,1)
end

function _horizontal_residual_map(values,problem,context,dimension,order,spacing)
    tile=problem.distributed.tile;grid=problem.distributed.global_grid
    nxg=length(grid.x);nyg=length(grid.y);nz,nx,ny=size(values)
    halo=exchange_halos(_field(values,tile,(nz,nxg,nyg)),context,order)
    result=zeros(size(values));count=0
    for j in 1:ny,i in 1:nx,k in 1:nz
        gi=first(tile.xrange)+i-1;gj=first(tile.yrange)+j-1
        (dimension==2 ? gi<=nxg-order : gj<=nyg-order) || continue
        ii=i+order;jj=j+order
        value=dimension==2 ? (order==1 ? halo[k,ii+1,jj]-halo[k,ii,jj] :
            halo[k,ii+2,jj]-2halo[k,ii+1,jj]+halo[k,ii,jj]) :
            (order==1 ? halo[k,ii,jj+1]-halo[k,ii,jj] : halo[k,ii,jj+2]-2halo[k,ii,jj+1]+halo[k,ii,jj])
        result[k,i,j]=value/spacing^order;count+=1
    end
    result,max(allreduce_sum(count,context),1)
end
function _horizontal_residual_transpose(seed,problem,context,dimension,order,spacing)
    tile=problem.distributed.tile;grid=problem.distributed.global_grid
    nz,nx,ny=size(seed);nxg=length(grid.x);nyg=length(grid.y)
    halo=zeros(nz,nx+2order,ny+2order)
    for j in 1:ny,i in 1:nx,k in 1:nz
        gi=first(tile.xrange)+i-1;gj=first(tile.yrange)+j-1
        (dimension==2 ? gi<=nxg-order : gj<=nyg-order) || continue
        ii=i+order;jj=j+order;value=seed[k,i,j]/spacing^order
        if dimension==2
            if order==1;halo[k,ii+1,jj]+=value;halo[k,ii,jj]-=value
            else;halo[k,ii+2,jj]+=value;halo[k,ii+1,jj]-=2value;halo[k,ii,jj]+=value;end
        else
            if order==1;halo[k,ii,jj+1]+=value;halo[k,ii,jj]-=value
            else;halo[k,ii,jj+2]+=value;halo[k,ii,jj+1]-=2value;halo[k,ii,jj]+=value;end
        end
    end
    exchange_halos_vjp(halo,tile,context,order)
end

function _distributed_residual_blocks(problem,context)
    a=problem.distributed.local_atmosphere;spec=problem.regularization
    axis=_vertical_spacing_axis(a.grid,spec);blocks=NamedTuple[]
    for (i,var) in enumerate(VERTICAL_PARAMETER_ORDER)
        typ=spec.vertical.types[i];weight=spec.vertical.regularize*spec.vertical.weights[i]
        (typ==0 || weight==0) && continue
        values=_atmospheric_variable(a,var)./get(spec.scales,var,1.0)
        boundary=var===:pgas_boundary && typ==1
        !boundary && typ in (1,4) && size(values,1)<(typ==1 ? 2 : 3) && continue
        residual=_vertical_residual_map(values,typ,axis;boundary)
        count=allreduce_sum(length(residual),context);factor=sqrt(weight/count)
        push!(blocks,(variable=var,kind=:vertical,typ=typ,boundary=boundary,axis=axis,
            shape=size(residual),field_shape=size(values),factor=factor,scale=get(spec.scales,var,1.0),
            residual=factor.*vec(residual),dimension=0,order=0,spacing=0.0))
    end
    for var in sort!(collect(keys(spec.horizontal));by=string)
        weight=spec.horizontal[var];weight==0 && continue
        scale=get(spec.scales,var,1.0);values=_atmospheric_variable(a,var)./scale
        for (dimension,spacing) in ((2,problem.dx_m),(3,problem.dy_m))
            residual,count=_horizontal_residual_map(values,problem,context,dimension,spec.horizontal_order,spacing)
            factor=sqrt(weight/count)
            push!(blocks,(variable=var,kind=:horizontal,typ=0,boundary=false,axis=nothing,
                shape=size(residual),field_shape=size(values),factor=factor,scale=scale,
                residual=factor.*vec(residual),dimension=dimension,order=spec.horizontal_order,spacing=spacing))
        end
    end
    blocks
end

function _block_jvp(block,a,d,problem,context)
    field=_variable_tangent(a,d,block.variable)./block.scale
    value=block.kind===:vertical ? _vertical_residual_map(field,block.typ,block.axis;boundary=block.boundary,linear=true) :
        first(_horizontal_residual_map(field,problem,context,block.dimension,block.order,block.spacing))
    block.factor.*vec(value)
end
function _block_vjp!(bar,block,seed,problem,context)
    g=reshape(seed,block.shape).*block.factor
    if block.kind===:horizontal
        g=_horizontal_residual_transpose(g,problem,context,block.dimension,block.order,block.spacing)
    elseif !block.boundary && block.typ==2
        g=g.-sum(g,dims=1)./size(g,1)
    elseif !block.boundary && block.typ in (1,4)
        spacing=reshape(diff(block.axis),:,1,1)
        if block.typ==4
            slope_shape=(block.field_shape[1]-1,block.field_shape[2],block.field_shape[3])
            centers=reshape(diff((block.axis[1:end-1].+block.axis[2:end])./2),:,1,1)
            g=_difference_transpose(g,slope_shape,1,centers)
        end
        g=_difference_transpose(g,block.field_shape,1,spacing)
    end
    _add_variable_cotangent!(bar,problem.distributed.local_atmosphere,block.variable,g./block.scale)
end

function coupled_residual_linearization(problem,layout,parameters,context)
    require_analytic_jacobian(problem)
    supports_equilibrium_tangent(problem.model.equilibrium) || throw(ArgumentError("matrix-free LM requires an analytic equilibrium tangent"))
    problem.workspace.footprint===nothing || throw(ArgumentError("matrix-free LM footprint tangents are not yet supported"))
    set_equilibrium_record!(problem.model.equilibrium,true);problem.prepared_initial_available[]=false
    # the workspace usually still holds these parameters (the accepted trial, or iteration 0): no second forward run
    held=last_evaluation(problem,parameters;recorded=true)
    held===nothing || _log_line(context,"FORWARD event=reuse_evaluation (the workspace holds these parameters)")
    evaluation=held===nothing ? evaluate_objective!(problem,layout,parameters,context) : held
    isfinite(evaluation.components.total) || error("matrix-free linearization is infeasible")
    obs=problem.observation
    data=vec(obs.inversion_weights.*(problem.workspace.output.data.-obs.spectrum.data)./obs.sigma./sqrt(problem.active_residual_count))
    blocks=_distributed_residual_blocks(problem,context)
    residual=vcat(data,(b.residual for b in blocks)...)
    value=allreduce_sum(sum(abs2,residual),context)
    isapprox(value,evaluation.components.total;rtol=2e-9,atol=1e-10) || error("distributed LM residual norm differs from the objective")
    CoupledResidualLinearization(problem,layout,copy(parameters),context,evaluation,residual,blocks,length(data))
end

function residual_jvp(linear::CoupledResidualLinearization,direction)
    problem=linear.problem;context=linear.context;a=problem.distributed.local_atmosphere
    d=controls_tangent(problem,linear.layout,linear.parameters,direction)
    equilibrium_jvp!(d,problem.model.equilibrium,problem.distributed,context)
    pd=_population_bar(problem.workspace.populations)
    predict_distributed_populations_jvp!(pd,problem.model.populations,problem.distributed,d,context)
    intrinsic=similar(problem.workspace.intrinsic.data)
    synthesis_jvp!(intrinsic,problem.model.synthesizer,a,problem.workspace.populations,d,pd,problem.workspace.intrinsic.wavelength_m)
    cube=SpectralCube(intrinsic,problem.workspace.intrinsic.wavelength_m,problem.workspace.intrinsic.stokes)
    output=SpectralCube(zeros(eltype(intrinsic),size(problem.workspace.output.data)),problem.workspace.output.wavelength_m,problem.workspace.output.stokes)
    _distributed_observation!(output,cube,problem.model.observation,problem.distributed,context)
    obs=problem.observation
    data=vec(obs.inversion_weights.*output.data./obs.sigma./sqrt(problem.active_residual_count))
    vcat(data,(_block_jvp(b,a,d,problem,context) for b in linear.regularization)...)
end

function residual_vjp(linear::CoupledResidualLinearization,seed)
    length(seed)==length(linear.residual) || throw(DimensionMismatch("residual cotangent length differs"))
    problem=linear.problem;context=linear.context;obs=problem.observation
    spectral=reshape(@view(seed[1:linear.data_length]),size(problem.workspace.output.data)).*
        obs.inversion_weights./obs.sigma./sqrt(problem.active_residual_count)
    bar=_spectrum_fields_pullback(problem,spectral,context);offset=linear.data_length
    for block in linear.regularization
        n=length(block.residual);_block_vjp!(bar,block,@view(seed[offset+1:offset+n]),problem,context);offset+=n
    end
    _controls_pullback(problem,linear.layout,linear.parameters,bar,context)
end

residual_dot(linear,a,b)=allreduce_sum(dot(a,b),linear.context)
