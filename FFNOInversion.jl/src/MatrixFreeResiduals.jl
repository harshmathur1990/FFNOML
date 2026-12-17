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
    if variable in VELOCITY_CONTROLS
        u=velocity_axis(a.grid.frame,variable)
        return u[1].*d.vx.+u[2].*d.vy.+u[3].*d.vz
    end
    variable===:pgas_boundary && return @view(d.pgas[1:1,:,:])
    variable in (:temperature,:vx,:vy,:vz,:vturb,:pgas,:rho,:ne,:z) && return getfield(d,variable)
    variable in (:Bx,:By,:Bz) && return getfield(d.magnetic_field,variable)
    if variable in (:B,:inc,:azi,:Blos,:Bhor)
        # in the observer's frame (ObserverFrame.jl): the field and its tangent along e1, e2 and n
        b=a.magnetic_field;bd=d.magnetic_field;n,e1,e2=observer_axes(a.grid.frame)
        along(u,f)=u[1].*f.Bx.+u[2].*f.By.+u[3].*f.Bz
        b1,b2,bl=along(e1,b),along(e2,b),along(n,b); d1,d2,dl=along(e1,bd),along(e2,bd),along(n,bd)
        variable===:Blos && return dl
        magnitude=sqrt.(b1.^2 .+b2.^2 .+bl.^2)
        md=ifelse.(magnitude.>0,(b1.*d1.+b2.*d2.+bl.*dl)./max.(magnitude,eps()),0.)
        variable===:B && return md
        if variable===:inc
            cosine=bl./max.(magnitude,eps())
            return ifelse.((magnitude.>0).&(abs.(cosine).<1),
                -(dl.-cosine.*md)./(max.(magnitude,eps()).*sqrt.(max.(1 .-cosine.^2,eps()))),0.)
        end
        horizontal=b1.^2 .+b2.^2
        variable===:Bhor && return ifelse.(horizontal.>0,(b1.*d1.+b2.*d2)./sqrt.(max.(horizontal,eps())),0.)
        return ifelse.(horizontal.>0,(b1.*d2.-b2.*d1)./max.(horizontal,eps()),0.)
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

function _horizontal_residual_map(values,problem,context,dimension,order,spacing,period=Inf)
    tile=problem.distributed.tile;grid=problem.distributed.global_grid
    nxg=length(grid.x);nyg=length(grid.y);nz,nx,ny=size(values)
    halo=exchange_halos(_field(values,tile,(nz,nxg,nyg)),context,order)
    result=zeros(size(values));count=0
    for j in 1:ny,i in 1:nx,k in 1:nz
        gi=first(tile.xrange)+i-1;gj=first(tile.yrange)+j-1
        (dimension==2 ? gi<=nxg-order : gj<=nyg-order) || continue
        ii=i+order;jj=j+order
        value=dimension==2 ? (order==1 ? _shortest(halo[k,ii+1,jj]-halo[k,ii,jj],period) :
            _second_difference(halo[k,ii,jj],halo[k,ii+1,jj],halo[k,ii+2,jj],period)) :
            (order==1 ? _shortest(halo[k,ii,jj+1]-halo[k,ii,jj],period) :
            _second_difference(halo[k,ii,jj],halo[k,ii,jj+1],halo[k,ii,jj+2],period))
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
        values=_vertical_values!(_atmospheric_variable(a,var),var,typ)./get(spec.scales,var,1.0)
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
            residual,count=_horizontal_residual_map(values,problem,context,dimension,spec.horizontal_order,spacing,
                _difference_period(var,scale))
            factor=sqrt(weight/count)
            push!(blocks,(variable=var,kind=:horizontal,typ=0,boundary=false,axis=nothing,
                shape=size(residual),field_shape=size(values),factor=factor,scale=scale,
                residual=factor.*vec(residual),dimension=dimension,order=spec.horizontal_order,spacing=spacing))
        end
    end
    blocks
end

"""A block's J v written into `out` (its slice of the residual tangent), through `work`; the same arithmetic as
`_block_jvp`, which remains for vertical type 2 and B, inc, azi."""
function _block_jvp!(out,block,a,d,problem,context,work::RegularizationWork)
    if block.variable in (:B,:inc,:azi) || (block.kind===:vertical && !block.boundary && block.typ==2)
        out.=_block_jvp(block,a,d,problem,context); return out
    end
    v=_variable_tangent!(work.field,a,d,block.variable); s=block.scale; f=block.factor
    if block.kind===:horizontal
        P=exchange_halos!(_halo_work(work,block.order),v,problem.distributed.tile,context)
        _horizontal_jvp!(out,P,problem.distributed,block.dimension,block.order,block.spacing,s,f)
    elseif block.boundary || block.typ==3
        _scaled_jvp!(out,v,s,f)
    else
        _vertical_jvp!(out,v,block.axis,block.typ,s,f)
    end
    out
end
# a function barrier: the variable's array type is known only at run time
_scaled_jvp!(out,v,s,f)=(for n in 1:length(out); out[n]=f*(v[n]/s); end; out)
"""The tangent of a regularized variable: a field of `d`, or written into `buffer` (vlos)."""
function _variable_tangent!(buffer,a,d,variable)
    variable in VELOCITY_CONTROLS || return _variable_tangent(a,d,variable)
    n=velocity_axis(a.grid.frame,variable)
    buffer.=n[1].*d.vx.+n[2].*d.vy.+n[3].*d.vz
end
function _vertical_jvp!(out,v,axis,typ,s,f)
    nz=size(v,1); m=typ==1 ? nz-1 : nz-2; n=0
    for j in axes(v,3),i in axes(v,2),k in 1:m
        slope=(v[k+1,i,j]/s-v[k,i,j]/s)/(axis[k+1]-axis[k])
        if typ==1
            out[n+=1]=f*slope
        else
            next=(v[k+2,i,j]/s-v[k+1,i,j]/s)/(axis[k+2]-axis[k+1])
            out[n+=1]=f*((next-slope)/((axis[k+1]+axis[k+2])/2-(axis[k]+axis[k+1])/2))
        end
    end
    out
end
function _horizontal_jvp!(out,P,distributed,dimension,order,spacing,s,f)
    tile=distributed.tile; nxg=length(distributed.global_grid.x); nyg=length(distributed.global_grid.y)
    nz=size(P,1); lx=size(P,2)-2order; ly=size(P,3)-2order; n=0
    for j in 1:ly,i in 1:lx,k in 1:nz
        n+=1; gi=first(tile.xrange)+i-1; gj=first(tile.yrange)+j-1
        if !(dimension==2 ? gi<=nxg-order : gj<=nyg-order); out[n]=0; continue; end
        ii=i+order; jj=j+order
        value=dimension==2 ? (order==1 ? P[k,ii+1,jj]/s-P[k,ii,jj]/s :
            P[k,ii+2,jj]/s-2(P[k,ii+1,jj]/s)+P[k,ii,jj]/s) :
            (order==1 ? P[k,ii,jj+1]/s-P[k,ii,jj]/s : P[k,ii,jj+2]/s-2(P[k,ii,jj+1]/s)+P[k,ii,jj]/s)
        out[n]=f*(value/spacing^order)
    end
    out
end

function _block_jvp(block,a,d,problem,context)
    field=_variable_tangent(a,d,block.variable)./block.scale
    value=block.kind===:vertical ? _vertical_residual_map(field,block.typ,block.axis;boundary=block.boundary,linear=true) :
        first(_horizontal_residual_map(field,problem,context,block.dimension,block.order,block.spacing))
    block.factor.*vec(value)
end
"""A block's Jᵀ seed added to `bar`, through `work`; the same arithmetic as the allocating method below, which remains
for vertical type 2 and B, inc, azi."""
function _block_vjp!(bar,block,seed,problem,context,work::RegularizationWork)
    (block.variable in (:B,:inc,:azi) || (block.kind===:vertical && !block.boundary && block.typ==2)) &&
        return _block_vjp!(bar,block,seed,problem,context)
    f=block.factor; F=block.boundary ? @view(work.field[1:1,:,:]) : work.field
    if block.kind===:horizontal
        halo=_halo_work(work,block.order); fill!(halo.padded,0)
        _horizontal_vjp!(halo.padded,seed,problem.distributed,block.dimension,block.order,block.spacing,f)
        F.=exchange_halos_vjp!(halo,problem.distributed.tile,context)
    elseif block.boundary || block.typ==3
        for n in 1:length(F); F[n]=seed[n]*f; end
    else
        _vertical_vjp!(F,seed,block.axis,block.typ,f,work.column)
    end
    F./=block.scale
    _add_variable_cotangent!(bar,problem.distributed.local_atmosphere,block.variable,F)
end
"""Transpose of `_vertical_jvp!` (as `_difference_transpose` once or twice) into the field cotangent `F`."""
function _vertical_vjp!(F,seed,axis,typ,f,column)
    nz=size(F,1); m=typ==1 ? nz-1 : nz-2; n=0
    for j in axes(F,3),i in axes(F,2)
        if typ==1
            for k in 1:nz
                t=zero(eltype(F))
                k<=nz-1 && (t-=seed[n+k]*f/(axis[k+1]-axis[k]))
                k>=2 && (t+=seed[n+k-1]*f/(axis[k]-axis[k-1]))
                F[k,i,j]=t
            end
        else
            center(k)=(axis[k+1]+axis[k+2])/2-(axis[k]+axis[k+1])/2
            for k in 1:nz-1
                t=zero(eltype(F))
                k<=nz-2 && (t-=seed[n+k]*f/center(k))
                k>=2 && (t+=seed[n+k-1]*f/center(k-1))
                column[k]=t
            end
            for k in 1:nz
                t=zero(eltype(F))
                k<=nz-1 && (t-=column[k]/(axis[k+1]-axis[k]))
                k>=2 && (t+=column[k-1]/(axis[k]-axis[k-1]))
                F[k,i,j]=t
            end
        end
        n+=m
    end
    F
end
function _horizontal_vjp!(halo,seed,distributed,dimension,order,spacing,f)
    tile=distributed.tile; nxg=length(distributed.global_grid.x); nyg=length(distributed.global_grid.y)
    nz=size(halo,1); lx=size(halo,2)-2order; ly=size(halo,3)-2order; n=0
    for j in 1:ly,i in 1:lx,k in 1:nz
        n+=1; gi=first(tile.xrange)+i-1; gj=first(tile.yrange)+j-1
        (dimension==2 ? gi<=nxg-order : gj<=nyg-order) || continue
        ii=i+order; jj=j+order; value=seed[n]*f/spacing^order
        if dimension==2
            if order==1;halo[k,ii+1,jj]+=value;halo[k,ii,jj]-=value
            else;halo[k,ii+2,jj]+=value;halo[k,ii+1,jj]-=2value;halo[k,ii,jj]+=value;end
        else
            if order==1;halo[k,ii,jj+1]+=value;halo[k,ii,jj]-=value
            else;halo[k,ii,jj+2]+=value;halo[k,ii,jj+1]-=2value;halo[k,ii,jj]+=value;end
        end
    end
    halo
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
    _product_begin!()
    result=_residual_jvp(linear,direction,_derivative_buffers(linear.problem,linear.context))
    _product_end!(:jvp,linear.context); result
end
function _residual_jvp(linear,direction,buffers::DerivativeBuffers)
    problem=linear.problem;context=linear.context;a=problem.distributed.local_atmosphere
    d=controls_tangent(problem,linear.layout,linear.parameters,direction;result=buffers.tangent,
        scratch=buffers.regularization.field)  # free again before the regularization blocks use it
    _product_lap!(:controls)
    equilibrium_jvp!(d,problem.model.equilibrium,problem.distributed,context); _product_lap!(:equilibrium)
    pd=_zero_populations!(buffers.population)
    predict_distributed_populations_jvp!(pd,problem.model.populations,problem.distributed,d,context;
        exchange=_population_exchange(buffers))
    intrinsic=buffers.intrinsic
    synthesis_jvp!(intrinsic,problem.model.synthesizer,a,problem.workspace.populations,d,pd,problem.workspace.intrinsic.wavelength_m;
        stokes=problem.workspace.intrinsic.stokes.components)
    _product_lap!(:synthesis)
    cube=SpectralCube(intrinsic,problem.workspace.intrinsic.wavelength_m,problem.workspace.intrinsic.stokes)
    output=SpectralCube(fill!(buffers.output,0),problem.workspace.output.wavelength_m,problem.workspace.output.stokes)
    _distributed_observation!(output,cube,problem.model.observation,problem.distributed,context)
    obs=problem.observation;n=linear.data_length;result=Vector{Float64}(undef,length(linear.residual))
    reshape(view(result,1:n),size(output.data)).=obs.inversion_weights.*output.data./obs.sigma./sqrt(problem.active_residual_count)
    _product_lap!(:observation)
    for block in linear.regularization
        m=length(block.residual);_block_jvp!(view(result,n+1:n+m),block,a,d,problem,context,buffers.regularization);n+=m
    end
    _product_lap!(:regularization)
    result
end

function residual_vjp(linear::CoupledResidualLinearization,seed)
    length(seed)==length(linear.residual) || throw(DimensionMismatch("residual cotangent length differs"))
    _product_begin!()
    gradient=_residual_vjp(linear,seed)
    _product_end!(:vjp,linear.context); gradient
end
function _residual_vjp(linear,seed)
    problem=linear.problem;context=linear.context;obs=problem.observation
    buffers=_derivative_buffers(problem,context)
    spectral=buffers.output
    spectral.=reshape(@view(seed[1:linear.data_length]),size(spectral)).*obs.inversion_weights./obs.sigma./
        sqrt(problem.active_residual_count)
    bar=_spectrum_fields_pullback(problem,spectral,context,buffers);offset=linear.data_length
    for block in linear.regularization
        n=length(block.residual)
        _block_vjp!(bar,block,@view(seed[offset+1:offset+n]),problem,context,buffers.regularization);offset+=n
    end
    _product_lap!(:regularization)
    _controls_pullback(problem,linear.layout,linear.parameters,bar,context)
end

residual_dot(linear,a,b)=allreduce_sum(dot(a,b),linear.context)
