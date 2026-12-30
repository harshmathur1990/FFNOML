"""Analytic node tangent in scaled controls, with the same Hermite branches as the node pullback; written into
`result` (zeroed first) when given, the Hermite expansion through the field `scratch` when given."""
function controls_tangent(problem,layout,parameters,direction;result=AtmosphereCotangent(problem.distributed.local_atmosphere),
        scratch=nothing)
    a=problem.distributed.local_atmosphere; _zero_cotangent!(result)
    grid=problem.distributed.global_grid;tile=problem.distributed.tile
    for (spec,range) in zip(layout.specs,layout.ranges)
        field=parameter_nodefield(layout,parameters,spec.variable)
        dv=reshape(_free_controls(layout,direction,range).*spec.scale,size(spec.initial))
        if spec.interpolation===:linear
            expanded=expand_nodes!(_control_work(problem,:tangent,spec.variable),NodeField(dv,spec.nodes,spec.kind,:linear),grid,tile)
        else
            expanded=scratch===nothing ? _control_work(problem,:tangent,spec.variable) : scratch
            _hermite_tangent!(expanded,field,dv,grid,tile,_node_shift(grid))
        end
        !_correction_model(problem) || (expanded.*=_control_clamp_mask(problem,layout,spec,parameters))
        if spec.variable in VELOCITY_CONTROLS
            n=velocity_axis(a.grid.frame,spec.variable)
            result.vx.+=n[1].*expanded;result.vy.+=n[2].*expanded;result.vz.+=n[3].*expanded
        elseif spec.variable in FIELD_CONTROLS
            h,az=_field_state(a,problem.control_reference); mb=result.magnetic_field
            _add_field_tangent!(mb.Bx,mb.By,mb.Bz,observer_axes(a.grid.frame),spec.variable,h,az,expanded)
        elseif spec.variable in (:Bx,:By,:Bz)
            getfield(result.magnetic_field,spec.variable).+=expanded
        else
            getfield(result,spec.variable).+=expanded
        end
    end
    result
end

"""The Hermite expansion's tangent for the node tangents `dv`, onto the tile (a function barrier: whether the nodes shift,
`_node_shift`, is known only at run time)."""
function _hermite_tangent!(expanded,field::NodeField,dv,grid,tile,shift)
    D=Differential{1};perm=_ascending(field);own=field.nodes[perm];nodes=copy(own);n=length(nodes);depth=native_depth(grid)
    yy=Vector{D}(undef,n);dd=similar(yy);out=Vector{D}(undef,length(depth))
    for (j,iy) in enumerate(tile.yrange),(i,ix) in enumerate(tile.xrange)
        x0,x1,y0,y1,wx,wy=_pixel_weights(field,grid,ix,iy);nodes.=own.+_shift_at(shift,ix,iy)
        blend(v,p)=(1-wx)*((1-wy)*v[p,x0,y0]+wy*v[p,x0,y1])+wx*((1-wy)*v[p,x1,y0]+wy*v[p,x1,y1])
        for (k,p) in enumerate(perm)
            yy[k]=D(blend(field.values,p),(blend(dv,p),))
        end
        _hermite_column!(out,dd,nodes,yy,depth)
        for k in eachindex(out); expanded[k,i,j]=out[k].partials[1]; end
    end
    expanded
end

"""Adds the local field's tangent of the field control `variable`'s tangent `v` at the state (h, az)."""
function _add_field_tangent!(bx,by,bz,axes,variable::Symbol,h,az,v)
    @inbounds for i in CartesianIndices(v)
        d=field_direction(_axes_at(axes,i),variable,h[i],az[i])
        bx[i]+=d[1]*v[i]; by[i]+=d[2]*v[i]; bz[i]+=d[3]*v[i]
    end
end

supports_equilibrium_tangent(backend)=false
# every HSEMHS mode has its tangent (the column HSE on each axis, the Poisson modes by the implicit function theorem)
supports_equilibrium_tangent(backend::HSEMHSBackend)=!backend.ne_given
function equilibrium_jvp!(direction,backend::HSEMHSBackend,distributed,context)
    supports_equilibrium_tangent(backend) || throw(ArgumentError("matrix-free LM requires an analytic equilibrium tangent; "*
        "a given electron density has none"))
    # the HSEMHS-layout directions and the tangent's arrays are the backend's buffers (no allocation per product)
    a=distributed.local_atmosphere;dims=_zyx_dims(a.temperature)
    xd=_to_zyx!(_hsemhs_buffer!(backend,:jvp_lnT,dims),direction.temperature,identity,a.temperature)
    bd=direction.magnetic_field
    fields=bd===nothing ? (;) : (Bx=_to_zyx!(_hsemhs_buffer!(backend,:jvp_Bx,dims),bd.Bx),
        By=_to_zyx!(_hsemhs_buffer!(backend,:jvp_By,dims),bd.By),Bz=_to_zyx!(_hsemhs_buffer!(backend,:jvp_Bz,dims),bd.Bz))
    tangent=HSEMHS.tangent_embedded!(backend.active,xd;fields...,out=get(backend.buffers,:tangent,nothing))
    backend.buffers[:tangent]=tangent
    for (name,source) in ((:pgas,:Pgas),(:rho,:rho),(:ne,:ne),(:z,:z),(:chi500,:chi500))
        permutedims!(getfield(direction,name),getfield(tangent,source),(1,3,2))
    end
    direction
end

_feature_tangent(a,d)=_feature_tangent!(zeros(6,size(a.temperature)...),a,d)
function _feature_tangent!(out,a,d)
    for (c,name) in enumerate((:temperature,:vx,:vy,:vz))
        out[c,:,:,:].=getfield(d,name)
    end
    out[5,:,:,:].=d.ne./(a.ne.*log(10));out[6,:,:,:].=d.rho./(a.rho.*log(10))
    out
end
function population_jvp_geometry!(out,model::FSDPFFNOModel,a,features,z_direction)
    all(iszero,z_direction) || throw(ArgumentError("FFNO native moving heights require a fixed population mesh"))
    population_jvp!(out,model,a,features)
end
function population_jvp_geometry!(out,model,a,features,z_direction)
    all(iszero,z_direction) || throw(ArgumentError("population backend has no analytic geometry tangent: $(typeof(model))"))
    population_jvp!(out,model,a,features)
end
function population_jvp_geometry!(out,model::MockPopulationModel,a,features,z_direction)
    out[:,:,:,1].=model.scale/5000 .*features[1,:,:,:];out
end

function predict_distributed_populations_jvp!(out,backend::LocalDistributedPopulationModel,distributed,d,context;exchange=nothing)
    a=distributed.local_atmosphere
    population_jvp_geometry!(out,backend.model,a,_feature_tangent(a,d),d.z)
end
function predict_distributed_populations_jvp!(out,backend::RootDistributedPopulationModel,distributed,d,context;
        exchange=PopulationExchange(eltype(out),distributed,context))
    tile=distributed.tile;root=isroot(context);e=exchange
    _rank_mesh_derivatives(backend,distributed,context) && return _rank_mesh_jvp!(out,backend,distributed,d,context,e)
    _feature_tangent!(e.features,distributed.local_atmosphere,d)
    gather_field!(root ? e.global_features : e.features,e.features,tile,context,e.scratch;tag=871)
    gather_field!(root ? e.global_z : d.z,d.z,tile,context,e.scratch;tag=872)
    global_atmosphere=_gathered_atmosphere!(e,distributed,context)
    value=_exchange_populations(e,distributed.global_grid,backend.levels,context)
    coordinator=RootGPUCoordinator(()->begin
        fill!(value,0)
        population_jvp_geometry!(value,backend.root_model,global_atmosphere,e.global_features,e.global_z)
        nothing
    end;launcher_rank=gpu_launcher_rank(context))
    launch_gpu!(coordinator,context)
    distribute_levels!(out,value,tile,context,_packed_tiles(e,value,context);tag=873)
    out
end
function predict_distributed_populations_jvp!(out::AbstractDict,backend::CompositeDistributedPopulationModel,distributed,d,context;
        exchange=isempty(out) ? nothing : PopulationExchange(eltype(first(values(out))),distributed,context))
    for species in _population_model_order(backend.models)
        predict_distributed_populations_jvp!(out[species],backend.models[species],distributed,d,context;exchange)
    end
    out
end

function add_opacity_emissivity_jvp! end
function add_opacity_emissivity_jvp!(cd,ed,::TabulatedOpacityModel,wavelength,a,p,d,pd,x,y,lookup)
    nothing
end
function add_opacity_emissivity_jvp!(cd,ed,model::FFNOTransition,wavelength,a,p,d,pd,x,y,lookup)
    D=Differential{1};n=view_direction(a.grid.view)
    for k in axes(cd,1)
        t=D(a.temperature[k,x,y],(d.temperature[k,x,y],))
        v=D(los_velocity(a,k,x,y),(n[1]*d.vx[k,x,y]+n[2]*d.vy[k,x,y]+n[3]*d.vz[k,x,y],))
        b=D(a.vturb[k,x,y],(d.vturb[k,x,y],))
        difference=D(p[k,x,y,model.lower_level]-p[k,x,y,model.upper_level],
            (pd[k,x,y,model.lower_level]-pd[k,x,y,model.upper_level],))
        difference>0 || continue
        width=model.wavelength0_m/_C*sqrt(2*_KB*t/model.atomic_mass_kg+b^2)
        for l in eachindex(wavelength)
            q=(wavelength[l]*(1+v/_C)-model.wavelength0_m)/width
            extinction=model.oscillator_strength*1e-24*difference*exp(-q^2)/(sqrt(pi)*width)
            emiss=extinction*source_planck(wavelength[l],t)
            cd[k,l]+=only(extinction.partials);ed[k,l]+=only(emiss.partials)
        end
    end
    nothing
end
function add_opacity_emissivity_jvp!(cd,ed,model::KuruczLTEModel,wavelength,a,p,d,pd,x,y,lookup;work=nothing)
    model.eos===nothing || return _analytic_wittmann_jvp!(cd,ed,model,wavelength,a,d,x,y)
    D=Differential{1};n=view_direction(a.grid.view)
    for line in model.lines,k in axes(cd,1)
        t=D(a.temperature[k,x,y],(d.temperature[k,x,y],));rho=D(a.rho[k,x,y],(d.rho[k,x,y],))
        v=D(los_velocity(a,k,x,y),(n[1]*d.vx[k,x,y]+n[2]*d.vy[k,x,y]+n[3]*d.vz[k,x,y],))
        b=D(a.vturb[k,x,y],(d.vturb[k,x,y],))
        width=line.wavelength0_m/_C*sqrt(2*_KB*t/(56*1.66053906660e-27)+b^2)
        lower=rho*exp(-line.lower_energy_j/(_KB*t))
        for l in eachindex(wavelength)
            q=(wavelength[l]*(1+v/_C)-line.wavelength0_m)/width
            extinction=1e-2*10^line.loggf*lower*exp(-q^2)/(sqrt(pi)*width)
            emiss=extinction*source_planck(wavelength[l],t)
            cd[k,l]+=only(extinction.partials);ed[k,l]+=only(emiss.partials)
        end
    end
    nothing
end

Base.ceil(::Type{Int},x::Differential)=ceil(Int,x.value)

"""Tangent of column (x, y)'s spectrum into `out`, through the opacities `c`, `e`, their tangents `cd`, `ed` and the
duals `cj`, `ej`, `zj`, `ij` (nz × nλ, nz or nλ); `incident` as in `formal_solve!`."""
function _mixed_synthesis_column_jvp!(out,model,wavelength,a,p,d,pd,lookup,x,y,c,e,cd,ed,cj,ej,zj,ij,work;incident=nothing)
    nz=size(c,1);nl=length(wavelength);D=Differential{1}
    fill!(c,0);fill!(e,0);fill!(cd,0);fill!(ed,0)
    for contributor in model.contributors
        source=contributor.populations===nothing ? p : contributor.populations
        source_dot=contributor.populations===nothing && p isa AbstractDict ? nothing : lookup(source)
        _add_opacity!(c,e,contributor.model,wavelength,a,x,y,source,work)
        _add_opacity_jvp!(cd,ed,contributor.model,wavelength,a,source,d,source_dot,x,y,lookup,work)
    end
    if _axis_integration(a)
        weight=_axis_weight!(work.weight,a,x,y);coordinate=_axis_coordinate!(work.coordinate,a,x,y)
        wd=_mass_integration(a) ? (work.wd.=-weight.*@view(d.rho[:,x,y])./@view(a.rho[:,x,y])) :
            (work.wd.=-weight.*@view(d.chi500[:,x,y])./@view(a.chi500[:,x,y]))
        for k in 1:nz,l in 1:nl
            cj[k,l]=D(c[k,l]*weight[k],(cd[k,l]*weight[k]+c[k,l]*wd[k],))
            ej[k,l]=D(e[k,l]*weight[k],(ed[k,l]*weight[k]+e[k,l]*wd[k],))
        end
        for k in 1:nz;zj[k]=D(coordinate[k],(0.0,));end
    else
        coordinate=_geometric_path!(work.path,a,x,y);factor=path_factor(a.grid.view)
        for k in 1:nz,l in 1:nl
            cj[k,l]=D(c[k,l],(cd[k,l],));ej[k,l]=D(e[k,l],(ed[k,l],))
        end
        for k in 1:nz;zj[k]=D(coordinate[k],(d.z[k,x,y]*factor,));end
    end
    formal_solve!(ij,model.solver,cj,ej,zj;incident)
    for l in 1:nl;out[l]=ij[l].partials[1];end
    out
end
function _synthesis_jvp!(output,wavelength,model::MixedIntensitySynthesizer,a,p,d,pd;stokes=nothing)
    model.solver isa ScalarFormalSolver || throw(ArgumentError("matrix-free LM requires the scalar formal-solver tangent"))
    nz,nx,ny=size(a.temperature);nl=length(wavelength);ncolumns=nx*ny
    # columns, not x rows, on the threads: an x slab (16 x columns on a rank) still fills every thread. One task
    # per thread with its own pooled workspace takes the next column from a shared counter.
    next=Threads.Atomic{Int}(1)
    lookup(source)=_population_lookup(p,pd,source)
    tangent_task(work,last)=begin
        c=@view(work.chi[:,1:nl]);e=@view(work.eta[:,1:nl]);cd=@view(work.chi_bar[:,1:nl]);ed=@view(work.eta_bar[:,1:nl])
        cj=@view(work.cj[:,1:nl]);ej=@view(work.ej[:,1:nl]);zj=work.zj;ij=@view(work.ij[1:nl])
        while (i=Threads.atomic_add!(next,1))<=ncolumns
            x=(i-1)%nx+1;y=(i-1)÷nx+1
            _mixed_synthesis_column_jvp!(@view(output[:,1,x,y]),model,wavelength,a,p,d,pd,lookup,x,y,c,e,cd,ed,cj,ej,zj,ij,
                work)
            i>=last && break
        end
    end
    works=_acquire_workspaces(Float64,nz,nl,max(1,min(Threads.nthreads(),ncolumns)))
    try
        tangent_task(first(works),1)        # the first column alone, as _each_index does
        _wait_all_rethrow([Threads.@spawn(tangent_task(work,ncolumns)) for work in works])
    finally
        _release_workspaces!(works)
    end
    output
end
"""Tangent `output` (nλ × components × nx × ny) of the synthesis for the atmosphere and population tangents `d`, `pd`.
`stokes` names the components of a Stokes synthesis (by default all four, or I for one)."""
function synthesis_jvp!(output,model::MixedIntensitySynthesizer,a,p,d,pd,wavelength;stokes=nothing)
    _synthesis_jvp!(output,wavelength,model,a,p,d,pd;stokes)
end
function synthesis_jvp!(output,model::MockIntensitySynthesizer,a,p,d,pd,wavelength;stokes=nothing)
    for x in axes(output,3),y in axes(output,4),l in axes(output,1)
        profile=exp(-((wavelength[l]-model.line_center_m)/model.width_m)^2)
        output[l,1,x,y]=profile*sum(@view(pd[:,x,y,1]))
    end
    output
end
function synthesis_jvp!(output,setups::AbstractVector{<:RegionSynthesisSetup},a,p,d,pd,wavelength;stokes=nothing)
    for (setup,range) in zip(setups,_region_ranges(wavelength,setups))
        _synthesis_jvp!(@view(output[range,:,:,:]),setup.wavelength_vacuum_m,setup.synthesizer,a,p,d,pd;stokes)
    end
    output
end
