"""Opt-in diagnostics of the matrix-free LM (`[solver] debug_dump`). Root writes `<debug_dump>/iteration_NNNN.h5` per
iteration: the base point (scaled controls, gradient, floored curvature diagonal, active mask, control layout), every
CG solve's raw step, and per trial the attributes of its quadratic model and outcome with the data part split into
per-column maps and per-(wavelength, Stokes) profiles. Purely observational: it reads the solver's arrays and never
changes them. Every buffer is allocated once per run; every rank joins each collective, root alone writes."""
mutable struct LMDebugDump
    directory::String
    file::Union{Nothing,HDF5.File}    # root: this iteration's file, written as <name>.tmp and renamed when complete
    group::Union{Nothing,HDF5.Group}  # root: the current trial's group
    solves::Int
    regularization_before::Float64
    columns::Matrix{Float64}          # local (x, y) sums
    profile::Matrix{Float64}          # (wavelength, Stokes) sums over the local columns, then over every rank
    map::Matrix{Float64}              # root: the gathered global (x, y) map; other ranks: empty
    scratch::Vector{Float64}          # gather buffer of the largest tile
    pair::Vector{Float64}             # regularization r·J delta and |J delta|^2
    active::Vector{UInt8}             # root: the bound-active mask
end

function _lm_debug_dump(options,problem,layout,context)
    isempty(options.debug_dump) && return nothing
    tile=problem.distributed.tile;nl,ns,nx,ny=size(problem.workspace.output.data);root=isroot(context)
    (nx,ny)==(length(tile.xrange),length(tile.yrange)) || throw(DimensionMismatch("LM debug_dump: spectrum and tile differ"))
    largest=allreduce_max(nx*ny,context);directory=abspath(options.debug_dump);root && mkpath(directory)
    _log_line(context,"LM debug_dump=$directory")
    LMDebugDump(directory,nothing,nothing,0,0.0,zeros(nx,ny),zeros(nl,ns),root ? zeros(tile.global_nx,tile.global_ny) : zeros(0,0),
        zeros(largest),zeros(2),root ? zeros(UInt8,layout.parameter_count) : UInt8[])
end

_lm_dump_f64(v)=eltype(v)===Float64 ? v : Float64.(v)
_lm_dump_value(v::Symbol)=string(v)
_lm_dump_value(v::Bool)=v
_lm_dump_value(v::Integer)=Int(v)
_lm_dump_value(v::Real)=Float64(v)

# sums of f(i,l,s,x,y) over the local data cube (i the residual index) per column and per (wavelength, Stokes); the
# columns gathered to root, the profile summed over the ranks; root writes both into `group` (NaN when not `valid`)
function _lm_dump_sums!(f::F,dump,group,map,profile,problem,context;valid=true) where F
    columns=dump.columns;spectrum=dump.profile;fill!(columns,0);fill!(spectrum,0);i=0
    nl,ns,nx,ny=size(problem.workspace.output.data)
    @inbounds for y in 1:ny,x in 1:nx,s in 1:ns,l in 1:nl
        i+=1;v=f(i,l,s,x,y);columns[x,y]+=v;spectrum[l,s]+=v
    end
    gather_field!(dump.map,columns,problem.distributed.tile,context,dump.scratch)
    context.enabled && (_assert_mpi_thread(context);MPI.Allreduce!(spectrum,MPI.SUM,context.comm))
    group===nothing && return
    valid || (fill!(dump.map,NaN);fill!(spectrum,NaN))
    group[map]=dump.map;group[profile]=spectrum;nothing
end

function _lm_dump_layout(file,layout)
    g=create_group(file,"layout");attributes(g)["variables"]=[string(s.variable) for s in layout.specs]
    for (k,(spec,range)) in enumerate(zip(layout.specs,layout.ranges))
        a=attributes(create_group(g,string(spec.variable)))
        a["index"]=k;a["offset"]=first(range)-1;a["count"]=length(range);a["shape"]=collect(size(spec.initial))
        a["nodes"]=Float64.(spec.nodes);a["kind"]=string(spec.kind);a["interpolation"]=string(spec.interpolation)
        a["scale"]=Float64(spec.scale);a["lower"]=Float64(spec.lower);a["upper"]=Float64(spec.upper)
        a["lower_scaled"]=Float64(spec.lower/spec.scale);a["upper_scaled"]=Float64(spec.upper/spec.scale)
    end
    isempty(layout.held) || (file["held"]=layout.held)
end

"""Open the iteration's file on root and write the base point (with the scaled bounds: a trial's delta is
clamp(x + alpha raw, lower, upper) - x) and its data χ² map and profile."""
function _lm_dump_base!(dump,problem,layout,linear,iteration,state,x,gradient,diagonal,active,lower,upper,context)
    dump.solves=0;dump.regularization_before=state.regularization_term
    if isroot(context)
        file=h5open(joinpath(dump.directory,"iteration_$(lpad(iteration,4,'0')).h5.tmp"),"w");dump.file=file
        a=attributes(file);output=problem.workspace.output
        a["iteration"]=iteration;a["objective_before"]=Float64(state.objective);a["data_before"]=Float64(state.data_term)
        a["regularization_before"]=Float64(state.regularization_term);a["damping"]=Float64(state.damping)
        a["stokes"]=[string(s) for s in output.stokes.components]
        file["x"]=_lm_dump_f64(x);file["gradient"]=_lm_dump_f64(gradient);file["diagonal"]=_lm_dump_f64(diagonal)
        dump.active.=active;file["active"]=dump.active;file["lower"]=_lm_dump_f64(lower);file["upper"]=_lm_dump_f64(upper)
        file["wavelength_m"]=_lm_dump_f64(output.wavelength_m)
        _lm_dump_layout(file,layout)
    end
    r=linear.residual
    _lm_dump_sums!((i,l,s,x,y)->r[i]*r[i],dump,dump.file,"chi2_base","chi2_base_profile",problem,context)
end

function _lm_dump_solve!(dump,cg,damping,context)
    isroot(context) || return
    dump.solves+=1;g=create_group(dump.file,"solve_$(dump.solves)");g["raw"]=_lm_dump_f64(cg.step);a=attributes(g)
    a["cg_iterations"]=cg.iterations;a["relative_residual"]=Float64(cg.relative_residual)
    a["reason"]=string(cg.reason);a["damping"]=Float64(damping);nothing
end

"""The trial's quadratic model at the base point, before its forward run overwrites the workspace: -2 r·Jδ and
|Jδ|² of the data residual per column and per wavelength, and of the regularization residual as totals."""
function _lm_dump_model!(dump,problem,linear,jdelta,trial,context)
    root=isroot(context);group=root ? create_group(dump.file,"trial_$trial") : nothing;dump.group=group
    r=linear.residual;n=linear.data_length
    _lm_dump_sums!((i,l,s,x,y)->-2*r[i]*jdelta[i],dump,group,"linear_map","linear_profile",problem,context)
    _lm_dump_sums!((i,l,s,x,y)->jdelta[i]*jdelta[i],dump,group,"curvature_map","curvature_profile",problem,context)
    rj=0.0;jj=0.0
    @inbounds for i in n+1:length(r)
        rj+=r[i]*jdelta[i];jj+=jdelta[i]*jdelta[i]
    end
    dump.pair[1]=rj;dump.pair[2]=jj
    context.enabled && (_assert_mpi_thread(context);MPI.Allreduce!(dump.pair,MPI.SUM,context.comm))
    if root
        a=attributes(group);a["solve"]=dump.solves
        a["linear_regularization"]=-2*dump.pair[1];a["curvature_regularization"]=dump.pair[2]
    end
    nothing
end

"""The trial's outcome right after its forward run: the data χ² map and profile of the trial spectrum (NaN when it was
not evaluated or is infeasible) and the solver's numbers for the trial."""
function _lm_dump_trial!(dump,problem,evaluated,record::NamedTuple,context)
    obs=problem.observation;o=problem.workspace.output.data;d=obs.spectrum.data;w=obs.inversion_weights;sigma=obs.sigma
    c=sqrt(problem.active_residual_count);valid=evaluated!==nothing && isfinite(evaluated.components.total)
    _lm_dump_sums!(dump,dump.group,"chi2_trial","chi2_trial_profile",problem,context;valid) do i,l,s,x,y
        v=w[l,s,x,y]*(o[l,s,x,y]-d[l,s,x,y])/sigma[l,s,x,y]/c;v*v
    end
    group=dump.group;group===nothing && return
    a=attributes(group)
    for (k,v) in pairs(record)
        a[string(k)]=_lm_dump_value(v)
    end
    a["evaluated"]=valid
    a["actual_regularization"]=valid ? dump.regularization_before-Float64(evaluated.components.regularization) : NaN
    dump.group=nothing;nothing
end

"""Finish the iteration's file on root: the outcome, then rename it from `.tmp`."""
function _lm_dump_close!(dump,state,accepted,context)
    file=dump.file;file===nothing && return
    a=attributes(file);a["objective_after"]=Float64(state.objective);a["data_after"]=Float64(state.data_term)
    a["regularization_after"]=Float64(state.regularization_term);a["accepted"]=accepted
    a["termination"]=string(state.termination);a["solves"]=dump.solves
    path=HDF5.filename(file);close(file);dump.file=nothing
    mv(path,chop(path;tail=4);force=true);nothing
end
