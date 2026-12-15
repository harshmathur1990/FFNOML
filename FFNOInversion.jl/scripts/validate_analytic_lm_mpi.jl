using MPI, Serialization, HDF5
directory=mktempdir(); project=dirname(Base.active_project())
worker=joinpath(@__DIR__,"..","test","mpi_analytic_lm_worker.jl")
function launch_lm(ranks,name;iterations=4,checkpoint="",restart=false,restart_file="",initial_controls="",debug_dump="")
    path=joinpath(directory,name*".bin")
    command=`$(MPI.mpiexec()) -n $ranks $(Base.julia_cmd()) --project=$project --threads=2 $worker`
    run(addenv(command,"LM_RESULT"=>path,"LM_ITERATIONS"=>string(iterations),"LM_CHECKPOINT"=>checkpoint,
        "LM_RESTART"=>(restart ? "1" : "0"),"LM_RESTART_FILE"=>restart_file,"LM_INITIAL_CONTROLS"=>initial_controls,"LM_DEBUG_DUMP"=>debug_dump,
        "LM_LINEAR_SOLVER"=>get(ENV,"LM_VALIDATION_LINEAR_SOLVER","dense"),
        "LM_PRECONDITIONER"=>get(ENV,"LM_VALIDATION_PRECONDITIONER","block_diagonal"),
        "OMPI_MCA_pml"=>"ob1","OMPI_MCA_btl"=>"sm,self"))
    open(deserialize,path)
end
one=launch_lm(1,"one"); four=launch_lm(4,"four")
checkpoint=joinpath(directory,"lm.checkpoint")
launch_lm(1,"partial";iterations=2,checkpoint)
resumed=launch_lm(4,"resumed";checkpoint,restart=true)
for result in (four,resumed)
    isapprox(result.parameters,one.parameters;rtol=1e-11,atol=1e-9) || error("analytic LM parameters depend on MPI topology/restart")
    isapprox(result.objective,one.objective;rtol=1e-11,atol=1e-13) || error("analytic LM objective depends on MPI topology/restart")
    result.damping==one.damping || error("analytic LM damping differs after restart")
end
# a restart file seen by rank 0 ends every rank after the first iteration's checkpoint; a fresh four-rank run starts from it
restart_file=joinpath(directory,"RESTART");touch(restart_file)
stopped=launch_lm(4,"restart_requested";checkpoint,restart_file)
stopped.termination===:restart_requested && stopped.iteration==1 || error("restart file did not end the run after one iteration")
fresh=launch_lm(4,"fresh";iterations=3,initial_controls=checkpoint)
fresh.objective<=stopped.objective || error("the fresh run from the restart checkpoint increased the objective")
# Krylov debug dump: the same iterates with it, and the same file contents (maps gathered, profiles summed) on 1 and 4 ranks
if get(ENV,"LM_VALIDATION_LINEAR_SOLVER","dense")=="krylov"
    dumps=Dict(r=>joinpath(directory,"dump_$r") for r in (1,4))
    one_dump=launch_lm(1,"one_dump";debug_dump=dumps[1]);four_dump=launch_lm(4,"four_dump";debug_dump=dumps[4])
    one_dump.parameters==one.parameters && four_dump.parameters==four.parameters &&
        one_dump.objective==one.objective && four_dump.objective==four.objective || error("debug_dump changed the LM iterates")
    function same(a,b)
        (a isa AbstractString || a isa AbstractArray{<:AbstractString}) && return a==b
        a=Float64.(vec(collect(a)));b=Float64.(vec(collect(b)));length(a)==length(b) || return false
        finite=isfinite.(a);finite==isfinite.(b) && isequal(a[.!finite],b[.!finite]) || return false
        isapprox(a[finite],b[finite];rtol=1e-8,atol=1e-10*max(1,maximum(abs,a[finite];init=0.0)))
    end
    function compare(x,y,path)
        sort(keys(attributes(x)))==sort(keys(attributes(y))) || error("debug_dump attributes of $path differ")
        for k in keys(attributes(x))
            same(read(attributes(x)[k]),read(attributes(y)[k])) || error("debug_dump attribute $path:$k depends on the MPI topology")
        end
        x isa HDF5.Dataset && (same(read(x),read(y)) || error("debug_dump dataset $path depends on the MPI topology");return)
        sort(keys(x))==sort(keys(y)) || error("debug_dump groups of $path differ")
        for k in keys(x);compare(x[k],y[k],"$path/$k");end
    end
    names=readdir(dumps[1]);names==readdir(dumps[4]) && !isempty(names) || error("debug_dump files differ: $names")
    for name in names
        h5open(f->h5open(g->compare(f,g,name),joinpath(dumps[4],name),"r"),joinpath(dumps[1],name),"r")
    end
    println("ANALYTIC_LM_MPI_DEBUG_DUMP_OK files=",length(names))
end
println("ANALYTIC_LM_MPI_TOPOLOGY_RESTART_OK backend=",get(ENV,"LM_VALIDATION_LINEAR_SOLVER","dense"))
