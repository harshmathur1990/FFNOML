using MPI, Serialization
directory=mktempdir(); project=dirname(Base.active_project())
worker=joinpath(@__DIR__,"..","test","mpi_analytic_lm_worker.jl")
function launch_lm(ranks,name;iterations=4,checkpoint="",restart=false,restart_file="",initial_controls="")
    path=joinpath(directory,name*".bin")
    command=`$(MPI.mpiexec()) -n $ranks $(Base.julia_cmd()) --project=$project --threads=2 $worker`
    run(addenv(command,"LM_RESULT"=>path,"LM_ITERATIONS"=>string(iterations),"LM_CHECKPOINT"=>checkpoint,
        "LM_RESTART"=>(restart ? "1" : "0"),"LM_RESTART_FILE"=>restart_file,"LM_INITIAL_CONTROLS"=>initial_controls,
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
println("ANALYTIC_LM_MPI_TOPOLOGY_RESTART_OK backend=",get(ENV,"LM_VALIDATION_LINEAR_SOLVER","dense"))
