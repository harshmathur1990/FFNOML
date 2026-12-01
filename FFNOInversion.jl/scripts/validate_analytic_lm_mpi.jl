using MPI, Serialization
directory=mktempdir(); project=dirname(Base.active_project())
worker=joinpath(@__DIR__,"..","test","mpi_analytic_lm_worker.jl")
function launch_lm(ranks,name;iterations=4,checkpoint="",restart=false)
    path=joinpath(directory,name*".bin")
    command=`$(MPI.mpiexec()) -n $ranks $(Base.julia_cmd()) --project=$project --threads=2 $worker`
    run(addenv(command,"LM_RESULT"=>path,"LM_ITERATIONS"=>string(iterations),"LM_CHECKPOINT"=>checkpoint,
        "LM_RESTART"=>(restart ? "1" : "0"),"LM_LINEAR_SOLVER"=>get(ENV,"LM_VALIDATION_LINEAR_SOLVER","dense"),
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
println("ANALYTIC_LM_MPI_TOPOLOGY_RESTART_OK backend=",get(ENV,"LM_VALIDATION_LINEAR_SOLVER","dense"))
