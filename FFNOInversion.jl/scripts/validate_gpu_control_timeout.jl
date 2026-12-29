using MPI
using FFNOInversion

mktempdir() do directory
    command=`$(MPI.mpiexec()) -n 4 $(Base.julia_cmd()) --project=$(dirname(@__DIR__)) --threads=2 $(joinpath(dirname(@__DIR__),"test","mpi_gpu_status_timeout_worker.jl"))`
    # bounded: a rank left waiting in a collective the others never enter is a failure, not a stalled part
    # (mpiexec and its ranks in a process group of their own, ended together)
    pipe=Pipe()
    job=Cmd(addenv(command,"GPU_TIMEOUT_DIAGNOSTICS_DIR"=>directory);detach=true)
    process=run(pipeline(ignorestatus(job);stdout=pipe);wait=false)
    group=getpid(process)
    close(pipe.in)
    reader=@async read(pipe,String)
    if timedwait(() -> process_exited(process),180;pollint=0.5)===:timed_out
        run(ignorestatus(`kill -KILL -- -$group`))
        error("GPU status-timeout worker did not finish within 180 s (a rank waits in an MPI collective):\n$(fetch(reader))")
    end
    output=fetch(reader)
    success(process) || error("GPU status-timeout worker failed:\n$output")
    occursin("MPI_GPU_STATUS_TIMEOUT_RECOVERY_OK ranks=4",output) ||
        error("GPU status-timeout worker did not report recovery:\n$output")
    occursin("MPI_GPU_STATUS_PARTIAL_TIMEOUT_AGREEMENT_OK ranks=4",output) ||
        error("GPU status-timeout worker did not report agreement after a partial timeout:\n$output")
    event_files=filter(name->startswith(name,"gpu-control-events-rank-"),readdir(directory))
    resource_files=filter(name->startswith(name,"gpu-control-resources-rank-"),readdir(directory))
    length(event_files)==4 || error("expected four per-rank event logs")
    length(resource_files)==4 || error("expected four per-rank resource logs")
    print(output)
    println("GPU_CONTROL_PERIODIC_DIAGNOSTICS_OK event_files=4 resource_files=4")
end
