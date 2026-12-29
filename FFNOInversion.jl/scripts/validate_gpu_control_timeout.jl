using MPI
using FFNOInversion

"""The output (stdout and stderr) of a detached command (mpiexec and its ranks in a process group of their own),
whether it ended within 180 s (its process group is killed otherwise), and its process."""
function bounded_output(job::Cmd)
    pipe=Pipe()
    process=run(pipeline(ignorestatus(job);stdout=pipe,stderr=pipe);wait=false)
    group=getpid(process)
    close(pipe.in)
    reader=@async read(pipe,String)
    exited=timedwait(() -> process_exited(process),180;pollint=0.5)!==:timed_out
    exited || run(ignorestatus(`kill -KILL -- -$group`))
    fetch(reader),exited,process
end

mktempdir() do directory
    command=`$(MPI.mpiexec()) -n 4 $(Base.julia_cmd()) --project=$(dirname(@__DIR__)) --threads=2 $(joinpath(dirname(@__DIR__),"test","mpi_gpu_status_timeout_worker.jl"))`
    # bounded: a rank left waiting in a collective the others never enter is a failure, not a stalled part
    output,exited,process=bounded_output(Cmd(addenv(command,"GPU_TIMEOUT_DIAGNOSTICS_DIR"=>directory);detach=true))
    exited || error("GPU status-timeout worker did not finish within 180 s (a rank waits in an MPI collective):\n$output")
    success(process) || error("GPU status-timeout worker failed:\n$output")
    occursin("MPI_GPU_STATUS_TIMEOUT_RECOVERY_OK ranks=4",output) ||
        error("GPU status-timeout worker did not report recovery:\n$output")
    occursin("MPI_GPU_STATUS_PARTIAL_TIMEOUT_AGREEMENT_OK ranks=4",output) ||
        error("GPU status-timeout worker did not report agreement after a partial timeout:\n$output")
    occursin("MPI_GPU_STATUS_MISSING_ACK_AGREEMENT_OK ranks=4",output) ||
        error("GPU status-timeout worker did not report agreement after a missing acknowledgement:\n$output")
    event_files=filter(name->startswith(name,"gpu-control-events-rank-"),readdir(directory))
    resource_files=filter(name->startswith(name,"gpu-control-resources-rank-"),readdir(directory))
    length(event_files)==4 || error("expected four per-rank event logs")
    length(resource_files)==4 || error("expected four per-rank resource logs")
    print(output)
    println("GPU_CONTROL_PERIODIC_DIAGNOSTICS_OK event_files=4 resource_files=4")

    # a failure after every peer acknowledged (some may wait in the barrier already) aborts the job
    worker=joinpath(dirname(@__DIR__),"test","mpi_gpu_proceed_failure_worker.jl")
    for (mode,expected) in (("proceed-first",r"FFNO_RANK_FAILURE rank=0 [^\n]*\n[^\n]*to proceed to the post-launch barrier failed"),
            ("ack-then-close",r"FFNO_RANK_FAILURE rank=[01] [^\n]*\n[^\n]*(lost rank 0 after acknowledging|to proceed to the post-launch barrier failed)"),
            ("ack-then-raise",r"FFNO_RANK_FAILURE rank=1 [^\n]*\n[^\n]*lost rank 0 after acknowledging[^\n]*injected failure after writing"))
        failure_output,exited,_=bounded_output(Cmd(`$(MPI.mpiexec()) -n 4 $(Base.julia_cmd()) --project=$(dirname(@__DIR__)) --threads=2 $worker $mode`;detach=true))
        exited || error("GPU agreement-failure worker ($mode) did not finish within 180 s:\n$failure_output")
        occursin(expected,failure_output) && !occursin("GPU_AGREEMENT_FAILURE_NOT_ABORTED",failure_output) ||
            error("GPU agreement failure ($mode) did not abort the job:\n$failure_output")
        println("GPU_CONTROL_AGREEMENT_FAILURE_ABORT_OK mode=$mode ranks=4")
    end
end
