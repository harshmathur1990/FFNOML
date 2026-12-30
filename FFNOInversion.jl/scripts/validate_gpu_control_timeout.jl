using MPI
using FFNOInversion

"""The output (stdout and stderr) of a detached command (mpiexec and its ranks in a process group of their own),
whether it ended within `limit` s (its process group is killed otherwise), and its process. The output is bounded too:
a process that outlives the command can hold the pipe open, so after `output_limit` s more the group is killed again,
the pipe is closed, and the output read so far is returned with a note."""
function bounded_output(job::Cmd;limit=180,output_limit=30)
    pipe=Pipe()
    process=run(pipeline(ignorestatus(job);stdout=pipe,stderr=pipe);wait=false)
    group=getpid(process)
    close(pipe.in)
    buffer=IOBuffer(); guard=ReentrantLock()
    reader=@async try
        while !eof(pipe)
            chunk=readavailable(pipe); lock(() -> write(buffer,chunk),guard)
        end
    catch     # the pipe closed below
    end
    exited=timedwait(() -> process_exited(process),limit;pollint=0.5)!==:timed_out
    exited || run(ignorestatus(`kill -KILL -- -$group`))
    held=timedwait(() -> istaskdone(reader),output_limit;pollint=0.5)===:timed_out
    if held
        run(ignorestatus(`kill -KILL -- -$group`)); close(pipe)
        timedwait(() -> istaskdone(reader),5;pollint=0.1)
    end
    output=lock(() -> String(take!(buffer)),guard)
    held && (output*="\n[output collection stopped $output_limit s after the command: a process outside it held the pipe]\n")
    output,exited,process
end

# the bound itself: a background process holding the pipe after its command exits ends the collection
let started=time()
    output,exited,_=bounded_output(Cmd(`sh -c 'echo holder-start; sleep 600 & exit 0'`;detach=true);limit=10,output_limit=2)
    exited && occursin("holder-start",output) && occursin("held the pipe",output) && time()-started<30 ||
        error("bounded_output did not stop a held pipe:\n$output")
    println("BOUNDED_OUTPUT_HELD_PIPE_OK")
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
            ("ack-then-raise",r"FFNO_RANK_FAILURE rank=1 [^\n]*\n[^\n]*lost rank 0 after acknowledging[^\n]*injected failure after writing"),
            ("decision-stall",r"FFNO_RANK_FAILURE rank=[123] [^\n]*\n[^\n]*lost rank 0 after acknowledging[^\n]*no PROCEED or CANCEL from rank 0 within 10\.0 s"))
        failure_output,exited,_=bounded_output(Cmd(`$(MPI.mpiexec()) -n 4 $(Base.julia_cmd()) --project=$(dirname(@__DIR__)) --threads=2 $worker $mode`;detach=true))
        exited || error("GPU agreement-failure worker ($mode) did not finish within 180 s:\n$failure_output")
        occursin(expected,failure_output) && !occursin("GPU_AGREEMENT_FAILURE_NOT_ABORTED",failure_output) ||
            error("GPU agreement failure ($mode) did not abort the job:\n$failure_output")
        println("GPU_CONTROL_AGREEMENT_FAILURE_ABORT_OK mode=$mode ranks=4")
    end
end
