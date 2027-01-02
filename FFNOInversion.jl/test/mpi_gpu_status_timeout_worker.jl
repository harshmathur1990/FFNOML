using FFNOInversion

directory=get(ENV,"GPU_TIMEOUT_DIAGNOSTICS_DIR","")
isempty(directory) && error("GPU_TIMEOUT_DIAGNOSTICS_DIR must be set")
context=initialize_parallel(options=ParallelOptions(enabled=true,
    threads_per_rank=Threads.nthreads(),gpu_connect_timeout_seconds=5.0,
    gpu_status_timeout_seconds=0.3,gpu_diagnostic_interval_seconds=0.05,
    gpu_diagnostics_directory=directory))
try
    caught=false; timed_out=false
    try
        launch_gpu!(RootGPUCoordinator(() -> (sleep(1.0); :late)),context)
    catch exception
        message=sprint(showerror,exception)
        caught=true
        timed_out=occursin("timed out after 0.3 s waiting",message)
    end
    allreduce_sum(caught ? 1 : 0,context)==context.size ||
        error("status-timeout failure did not reach every rank")
    allreduce_sum(timed_out ? 1 : 0,context)==context.size-1 ||
        error("non-root ranks did not report the internal status timeout")
    barrier(context)
    recovered=launch_gpu!(RootGPUCoordinator(() -> 42),context)
    isroot(context) && recovered!=42 && error("GPU control did not recover after status timeout")
    barrier(context)
    label=lpad(context.rank,4,'0')
    events=read(joinpath(directory,"gpu-control-events-rank-$label.log"),String)
    local_ok=occursin("gpu_diagnostics_initialized",events) &&
        occursin("gpu_diagnostics_stopped",events) &&
        (isroot(context) || occursin("gpu_status_timeout",events))
    allreduce_sum(local_ok ? 1 : 0,context)==context.size ||
        error("periodic GPU-control diagnostics are incomplete")
    isroot(context) && println("MPI_GPU_STATUS_TIMEOUT_RECOVERY_OK ranks=$(context.size)")

    # Only rank 1 gives up waiting; the others receive rank 0's status. Rank 0's write to rank 1 may still succeed, so
    # it must not let the others enter the post-launch barrier: every rank raises, none waits in a collective.
    context.rank==1 && (ENV["FFNO_GPU_STATUS_TIMEOUT"]="0.3")
    context.rank>1 && (ENV["FFNO_GPU_STATUS_TIMEOUT"]="0")
    barrier(context)
    message=""
    try
        launch_gpu!(RootGPUCoordinator(() -> (sleep(1.0); :late)),context)
    catch exception
        message=sprint(showerror,exception)
    end
    delete!(ENV,"FFNO_GPU_STATUS_TIMEOUT")
    allreduce_sum(isempty(message) ? 0 : 1,context)==context.size ||
        error("a rank-1 status timeout did not end the GPU-control call on every rank")
    # rank 0's write to rank 1 fails, or succeeds and rank 1's acknowledgement is missing
    expected=context.rank==0 ? r"failed to notify 1 control peers|did not acknowledge" :
        context.rank==1 ? r"timed out after 0.3 s waiting" : r"the root cancelled the call"
    allreduce_sum(occursin(expected,message) ? 1 : 0,context)==context.size ||
        error("unexpected GPU-control failure on rank $(context.rank): $message")
    barrier(context)
    launch_gpu!(RootGPUCoordinator(() -> 7),context)==(isroot(context) ? 7 : nothing) ||
        error("GPU control did not recover after a rank-1 status timeout")
    isroot(context) && println("MPI_GPU_STATUS_PARTIAL_TIMEOUT_AGREEMENT_OK ranks=$(context.size)")

    # Rank 1 reads the status (rank 0's write to it succeeds) and acknowledges it only after rank 0's deadline (5 s),
    # its connection open: rank 0 cancels the call on every peer, rank 1 included, and every rank raises.
    # (the control plane is DistributedBridge.root_execute's)
    context.rank==1 && @eval FFNOInversion.DistributedBridge _acknowledge_status(control)=(sleep(7.0);
        write(control,_STATUS_ACK); flush(control); nothing)
    barrier(context)
    message=""
    try
        launch_gpu!(RootGPUCoordinator(() -> :sent),context)
    catch exception
        message=sprint(showerror,exception)
    end
    # (the library's definition again)
    context.rank==1 && @eval FFNOInversion.DistributedBridge _acknowledge_status(control)=(write(control,_STATUS_ACK);
        flush(control); nothing)
    expected=context.rank==0 ? r"did not acknowledge the root's status.*not every acknowledgement arrived" :
        r"the root cancelled the call"
    allreduce_sum(occursin(expected,message) ? 1 : 0,context)==context.size ||
        error("unexpected outcome of a missing acknowledgement on rank $(context.rank): $(repr(message))")
    barrier(context)
    launch_gpu!(RootGPUCoordinator(() -> 8),context)==(isroot(context) ? 8 : nothing) ||
        error("GPU control did not recover after a missing acknowledgement")
    isroot(context) && println("MPI_GPU_STATUS_MISSING_ACK_AGREEMENT_OK ranks=$(context.size)")
finally
    finalize_parallel!(context)
end
