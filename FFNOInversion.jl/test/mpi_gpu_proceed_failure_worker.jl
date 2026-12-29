using FFNOInversion

# Failures after every peer has acknowledged rank 0's status, which leave it unknown whether some rank waits in the
# post-launch barrier already; validate_gpu_control_timeout.jl expects the job to be aborted.
#   proceed-first: rank 0 writes PROCEED to its first peer, and the write then raises
#   ack-then-close: rank 1 acknowledges and closes its connection before rank 0's reply
#   ack-then-raise: rank 1's acknowledgement is written, and writing it then raises
mode=only(ARGS)
context=initialize_parallel(options=ParallelOptions(enabled=true,threads_per_rank=Threads.nthreads(),
    gpu_connect_timeout_seconds=5.0))
try
    if mode=="proceed-first" && isroot(context)
        @eval FFNOInversion _let_gpu_peer_proceed(socket)=(write(socket,_GPU_STATUS_PROCEED); flush(socket);
            error("injected failure after writing PROCEED"))
    elseif mode=="ack-then-close" && context.rank==1
        @eval FFNOInversion _acknowledge_gpu_status(control)=(write(control,_GPU_STATUS_ACK); flush(control);
            close(control))
    elseif mode=="ack-then-raise" && context.rank==1
        @eval FFNOInversion _acknowledge_gpu_status(control)=(write(control,_GPU_STATUS_ACK); flush(control);
            error("injected failure after writing the acknowledgement"))
    end
    launch_gpu!(RootGPUCoordinator(() -> :sent),context)
    barrier(context)
    println("GPU_AGREEMENT_FAILURE_NOT_ABORTED rank=$(context.rank)")
finally
    finalize_parallel!(context)
end
