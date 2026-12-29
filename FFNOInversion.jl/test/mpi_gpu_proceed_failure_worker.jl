using FFNOInversion

# Rank 0 tells its first peer to proceed to the post-launch barrier, and telling the second fails: the first already
# waits in the barrier, so rank 0 must abort the job (validate_gpu_control_timeout.jl expects the abort).
context=initialize_parallel(options=ParallelOptions(enabled=true,threads_per_rank=Threads.nthreads(),
    gpu_connect_timeout_seconds=5.0))
try
    if isroot(context)
        told=Ref(0)
        @eval FFNOInversion _let_gpu_peer_proceed(socket)=($told[]+=1)==2 ? error("injected PROCEED failure") :
            (write(socket,_GPU_STATUS_PROCEED); flush(socket); nothing)
    end
    launch_gpu!(RootGPUCoordinator(() -> :sent),context)
    println("GPU_PROCEED_FAILURE_NOT_ABORTED rank=$(context.rank)")
finally
    finalize_parallel!(context)
end
