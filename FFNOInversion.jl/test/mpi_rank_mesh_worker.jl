using Serialization

# Population mesh features built by every rank for its own columns against rank 0 building them for the gathered
# atmosphere: `mpiexec -n R julia --project test/mpi_rank_mesh_worker.jl OUT` (R = 1, 2, 3; x slabs, NX = 11 gives
# uneven splits). Rank 0 serializes the gathered populations to OUT_n<R>.jls; test/mpi_rank_mesh_compare.jl checks
# that they do not depend on R.

include(joinpath(@__DIR__,"rank_mesh_setup.jl"))

out=ARGS[1]
context=initialize_parallel(options=ParallelOptions(enabled=true,decomposition=:x_slabs,threads_per_rank=Threads.nthreads()))
R=context.size
ts=@testset "population mesh features per rank n=$R" begin
    gathered=rank_mesh_checks(context)
    isroot(context) && serialize("$(out)_n$(R).jls",gathered)
end
finalize_parallel!(context)
