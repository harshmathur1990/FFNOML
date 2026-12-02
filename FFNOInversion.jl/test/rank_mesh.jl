include(joinpath(@__DIR__,"rank_mesh_setup.jl"))

@testset "Population mesh features built per rank (serial)" begin
    context=serial_context(options=ParallelOptions(threads_per_rank=Threads.nthreads()))
    rank_mesh_checks(context)
end
