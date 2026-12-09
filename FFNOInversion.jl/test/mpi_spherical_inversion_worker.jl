# Spherical inversions across ranks and threads (docs/spherical-geometry/implementation.md §12, Phase 7): the objective,
# its gradient (the residual VJP of the residuals) and the Gauss-Newton product Jᵀ J v of an inversion with a spherical
# dataset, alone and mixed with a Cartesian one, agree to 1e-10 for any number of ranks and threads.
# `mpiexec -n R julia --project --threads=T test/mpi_spherical_inversion_worker.jl OUTDIR`, then
# test/mpi_spherical_inversion_compare.jl OUTDIR.
using FFNOInversion, Serialization, Random, LinearAlgebra
include("spherical_inversion_fixtures.jl")
out = ARGS[1]
context = initialize_parallel(options=ParallelOptions(enabled=true, threads_per_rank=Threads.nthreads()))
try
    results = Dict{Symbol,Any}()
    for mixed in (false, true)
        dir = joinpath(out, "run_$(context.size)ranks_$(Threads.nthreads())threads_$(mixed ? "mixed" : "spherical")")
        isroot(context) && mkpath(dir); barrier(context)
        f = _spherical_inversion_problem(dir; mixed, horizontal=1e7, context)
        p = SG.initial_parameters(f.layout)
        linear = SG.coupled_residual_linearization(f.problem, f.layout, p, context)
        jv = SG.residual_jvp(linear, randn(MersenneTwister(3), length(p)))
        results[mixed ? :mixed : :spherical] = (objective=linear.evaluation.components.total,
            gradient=SG.residual_vjp(linear, linear.residual), gauss_newton=SG.residual_vjp(linear, jv),
            jv_norm=sqrt(allreduce_sum(sum(abs2, jv), context)))
    end
    isroot(context) && (serialize(joinpath(out, "inversion_$(context.size)ranks_$(Threads.nthreads())threads.jls"), results);
        println("MPI_SPHERICAL_INVERSION_WORKER_OK ranks=$(context.size) threads=$(Threads.nthreads())"))
finally
    finalize_parallel!(context)
end
