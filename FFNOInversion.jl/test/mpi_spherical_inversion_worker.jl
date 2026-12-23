# Spherical inversions across ranks and threads (docs/views.md, Phase 7): the objective,
# its gradient (the residual VJP of the residuals) and the Gauss-Newton product Jᵀ J v of an inversion with a spherical
# dataset, alone, mixed with a Cartesian one, and polarized with controls in the observer's frame, agree to 1e-10 for any number of ranks and threads; and the per-sample
# outputs of a run on the population mesh are gathered on any number of ranks.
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
    # velocity and field controls in the frame of the spherical view, Stokes I, Q, U, V
    dir = joinpath(out, "run_$(context.size)ranks_$(Threads.nthreads())threads_framed"); isroot(context) && mkpath(dir); barrier(context)
    f = _spherical_inversion_problem(dir; atmosphere=_framed_atmosphere(), edit! = _framed_document!, context)
    p = SG.initial_parameters(f.layout); linear = SG.coupled_residual_linearization(f.problem, f.layout, p, context)
    jv = SG.residual_jvp(linear, randn(MersenneTwister(3), length(p)))
    results[:framed] = (objective=linear.evaluation.components.total, gradient=SG.residual_vjp(linear, linear.residual),
        gauss_newton=SG.residual_vjp(linear, jv), jv_norm=sqrt(allreduce_sum(sum(abs2, jv), context)))
    # the per-sample outputs after a synthesis on the population mesh: only the root holds the mesh atmosphere, and every
    # rank must take the same (collective) path through `_gather_views`, or the ranks' collectives differ
    dir = joinpath(out, "run_$(context.size)ranks_$(Threads.nthreads())threads_samples"); isroot(context) && mkpath(dir); barrier(context)
    f = _spherical_inversion_problem(dir; edit! = d -> (d["outputs"]["spherical_samples"] = true), context)
    m = f.problem.model.synthesizer; m isa SG.SphericalViewsSynthesizer && m.mesh_model !== nothing ||
        error("the samples run needs spherical views on the population mesh")
    views = SG._gather_views(f.config, f.problem.model, f.problem.workspace, f.problem.distributed, context)
    isroot(context) && views.mesh === nothing && error("the root gathered no mesh atmosphere for the per-sample outputs")
    # the ranks' next collective must pair with itself: a rank left with another collective of `_gather_views` gives another sum
    s = allreduce_sum(1.0, context); s == context.size || error("the ranks' collectives of _gather_views differ (sum $s)")
    isroot(context) && (serialize(joinpath(out, "inversion_$(context.size)ranks_$(Threads.nthreads())threads.jls"), results);
        println("MPI_SPHERICAL_INVERSION_WORKER_OK ranks=$(context.size) threads=$(Threads.nthreads())"))
finally
    finalize_parallel!(context)
end
