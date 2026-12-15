using FFNOInversion, Serialization
ENV["FFNO_ANALYTIC_FIXTURES_ONLY"]="1"
backend=get(ENV,"LM_LINEAR_SOLVER","dense")
if backend=="krylov"
    ENV["FFNO_MF_FIXTURES_ONLY"]="1";include("matrix_free_lm.jl")
else
    include("analytic_lm.jl")
end
context=initialize_parallel(options=ParallelOptions(enabled=true,threads_per_rank=Threads.nthreads()))
try
    f=analytic_lm_fixture(context)
    options=LMSolverOptions(linear_solver=Symbol(backend),max_iterations=parse(Int,get(ENV,"LM_ITERATIONS","4")),
        preconditioner=Symbol(get(ENV,"LM_PRECONDITIONER","block_diagonal")),
        cg_relative_tolerance=1e-9,cg_max_iterations=20,
        gradient_tolerance=1e-12,objective_tolerance=0.0,checkpoint_path=get(ENV,"LM_CHECKPOINT",""),
        restart_file=get(ENV,"LM_RESTART_FILE",""),debug_dump=get(ENV,"LM_DEBUG_DUMP",""))
    source=get(ENV,"LM_INITIAL_CONTROLS","")
    initial=isempty(source) ? initial_parameters(f.layout) : FFNOInversion._lm_initial_controls(source,f.layout,f.problem,context)
    result=lm_invert!(f.problem,f.layout,context;initial,options,restart=get(ENV,"LM_RESTART","0")=="1")
    if isroot(context)
        open(get(ENV,"LM_RESULT","lm-result.bin"),"w") do io
            serialize(io,(parameters=result.state.parameters,objective=result.state.objective,damping=result.state.damping,
                termination=result.state.termination,iteration=result.state.iteration))
        end
        println("ANALYTIC_LM_MPI_OK ranks=$(context.size) objective=$(result.state.objective)")
    end
finally
    finalize_parallel!(context)
end
