#= Launch CPU MPI inversion on Hyades workers with one remote batched AD service on Eagle7.

Usage: julia --project=FFNOInversion.jl scripts/run_hyades_batched_lm.jl CONFIG FACTORY [--finish]
Host list, ranks per host and threads are explicit environment settings; see docs/hyades-batched-lm.md.
=#
using MPI
using TOML
length(ARGS) in (2,3) || error("expected CONFIG FACTORY [--finish]")
length(ARGS)==2 || ARGS[3]=="--finish" || error("unknown argument")
project=dirname(@__DIR__)
config=abspath(ARGS[1]);factory=abspath(ARGS[2])
isfile(config)&&isfile(factory) || error("config or factory does not exist")
hosts=split(get(ENV,"FFNO_CPU_HOSTS",join(["hyades$i" for i in 2:21],',')),',')
all(h->occursin(r"^hyades(?:[2-9]|1[0-9]|2[01])$",h),hosts) || error("FFNO_CPU_HOSTS must list hyades2 through hyades21")
length(unique(hosts))==length(hosts) || error("duplicate CPU host")
ENV["FFNO_GPU_CONTROL_HOST"]=get(ENV,"FFNO_GPU_CONTROL_HOST",first(hosts))
ranks=parse(Int,get(ENV,"FFNO_CPU_RANKS_PER_HOST","1"));threads=parse(Int,get(ENV,"FFNO_CPU_THREADS","4"))
ranks>0&&threads>0 || error("ranks and threads must be positive")
parallel=get(TOML.parsefile(config),"parallel",Dict())
get(parallel,"enabled",false) || error("configuration must enable parallel execution")
configured=get(parallel,"threads_per_rank",threads)
configured==threads || error("configuration threads_per_rank=$configured differs from FFNO_CPU_THREADS=$threads; update the configuration before launching")
# The executable must exist at the same path on every worker.
julia=get(ENV,"FFNO_JULIA",joinpath(Sys.BINDIR,Base.julia_exename()))
ENV["FFNO_FSDP_SERVICE_HOST"]=get(ENV,"FFNO_FSDP_SERVICE_HOST","eagle7")
ENV["FFNO_FSDP_SERVICE_HOST"]=="eagle7" || error("this launcher uses Eagle7 for its GPU service")
ENV["FFNO_FSDP_SERVICE_PORT"]=get(ENV,"FFNO_FSDP_SERVICE_PORT","29971")
ENV["FFNO_FSDP_LAUNCHER"]=joinpath(@__DIR__,"ffno_batched_service_ssh.sh")
ENV["FFNO_FSDP_REMOTE_SETUP"]=get(ENV,"FFNO_FSDP_REMOTE_SETUP","source ~/loadnvidia.sh >/dev/null 2>&1")
ENV["FFNO_FSDP_PYTHON"]=get(ENV,"FFNO_FSDP_PYTHON",joinpath(homedir(),"nvidiaenv","bin","python"))
ENV["FFNO_BATCHED_CHUNK_DEPTH"]=get(ENV,"FFNO_BATCHED_CHUNK_DEPTH","2")
ENV["FFNO_BATCHED_CHUNK_ROWS"]=get(ENV,"FFNO_BATCHED_CHUNK_ROWS","2")
rank_script=joinpath(@__DIR__,"run_hyades_inversion_rank.sh")
finish=length(ARGS)==3 ? ["--finish"] : String[]
command=`$(MPI.mpiexec()) -hosts $(join(hosts,',')) -ppn $ranks -n $(ranks*length(hosts)) bash -l $rank_script $julia $project $threads $config $factory $finish`
println("Launching $(ranks*length(hosts)) CPU ranks, $threads threads per rank; batched AD service on Eagle7")
flush(stdout)
run(command)
