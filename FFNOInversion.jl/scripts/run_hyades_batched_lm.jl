#= Launch CPU MPI inversion on Hyades workers with one remote batched AD service on an Eagle GPU host (eagle7/8 NVIDIA,
eagle9 AMD MI100 with ROCm torch), or with the FFNO service on the CPU ranks of hyades hosts (FFNO_FSDP_CPU_HOSTS).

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
# host or host:ranks; hosts without a count take FFNO_CPU_RANKS_PER_HOST, so nodes of different size can all be filled
entries=split(get(ENV,"FFNO_CPU_HOSTS",join(["hyades$i" for i in 2:21],',')),',')
all(h->occursin(r"^hyades(?:[2-9]|1[0-9]|2[01])(?::[1-9][0-9]*)?$",h),entries) ||
    error("FFNO_CPU_HOSTS must list hyades2 through hyades21, each optionally with :ranks")
default_ranks=parse(Int,get(ENV,"FFNO_CPU_RANKS_PER_HOST","1"));threads=parse(Int,get(ENV,"FFNO_CPU_THREADS","4"))
default_ranks>0&&threads>0 || error("ranks and threads must be positive")
hosts=[first(split(h,':')) for h in entries]
host_ranks=[occursin(':',h) ? parse(Int,last(split(h,':'))) : default_ranks for h in entries]
length(unique(hosts))==length(hosts) || error("duplicate CPU host")
ENV["FFNO_GPU_CONTROL_HOST"]=get(ENV,"FFNO_GPU_CONTROL_HOST",first(hosts))
parallel=get(TOML.parsefile(config),"parallel",Dict())
get(parallel,"enabled",false) || error("configuration must enable parallel execution")
configured=get(parallel,"threads_per_rank",threads)
configured==threads || error("configuration threads_per_rank=$configured differs from FFNO_CPU_THREADS=$threads; update the configuration before launching")
# The executable must exist at the same path on every worker.
julia=get(ENV,"FFNO_JULIA",joinpath(Sys.BINDIR,Base.julia_exename()))
# FFNO_FSDP_CPU_HOSTS: the FFNO service on the CPU ranks of these hyades hosts (ffno_fsdp_service_cpu_hosts.sh), their RAM
# holding x slabs of the cube; otherwise the batched service on one Eagle GPU host
cpu_service_hosts=split(get(ENV,"FFNO_FSDP_CPU_HOSTS",""),',';keepempty=false)
if isempty(cpu_service_hosts)
    service_host=ENV["FFNO_FSDP_SERVICE_HOST"]=get(ENV,"FFNO_FSDP_SERVICE_HOST","eagle7")
    occursin(r"^eagle[7-9]$",service_host) || error("FFNO_FSDP_SERVICE_HOST must be eagle7, eagle8 or eagle9")
    amd=service_host=="eagle9"
    ENV["FFNO_FSDP_LAUNCHER"]=joinpath(@__DIR__,"ffno_batched_service_ssh.sh")
    ENV["FFNO_FSDP_REMOTE_SETUP"]=get(ENV,"FFNO_FSDP_REMOTE_SETUP",amd ? "source ~/loadamd.sh >/dev/null 2>&1" : "source ~/loadnvidia.sh >/dev/null 2>&1")
    ENV["FFNO_FSDP_PYTHON"]=get(ENV,"FFNO_FSDP_PYTHON",amd ? joinpath(homedir(),"amdenv","bin","python3.12") : joinpath(homedir(),"nvidiaenv","bin","python"))
else
    all(h->occursin(r"^hyades(?:[2-9]|1[0-9]|2[01])$",h),cpu_service_hosts) || error("FFNO_FSDP_CPU_HOSTS must list hyades2 through hyades21")
    length(cpu_service_hosts)>=2 || error("FFNO_FSDP_CPU_HOSTS: the CPU service needs at least two hosts")
    service_host=ENV["FFNO_FSDP_SERVICE_HOST"]=first(cpu_service_hosts)
    ENV["FFNO_FSDP_LAUNCHER"]=joinpath(@__DIR__,"ffno_fsdp_service_cpu_hosts.sh")
    ENV["FFNO_FSDP_IFACE"]=get(ENV,"FFNO_FSDP_IFACE","ibp65s0")      # the IPoIB interface of the InfiniBand nodes
    ENV["FFNO_FSDP_PYTHON"]=get(ENV,"FFNO_FSDP_PYTHON",joinpath(homedir(),"nvidiaenv","bin","python"))
end
ENV["FFNO_FSDP_SERVICE_PORT"]=get(ENV,"FFNO_FSDP_SERVICE_PORT","29971")
rank_script=joinpath(@__DIR__,"run_hyades_inversion_rank.sh")
finish=length(ARGS)==3 ? ["--finish"] : String[]
# MPICH hangs in MPI_Init across hosts unless pinned to one interface (hostnames resolve to IPv6 link-local addresses);
# ibp65s0 is the IPoIB interface of the InfiniBand nodes.
iface=get(ENV,"FFNO_MPI_IFACE",length(hosts)>1 ? "ibp65s0" : "")
pinning=isempty(iface) ? String[] : ["-iface",iface,"-genv","FI_PROVIDER","tcp","-genv","FI_TCP_IFACE",iface]
total=sum(host_ranks)
command=`$(MPI.mpiexec()) -hosts $(join(string.(hosts,':',host_ranks),',')) $pinning -n $total bash -l $rank_script $julia $project $threads $config $factory $finish`
println("Launching $total CPU ranks ($(join(string.(hosts,':',host_ranks),' '))), $threads threads per rank$(isempty(iface) ? "" : ", MPI over $iface"); $(isempty(cpu_service_hosts) ? "batched AD service on $service_host" : "CPU FFNO service on $(join(cpu_service_hosts,','))")")
flush(stdout)
run(command)
