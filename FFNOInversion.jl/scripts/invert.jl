loading=time()
using FFNOInversion, Profile
rank=get(ENV,"PMI_RANK",get(ENV,"OMPI_COMM_WORLD_RANK",get(ENV,"SLURM_PROCID","0")))
rank=="0" && println("RUN phase=load seconds=$(round(time()-loading;digits=2)) (package load, rank 0)")

# --finish: do not iterate; write the outputs of the selected solver checkpoint's parameters.
finish="--finish" in ARGS; arguments=filter(!=("--finish"),ARGS)
length(arguments)==2 || error("usage: julia --project=. scripts/invert.jl [--finish] CONFIG.toml MODEL_FACTORY.jl")
include(abspath(arguments[2]))
isdefined(Main,:FFNO_INVERSION_FACTORY) || error(
    "MODEL_FACTORY.jl must define FFNO_INVERSION_FACTORY::InversionModelFactory")
factory=getfield(Main,:FFNO_INVERSION_FACTORY)
factory isa InversionModelFactory || error("FFNO_INVERSION_FACTORY has the wrong type")
# FFNO_PROFILE_DIR: a CPU profile of the whole run (compilation included), one per rank: profile_rank<R>_flat.txt and
# profile_rank<R>_tree.txt in that directory.
profile=get(ENV,"FFNO_PROFILE_DIR","")
if isempty(profile)
    run_inversion_files!(arguments[1],factory;finish=finish)
else
    Profile.init(n=2*10^8,delay=0.01)
    Profile.@profile run_inversion_files!(arguments[1],factory;finish=finish)
    mkpath(profile)
    for (format,name) in ((:flat,"flat"),(:tree,"tree"))
        open(joinpath(profile,"profile_rank$(rank)_$name.txt"),"w") do io
            Profile.print(IOContext(io,:displaysize=>(100000,300));format,C=false,mincount=20,
                (format===:flat ? (sortedby=:count,) : (maxdepth=80,noisefloor=2.0))...)
        end
    end
end
