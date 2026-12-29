# Whether a run needs the FFNO service (GPUs on a cluster): prints "required" or "not required" (ffno_service_required,
# or a model factory file's FFNO_SERVICE_REQUIRED). Run from the run directory, as the run itself:
#   julia --project=. scripts/ffno_service_required.jl CONFIG.toml [MODEL_FACTORY.jl]
using FFNOInversion

length(ARGS) in (1,2) || error("usage: julia --project=. scripts/ffno_service_required.jl CONFIG.toml [MODEL_FACTORY.jl]")
config=load_config(ARGS[1])
required=length(ARGS)==2 && !isempty(ARGS[2]) ? (load_model_factory(ARGS[2]); factory_service_required()) :
    ffno_service_required(config)
println(required ? "required" : "not required")
