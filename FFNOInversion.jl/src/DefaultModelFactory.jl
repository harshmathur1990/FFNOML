"""
    default_model_factory() -> InversionModelFactory

The model of a run from its configuration alone: the FFNO networks of `[ffno.<species>]` for the species an FFNO line
needs (`ffno_species`), the synthesis EOS of `[synthesis_eos]`, the equilibrium of `[equilibrium]`. A species given in
`[population.given]` is read instead of predicted, and no FFNO service starts when none is left to predict. A model
factory file (`scripts/invert.jl CONFIG.toml MODEL_FACTORY.jl`) replaces it for setups it does not cover.

Environment: `FFNO_FSDP_LAUNCHER` names the service launcher (default the Slurm one); the service's diagnostics go to
`[parallel] gpu_diagnostics_directory`, else `FFNO_GPU_DIAGNOSTICS_DIR`, else `<run>/diagnostics` (`FFNOML_RUN_DIR`,
else the working directory).
"""
default_model_factory()=InversionModelFactory(ffno_species,build_default_model)

"""The service's model of each species in `species` (name => levels); a given species ([population.given]) needs no checkpoint."""
function _ffno_specs(config,species)
    given=config.given_populations===nothing ? Symbol[] : collect(keys(config.given_populations.files))
    map(sort!(collect(keys(species));by=string)) do name
        haskey(config.models.ffno,name) || throw(ArgumentError(
            "an FFNO line needs $name populations: add [ffno.$name] (checkpoint, atom) to the configuration"))
        entry=config.models.ffno[name]
        hash=isempty(entry.checkpoint_sha256) ? get(ENV,"FFNO_$(name)_CHECKPOINT_HASH","unrecorded") : entry.checkpoint_sha256
        metadata=PopulationMetadata(FFNO_INPUT_CHANNELS,Tuple("$name level $i" for i in 1:species[name]),hash)
        # the species tells the service's network its level data (else it takes FFNOML_ACTIVE_ATOMS)
        kwargs=merge(Dict{String,Any}("atoms"=>[String(name)]),entry.model_config)
        name in given && return FSDPModelSpec(name,entry.checkpoint,"ffno.model_factory","create_ffno3d",metadata,kwargs)
        isempty(entry.checkpoint) && throw(ArgumentError("[ffno.$name] needs checkpoint: $name is predicted, not given"))
        isfile(entry.checkpoint) || throw(ArgumentError("ffno.$name.checkpoint not found: $(entry.checkpoint)"))
        FSDPModelSpec(name,entry.checkpoint,metadata;factory_kwargs=kwargs)
    end
end

_synthesis_eos(models::ModelConfig)=WittmannEOS(synthesis_eos_library(models),synthesis_partition_functions(models))

function _service_diagnostics_directory(config)
    isempty(config.parallel.gpu_diagnostics_directory) || return config.parallel.gpu_diagnostics_directory
    get(ENV,"FFNO_GPU_DIAGNOSTICS_DIR",joinpath(get(ENV,"FFNOML_RUN_DIR",pwd()),"diagnostics"))
end

"""The `build_model` of `default_model_factory` (see `InversionModelFactory`)."""
function build_default_model(config,distributed,workspace,context)
    # Synthesis uses the Wittmann library; the equilibrium (pressure, density, electron density, heights) comes from
    # HSEMHS ([equilibrium]), which checks that its EOS table was built with the library's partition functions and abundances,
    # or, with [density], from the prescribed-density backend (DensityCorrectionBackend: rho and ne of the input, the same check).
    # Each rank checks the files itself: a failure on one aborts them all, rather than leaving the others in collectives.
    specs,eos=try
        _ffno_specs(config,ffno_species(config)),_synthesis_eos(config.models)
    catch exception
        abort_on_rank_failure(exception,catch_backtrace(),context)
        rethrow()
    end
    equilibrium=prepare_equilibrium(config,distributed,context;synthesis_eos=eos)
    populations=try
        launch_fsdp_population_models(specs,context;population_mesh=population_mesh_options(config),
            timeout_seconds=max(180.0,config.parallel.gpu_connect_timeout_seconds),
            diagnostics_directory=_service_diagnostics_directory(config),
            (haskey(ENV,"FFNO_FSDP_LAUNCHER") ? (;launcher=ENV["FFNO_FSDP_LAUNCHER"]) : (;))...)
    catch exception
        abort_on_rank_failure(exception,catch_backtrace(),context)
        close_equilibrium!(equilibrium)
        rethrow()
    end
    try
        # Muspel's caches are built from a thermodynamically complete initial state
        outcome=reconstruct_equilibrium!(equilibrium,distributed,context)
        outcome.valid || throw(ArgumentError(
            "the initial atmosphere has no valid equilibrium: $(outcome.reason); $(join(outcome.messages,"; "))"))
        predict_distributed_populations!(workspace.populations,populations,distributed,context)
        synthesizer=build_synthesis_setup(config,distributed.local_atmosphere,workspace.populations,eos;
            atom_files=ffno_atom_files(config.models),nlte_hydrogen=synthesis_hydrogen(equilibrium))
        HybridForwardModel(populations,NonPRD(),synthesizer,config.observation_model,equilibrium,CapabilityManifest();
            prepared_equilibrium=outcome)
    catch exception
        # this rank's error now, and with several ranks abort them all: the collective cleanup below would wait for them
        abort_on_rank_failure(exception,catch_backtrace(),context)
        close_model_resources!(populations,equilibrium,context)
        rethrow()
    end
end

"""
    load_model_factory(path=nothing) -> InversionModelFactory

`default_model_factory()` without `path`; with it, the factory a model factory file defines as `FFNO_INVERSION_FACTORY`
(included into `Main`), for setups the configuration does not cover.
"""
function load_model_factory(path::Union{Nothing,AbstractString}=nothing)
    path===nothing && return default_model_factory()
    Base.include(Main,abspath(path))
    Base.invokelatest(isdefined,Main,:FFNO_INVERSION_FACTORY) || throw(ArgumentError(
        "$path must define FFNO_INVERSION_FACTORY::InversionModelFactory"))
    factory=Base.invokelatest(getglobal,Main,:FFNO_INVERSION_FACTORY)
    factory isa InversionModelFactory || throw(ArgumentError("FFNO_INVERSION_FACTORY of $path has the wrong type"))
    factory
end
