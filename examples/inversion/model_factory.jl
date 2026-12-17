# The H and Ca II networks: one FFNO per species, each given its species (atoms) so it builds its own level data.
using FFNOInversion
using Libdl
using Muspel

const RUN_DIR = abspath(get(ENV, "FFNOML_RUN_DIR", @__DIR__))

required_path(parts...) = begin
    path = joinpath(RUN_DIR, parts...)
    isfile(path) || error("Required inversion asset is missing: $path")
    path
end

const CHECKPOINTS = Dict(
    :H => required_path("training_FFNO3D_zscale_expand_lognlte", "3D_sim_train_H.pt"),
    :CA => required_path("training_FFNO3D_zscale_expand_lognlte", "3D_sim_train_CA.pt"),
)
const ATOM_FILES = Dict(
    :H => required_path("inputs", "atoms", "atom.h6_tiago2.yaml"),
    :CA => required_path("inputs", "atoms", "atom.ca2.yaml"),
)
const EOS_LIBRARY = joinpath(RUN_DIR, "inputs", "wittmann", "libwitt_ffno.$(Libdl.dlext)")
const PARTITION_FUNCTIONS = required_path("inputs", "pf_Kurucz.input")
const FFNO_INVERSION_ASSETS = Dict(
    "H checkpoint" => CHECKPOINTS[:H],
    "Ca checkpoint" => CHECKPOINTS[:CA],
    "H atom" => ATOM_FILES[:H],
    "Ca atom" => ATOM_FILES[:CA],
    "partition functions" => PARTITION_FUNCTIONS,
)
const FFNO_INVERSION_GENERATED_ASSETS = Dict("EOS library" => EOS_LIBRARY)

const LEVELS = Dict(:H => 6, :CA => 6)
const LEVEL_NAMES = Dict(
    species => Tuple("$species level $index" for index in 1:count)
    for (species, count) in LEVELS
)

function build_production_model(config, distributed, workspace, context)
    metadata(species) = PopulationMetadata(
        FFNO_INPUT_CHANNELS,
        LEVEL_NAMES[species],
        get(ENV, "FFNO_$(species)_CHECKPOINT_HASH", "unrecorded-example-checkpoint"),
    )
    # Each spec passes its species to ffno_model_factory: without `atoms` both networks take FFNOML_ACTIVE_ATOMS
    # (default H), and the Ca II network would be built with H's level data.
    specs = [FSDPModelSpec(species, CHECKPOINTS[species], metadata(species);
                           factory_kwargs=Dict("atoms" => [String(species)]))
             for species in (:H, :CA)]

    # Synthesis uses the Wittmann library; the equilibrium (pressure, density, electron density, heights) comes from
    # HSEMHS, configured in [equilibrium] (HSEMHS sets the pressure boundary). prepare_equilibrium checks that the
    # HSEMHS EOS table was built with the same partition functions and abundances as this library.
    eos = WittmannEOS(EOS_LIBRARY, PARTITION_FUNCTIONS)
    equilibrium = prepare_equilibrium(config, distributed, context; synthesis_eos=eos)

    diagnostics = get(ENV, "FFNO_GPU_DIAGNOSTICS_DIR", joinpath(RUN_DIR, "diagnostics"))
    populations = try
        # Native log tau: FFNO predicts on a height mesh like its training grids ([population.mesh]).
        launch_fsdp_population_models(
            specs,
            context;
            population_mesh=population_mesh_options(config),
            timeout_seconds=max(180.0, config.parallel.gpu_connect_timeout_seconds),
            diagnostics_directory=diagnostics,
            # FFNO_FSDP_LAUNCHER names the service launcher (run_local.sh sets the batched service). Unset: the Slurm FSDP service.
            (haskey(ENV, "FFNO_FSDP_LAUNCHER") ? (;launcher=ENV["FFNO_FSDP_LAUNCHER"]) : (;))...,
        )
    catch exception
        abort_on_rank_failure(exception, catch_backtrace(), context)
        close_equilibrium!(equilibrium)
        rethrow()
    end

    try
        # Muspel caches are built from a thermodynamically complete initial state.
        outcome = reconstruct_equilibrium!(equilibrium, distributed, context)
        outcome.valid || throw(ArgumentError(
            "the initial atmosphere has no valid equilibrium: $(outcome.reason); $(join(outcome.messages, "; "))"))
        # The FFNO predicts on the vertical columns; inclined [[views]] are sampled from them by the run itself.
        predict_distributed_populations!(workspace.populations, populations, distributed, context)
        synthesizer = build_synthesis_setup(
            config,
            distributed.local_atmosphere,
            workspace.populations,
            eos;
            atom_files=ATOM_FILES,
            # [equilibrium] eos_model = "nlte": the continuum's hydrogen and the Kurucz metals follow the NLTE EOS
            nlte_hydrogen=synthesis_hydrogen(equilibrium),
        )
        return HybridForwardModel(
            populations,
            NonPRD(),
            synthesizer,
            config.observation_model,
            equilibrium,
            CapabilityManifest(),
            prepared_equilibrium=outcome,
        )
    catch exception
        # Print this rank's error now and, with several MPI ranks, abort them all: the cleanup below is
        # collective and would otherwise wait forever for ranks that did not fail.
        abort_on_rank_failure(exception, catch_backtrace(), context)
        # Serial runs continue here: both are always closed and the original error is rethrown.
        close_model_resources!(populations, equilibrium, context)
        rethrow()
    end
end

const FFNO_INVERSION_FACTORY = InversionModelFactory(LEVELS, build_production_model)
(;factory=FFNO_INVERSION_FACTORY,assets=FFNO_INVERSION_ASSETS,
  generated_assets=FFNO_INVERSION_GENERATED_ASSETS)
