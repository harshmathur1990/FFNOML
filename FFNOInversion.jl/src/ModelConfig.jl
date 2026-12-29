"""
The networks and the synthesis EOS of a run, from its configuration file (docs/configuration.md):

    [ffno.H]                               # one table per species the FFNO may predict
    checkpoint = "training/3D_sim_train_H.pt"   # not needed when the species is given ([population.given])
    atom = "inputs/atoms/atom.h6_tiago2.yaml"     # its lines and levels
    # model_config = {width = 48}          # overrides of the network's architecture (ffno.config.MODEL_CONFIG)
    # checkpoint_sha256 = "..."            # recorded in the provenance

    [synthesis_eos]                        # optional
    library = "inputs/wittmann/libwitt_ffno.so"
    partition_functions = "inputs/pf_Kurucz.input"

Relative paths start from the configuration file's directory. Without `library`, the synthesis loads the run's build
when it exists (`synthesis_eos_build`: `inputs/wittmann/libwitt_ffno.<so|dylib>` of the run directory, where the run
scripts build it on the node type that runs the job), else WittBifrostEOS's own build; without `partition_functions`,
WittBifrostEOS's file. A run predicts only the species that an FFNO line needs (`ffno_species`): a run without an H line loads no H network, and none starts when every one of them is given
(`[population.given]`).
"""
struct FFNOSpeciesConfig
    species::Symbol
    checkpoint::String                                    # "": none, for a species only ever given ([population.given])
    atom::String
    model_config::Dict{String,Any}
    checkpoint_sha256::String
end

struct ModelConfig
    ffno::Dict{Symbol,FFNOSpeciesConfig}
    eos_library::Union{Nothing,String}                    # nothing: the run directory's build, else WittBifrostEOS's own
    partition_functions::Union{Nothing,String}            # nothing: WittBifrostEOS's file
    directory::String                                     # of the configuration file
end
ModelConfig(directory=pwd())=ModelConfig(Dict{Symbol,FFNOSpeciesConfig}(),nothing,nothing,String(directory))

const _FFNO_SPECIES_KEYS=("checkpoint","atom","model_config","checkpoint_sha256")
# set from the table's species and the inputs, never by model_config: an H network built for Ca II would pass every
# shape check (six levels each) and predict with H's LTE tables
const _RESERVED_MODEL_CONFIG=("atoms","species","in_channels","out_channels","Cin","Cout","device")
const _SYNTHESIS_EOS_KEYS=("library","partition_functions")

_model_path(path,base)=isabspath(path) ? String(path) : normpath(joinpath(base,path))

function _ffno_species_config(name,raw,base)
    raw isa AbstractDict || throw(ArgumentError("[ffno.$name] must be a table (checkpoint, atom)"))
    unknown=setdiff(collect(keys(raw)),collect(_FFNO_SPECIES_KEYS))
    isempty(unknown) || throw(ArgumentError("unknown key(s) in [ffno.$name]: $(join(sort(unknown),", "))"))
    haskey(raw,"atom") || throw(ArgumentError("[ffno.$name] needs atom"))
    overrides=get(raw,"model_config",Dict{String,Any}())
    overrides isa AbstractDict || throw(ArgumentError("ffno.$name.model_config must be a table"))
    reserved=intersect(String.(collect(keys(overrides))),_RESERVED_MODEL_CONFIG)
    isempty(reserved) || throw(ArgumentError("ffno.$name.model_config may not set $(join(sort(reserved),", ")): "*
        "the table's species and the run set them"))
    species=Symbol(uppercase(String(name)))
    checkpoint=haskey(raw,"checkpoint") ? _model_path(String(raw["checkpoint"]),base) : ""
    FFNOSpeciesConfig(species,checkpoint,_model_path(String(raw["atom"]),base),
        Dict{String,Any}(String(k)=>v for (k,v) in overrides),String(get(raw,"checkpoint_sha256","")))
end

"""`[ffno.<species>]` and `[synthesis_eos]` of a configuration `cfg` whose file lies in `base`."""
function _model_config(cfg,base)
    ffno_raw=get(cfg,"ffno",Dict{String,Any}())
    ffno_raw isa AbstractDict || throw(ArgumentError("[ffno] must hold one table per species, e.g. [ffno.H]"))
    ffno=Dict{Symbol,FFNOSpeciesConfig}()
    for (name,raw) in ffno_raw
        entry=_ffno_species_config(name,raw,base)
        haskey(ffno,entry.species) && throw(ArgumentError("[ffno] names $(entry.species) twice"))
        ffno[entry.species]=entry
    end
    eos=get(cfg,"synthesis_eos",Dict{String,Any}())
    eos isa AbstractDict || throw(ArgumentError("[synthesis_eos] must be a table"))
    unknown=setdiff(collect(keys(eos)),collect(_SYNTHESIS_EOS_KEYS))
    isempty(unknown) || throw(ArgumentError("unknown key(s) in [synthesis_eos]: $(join(sort(unknown),", "))"))
    path(key)=haskey(eos,key) ? _model_path(String(eos[key]),base) : nothing
    ModelConfig(ffno,path("library"),path("partition_functions"),String(base))
end

"""The atom file of each species of `[ffno]`."""
ffno_atom_files(models::ModelConfig)=Dict{Symbol,String}(species=>entry.atom for (species,entry) in models.ffno)

"""
The FFNO lines of each region of `config` (empty for a region without an FFNO source), found among the lines of the atoms
of `[ffno]`, as the synthesis finds them.
"""
function ffno_lines_by_region(config)
    wanted=[any(source.mode===:ffno for source in region.sources) for region in config.regions]
    any(wanted) || return [FFNOLine[] for _ in config.regions]
    isempty(config.models.ffno) && throw(ArgumentError(
        "mode = \"ffno\" lines need the networks: add an [ffno.<species>] table (checkpoint, atom) per species, e.g. [ffno.H]"))
    atom_files=ffno_atom_files(config.models)
    for (species,file) in atom_files
        isfile(file) || throw(ArgumentError("ffno.$species.atom not found: $file"))
        # a swapped atom would select the other element's lines under this species' network
        element=uppercase(string(YAML.load_file(file)["element"]["symbol"]))
        element==string(species) || throw(ArgumentError("ffno.$species.atom is an atom of $element: $file"))
    end
    atom_lines=ffno_atom_lines(atom_files)
    [use ? ffno_region_lines(region,atom_lines;line_center=config.line_center) : FFNOLine[]
     for (region,use) in zip(config.regions,wanted)]
end

"""
The species whose populations the run needs, sorted, with their numbers of levels (from the atom files): those with an
FFNO line in a spectral window. A run whose windows hold no H line predicts no H, and likewise for every species.
"""
function ffno_species(config)
    levels=Dict{Symbol,Int}()
    for line in Iterators.flatten(ffno_lines_by_region(config))
        levels[line.species]=line.level_count
    end
    levels
end

"""Where the run scripts build the EOS library: `FFNO_WITTMANN_LIBRARY`, else `inputs/wittmann/libwitt_ffno.<so|dylib>` of
the run directory (`FFNOML_RUN_DIR`, else the configuration's directory)."""
synthesis_eos_build(models::ModelConfig)=abspath(get(ENV,"FFNO_WITTMANN_LIBRARY",
    joinpath(get(ENV,"FFNOML_RUN_DIR",models.directory),"inputs","wittmann","libwitt_ffno.$(Libdl.dlext)")))

"""The synthesis EOS library of `models`: `[synthesis_eos] library`, else the run's build when it exists
(`synthesis_eos_build`), else WittBifrostEOS's own."""
function synthesis_eos_library(models::ModelConfig)
    models.eos_library===nothing || return models.eos_library
    build=synthesis_eos_build(models)
    isfile(build) ? build : WittBifrostEOS.default_libwitt_path()
end
synthesis_partition_functions(models::ModelConfig)=something(models.partition_functions,WittBifrostEOS.default_pf_file())

"""
    ffno_service_required(config) -> Bool

Whether the run needs the FFNO service, the one part of FFNOInversion that runs on GPUs (on a cluster): some species an
FFNO line needs (`ffno_species`) is not supplied by `[population.given]`. A run of Kurucz LTE lines, or whose every
needed species is given, runs on CPUs alone.
"""
function ffno_service_required(config)
    given=config.given_populations===nothing ? Symbol[] : collect(keys(config.given_populations.files))
    !isempty(setdiff(keys(ffno_species(config)),given))
end

"""
    factory_service_required() -> Bool

Whether the model of a model factory file (included, `load_model_factory`) needs the FFNO service: its
`FFNO_SERVICE_REQUIRED` (a Bool) when it defines one, else true.
"""
factory_service_required()=Base.invokelatest(isdefined,Main,:FFNO_SERVICE_REQUIRED) ?
    Bool(Base.invokelatest(getglobal,Main,:FFNO_SERVICE_REQUIRED)) : true
