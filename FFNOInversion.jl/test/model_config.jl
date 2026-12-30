using Test
using FFNOInversion

# [ffno.<species>] and [synthesis_eos]: the model a run describes in its configuration, and the species it predicts: only
# those an FFNO line needs.
@testset "model configuration" begin
    F=FFNOInversion
    atoms=joinpath(@__DIR__,"..","..","inputs","atoms")
    H=joinpath(atoms,"atom.h6_tiago2.yaml"); CA=joinpath(atoms,"atom.ca2.yaml")
    halpha="[[regions]]\nstart_angstrom = 6562.0\nstep_angstrom = 0.1\ncount = 9\nnormalization = 1.0\npsf_type = \"none\"\n[[regions.sources]]\nmode = \"ffno\"\n"
    ca8542="[[regions]]\nstart_angstrom = 8541.9\nstep_angstrom = 0.1\ncount = 5\nnormalization = 1.0\npsf_type = \"none\"\n[[regions.sources]]\nmode = \"ffno\"\n"
    fe6302="[[regions]]\nstart_angstrom = 6301.3\nstep_angstrom = 0.01\ncount = 5\nnormalization = 1.0\npsf_type = \"none\"\n[[regions.sources]]\nmode = \"kurucz_lte\"\nlinelist_file = \"lines.list\"\n"
    mktempdir() do dir
        touch(joinpath(dir,"h.pt")); touch(joinpath(dir,"ca.pt"))
        networks="[ffno.H]\ncheckpoint = \"h.pt\"\natom = \"$H\"\n[ffno.ca]\ncheckpoint = \"ca.pt\"\natom = \"$CA\"\nmodel_config = {width = 48}\ncheckpoint_sha256 = \"abc\"\n"
        function config(regions;models=networks,extra="",table="t.h5")
            p=joinpath(dir,"c.toml")
            write(p,"""mode = "forward"\n[inputs]\ninitial_atmosphere_file = "a.h5"\n[outputs]\nsynthesis_file = "s.h5"\natmosphere_file = "o.h5"
            [atmosphere]\nvertical_coordinate = "log10tau500"\n[atmosphere.datasets]\nlogtau500 = "logtau500"\ntemperature = "temperature"\nvx = "vx"\nvy = "vy"\nvz = "vz"
            [equilibrium]\nbackend = "HSEMHS"\nmodel = "column_hse"\neos_table_file = "$table"\n[grid]\ndx_m = 1.0e5\ndy_m = 1.0e5\n$regions$models$extra
            [physics]\nredistribution = "non_prd"\n[observation]\nstokes = ["I"]\n[solver]\nmax_iterations = 0\n[parallel]\nenabled = false\nthreads_per_rank = 1\n""")
            F.load_expanded_config(p)
        end
        cfg=config(halpha*ca8542)
        @test sort!(collect(keys(cfg.models.ffno)))==[:CA,:H]                          # species names upper case
        @test cfg.models.ffno[:H].checkpoint==joinpath(dir,"h.pt")                      # relative to the configuration
        @test cfg.models.ffno[:CA].atom==CA && cfg.models.ffno[:CA].model_config==Dict("width"=>48)
        @test cfg.models.eos_library===nothing && cfg.models.partition_functions===nothing
        @test synthesis_partition_functions(cfg.models)==F.WittBifrostEOS.default_pf_file()
        # the run directory's library build, when it exists, before WittBifrostEOS's own; the run directory is
        # FFNOML_RUN_DIR (unset here, as a test harness may set it), else the configuration's, and FFNO_WITTMANN_LIBRARY
        # names the build itself
        withenv("FFNOML_RUN_DIR"=>nothing,"FFNO_WITTMANN_LIBRARY"=>nothing) do
            @test synthesis_eos_library(cfg.models)==F.WittBifrostEOS.default_libwitt_path()
            local_build=joinpath(dir,"inputs","wittmann","libwitt_ffno.$(F.Libdl.dlext)"); mkpath(dirname(local_build)); touch(local_build)
            @test synthesis_eos_library(cfg.models)==local_build
            rm(joinpath(dir,"inputs");recursive=true)
            run_build=joinpath(dir,"run","inputs","wittmann","libwitt_ffno.$(F.Libdl.dlext)"); mkpath(dirname(run_build)); touch(run_build)
            withenv("FFNOML_RUN_DIR"=>joinpath(dir,"run")) do
                @test synthesis_eos_build(cfg.models)==run_build && synthesis_eos_library(cfg.models)==run_build
            end
            withenv("FFNO_WITTMANN_LIBRARY"=>joinpath(dir,"elsewhere.so")) do
                @test synthesis_eos_build(cfg.models)==joinpath(dir,"elsewhere.so")
            end
            rm(joinpath(dir,"run");recursive=true)
        end
        eos=config(halpha;extra="[synthesis_eos]\nlibrary = \"lib/libwitt.so\"\npartition_functions = \"/abs/pf.input\"\n").models
        @test synthesis_eos_library(eos)==joinpath(dir,"lib","libwitt.so") && synthesis_partition_functions(eos)=="/abs/pf.input"
        @test_throws ArgumentError config(halpha;extra="[synthesis_eos]\ncolour = 1\n")
        @test_throws ArgumentError config(halpha;models="[ffno.H]\ncheckpoint = \"h.pt\"\n")             # no atom
        @test_throws ArgumentError config(halpha;models="[ffno.H]\natom = \"$H\"\nlevels = 6\n")         # unknown key
        @test_throws ArgumentError config(halpha;models="[ffno.H]\natom = \"$H\"\n[ffno.h]\natom = \"$H\"\n")
        @test isempty(config(halpha;models="").models.ffno)
        # model_config cannot rebuild a network for another species (a Ca II checkpoint with H's level data)
        for key in ("atoms = [\"H\"]","species = []","in_channels = 7","out_channels = 6","device = \"cpu\"")
            @test_throws ArgumentError config(ca8542;models="[ffno.CA]\ncheckpoint = \"ca.pt\"\natom = \"$CA\"\nmodel_config = {$key}\n")
        end

        # only the species an FFNO line needs, with the atom's levels
        @test ffno_species(cfg)==Dict(:H=>6,:CA=>6)
        @test ffno_species(config(halpha))==Dict(:H=>6)
        @test ffno_species(config(ca8542))==Dict(:CA=>6)
        write(joinpath(dir,"lines.list"),"fixture\n")
        @test isempty(ffno_species(config(fe6302)))                                    # no FFNO line: no species, no networks needed
        @test isempty(ffno_species(config(fe6302;models="")))
        @test_throws ArgumentError ffno_species(config(halpha;models=""))              # an FFNO line without any network
        @test_throws ArgumentError ffno_species(config(halpha;models="[ffno.H]\natom = \"missing.yaml\"\n"))
        # an atom of another element under a species' name (its lines would go to the wrong network)
        @test_throws ArgumentError ffno_species(config(ca8542;models="[ffno.H]\natom = \"$CA\"\n"))
        # the window of a species without a network: no line of the configured atoms there
        @test_throws ArgumentError ffno_species(config(ca8542;models="[ffno.H]\ncheckpoint = \"h.pt\"\natom = \"$H\"\n"))

        # the default factory: levels and service models of those species only
        factory=load_model_factory()
        @test factory isa InversionModelFactory && factory.population_levels(config(ca8542))==Dict(:CA=>6)
        specs=F._ffno_specs(config(ca8542),ffno_species(config(ca8542)))
        @test [s.name for s in specs]==[:CA]
        @test specs[1].checkpoint_path==joinpath(dir,"ca.pt") && length(specs[1].metadata.level_names)==6
        @test specs[1].factory_kwargs==Dict("atoms"=>["CA"],"width"=>48) && specs[1].metadata.checkpoint_hash=="abc"
        @test_throws ArgumentError F._ffno_specs(config(halpha;models="[ffno.H]\ncheckpoint = \"none.pt\"\natom = \"$H\"\n"),Dict(:H=>6))
        @test_throws ArgumentError F._ffno_specs(config(halpha;models="[ffno.H]\natom = \"$H\"\n"),Dict(:H=>6))
        @test_throws ArgumentError F._ffno_specs(config(halpha;models="[ffno.CA]\natom = \"$CA\"\n"),Dict(:H=>6))
        # a given species needs no checkpoint
        given=config(ca8542;models="[ffno.CA]\natom = \"$CA\"\n",extra="[population.given]\n[population.given.files]\nCA = \"out_pop\"\n")
        @test only(F._ffno_specs(given,ffno_species(given))).name===:CA
        # a factory file still replaces the configuration's model
        write(joinpath(dir,"factory.jl"),"using FFNOInversion\nFFNO_INVERSION_FACTORY=InversionModelFactory(Dict(:H=>6),(args...)->nothing)\n")
        @test load_model_factory(joinpath(dir,"factory.jl")).population_levels==Dict(:H=>6)
        write(joinpath(dir,"wrong.jl"),"FFNO_INVERSION_FACTORY=1\n")
        @test_throws ArgumentError load_model_factory(joinpath(dir,"wrong.jl"))
        # the FFNO service (GPUs): only when an FFNO line needs a species that is not given
        @test ffno_service_required(cfg) && ffno_service_required(config(ca8542))
        @test !ffno_service_required(config(fe6302)) && !ffno_service_required(config(fe6302;models=""))
        @test !ffno_service_required(given)
        @test ffno_service_required(config(halpha*ca8542;extra="[population.given]\n[population.given.files]\nCA = \"out_pop\"\n"))
        # a factory file needs it unless it says otherwise
        Base.invokelatest(isdefined,Main,:FFNO_SERVICE_REQUIRED) || @test factory_service_required()
        write(joinpath(dir,"cpu_factory.jl"),"FFNO_SERVICE_REQUIRED=false\n"); include(joinpath(dir,"cpu_factory.jl"))
        @test !factory_service_required()
        write(joinpath(dir,"cpu_factory.jl"),"FFNO_SERVICE_REQUIRED=true\n"); include(joinpath(dir,"cpu_factory.jl"))
        @test factory_service_required()

        # no species to predict: no service, and an empty population set passes as the production backend
        context=serial_context()
        model=launch_fsdp_population_models(FSDPModelSpec[],context)
        @test model isa F.CompositeDistributedPopulationModel && isempty(model.models) && F._is_fsdp_population_backend(model)
        nz,nx,ny=4,3,2; field(v)=fill(v,nz,nx,ny)
        atmosphere=F.Atmosphere3D(Grid3D(VerticalAxis(:z_m,[3e5,2e5,1e5,0.0]),[0.0,1e5,2e5],[0.0,1e5]),field(6000.0),field(0.0),
            field(0.0),field(0.0),field(0.0);ne=field(1e18),rho=field(1e-6),z=repeat(reshape([3e5,2e5,1e5,0.0],:,1,1),1,nx,ny))
        distributed=distribute_atmosphere(Float64,atmosphere,context)
        out=Dict{Symbol,Array{Float64,4}}()
        @test predict_distributed_populations!(out,model,distributed,context)===out
        # its derivatives too, without an exchange given
        @test (F.predict_distributed_populations_jvp!(out,model,distributed,nothing,context); true)
        bar=F.AtmosphereCotangent(distributed.local_atmosphere)
        @test (F.predict_distributed_populations_vjp!(bar,model,distributed,Dict{Symbol,Array{Float64,4}}(),context); true)
        @test close_distributed_population_model!(model,context)===nothing
        # spherical views take the configured mesh when no species is predicted
        table=get(ENV,"HSEMHS_EOS_TABLE","")
        if isfile(table)
            m=F._spherical_mesh(config(fe6302;models="",table,extra="[population.mesh]\nrefinement = \"fixed\"\n"),model)
            @test m!==nothing && length(m.mesh)>100 && m.adaptive===nothing
        end

        # provenance: the source of each species' populations
        given_model=F.CompositeDistributedPopulationModel(Dict(:CA=>F.RootDistributedPopulationModel(
            F.GivenPopulationModel(:CA,zeros(Float32,1,1,1,6),"/runs/CA/out_pop"),6)))
        provenance=F._population_service_provenance!(Dict{String,Any}(),given_model)
        @test provenance["population_checkpoints"]==Dict("CA"=>"given: /runs/CA/out_pop")
    end
end
