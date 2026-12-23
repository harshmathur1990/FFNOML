using TOML

@testset "configuration and checkpoints" begin
    path = joinpath(@__DIR__,"configs","example_intensity_nonprd.toml")
    cfg = FFNOInversion.load_expanded_config(path)
    @test cfg.stokes.components == (:I,)
    summary = dry_run_summary(cfg)
    @test occursin("equilibrium=HSEMHS:column-hse-ltau",summary)
    @test occursin("full_grid_psf=true",summary)
    @test occursin("zero_weight_exclusion=true",summary)
    @test cfg.atmosphere.vertical_dataset == "logtau_500"
    @test cfg.atmosphere.vertical_coordinate === :log10tau500
    @test cfg.atmosphere.storage_order == :julia
    @test cfg.atmosphere.temperature_dataset == "temperature"
    @test cfg.equilibrium.mode === :column_hse_ltau && cfg.equilibrium.column.align == "ptot"
    @test cfg.observed.file == "inputs/observations.h5"
    @test cfg.observed.intensity_dataset == "intensity"
    @test cfg.weights.wavelength_dataset == "wavelength_weights"
    @test cfg.outputs.synthesis_file == "outputs/synthesis.h5"
    @test cfg.outputs.atmosphere_file == "outputs/inverted_atmosphere.h5"
    @test cfg.synthesis.dx_m == 48000.0
    @test length(cfg.regions) == 2
    @test cfg.regions[1].count == 88
    @test cfg.regions[1].psf_type == :fpi
    @test cfg.regions[1].psf_file == "8542.nc"
    @test length(cfg.regions[1].sources) == 2
    @test cfg.regions[1].sources[1].mode == :ffno
    @test cfg.regions[1].sources[2].mode == :kurucz_lte
    @test length(cfg.synthesis.wavelength_m) == 134
    @test cfg.synthesis.wavelength_m[1] ≈ 8540.23102e-10
    @test cfg.synthesis.wavelength_m[89] ≈ 6301.24942e-10
    @test occursin("spectral_regions=2",summary)
    @test cfg.weights.spatial_dataset == "spatial_weights"
    @test cfg.regularization.vertical.types == (4,1,3,0,0,0,1)
    @test cfg.regularization.vertical.regularize == 0.1
    @test cfg.regularization.vertical.weights[4] == 0.1
    mktempdir() do dir                                  # no types, regularize, weights: the full defaults
        p = joinpath(dir,"noregularize.toml")
        write(p,replace(read(path,String),"regularize = 0.1\n"=>"","types = [4, 1, 3, 0, 0, 0, 1]\n"=>"",
            "weights = [1.0, 1.0, 1.0, 0.1, 0.1, 0.1, 1.0]\n"=>""))
        v = FFNOInversion.load_expanded_config(p).regularization.vertical
        @test v.regularize == 0.1 && v.types == (4,1,3,0,0,0,1) && v.weights == (1.0,1.0,1.0,0.1,0.1,0.1,1.0)
    end
    @test cfg.parallel.decomposition == :x_slabs
    @test cfg.parallel.gpu_launcher_rank == 0
    @test cfg.parallel.gpu_connect_timeout_seconds == 30.0
    @test cfg.parallel.gpu_status_timeout_seconds == 0.0
    @test cfg.parallel.gpu_diagnostic_interval_seconds == 30.0
    withenv("FFNO_THREADS_PER_RANK"=>"7") do
        @test FFNOInversion.load_expanded_config(path).parallel.threads_per_rank == 7
    end
    withenv("FFNO_THREADS_PER_RANK"=>"not-an-integer") do
        @test_throws ArgumentError FFNOInversion.load_expanded_config(path)
    end
    withenv("FFNO_THREADS_PER_RANK"=>"0") do
        @test_throws ArgumentError FFNOInversion.load_expanded_config(path)
    end
    @test getfield.(cfg.controls,:variable) == [:temperature,:vlos]       # velocity nodes in the observer frame
    @test cfg.controls[1].control_nx == 8
    @test cfg.controls[2].lower == -30000.0
    @test cfg.solver isa LBFGSSolverOptions
    @test cfg.solver.max_iterations == 50
    @test cfg.solver.history_length == 10
    @test cfg.solver.checkpoint_path == "outputs/inversion.checkpoint"
    @test occursin("solver=bounded_lbfgs",summary)
    @test occursin("atmosphere_storage_order=julia",summary)
    @test FFNOInversion._solver(Dict{String,Any}("method"=>"prototype_pattern_search")) isa PrototypeSolverOptions
    @test occursin("controls=temperature,vlos",summary)
    mktempdir() do directory
        document=TOML.parsefile(path)
        document["atmosphere"]["storage_order"]="invalid"
        invalid_path=joinpath(directory,"invalid-storage-order.toml")
        open(invalid_path,"w") do io
            TOML.print(io,document)
        end
        @test_throws ArgumentError FFNOInversion.load_expanded_config(invalid_path)
    end
    control_atmosphere=test_atmosphere()
    control_layout=build_control_layout(control_atmosphere,[ControlMapConfig(:temperature,[-5.0,-1.0],2,2,3000.0,8000.0,1000.0)])
    @test parameter_nodefield(control_layout,initial_parameters(control_layout),:temperature).values==fill(5000.0,2,2,2)
    mktemp() do path, io
        write(io,"[grid]\nnz=4\nnx=2\nny=2\n[observation]\nnlambda=3\nstokes=[\"I\",\"Q\"]\n[physics]\nredistribution=\"non_prd\"\n")
        close(io)
        @test_throws ArgumentError FFNOInversion.load_expanded_config(path)
    end
    mktempdir() do dir
        checkpoint = joinpath(dir,"restart.bin")
        state = (iteration=3,parameters=[1.0,2.0],objective=0.25)
        checkpoint!(checkpoint,state)
        restored = restore_checkpoint(checkpoint;expected=CapabilityManifest())
        @test restored.state == state
        @test_throws ArgumentError restore_checkpoint(checkpoint;expected=CapabilityManifest(prd=true))
    end
end
