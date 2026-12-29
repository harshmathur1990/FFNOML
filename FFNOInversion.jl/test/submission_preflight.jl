using HDF5
include(joinpath(@__DIR__,"..","scripts","preflight_inversion.jl"))

@testset "Slurm submission preflight" begin
    mktempdir() do run_dir
        config_path=joinpath(run_dir,"forward.toml")
        factory_path=joinpath(run_dir,"model_factory.jl")
        atmosphere_path=joinpath(run_dir,"atmosphere.h5")
        line_list_path=joinpath(run_dir,"lines.list")
        batch_path=joinpath(@__DIR__,"..","scripts","run_slurm_inversion.sbatch")
        write(config_path,"""
        mode = "forward"
        [inputs]
        initial_atmosphere_file = "atmosphere.h5"
        [outputs]
        synthesis_file = "outputs/synthesis.h5"
        atmosphere_file = "outputs/atmosphere.h5"
        [equilibrium]
        backend = "HSEMHS"
        model = "column_hse"
        eos_table_file = "eos_table.h5"
        [atmosphere]
        storage_order = "python"
        [atmosphere.datasets]
        logtau500 = "logtau_500"
        temperature = "temperature"
        vx = "vx"
        vy = "vy"
        vz = "vz"
        [grid]
        dx_m = 1.0
        dy_m = 1.0
        [[lines]]
        name = "ca8542"
        start_angstrom = 8541.9
        step_angstrom = 0.1
        count = 3
        normalization = 1.0
        [[lines.sources]]
        mode = "ffno"
        [[lines.sources]]
        mode = "kurucz_lte"
        linelist_file = "lines.list"
        [physics]
        redistribution = "non_prd"
        """)
        write(factory_path,"""
        using FFNOInversion
        FFNO_INVERSION_ASSETS = Dict("fixture line list"=>joinpath(ENV["FFNOML_RUN_DIR"],"lines.list"))
        FFNO_INVERSION_GENERATED_ASSETS = Dict(
            "generated fixture"=>joinpath(ENV["FFNOML_RUN_DIR"],"generated","missing.so"))
        ATOM_FILES = Dict(:CA=>joinpath(ENV["FFNOML_RUN_DIR"],"ca.yaml"))
        FFNO_INVERSION_FACTORY = InversionModelFactory(Dict(:CA=>6), (args...)->nothing)
        (;factory=FFNO_INVERSION_FACTORY,assets=FFNO_INVERSION_ASSETS,
          generated_assets=FFNO_INVERSION_GENERATED_ASSETS)
        """)
        write(joinpath(run_dir,"ca.yaml"),"""
        element: {symbol: Ca}
        atomic_levels:
          lev1: {energy: {value: 0.0, unit: cm^-1}, g: 2, stage: 2, label: a}
          lev2: {energy: {value: 13650.248, unit: cm^-1}, g: 4, stage: 2, label: b}
          lev3: {energy: {value: 13710.9, unit: cm^-1}, g: 6, stage: 2, label: c}
          lev4: {energy: {value: 25191.535, unit: cm^-1}, g: 2, stage: 2, label: d}
          lev5: {energy: {value: 25414.465, unit: cm^-1}, g: 4, stage: 2, label: e}
          ion: {energy: {value: 95751.87, unit: cm^-1}, g: 1, stage: 3, label: f}
        radiative_bound_bound:
          - {transition: [lev5, lev1], f_value: 0.6}
          - {transition: [lev5, lev3], f_value: 0.06}
        """)
        write(line_list_path,"test line list\n")
        write(joinpath(run_dir,"eos_table.h5"),"placeholder HSEMHS table (preflight checks existence only)\n")

        @test_throws ArgumentError run_submission_preflight(
            config_path,factory_path,run_dir,batch_path;io=devnull)

        values=reshape(collect(1.0:24.0),2,3,4)
        python_stored_values=permutedims(values,(3,2,1))
        h5open(atmosphere_path,"w") do file
            file["logtau_500"]=[-1.0,0.0]
            for name in ("temperature","vx","vy","vz")
                file[name]=python_stored_values
            end
        end
        # 8 nodes × 4 GPUs is a 32-wide FSDP world: too wide for 4 × 3 columns
        ENV["FFNO_SBATCH_ARGUMENTS"]="--nodes=8 --ntasks=16 --ntasks-per-node=2 --gpus-per-node=4"
        @test_throws ArgumentError run_submission_preflight(config_path,factory_path,run_dir,batch_path;io=devnull)
        # sbatch options given to the submit helper replace the batch script's layout
        ENV["FFNO_SBATCH_ARGUMENTS"]="--time=00:10:00 --nodes=1 --ntasks=2 --ntasks-per-node=2 --gpus-per-node=h200:2 --cpus-per-task=4"
        output=IOBuffer()
        config=run_submission_preflight(config_path,factory_path,run_dir,batch_path;io=output)
        report=String(take!(output))
        @test config.mode===:forward
        @test config.atmosphere.storage_order===:python
        @test occursin("Atmosphere storage order: PYTHON",report)
        @test occursin("shape=(2, 3, 4) (z,y,x)",report)
        @test occursin("Mode:           FORWARD",report)
        @test occursin("FFNO CA levels 3-5 8542.09 Å",report)
        @test occursin("Kurucz LTE",report)
        @test occursin("fixture line list",report)
        @test occursin("Generated inside allocated job:",report)
        @test occursin("generated fixture",report)
        @test occursin("nodes=1 ranks=2 ranks/node=2 CPUs/rank=4 GPUs/node=2 FSDP world=2 walltime=00:10:00",report)
        @test occursin("Sanity check OK",report)
        @test isdir(joinpath(run_dir,"outputs"))
        # the configuration as the run will use it, and the file itself
        @test occursin("  Code:           FFNOInversion ",report)
        @test occursin("EOS:            LTE (Wittmann)",report)
        @test occursin("EOS table:      "*joinpath(run_dir,"eos_table.h5")*" (0.0 MiB, modified ",report)
        @test occursin("mode=column_hse_ltau",report)
        @test occursin("  Population mesh:\n    adaptive: ",report)
        @test occursin("  Physics:        redistribution=non_prd stokes=I",report)
        @test occursin("  Views:          normal",report)
        @test occursin("  Configuration file (verbatim):\n    | mode = \"forward\"\n",report)
        @test occursin("    | eos_table_file = \"eos_table.h5\"\n",report)
        @test findfirst("Configuration file (verbatim)",report)[1]<findfirst("Sanity check OK",report)[1]
        # without a factory file: the networks of the [ffno] tables, only for the species a line needs
        base_config=read(config_path,String)
        write(joinpath(run_dir,"h.yaml"),"""
        element: {symbol: H}
        atomic_levels:
          lev1: {energy: {value: 0.0, unit: cm^-1}, g: 2, stage: 1, label: a}
          lev2: {energy: {value: 82259.158, unit: cm^-1}, g: 8, stage: 1, label: b}
          ion: {energy: {value: 109678.77, unit: cm^-1}, g: 1, stage: 2, label: c}
        radiative_bound_bound:
          - {transition: [lev2, lev1], f_value: 0.4162}
        """)
        write(joinpath(run_dir,"ca.pt"),"checkpoint fixture\n"); write(joinpath(run_dir,"pf.input"),"partition functions fixture\n")
        networks(extra="")=write(config_path,base_config*"""
        [ffno.CA]
        checkpoint = "ca.pt"
        atom = "ca.yaml"
        [ffno.H]
        checkpoint = "missing_h.pt"
        atom = "h.yaml"
        [synthesis_eos]
        partition_functions = "pf.input"
        """*extra)
        networks()
        output=IOBuffer()
        run_submission_preflight(config_path,"",run_dir,batch_path;io=output)
        configured=String(take!(output))
        @test occursin("Model factory:  none: the networks of the configuration's [ffno] tables",configured)
        @test occursin("FFNO species:   CA (predicted: CA)",configured)
        @test occursin("CA checkpoint: "*joinpath(run_dir,"ca.pt"),configured)
        @test !occursin("H checkpoint",configured)              # no H line: the H network is not needed (nor its file)
        @test occursin("partition functions: "*joinpath(run_dir,"pf.input"),configured)
        @test occursin("EOS library: ",configured)
        @test occursin("FFNO CA levels 3-5 8542.09 Å",configured)
        @test occursin("Sanity check OK",configured)
        # a configured library that does not exist is an error; only the job's own build is made in the job
        networks("library = \"custom/missing.so\"\n")
        @test_throws ArgumentError run_submission_preflight(config_path,"",run_dir,batch_path;io=devnull)
        networks()
        # a line whose species has no network
        write(config_path,base_config*"[ffno.H]\ncheckpoint = \"missing_h.pt\"\natom = \"h.yaml\"\n")
        @test_throws ArgumentError run_submission_preflight(config_path,"",run_dir,batch_path;io=devnull)
        write(config_path,base_config)
        @test_throws ArgumentError run_submission_preflight(config_path,"",run_dir,batch_path;io=devnull)
        # given populations: a given species needs no checkpoint; a species no line needs cannot be given
        rm(joinpath(run_dir,"ca.pt"))
        networks("[population.given]\ntau500 = \"tau500\"\n[population.given.files]\nCA = \"out_pop\"\n")
        @test_throws ArgumentError run_submission_preflight(config_path,"",run_dir,batch_path;io=devnull)   # no out_pop yet
        write(joinpath(run_dir,"out_pop"),"populations fixture\n")
        @test_throws ArgumentError run_submission_preflight(config_path,"",run_dir,batch_path;io=devnull)   # no tau500 yet
        write(joinpath(run_dir,"tau500"),"tau500 fixture\n")
        # no service: the FSDP world may be wider than the grid (8 nodes × 4 GPUs on 4 × 3 columns)
        layout=ENV["FFNO_SBATCH_ARGUMENTS"]
        ENV["FFNO_SBATCH_ARGUMENTS"]="--nodes=8 --ntasks=16 --ntasks-per-node=2 --gpus-per-node=4"
        output=IOBuffer()
        run_submission_preflight(config_path,"",run_dir,batch_path;io=output)
        configured=String(take!(output))
        ENV["FFNO_SBATCH_ARGUMENTS"]=layout
        @test occursin("FFNO species:   CA (predicted: none, no service; given: CA)",configured)
        @test occursin("FFNO service:   none (no species is predicted)",configured)
        @test !occursin("CA checkpoint",configured)
        networks("[population.given]\ntau500 = \"tau500\"\n[population.given.files]\nCA = \"out_pop\"\nH = \"out_pop\"\n")
        @test_throws ArgumentError run_submission_preflight(config_path,"",run_dir,batch_path;io=devnull)
        write(config_path,base_config)
        @test _eos_description("nlte")=="NLTE (HSEMHS eos.model = nlte: hydrogen ionization of Bifrost hion runs)"
        @test _short(collect(1.0:20.0))=="[1.0, 2.0, 3.0, … 19.0, 20.0] (20)"
        @test _short(nothing)=="none"
        # the GPU service the job will start: its script found through the run project's scripts link
        service=realpath(joinpath(@__DIR__,"..","..","ffno","service","fsdp_service.py"))
        @test occursin("  FFNO service:   "*service*"\n",report)
        mktempdir() do repository   # a launcher whose ../.. is logical lands in the run project, as in job 3399338
            package=joinpath(repository,"FFNOInversion.jl")
            mkpath(joinpath(package,"scripts"))
            write(joinpath(package,"scripts","ffno_fsdp_service.sh"),"""
            repository=\$(cd -- "\$(dirname -- "\${BASH_SOURCE[0]}")/../.." && pwd)
            [[ -f "\${repository}/ffno/service/fsdp_service.py" ]] || exit 2
            echo "\${repository}/ffno/service/fsdp_service.py"
            """)
            mkpath(joinpath(repository,"ffno","service"))
            touch(joinpath(repository,"ffno","service","fsdp_service.py"))
            @test_throws ArgumentError _service_script(package)
            write(joinpath(package,"scripts","ffno_fsdp_service.sh"),replace(
                read(joinpath(package,"scripts","ffno_fsdp_service.sh"),String),"cd --"=>"cd -P --"))
            @test _service_script(package)==joinpath(realpath(repository),"ffno","service","fsdp_service.py")
        end

        observation_path=joinpath(run_dir,"observations.h5")
        h5open(observation_path,"w") do file
            file["intensity"]=ones(4,3,3,1)                      # (Stokes, wavelength, y, x) in the file
            file["wavelength_m"]=[8541.9,8542.0,8542.1].*1e-10
        end
        inversion=replace(read(config_path,String),
            "mode = \"forward\""=>"mode = \"inversion\"",
            "[inputs]"=>"geometry = \"cartesian\"\n[inputs]")
        inversion *= """
        [[observations]]
        name = "synthetic"
        file = "observations.h5"
        line = "ca8542"
        view = {mu = 1.0, pixel_m = 1.0}
        continuum = 1.0
        noise = 0.01
        spectral_response = "none"
        psf = "none"
        [inversion]
        [[inversion.controls]]
        variable = "temperature"
        log_tau_nodes = [-1.0, 0.0]
        lower = 3000.0
        upper = 10000.0
        scale = 1000.0
        [solver]
        max_iterations = 1
        """
        write(config_path,inversion)
        inversion_output=IOBuffer()
        inversion_config=run_submission_preflight(
            config_path,factory_path,run_dir,batch_path;io=inversion_output)
        @test inversion_config.mode===:inversion
        inversion_report=String(take!(inversion_output))
        @test occursin("Mode:           INVERSION",inversion_report)
        @test occursin("  Controls:       node model value (node values are the model, as STiC), hermite in depth\n"*
            "    temperature: nodes [-1.0, 0.0] (log10tau500)",inversion_report)
        @test occursin("  Solver:         ",inversion_report)
        @test occursin("  Observations:   "*observation_path,inversion_report) && occursin("  Observation synthetic: ",inversion_report)
        @test occursin("  Population mesh:\n    fixed: ",inversion_report)     # an inversion's mesh stays fixed
        delete!(ENV,"FFNO_SBATCH_ARGUMENTS")
    end
end

@testset "CPU-only runs: the FFNO service decides whether a run needs GPUs" begin
    mktempdir() do run_dir
        batch_path=joinpath(@__DIR__,"..","scripts","run_slurm_inversion.sbatch")
        h5open(joinpath(run_dir,"atmosphere.h5"),"w") do file
            file["logtau_500"]=[-1.0,0.0]
            for name in ("temperature","vx","vy","vz")
                file[name]=permutedims(reshape(collect(1.0:24.0),2,3,4),(3,2,1))      # (z, y, x) = (2, 3, 4)
            end
        end
        write(joinpath(run_dir,"ca.yaml"),"""
        element: {symbol: Ca}
        atomic_levels:
          lev1: {energy: {value: 0.0, unit: cm^-1}, g: 2, stage: 2, label: a}
          lev2: {energy: {value: 13650.248, unit: cm^-1}, g: 4, stage: 2, label: b}
          lev3: {energy: {value: 13710.9, unit: cm^-1}, g: 6, stage: 2, label: c}
          lev4: {energy: {value: 25191.535, unit: cm^-1}, g: 2, stage: 2, label: d}
          lev5: {energy: {value: 25414.465, unit: cm^-1}, g: 4, stage: 2, label: e}
          ion: {energy: {value: 95751.87, unit: cm^-1}, g: 1, stage: 3, label: f}
        radiative_bound_bound:
          - {transition: [lev5, lev1], f_value: 0.6}
          - {transition: [lev5, lev3], f_value: 0.06}
        """)
        write(joinpath(run_dir,"h.yaml"),"""
        element: {symbol: H}
        atomic_levels:
          lev1: {energy: {value: 0.0, unit: cm^-1}, g: 2, stage: 1, label: a}
          lev2: {energy: {value: 82259.158, unit: cm^-1}, g: 8, stage: 1, label: b}
          ion: {energy: {value: 109678.77, unit: cm^-1}, g: 1, stage: 2, label: c}
        radiative_bound_bound:
          - {transition: [lev2, lev1], f_value: 0.4162}
        """)
        for name in ("lines.list","eos_table.h5","ca.pt","pf.input","H_out_pop","CA_out_pop","tau500")
            write(joinpath(run_dir,name),"fixture\n")
        end
        window(name,start,step,count,source)="[[lines]]\nname = \"$name\"\nstart_angstrom = $start\nstep_angstrom = $step\ncount = $count\n"*
            "normalization = 1.0\n[[lines.sources]]\n"*source
        ffno="mode = \"ffno\"\n"
        kurucz=window("fe6302",6301.4,0.1,3,"mode = \"kurucz_lte\"\nlinelist_file = \"lines.list\"\n")
        ca8542=window("ca8542",8541.9,0.1,3,ffno); lya=window("lya",1214.5,0.25,9,ffno)
        networks="[ffno.CA]\ncheckpoint = \"ca.pt\"\natom = \"ca.yaml\"\n[ffno.H]\ncheckpoint = \"h.pt\"\natom = \"h.yaml\"\n"*
            "[synthesis_eos]\npartition_functions = \"pf.input\"\n"
        given(species...)="[population.given]\ntau500 = \"tau500\"\n[population.given.files]\n"*join("$s = \"$(s)_out_pop\"\n" for s in species)
        config_path=joinpath(run_dir,"run.toml")
        function preflight(body,arguments;parallel=false)
            write(config_path,"""
            mode = "forward"
            [inputs]
            initial_atmosphere_file = "atmosphere.h5"
            [outputs]
            synthesis_file = "outputs/synthesis.h5"
            atmosphere_file = "outputs/atmosphere.h5"
            [equilibrium]
            backend = "HSEMHS"
            model = "column_hse"
            eos_table_file = "eos_table.h5"
            [atmosphere]
            storage_order = "python"
            [atmosphere.datasets]
            logtau500 = "logtau_500"
            temperature = "temperature"
            vx = "vx"
            vy = "vy"
            vz = "vz"
            [grid]
            dx_m = 1.0
            dy_m = 1.0
            [physics]
            redistribution = "non_prd"
            """*(parallel ? "[parallel]\nenabled = true\ndecomposition = \"x_slabs\"\n" : "")*body)
            output=IOBuffer()
            withenv("FFNO_SBATCH_ARGUMENTS"=>arguments) do
                run_submission_preflight(config_path,"",run_dir,batch_path;io=output)
            end
            String(take!(output))
        end
        none="--time=00:10:00"; gpus="--time=00:10:00 --gpus-per-node=1"
        cpu_only(report)=occursin("FFNO service required: no (CPUs only)",report) && occursin("FFNO service:   none",report) &&
            occursin("GPUs/node=0",report) && !occursin("FSDP world",report)
        # Kurucz lines only: no networks, no service, any GPU allocation
        @test cpu_only(preflight(kurucz,none))
        @test occursin("FFNO service required: no",preflight(kurucz,gpus))
        # every species an FFNO line needs is given: no service
        @test cpu_only(preflight(lya*ca8542*networks*given("H","CA"),none))
        # one species predicted (CA) beside a given one (H): the service, on GPUs
        @test_throws ArgumentError preflight(lya*ca8542*networks*given("H"),none)
        report=preflight(lya*ca8542*networks*given("H"),gpus)
        @test occursin("FFNO service required: yes (GPUs)",report) && occursin("FSDP world=1",report)
        # Ca II predicted alone
        @test_throws ArgumentError preflight(ca8542*networks,none)
        @test occursin("FFNO service required: yes (GPUs)",preflight(ca8542*networks,gpus))
        # a CPU-only run still checks its MPI layout: 16 ranks on 4 columns
        @test_throws ArgumentError preflight(kurucz,"--time=00:10:00 --ntasks=16 --ntasks-per-node=16";parallel=true)
        @test cpu_only(preflight(kurucz,"--time=00:10:00 --ntasks=2 --ntasks-per-node=2";parallel=true))
        # and its input files
        mv(joinpath(run_dir,"lines.list"),joinpath(run_dir,"moved.list"))
        @test_throws ArgumentError preflight(kurucz,none)
    end
end

@testset "Slurm job layouts from the submit options" begin
    batch=joinpath(@__DIR__,"..","scripts","run_slurm_inversion.sbatch")
    default=_batch_resources(batch;arguments=String[])
    @test (default["nodes"],default["ntasks"],default["ntasks-per-node"],default["gpus"])==("1","2","2","0")   # GPUs: no default
    # 32 nodes with one GPU each, one Julia rank of 64 threads per node
    spread=_batch_resources(batch;arguments=["--time=06:00:00","--nodes=32","--ntasks=32","--ntasks-per-node=1",
        "--gpus-per-node=1","--cpus-per-task=64"])
    @test (spread["nodes"],spread["ntasks"],spread["gpus"],spread["cpus-per-task"],spread["time"])==("32","32","1","64","06:00:00")
    # options that leave the batch script's ntasks=2 against 32 nodes × 1 rank are refused
    @test_throws ArgumentError _batch_resources(batch;arguments=["--nodes=32","--ntasks-per-node=1"])
    @test _batch_resources(batch;arguments=["--gpus-per-node=0"])["gpus"]=="0"
    @test_throws ArgumentError _batch_resources(batch;arguments=["--gpus-per-node=-1"])
    @test_throws ArgumentError _batch_resources(batch;arguments=["--gpus-per-node=many"])
    parallel(enabled)=(parallel=ParallelOptions(enabled=enabled,decomposition=:x_slabs),)
    @test _check_layout(spread,parallel(true),(452,252,252))===nothing
    @test_throws ArgumentError _check_layout(default,parallel(true),(452,252,252))   # the FFNO service without GPUs
    @test _check_layout(default,parallel(true),(452,252,252);service=false)===nothing
    @test_throws ArgumentError _check_layout(spread,parallel(true),(452,252,40))     # 32 ranks on 40 x columns
    @test_throws ArgumentError _check_layout(spread,parallel(false),(452,40,252))    # 32 GPUs, 40 y columns: 21 rfft bins
    wide=_batch_resources(batch;arguments=["--nodes=8","--ntasks=16","--ntasks-per-node=2","--cpus-per-task=160"])
    @test _check_layout(wide,parallel(true),(452,252,252);service=false)===nothing   # no node size given: not checked
    withenv("FFNO_CPUS_PER_NODE"=>"288") do
        @test_throws ArgumentError _check_layout(wide,parallel(true),(452,252,252);service=false)   # 320 CPUs on a 288-CPU node
        @test _check_layout(default,parallel(true),(452,252,252);service=false)===nothing
    end
end

@testset "Slurm submission keeps the preflight report in the run directory" begin
    Sys.which("bash")!==nothing && mktempdir() do root
        # the real submit helper beside a stand-in preflight runner, with a fake sbatch on PATH
        scripts=joinpath(root,"pkg","scripts"); mkpath(scripts)
        source=joinpath(@__DIR__,"..","scripts")
        for name in ("submit_slurm.sh","run_slurm_inversion.sbatch","preflight_inversion.jl",
                "initialize_environment.sh","build_wittmann_backend.jl","prepare_environment.jl")
            cp(joinpath(source,name),joinpath(scripts,name))
        end
        write(joinpath(scripts,"run_login_preflight.sh"),"#!/bin/bash\necho \"stand-in report for \$1\"\n"*
            "echo \"  FFNO service required: no (CPUs only)\"\necho \"Sanity check OK\"\n")
        chmod(joinpath(scripts,"run_login_preflight.sh"),0o755); chmod(joinpath(scripts,"initialize_environment.sh"),0o755)
        bin=joinpath(root,"bin"); mkpath(bin)
        write(joinpath(bin,"sbatch"),"#!/bin/bash\necho \"\$*\" > \"\$(dirname \"\$0\")/sbatch_arguments\"\necho \"Submitted batch job 4242\"\n")
        chmod(joinpath(bin,"sbatch"),0o755)
        run_dir=joinpath(root,"run"); mkpath(run_dir)
        write(joinpath(run_dir,"inversion.toml"),"# fixture\n")     # no model factory file: the configuration's networks
        # the site file's default sbatch options come before the ones given on the command line
        write(joinpath(run_dir,"site.sh"),"FFNO_SBATCH_ARGS=\"--account=test-project --partition=gpu\"\n")
        output=withenv("PATH"=>bin*":"*ENV["PATH"],"FFNOML_RUN_DIR"=>run_dir,"FFNO_SITE_ENV"=>"site.sh") do
            read(`bash $(joinpath(scripts,"submit_slurm.sh")) --time=00:10:00`,String)
        end
        @test occursin("Submitted batch job 4242",output)
        logs=readdir(joinpath(run_dir,"preflight"))
        @test "preflight-4242.log" in logs
        @test count(name->occursin(r"^preflight-\d{8}-\d{6}\.log$",name),logs)==1
        saved=read(joinpath(run_dir,"preflight","preflight-4242.log"),String)
        @test occursin("stand-in report for "*joinpath(run_dir,"inversion.toml"),saved)
        @test occursin("Sanity check OK",saved)
        @test occursin("Additional sbatch arguments: --account=test-project --partition=gpu --time=00:10:00",saved)
        @test occursin("Submitted batch job 4242",saved)
        # the job learns from the preflight that it runs on CPUs alone (no factory file: none exported)
        submitted=read(joinpath(bin,"sbatch_arguments"),String)
        @test occursin("FFNO_INVERSION_FACTORY=,FFNO_SERVICE_REQUIRED=0",submitted)

        # a failed preflight stops before sbatch and keeps its report
        write(joinpath(scripts,"run_login_preflight.sh"),"#!/bin/bash\necho \"Sanity check FAILED: fixture\" >&2\nexit 2\n")
        failed=withenv("PATH"=>bin*":"*ENV["PATH"],"FFNOML_RUN_DIR"=>run_dir) do
            sleep(1.1)                    # a new timestamp for the second report
            success(`bash $(joinpath(scripts,"submit_slurm.sh"))`)
        end
        @test !failed
        reports=filter(name->occursin(r"^preflight-\d{8}-\d{6}\.log$",name),readdir(joinpath(run_dir,"preflight")))
        @test length(reports)==2
        newest=read(joinpath(run_dir,"preflight",sort(reports)[end]),String)
        @test occursin("Sanity check FAILED: fixture",newest)
        @test !occursin("Submitted batch job",newest)
        @test !isfile(joinpath(run_dir,"preflight","preflight-.log"))
    end
end
