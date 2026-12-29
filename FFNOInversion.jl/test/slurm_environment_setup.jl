using Test
using TOML
include(joinpath(@__DIR__, "..", "scripts", "prepare_environment.jl"))

@testset "Slurm thread topology has one source of truth" begin
    batch = read(joinpath(@__DIR__, "..", "scripts", "run_slurm_inversion.sbatch"),String)
    topology = Dict{String,Int}()
    for line in eachline(IOBuffer(batch))
        matched = match(r"^#SBATCH --(nodes|ntasks|ntasks-per-node)=(\d+)$",line)
        isnothing(matched) || (topology[matched.captures[1]] = parse(Int,matched.captures[2]))
    end
    @test topology["nodes"] * topology["ntasks-per-node"] == topology["ntasks"]
    @test occursin("FFNO_THREADS_PER_RANK=\"\${SLURM_CPUS_PER_TASK}\"",batch)
    @test occursin("--threads=\"\${SLURM_CPUS_PER_TASK}\"",batch)
end

@testset "Login preflight and job environment are isolated" begin
    scripts=joinpath(@__DIR__,"..","scripts")
    submission=read(joinpath(scripts,"submit_slurm.sh"),String)
    preflight=read(joinpath(scripts,"run_login_preflight.sh"),String)
    runtime=read(joinpath(scripts,"run_slurm_inversion.sbatch"),String)
    initializer=read(joinpath(scripts,"initialize_environment.sh"),String)
    model_factory=read(joinpath(scripts,"..","src","DefaultModelFactory.jl"),String)
    @test occursin("export FFNO_SITE_CONTEXT=login",preflight)
    @test occursin("export JULIA_DEPOT_PATH=\"\${preflight_depot}\"",preflight)
    @test occursin("must be one absolute directory",preflight)
    @test occursin("Pkg.instantiate(; allow_build=false, allow_autoprecomp=false)",preflight)
    @test first(findfirst("Pkg.instantiate",preflight)) <
        first(findfirst("exec \"\${julia_executable}\"",preflight))
    @test occursin("unset FFNO_JULIA FFNO_FSDP_PYTHON FFNO_JULIA_DEPOT FFNO_JULIA_PROJECT",preflight)
    @test !occursin("FFNO_JULIA",submission)
    @test !occursin("FFNO_FSDP_PYTHON",submission)
    @test occursin("\"\${preflight_runner}\"",submission)
    @test !occursin("witt_eos_cpp.cpp",submission)          # the C++ source is WittBifrostEOS's, built through build_wittmann_backend.jl
    @test occursin("FFNO_SUBMITTED_REPO_DIR=\${package_dir}",submission)
    @test occursin("export FFNO_SITE_CONTEXT=job",runtime) && occursin("source \"\${site_environment}\"",runtime)
    @test occursin("\"\${initializer}\"",runtime)
    @test occursin("initializer=\${FFNO_PACKAGE_DIR}/scripts/initialize_environment.sh",runtime)
    @test occursin("export FFNO_PACKAGE_DIR=\${submitted_repository}",runtime)
    @test !occursin("BASH_SOURCE",runtime)
    @test occursin("build_wittmann_backend.jl",initializer)
    @test occursin("Wittmann EOS load check OK",initializer)
    @test occursin("inputs/wittmann/libwitt_ffno.so",initializer)
    @test first(findfirst("\"\${initializer}\"",runtime)) <
        first(findfirst("srun --kill-on-bad-exit",runtime))
    @test first(findfirst("\"\${initializer}\"",runtime)) <
        first(findfirst("mkdir -p \"\${FFNOML_RUN_DIR}/outputs\"",runtime))
    @test !occursin("setup_",submission)
    @test !occursin("runtime_project",submission)
    # the default model prepares the HSEMHS equilibrium (checked against the synthesis EOS) before the GPU service
    @test occursin("equilibrium=prepare_equilibrium(config,distributed,context;synthesis_eos=eos)",model_factory)
    @test !occursin("pressure_top",model_factory) && !occursin("HE3DBoundaryState",model_factory)
    @test first(findfirst("prepare_equilibrium(config",model_factory)) <
        first(findfirst("launch_fsdp_population_models(",model_factory))
    # the examples need no model factory file: their networks are in the configuration, and no script passes one
    examples=joinpath(scripts,"..","..","examples")
    for example in ("forward","forward_local","inversion","inversion_local")
        @test !isfile(joinpath(examples,example,"model_factory.jl"))
        config=TOML.parsefile(joinpath(examples,example,startswith(example,"forward") ? "forward.toml" : "inversion.toml"))
        @test sort!(collect(keys(config["ffno"])))==["CA","H"]
        for script in filter(name->startswith(name,"run_"),readdir(joinpath(examples,example)))
            @test !occursin("model_factory",read(joinpath(examples,example,script),String))
        end
    end
    @test !occursin("model_factory.jl}",submission) && !occursin("model_factory.jl}",runtime)
    # every launch script parses (bash -n), and GPUs are no default of the job
    for script in ("submit_slurm.sh","run_slurm_inversion.sbatch","initialize_environment.sh","run_login_preflight.sh",
            "site_environment.example.sh")
        @test success(`bash -n $(joinpath(scripts,script))`)
    end
    @test !occursin(r"^#SBATCH --gpus"m,runtime)
    @test occursin("ffno_service_required.jl",runtime) && occursin("FFNO_SERVICE_REQUIRED",submission)
end

@testset "Disposable Julia environment" begin
    mktempdir() do root
        package = joinpath(root, "permanent-package")
        muspel = joinpath(root, "permanent-muspel")
        project = joinpath(root, "work", "julia-environment")
        mkpath(muspel)
        write(joinpath(muspel, "Project.toml"), "name = \"Muspel\"\n")
        run(pipeline(`git init -q $muspel`; stdout=devnull, stderr=devnull))
        run(`git -C $muspel add Project.toml`)
        run(`git -C $muspel -c user.name=Test -c user.email=test@example.invalid -c commit.gpgsign=false commit -qm fixture`)
        revision = strip(read(`git -C $muspel rev-parse HEAD`, String))
        for name in ("src", "ext", "scripts")
            mkpath(joinpath(package, name))
        end
        write(joinpath(package, "Project.toml"), """
        name = "Fixture"
        [sources]
        Muspel = {url = "https://example.invalid/Muspel.jl", rev = "$revision"}
        """)
        write(joinpath(package, "Manifest.toml"), """
        manifest_format = "2.0"
        [[deps.Muspel]]
        repo-url = "https://example.invalid/Muspel.jl"
        repo-rev = "$revision"
        git-tree-sha1 = "fixture"
        """)
        original = read(joinpath(package, "Manifest.toml"), String)
        prepare_environment(package, project; muspel_dir=muspel)
        @test TOML.parsefile(joinpath(project, "Project.toml"))["sources"]["Muspel"] == Dict("path"=>realpath(muspel))
        entry = only(TOML.parsefile(joinpath(project, "Manifest.toml"))["deps"]["Muspel"])
        @test entry == Dict("path"=>realpath(muspel))
        @test realpath(joinpath(project, "src")) == realpath(joinpath(package, "src"))
        @test read(joinpath(package, "Manifest.toml"), String) == original
        # Repeated setup and full work-directory expiration both recover.
        prepare_environment(package, project; muspel_dir=muspel)
        rm(dirname(project); recursive=true)
        prepare_environment(package, project; muspel_dir=muspel)
        @test isfile(joinpath(project, "Manifest.toml"))
        # Missing permanent manifest requests fresh resolution, not stale reuse.
        rm(joinpath(package, "Manifest.toml"))
        prepare_environment(package, project; muspel_dir=muspel)
        @test !isfile(joinpath(project, "Manifest.toml"))
        @test isfile(joinpath(project, "Project.toml"))
        @test_throws ErrorException prepare_environment(package, package)
        write(joinpath(muspel, "extra"), "changed revision")
        run(`git -C $muspel add extra`)
        run(`git -C $muspel -c user.name=Test -c user.email=test@example.invalid -c commit.gpgsign=false commit -qm changed`)
        @test_throws ErrorException prepare_environment(package, project; muspel_dir=muspel)
    end
end

@testset "Slurm job without the FFNO service: CPUs only, restarts" begin
    Sys.which("bash")!==nothing && mktempdir() do root
        # the real batch script beside a stand-in initializer, with stand-ins for julia, srun and squeue on PATH
        package=joinpath(root,"pkg"); mkpath(joinpath(package,"scripts"))
        cp(joinpath(@__DIR__,"..","scripts","run_slurm_inversion.sbatch"),joinpath(package,"scripts","run_slurm_inversion.sbatch"))
        write(joinpath(package,"scripts","initialize_environment.sh"),"#!/bin/bash\ntrue\n")
        chmod(joinpath(package,"scripts","initialize_environment.sh"),0o755)
        run_dir=joinpath(root,"run"); mkpath(joinpath(run_dir,"outputs")); write(joinpath(run_dir,"inversion.toml"),"# fixture\n")
        write(joinpath(run_dir,"outputs","inversion.checkpoint"),"checkpoint\n")
        bin=joinpath(root,"bin"); mkpath(bin)
        write(joinpath(bin,"julia"),"""
        #!/bin/bash
        case "\$*" in
          *ffno_service_required.jl*) touch "$run_dir/asked"; echo "\${STUB_SERVICE:-not required}" ;;
          *checkpoint_path*) echo "$run_dir/outputs/inversion.checkpoint" ;;
        esac
        """)
        # srun: logs its call; the first one asks for a restart (outputs/RESTART), as `touch outputs/RESTART` would
        write(joinpath(bin,"srun"),"#!/bin/bash\necho \"\$*\" >> \"$run_dir/srun.log\"\n"*
            "[[ -f \"$run_dir/restarted\" ]] || { touch \"$run_dir/outputs/RESTART\" \"$run_dir/restarted\"; }\n")
        write(joinpath(bin,"squeue"),"#!/bin/bash\ntrue\n")
        foreach(name->chmod(joinpath(bin,name),0o755),("julia","srun","squeue"))
        job(extra...)=withenv("PATH"=>bin*":"*ENV["PATH"],"SLURM_JOB_ID"=>"7","SLURM_NTASKS"=>"2","SLURM_NNODES"=>"1",
                "SLURM_CPUS_PER_TASK"=>"2","SLURM_GPUS_PER_NODE"=>nothing,"FFNO_FSDP_GPUS_PER_NODE"=>nothing,
                "FFNOML_RUN_DIR"=>run_dir,"FFNO_SUBMITTED_REPO_DIR"=>package,"FFNO_JULIA"=>"julia","FFNO_SITE_ENV"=>nothing,
                "FFNO_INVERSION_CONFIG"=>joinpath(run_dir,"inversion.toml"),"FFNO_INVERSION_FACTORY"=>nothing,
                "FFNO_SERVICE_REQUIRED"=>nothing,"FFNO_FSDP_PYTHON"=>"/nonexistent/python3",extra...) do
            out=IOBuffer(); ok=success(pipeline(ignorestatus(`bash $(joinpath(package,"scripts","run_slurm_inversion.sbatch"))`);
                stdout=out,stderr=out))
            ok,String(take!(out))
        end
        # sbatch directly, a CPU-only run: asked of the configuration; no GPU and no Python needed; the restart runs a
        # second segment from a copy of the checkpoint
        ok,log=job()
        @test ok && isfile(joinpath(run_dir,"asked"))
        @test occursin("no FFNO service (CPUs only)",log)
        @test count(==('\n'),read(joinpath(run_dir,"srun.log"),String))==2
        @test isfile(joinpath(run_dir,"restart","inversion_7_segment1.checkpoint"))
        # a run that predicts populations, in a job without GPUs: stops before the ranks start
        rm(joinpath(run_dir,"srun.log")); rm(joinpath(run_dir,"asked")); rm(joinpath(run_dir,"restarted"))
        ok,log=job("STUB_SERVICE"=>"required","FFNO_FSDP_PYTHON"=>"bash")
        @test !ok && occursin("submit it with --gpus-per-node",log) && !isfile(joinpath(run_dir,"srun.log"))
        # from submit_slurm.sh: the preflight's answer is taken, not asked again
        rm(joinpath(run_dir,"asked"))
        ok,log=job("FFNO_SERVICE_REQUIRED"=>"0")
        @test ok && !isfile(joinpath(run_dir,"asked")) && occursin("no FFNO service (CPUs only)",log)
    end
end
