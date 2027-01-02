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

using HDF5

# [density], [electron_density], [density.geometry]: what each key accepts and refuses, on each native coordinate, and
# that a configuration without [density] parses as before.
@testset "Configuration of the prescribed-density backend" begin
    F=FFNOInversion
    mktempdir() do dir
        nz,nx,ny=5,3,2; file=joinpath(dir,"a.h5")
        h5open(file,"w") do f
            f["zm"]=collect(range(1e6,0.0;length=nz)); f["lm"]=collect(range(-3.0,0.5;length=nz)); f["lt"]=collect(range(-5.0,0.5;length=nz))
            f["x"]=4.8e4 .* collect(0:nx-1); f["y"]=4.8e4 .* collect(0:ny-1)
        end
        axes=Dict("log10tau500"=>("logtau500","lt","log_tau_nodes",[-3.0,0.0]),"log10m"=>("log10m","lm","log_m_nodes",[-2.0,0.0]),
            "z"=>("z_m","zm","z_nodes_m",[8e5,1e5]))
        function base(kind;density=true)
            key,name,nodes,values=axes[kind]
            datasets=Dict{String,Any}(key=>name,"x_m"=>"x","y_m"=>"y","temperature"=>"t","vx"=>"vx","vy"=>"vy","vz"=>"vz","rho"=>"rho","ne"=>"ne")
            c=Dict{String,Any}("mode"=>"inversion",
                "inputs"=>Dict{String,Any}("initial_atmosphere_file"=>file,"observation_file"=>file),
                "outputs"=>Dict{String,Any}("synthesis_file"=>joinpath(dir,"s.h5"),"atmosphere_file"=>joinpath(dir,"o.h5")),
                "atmosphere"=>Dict{String,Any}("vertical_coordinate"=>kind,"datasets"=>datasets),
                "equilibrium"=>Dict{String,Any}("eos_table_file"=>"eos.h5"),
                "regions"=>[Dict{String,Any}("start_angstrom"=>6562.0,"step_angstrom"=>0.1,"count"=>5,"normalization"=>1.0,"psf_type"=>"none",
                    "sources"=>[Dict{String,Any}("mode"=>"ffno")])],
                "physics"=>Dict{String,Any}("redistribution"=>"non_prd"),
                "observation"=>Dict{String,Any}("stokes"=>["I"],"datasets"=>Dict{String,Any}("intensity"=>"i","sigma"=>"s",
                    "wavelength_weights"=>"w","spatial_weights"=>"sw")),
                "inversion"=>Dict{String,Any}("controls"=>[Dict{String,Any}("variable"=>"temperature",nodes=>values,"control_nx"=>1,
                    "control_ny"=>1,"lower"=>2000.0,"upper"=>2.0e4,"scale"=>1000.0)]),
                "solver"=>Dict{String,Any}("method"=>"lbfgs","max_iterations"=>1),
                "parallel"=>Dict{String,Any}("enabled"=>false,"threads_per_rank"=>1))
            if density
                c["density"]=Dict{String,Any}("reference"=>"prescribed","correction"=>"none")
                c["electron_density"]=Dict{String,Any}("source"=>"prescribed")
            else
                delete!(datasets,"rho"); delete!(datasets,"ne")
                c["equilibrium"]=Dict{String,Any}("model"=>"column_hse","eos_table_file"=>"eos.h5")
                kind=="z" && (c["equilibrium"]["column_z"]=Dict{String,Any}("P_ref_pa"=>1e4))
            end
            c
        end
        n=Ref(0)
        function load(c)
            p=joinpath(dir,"c$(n[]+=1).toml"); open(io->TOML.print(io,c),p,"w"); F.load_expanded_config(p)
        end
        refusal(c)=try load(c); "" catch e; e isa ArgumentError || rethrow(); sprint(showerror,e) end
        geometry!(c,pairs...)=(g=get!(c["density"],"geometry",Dict{String,Any}()); for (k,v) in pairs; g[k]=v; end; c)
        datasets!(c,pairs...)=(for (k,v) in pairs; c["atmosphere"]["datasets"][k]=v; end; c)
        modes=Dict("log10tau500"=>:density_ltau,"log10m"=>:density_logm,"z"=>:density_z)

        # accepted: the defaults on each axis
        for kind in ("log10tau500","log10m","z")
            cfg=load(base(kind)); eq=cfg.equilibrium; d=eq.density
            @test eq.backend=="density" && eq.model===:density && eq.mode===modes[kind] && eq.eos_table_file==normpath(joinpath(dir,"eos.h5"))
            @test eq.gravity_m_s2==274.0 && eq.eos_model=="lte" && eq.column===nothing && eq.poisson===nothing
            @test d.reference===:prescribed && d.correction===:none && d.electron_density===:prescribed && d.chi500===:continuum
            @test cfg.atmosphere.rho_dataset=="rho" && cfg.atmosphere.ne_dataset=="ne" && cfg.mode===:inversion
            @test occursin("equilibrium=density:density-",dry_run_summary(cfg)) && occursin("anchor=",dry_run_summary(cfg))
            if kind=="z"
                @test d.anchor===:none && d.reference_heights===:none && d.top_column_mass===:initial
            else
                @test d.anchor===:total_pressure && d.anchor_value===nothing && d.reference_heights===:none
                @test occursin("default: no datasets.z_reference_m",d.anchor_value_source)
                @test d.top_column_mass===(kind=="log10m" ? :axis : :initial)
            end
            # selecting [density] also in a forward run; with the NLTE EOS Kurucz lines take the prescribed nₑ
            c=base(kind); c["solver"]["max_iterations"]=0; @test load(c).mode===:forward
            c=base(kind); c["equilibrium"]["eos_model"]="nlte"; c["equilibrium"]["gravity_m_s2"]=270.0
            push!(c["regions"],Dict{String,Any}("start_angstrom"=>6301.0,"step_angstrom"=>0.1,"count"=>3,"normalization"=>1.0,
                "psf_type"=>"none","sources"=>[Dict{String,Any}("mode"=>"kurucz_lte","linelist_file"=>"k.list")]))
            e=load(c).equilibrium; @test e.eos_model=="nlte" && e.gravity_m_s2==270.0
            # Kurucz LTE lines with the LTE EOS mix two electron densities, unless nₑ is the EOS's
            c["equilibrium"]["eos_model"]="lte"; @test occursin("Wittmann's own electron pressure",refusal(c))
            c["electron_density"]["source"]="eos"; delete!(c["atmosphere"]["datasets"],"ne"); @test load(c).equilibrium.eos_model=="lte"
            # nₑ from the EOS: no ne dataset (it would be replaced)
            c=base(kind); c["electron_density"]["source"]="eos"; delete!(c["atmosphere"]["datasets"],"ne")
            cfg=load(c); @test cfg.equilibrium.density.electron_density===:eos && cfg.atmosphere.ne_dataset===nothing
            @test occursin("electron_density=eos",dry_run_summary(cfg))
            c=base(kind); c["electron_density"]["source"]="eos"; @test occursin("remove datasets.ne",refusal(c))
            # refused everywhere
            for (mutate,message) in (
                    (c->c["density"]["reference"]="hse","remove datasets.rho"),
                    (c->c["density"]["reference"]="mhs","remove datasets.rho"),
                    (c->c["density"]["reference"]="other","must be \"prescribed\""),
                    (c->c["density"]["correction"]="delta_logrho","needs a [[inversion.controls]] entry with variable = \"delta_logrho\""),
                    (c->c["density"]["correction"]="other","must be \"none\" or \"delta_logrho\""),
                    (c->c["electron_density"]["source"]="other","must be \"prescribed\" or \"eos\""),
                    (c->delete!(c,"electron_density"),"needs [electron_density]"),
                    (c->c["density"]["unknown"]=1,"unknown key(s) in [density]"),
                    (c->c["electron_density"]["unknown"]=1,"unknown key(s) in [electron_density]"),
                    (c->geometry!(c,"unknown"=>1),"unknown key(s) in [density.geometry]"),
                    (c->geometry!(c,"chi500"=>"other"),"chi500 must be"),
                    (c->geometry!(c,"chi500"=>1),"must be a string"),
                    (c->delete!(c["atmosphere"]["datasets"],"rho"),"needs the density: map datasets.rho"),
                    (c->delete!(c["atmosphere"]["datasets"],"ne"),"needs the electron density: map datasets.ne"),
                    (c->datasets!(c,"pgas"=>"p"),"datasets.pgas is not allowed with [density]"),
                    (c->datasets!(c,"hydrogen_populations"=>"hp"),"datasets.hydrogen_populations is not allowed with [density]"),
                    (c->c["equilibrium"]["model"]="column_hse","only gravity_m_s2, eos_table_file, eos_model apply"),
                    (c->c["equilibrium"]["backend"]="HSEMHS","only gravity_m_s2, eos_table_file, eos_model apply"),
                    (c->c["equilibrium"]["on_nonconvergence"]="abort","only gravity_m_s2, eos_table_file, eos_model apply"),
                    (c->c["equilibrium"]["poisson"]=Dict{String,Any}(),"only gravity_m_s2, eos_table_file, eos_model apply"),
                    (c->c["equilibrium"]["column_ltau"]=Dict{String,Any}(),"only gravity_m_s2, eos_table_file, eos_model apply"),
                    (c->c["equilibrium"]["column_z"]=Dict{String,Any}(),"only gravity_m_s2, eos_table_file, eos_model apply"),
                    (c->c["equilibrium"]["column_logm"]=Dict{String,Any}(),"only gravity_m_s2, eos_table_file, eos_model apply"),
                    (c->delete!(c["equilibrium"],"eos_table_file"),"needs [equilibrium] eos_table_file"),
                    (c->delete!(c,"equilibrium"),"needs [equilibrium] eos_table_file"),
                    (c->c["equilibrium"]["eos_model"]="other","eos_model must be"),
                    (c->c["equilibrium"]["gravity_m_s2"]=-1.0,"gravity_m_s2 must be positive"))
                c=base(kind); mutate(c)
                r=refusal(c); occursin(message,r) || @info "unexpected refusal" kind message r
                @test occursin(message,r)
            end
            c=base(kind); datasets!(c,"top_column_mass"=>"m1"); kind=="log10m" ? @test(occursin("does not apply on a log10m axis",refusal(c))) :
                @test(load(c).equilibrium.density.top_column_mass_dataset=="m1" && load(c).equilibrium.density.top_column_mass===:dataset)
            # m₁ is fixed at the start: the per-evaluation "hydrostatic" option is gone
            c=base(kind); geometry!(c,"top_column_mass"=>"hydrostatic")
            kind=="log10m" ? @test(occursin("top_column_mass does not apply on a log10m axis",refusal(c))) :
                @test(occursin("\"hydrostatic\" was removed",refusal(c)))
            if kind!="log10m"
                c=base(kind); geometry!(c,"top_column_mass"=>"initial"); @test load(c).equilibrium.density.top_column_mass===:initial
                c=base(kind); geometry!(c,"top_column_mass"=>"other"); @test occursin("top_column_mass must be",refusal(c))
            end
            c=base(kind); geometry!(c,"chi500"=>"eos_table"); @test load(c).equilibrium.density.chi500===:eos_table
            # the density correction: its control (with a fixed deepest node), its regularization block, its start dataset
            key,_,nodekey,values=axes[kind]
            qcontrol()=Dict{String,Any}("variable"=>"delta_logrho",nodekey=>values,"control_nx"=>1,"control_ny"=>1,"lower"=>-2.0,
                "upper"=>2.0,"scale"=>0.3,"fixed_nodes"=>[values[end]])
            c=base(kind); c["density"]["correction"]="delta_logrho"; push!(c["inversion"]["controls"],qcontrol())
            c["regularization"]=Dict{String,Any}("delta_logrho"=>Dict{String,Any}("zero"=>0.01,"vertical"=>1e-3,"horizontal"=>1e-4))
            cfg=load(c); r=cfg.regularization
            @test cfg.equilibrium.density.correction===:delta_logrho && [x.variable for x in cfg.controls]==[:temperature,:delta_logrho]
            @test cfg.controls[2].fixed_nodes==[values[end]] && cfg.controls[1].fixed_nodes==Float64[]
            @test r.density_zero==0.01 && r.density_vertical==1e-3 && r.horizontal[:delta_logrho]==1e-4
            @test occursin("delta_logrho",dry_run_summary(cfg))
            datasets!(c,"delta_logrho"=>"q0"); @test load(c).atmosphere.delta_logrho_dataset=="q0"
            # refused: the control, the block or the dataset without the correction; a fixed node that is not a node; every
            # node fixed; an unknown key; the horizontal weight twice; a forward run is fine without the control
            c=base(kind); push!(c["inversion"]["controls"],qcontrol()); @test occursin("needs [density] correction",refusal(c))
            c=base(kind); c["regularization"]=Dict{String,Any}("delta_logrho"=>Dict{String,Any}("zero"=>0.1))
            @test occursin("[regularization.delta_logrho] needs [density] correction",refusal(c))
            c=base(kind); datasets!(c,"delta_logrho"=>"q0"); @test occursin("datasets.delta_logrho needs [density] correction",refusal(c))
            c=base(kind); c["density"]["correction"]="delta_logrho"; q=qcontrol(); q["fixed_nodes"]=[123.0]
            push!(c["inversion"]["controls"],q); @test occursin("fixed_nodes must be among",refusal(c))
            c=base(kind); c["density"]["correction"]="delta_logrho"; q=qcontrol(); q["fixed_nodes"]=values
            push!(c["inversion"]["controls"],q); @test occursin("holds every node",refusal(c))
            c=base(kind); c["density"]["correction"]="delta_logrho"; push!(c["inversion"]["controls"],qcontrol())
            c["regularization"]=Dict{String,Any}("delta_logrho"=>Dict{String,Any}("smooth"=>1.0)); @test occursin("unknown key(s) in [regularization.delta_logrho]",refusal(c))
            c["regularization"]=Dict{String,Any}("delta_logrho"=>Dict{String,Any}("horizontal"=>1.0),"horizontal"=>Dict{String,Any}("delta_logrho"=>1.0))
            @test occursin("given twice",refusal(c))
            c=base(kind); c["density"]["correction"]="delta_logrho"; c["solver"]["max_iterations"]=0; @test load(c).mode===:forward
            # an HSE or MHS reference: HSEMHS's [equilibrium], the correction and the EOS's nₑ, no rho dataset
            function hse(kind;reference="hse")
                c=base(kind); c["density"]["reference"]=reference; c["density"]["correction"]="delta_logrho"
                c["electron_density"]["source"]="eos"; delete!(c["atmosphere"]["datasets"],"rho"); delete!(c["atmosphere"]["datasets"],"ne")
                push!(c["inversion"]["controls"],qcontrol())
                kind=="z" && (c["equilibrium"]["column_z"]=Dict{String,Any}("P_ref_pa"=>1.2e4))
                c
            end
            cfg=load(hse(kind)); dd=cfg.equilibrium.density
            @test cfg.equilibrium.backend=="density" && dd.reference===:hse && dd.chi500===:eos_table
            @test dd.hsemhs isa F.EquilibriumConfig && dd.hsemhs.model===:column_hse &&
                dd.hsemhs.mode===(kind=="z" ? :column_hse_z : kind=="log10m" ? :column_hse_logm : :column_hse_ltau)
            c=hse(kind); c["equilibrium"]["model"]="column_hse"; @test load(c).equilibrium.density.hsemhs.model===:column_hse
            c=hse(kind); geometry!(c,"chi500"=>"continuum"); @test load(c).equilibrium.density.chi500===:continuum
            c=hse(kind); c["equilibrium"]["model"]="mhs"; @test occursin("takes [equilibrium] model = \"column_hse\"",refusal(c))
            c=hse(kind;reference="mhs"); c["equilibrium"]["model"]="column_hse"; @test occursin("takes [equilibrium] model = \"mhs\"",refusal(c))
            c=hse(kind); c["density"]["correction"]="none"; @test occursin("needs correction = \"delta_logrho\"",refusal(c))
            c=hse(kind); c["electron_density"]["source"]="prescribed"; datasets!(c,"ne"=>"ne")
            @test occursin("needs [electron_density] source = \"eos\"",refusal(c))
            kind=="z" && (c=hse(kind); datasets!(c,"z_columns_m"=>"zc"); @test occursin("z_columns_m is not supported",refusal(c)))
        end
        # the anchor: τ and m axes
        for kind in ("log10tau500","log10m")
            # the default anchor: total pressure; native level when z_reference_m is given; explicit configuration first
            c=base(kind); geometry!(c,"anchor_value"=>-1.0); @test occursin("takes none",refusal(c))
            c=base(kind); geometry!(c,"anchor"=>"native_level","anchor_value"=>-1.0); d=load(c).equilibrium.density
            @test d.anchor===:native_level && d.anchor_value==-1.0 && occursin("configured",d.anchor_value_source)
            @test d.reference_heights===:initial && occursin("total-pressure alignment",d.reference_heights_source)
            c=base(kind); datasets!(c,"z_reference_m"=>"zr"); d=load(c).equilibrium.density
            @test d.anchor===:native_level && occursin("default: datasets.z_reference_m",d.anchor_value_source)
            @test d.reference_heights===:dataset && d.z_reference_dataset=="zr" && occursin("default: datasets.z_reference_m",d.reference_heights_source)
            geometry!(c,"anchor"=>"total_pressure"); @test occursin("takes no reference heights",refusal(c))
            c=base(kind); geometry!(c,"anchor"=>"total_pressure"); d=load(c).equilibrium.density
            @test d.anchor===:total_pressure && occursin("configured",d.anchor_value_source)
            geometry!(c,"reference_heights"=>"zero"); @test occursin("takes no reference heights",refusal(c))
            c=base(kind); datasets!(c,"z_reference_m"=>"zr")
            geometry!(c,"reference_heights"=>"dataset"); @test load(c).equilibrium.density.reference_heights===:dataset
            geometry!(c,"reference_heights"=>"zero"); @test occursin("would not use it",refusal(c))
            nl(c)=geometry!(c,"anchor"=>"native_level")
            c=nl(base(kind)); geometry!(c,"reference_heights"=>"zero"); @test load(c).equilibrium.density.reference_heights===:zero
            c=nl(base(kind)); geometry!(c,"reference_heights"=>"dataset"); @test occursin("needs datasets.z_reference_m",refusal(c))
            c=nl(base(kind)); geometry!(c,"reference_heights"=>"initial"); @test load(c).equilibrium.density.reference_heights===:initial
            c=nl(base(kind)); geometry!(c,"reference_heights"=>"other"); @test occursin("reference_heights must be",refusal(c))
            c=base(kind); geometry!(c,"anchor"=>"tau_unity"); d=load(c).equilibrium.density
            @test d.anchor===:tau_unity && d.reference_heights===:none
            geometry!(c,"anchor_value"=>0.0); @test occursin("takes none",refusal(c))
            c=base(kind); geometry!(c,"anchor"=>"tau_unity","reference_heights"=>"zero"); @test occursin("takes no reference heights",refusal(c))
            c=base(kind); geometry!(c,"anchor"=>"tau_unity"); datasets!(c,"z_reference_m"=>"zr"); @test occursin("takes no reference heights",refusal(c))
            c=base(kind); geometry!(c,"anchor"=>"top"); datasets!(c,"z_reference_m"=>"zr"); d=load(c).equilibrium.density
            @test d.anchor===:top && d.reference_heights===:dataset
            geometry!(c,"anchor_value"=>0.0); @test occursin("takes none",refusal(c))
            c=base(kind); geometry!(c,"anchor"=>"other"); @test occursin("anchor must be",refusal(c))
            c=base(kind); geometry!(c,"anchor"=>"native_level","anchor_value"=>"zero"); @test occursin("finite number",refusal(c))
            c=base(kind); datasets!(c,"z_columns_m"=>"zc"); @test occursin("z_columns_m requires a run on z",refusal(c))
        end
        # the z axis: the heights are the grid
        for (key,value) in (("anchor","tau_unity"),("anchor","native_level"),("anchor","top"),("anchor","total_pressure"),("anchor_value",0.0),("reference_heights","zero"))
            c=base("z"); geometry!(c,key=>value)
            @test occursin(value=="tau_unity" ? "anchor = \"tau_unity\" on a z axis" : "does not apply on a z axis",refusal(c))
        end
        c=base("z"); datasets!(c,"z_reference_m"=>"zr"); @test occursin("z_reference_m does not apply on a z axis",refusal(c))
        c=base("z"); datasets!(c,"z_columns_m"=>"zc"); @test load(c).atmosphere.column_z_dataset=="zc"        # in an inversion too
        # without [density]
        for kind in ("log10tau500","log10m","z")
            c=base(kind;density=false); c["electron_density"]=Dict{String,Any}("source"=>"prescribed")
            @test occursin("[electron_density] needs [density]",refusal(c))
            for key in ("z_reference_m","top_column_mass")
                c=base(kind;density=false); datasets!(c,key=>"m"); @test occursin("datasets.$key needs [density]",refusal(c))
            end
            for key in ("rho","ne")                           # an inversion still takes them from the EOS
                c=base(kind;density=false); datasets!(c,key=>key); @test occursin("forward synthesis only",refusal(c))
            end
            # backward compatibility: the same EquilibriumConfig as the HSEMHS parser gives, no density, the same summary
            c=base(kind;density=false); cfg=load(c); eq=cfg.equilibrium
            old=F._equilibrium_config(c["equilibrium"],cfg.atmosphere.vertical_coordinate,dir)
            @test eq.density===nothing && eq.backend=="HSEMHS"
            same=all(fieldnames(EquilibriumConfig)) do f
                a,b=getfield(eq,f),getfield(old,f); a==b || (a isa Union{F.HSEMHS.ColumnZOptions,F.HSEMHS.ColumnTauOptions} && repr(a)==repr(b))
            end
            @test same
            s=dry_run_summary(cfg)
            @test occursin("equilibrium=HSEMHS:column-hse-",s) && !occursin("density_reference",s) && !occursin("equilibrium=density",s)
        end
        for name in ("example_intensity_nonprd.toml","inversion.toml","inversion_z.toml","forward.toml","forward_z.toml","forward_logm.toml")
            p=joinpath(@__DIR__,"configs",name)
            cfg=try F.load_expanded_config(p) catch; nothing end
            cfg===nothing && continue
            @test cfg.equilibrium.density===nothing && cfg.equilibrium.backend!="density" && !occursin("density_reference",dry_run_summary(cfg))
        end
    end
end

@testset "Density correction: regularization defaults, held (fixed) nodes" begin
    F=FFNOInversion
    # RegularizationSpec without the density keywords (every existing caller): both weights 0
    r=RegularizationSpec(vertical=VerticalRegularizationSpec((1,0,0,0,0,0,0),0.1,ntuple(_->1.0,7)))
    @test r.density_zero==0.0 && r.density_vertical==0.0
    @test all(t->t[1]!==:delta_logrho || t[3]==0,F._vertical_terms(r))
    # fixed nodes: held in the layout, pinned by the projection and by equal scaled bounds, part of the signature
    nodes=[-4.0,-2.0,0.0]
    T0=NodeField(fill(5000.0,3,2,1),nodes,:log10tau500); Q0=NodeField(zeros(3,2,1),nodes,:log10tau500)
    layout=ControlMapLayout([ControlMapSpec(:temperature,T0;lower=10.0,upper=3e4,scale=1000.0),
        ControlMapSpec(:delta_logrho,Q0;lower=-2.0,upper=2.0,scale=0.3)])
    held=fill(false,layout.parameter_count); r2=layout.ranges[2]; held[r2[3]]=true; held[r2[6]]=true   # the deepest q node, both columns
    hl=F.hold_controls(layout,held)
    p=F.initial_parameters(hl).+0.5; F.project_parameters!(p,hl)
    @test p[r2[3]]==0.0 && p[r2[6]]==0.0 && p[r2[1]]==0.5 && p[1]==5000.5
    lo,hi=F._scaled_bounds(hl); @test lo[r2[3]]==hi[r2[3]]==0.0 && lo[r2[1]]==-2.0/0.3 && hi[r2[1]]==2.0/0.3
    @test F._layout_signature(hl)!=F._layout_signature(layout) && F._layout_signature(layout)==F._layout_signature(F.hold_controls(layout,fill(false,length(held))))
    # from the configuration: fixed_nodes holds that node in every control column
    a=F.Atmosphere3D(F.Grid3D(F.VerticalAxis(:log10tau500,collect(range(-5.0,1.0;length=7))),[0.0,1.0],[0.0]),fill(5000.0,7,2,1),
        zeros(7,2,1),zeros(7,2,1),zeros(7,2,1),zeros(7,2,1);delta_logrho=zeros(7,2,1))
    cfg=F.ControlMapConfig(:delta_logrho,nodes,:log10tau500,2,1,-2.0,2.0,0.3,:correction,:linear,[0.0])
    built=F.build_control_layout(a,[cfg]); @test findall(built.held)==[3,6]
    # linear node expansion onto a tile: no allocation that grows with the control map or the grid, and the same values as
    # with the collected coordinate vectors
    grid=F.Grid3D(F.VerticalAxis(:log10tau500,collect(range(-5.0,1.0;length=20))),collect(0.0:1.0:59.0),collect(0.0:1.0:39.0))
    tile=F.local_tile(F.serial_context(),60,40); out=zeros(20,60,40)
    expanded_bytes(nc)=(f=NodeField(rand(3,nc,nc+1),nodes,:log10tau500); F.expand_nodes!(out,f,grid,tile); @allocated F.expand_nodes!(out,f,grid,tile))
    @test expanded_bytes(2)==expanded_bytes(30)<=256
    f=NodeField(rand(3,7,5),nodes,:log10tau500); F.expand_nodes!(out,f,grid,tile)
    @test out==F.expand_nodes(f,grid)                  # the whole-grid expansion, which still collects the coordinates
end
