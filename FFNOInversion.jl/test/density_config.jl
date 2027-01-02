using Test, FFNOInversion, HDF5, TOML
import Muspel
import WittBifrostEOS
isdefined(Main,:density_test_atmosphere) || include("density_backend_atmospheres.jl")
isdefined(Main,:run_submission_preflight) || include(joinpath(@__DIR__,"..","scripts","preflight_inversion.jl"))

# A [density] run from its configuration and HDF5 input to the prepared backend (prepare_equilibrium(config, ...), the
# default factory's call), on each native coordinate: the backend, its anchor and reference heights, the log line, the
# per-column maps, the outputs' column mass and provenance attributes; and the submission preflight's verdicts, which
# must be the run's.

const DC_LTE_TABLE=get(ENV,"HSEMHS_EOS_TABLE","")

"""Writes a density test atmosphere of `kind` (julia storage order: (z, y, x), maps (y, x)) with an observation in
the same file; returns the path and the atmosphere."""
function _dc_input(dir,tab,kind,name;nx=4,ny=3,maps=Dict{String,Any}(),nλ=5)
    a=density_test_atmosphere(tab,kind;nx,ny); nz=size(a.temperature,1)
    path=joinpath(dir,name); zyx(v)=permutedims(v,(1,3,2))
    h5open(path,"w") do f
        f[kind===:z_m ? "z_m" : kind===:log10m ? "log10m" : "logtau_500"]=collect(native_depth(a.grid))
        f["x_m"]=collect(a.grid.x); f["y_m"]=collect(a.grid.y)
        f["temperature"]=zyx(a.temperature); f["rho"]=zyx(a.rho); f["ne"]=zyx(a.ne)
        for v in ("vx","vy","vz"); f[v]=zeros(nz,ny,nx); end
        for (k,v) in maps; f[k]=v; end
        f["intensity"]=ones(1,nλ,ny,nx); f["sigma"]=fill(0.01,1,nλ,ny,nx); f["wavelength_weights"]=ones(nλ,1); f["spatial_weights"]=ones(ny,nx)
    end
    path,a
end

const _DC_AXES=Dict(:log10tau500=>("log10tau500","logtau500","logtau_500","log_tau_nodes",[-3.0,0.0]),
    :log10m=>("log10m","log10m","log10m","log_m_nodes",[-2.0,0.5]),:z_m=>("z","z_m","z_m","z_nodes_m",[8e5,1e5]))

"""An expanded-form configuration (inversion, or forward with `forward`) of a density run on `path`."""
function _dc_config(dir,path,kind;table=DC_LTE_TABLE,geometry=Dict{String,Any}(),datasets=Dict{String,Any}(),forward=false,
        eos_model="lte",tag="c")
    coordinate,key,name,nodes,values=_DC_AXES[kind]
    ds=Dict{String,Any}(key=>name,"x_m"=>"x_m","y_m"=>"y_m","temperature"=>"temperature","vx"=>"vx","vy"=>"vy","vz"=>"vz",
        "rho"=>"rho","ne"=>"ne"); merge!(ds,datasets)
    c=Dict{String,Any}("mode"=>"inversion",
        "inputs"=>Dict{String,Any}("initial_atmosphere_file"=>path,"observation_file"=>path),
        "outputs"=>Dict{String,Any}("synthesis_file"=>joinpath(dir,"s_$tag.h5"),"atmosphere_file"=>joinpath(dir,"o_$tag.h5")),
        "atmosphere"=>Dict{String,Any}("vertical_coordinate"=>coordinate,"datasets"=>ds),
        "density"=>Dict{String,Any}("reference"=>"prescribed","geometry"=>geometry),
        "electron_density"=>Dict{String,Any}("source"=>"prescribed"),
        "equilibrium"=>Dict{String,Any}("eos_table_file"=>table,"eos_model"=>eos_model),
        "regions"=>[Dict{String,Any}("start_angstrom"=>6562.0,"step_angstrom"=>0.1,"count"=>5,"normalization"=>1.0,"psf_type"=>"none",
            "sources"=>[Dict{String,Any}("mode"=>"ffno")])],
        "physics"=>Dict{String,Any}("redistribution"=>"non_prd"),
        "observation"=>Dict{String,Any}("stokes"=>["I"],"datasets"=>Dict{String,Any}("intensity"=>"intensity","sigma"=>"sigma",
            "wavelength_weights"=>"wavelength_weights","spatial_weights"=>"spatial_weights")),
        "inversion"=>Dict{String,Any}("controls"=>[Dict{String,Any}("variable"=>"temperature",nodes=>values,"control_nx"=>1,
            "control_ny"=>1,"lower"=>2000.0,"upper"=>2.0e4,"scale"=>1000.0)]),
        "solver"=>Dict{String,Any}("method"=>"lbfgs","max_iterations"=>forward ? 0 : 1),
        "parallel"=>Dict{String,Any}("enabled"=>false,"threads_per_rank"=>1))
    p=joinpath(dir,"$tag.toml"); open(io->TOML.print(io,c),p,"w")
    FFNOInversion.load_expanded_config(p)
end

"""prepare_equilibrium of a configuration, with its run log."""
function _dc_prepare(cfg,eos,context)
    root=read_inversion_inputs(cfg).atmosphere
    d=distribute_atmosphere(Float64,root,context)
    local b
    log=mktemp() do p,io
        redirect_stdout(io) do
            b=prepare_equilibrium(cfg,d,context;synthesis_eos=eos)
        end
        close(io); read(p,String)
    end
    b,d,log
end

if isfile(DC_LTE_TABLE)
mktempdir() do dir
tab=WittBifrostEOS.load_table(DC_LTE_TABLE)
eos=WittmannEOS(WittBifrostEOS.build_libwitt(dir),joinpath(@__DIR__,"..","..","scripts","pf_Kurucz.input"))
context=serial_context(options=ParallelOptions(threads_per_rank=Threads.nthreads()))
nx,ny=4,3
zr=[1.0e4*(x-1)-3.0e3*(y-1) for x in 1:nx,y in 1:ny]; m1=[2.0e-3*(1+0.1x+0.05y) for x in 1:nx,y in 1:ny]

@testset "Density backend from a configuration: $kind" for kind in (:log10tau500,:log10m,:z_m)
    mode=Dict(:log10tau500=>"density-ltau",:log10m=>"density-logm",:z_m=>"density-z")[kind]
    path,a0=_dc_input(dir,tab,kind,"atm_$kind.h5";nx,ny,maps=Dict{String,Any}("zr"=>permutedims(zr,(2,1)),"m1"=>permutedims(m1,(2,1)),
        "bad"=>ones(nx,ny),"negative"=>fill(-1.0,ny,nx)))
    cfg=_dc_config(dir,path,kind;tag="d_$kind")
    @test cfg.mode===:inversion && cfg.equilibrium.backend=="density"
    b,d,log=_dc_prepare(cfg,eos,context)
    a=d.local_atmosphere
    @test b isa DensityCorrectionBackend && b.mode===kind
    @test a.rho==a0.rho && a.ne==a0.ne                                     # as given, also in an inversion
    @test occursin("EQUILIBRIUM density backend $mode",log)
    @test b.provenance["quadrature"]=="trapezoid in z" && b.provenance["mu"]==1.0 && occursin("dm = rho |dz|/mu",b.provenance["mu_convention"])
    if kind===:z_m
        @test b.anchor===nothing && b.provenance["anchor_type"]=="none" && occursin("no anchor",log)
        @test b.provenance["top_column_mass"]=="P1/(mu g) of the initial state, frozen" && occursin("top column mass: P1/(mu g)",log)
    else
        # default: the total-pressure alignment (no z_reference_m), P_ref and the gauge logged and in the provenance
        @test b.anchor isa TotalPressureAnchor && b.provenance["anchor_type"]=="total_pressure"
        @test occursin("total-pressure anchor",log) && occursin("P_ref: the median bottom total pressure",log)
        @test b.provenance["ptot_reference_pa"]==exp(b.anchor.ln_reference) && b.provenance["ptot_gauge_m"]==b.anchor.gauge
        # configured native level without z_reference_m: the initial aligned heights at that level
        c=_dc_config(dir,path,kind;geometry=Dict{String,Any}("anchor"=>"native_level"),tag="nl_$kind")
        bn,_,logn=_dc_prepare(c,eos,context)
        @test bn.anchor isa NativeLevelAnchor && bn.anchor.source===:alignment && occursin("total-pressure alignment",logn)
        if kind===:log10tau500
            @test bn.anchor.value==0.0 && occursin("default: log10 tau500 = 0",logn)
        else
            @test occursin("tau500 = 1",bn.provenance["anchor_value_source"]) && isfinite(bn.anchor.value)
        end
    end
    @test reconstruct_equilibrium!(b,d,context).valid
    # the outputs: the backend's column mass, the reconstructed log tau500, the provenance attributes
    fcfg=_dc_config(dir,path,kind;forward=true,tag="f_$kind")
    outputs=FFNOInversion.gather_equilibrium_outputs(b,d,context)
    wave=fcfg.synthesis.wavelength_m
    result=FFNOInversion.InversionRunResult(nothing,SpectralCube(zeros(length(wave),1,nx,ny),wave,StokesSet(:I)),gather_atmosphere(d,context),
        nothing,nothing,Dict{String,Any}(),nothing,outputs)
    write_inversion_outputs(fcfg,result)
    out=fcfg.outputs.atmosphere_file
    @test h5read(out,"column_mass")≈FFNOInversion._with_time_zyx(b.vertical.m) rtol=1e-14
    @test all(diff(b.vertical.m;dims=1).>0)
    kind===:log10m && @test log10.(b.vertical.m[:,1,1])≈b.axis rtol=1e-12
    @test h5read(out,"logtau500")≈FFNOInversion._with_time_zyx(a.logtau500) rtol=1e-14
    attrs=h5open(f->Dict(k=>read(attributes(f)[k]) for k in keys(attributes(f))),out)
    @test attrs["equilibrium_backend"]=="density" && attrs["density_mode"]==mode && attrs["density_quadrature"]=="trapezoid in z"
    @test attrs["density_anchor_type"]==(kind===:z_m ? "none" : "total_pressure") && haskey(attrs,"density_mu_convention")
    kind===:z_m || @test attrs["density_ptot_reference_pa"]==exp(b.anchor.ln_reference)
    @test attrs["density_chi500_source"]=="muspel_continuum_prescribed_ne" && haskey(attrs,"density_top_column_mass")
    @test haskey(attrs,"density_reference_heights_source") && haskey(attrs,"density_anchor_value_source")
    # top_column_mass: P1/(mu g) of the initial state or the dataset, frozen either way; "hydrostatic" is refused
    if kind!==:log10m
        @test_throws ArgumentError _dc_config(dir,path,kind;geometry=Dict{String,Any}("top_column_mass"=>"hydrostatic"),tag="h_$kind")
        bi,di,_=_dc_prepare(cfg,eos,context); mi=copy(bi.vertical.m_top)
        @test mi==di.local_atmosphere.pgas[1,:,:]./274.0
        di.local_atmosphere.temperature.*=1.02; @test reconstruct_equilibrium!(bi,di,context).valid
        @test bi.vertical.m_top==mi && bi.vertical.m[1,:,:]==mi
        c=_dc_config(dir,path,kind;datasets=Dict{String,Any}("top_column_mass"=>"m1"),tag="m_$kind")
        bm,_,logm=_dc_prepare(c,eos,context)
        @test bm.vertical.m_top==m1 && occursin("top_column_mass of the initial atmosphere, frozen",bm.provenance["top_column_mass"])
        @test occursin("top column mass: the top_column_mass of the initial atmosphere",logm)
        c=_dc_config(dir,path,kind;datasets=Dict{String,Any}("top_column_mass"=>"negative"),tag="n_$kind")
        @test_throws ArgumentError read_inversion_inputs(c)
    end
    if kind!==:z_m
        # reference heights from the z_reference_m dataset: the anchor level sits at them in every column
        c=_dc_config(dir,path,kind;datasets=Dict{String,Any}("z_reference_m"=>"zr"),tag="z_$kind")
        bz,dz,logz=_dc_prepare(c,eos,context)
        @test bz.anchor.source===:dataset && bz.anchor.z_reference==zr && occursin("default: datasets.z_reference_m is given",logz)
        @test FFNOInversion.native_level_heights!(zeros(nx,ny),bz.anchor,dz.local_atmosphere.z)≈zr atol=1e-6
        @test bz.provenance["reference_heights"]=="dataset"
        c=_dc_config(dir,path,kind;datasets=Dict{String,Any}("z_reference_m"=>"bad"),tag="b_$kind")
        @test_throws DimensionMismatch read_inversion_inputs(c)
        # the tau-unity and top anchors, a configured level, one outside the axis
        c=_dc_config(dir,path,kind;geometry=Dict{String,Any}("anchor"=>"tau_unity"),tag="t_$kind")
        bt,_,logt=_dc_prepare(c,eos,context); @test bt.anchor isa TauUnityAnchor && occursin("tau-unity anchor",logt)
        @test bt.provenance["reference_heights"]=="none"
        c=_dc_config(dir,path,kind;geometry=Dict{String,Any}("anchor"=>"top"),datasets=Dict{String,Any}("z_reference_m"=>"zr"),tag="p_$kind")
        bp,dp,_=_dc_prepare(c,eos,context); @test bp.anchor isa TopAnchor; @test dp.local_atmosphere.z[1,:,:]≈zr rtol=1e-12
        v=kind===:log10tau500 ? -1.0 : 0.0
        c=_dc_config(dir,path,kind;geometry=Dict{String,Any}("anchor"=>"native_level","anchor_value"=>v),tag="v_$kind")
        bv,_,logv=_dc_prepare(c,eos,context); @test bv.anchor.value==v && occursin("configured",logv)
        c=_dc_config(dir,path,kind;geometry=Dict{String,Any}("anchor"=>"native_level","anchor_value"=>50.0),tag="o_$kind")
        @test occursin("lies outside",try read_inversion_inputs(c); "" catch e; sprint(showerror,e) end)
    else
        # column heights in a z inversion
        zc=[a0.grid.vertical.values[k]+500.0*(x+y) for k in 1:size(a0.temperature,1),y in 1:ny,x in 1:nx]
        h5open(f->(f["zc"]=zc),path,"r+")
        c=_dc_config(dir,path,kind;datasets=Dict{String,Any}("z_columns_m"=>"zc"),tag="zc")
        bc,dc,_=_dc_prepare(c,eos,context)
        @test dc.local_atmosphere.column_heights; @test dc.local_atmosphere.z≈permutedims(zc,(1,3,2)) rtol=1e-14
        @test reconstruct_equilibrium!(bc,dc,context).valid
    end
    # the EOS table's chi500 (experimental, warned) and the NLTE EOS
    c=_dc_config(dir,path,kind;geometry=Dict{String,Any}("chi500"=>"eos_table"),tag="e_$kind")
    be,_,_=@test_logs (:warn,r"EXPERIMENTAL") match_mode=:any _dc_prepare(c,eos,context)
    @test be.provenance["chi500_source"]=="eos_table_experimental"
end

@testset "Density backend: the submission preflight's verdicts are the run's" begin
    nlte=get(ENV,"HSEMHS_NLTE_EOS_TABLE",DC_LTE_TABLE)
    mktempdir() do run_dir
        batch=joinpath(@__DIR__,"..","scripts","run_slurm_inversion.sbatch")
        write(joinpath(run_dir,"lines.list"),"fixture\n"); symlink(nlte,joinpath(run_dir,"eos_table.h5"))
        for kind in (:log10tau500,:log10m,:z_m)
            _dc_input(run_dir,tab,kind,"atm_$kind.h5";nx,ny,maps=Dict{String,Any}("zr"=>permutedims(zr,(2,1)),"bad"=>ones(nx,ny),
                "m1"=>permutedims(m1,(2,1)),"negative"=>fill(-1.0,ny,nx)))
            h5open(f->(f["short"]=ones(2,ny,nx)),joinpath(run_dir,"atm_$kind.h5"),"r+")
        end
        config_path=joinpath(run_dir,"run.toml")
        function verdicts(kind;geometry="",datasets="",density="",eos_model="nlte",rho="rho",ne="ne",reference="prescribed")
            coordinate,key,name,_,_=_DC_AXES[kind]
            write(config_path,"""
            mode = "forward"
            [inputs]
            initial_atmosphere_file = "atm_$kind.h5"
            [outputs]
            synthesis_file = "outputs/synthesis.h5"
            atmosphere_file = "outputs/atmosphere.h5"
            [equilibrium]
            eos_model = "$eos_model"
            eos_table_file = "eos_table.h5"
            [density]
            reference = "$reference"
            $density
            [density.geometry]
            $geometry
            [electron_density]
            source = "prescribed"
            [atmosphere]
            vertical_coordinate = "$coordinate"
            [atmosphere.datasets]
            $key = "$name"
            x_m = "x_m"
            y_m = "y_m"
            temperature = "temperature"
            vx = "vx"
            vy = "vy"
            vz = "vz"
            rho = "$rho"
            ne = "$ne"
            $datasets
            [physics]
            redistribution = "non_prd"
            [[lines]]
            name = "fe6302"
            start_angstrom = 6301.4
            step_angstrom = 0.1
            count = 3
            normalization = 1.0
            [[lines.sources]]
            mode = "kurucz_lte"
            linelist_file = "lines.list"
            """)
            verdict(f)=try f(); "accepted" catch e; e isa InterruptException && rethrow(); sprint(showerror,e) end
            runtime=verdict(()->cd(()->read_inversion_inputs(load_config(config_path)),run_dir))
            preflight=verdict(()->withenv("FFNO_SBATCH_ARGUMENTS"=>"--time=00:10:00") do
                run_submission_preflight(config_path,"",run_dir,batch;io=devnull)
            end)
            runtime==preflight || @info "verdicts differ" kind geometry datasets density runtime preflight
            @test runtime==preflight
            runtime
        end
        for kind in (:log10tau500,:log10m,:z_m)
            @test verdicts(kind)=="accepted"
            @test occursin("Wittmann's own electron pressure",verdicts(kind;eos_model="lte"))
            @test occursin("remove datasets.rho",verdicts(kind;reference="hse"))          # the reference comes from HSEMHS
            @test verdicts(kind;density="correction = \"delta_logrho\"")=="accepted"   # a forward run: q = 0, no control
            @test occursin("HDF5 dataset not found: missing (electron density)",verdicts(kind;ne="missing"))
            @test occursin("has shape",verdicts(kind;rho="short"))
            if kind===:z_m
                @test occursin("on a z axis",verdicts(kind;geometry="anchor = \"tau_unity\""))
            else
                @test verdicts(kind;datasets="z_reference_m = \"zr\"")=="accepted"
                @test occursin("covers (x, y)",verdicts(kind;datasets="z_reference_m = \"bad\""))
                @test occursin("lies outside",verdicts(kind;geometry="anchor = \"native_level\"\nanchor_value = 50.0"))
                @test verdicts(kind;geometry="anchor = \"tau_unity\"")=="accepted"
            end
            if kind!==:log10m
                @test verdicts(kind;datasets="top_column_mass = \"m1\"")=="accepted"
                @test occursin("must be positive",verdicts(kind;datasets="top_column_mass = \"negative\""))
                @test occursin("was removed",verdicts(kind;geometry="top_column_mass = \"hydrostatic\""))
            end
        end
    end
end
end
end
