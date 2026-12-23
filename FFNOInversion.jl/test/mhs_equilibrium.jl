using Test, FFNOInversion, Random, LinearAlgebra
import HSEMHS
# model = "mhs" through the HSEMHS backend: the [equilibrium.poisson] options, the Poisson solve on log τ (vertical and
# along an inclined main view), the column HSE of a globally zero field (README rule 2), non-convergence, and the
# adjoint against central differences.

const MHS_EOS_TABLE=get(ENV,"HSEMHS_EOS_TABLE","")

@testset "MHS: [equilibrium.poisson]" begin
    raw(model;kw...)=Dict{String,Any}("backend"=>"HSEMHS","model"=>model,"eos_table_file"=>"t.h5",(String(k)=>v for (k,v) in kw)...)
    c=FFNOInversion._equilibrium_config(raw("mhs";poisson=Dict("logtau_cut"=>-3.5,"max_steps"=>40,"precond"=>"Block")),:log10tau500,"/r")
    @test c.mode===:mhs_poisson_ltau && c.poisson isa HSEMHS.PoissonTauOptions && c.poisson.logtau_cut==-3.5
    @test c.layer_scales===:initial && FFNOInversion._equilibrium_config(raw("mhs";poisson=Dict("layer_scales"=>"Median")),
        :log10tau500,"/r").layer_scales===:median
    @test_throws "layer_scales must be" FFNOInversion._equilibrium_config(raw("mhs";poisson=Dict("layer_scales"=>"first")),:log10tau500,"/r")
    @test c.poisson.max_steps==40 && c.poisson.precond===:block && c.poisson.polish==3 && !c.warm_start
    c=FFNOInversion._equilibrium_config(raw("mhs";poisson=Dict("logm_cut"=>-1.0,"polish"=>5,"warm_start"=>true)),:log10m,"/r")
    @test c.mode===:mhs_poisson_logm && c.poisson isa HSEMHS.PoissonMassOptions && c.poisson.opts.logtau_cut==-1.0 && c.poisson.opts.polish==5 && c.warm_start
    c=FFNOInversion._equilibrium_config(raw("mhs";column_z=Dict("P_ref_pa"=>0.3,"anchor"=>"top"),poisson=Dict("z_cut_m"=>8e5)),:z_m,"/r")
    @test c.mode===:mhs_poisson_z && c.poisson isa HSEMHS.PoissonZOptions && c.poisson.z_cut_m==8e5
    @test FFNOInversion._equilibrium_config(raw("mhs"),:log10tau500,"/r").poisson.polish==3        # the defaults
    @test_throws ArgumentError FFNOInversion._equilibrium_config(raw("mhs";poisson=Dict("z_cut_m"=>1e6)),:log10tau500,"/r")
    @test_throws ArgumentError FFNOInversion._equilibrium_config(raw("mhs";poisson=Dict("logtau_cut"=>-3.0)),:log10m,"/r")
    @test_throws ArgumentError FFNOInversion._equilibrium_config(raw("column_hse";poisson=Dict()),:log10tau500,"/r")
    @test_throws ArgumentError FFNOInversion._equilibrium_config(raw("mhs";column_z=Dict("P_ref_pa"=>0.3),
        poisson=Dict("warm_start"=>true)),:z_m,"/r")
end

if isfile(MHS_EOS_TABLE)
@testset "MHS: solves, the zero field, the adjoint" begin
    context=initialize_parallel(options=ParallelOptions(enabled=false,decomposition=:x_slabs,min_columns_per_rank=1,
        threads_per_rank=Threads.nthreads()))
    nz,nx,ny=28,8,6;axis=collect(range(-7.0,1.4;length=nz))
    function atmosphere(view=ViewGeometry();field=1.0)
        grid=Grid3D(VerticalAxis(:log10tau500,axis),4.8e4 .*collect(0:nx-1),4.8e4 .*collect(0:ny-1),view)
        T=[4500.0+1500.0*exp10(min(axis[k],0.5)/2)+30.0*sin(2pi*i/nx)+12.0*cos(2pi*j/ny) for k in 1:nz,i in 1:nx,j in 1:ny]
        # no two columns alike: the solve's layer medians have no derivative at a tie
        T.*=1 .+1e-3.*randn(MersenneTwister(3),nz,nx,ny)
        # Bz varies horizontally, so that the field carries a current (J x B is not zero)
        B=MagneticField3D(field.*[1e-2*cos(2pi*i/nx) for k in 1:nz,i in 1:nx,j in 1:ny],
            field.*[5e-3*sin(2pi*j/ny) for k in 1:nz,i in 1:nx,j in 1:ny],
            field.*[2e-2*(1+0.3*cos(2pi*i/nx)*sin(2pi*j/ny)) for k in 1:nz,i in 1:nx,j in 1:ny])
        Atmosphere3D(grid,T,zeros(nz,nx,ny),zeros(nz,nx,ny),zeros(nz,nx,ny),zeros(nz,nx,ny);magnetic_field=B)
    end
    config(;poisson=Dict{String,Any}())=FFNOInversion._equilibrium_config(Dict{String,Any}("backend"=>"HSEMHS","model"=>"mhs",
        "eos_table_file"=>MHS_EOS_TABLE,"column_ltau"=>Dict("align"=>"none"),"poisson"=>merge(Dict{String,Any}("logtau_cut"=>-3.0,
        "max_steps"=>60),poisson)),:log10tau500,"/")
    column=EquilibriumConfig("HSEMHS",:column_hse,:column_hse_ltau,274.,MHS_EOS_TABLE,:reject_trial,HSEMHS.ColumnTauOptions(align="none"),nothing)
    for view in (ViewGeometry(),ViewGeometry(0.7,180.0,:inclined))
        d=distribute_atmosphere(Float64,atmosphere(view),context)
        backend=prepare_equilibrium(config(),d,context;view)
        @test backend.column_workspace.mode===:column_hse_ltau && backend.workspace.view.mu==view.mu
        out=reconstruct_equilibrium!(backend,d,context)
        @test out.valid && out.effective_mode===:mhs_poisson_ltau && out.steps>0
        # the field changes the pressure below the cut
        mhs=copy(d.local_atmosphere.pgas)
        dc=distribute_atmosphere(Float64,atmosphere(view),context);cb=prepare_equilibrium(column,dc,context;view)
        reconstruct_equilibrium!(cb,dc,context); hse=copy(dc.local_atmosphere.pgas)
        @test maximum(abs.(log.(mhs[end-5:end,:,:]./hse[end-5:end,:,:])))>1e-4
        # a field zero everywhere: the column HSE, the same as the column backend's
        dz=distribute_atmosphere(Float64,atmosphere(view;field=0.0),context)
        out=reconstruct_equilibrium!(backend,dz,context)
        @test out.valid && out.effective_mode===:column_hse_ltau && any(occursin("zero everywhere",m) for m in out.messages)
        @test dz.local_atmosphere.pgas≈hse rtol=1e-12
        close_equilibrium!(cb); close_equilibrium!(backend)
    end
    # the layer scales of the weights: those of the initial atmosphere, whatever the later ones, or of each solve
    initial=config(); median_=config(;poisson=Dict{String,Any}("layer_scales"=>"median")); scales(b)=HSEMHS.layer_scales(b.workspace)
    d=distribute_atmosphere(Float64,atmosphere(),context);b=prepare_equilibrium(initial,d,context)
    @test d.local_atmosphere.pgas===nothing && b.provenance["poisson_layer_scales"]=="initial"
    dm=distribute_atmosphere(Float64,atmosphere(),context);bm=prepare_equilibrium(median_,dm,context)
    @test reconstruct_equilibrium!(b,d,context).valid && reconstruct_equilibrium!(bm,dm,context).valid
    s0=scales(bm); @test scales(b).H==s0.H && scales(b).dz==s0.dz && d.local_atmosphere.pgas==dm.local_atmosphere.pgas
    for q in (d,dm); q.local_atmosphere.temperature.*=1.05; end
    @test reconstruct_equilibrium!(b,d,context).valid && reconstruct_equilibrium!(bm,dm,context).valid
    @test scales(b).H==s0.H && scales(b).dz==s0.dz && scales(bm).H!=s0.H
    close_equilibrium!(b);close_equilibrium!(bm)
    # an initial atmosphere without a field has them too: they depend on its temperature
    d=distribute_atmosphere(Float64,atmosphere(;field=0.0),context);b=prepare_equilibrium(initial,d,context)
    d.local_atmosphere.magnetic_field.Bz.=atmosphere().magnetic_field.Bz
    @test reconstruct_equilibrium!(b,d,context).effective_mode===:mhs_poisson_ltau
    @test scales(b).H≈s0.H rtol=1e-8
    close_equilibrium!(b)
    # the adjoint of the Poisson solve (polish 3) against central differences of a functional of the outputs
    d=distribute_atmosphere(Float64,atmosphere(),context);backend=prepare_equilibrium(config(),d,context)
    set_equilibrium_record!(backend,true)
    rng=MersenneTwister(7);w=randn(rng,nz,nx,ny);wz=randn(rng,nz,nx,ny)
    functional(a)=sum(w.*log.(a.pgas))+sum(wz.*a.z)/1e5
    @test reconstruct_equilibrium!(backend,d,context).valid
    a=d.local_atmosphere;bar=FFNOInversion.AtmosphereCotangent(a)
    bar.pgas.=w./a.pgas;bar.z.=wz./1e5
    status=equilibrium_vjp!(bar,backend,d,context)
    @test status===:stationary
    dT=randn(rng,nz,nx,ny).*a.temperature.*1e-3;dB=randn(rng,nz,nx,ny).*1e-3
    predicted=sum(bar.temperature.*dT)+sum(bar.magnetic_field.Bx.*dB)
    T0=copy(a.temperature);B0=copy(a.magnetic_field.Bx);h=1e-3
    value(s)=(a.temperature.=T0.+s.*dT;a.magnetic_field.Bx.=B0.+s.*dB;
        reconstruct_equilibrium!(backend,d,context).valid || error("invalid");functional(a))
    fd=(value(h)-value(-h))/(2h)
    @test predicted≈fd rtol=1e-4
    # the tangent (matrix-free LM): the transpose of the adjoint at the same recorded solve
    @test FFNOInversion.supports_equilibrium_tangent(backend)
    a.temperature.=T0; a.magnetic_field.Bx.=B0; set_equilibrium_record!(backend,true)
    @test reconstruct_equilibrium!(backend,d,context).valid
    dir=FFNOInversion.AtmosphereCotangent(a); dir.temperature.=dT; dir.magnetic_field.Bx.=dB
    FFNOInversion.equilibrium_jvp!(dir,backend,d,context)
    bar=FFNOInversion.AtmosphereCotangent(a); bar.pgas.=w./a.pgas; bar.z.=wz./1e5
    equilibrium_vjp!(bar,backend,d,context)
    tangent=sum(w.*dir.pgas./a.pgas)+sum(wz.*dir.z)/1e5
    @test tangent≈sum(bar.temperature.*dT)+sum(bar.magnetic_field.Bx.*dB) rtol=1e-5
    @test tangent≈fd rtol=1e-4
    close_equilibrium!(backend)
end
else
    @info "HSEMHS EOS table not found; skipping the MHS equilibrium tests" MHS_EOS_TABLE
end
