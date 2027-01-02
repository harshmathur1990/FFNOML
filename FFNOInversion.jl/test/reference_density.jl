using Test, FFNOInversion, LinearAlgebra, Random
import HSEMHS
import WittBifrostEOS
import Muspel

# A density correction relative to an HSE reference (src/ReferenceDensity.jl): the zero-correction regression (q = 0: the
# state, tangent and adjoint of the HSEMHS backend, bitwise), the joint (T, q) tangent against finite differences and
# its adjoint, rejected trials, no accumulation, and the frozen boundary values kept for a restart.

const RD_TABLE=get(ENV,"HSEMHS_EOS_TABLE","")

if isfile(RD_TABLE)
const RDF=FFNOInversion
rd_context=initialize_parallel(options=ParallelOptions(threads_per_rank=Threads.nthreads()))

function rd_atmosphere(kind;nx=3,ny=2)
    nz=24; axis=kind===:z_m ? collect(range(1.5e6,-4.0e5;length=nz)) : collect(range(-6.0,1.2;length=nz))
    grid=Grid3D(VerticalAxis(kind,axis),4.0e4 .* collect(0:nx-1),4.0e4 .* collect(0:ny-1))
    T=[(kind===:z_m ? 6000.0+1500.0*tanh(axis[k]/4.0e5) : 4600.0+1500.0*exp10(min(axis[k],0.5)/2))+20.0*i-15.0*j
        for k in 1:nz,i in 1:nx,j in 1:ny]
    shape=(nz,nx,ny)
    Atmosphere3D(grid,T,fill(400.0,shape),fill(-300.0,shape),fill(200.0,shape),fill(800.0,shape);
        z=kind===:z_m ? repeat(reshape(axis,:,1,1),1,nx,ny) : nothing)
end
rd_mode(kind)=kind===:z_m ? :column_hse_z : kind===:log10m ? :column_hse_logm : :column_hse_ltau
rd_column(kind;align="none")=kind===:z_m ? HSEMHS.ColumnZOptions(anchor=:bottom,P_ref=1.2e4) :
    kind===:log10m ? HSEMHS.ColumnMassOptions() : HSEMHS.ColumnTauOptions(;align)
rd_hsemhs(kind;align="none")=EquilibriumConfig("HSEMHS",:column_hse,rd_mode(kind),274.0,RD_TABLE,:reject_trial,rd_column(kind;align),nothing)
"""The `[density]` configuration of an HSE reference with a correction (what the parser builds)."""
function rd_config(kind;align="none",anchor=kind===:z_m ? :none : :total_pressure,chi500=:eos_table)
    dc=RDF.DensityConfig(:hse,:delta_logrho,:eos,anchor,nothing,"test",:none,"none",chi500,kind===:log10m ? :axis : :initial,
        "",:python,1,nothing,nothing,rd_hsemhs(kind;align))
    dmode=kind===:z_m ? :density_z : kind===:log10m ? :density_logm : :density_ltau
    EquilibriumConfig("density",:density,dmode,274.0,RD_TABLE,:abort,nothing,nothing,"lte",:median,false,:median,dc)
end
rd_fields(a)=(pgas=copy(a.pgas),rho=copy(a.rho),ne=copy(a.ne),z=copy(a.z),chi500=copy(a.chi500),logtau500=copy(a.logtau500))
rd_q(a)=[0.06*sin(0.37k+0.9x-0.6y) for k in axes(a.temperature,1),x in axes(a.temperature,2),y in axes(a.temperature,3)]

# a two-level population model whose populations depend on ρ (as the FFNO's do through log10 ρ), with its exact VJP
struct RDTwoLevel{T<:AbstractFloat} <: AbstractPopulationModel
    scale::T
end
_rd_rho_factor(a)=(a.rho./1e-4).^0.2
function FFNOInversion.predict_populations!(out,model::RDTwoLevel,atmosphere::Atmosphere3D,cache=nothing)
    f=_rd_rho_factor(atmosphere)
    @views out[:,:,:,1].=model.scale.*atmosphere.temperature./5000 .* f
    @views out[:,:,:,2].=0.1model.scale.*atmosphere.temperature./5000 .* f
    out
end
function FFNOInversion.population_vjp!(feature_bar,z_bar,model::RDTwoLevel,atmosphere,population_bar)
    fill!(feature_bar,0); fill!(z_bar,0)
    f=_rd_rho_factor(atmosphere); pb=population_bar[:,:,:,1].+0.1population_bar[:,:,:,2]
    @views feature_bar[1,:,:,:].=model.scale/5000 .* f .* pb
    @views feature_bar[6,:,:,:].=0.2log(10) .* model.scale .* atmosphere.temperature./5000 .* f .* pb
    feature_bar,z_bar
end

mktempdir() do dir
eos=WittmannEOS(WittBifrostEOS.build_libwitt(dir),joinpath(@__DIR__,"..","..","scripts","pf_Kurucz.input"))

@testset "HSE reference density: q = 0 is the HSEMHS backend, bitwise ($kind, align $align)" for (kind,align) in
        ((:log10tau500,"none"),(:log10tau500,"ptot"),(:log10m,"none"),(:z_m,"none"))
    # the HSEMHS backend alone
    hd=distribute_atmosphere(Float64,rd_atmosphere(kind),rd_context)
    h=prepare_equilibrium(rd_hsemhs(kind;align),hd,rd_context;synthesis_eos=eos); set_equilibrium_record!(h,true)
    @test reconstruct_equilibrium!(h,hd,rd_context).valid; ref=rd_fields(hd.local_atmosphere)
    # the reference-density backend with q = 0
    a=rd_atmosphere(kind); a.delta_logrho=zeros(size(a.temperature))
    d=distribute_atmosphere(Float64,a,rd_context)
    b=prepare_equilibrium(rd_config(kind;align),d,rd_context;synthesis_eos=eos)
    @test b isa RDF.ReferenceDensityBackend && b.kind===:hse
    set_equilibrium_record!(b,true); @test reconstruct_equilibrium!(b,d,rd_context).valid
    @test rd_fields(d.local_atmosphere)==ref
    # the tangent in T (δq = 0) and the adjoint: HSEMHS's, bitwise
    ha=hd.local_atmosphere; la=d.local_atmosphere
    dT=[0.01*la.temperature[k,x,y]*sin(0.41k+1.3x-0.7y) for k in axes(la.temperature,1),x in axes(la.temperature,2),y in axes(la.temperature,3)]
    th=AtmosphereCotangent(ha); th.temperature.=dT; equilibrium_jvp!(th,h,hd,rd_context)
    tb=AtmosphereCotangent(la); tb.temperature.=dT; equilibrium_jvp!(tb,b,d,rd_context)
    @test all(getfield(tb,n)==getfield(th,n) for n in (:pgas,:rho,:ne,:z,:chi500))
    rng=MersenneTwister(3); bars=Dict(n=>randn(rng,size(dT)) for n in (:pgas,:rho,:ne,:z,:chi500))
    bh=AtmosphereCotangent(ha); bb=AtmosphereCotangent(la)
    for (n,v) in bars; getfield(bh,n).=v; getfield(bb,n).=v; end
    equilibrium_vjp!(bh,h,hd,rd_context); equilibrium_vjp!(bb,b,d,rd_context)
    @test bb.temperature==bh.temperature && any(!iszero,bb.delta_logrho)
    close_equilibrium!(h); close_equilibrium!(b)
end

@testset "HSE reference density: an inclined main view on z (mu = 0.5), q = 0 is the HSEMHS backend, bitwise" begin
    view=ViewGeometry(mu=0.5,azimuth_deg=30.0,geometry=:inclined)
    hd=distribute_atmosphere(Float64,rd_atmosphere(:z_m),rd_context)
    h=prepare_equilibrium(rd_hsemhs(:z_m),hd,rd_context;synthesis_eos=eos,view)
    @test reconstruct_equilibrium!(h,hd,rd_context).valid; ref=rd_fields(hd.local_atmosphere)
    a=rd_atmosphere(:z_m); a.delta_logrho=zeros(size(a.temperature)); d=distribute_atmosphere(Float64,a,rd_context)
    b=prepare_equilibrium(rd_config(:z_m),d,rd_context;synthesis_eos=eos,view)
    @test reconstruct_equilibrium!(b,d,rd_context).valid
    @test rd_fields(d.local_atmosphere)==ref                              # log τ₅₀₀ along the main view's rays too
    # the vertical view gives another log τ: the view did reach HSEMHS
    hv=distribute_atmosphere(Float64,rd_atmosphere(:z_m),rd_context); v=prepare_equilibrium(rd_hsemhs(:z_m),hv,rd_context;synthesis_eos=eos)
    @test reconstruct_equilibrium!(v,hv,rd_context).valid && hv.local_atmosphere.logtau500!=ref.logtau500
    close_equilibrium!(h); close_equilibrium!(b); close_equilibrium!(v)
    # q ≠ 0, varying horizontally: the log τ₅₀₀ correction runs along HSEMHS's slanted rays. With the EOS table's χ₅₀₀ the
    # reference's and the pipelines' χ agree, so log τ₅₀₀ is, to the inverse EOS's accuracy, that of the rays through the
    # final χ₅₀₀; a vertical correction would not be
    a=rd_atmosphere(:z_m); a.delta_logrho=rd_q(a); d=distribute_atmosphere(Float64,a,rd_context)
    b=prepare_equilibrium(rd_config(:z_m),d,rd_context;synthesis_eos=eos,view)
    @test b.ray!==nothing && occursin("slanted rays",b.provenance["logtau500_correction"])
    attributes=RDF.density_output_attributes(b.provenance)                  # the HDF5 output says so too
    @test occursin("slanted rays",attributes["density_logtau500_correction"]) && occursin("slanted rays",attributes["density_mu_convention"])
    @test occursin("vertical columns",attributes["density_mu_convention"])
    # a restart keeps the composite's conventions and takes the checkpoint's boundary values
    convention=b.provenance["mu_convention"]; correction=b.provenance["logtau500_correction"]
    @test restore_equilibrium_run_state!(b,equilibrium_run_state(b),d,rd_context)
    @test b.provenance["mu_convention"]==convention && b.provenance["logtau500_correction"]==correction
    @test occursin("checkpoint",b.provenance["boundary_values_source"]) && startswith(b.provenance["density_reference"],"hse")
    @test reconstruct_equilibrium!(b,d,rd_context).valid
    la=d.local_atmosphere; ws=b.reference.workspace
    ray(chi)=(c=permutedims(chi,(1,3,2)); t=similar(c); zt=zeros(size(c,2),size(c,3)); tt=zeros(UInt8,size(zt));
        HSEMHS.inclined_tau!(t,zt,tt,ws.par,c,ws.axis,ws.dx,ws.dy,ws.view.mu,HSEMHS.slant(ws.view);top=ws.column.tau_top,
            H_max=ws.column.H_max); log10.(permutedims(t,(1,3,2))))
    direct=ray(la.chi500); h=b.reference_distributed.local_atmosphere
    vc=RDF.logtau500!(zeros(size(la.z)),b.corrected.vertical); vb=RDF.logtau500!(zeros(size(la.z)),b.base.vertical)
    vertical=h.logtau500 .+ (vc .- vb)
    err=maximum(abs.(la.logtau500 .- direct)); verr=maximum(abs.(vertical .- direct))
    @info "inclined view, q ≠ 0: log τ₅₀₀ against the rays through the final χ₅₀₀ [dex]" slanted_correction=err vertical_correction=verr
    @test err<1e-6 && verr>100err
    close_equilibrium!(b)
end

@testset "HSE reference density: folded combined heights are detected and rejected" begin
    @test RDF._folded_columns(reshape([3.0,2.0,1.0,3.0,1.0,2.0],3,2,1))==1
    a=rd_atmosphere(:log10tau500); a.delta_logrho=zeros(size(a.temperature)); d=distribute_atmosphere(Float64,a,rd_context)
    b=prepare_equilibrium(rd_config(:log10tau500),d,rd_context;synthesis_eos=eos)
    @test reconstruct_equilibrium!(b,d,rd_context).valid
    # layer thicknesses 80, 10 and 100 km (reference, corrected, uncorrected) at one level of one column: −10 km combined
    h=b.reference_distributed.local_atmosphere.z; c=b.corrected_distributed.local_atmosphere.z; r=b.base_distributed.local_atmosphere.z
    k=10; h[k,1,1]=h[k-1,1,1]-8e4; c[k,1,1]=c[k-1,1,1]-1e4; r[k,1,1]=r[k-1,1,1]-1e5
    @test RDF._combine_reference_state!(b,d.local_atmosphere)==1
    @test equilibrium_rejects_trial(b,EquilibriumOutcome(false,:folded_column,:density,:column_hse_ltau,0,0.0,String[],nothing))
    @test reconstruct_equilibrium!(b,d,rd_context).valid                  # recomputed: a height grid again
    close_equilibrium!(b)
end

"""The joint (T, q) tangent against central differences of reconstruct_equilibrium! and the dot test."""
function rd_check(b,d;h=1e-4,rng=MersenneTwister(7))
    a=d.local_atmosphere; T0=copy(a.temperature); q0=copy(a.delta_logrho)
    dT=[0.01*T0[k,x,y]*sin(0.41k+1.3x-0.7y) for k in axes(T0,1),x in axes(T0,2),y in axes(T0,3)]
    dq=[0.05*cos(0.3k+x-0.5y) for k in axes(T0,1),x in axes(T0,2),y in axes(T0,3)]
    at(e)=(copyto!(a.temperature,T0.+e.*dT); copyto!(a.delta_logrho,q0.+e.*dq); @test reconstruct_equilibrium!(b,d,rd_context).valid; rd_fields(a))
    plus=at(h); minus=at(-h); at(0.0)
    t=AtmosphereCotangent(a); t.temperature.=dT; t.delta_logrho.=dq; equilibrium_jvp!(t,b,d,rd_context)
    err=Dict(n=>begin fd=(getfield(plus,n).-getfield(minus,n))./(2h)
        all(iszero,fd) ? (all(iszero,getfield(t,n)) ? 0.0 : Inf) : norm(getfield(t,n).-fd)/norm(fd) end for n in (:pgas,:rho,:ne,:z,:chi500))
    bar=AtmosphereCotangent(a)
    for n in (:pgas,:rho,:ne,:chi500); getfield(bar,n).=randn(rng,size(T0))./getfield(a,n); end
    bar.z.=randn(rng,size(T0))./1e5
    equilibrium_vjp!(bar,b,d,rd_context)
    lhs=sum(dot(getfield(t,n),getfield(bar,n)) for n in (:pgas,:rho,:ne,:z,:chi500)); rhs=dot(dT,bar.temperature)+dot(dq,bar.delta_logrho)
    err,abs(lhs-rhs)/max(abs(lhs),abs(rhs))
end

@testset "HSE reference density: exact tangent and adjoint in (T, q) ($kind, $name)" for (kind,name,opts) in (
        (:log10tau500,"total pressure",(;)),(:log10tau500,"native level",(;anchor=:native_level)),
        (:log10tau500,"continuum chi500",(;chi500=:continuum)),(:log10m,"total pressure",(;)),(:z_m,"grid",(;)))
    a=rd_atmosphere(kind); a.delta_logrho=rd_q(a)
    d=distribute_atmosphere(Float64,a,rd_context)
    b=prepare_equilibrium(rd_config(kind;opts...),d,rd_context;synthesis_eos=eos); set_equilibrium_record!(b,true)
    @test reconstruct_equilibrium!(b,d,rd_context).valid
    la=d.local_atmosphere
    # ρ = ρ_ref 10^q with ρ_ref the reference's, and the corrected state differs from it
    @test la.rho==b.corrected_distributed.local_atmosphere.rho
    @test isapprox(la.rho,b.reference_distributed.local_atmosphere.rho .* exp10.(la.delta_logrho);rtol=1e-14)
    err,dot_err=rd_check(b,d)
    @info "HSE reference density derivatives ($kind, $name)" fd_rel=err dot_rel=dot_err
    @test all(<(1e-6),values(err)) && dot_err<1e-9
    kind===:z_m && @test la.z==b.reference_distributed.local_atmosphere.z           # z mode: the grid
    close_equilibrium!(b)
end

@testset "HSE reference density: no allocation beyond HSEMHS's and the pipelines' ($kind)" for kind in (:log10tau500,:z_m)
    a=rd_atmosphere(kind); a.delta_logrho=rd_q(a); d=distribute_atmosphere(Float64,a,rd_context)
    b=prepare_equilibrium(rd_config(kind),d,rd_context;synthesis_eos=eos); set_equilibrium_record!(b,true)
    @test reconstruct_equilibrium!(b,d,rd_context).valid
    la=d.local_atmosphere; t=AtmosphereCotangent(la); t.temperature.=0.01 .* la.temperature; t.delta_logrho.=0.01
    bar=AtmosphereCotangent(la); bar.pgas.=1 ./la.pgas; bar.chi500.=1 ./la.chi500; bar.z.=1e-5; bar.rho.=1 ./la.rho; bar.ne.=1 ./la.ne
    bytes(f)=(f(); f(); minimum(@allocated(f()) for _ in 1:3))
    combine=bytes(()->RDF._combine_reference_state!(b,la))
    jvp=bytes(()->equilibrium_jvp!(t,b,d,rd_context)); vjp=bytes(()->equilibrium_vjp!(bar,b,d,rd_context))
    # the parts: HSEMHS's tangent and adjoint and the two pipelines', each on its own view
    h=b.reference; hd=b.reference_distributed; ht=RDF._alias_inputs!(b.href,t)
    hjvp=bytes(()->equilibrium_jvp!(ht,h,hd,rd_context)); hvjp=bytes(()->equilibrium_vjp!(RDF._alias_inputs!(b.href,bar),h,hd,rd_context))
    cjvp=bytes(()->equilibrium_jvp!(RDF._alias_inputs!(b.cref,t),b.corrected,b.corrected_distributed,rd_context))
    bjvp=bytes(()->equilibrium_jvp!(RDF._alias_inputs!(b.bref,t),b.base,b.base_distributed,rd_context))
    @info "reference density bytes per call after warm-up ($kind)" threads=Threads.nthreads() combine jvp vjp hsemhs_jvp=hjvp hsemhs_vjp=hvjp pipelines_jvp=cjvp+bjvp
    @test combine==0
    @test jvp<=hjvp+cjvp+bjvp+4096 && vjp<=hvjp+2*(cjvp+bjvp)+4096
    close_equilibrium!(b)
end

@testset "HSE reference density: rejected trials, no accumulation, restart state ($kind)" for kind in (:log10tau500,:log10m)
    a=rd_atmosphere(kind); a.delta_logrho=rd_q(a)
    d=distribute_atmosphere(Float64,a,rd_context)
    b=prepare_equilibrium(rd_config(kind),d,rd_context;synthesis_eos=eos)
    la=d.local_atmosphere; q0=copy(la.delta_logrho)
    @test reconstruct_equilibrium!(b,d,rd_context).valid; f0=rd_fields(la)
    la.delta_logrho.+=0.2; @test reconstruct_equilibrium!(b,d,rd_context).valid; @test rd_fields(la)!=f0
    copyto!(la.delta_logrho,q0); @test reconstruct_equilibrium!(b,d,rd_context).valid; @test rd_fields(la)==f0
    la.delta_logrho[3,2,1]=40.0
    bad=reconstruct_equilibrium!(b,d,rd_context); @test !bad.valid && equilibrium_rejects_trial(b,bad)
    copyto!(la.delta_logrho,q0); @test reconstruct_equilibrium!(b,d,rd_context).valid; @test rd_fields(la)==f0
    # the frozen boundary values: the base's, shared by the corrected pipeline, back from a checkpoint's state
    state=equilibrium_run_state(b); @test state.kind===:density_backend
    a2=rd_atmosphere(kind); a2.temperature.*=1.02; a2.delta_logrho=rd_q(a2)
    d2=distribute_atmosphere(Float64,a2,rd_context); b2=prepare_equilibrium(rd_config(kind),d2,rd_context;synthesis_eos=eos)
    @test !isequal(equilibrium_run_state(b2),state)
    @test restore_equilibrium_run_state!(b2,state,d2,rd_context)
    @test isequal(equilibrium_run_state(b2),state) && isequal(equilibrium_run_state(b2.corrected),state)
    copyto!(d2.local_atmosphere.temperature,la.temperature); copyto!(d2.local_atmosphere.delta_logrho,q0)
    @test reconstruct_equilibrium!(b2,d2,rd_context).valid; @test rd_fields(d2.local_atmosphere)==f0
    close_equilibrium!(b); close_equilibrium!(b2)
end

@testset "MHS reference density: q = 0 is the MHS backend, bitwise; (T, B, q) derivatives" begin
    nz,nx,ny=28,6,4; axis=collect(range(-7.0,1.4;length=nz))
    function matm(;q=false)
        grid=Grid3D(VerticalAxis(:log10tau500,axis),4.8e4 .*collect(0:nx-1),4.8e4 .*collect(0:ny-1))
        T=[4500.0+1500.0*exp10(min(axis[k],0.5)/2)+30.0*sin(2pi*i/nx)+12.0*cos(2pi*j/ny) for k in 1:nz,i in 1:nx,j in 1:ny]
        T.*=1 .+1e-3.*randn(MersenneTwister(3),nz,nx,ny)
        B=MagneticField3D([1e-2*cos(2pi*i/nx) for k in 1:nz,i in 1:nx,j in 1:ny],[5e-3*sin(2pi*j/ny) for k in 1:nz,i in 1:nx,j in 1:ny],
            [2e-2*(1+0.3*cos(2pi*i/nx)*sin(2pi*j/ny)) for k in 1:nz,i in 1:nx,j in 1:ny])
        a=Atmosphere3D(grid,T,zeros(nz,nx,ny),zeros(nz,nx,ny),zeros(nz,nx,ny),zeros(nz,nx,ny);magnetic_field=B)
        a.delta_logrho=q ? rd_q(a) : zeros(nz,nx,ny); a
    end
    mcfg=RDF._equilibrium_config(Dict{String,Any}("backend"=>"HSEMHS","model"=>"mhs","eos_table_file"=>RD_TABLE,
        "column_ltau"=>Dict("align"=>"none"),"poisson"=>Dict{String,Any}("logtau_cut"=>-3.0,"max_steps"=>60)),:log10tau500,"/")
    dc=RDF.DensityConfig(:mhs,:delta_logrho,:eos,:total_pressure,nothing,"test",:none,"none",:eos_table,:initial,"",:python,1,
        nothing,nothing,mcfg)
    dcfg=EquilibriumConfig("density",:density,:density_ltau,274.0,RD_TABLE,:abort,nothing,nothing,"lte",:median,false,:median,dc)
    # q = 0 against the MHS backend alone
    a0=matm(); hd=distribute_atmosphere(Float64,Atmosphere3D(a0.grid,copy(a0.temperature),a0.vx,a0.vy,a0.vz,a0.vturb;
        magnetic_field=MagneticField3D(copy(a0.magnetic_field.Bx),copy(a0.magnetic_field.By),copy(a0.magnetic_field.Bz))),rd_context)
    h=prepare_equilibrium(mcfg,hd,rd_context;synthesis_eos=eos); set_equilibrium_record!(h,true)
    @test reconstruct_equilibrium!(h,hd,rd_context).valid; ref=rd_fields(hd.local_atmosphere)
    d=distribute_atmosphere(Float64,a0,rd_context); b=prepare_equilibrium(dcfg,d,rd_context;synthesis_eos=eos)
    @test b.kind===:mhs; set_equilibrium_record!(b,true)
    @test reconstruct_equilibrium!(b,d,rd_context).valid && rd_fields(d.local_atmosphere)==ref
    la=d.local_atmosphere; ha=hd.local_atmosphere
    dT=[0.01*la.temperature[k,x,y]*sin(0.41k+1.3x-0.7y) for k in 1:nz,x in 1:nx,y in 1:ny]; dB=0.001 .* sin.(reshape(1:nz*nx*ny,nz,nx,ny))
    th=AtmosphereCotangent(ha); th.temperature.=dT; th.magnetic_field.Bz.=dB; equilibrium_jvp!(th,h,hd,rd_context)
    tb=AtmosphereCotangent(la); tb.temperature.=dT; tb.magnetic_field.Bz.=dB; equilibrium_jvp!(tb,b,d,rd_context)
    @test all(getfield(tb,n)==getfield(th,n) for n in (:pgas,:rho,:ne,:z,:chi500))
    bh=AtmosphereCotangent(ha); bb=AtmosphereCotangent(la); rng=MersenneTwister(5)
    for n in (:pgas,:rho,:ne,:z,:chi500); v=randn(rng,nz,nx,ny); getfield(bh,n).=v; getfield(bb,n).=v; end
    equilibrium_vjp!(bh,h,hd,rd_context); equilibrium_vjp!(bb,b,d,rd_context)
    @test bb.temperature==bh.temperature && bb.magnetic_field.Bz==bh.magnetic_field.Bz
    close_equilibrium!(h); close_equilibrium!(b)
    # q ≠ 0: the joint (T, q) tangent against finite differences and its adjoint
    d=distribute_atmosphere(Float64,matm(q=true),rd_context); b=prepare_equilibrium(dcfg,d,rd_context;synthesis_eos=eos)
    set_equilibrium_record!(b,true); @test reconstruct_equilibrium!(b,d,rd_context).valid
    err,dot_err=rd_check(b,d)
    @info "MHS reference density derivatives" fd_rel=err dot_rel=dot_err
    # the Poisson solve is converged to its tolerance: HSEMHS's own MHS tangent and adjoint agree to ~2e-8
    @test all(<(1e-5),values(err)) && dot_err<1e-7
    close_equilibrium!(b)
end

# the objective and its gradient through the whole forward model: q = 0 is the HSE inversion's
function rd_model(distributed,backend)
    nz=size(distributed.local_atmosphere.temperature,1); wavelength=collect(range(656.245e-9,656.315e-9,length=5))
    ws=HybridForwardWorkspace(Float64,distributed,wavelength,StokesSet(:I),Dict(:H=>2))
    synth=MixedIntensitySynthesizer([OpacityContributor(TabulatedOpacityModel(fill(2e-5,nz,5),fill(2e8,nz,5))),
        OpacityContributor(FFNOTransition(:H,656.28e-9,1,2,0.64,1.6735575e-27,1e8),ws.populations[:H])])
    pops=CompositeDistributedPopulationModel(Dict(:H=>LocalDistributedPopulationModel(RDTwoLevel(1e12),2)))
    HybridForwardModel(pops,NonPRD(),synth,IdentityObservation(),backend,CapabilityManifest()),ws,wavelength
end

@testset "HSE reference density: objective and gradient at q = 0 are the HSE inversion's ($kind)" for kind in (:log10tau500,:z_m)
    nodes=kind===:z_m ? [1.0e6,0.0] : [-4.0,0.5]
    tspec=ControlMapSpec(:temperature,NodeField(reshape([5200.0,6000.0],2,1,1),nodes,kind);lower=3500.0,upper=9000.0,scale=1000.0)
    reg=RegularizationSpec(vertical=VerticalRegularizationSpec((1,0,0,0,0,0,1),1e-5,ntuple(_->1.0,7);length_scale_m=kind===:z_m ? 1e5 : nothing),
        horizontal=Dict(:temperature=>1e-6),scales=Dict(:temperature=>1000.0,:pgas_boundary=>1.0),horizontal_order=1)
    # the HSE inversion
    hd=distribute_atmosphere(Float64,rd_atmosphere(kind),rd_context)
    h=prepare_equilibrium(rd_hsemhs(kind),hd,rd_context;synthesis_eos=eos)
    hm,hws,wavelength=rd_model(hd,h)
    data=forward!(hws,hm,hd,rd_context).spectrum.data
    obs=ObservationCube(SpectralCube(data.*(1 .+ 0.01 .* reshape(sin.(1:length(data)),size(data))),wavelength,StokesSet(:I)),
        fill(maximum(abs,data)*1e-3,size(data)),ones(size(data)))
    hl=ControlMapLayout(tspec)
    hp=DistributedInversionProblem(hm,hws,hd,obs,reg,4.0e4,4.0e4,rd_context;control_layout=hl,reference_id="rd-h-$kind")
    # the same with the reference density and a zero correction
    a=rd_atmosphere(kind); a.delta_logrho=zeros(size(a.temperature)); d=distribute_atmosphere(Float64,a,rd_context)
    b=prepare_equilibrium(rd_config(kind),d,rd_context;synthesis_eos=eos)
    bm,bws,_=rd_model(d,b)
    bl=ControlMapLayout([tspec,ControlMapSpec(:delta_logrho,NodeField(zeros(2,1,1),nodes,kind);lower=-1.0,upper=1.0,scale=0.1)])
    bp=DistributedInversionProblem(bm,bws,d,obs,reg,4.0e4,4.0e4,rd_context;control_layout=bl,reference_id="rd-b-$kind")
    ph=initial_parameters(hl).+[150.0,-100.0]; pb=vcat(ph,zeros(2))
    jh=evaluate_objective!(hp,hl,ph,rd_context).components.total; jb=evaluate_objective!(bp,bl,pb,rd_context).components.total
    gh=objective_gradient!(HybridAdjointObjectiveGradient(),hp,hl,ph,rd_context).gradient
    gb=objective_gradient!(HybridAdjointObjectiveGradient(),bp,bl,pb,rd_context).gradient
    oracle=objective_gradient!(FiniteDifferenceObjectiveGradient(step=1e-5),bp,bl,pb,rd_context).gradient
    @info "q = 0 against the HSE inversion ($kind)" jh jb temperature_gradient_rel=norm(gb[1:2]-gh)/norm(gh) q_vs_fd=norm(gb[3:4]-oracle[3:4])/norm(oracle[3:4])
    @test jb==jh                                              # the same objective, bitwise
    @test gb[1:2]==gh                                         # the same temperature gradient, bitwise
    @test norm(oracle[3:4])>0 && norm(gb[3:4]-oracle[3:4])<=1e-5*norm(oracle[3:4])
    close_equilibrium!(h); close_equilibrium!(b)
end
end
else
    @info "HSEMHS EOS table not found; skipping the reference-density tests" RD_TABLE
end
