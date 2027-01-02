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
end
else
    @info "HSEMHS EOS table not found; skipping the reference-density tests" RD_TABLE
end
