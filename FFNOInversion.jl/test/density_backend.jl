using Test, FFNOInversion, LinearAlgebra, Random
import Muspel
import WittBifrostEOS
isdefined(Main,:SmoothMeshTestPopulations) || include("population_mesh_fixtures.jl")

# The prescribed-density equilibrium backend (src/DensityBackend.jl): preparation and reconstruction in each native
# coordinate, immutable ρ and nₑ references, no cumulative state across trials, rejected trials, exact tangent and adjoint,
# the stamp check, allocations, agreement with GivenAtmosphereBackend, and the anchors' invariants.

const DB=FFNOInversion
const DB_LTE_TABLE=get(ENV,"HSEMHS_EOS_TABLE","")
const DB_NLTE_TABLE=get(ENV,"HSEMHS_NLTE_EOS_TABLE","")

isdefined(Main,:density_test_atmosphere) || include("density_backend_atmospheres.jl")
_db_atmosphere(args...;kwargs...)=density_test_atmosphere(args...;kwargs...)

function _db_prepare(tab,eos,a;context=serial_context(),kwargs...)
    d=distribute_atmosphere(Float64,a,context)
    b=prepare_density_equilibrium(DensityBackendOptions(;eos_table=tab,kwargs...),d,context;synthesis_eos=eos)
    b,d,context
end

_db_fields(a)=(pgas=copy(a.pgas),rho=copy(a.rho),ne=copy(a.ne),chi500=copy(a.chi500),z=copy(a.z),logtau500=copy(a.logtau500))
_db_dT(T)=[0.01*T[k,x,y]*sin(0.41k+1.3x-0.7y) for k in axes(T,1),x in axes(T,2),y in axes(T,3)]
_db_rel(a,b)=norm(a.-b)/max(norm(b),1e-300)

"""Reconstruct at T, return copies of the fields (the backend's outcome must be valid)."""
function _db_at!(b,d,ctx,T)
    copyto!(d.local_atmosphere.temperature,T)
    o=reconstruct_equilibrium!(b,d,ctx); @test o.valid
    _db_fields(d.local_atmosphere)
end

"""Tangent against central differences of reconstruct_equilibrium! and the dot test; returns (fd errors, dot error)."""
function _db_check_derivatives(b,d,ctx;rng=MersenneTwister(7),h=1e-3)
    a=d.local_atmosphere; T0=copy(a.temperature); dT=_db_dT(T0)
    plus=_db_at!(b,d,ctx,T0.+h.*dT); minus=_db_at!(b,d,ctx,T0.-h.*dT); base=_db_at!(b,d,ctx,T0)
    t=AtmosphereCotangent(a); t.temperature.=dT; t.rho.=NaN; t.ne.=NaN
    equilibrium_jvp!(t,b,d,ctx)
    err=Dict{Symbol,Float64}()
    for name in (:pgas,:chi500,:z)
        fd=(getfield(plus,name).-getfield(minus,name))./(2h)
        err[name]=all(iszero,fd) ? (all(iszero,getfield(t,name)) ? 0.0 : Inf) : _db_rel(getfield(t,name),fd)
    end
    @test all(iszero,t.rho) && all(iszero,t.ne)
    # log τ₅₀₀ (not a tangent output: τ is not consumed by the spectrum): the reconstruction's δτ of the backend's δχ
    fdlt=(plus.logtau500.-minus.logtau500)./(2h)
    if b.mode===:log10tau500
        err[:logtau500]=all(iszero,fdlt) ? 0.0 : Inf
    else
        dtau=zeros(size(T0))
        reconstruct_vertical_jvp!(nothing,dtau,nothing,b.vertical,b.mode,b.axis,b.chi,b.rho_reference,t.chi500,nothing,b.anchor)
        err[:logtau500]=_db_rel(dtau./(b.vertical.tau.*log(10)),fdlt)
    end
    # dot test with random cotangents on pgas, chi500, z (and rho, ne, which are dropped)
    bar=AtmosphereCotangent(a)
    bar.pgas.=randn(rng,size(T0))./a.pgas; bar.chi500.=randn(rng,size(T0))./a.chi500; bar.z.=randn(rng,size(T0))./1e5
    bar.rho.=randn(rng,size(T0)); bar.ne.=randn(rng,size(T0))
    saved=(copy(bar.pgas),copy(bar.chi500),copy(bar.z))
    @test equilibrium_vjp!(bar,b,d,ctx)===:exact
    @test (bar.pgas,bar.chi500,bar.z)==saved                          # the cotangent's inputs are not changed
    lhs=dot(t.pgas,bar.pgas)+dot(t.chi500,bar.chi500)+dot(t.z,bar.z)+dot(t.rho,bar.rho)+dot(t.ne,bar.ne)
    rhs=dot(dT,bar.temperature)
    err,abs(lhs-rhs)/max(abs(lhs),abs(rhs))
end

_db_bytes(f)=(f(); f(); minimum(@allocated(f()) for _ in 1:3))
function _db_kernel!(b,d,ctx)
    DB._density_state!(b,d.local_atmosphere.temperature); DB._density_reduce!(b.counts,ctx); DB._density_finish!(b,d.local_atmosphere)
    nothing
end

if isfile(DB_LTE_TABLE)
mktempdir() do dir
tab=WittBifrostEOS.load_table(DB_LTE_TABLE)
eos=WittmannEOS(WittBifrostEOS.build_libwitt(dir),joinpath(@__DIR__,"..","..","scripts","pf_Kurucz.input"))

@testset "Density backend: reconstruction, references, trials ($kind)" for kind in (:log10tau500,:log10m,:z_m)
    a0=_db_atmosphere(tab,kind); rho0=copy(a0.rho); ne0=copy(a0.ne)
    b,d,ctx=_db_prepare(tab,eos,a0)
    a=d.local_atmosphere
    @test b isa DensityCorrectionBackend && supports_equilibrium_adjoint(b) && DB.supports_equilibrium_tangent(b)
    @test synthesis_hydrogen(b)===nothing && a.h_neutral===nothing && a.h_proton===nothing
    @test a.rho==rho0 && a.ne==ne0 && all(>(0),a.pgas) && all(>(0),a.chi500) && all(<(0),diff(a.z;dims=1))
    kind===:log10tau500 && @test a.logtau500==repeat(reshape(b.axis,:,1,1),1,4,3)
    kind===:z_m && @test a.z==repeat(reshape(b.axis,:,1,1),1,4,3)
    DB.check_coordinate_consistency(a)
    # P reproduces the table's (T, P) the atmosphere was built from, and χ₅₀₀ the continuum at the PRESCRIBED nₑ
    T1=copy(a.temperature); P_in=_db_tp(kind,b.axis,4,3)[2]; f0=_db_fields(a)
    @test maximum(abs.(a.pgas./P_in.-1))<1e-8
    out=reconstruct_equilibrium!(b,d,ctx); @test out.valid && out.reason===:converged && out.requested_model===:density
    # ρ and nₑ bitwise unchanged under T changes; restored from the references after an external change
    T2=T1.*(1 .+ 0.03 .* sin.(0.2 .* reshape(1:length(T1),size(T1))))
    f2=_db_at!(b,d,ctx,T2); @test f2.rho==rho0 && f2.ne==ne0 && f2.pgas!=f0.pgas
    a.rho.=1.0; a.ne.=2.0; b.rho_reference===a.rho && error("aliased")
    f2b=_db_at!(b,d,ctx,T2); @test f2b.rho==rho0 && f2b.ne==ne0 && f2b==f2
    # T1, T2, T1: bit-identical (no cumulative correction)
    f1=_db_at!(b,d,ctx,T1); _db_at!(b,d,ctx,T2); f1b=_db_at!(b,d,ctx,T1)
    @test f1==f1b
    # invariants under T: τ mode log τ is the axis; m mode with the native-level anchor and z mode keep z bitwise
    kind===:log10tau500 && @test f2.logtau500==f1.logtau500==repeat(reshape(b.axis,:,1,1),1,4,3)
    kind===:log10tau500 || @test f2.z==f1.z
    # an invalid trial: T out of the table in two columns, rejected collectively; the next valid evaluation is correct
    Tbad=copy(T1); Tbad[3,2,1]=50.0; Tbad[5:7,4,3].=60.0
    copyto!(a.temperature,Tbad); bad=reconstruct_equilibrium!(b,d,ctx)
    @test !bad.valid && bad.reason===:eos_out_of_envelope && bad.detail.out_of_table==4 && equilibrium_rejects_trial(b,bad)
    @test any(occursin("out of table",m) for m in bad.messages)
    @test !equilibrium_rejects_trial(nothing,bad)                       # other backends: unchanged (only :not_converged)
    @test_throws ArgumentError equilibrium_jvp!(AtmosphereCotangent(a),b,d,ctx)   # no valid state to differentiate
    @test _db_at!(b,d,ctx,T1)==f1
    # stale stamp
    a.temperature[2,1,1]+=1e-9
    @test_throws ArgumentError equilibrium_jvp!(AtmosphereCotangent(a),b,d,ctx)
    @test_throws ArgumentError equilibrium_vjp!(AtmosphereCotangent(a),b,d,ctx)
    _db_at!(b,d,ctx,T1)
    # invalid initial atmosphere: an informative error
    abad=_db_atmosphere(tab,kind); abad.temperature[4,1,2]=40.0
    msg=try _db_prepare(tab,eos,abad); "" catch e; sprint(showerror,e) end
    @test occursin("initial atmosphere",msg) && occursin("out of table",msg)
    # missing ρ, and options of later versions
    @test_throws ArgumentError _db_prepare(tab,eos,_db_atmosphere(tab,kind);correction=:delta_logrho)
    @test_throws ArgumentError _db_prepare(tab,eos,_db_atmosphere(tab,kind);chi500=:eos_table)
end

@testset "Density backend: exact tangent and adjoint ($kind, $(name))" for (kind,name,opts,view) in (
        (:log10tau500,"native level 0",(;),ViewGeometry()),
        (:log10tau500,"tau unity, mu 0.7",(;anchor=:tau_unity),ViewGeometry(mu=0.7)),
        (:log10tau500,"top",(;anchor=:top),ViewGeometry()),
        (:log10m,"native level (initial tau = 1)",(;),ViewGeometry()),
        (:log10m,"tau unity",(;anchor=:tau_unity),ViewGeometry()),
        (:z_m,"grid",(;),ViewGeometry()),
        (:z_m,"grid, mu 0.6",(;),ViewGeometry(mu=0.6)))
    b,d,ctx=_db_prepare(tab,eos,_db_atmosphere(tab,kind;view);opts...)
    err,dot_err=_db_check_derivatives(b,d,ctx)
    @info "density backend derivatives ($kind, $name)" fd_rel_pgas=err[:pgas] fd_rel_chi500=err[:chi500] fd_rel_z=err[:z] fd_rel_logtau500=err[:logtau500] dot_rel=dot_err
    @test err[:pgas]<1e-7 && err[:chi500]<1e-7 && err[:z]<1e-7 && err[:logtau500]<1e-7
    @test dot_err<1e-10
    if kind===:z_m || (kind===:log10m && b.anchor isa NativeLevelAnchor)
        t=AtmosphereCotangent(d.local_atmosphere); t.temperature.=_db_dT(d.local_atmosphere.temperature)
        equilibrium_jvp!(t,b,d,ctx); @test all(iszero,t.z)              # z does not move with T
    end
end

@testset "Density backend: no allocation after warm-up ($kind)" for kind in (:log10tau500,:log10m,:z_m)
    b,d,ctx=_db_prepare(tab,eos,_db_atmosphere(tab,kind;nx=8,ny=6);anchor=kind===:log10m ? :tau_unity : :default)
    a=d.local_atmosphere; t=AtmosphereCotangent(a); t.temperature.=_db_dT(a.temperature); bar=AtmosphereCotangent(a)
    bar.pgas.=1 ./a.pgas; bar.chi500.=1 ./a.chi500; bar.z.=1e-5
    kernel=_db_bytes(()->_db_kernel!(b,d,ctx))
    public=_db_bytes(()->reconstruct_equilibrium!(b,d,ctx))
    jvp=_db_bytes(()->equilibrium_jvp!(t,b,d,ctx))
    vjp=_db_bytes(()->equilibrium_vjp!(bar,b,d,ctx))
    @info "density backend bytes per call after warm-up ($kind)" threads=Threads.nthreads() kernel public_reconstruct=public jvp vjp
    if Threads.nthreads()==1
        @test kernel==0 && jvp==0 && vjp==0
    else
        @test kernel<=3*16_384 && jvp<=2*16_384 && vjp<=16_384        # the threaded loops' fixed task setup only
    end
    @test public<=kernel+4096                                         # the outcome and its log lines
    nz,nx,ny=size(a.temperature)
    @info "density backend persistent memory ($kind)" bytes_per_point=DB.density_backend_bytes(b)/(nz*nx*ny)
end

@testset "Density backend: agreement with GivenAtmosphereBackend ($kind)" for kind in (:log10tau500,:log10m,:z_m)
    b,d,ctx=_db_prepare(tab,eos,_db_atmosphere(tab,kind);anchor=kind===:z_m ? :default : :tau_unity)
    a=d.local_atmosphere
    # the given backend's geometry from the same ρ, P and χ₅₀₀
    g=deepcopy(a); g.z=nothing; g.logtau500=nothing
    gd=distribute_atmosphere(Float64,g,ctx)
    given=GivenAtmosphereBackend(DB._given_equilibrium_config(Dict{String,Any}(),kind,"."),gd)
    @test reconstruct_equilibrium!(given,gd,ctx).valid
    ga=gd.local_atmosphere
    zrel=maximum(abs.(ga.z.-a.z))/maximum(abs,a.z)
    first_level=kind===:z_m ? 2 : 1                       # the given z-mode τ₁ is reset to 0 above τ = 1
    ltd=maximum(abs.(ga.logtau500[first_level:end,:,:].-a.logtau500[first_level:end,:,:]))
    # P and χ₅₀₀ against the given backend's own from ρ (Wittmann library P instead of the table's inverse)
    # (the given route finds P from a given nₑ when there is one, so nₑ is left out here and χ₅₀₀ recomputed with it)
    w=deepcopy(a); w.pgas=nothing; w.chi500=nothing; w.z=nothing; w.logtau500=nothing; w.ne=nothing
    wd=distribute_atmosphere(Float64,w,ctx)
    GivenAtmosphereBackend(DB._given_equilibrium_config(Dict{String,Any}(),kind,"."),wd;synthesis_eos=eos)
    Plib=wd.local_atmosphere.pgas; _,_,neutral,protons=DB._given_hydrogen_state(eos,copy(a.temperature),copy(Plib))
    prel=maximum(abs.(Plib./a.pgas.-1)); crel=maximum(abs.(DB.given_chi500(a.temperature,a.ne,neutral,protons)./a.chi500.-1))
    @info "density backend vs GivenAtmosphereBackend ($kind)" z_rel=zrel logtau500_dex=ltd library_P_rel=prel library_chi500_rel=crel
    @test zrel<1e-12 && ltd<1e-12
    kind===:z_m && @test ga.z==a.z
    @test prel<1e-2 && crel<3e-2
end

@testset "Density backend: reference heights and anchor levels" begin
    # a corrugated reference surface is kept at the anchored level under T changes (τ: on a level and between levels; m)
    zr=[300sin(2π*x/4)*cos(2π*y/3)-50.0 for x in 1:4,y in 1:3]
    for (kind,with_zero,value) in ((:log10tau500,true,0.0),(:log10tau500,false,0.0),(:log10m,false,-1.3))
        b,d,ctx=_db_prepare(tab,eos,_db_atmosphere(tab,kind;with_zero);anchor_value=value,reference_heights=zr)
        a=d.local_atmosphere; @test b.anchor.source===:dataset && b.anchor.value==value
        T1=copy(a.temperature)
        for T in (T1,T1.*(1 .+ 0.04 .* cos.(0.3 .* reshape(1:length(T1),size(T1)))))
            f=_db_at!(b,d,ctx,T); level=DB.native_level_heights!(zeros(4,3),b.anchor,f.z)
            exact=b.anchor.j_lo==b.anchor.j_hi
            exact ? (@test level==zr) : (@test maximum(abs.(level.-zr))<1e-7)
        end
    end
    # the global map is sliced to the tile; a wrong shape is an error
    @test_throws DimensionMismatch _db_prepare(tab,eos,_db_atmosphere(tab,:log10tau500);reference_heights=zeros(5,5))
    # :auto: zero without input heights (logged), the initial heights with them (the population-mesh fixture's τ grid)
    b,d,ctx=_db_prepare(tab,eos,_db_atmosphere(tab,:log10tau500))
    @test b.anchor isa NativeLevelAnchor && b.anchor.source===:zero && b.anchor.value==0.0 && occursin("NOT kept",b.provenance["anchor"])
    fx=mesh_test_atmosphere(;nx=3,ny=2); zin=copy(fx.z); fx.logtau500=nothing
    b,d,ctx=_db_prepare(tab,eos,fx)
    expected=DB.native_level_heights!(zeros(3,2),b.anchor,zin)
    @test b.anchor.source===:initial && b.anchor.z_reference==expected
    @test maximum(abs.(DB.native_level_heights!(zeros(3,2),b.anchor,d.local_atmosphere.z).-expected))<1e-7
    @test length(unique(expected))>1                                     # the fixture's corrugation is kept
    err,dot_err=_db_check_derivatives(b,d,ctx); @test err[:z]<1e-7 && err[:pgas]<1e-7 && dot_err<1e-10
    # m mode default level: the mean over all columns of log₁₀ m at the initial τ = 1 surface, frozen
    am=_db_atmosphere(tab,:log10m); b,d,ctx=_db_prepare(tab,eos,am)
    probe=VerticalReconstructionWorkspace(:log10m,b.axis,4,3;mu=1.0)
    reconstruct_vertical!(probe,:log10m,b.axis,b.chi,b.rho_reference,TauUnityAnchor())
    T1=copy(d.local_atmosphere.temperature); f=_db_at!(b,d,ctx,T1)
    @test b.anchor.value≈sum(DB.tau_unity_log10m!(zeros(4,3),probe))/12 rtol=1e-14
    v=b.anchor.value; _db_at!(b,d,ctx,T1.*1.03); @test b.anchor.value==v
    # top column mass given (τ and z modes) instead of hydrostatic
    b,d,ctx=_db_prepare(tab,eos,_db_atmosphere(tab,:log10tau500);top_column_mass=2e-3)
    @test all(==(2e-3),b.vertical.m_top) && b.provenance["top_column_mass"]=="the initial atmosphere"
    # the z-grid anchor setting is rejected
    @test_throws ArgumentError _db_prepare(tab,eos,_db_atmosphere(tab,:z_m);anchor=:tau_unity)
end

@testset "Density backend: experimental EOS-table χ₅₀₀" begin
    b,d,ctx=(@test_logs (:warn,r"EXPERIMENTAL") match_mode=:any _db_prepare(tab,eos,_db_atmosphere(tab,:log10tau500);chi500=:eos_table,
        experimental_eos_table_chi500=true))
    @test b.continuum===nothing && b.provenance["chi500_source"]=="eos_table_experimental"
    err,dot_err=_db_check_derivatives(b,d,ctx)
    @info "density backend derivatives (EOS-table χ₅₀₀)" fd_rel_chi500=err[:chi500] fd_rel_z=err[:z] dot_rel=dot_err
    @test err[:chi500]<1e-7 && err[:z]<1e-7 && dot_err<1e-10
end

if isfile(DB_NLTE_TABLE)
    @testset "Density backend: NLTE EOS hydrogen ($kind)" for kind in (:log10tau500,:log10m)
        nlte=WittBifrostEOS.load_table(DB_NLTE_TABLE;model="nlte")
        b,d,ctx=_db_prepare(nlte,nothing,_db_atmosphere(nlte,kind);eos_model="nlte")
        @test synthesis_hydrogen(b) isa NLTEHydrogenState && synthesis_hydrogen(b)===b.hydrogen
        err,dot_err=_db_check_derivatives(b,d,ctx)
        @info "density backend derivatives (NLTE hydrogen, $kind)" fd_rel_pgas=err[:pgas] fd_rel_chi500=err[:chi500] fd_rel_z=err[:z] dot_rel=dot_err
        @test err[:pgas]<1e-7 && err[:chi500]<1e-7 && err[:z]<1e-7 && dot_err<1e-10
    end
else
    @info "HSEMHS_NLTE_EOS_TABLE not set; skipping the NLTE density-backend test"
end
end
else
    @info "HSEMHS EOS table not found; skipping the density backend tests" DB_LTE_TABLE
end
