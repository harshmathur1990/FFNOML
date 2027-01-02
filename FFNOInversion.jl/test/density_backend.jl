using Test, FFNOInversion, LinearAlgebra, Random
import Muspel
import WittBifrostEOS
isdefined(Main,:SmoothMeshTestPopulations) || include("population_mesh_fixtures.jl")

# The prescribed-density equilibrium backend (src/DensityBackend.jl): preparation and reconstruction in each native
# coordinate, immutable ρ and nₑ references, no cumulative state across trials, rejected trials, exact tangent and adjoint,
# the stamp check, allocations, agreement with GivenAtmosphereBackend, the anchors' invariants, and nₑ from the EOS.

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

"""Reconstruct at T (and the field B, a tuple of three arrays, when given), return copies of the fields (the backend's
outcome must be valid)."""
function _db_at!(b,d,ctx,T,B=nothing)
    a=d.local_atmosphere; copyto!(a.temperature,T)
    B===nothing || (copyto!(a.magnetic_field.Bx,B[1]); copyto!(a.magnetic_field.By,B[2]); copyto!(a.magnetic_field.Bz,B[3]))
    o=reconstruct_equilibrium!(b,d,ctx); @test o.valid
    _db_fields(a)
end

"""Tangent against central differences of reconstruct_equilibrium! and the dot test; returns (fd errors, dot error). With a
magnetic field the field moves too (δB through the total-pressure anchor; no effect with the other anchors)."""
function _db_check_derivatives(b,d,ctx;rng=MersenneTwister(7),h=1e-3)
    a=d.local_atmosphere; T0=copy(a.temperature); dT=_db_dT(T0); field=a.magnetic_field!==nothing
    B0=field ? (copy(a.magnetic_field.Bx),copy(a.magnetic_field.By),copy(a.magnetic_field.Bz)) : nothing
    dB=field ? map(v->0.01 .* sin.(0.3 .* reshape(1:length(v),size(v)) .+ 0.1sum(v)),B0) : nothing
    Bat(e)=field ? map((v,dv)->v.+e.*dv,B0,dB) : nothing
    plus=_db_at!(b,d,ctx,T0.+h.*dT,Bat(h)); minus=_db_at!(b,d,ctx,T0.-h.*dT,Bat(-h)); base=_db_at!(b,d,ctx,T0,Bat(0.0))
    t=AtmosphereCotangent(a); t.temperature.=dT; t.rho.=NaN; t.ne.=NaN
    field && (t.magnetic_field.Bx.=dB[1]; t.magnetic_field.By.=dB[2]; t.magnetic_field.Bz.=dB[3])
    equilibrium_jvp!(t,b,d,ctx)
    err=Dict{Symbol,Float64}(); eos_ne=!isempty(b.electron)
    for name in (eos_ne ? (:pgas,:chi500,:z,:ne) : (:pgas,:chi500,:z))
        fd=(getfield(plus,name).-getfield(minus,name))./(2h)
        err[name]=all(iszero,fd) ? (all(iszero,getfield(t,name)) ? 0.0 : Inf) : _db_rel(getfield(t,name),fd)
    end
    @test all(iszero,t.rho) && (eos_ne || all(iszero,t.ne))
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
    bar.rho.=randn(rng,size(T0)); bar.ne.=randn(rng,size(T0))./a.ne
    saved=(copy(bar.pgas),copy(bar.chi500),copy(bar.z),copy(bar.ne))
    @test equilibrium_vjp!(bar,b,d,ctx)===:exact
    @test (bar.pgas,bar.chi500,bar.z,bar.ne)==saved                   # the cotangent's inputs are not changed
    lhs=dot(t.pgas,bar.pgas)+dot(t.chi500,bar.chi500)+dot(t.z,bar.z)+dot(t.rho,bar.rho)+dot(t.ne,bar.ne)
    rhs=dot(dT,bar.temperature)+(field ? dot(dB[1],bar.magnetic_field.Bx)+dot(dB[2],bar.magnetic_field.By)+dot(dB[3],bar.magnetic_field.Bz) : 0.0)
    err,abs(lhs-rhs)/max(abs(lhs),abs(rhs))
end

_db_bytes(f)=(f(); f(); minimum(@allocated(f()) for _ in 1:3))
function _db_kernel!(b,d,ctx)
    DB._density_state!(b,d.local_atmosphere.temperature,d.local_atmosphere.delta_logrho); DB._density_reduce!(b.counts,ctx); DB._density_finish!(b,d.local_atmosphere)
    nothing
end

"""An atmosphere with hydrogen populations (either field) is refused at preparation: χ₅₀₀ and the heights would take
hydrogen from the EOS, the synthesis from the atmosphere."""
function _db_hydrogen_refused(tab,eos,model)
    for field in (:h_neutral,:h_proton)
        a=_db_atmosphere(tab,:log10tau500); setproperty!(a,field,0.5 .* a.rho ./ 1.67e-27)
        err=try _db_prepare(tab,eos,a;eos_model=model); nothing catch e; e end
        @test err isa ArgumentError && occursin("hydrogen populations",err.msg)
    end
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
    kind===:z_m && @test f2.z==f1.z
    # m mode, default total-pressure anchor: T moves each column as a whole (the spacing is ρ's), to rounding
    kind===:log10m && @test b.anchor isa TotalPressureAnchor && f2.z!=f1.z &&
        maximum(abs.(diff(f2.z;dims=1).-diff(f1.z;dims=1)))<=1e-12*maximum(abs,f1.z)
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
    @test_throws ArgumentError _db_prepare(tab,eos,_db_atmosphere(tab,kind);top_column_mass=:hydrostatic)   # removed
end

@testset "Density backend: exact tangent and adjoint ($kind, $(name))" for (kind,name,opts,view,field) in (
        (:log10tau500,"total pressure (default)",(;),ViewGeometry(),false),
        (:log10tau500,"total pressure, field, inclined mu 0.7",(;),ViewGeometry(0.7,30.0,:inclined),true),
        (:log10tau500,"native level 0",(;anchor=:native_level),ViewGeometry(),false),
        (:log10tau500,"tau unity, mu 0.7",(;anchor=:tau_unity),ViewGeometry(mu=0.7),false),
        (:log10tau500,"top",(;anchor=:top),ViewGeometry(),false),
        (:log10m,"total pressure (default)",(;),ViewGeometry(),false),
        (:log10m,"total pressure, field, inclined mu 0.6",(;),ViewGeometry(0.6,250.0,:inclined),true),
        (:log10m,"native level (initial tau = 1)",(;anchor=:native_level),ViewGeometry(),true),
        (:log10m,"tau unity",(;anchor=:tau_unity),ViewGeometry(),false),
        (:z_m,"grid",(;),ViewGeometry(),false),
        (:z_m,"grid, mu 0.6",(;),ViewGeometry(mu=0.6),true))
    b,d,ctx=_db_prepare(tab,eos,_db_atmosphere(tab,kind;view,field);opts...)
    err,dot_err=_db_check_derivatives(b,d,ctx)
    @info "density backend derivatives ($kind, $name)" fd_rel_pgas=err[:pgas] fd_rel_chi500=err[:chi500] fd_rel_z=err[:z] fd_rel_logtau500=err[:logtau500] dot_rel=dot_err
    @test err[:pgas]<1e-7 && err[:chi500]<1e-7 && err[:z]<1e-7 && err[:logtau500]<1e-7
    @test dot_err<1e-10
    if kind===:z_m || (kind===:log10m && b.anchor isa NativeLevelAnchor)
        t=AtmosphereCotangent(d.local_atmosphere); t.temperature.=_db_dT(d.local_atmosphere.temperature)
        equilibrium_jvp!(t,b,d,ctx); @test all(iszero,t.z)              # z does not move with T
    end
    if kind===:log10m && b.anchor isa TotalPressureAnchor               # T and B translate each column: δ(z_k − z_{k−1}) = 0
        a=d.local_atmosphere; t=AtmosphereCotangent(a); t.temperature.=_db_dT(a.temperature)
        field && (t.magnetic_field.Bz.=0.01)
        equilibrium_jvp!(t,b,d,ctx)
        @test all(t.z[k,x,y]===t.z[1,x,y] for k in axes(t.z,1),x in axes(t.z,2),y in axes(t.z,3)) && any(!iszero,t.z)
    end
end

@testset "Density backend: no allocation after warm-up ($kind)" for kind in (:log10tau500,:log10m,:z_m)
    b,d,ctx=_db_prepare(tab,eos,_db_atmosphere(tab,kind;nx=8,ny=6,field=true))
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

# ---- nₑ from the EOS ([electron_density] source = "eos"): the input carries no nₑ
_db_eos_atmosphere(args...;kwargs...)=(a=_db_atmosphere(args...;kwargs...); a.ne=nothing; a)

@testset "Density backend, EOS nₑ: reconstruction, consistency, trials ($kind)" for kind in (:log10tau500,:log10m,:z_m)
    b,d,ctx=_db_prepare(tab,eos,_db_eos_atmosphere(tab,kind);electron_density=:eos)
    a=d.local_atmosphere
    @test isempty(b.ne_reference) && !isempty(b.electron) && DB.has_ne_partial(b.chi500)
    @test startswith(b.provenance["electron_density"],"eos") && b.provenance["chi500_source"]=="muspel_continuum_eos_ne"
    # nₑ is the table's at the reconstructed (T, P): HSEMHS's nₑ of that state
    @test a.ne≈reshape([exp(WittBifrostEOS.state(tab,log(a.temperature[i]),log(a.pgas[i]))[2]) for i in eachindex(a.ne)],size(a.ne)) rtol=1e-13
    # a prescribed-nₑ backend given exactly this nₑ has the same state
    p=_db_atmosphere(tab,kind); p.ne=copy(a.ne); bp,dp,_=_db_prepare(tab,eos,p); ap=dp.local_atmosphere
    @test ap.pgas==a.pgas && ap.chi500==a.chi500 && ap.z==a.z
    # nₑ follows T at fixed ρ; T1, T2, T1 bit-identical; an external change of a.ne is overwritten
    T1=copy(a.temperature); f1=_db_at!(b,d,ctx,T1)
    T2=T1.*(1 .+ 0.03 .* sin.(0.2 .* reshape(1:length(T1),size(T1)))); f2=_db_at!(b,d,ctx,T2)
    @test f2.ne!=f1.ne && f2.rho==f1.rho && _db_at!(b,d,ctx,T1)==f1
    a.ne.=1.0; @test _db_at!(b,d,ctx,T1)==f1
    kind===:log10tau500 && @test f2.logtau500==f1.logtau500
    kind===:z_m && @test f2.z==f1.z
    # an invalid trial is rejected as with a prescribed nₑ, the next valid one is correct
    Tbad=copy(T1); Tbad[3,2,1]=50.0; copyto!(a.temperature,Tbad); bad=reconstruct_equilibrium!(b,d,ctx)
    @test !bad.valid && bad.reason===:eos_out_of_envelope && equilibrium_rejects_trial(b,bad)
    @test _db_at!(b,d,ctx,T1)==f1
    # refused: an input that carries nₑ (it would be replaced)
    msg=try _db_prepare(tab,eos,_db_atmosphere(tab,kind);electron_density=:eos); "" catch e; sprint(showerror,e) end
    @test occursin("carries nₑ",msg)
    @test_throws ArgumentError _db_prepare(tab,eos,_db_eos_atmosphere(tab,kind);electron_density=:other)
    @test_throws ArgumentError _db_prepare(tab,eos,_db_eos_atmosphere(tab,kind))        # a prescribed nₑ needs the input's
    # the EOS table's χ₅₀₀ with the EOS's nₑ: consistent, no experimental flag, no warning
    bt,_,_=(@test_logs _db_prepare(tab,eos,_db_eos_atmosphere(tab,kind);electron_density=:eos,chi500=:eos_table))
    @test bt.provenance["chi500_source"]=="eos_table"
end

@testset "Density backend, EOS nₑ: exact tangent and adjoint ($kind, $(name))" for (kind,name,opts,view,field) in (
        (:log10tau500,"total pressure (default)",(;),ViewGeometry(),false),
        (:log10tau500,"total pressure, field, inclined mu 0.7",(;),ViewGeometry(0.7,30.0,:inclined),true),
        (:log10tau500,"native level 0",(;anchor=:native_level),ViewGeometry(),false),
        (:log10tau500,"EOS-table chi500",(;chi500=:eos_table),ViewGeometry(),false),
        (:log10m,"total pressure, field",(;),ViewGeometry(),true),
        (:log10m,"tau unity",(;anchor=:tau_unity),ViewGeometry(),false),
        (:z_m,"grid, mu 0.6",(;),ViewGeometry(mu=0.6),false))
    b,d,ctx=_db_prepare(tab,eos,_db_eos_atmosphere(tab,kind;view,field);electron_density=:eos,opts...)
    err,dot_err=_db_check_derivatives(b,d,ctx)
    @info "density backend derivatives, EOS nₑ ($kind, $name)" fd_rel_pgas=err[:pgas] fd_rel_ne=err[:ne] fd_rel_chi500=err[:chi500] fd_rel_z=err[:z] fd_rel_logtau500=err[:logtau500] dot_rel=dot_err
    @test err[:pgas]<1e-7 && err[:ne]<1e-7 && err[:chi500]<1e-7 && err[:z]<1e-7 && err[:logtau500]<1e-7
    @test dot_err<1e-10
    # nₑ's own share of δχ₅₀₀ is there (the continuum's χ_ne; the table's χ₅₀₀ carries it in χ_T and χ_P)
    b.continuum===nothing ? (@test all(iszero,b.chi500.chi_ne)) : (@test all(!iszero,b.chi500.chi_ne))
end

@testset "Density backend, EOS nₑ: no allocation after warm-up ($kind)" for kind in (:log10tau500,:log10m,:z_m)
    b,d,ctx=_db_prepare(tab,eos,_db_eos_atmosphere(tab,kind;nx=8,ny=6,field=true);electron_density=:eos)
    a=d.local_atmosphere; t=AtmosphereCotangent(a); t.temperature.=_db_dT(a.temperature); bar=AtmosphereCotangent(a)
    bar.pgas.=1 ./a.pgas; bar.chi500.=1 ./a.chi500; bar.z.=1e-5; bar.ne.=1 ./a.ne
    kernel=_db_bytes(()->_db_kernel!(b,d,ctx))
    jvp=_db_bytes(()->equilibrium_jvp!(t,b,d,ctx))
    vjp=_db_bytes(()->equilibrium_vjp!(bar,b,d,ctx))
    @info "density backend bytes per call after warm-up, EOS nₑ ($kind)" threads=Threads.nthreads() kernel jvp vjp
    if Threads.nthreads()==1
        @test kernel==0 && jvp==0 && vjp==0
    else
        @test kernel<=4*16_384 && jvp<=2*16_384 && vjp<=16_384       # the threaded loops' fixed task setup only
    end
    nz,nx,ny=size(a.temperature)
    @info "density backend persistent memory, EOS nₑ ($kind)" bytes_per_point=DB.density_backend_bytes(b)/(nz*nx*ny)
end

# ---- a density correction ([density] correction = "delta_logrho"): ρ = ρ_ref 10^q, q the control
_db_q(T)=[0.08*sin(0.37k+0.9x-0.6y) for k in axes(T,1),x in axes(T,2),y in axes(T,3)]
function _db_corrected_atmosphere(args...;eos_ne=false,kwargs...)
    a=_db_atmosphere(args...;kwargs...); eos_ne && (a.ne=nothing); a.delta_logrho=_db_q(a.temperature); a
end
"""Reconstruct at T and q, return copies of the fields (the outcome must be valid)."""
function _db_at_q!(b,d,ctx,T,q)
    a=d.local_atmosphere; copyto!(a.temperature,T); copyto!(a.delta_logrho,q)
    o=reconstruct_equilibrium!(b,d,ctx); @test o.valid
    _db_fields(a)
end
"""The joint tangent in (δT, δq) against central differences, and the dot test with q̄; returns (fd errors, dot error)."""
function _db_check_correction_derivatives(b,d,ctx;rng=MersenneTwister(11),h=1e-3)
    a=d.local_atmosphere; T0=copy(a.temperature); q0=copy(a.delta_logrho); eos_ne=!isempty(b.electron)
    dT=_db_dT(T0); dq=[0.05*cos(0.3k+x-0.5y) for k in axes(T0,1),x in axes(T0,2),y in axes(T0,3)]
    plus=_db_at_q!(b,d,ctx,T0.+h.*dT,q0.+h.*dq); minus=_db_at_q!(b,d,ctx,T0.-h.*dT,q0.-h.*dq); _db_at_q!(b,d,ctx,T0,q0)
    t=AtmosphereCotangent(a); t.temperature.=dT; t.delta_logrho.=dq
    equilibrium_jvp!(t,b,d,ctx)
    err=Dict{Symbol,Float64}()
    for name in (eos_ne ? (:rho,:pgas,:chi500,:z,:ne) : (:rho,:pgas,:chi500,:z))
        fd=(getfield(plus,name).-getfield(minus,name))./(2h)
        err[name]=all(iszero,fd) ? (all(iszero,getfield(t,name)) ? 0.0 : Inf) : _db_rel(getfield(t,name),fd)
    end
    eos_ne || @test all(iszero,t.ne)
    bar=AtmosphereCotangent(a)
    bar.pgas.=randn(rng,size(T0))./a.pgas; bar.chi500.=randn(rng,size(T0))./a.chi500; bar.z.=randn(rng,size(T0))./1e5
    bar.rho.=randn(rng,size(T0))./a.rho; bar.ne.=randn(rng,size(T0))./a.ne
    saved=(copy(bar.pgas),copy(bar.chi500),copy(bar.z),copy(bar.rho),copy(bar.ne))
    @test equilibrium_vjp!(bar,b,d,ctx)===:exact
    @test (bar.pgas,bar.chi500,bar.z,bar.rho,bar.ne)==saved
    lhs=dot(t.pgas,bar.pgas)+dot(t.chi500,bar.chi500)+dot(t.z,bar.z)+dot(t.rho,bar.rho)+dot(t.ne,bar.ne)
    rhs=dot(dT,bar.temperature)+dot(dq,bar.delta_logrho)
    err,abs(lhs-rhs)/max(abs(lhs),abs(rhs))
end

@testset "Density backend, correction: ρ = ρ_ref 10^q, references, no accumulation, stamps ($kind)" for kind in (:log10tau500,:log10m,:z_m)
    a0=_db_corrected_atmosphere(tab,kind); rho0=copy(a0.rho); q0=copy(a0.delta_logrho)
    b,d,ctx=_db_prepare(tab,eos,a0;correction=:delta_logrho); a=d.local_atmosphere
    @test b.rho_reference==rho0 && a.rho==rho0 .* exp10.(q0) && DB.has_density_partial(b.pressure)
    # the rank-local extraction carries q as distribute_atmosphere does
    @test DB.local_atmosphere(a0,d.tile).delta_logrho==a0.delta_logrho[:,d.tile.xrange,d.tile.yrange]
    @test startswith(b.provenance["density_correction"],"delta_logrho")
    # q = 0: exactly the uncorrected backend's state (10^0 = 1)
    z0=_db_atmosphere(tab,kind); z0.delta_logrho=zeros(size(z0.temperature))
    bz,dz,_=_db_prepare(tab,eos,z0;correction=:delta_logrho); bn,dn,_=_db_prepare(tab,eos,_db_atmosphere(tab,kind))
    @test _db_fields(dz.local_atmosphere)==_db_fields(dn.local_atmosphere)
    # q1, q2, q1: bit-identical; ρ_ref never changes; the native coordinate stays the axis
    T1=copy(a.temperature); f1=_db_at_q!(b,d,ctx,T1,q0); f2=_db_at_q!(b,d,ctx,T1,q0.+0.3)
    @test isapprox(f2.rho,rho0 .* exp10.(q0.+0.3);rtol=1e-14)
    @test f2.pgas!=f1.pgas && b.rho_reference==rho0
    @test _db_at_q!(b,d,ctx,T1,q0)==f1
    kind===:log10tau500 && @test f2.logtau500==f1.logtau500
    kind===:z_m && @test f2.z==f1.z
    kind===:log10m && @test f2.z!=f1.z                              # on a column-mass axis z follows ρ
    # an external change of a.rho is overwritten from ρ_ref and q
    a.rho.=1.0; @test _db_at_q!(b,d,ctx,T1,q0)==f1
    # a q that takes ρ out of the table: the trial is rejected collectively; then the valid state comes back
    copyto!(a.delta_logrho,q0); a.delta_logrho[3,2,1]=40.0
    bad=reconstruct_equilibrium!(b,d,ctx); @test !bad.valid && equilibrium_rejects_trial(b,bad)
    @test _db_at_q!(b,d,ctx,T1,q0)==f1
    # stale q: the derivatives refuse it
    a.delta_logrho[2,1,1]+=1e-9
    @test_throws ArgumentError equilibrium_jvp!(AtmosphereCotangent(a),b,d,ctx)
    _db_at_q!(b,d,ctx,T1,q0)
    # refused: a correction without q, q without a correction
    @test_throws ArgumentError _db_prepare(tab,eos,_db_atmosphere(tab,kind);correction=:delta_logrho)
    @test_throws ArgumentError _db_prepare(tab,eos,_db_corrected_atmosphere(tab,kind))
    @test_throws ArgumentError _db_prepare(tab,eos,_db_corrected_atmosphere(tab,kind);correction=:other)
end

@testset "Density backend, correction: exact tangent and adjoint in (T, q) ($kind, $(name))" for (kind,name,opts,view,field,eos_ne) in (
        (:log10tau500,"total pressure (default)",(;),ViewGeometry(),false,false),
        (:log10tau500,"total pressure, field, inclined mu 0.7",(;),ViewGeometry(0.7,30.0,:inclined),true,false),
        (:log10tau500,"native level 0",(;anchor=:native_level),ViewGeometry(),false,false),
        (:log10tau500,"EOS ne",(;),ViewGeometry(),false,true),
        (:log10m,"total pressure, field",(;),ViewGeometry(),true,false),
        (:log10m,"native level",(;anchor=:native_level),ViewGeometry(),false,false),
        (:log10m,"tau unity, EOS ne",(;anchor=:tau_unity),ViewGeometry(),false,true),
        (:z_m,"grid, mu 0.6",(;),ViewGeometry(mu=0.6),false,false),
        (:z_m,"grid, EOS ne",(;),ViewGeometry(),false,true))
    b,d,ctx=_db_prepare(tab,eos,_db_corrected_atmosphere(tab,kind;view,field,eos_ne);correction=:delta_logrho,
        electron_density=eos_ne ? :eos : :prescribed,opts...)
    err,dot_err=_db_check_correction_derivatives(b,d,ctx)
    @info "density backend derivatives, correction ($kind, $name)" fd_rel_rho=err[:rho] fd_rel_pgas=err[:pgas] fd_rel_chi500=err[:chi500] fd_rel_z=err[:z] fd_rel_ne=get(err,:ne,0.0) dot_rel=dot_err
    @test err[:rho]<1e-7 && err[:pgas]<1e-7 && err[:chi500]<1e-7 && err[:z]<1e-7 && get(err,:ne,0.0)<1e-7
    @test dot_err<1e-10
    kind===:z_m && @test err[:z]==0.0                               # z mode: the grid
end

@testset "Density backend, correction: no allocation after warm-up ($kind)" for kind in (:log10tau500,:log10m,:z_m)
    b,d,ctx=_db_prepare(tab,eos,_db_corrected_atmosphere(tab,kind;nx=8,ny=6,field=true);correction=:delta_logrho)
    a=d.local_atmosphere; t=AtmosphereCotangent(a); t.temperature.=_db_dT(a.temperature); t.delta_logrho.=0.01
    bar=AtmosphereCotangent(a); bar.pgas.=1 ./a.pgas; bar.chi500.=1 ./a.chi500; bar.z.=1e-5; bar.rho.=1 ./a.rho
    kernel=_db_bytes(()->_db_kernel!(b,d,ctx))
    jvp=_db_bytes(()->equilibrium_jvp!(t,b,d,ctx))
    vjp=_db_bytes(()->equilibrium_vjp!(bar,b,d,ctx))
    @info "density backend bytes per call after warm-up, correction ($kind)" threads=Threads.nthreads() kernel jvp vjp
    if Threads.nthreads()==1
        @test kernel==0 && jvp==0 && vjp==0
    else
        @test kernel<=4*16_384 && jvp<=2*16_384 && vjp<=16_384
    end
    nz,nx,ny=size(a.temperature)
    @info "density backend persistent memory, correction ($kind)" bytes_per_point=DB.density_backend_bytes(b)/(nz*nx*ny)
end

@testset "Density backend: Kurucz LTE lines in the synthesis setup follow the nₑ source" begin
    fe=joinpath(dir,"fe.list")
    write(fe,"  656.9214 -0.420 26.00   53393.669  4.0 (4F)4d g5F   38175.352  3.0 (4F)4p y3D  8.36 -4.38 -7.70FMW  0 0  0 0.000  0 0.000    0    0           1287 1324\n")
    b,d,ctx=_db_prepare(tab,eos,_db_eos_atmosphere(tab,:log10tau500);electron_density=:eos); a=d.local_atmosphere
    region=SpectralRegionConfig(656.90e-9,0.05e-9,7,1.0,:none,nothing,[SpectralSourceConfig(:kurucz_lte,fe)])
    eq(source)=(backend="density",eos_model="lte",density=(electron_density=source,))
    setup(source)=build_synthesis_setup((regions=[region],equilibrium=eq(source)),a,Dict{Symbol,Any}(),eos;atom_files=Dict(),
        nlte_hydrogen=synthesis_hydrogen(b))
    # the EOS's nₑ: the LTE Kurucz line is built (Wittmann's own nₑ is the run's); a prescribed one is refused here too
    @test any(c.model isa KuruczLTEModel for c in only(setup(:eos)).synthesizer.contributors)
    err=try setup(:prescribed); "" catch e; sprint(showerror,e) end
    @test occursin("Wittmann's own electron pressure",err)
    # the one rule of the configuration check and the synthesis setup
    @test !DB.density_kurucz_lte_conflict(eq(:eos),[region];lte_hydrogen=true)
    @test DB.density_kurucz_lte_conflict(eq(:prescribed),[region];lte_hydrogen=true)
    @test !DB.density_kurucz_lte_conflict(eq(:prescribed),[region];lte_hydrogen=false)
    @test !DB.density_kurucz_lte_conflict(nothing,[region];lte_hydrogen=true)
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
    # a wrong map size: the same error on every rank (_density_agree rethrows it as an ArgumentError with its message)
    msg=try _db_prepare(tab,eos,_db_atmosphere(tab,:log10tau500);reference_heights=zeros(5,5)); "" catch e; e isa ArgumentError ? e.msg : "" end
    @test occursin("DimensionMismatch",msg) && occursin("reference_heights has size (5, 5)",msg)
    # zero (logged); :auto without input heights: those of the initial total-pressure alignment; with them, the input's
    # (the population-mesh fixture's τ grid)
    b,d,ctx=_db_prepare(tab,eos,_db_atmosphere(tab,:log10tau500);anchor=:native_level,reference_heights=:zero)
    @test b.anchor isa NativeLevelAnchor && b.anchor.source===:zero && b.anchor.value==0.0 && occursin("NOT kept",b.provenance["anchor"])
    b,d,ctx=_db_prepare(tab,eos,_db_atmosphere(tab,:log10tau500);anchor=:native_level)
    bt,dt,_=_db_prepare(tab,eos,_db_atmosphere(tab,:log10tau500))
    @test b.anchor.source===:alignment && occursin("total-pressure alignment",b.provenance["reference_heights_source"])
    @test maximum(abs.(b.anchor.z_reference.-DB.native_level_heights!(zeros(4,3),b.anchor,dt.local_atmosphere.z)))<=1e-9*
        maximum(abs,dt.local_atmosphere.z)                                                                 # the aligned initial heights
    @test maximum(abs.(d.local_atmosphere.z.-dt.local_atmosphere.z))<=1e-9*maximum(abs,dt.local_atmosphere.z)
    @test haskey(b.provenance,"ptot_reference_pa")
    fx=mesh_test_atmosphere(;nx=3,ny=2); zin=copy(fx.z); fx.logtau500=nothing
    b,d,ctx=_db_prepare(tab,eos,fx;anchor=:native_level)
    expected=DB.native_level_heights!(zeros(3,2),b.anchor,zin)
    @test b.anchor.source===:initial && b.anchor.z_reference==expected
    @test maximum(abs.(DB.native_level_heights!(zeros(3,2),b.anchor,d.local_atmosphere.z).-expected))<1e-7
    @test length(unique(expected))>1                                     # the fixture's corrugation is kept
    err,dot_err=_db_check_derivatives(b,d,ctx); @test err[:z]<1e-7 && err[:pgas]<1e-7 && dot_err<1e-10
    # m mode default level: the mean over all columns of log₁₀ m at the initial τ = 1 surface, frozen
    am=_db_atmosphere(tab,:log10m); b,d,ctx=_db_prepare(tab,eos,am;anchor=:native_level)
    probe=VerticalReconstructionWorkspace(:log10m,b.axis,4,3;mu=1.0)
    reconstruct_vertical!(probe,:log10m,b.axis,b.chi,b.rho_reference,TauUnityAnchor())
    T1=copy(d.local_atmosphere.temperature); f=_db_at!(b,d,ctx,T1)
    @test b.anchor.value≈sum(DB.tau_unity_log10m!(zeros(4,3),probe))/12 rtol=1e-14
    v=b.anchor.value; _db_at!(b,d,ctx,T1.*1.03); @test b.anchor.value==v
    # top column mass given (τ and z modes) instead of hydrostatic
    b,d,ctx=_db_prepare(tab,eos,_db_atmosphere(tab,:log10tau500);top_column_mass=2e-3)
    @test all(==(2e-3),b.vertical.m_top) && occursin("top_column_mass of the initial atmosphere, frozen",b.provenance["top_column_mass"])
    # the reference-height map selects the native-level anchor by default; without it the total-pressure anchor
    @test _db_prepare(tab,eos,_db_atmosphere(tab,:log10tau500);reference_heights=zr)[1].anchor isa NativeLevelAnchor
    @test _db_prepare(tab,eos,_db_atmosphere(tab,:log10m))[1].anchor isa TotalPressureAnchor
    # the z-grid anchor setting is rejected
    @test_throws ArgumentError _db_prepare(tab,eos,_db_atmosphere(tab,:z_m);anchor=:tau_unity)
end

@testset "Density backend: total-pressure anchor, P_ref and gauge frozen ($kind)" for kind in (:log10tau500,:log10m)
    a0=_db_atmosphere(tab,kind;nx=5,ny=4,field=true); B=a0.magnetic_field
    b,d,ctx=_db_prepare(tab,eos,a0); a=d.local_atmosphere; nz=size(a.temperature,1)
    @test b.anchor isa TotalPressureAnchor && b.provenance["anchor_type"]=="total_pressure"
    # P_ref: the median over all columns of the initial bottom P_tot (HSEMHS's align_reference = "initial")
    ptot(P)=P.+(B.Bx.^2 .+B.By.^2 .+B.Bz.^2)./(2DB._PTOT_MU0)
    bottoms=sort(vec(log.(ptot(a.pgas))[nz,:,:])); n=length(bottoms)
    @test b.anchor.ln_reference==(bottoms[n÷2]+0.5*(bottoms[n÷2+1]-bottoms[n÷2])) && b.provenance["ptot_reference_pa"]==exp(b.anchor.ln_reference)
    # the gauge: the initial mean z(τ = 1) is zero; P_tot = P_ref at z = 0 in every column the reference crosses
    @test abs(sum(tau_unity_heights!(zeros(5,4),b.vertical)))/20<=1e-9*maximum(abs,a.z)
    lp=log.(ptot(a.pgas)); lref=b.anchor.ln_reference
    for x in 1:5,y in 1:4
        k=b.vertical.anchor_level[x,y]; 2<=k<=nz || continue
        θ=(lref-lp[k-1,x,y])/(lp[k,x,y]-lp[k-1,x,y]); @test abs((1-θ)*a.z[k-1,x,y]+θ*a.z[k,x,y]+b.anchor.gauge)<=1e-9*maximum(abs,a.z)
    end
    # frozen: T and B changes, an invalid trial and the return leave P_ref, the gauge and m₁ bitwise
    frozen=(b.anchor.ln_reference,b.anchor.gauge,copy(b.vertical.m_top)); T1=copy(a.temperature); f1=_db_fields(a)
    B1=(copy(a.magnetic_field.Bx),copy(a.magnetic_field.By),copy(a.magnetic_field.Bz))
    _db_at!(b,d,ctx,T1.*1.04,(B1[1].*1.2,B1[2],B1[3])); _db_at!(b,d,ctx,T1,B1)
    Tbad=copy(T1); Tbad[2,1,1]=50.0; copyto!(a.temperature,Tbad); @test !reconstruct_equilibrium!(b,d,ctx).valid
    f1b=_db_at!(b,d,ctx,T1)
    @test (b.anchor.ln_reference,b.anchor.gauge,b.vertical.m_top)==frozen && f1b==f1     # bitwise: nothing accumulates
    # the field is required where it was given at preparation
    @test_throws ArgumentError DB._bind_density_field!(b.anchor,(magnetic_field=nothing,))
end

@testset "Density backend: m₁ fixed at preparation ($kind)" for kind in (:log10tau500,:z_m)
    b,d,ctx=_db_prepare(tab,eos,_db_atmosphere(tab,kind)); a=d.local_atmosphere
    m1=copy(b.vertical.m_top)
    @test m1==a.pgas[1,:,:]./(b.vertical.mu*b.gravity) && occursin("P1/(mu g) of the initial state, frozen",b.provenance["top_column_mass"])
    T1=copy(a.temperature); P1=a.pgas[1,:,:]
    for T in (T1.*1.05,T1.*(1 .+ 0.1 .* sin.(reshape(1:length(T1),size(T1)))))
        f=_db_at!(b,d,ctx,T); @test b.vertical.m_top==m1 && b.vertical.m[1,:,:]==m1 && f.pgas[1,:,:]!=P1   # P₁ moves, m₁ does not
    end
    copyto!(a.temperature,T1); a.temperature[1,2,2]=40.0; @test !reconstruct_equilibrium!(b,d,ctx).valid
    @test b.vertical.m_top==m1
    _db_at!(b,d,ctx,T1); @test b.vertical.m_top==m1 && b.vertical.m[1,:,:]==m1
    t=AtmosphereCotangent(a); t.temperature.=_db_dT(T1); equilibrium_jvp!(t,b,d,ctx)
    dm=zeros(size(T1)); reconstruct_vertical_jvp!(nothing,nothing,dm,b.vertical,b.mode,b.axis,b.chi,b.rho_reference,t.chi500,nothing,b.anchor)
    @test all(iszero,dm[1,:,:])                                                  # δm₁ = 0
end

@testset "Density backend: frozen boundary values kept for a restart ($kind, $(opts))" for (kind,opts) in (
        (:log10tau500,(;)),(:log10m,(;)),(:log10tau500,(;anchor=:native_level)),(:log10m,(;anchor=:top)),(:z_m,(;)))
    b,d,ctx=_db_prepare(tab,eos,_db_atmosphere(tab,kind;field=true);opts...)
    state=equilibrium_run_state(b)
    @test state.kind===:density_backend && state.mode===kind && state.anchor==DB._anchor_type_name(b.anchor)
    kind===:log10m ? (@test state.top_column_mass===nothing) : (@test state.top_column_mass==b.vertical.m_top)
    f0=_db_at!(b,d,ctx,copy(d.local_atmosphere.temperature))
    # a run that prepared other values (as from another initial atmosphere) gets the checkpoint's back, not recomputed
    other=_db_atmosphere(tab,kind;field=true); other.temperature.*=1.03; other.rho.*=1.1
    b2,d2,_=_db_prepare(tab,eos,other;opts...)
    copyto!(d2.local_atmosphere.temperature,d.local_atmosphere.temperature); d2.local_atmosphere.rho.=d.local_atmosphere.rho
    b2.rho_reference.=b.rho_reference
    @test !isequal(equilibrium_run_state(b2),state)
    @test restore_equilibrium_run_state!(b2,state,d2,ctx)
    @test isequal(equilibrium_run_state(b2),state) && !b2.stamped
    @test_throws ArgumentError equilibrium_jvp!(AtmosphereCotangent(d2.local_atmosphere),b2,d2,ctx)      # reconstruct first
    f2=_db_at!(b2,d2,ctx,copy(d.local_atmosphere.temperature))
    @test f2==f0                                                                   # the same frozen values: the same state
    # the provenance (TOML and HDF5 attributes) reports the restored values, not those b2 prepared
    pr=b2.provenance; @test !haskey(b.provenance,"boundary_values_source")
    @test occursin("checkpoint",pr["boundary_values_source"]) && pr["anchor"]==describe_anchor(b2.anchor)
    if b2.anchor isa TotalPressureAnchor
        @test pr["ptot_reference_pa"]==exp(state.ln_ptot_reference) && pr["ptot_gauge_m"]==state.ptot_gauge_m
        @test pr["ptot_reference_pa"]==b.provenance["ptot_reference_pa"] && !haskey(pr,"ptot_columns_below")
    end
    b2.anchor isa NativeLevelAnchor && @test pr["anchor_value"]==state.anchor_value && pr["anchor_value_source"]=="the checkpoint"
    kind===:log10m || @test pr["top_column_mass"]=="the checkpoint's frozen m1"
    attributes=DB.density_output_attributes(pr)
    @test attributes["density_boundary_values_source"]==pr["boundary_values_source"]
    b2.anchor isa TotalPressureAnchor && @test attributes["density_ptot_reference_pa"]==exp(state.ln_ptot_reference)
    # refusals: no state, another mode or anchor; other backends refuse a density state
    @test_throws ArgumentError restore_equilibrium_run_state!(b2,nothing,d2,ctx)
    @test_throws ArgumentError restore_equilibrium_run_state!(b2,merge(state,(anchor="tau_unity",)),d2,ctx)
    @test_throws ArgumentError restore_equilibrium_run_state!(b2,merge(state,(mode=:other,)),d2,ctx)
    @test_throws ArgumentError restore_equilibrium_run_state!(nothing,state,d2,ctx)
    @test !restore_equilibrium_run_state!(nothing,nothing,d2,ctx)
end

@testset "Density backend: reference-height source kept through a restart ($anchor)" for anchor in (:native_level,:top)
    a=_db_atmosphere(tab,:log10tau500); nx,ny=size(a.temperature,2),size(a.temperature,3)
    zref=[100.0*x-50.0*y for x in 1:nx, y in 1:ny]
    b,d,ctx=_db_prepare(tab,eos,a;anchor,reference_heights=zref)
    state=equilibrium_run_state(b); @test b.anchor.source===:dataset && state.z_reference_source=="dataset"
    # the resumed run is configured with zero reference heights: the map and its source come from the checkpoint
    b2,d2,_=_db_prepare(tab,eos,_db_atmosphere(tab,:log10tau500);anchor,reference_heights=:zero)
    @test b2.anchor.source===:zero
    @test restore_equilibrium_run_state!(b2,state,d2,ctx)
    @test b2.anchor.source===:dataset && b2.anchor.z_reference==b.anchor.z_reference
    @test describe_anchor(b2.anchor)==describe_anchor(b.anchor) && !occursin("zero in every column",describe_anchor(b2.anchor))
    @test occursin("z_reference_m dataset",b2.provenance["reference_heights_source"])
    # a checkpoint that did not record the source
    old=NamedTuple(k=>getfield(state,k) for k in keys(state) if k!==:z_reference_source)
    b3,d3,_=_db_prepare(tab,eos,_db_atmosphere(tab,:log10tau500);anchor,reference_heights=:zero)
    @test restore_equilibrium_run_state!(b3,old,d3,ctx) && b3.anchor.source===:checkpoint
    @test occursin("solver checkpoint",describe_anchor(b3.anchor))
end

@testset "Density backend: experimental EOS-table χ₅₀₀" begin
    b,d,ctx=(@test_logs (:warn,r"EXPERIMENTAL") match_mode=:any _db_prepare(tab,eos,_db_atmosphere(tab,:log10tau500);chi500=:eos_table,
        experimental_eos_table_chi500=true))
    @test b.continuum===nothing && b.provenance["chi500_source"]=="eos_table_experimental"
    err,dot_err=_db_check_derivatives(b,d,ctx)
    @info "density backend derivatives (EOS-table χ₅₀₀)" fd_rel_chi500=err[:chi500] fd_rel_z=err[:z] dot_rel=dot_err
    @test err[:chi500]<1e-7 && err[:z]<1e-7 && dot_err<1e-10
end

@testset "Density backend: checkpoint reference ID covers the prescribed fields" begin
    a=_db_atmosphere(tab,:log10tau500); id0=DB._atmosphere_reference_id(a); idd=DB._atmosphere_reference_id(a;prescribed_density=true)
    @test idd!=id0
    for f in (:rho,:ne)
        c=deepcopy(a); getfield(c,f)[2,1,1]*=1.01
        @test DB._atmosphere_reference_id(c)==id0                                  # HSEMHS runs: ρ and nₑ are not inputs
        @test DB._atmosphere_reference_id(c;prescribed_density=true)!=idd          # [density]: they are
    end
end

@testset "Density backend: given hydrogen populations refused (LTE)" begin
    _db_hydrogen_refused(tab,eos,"lte")
end
end
else
    @info "HSEMHS EOS table not found; skipping the LTE density backend tests" DB_LTE_TABLE
end

# independent of the LTE table: the NLTE table carries its own hydrogen (no Wittmann library)
if isfile(DB_NLTE_TABLE)
    nlte=WittBifrostEOS.load_table(DB_NLTE_TABLE;model="nlte")
    @testset "Density backend: NLTE EOS hydrogen ($kind)" for kind in (:log10tau500,:log10m)
        b,d,ctx=_db_prepare(nlte,nothing,_db_atmosphere(nlte,kind);eos_model="nlte")
        @test synthesis_hydrogen(b) isa NLTEHydrogenState && synthesis_hydrogen(b)===b.hydrogen
        err,dot_err=_db_check_derivatives(b,d,ctx)
        @info "density backend derivatives (NLTE hydrogen, $kind)" fd_rel_pgas=err[:pgas] fd_rel_chi500=err[:chi500] fd_rel_z=err[:z] dot_rel=dot_err
        @test err[:pgas]<1e-7 && err[:chi500]<1e-7 && err[:z]<1e-7 && dot_err<1e-10
    end
    @testset "Density backend: NLTE EOS hydrogen, EOS nₑ ($kind)" for kind in (:log10tau500,:z_m)
        a=_db_atmosphere(nlte,kind); a.ne=nothing
        b,d,ctx=_db_prepare(nlte,nothing,a;eos_model="nlte",electron_density=:eos)
        al=d.local_atmosphere
        @test al.ne≈reshape([exp(WittBifrostEOS.state(nlte,log(al.temperature[i]),log(al.pgas[i]))[2]) for i in eachindex(al.ne)],size(al.ne)) rtol=1e-13
        err,dot_err=_db_check_derivatives(b,d,ctx)
        @info "density backend derivatives (NLTE hydrogen, EOS nₑ, $kind)" fd_rel_pgas=err[:pgas] fd_rel_ne=err[:ne] fd_rel_chi500=err[:chi500] fd_rel_z=err[:z] dot_rel=dot_err
        @test err[:pgas]<1e-7 && err[:ne]<1e-7 && err[:chi500]<1e-7 && err[:z]<1e-7 && dot_err<1e-10
    end
    @testset "Density backend: given hydrogen populations refused (NLTE)" begin
        _db_hydrogen_refused(nlte,nothing,"nlte")
    end
else
    @info "HSEMHS_NLTE_EOS_TABLE not set; skipping the NLTE density-backend tests"
end
