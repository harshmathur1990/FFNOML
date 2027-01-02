using Test
using FFNOInversion
using LinearAlgebra
import Muspel
import WittBifrostEOS

# The prescribed-density backend across ranks: `mpiexec -n R julia --project test/mpi_density_backend_worker.jl` (R = 1,
# 2, 3; x slabs, nx = 7 gives uneven splits). Rank 0 also runs the backend serially on the whole map and broadcasts the
# result; every rank compares its tile's reconstruction, tangent and adjoint with it, and the collective rejection of a
# trial that leaves the table on one rank only. Preparation inputs invalid on one rank only must stop every rank. The
# hydrogen: the NLTE table's when HSEMHS_NLTE_EOS_TABLE is set (optional), else the LTE table (HSEMHS_EOS_TABLE) with the
# Wittmann library, built once by rank 0.

const NLTE_TABLE=get(ENV,"HSEMHS_NLTE_EOS_TABLE","")
const LTE_TABLE=get(ENV,"HSEMHS_EOS_TABLE","")
isfile(NLTE_TABLE) || isfile(LTE_TABLE) || error("set HSEMHS_EOS_TABLE (or the optional HSEMHS_NLTE_EOS_TABLE)")
include(joinpath(@__DIR__,"density_backend_atmospheres.jl"))

context=initialize_parallel(options=ParallelOptions(enabled=true,decomposition=:x_slabs,min_columns_per_rank=1,
    threads_per_rank=Threads.nthreads()))
R=context.size
const MODEL=isfile(NLTE_TABLE) ? "nlte" : "lte"
tab=MODEL=="nlte" ? WittBifrostEOS.load_table(NLTE_TABLE;model="nlte") : WittBifrostEOS.load_table(LTE_TABLE)
# one library for the LTE hydrogen, in a temporary directory the ranks share (one node)
eos=MODEL=="nlte" ? nothing : WittmannEOS(mpi_broadcast(isroot(context) ? WittBifrostEOS.build_libwitt(mktempdir()) : nothing,context),
    joinpath(@__DIR__,"..","..","scripts","pf_Kurucz.input"))
isroot(context) && println("density backend worker: $(MODEL) EOS hydrogen")
nx,ny=7,3

"""Fields, tangent and adjoint of a backend on its distributed atmosphere, the direction and cotangents from global indices."""
function evaluate(b,d,ctx)
    a=d.local_atmosphere; xr=d.tile.xrange; yr=d.tile.yrange
    g(p)=[sin(p+0.7k+1.3(first(xr)+i-1)+0.5(first(yr)+j-1)) for k in axes(a.temperature,1),i in axes(a.temperature,2),j in axes(a.temperature,3)]
    field=a.magnetic_field!==nothing
    t=AtmosphereCotangent(a); t.temperature.=0.01 .* a.temperature .* g(0.1)
    field && (t.magnetic_field.Bx.=0.01 .* g(0.5); t.magnetic_field.Bz.=0.01 .* g(0.6))
    corrected=a.delta_logrho!==nothing; corrected && (t.delta_logrho.=0.02 .* g(0.7))
    equilibrium_jvp!(t,b,d,ctx)
    bar=AtmosphereCotangent(a); bar.pgas.=g(0.2)./a.pgas; bar.chi500.=g(0.3)./a.chi500; bar.z.=g(0.4)./1e5; bar.ne.=g(0.45)./a.ne
    equilibrium_vjp!(bar,b,d,ctx)
    (pgas=copy(a.pgas),chi500=copy(a.chi500),z=copy(a.z),logtau500=copy(a.logtau500),ne=copy(a.ne),dne=copy(t.ne),dpgas=copy(t.pgas),dchi500=copy(t.chi500),
        dz=copy(t.z),Tbar=copy(bar.temperature),Bxbar=field ? copy(bar.magnetic_field.Bx) : zeros(size(a.z)),
        Bzbar=field ? copy(bar.magnetic_field.Bz) : zeros(size(a.z)),rho=copy(a.rho),drho=copy(t.rho),
        qbar=corrected ? copy(bar.delta_logrho) : zeros(size(a.z)))
end

ts=@testset "density backend n=$R" begin
    for (kind,opts,field) in ((:log10tau500,(;),false),(:log10tau500,(;),true),(:log10m,(;),true),(:log10m,(;anchor=:native_level),false),
            (:log10tau500,(;anchor=:native_level),true),(:log10m,(;anchor=:tau_unity),false),(:z_m,(;),false),
            (:log10tau500,(;electron_density=:eos),true),(:log10m,(;electron_density=:eos),false),(:z_m,(;electron_density=:eos),false),
            (:log10tau500,(;correction=:delta_logrho),true),(:log10m,(;correction=:delta_logrho,anchor=:native_level),false),
            (:z_m,(;correction=:delta_logrho,electron_density=:eos),false))
        options=DensityBackendOptions(;eos_table=tab,eos_model=MODEL,opts...)
        root=isroot(context) ? density_test_atmosphere(tab,kind;nx,ny,field) : nothing
        isroot(context) && get(opts,:electron_density,:prescribed)===:eos && (root.ne=nothing)       # nₑ from the EOS
        isroot(context) && get(opts,:correction,:none)===:delta_logrho &&                            # q, from global indices
            (root.delta_logrho=[0.05*sin(0.3k+0.8i-0.4j) for k in axes(root.temperature,1),i in 1:nx,j in 1:ny])
        serial=if isroot(context)
            sc=serial_context(options=ParallelOptions(threads_per_rank=Threads.nthreads()))
            sd=distribute_atmosphere(Float64,deepcopy(root),sc)
            sb=prepare_density_equilibrium(options,sd,sc;synthesis_eos=eos)
            (fields=evaluate(sb,sd,sc),anchor=sb.anchor===nothing ? NaN : hasproperty(sb.anchor,:value) ? sb.anchor.value : NaN,
                state=equilibrium_run_state(sb))
        else
            nothing
        end
        serial=mpi_broadcast(serial,context)
        d=distribute_atmosphere(Float64,root,context)
        b=prepare_density_equilibrium(options,d,context;synthesis_eos=eos)
        @test isnan(serial.anchor) || isapprox(b.anchor.value,serial.anchor;rtol=1e-14)
        # the collective frozen values: P_ref (a median over all columns), the gauge (a mean), the gathered maps
        mystate=mpi_broadcast(equilibrium_run_state(b),context)
        @test mystate.ln_ptot_reference===serial.state.ln_ptot_reference || (isnan(mystate.ln_ptot_reference) && isnan(serial.state.ln_ptot_reference))
        @test isnan(mystate.ptot_gauge_m) ? isnan(serial.state.ptot_gauge_m) : isapprox(mystate.ptot_gauge_m,serial.state.ptot_gauge_m;rtol=1e-12)
        @test mystate.top_column_mass==serial.state.top_column_mass
        mystate.z_reference===nothing || @test maximum(abs.(mystate.z_reference.-serial.state.z_reference))<=1e-9*maximum(abs,serial.state.z_reference)
        # a restart on R ranks from the serial run's checkpointed state: each rank takes its tile, the state is the serial one
        @test restore_equilibrium_run_state!(b,serial.state,d,context)
        @test reconstruct_equilibrium!(b,d,context).valid
        mine=evaluate(b,d,context); xr=d.tile.xrange; yr=d.tile.yrange
        for f in propertynames(mine)
            ref=getproperty(serial.fields,f)[:,xr,yr]; e=maximum(abs.(getproperty(mine,f).-ref))/max(maximum(abs,ref),1e-300)
            e<1e-12 || @info "rank difference" kind opts f R e
            @test e<1e-12
        end
        @test mine.pgas==serial.fields.pgas[:,xr,yr] && mine.chi500==serial.fields.chi500[:,xr,yr]   # column-local: bitwise
        # a trial outside the table on the last rank only: rejected on every rank, then the next valid one is correct
        a=d.local_atmosphere; T0=copy(a.temperature)
        context.rank==context.size-1 && (a.temperature[3,1,1]=40.0)
        o=reconstruct_equilibrium!(b,d,context)
        @test !o.valid && o.reason===:eos_out_of_envelope && o.detail.out_of_table==1
        copyto!(a.temperature,T0)
        @test reconstruct_equilibrium!(b,d,context).valid && a.pgas==mine.pgas && a.z==mine.z
    end
    # a preparation input invalid on the last rank's tile only (a reference height, a top column mass): every rank throws,
    # the failing one its own message, the others naming it; none waits in a collective, and the next preparation works
    bad_zref=zeros(nx,ny); bad_zref[nx,1]=NaN
    bad_m1=fill(1e-3,nx,ny); bad_m1[nx,ny]=-1.0
    for (opts,what) in (((;anchor=:native_level,reference_heights=bad_zref),"reference heights must be finite"),
                        ((;top_column_mass=bad_m1),"top column mass must be finite and positive"))
        root=isroot(context) ? density_test_atmosphere(tab,:log10tau500;nx,ny) : nothing
        d=distribute_atmosphere(Float64,root,context)
        err=try prepare_density_equilibrium(DensityBackendOptions(;eos_table=tab,eos_model=MODEL,opts...),d,context;synthesis_eos=eos); nothing catch e; e end
        @test err isa ArgumentError && occursin(what,err.msg)
        @test context.rank==context.size-1 ? !occursin("failed on rank",err.msg) : occursin("failed on rank $(context.size-1)",err.msg)
    end
    root=isroot(context) ? density_test_atmosphere(tab,:log10tau500;nx,ny) : nothing
    d=distribute_atmosphere(Float64,root,context)
    b=prepare_density_equilibrium(DensityBackendOptions(;eos_table=tab,eos_model=MODEL),d,context;synthesis_eos=eos)
    @test reconstruct_equilibrium!(b,d,context).valid
end
isroot(context) && println("MPI_DENSITY_BACKEND_DONE ranks=$R eos=$MODEL")
finalize_parallel!(context)
