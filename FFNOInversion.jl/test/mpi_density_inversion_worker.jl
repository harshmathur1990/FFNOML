using Test
using FFNOInversion
using LinearAlgebra
import Muspel
import WittBifrostEOS

# Inversions with the prescribed-density backend across ranks: `mpiexec -n R julia --project
# test/mpi_density_inversion_worker.jl` (R = 1, 2, 3; x slabs, nx = 7 gives uneven splits). Rank 0 also builds each problem
# serially and broadcasts its objective, adjoint gradient, residual products and one matrix-free LM step; every rank
# compares. The populations: the smooth CPU stand-in on every rank's mesh columns, and the FFNO service protocol (the fake
# FSDP backend of fake_fsdp_backend.jl on rank 0, through the population mesh).

const TABLE=get(ENV,"HSEMHS_EOS_TABLE","")
isfile(TABLE) || error("set HSEMHS_EOS_TABLE")
include(joinpath(@__DIR__,"density_inversion_fixtures.jl"))
include(joinpath(@__DIR__,"fake_fsdp_backend.jl"))

context=initialize_parallel(options=ParallelOptions(enabled=true,decomposition=:x_slabs,min_columns_per_rank=2,
    threads_per_rank=Threads.nthreads()))
R=context.size
tab=WittBifrostEOS.load_table(TABLE)
# one library, built by rank 0 in a temporary directory the ranks share (one node)
lib=mpi_broadcast(isroot(context) ? WittBifrostEOS.build_libwitt(mktempdir()) : nothing,context)
eos=WittmannEOS(lib,joinpath(@__DIR__,"..","..","scripts","pf_Kurucz.input"))
quiet(f)=(local v; mktemp() do _,io; redirect_stdout(io) do; v=f(); end; end; v)

"""The fake service on rank 0 behind the population mesh (its VJP is zero: only rank agreement is checked)."""
function fake_populations(servers)
    (s,mesh_options)->begin
        root=isroot(context_of[])
        inner=root ? (b=fake_fsdp_population_backend(levels=6,value=1.0f13,temperature_scaled=true); push!(servers,b[2]); b[1].root_model) : nothing
        mesh=root ? FFNOInversion.wrap_population_mesh(inner,mesh_options,tab;log=false) : nothing
        features=root ? mesh : FFNOInversion.wrap_population_mesh(FFNOInversion.MeshFeaturesOnly(),mesh_options,tab;log=false)
        RootDistributedPopulationModel(mesh,6,features)
    end
end
const context_of=Ref{Any}(nothing)

"""Objective, adjoint gradient, residual products along fixed vectors and one Krylov LM step of a problem."""
function summary(f;jvp=true)
    p=initial_parameters(f.layout).+[60.0,-40.0,30.0,50.0,-20.0,40.0,25.0,-35.0]
    e=quiet(()->evaluate_objective!(f.problem,f.layout,p,f.context)).components.total
    g=quiet(()->objective_gradient!(HybridAdjointObjectiveGradient(),f.problem,f.layout,p,f.context)).gradient
    jvp || return (objective=e,gradient=g)
    lin=quiet(()->FFNOInversion.coupled_residual_linearization(f.problem,f.layout,p,f.context))
    v=sin.(1:length(p)); jv=FFNOInversion.residual_jvp(lin,v)
    jtr=FFNOInversion.residual_vjp(lin,lin.residual)
    jvn=FFNOInversion.allreduce_sum(sum(abs2,jv),f.context)                 # the rank-local rows differ; their norm does not
    lm=quiet(()->lm_invert!(f.problem,f.layout,f.context;options=LMSolverOptions(linear_solver=:krylov,max_iterations=1,
        cg_max_iterations=10,curvature_probes=0)))
    (objective=e,gradient=g,jvp_norm=jvn,jtr=jtr,lm_parameters=lm.state.parameters,lm_objective=lm.state.objective)
end

ts=@testset "density inversion n=$R" begin
    for (kind,opts) in ((:log10tau500,(field=true,)),(:log10m,(;)),(:z_m,(;)),(:log10tau500,(view=ViewGeometry(0.7,30.0,:inclined),)))
        serial=if isroot(context)
            sc=serial_context(options=ParallelOptions(threads_per_rank=Threads.nthreads()))
            summary(quiet(()->density_inversion_problem(tab,eos,kind;context=sc,nx=7,ny=3,id="mpi-$kind",opts...)))
        else
            nothing
        end
        serial=mpi_broadcast(serial,context)
        mine=summary(quiet(()->density_inversion_problem(tab,eos,kind;context,nx=7,ny=3,id="mpi-$kind",opts...)))
        for name in propertynames(serial)
            e=norm(getproperty(mine,name).-getproperty(serial,name))/max(norm(getproperty(serial,name)),1e-300)
            e<1e-10 || @info "rank difference" kind opts name R e
            @test e<1e-10
        end
    end
    # the FFNO service on rank 0 (fake FSDP protocol), through the population mesh: objective and adjoint gradient
    servers=Any[]
    context_of[]=serial_context()
    serial=if isroot(context)
        summary(quiet(()->density_inversion_problem(tab,eos,:log10tau500;context=context_of[],nx=7,ny=3,lines=(:H,),
            populations=fake_populations(servers),id="mpi-fsdp"));jvp=false)
    else
        nothing
    end
    serial=mpi_broadcast(serial,context)
    context_of[]=context
    mine=summary(quiet(()->density_inversion_problem(tab,eos,:log10tau500;context,nx=7,ny=3,lines=(:H,),
        populations=fake_populations(servers),id="mpi-fsdp"));jvp=false)
    @test abs(mine.objective-serial.objective)<=1e-10*abs(serial.objective)
    @test norm(mine.gradient.-serial.gradient)<=1e-10*norm(serial.gradient)
end
isroot(context) && println("MPI_DENSITY_INVERSION_DONE ranks=$R")
finalize_parallel!(context)
