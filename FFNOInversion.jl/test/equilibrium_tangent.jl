using Test, FFNOInversion, Random, LinearAlgebra
import HSEMHS

const TANGENT_EOS_TABLE=get(ENV,"HSEMHS_EOS_TABLE","/mn/stornext/d9/data/harshm/data/hsemhs/cache/eos_table_fullz.h5")
if isfile(TANGENT_EOS_TABLE)
@testset "Recorded HSE tangent matches its adjoint" begin
    F=FFNOInversion;rng=MersenneTwister(531)
    mpi=get(ENV,"HSE_TANGENT_MPI","0")=="1"
    context=initialize_parallel(options=ParallelOptions(enabled=mpi,decomposition=:x_slabs,
        min_columns_per_rank=1,threads_per_rank=Threads.nthreads()))
    table=TANGENT_EOS_TABLE;nx=mpi ? 8 : 3
    for kind in (:log10tau500,:log10m),align in ("none","ptot")
        axis=collect(range(-7.0,1.4;length=24));shape=(24,nx,2)
        grid=Grid3D(VerticalAxis(kind,axis),40e3 .*collect(0:nx-1),40e3 .*collect(0:1))
        temp=[4500+1500*exp10(min(axis[k],0.5)/2)+25i+9j for k in 1:24,i in 1:nx,j in 1:2]
        B=MagneticField3D(fill(0.01,shape),fill(0.02,shape),fill(0.03,shape))
        a=Atmosphere3D(grid,temp,zeros(shape),zeros(shape),zeros(shape),zeros(shape);magnetic_field=B)
        distributed=distribute_atmosphere(Float64,a,context)
        mode=kind===:log10m ? :column_hse_logm : :column_hse_ltau
        cfg=EquilibriumConfig("HSEMHS",:column_hse,mode,274.,table,:reject_trial,HSEMHS.ColumnTauOptions(;align),nothing)
        backend=prepare_equilibrium(cfg,distributed,context);set_equilibrium_record!(backend,true)
        @test reconstruct_equilibrium!(backend,distributed,context).valid
        ws=backend.workspace;direction=randn(rng,size(ws.tape.lnT)).*0.01
        bd=ntuple(_->randn(rng,size(direction)).*0.001,3)
        tangent=HSEMHS.tangent_embedded!(ws,direction;Bx=bd[1],By=bd[2],Bz=bd[3])
        for field in HSEMHS.COTANGENT_FIELDS
            bar=HSEMHS.EquilibriumCotangent(ws)
            getfield(bar,field).=randn(rng,size(direction))
            adjoint=HSEMHS.adjoint_embedded!(ws,bar)
            lhs=allreduce_sum(sum(getfield(bar,field).*getfield(tangent,field)),context)
            rhs=allreduce_sum(sum(adjoint.lnT.*direction)+sum(adjoint.Bx.*bd[1])+sum(adjoint.By.*bd[2])+sum(adjoint.Bz.*bd[3]),context)
            @test isapprox(lhs,rhs;rtol=2e-8,atol=1e-8)
        end
        close_equilibrium!(backend)
    end
end
else
    @info "HSEMHS EOS table not found; skipping recorded tangent tests" TANGENT_EOS_TABLE
end
