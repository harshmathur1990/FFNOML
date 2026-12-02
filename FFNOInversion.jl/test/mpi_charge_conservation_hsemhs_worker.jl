using Test
using FFNOInversion
using Serialization

# Charge conservation for T on heights after HSEMHS's column HSE (column-hse-z): HSEMHS sets P and ρ once, then nₑ is
# iterated with ρ fixed (docs/charge-conservation/README.md). `mpiexec -n R julia --project
# test/mpi_charge_conservation_hsemhs_worker.jl OUT LIBDIR [balance|rate_equations]` (R = 1, 2, 3; x slabs, NX = 9). Rank 0
# serializes the gathered results to OUT_n<R>.jls for test/mpi_charge_conservation_compare.jl.

include(joinpath(@__DIR__,"charge_conservation_setup.jl"))

out=ARGS[1]; libdir=ARGS[2]; method=length(ARGS)>2 ? Symbol(ARGS[3]) : :balance
context=initialize_parallel(options=ParallelOptions(enabled=true,decomposition=:x_slabs,threads_per_rank=Threads.nthreads()))
R=context.size; F=FFNOInversion
eos=WittmannEOS(joinpath(libdir,"libwitt.$(Libdl.dlext)"),CHARGE_PF)
ts=@testset "charge conservation after HSEMHS column HSE ($method) n=$R" begin
    nz,nx,ny=30,9,3; zc=collect(range(2.0e6,-1.0e5;length=nz))
    root=isroot(context) ? begin
        T=[(zc[k]<5e5 ? 6200-4.4e-3*zc[k]-1200*(zc[k]/5e5)^2 : 4000+4500*tanh((zc[k]-5e5)/1e6))*(1+0.02sin(x-y)) for k in 1:nz,x in 1:nx,y in 1:ny]
        v=[300.0*sin(0.4k+x-y) for k in 1:nz,x in 1:nx,y in 1:ny]
        Atmosphere3D(Grid3D(VerticalAxis(:z_m,zc),collect(0.0:nx-1).*4.8e4,collect(0.0:ny-1).*4.8e4),T,v,-v,v,fill(1.0e3,nz,nx,ny))
    end : nothing
    distributed=distribute_atmosphere(Float64,root,context)
    eq=F.EquilibriumConfig("HSEMHS",:column_hse,:column_hse_z,274.0,CHARGE_EOS_TABLE,:abort,
        F.HSEMHS.ColumnZOptions(anchor=:bottom,P_ref=1.2e4),nothing)
    @test F._check_charge_conservation(charge_test_config(),eq,ViewGeometry(),nothing) isa ChargeConservationConfig
    backend=prepare_equilibrium(eq,distributed,context)
    @test reconstruct_equilibrium!(backend,distributed,context).valid
    a=distributed.local_atmosphere; rho=copy(a.rho); z=copy(a.z); ne0=copy(a.ne); p0=copy(a.pgas)
    workspace=HybridForwardWorkspace(Float64,distributed,[6.5628e-7],StokesSet(:I),Dict(:H=>6,:CA=>6))
    table=WittBifrostEOS.load_table(CHARGE_EOS_TABLE)
    mesh=isroot(context) ? MeshPopulationModel(ChargeTestHydrogen(30.0,1.0,1.3),charge_test_mesh_config(),table,274.0;native_z=true) : nothing
    models=CompositeDistributedPopulationModel(Dict(:H=>RootDistributedPopulationModel(mesh,6),
        :CA=>LocalDistributedPopulationModel(ChargeTestCalcium(),6)))
    atomfile=joinpath(get(ENV,"FFNO_ATOM_DIR","/mn/stornext/u3/harshm/Documents/WorkRepo/multi3d/input/atoms"),"atom.h6_tiago2.yaml")
    cc=method===:balance ? charge_test_config() : ChargeConservationConfig(15,1e-3,0.5,:secant,0.5,"",method,atomfile,2,2)
    populations=charge_conservation!(workspace,models,backend,distributed,context,cc,eos)
    summary=backend.provenance["charge_conservation"]
    @test summary["converged"]
    @test a.rho==rho && a.z==z                                          # HSEMHS's density and heights are kept
    @test backend.charge.ne_initial==ne0 && maximum(abs.(log10.(a.ne./ne0)))>0.01 && a.pgas!=p0
    nh=a.rho./F._GIVEN_MASS_PER_H_KG
    if method===:balance
        final=charge_balance(eos,a.temperature,a.h_proton./a.h_neutral,nh)
        @test a.ne≈final.ne rtol=1e-8
        @test a.pgas≈final.pgas rtol=1e-8
    else
        @test dropdims(sum(populations[:H];dims=4);dims=4)≈nh rtol=1e-10
        @test vec(a.ne)≈vec(populations[:H][:,:,:,6]).+vec(nh).*metal_electrons(eos,vec(a.temperature),vec(a.ne)) rtol=1e-8
    end
    @test a.chi500==F.given_chi500(a.temperature,a.ne,a.h_neutral,a.h_proton) && all(diff(a.logtau500;dims=1).>0)
    @test populations[:CA][:,:,:,2]≈a.ne.*0.2 rtol=1e-14
    g=gather_atmosphere(distributed,context)
    H=F._gather_populations(populations,distributed,context)
    fields=F._gather_charge_fields(backend,distributed,context)
    if isroot(context)
        serialize("$(out)_n$(R).jls",(ne=g.ne,pgas=g.pgas,logtau500=g.logtau500,h_neutral=g.h_neutral,populations=H,fields=fields,
            iterations=summary["iterations"],
            history=[(h["max_step_dex"],h["cells_above_tolerance"],h["damped_cells"]) for h in summary["history"]]))
    end
    close_equilibrium!(backend)
end
finalize_parallel!(context)
