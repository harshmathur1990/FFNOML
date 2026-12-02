using Test
using FFNOInversion
using Serialization

# Charge conservation across ranks (docs/charge-conservation/README.md): `mpiexec -n R julia --project
# test/mpi_charge_conservation_worker.jl OUT LIBDIR [rate_equations]` (R = 1, 2, 3, 4; x slabs, NX = 9 splits unevenly). H goes through the
# cached mesh predictor (rank 0 predicts, every rank maps its own columns back), Ca through the generic path. Rank 0
# serializes the gathered nₑ, P, populations and per-cell fields to OUT_n<R>.jls, so the driver can compare rank counts.

include(joinpath(@__DIR__,"charge_conservation_setup.jl"))

out=ARGS[1]; libdir=ARGS[2]; method=length(ARGS)>2 ? Symbol(ARGS[3]) : :balance    # :rate_equations: 1.5D J per rank
context=initialize_parallel(options=ParallelOptions(enabled=true,decomposition=:x_slabs,threads_per_rank=Threads.nthreads()))
R=context.size
eos=WittmannEOS(joinpath(libdir,"libwitt.$(Libdl.dlext)"),CHARGE_PF)
ts=@testset "charge conservation n=$R" begin
    root=isroot(context) ? charge_test_atmosphere(nx=9,ny=3) : nothing
    distributed,backend,workspace=charge_test_state(root,eos,context)
    table=WittBifrostEOS.load_table(CHARGE_EOS_TABLE)
    mesh=isroot(context) ? MeshPopulationModel(ChargeTestHydrogen(30.0,3.0,1.3),charge_test_mesh_config(),table,274.0;native_z=true) : nothing
    models=CompositeDistributedPopulationModel(Dict(:H=>RootDistributedPopulationModel(mesh,6),
        :CA=>LocalDistributedPopulationModel(ChargeTestCalcium(),6)))
    atomfile=joinpath(get(ENV,"FFNO_ATOM_DIR","/mn/stornext/u3/harshm/Documents/WorkRepo/multi3d/input/atoms"),"atom.h6_tiago2.yaml")
    cc=method===:balance ? charge_test_config() : ChargeConservationConfig(15,1e-3,0.5,:secant,0.5,"",method,atomfile,2,2)
    populations=charge_conservation!(workspace,models,backend,distributed,context,cc,eos)
    @test backend.provenance["charge_conservation"]["converged"]
    g=distributed.global_grid; shape=(nlevels(g),length(g.x),length(g.y))
    a=gather_atmosphere(distributed,context)
    H=FFNOInversion._gather_populations(populations,distributed,context)
    fields=FFNOInversion._gather_charge_fields(backend,distributed,context)
    if isroot(context)
        serialize("$(out)_n$(R).jls",(ne=a.ne,pgas=a.pgas,logtau500=a.logtau500,h_neutral=a.h_neutral,populations=H,fields=fields,
            iterations=backend.provenance["charge_conservation"]["iterations"],
            history=[(h["max_step_dex"],h["cells_above_tolerance"],h["damped_cells"]) for h in backend.provenance["charge_conservation"]["history"]]))
    end
end
finalize_parallel!(context)
