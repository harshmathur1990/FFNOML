using Test
using Serialization

# Compare the results of mpi_charge_conservation_worker.jl for the rank counts given: `julia
# test/mpi_charge_conservation_compare.jl OUT 1 2 3 4`. Every per-cell step is local, so the results must be identical.
out=ARGS[1]; counts=parse.(Int,ARGS[2:end])
results=[deserialize("$(out)_n$(R).jls") for R in counts]
@testset "charge conservation independent of the rank count" begin
    reference=results[1]
    for (R,r) in zip(counts[2:end],results[2:end])
        @test r.iterations==reference.iterations
        @test r.history==reference.history
        @test r.ne==reference.ne && r.pgas==reference.pgas && r.logtau500==reference.logtau500 && r.h_neutral==reference.h_neutral
        @test all(r.populations[s]==reference.populations[s] for s in keys(reference.populations))
        @test all(r.fields[k]==reference.fields[k] for k in keys(reference.fields))
    end
end
