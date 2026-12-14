using Test
using Serialization

# `julia --project test/mpi_rank_mesh_compare.jl OUT` after test/mpi_rank_mesh_worker.jl ran for R = 1, 2, 3.
out=ARGS[1]
@testset "per-rank population mesh independent of the rank count" begin
    runs=[deserialize("$(out)_n$(R).jls") for R in 1:3]
    for name in keys(runs[1]), R in 2:3
        @test runs[R][name].mesh==runs[1][name].mesh
        @test runs[R][name].populations==runs[1][name].populations
        @test runs[R][name].jvp==runs[1][name].jvp
        @test runs[R][name].vjp==runs[1][name].vjp
    end
end
