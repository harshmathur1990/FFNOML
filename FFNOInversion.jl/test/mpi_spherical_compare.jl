# Compares the outputs of test/mpi_spherical_worker.jl for every rank and thread count in OUTDIR: all bit-identical.
using Serialization
files = sort(filter(f -> startswith(f, "spherical_") && endswith(f, ".jls"), readdir(ARGS[1])))
length(files) >= 2 || error("need at least two runs of mpi_spherical_worker.jl in $(ARGS[1])")
reference = deserialize(joinpath(ARGS[1], files[1]))
for f in files[2:end]
    r = deserialize(joinpath(ARGS[1], f))
    for kind in (:tiles, :strips), part in (:units, :forward, :direct, :jvp, :vjp)
        getfield(r[kind], part) == getfield(reference[kind], part) ||
            error("spherical view $kind $part of $f differs from $(files[1])")
    end
end
println("MPI_SPHERICAL_COMPARE_OK ", join(files, ", "))
