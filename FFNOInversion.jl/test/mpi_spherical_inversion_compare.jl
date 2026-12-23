# Compares the outputs of test/mpi_spherical_inversion_worker.jl for every rank and thread count in OUTDIR: the objective,
# gradient, Gauss-Newton product and |Jv| agree to 1e-10 relative.
using Serialization, LinearAlgebra
files = sort(filter(f -> startswith(f, "inversion_") && endswith(f, ".jls"), readdir(ARGS[1])))
length(files) >= 2 || error("need at least two runs of mpi_spherical_inversion_worker.jl in $(ARGS[1])")
reference = deserialize(joinpath(ARGS[1], files[1])); worst = 0.0
for f in files[2:end]
    r = deserialize(joinpath(ARGS[1], f))
    for kind in (:spherical, :mixed, :framed), part in (:objective, :gradient, :gauss_newton, :jv_norm)
        a = getfield(r[kind], part); b = getfield(reference[kind], part)
        difference = norm(a .- b) / norm(b); global worst = max(worst, difference)
        difference <= 1e-10 || error("spherical inversion $kind $part of $f differs from $(files[1]) by $difference")
    end
end
println("MPI_SPHERICAL_INVERSION_COMPARE_OK largest relative difference $worst over ", join(files, ", "))
