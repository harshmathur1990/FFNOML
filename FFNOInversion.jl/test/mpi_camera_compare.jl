# Compares the outputs of mpi_camera_worker.jl on 1 and 2 ranks: julia --project test/mpi_camera_compare.jl OUT1 OUT2
using Serialization
a=deserialize(ARGS[1]); b=deserialize(ARGS[2])
close(x,y)=isapprox(x,y;rtol=1e-10,atol=1e-14)
ok=a.start==b.start && close(a.jtjv,b.jtjv) && close(a.objective,b.objective) && close(a.parameters,b.parameters)
ok || error("mpi_camera_worker results differ between rank counts: objective $(a.objective) vs $(b.objective)")
println("MPI_CAMERA_COMPARE_OK objective=$(a.objective)")
