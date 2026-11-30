#=
Float64-only diagnostic for the STiC Hermite limiter at a flat control column.
Run with julia --project=FFNOInversion.jl scripts/check_flat_node_derivative.jl.
No atmosphere, population network, GPU, or equilibrium solver is involved.
=#
using FFNOInversion, LinearAlgebra

nodes=collect(range(-8.0,1.5;length=10))
depth=collect(range(-8.0,1.5;length=96))
values=zeros(10); cotangent=cos.((1:96)./9); direction=sin.(1:10)
pullback=zeros(10)
FFNOInversion._hermite_column_vjp!(pullback,zeros(10),zeros(3,10),nodes,values,depth,cotangent)
adjoint=dot(pullback,direction)
println("step,adjoint,directional_difference,relative_error")
for step in (1e-2,1e-3,1e-4)
    plus=zeros(96); minus=zeros(96)
    FFNOInversion._hermite_column!(plus,zeros(10),nodes,values.+step.*direction,depth)
    FFNOInversion._hermite_column!(minus,zeros(10),nodes,values.-step.*direction,depth)
    finite=dot(cotangent,plus.-minus)/(2step)
    println(join((step,adjoint,finite,abs(adjoint-finite)/max(abs(adjoint),abs(finite))),','))
end
