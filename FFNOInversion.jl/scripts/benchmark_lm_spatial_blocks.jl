# CPU-only manufactured curvature benchmark; this is not a solar inversion.
# Run with the FFNOInversion project, optionally redirecting stdout to a CSV file.
using FFNOInversion, LinearAlgebra
F=FFNOInversion
BLAS.set_num_threads(1)
nodes=[-6.,-4.,-2.,0.]
specs=[ControlMapSpec(variable,NodeField(fill(5000.,4,4,4),nodes);
    lower=1.,upper=10000.,scale=1000.) for variable in (:temperature,:vz)]
layout=ControlMapLayout(specs);n=layout.parameter_count
spatial=F._lm_control_blocks(layout,64;shape=(2,2,2))
columns=F._lm_control_blocks(layout,64;shape=(1,1,0))
# Strong coherent modes span neighbouring columns in each tile; a weak mode
# crosses tile boundaries. J is an independent exact factor of this curvature.
gram=0.02Matrix{Float64}(I,n,n)
for b in spatial
    gram[b,b].+=100/length(b)
end
global_mode=sin.(0.17.*collect(1:n));global_mode./=norm(global_mode)
gram.+=0.1.*(global_mode*global_mode')
scales=10.0.^range(-1.,1.;length=n)
gram=Diagonal(scales)*gram*Diagonal(scales)
jacobian=Matrix(cholesky(Hermitian(gram)).U)
rhs=cos.(0.37.*collect(1:n));context=serial_context(options=ParallelOptions(threads_per_rank=Threads.nthreads()))
lambda=0.01;rho=0.5
println("seed,probes,preconditioner,cg_iterations,relative_residual,reason")
for seed in 1:5, probes in (2,8,16)
    signs=Matrix{Float64}(undef,n,probes)
    for j in 1:probes, i in 1:n
        signs[i,j]=F._splitmix64(UInt64(i)⊻(UInt64(j)<<32)⊻(UInt64(seed)<<48))>>63==1 ? 1. : -1.
    end
    sketch=sqrt(2/probes).*(jacobian'*signs)
    diagonal=vec(sum(abs2,sketch;dims=2))
    diagonal.=max.(diagonal,maximum(diagonal)*1e-3)
    normal=2gram+lambda*Diagonal(diagonal)
    for (name,preconditioner) in (
        ("diagonal",(1+lambda).*diagonal),
        ("column",F._lm_block_preconditioner(columns,diagonal,sketch,falses(n),lambda,rho)),
        ("spatial",F._lm_block_preconditioner(spatial,diagonal,sketch,falses(n),lambda,rho)))
        cg=F.lm_pcg(v->normal*v,rhs,preconditioner,context;relative_tolerance=1e-8,max_iterations=512)
        relative=norm(normal*cg.step-rhs)/norm(rhs)
        cg.reason===:tolerance && relative<1e-7 || error("manufactured solve failed: $name, seed=$seed, probes=$probes, residual=$relative")
        println(join((seed,probes,name,cg.iterations,relative,cg.reason),','))
    end
end
