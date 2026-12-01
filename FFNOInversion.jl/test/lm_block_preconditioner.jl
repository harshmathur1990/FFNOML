using Test, FFNOInversion, LinearAlgebra, Random

@testset "LM block-diagonal preconditioner" begin
    F=FFNOInversion;rng=MersenneTwister(812)
    spec(variable,nz,nx,ny)=ControlMapSpec(variable,
        NodeField(fill(variable===:temperature ? 5000. : 100.,nz,nx,ny),collect(range(-7.,0.;length=nz)));
        lower=1.,upper=10000.,scale=1000.)
    layout=ControlMapLayout(spec(:temperature,3,2,1),spec(:vz,2,2,1),spec(:vturb,2,1,1))
    blocks=F._lm_control_blocks(layout,64)
    @test blocks==[[1,2,3,7,8],[4,5,6,9,10],[11,12]]
    split=F._lm_control_blocks(layout,3)
    @test maximum(length,split)==3
    @test sort(vcat(split...))==collect(1:12)
    @test_throws ArgumentError F._lm_control_blocks(layout,0)
    sketch=randn(rng,12,3);diagonal=max.(vec(sum(abs2,sketch;dims=2)),0.2)
    rhs=randn(rng,12);rho=0.5
    for damping in (0.,0.01,4.), fixed in (Int[],[2,7,11],collect(1:12))
        active=falses(12);active[fixed].=true
        m=F._lm_block_preconditioner(blocks,diagonal,sketch,active,damping,rho)
        out=similar(rhs);F._lm_precondition!(out,m,rhs)
        expected=zeros(12)
        for block in blocks
            free=filter(i->!active[i],block)
            isempty(free) && continue
            matrix=Diagonal((1+damping-rho).*diagonal[free])+rho.*sketch[free,:]*sketch[free,:]'
            @test isposdef(Hermitian(matrix))
            expected[free].=matrix\rhs[free]
        end
        @test out≈expected rtol=2e-12 atol=2e-12
        @test all(iszero,out[active])
    end
    # Zero shrinkage is exactly the previous Jacobi inverse.
    m=F._lm_block_preconditioner(blocks,diagonal,sketch,falses(12),0.3,0.)
    out=similar(rhs);F._lm_precondition!(out,m,rhs)
    @test out≈rhs./(1.3.*diagonal)
    # Independent blocks have no influence on one another.
    impulse=zeros(12);impulse[1]=1
    F._lm_precondition!(out,m,impulse)
    @test all(iszero,out[setdiff(1:12,blocks[1])])
    @test_throws ArgumentError F._lm_block_preconditioner(blocks,zeros(12),sketch,falses(12),0.1,rho)
    @test F._solver(Dict("method"=>"lm","preconditioner"=>"diagonal")).preconditioner===:diagonal
    @test F._solver(Dict("method"=>"lm","preconditioner"=>"block_diagonal")).preconditioner===:block_diagonal
    @test_throws ArgumentError F._solver(Dict("method"=>"lm","preconditioner"=>"bad"))
    @test_throws ArgumentError F._validate(LMSolverOptions(preconditioner_block_size=0))
    @test_throws ArgumentError F._validate(LMSolverOptions(preconditioner_shrinkage=1.))

    # A correlated manufactured block: exact preconditioning takes one CG step.
    context=serial_context(options=ParallelOptions(threads_per_rank=Threads.nthreads()))
    try
        v=randn(rng,12,3);d=vec(sum(abs2,v;dims=2));lambda=0.1
        matrix=Matrix(Diagonal((1+lambda-rho).*d)+rho.*v*v')
        block=F._lm_block_preconditioner([collect(1:12)],d,v,falses(12),lambda,rho)
        cg=F.lm_pcg(x->matrix*x,rhs,block,context;relative_tolerance=1e-11,max_iterations=20)
        jacobi=F.lm_pcg(x->matrix*x,rhs,(1+lambda).*d,context;relative_tolerance=1e-11,max_iterations=20)
        @test cg.reason===:tolerance
        @test cg.iterations==1
        @test cg.iterations<jacobi.iterations
        @test cg.step≈matrix\rhs rtol=1e-11
    finally
        finalize_parallel!(context)
    end
end
