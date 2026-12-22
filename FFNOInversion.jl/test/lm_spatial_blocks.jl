using Test, FFNOInversion, LinearAlgebra, Random

@testset "LM spatial control-grid blocks" begin
    F=FFNOInversion;rng=MersenneTwister(214)
    spec(variable,nodes,nx,ny;kind=:log10tau500)=ControlMapSpec(variable,
        NodeField(fill(variable===:temperature ? 5000. : 100.,length(nodes),nx,ny),nodes,kind);
        lower=1.,upper=10000.,scale=1000.)
    nodes=[-6.,-4.,-2.,0.]
    layout=ControlMapLayout(spec(:temperature,nodes,3,3),spec(:vz,nodes,3,3))
    blocks=F._lm_control_blocks(layout,64;shape=(2,2,2))
    @test length(blocks)==8
    @test sort(vcat(blocks...))==collect(1:72)
    @test length(unique(vcat(blocks...)))==72
    @test length.(blocks)==[16,8,8,4,16,8,8,4]
    @test first(blocks)==[1,2,37,38,5,6,41,42,13,14,49,50,17,18,53,54]
    # Decode packing independently: each block stays inside a 2x2x2 tile.
    owner=zeros(Int,72)
    for (b,indices) in enumerate(blocks)
        owner[indices].=b
        xyz=[Tuple(CartesianIndices((4,3,3))[mod1(i,36)]) for i in indices]
        @test length(unique((div(k-1,2),div(x-1,2),div(y-1,2)) for (k,x,y) in xyz))==1
    end
    @test owner[1]==owner[5]==owner[13] # different x/y columns are in the same block
    @test owner[1]!=owner[9]          # next spatial tile remains separate
    @test owner[1]!=owner[3]          # next depth tile remains separate
    @test_throws ArgumentError F._lm_control_blocks(layout,8;shape=(2,2,2))
    whole=F._lm_control_blocks(layout,64;shape=(2,2,0))
    @test length(whole)==4 && length(first(whole))==32

    # Undivided dimensions are balanced: fewest tiles within the shape, sizes differ by one.
    @test F._balanced_ranges(10,7)==[1:5,6:10]
    @test F._balanced_ranges(7,3)==[1:3,4:5,6:7]
    @test F._balanced_ranges(252,7)==[7i-6:7i for i in 1:36]
    @test sort(length.(F._balanced_ranges(250,7)))==vcat(fill(6,2),fill(7,34))
    @test F._balanced_ranges(4,100)==[1:4]
    ten=collect(range(-8.,1.;length=10))
    deep=ControlMapLayout(spec(:temperature,ten,7,1),spec(:vz,ten,7,1))
    tiles=F._lm_control_blocks(deep,100;shape=(3,1,7)) # 10 controls per column-plane pair
    @test length(tiles)==6
    @test length.(tiles)==[30,20,20,30,20,20] # x 3,2,2 and depth 5,5
    @test sort(vcat(tiles...))==collect(1:140)
    # The cap applies to the balanced tile (3*10=30), not the nominal 3*14.
    @test length(F._lm_control_blocks(deep,30;shape=(3,1,7)))==6
    @test_throws ArgumentError F._lm_control_blocks(deep,29;shape=(3,1,7))

    # Unequal variable node lists use physical native-coordinate planes.
    mixed=ControlMapLayout(spec(:temperature,[-8.,-4.,0.],2,1),spec(:vz,[-8.,0.],2,1))
    @test F._lm_control_blocks(mixed,64;shape=(2,1,2))==[[1,2,7,4,5,9],[3,8,6,10]]
    descending=ControlMapLayout(spec(:temperature,[0.,-4.,-8.],2,1),spec(:vz,[0.,-8.],2,1))
    @test F._lm_control_blocks(descending,64;shape=(2,1,2))==[[2,3,8,5,6,10],[1,7,4,9]]
    signed_zero=ControlMapLayout(spec(:temperature,[-2.,-0.,2.],1,1),spec(:vz,[-2.,0.,2.],1,1))
    @test F._lm_control_blocks(signed_zero,64;shape=(1,1,2))==[[1,2,4,5],[3,6]]
    kinds=ControlMapLayout(spec(:temperature,[0.,2.],2,1;kind=:z_m),spec(:vz,[0.,2.],2,1))
    @test F._lm_control_blocks(kinds,64;shape=(2,1,2))==[[1,2,3,4],[5,6,7,8]]
    grids=ControlMapLayout(spec(:temperature,nodes,3,3),spec(:vz,nodes,1,1))
    @test sort(vcat(F._lm_control_blocks(grids,64;shape=(2,2,2))...))==collect(1:40)
    @test F._lm_control_blocks(layout,64;shape=(1,1,0))==F._lm_control_blocks(layout,64)

    options=F._solver(Dict("method"=>"lm","preconditioner_block_shape"=>[2,2,2]))
    @test options.preconditioner_block_shape==(2,2,2)
    @test F._solver(Dict("method"=>"lm","preconditioner_block_shape"=>[1,1,0])).preconditioner_block_shape==(1,1,0)
    for bad in ([0,2,2],[2,0,2],[2,2,-1],[2,2],[2.,2.,2.],Any[true,2,2],"2x2x2")
        @test_throws ArgumentError F._solver(Dict("method"=>"lm","preconditioner_block_shape"=>bad))
    end
    mktempdir() do directory
        document=F.TOML.parsefile(joinpath(@__DIR__,"configs","example_intensity_nonprd.toml"))
        document["regions"]=[Dict("start_angstrom"=>6562.7,"step_angstrom"=>0.1,"count"=>3,
            "normalization"=>1.,"psf_type"=>"none","sources"=>[Dict("mode"=>"ffno")])]
        document["inversion"]=Dict("controls"=>[Dict("variable"=>"temperature","log_tau_nodes"=>[-5.,-1.],
            "control_nx"=>2,"control_ny"=>2,"lower"=>3000.,"upper"=>8000.,"scale"=>1000.)])
        document["solver"]=Dict("method"=>"lm","linear_solver"=>"krylov",
            "preconditioner_block_shape"=>[2,2,2],"preconditioner_block_size"=>4)
        path=joinpath(directory,"spatial.toml")
        open(io->F.TOML.print(io,document),path,"w")
        failure=try FFNOInversion.load_expanded_config(path) catch error;error end
        @test failure isa ArgumentError
        @test occursin("preconditioner_block_size",sprint(showerror,failure))
        document["solver"]["preconditioner_block_size"]=8
        open(io->F.TOML.print(io,document),path,"w")
        @test FFNOInversion.load_expanded_config(path).solver.preconditioner_block_shape==(2,2,2)
    end

    # Cross-column inverse application is nonzero within a tile and zero outside.
    sketch=randn(rng,72,4);diagonal=vec(sum(abs2,sketch;dims=2));rho=0.5;lambda=0.1
    m=F._lm_block_preconditioner(blocks,diagonal,sketch,falses(72),lambda,rho)
    impulse=zeros(72);impulse[1]=1;out=similar(impulse);F._lm_precondition!(out,m,impulse)
    @test abs(out[5])>1e-8 && abs(out[13])>1e-8
    @test all(iszero,out[setdiff(1:72,first(blocks))])

    # Correlations between neighbouring columns matter to the Krylov solve.
    matrix=zeros(72,72)
    for b in blocks
        matrix[b,b].=Diagonal((1+lambda-rho).*diagonal[b])+rho.*sketch[b,:]*sketch[b,:]'
    end
    rhs=randn(rng,72);context=serial_context(options=ParallelOptions(threads_per_rank=Threads.nthreads()))
    exact=F.lm_pcg(v->matrix*v,rhs,m,context;relative_tolerance=1e-10,max_iterations=100)
    columns=F._lm_block_preconditioner(F._lm_control_blocks(layout,64),diagonal,sketch,falses(72),lambda,rho)
    column_cg=F.lm_pcg(v->matrix*v,rhs,columns,context;relative_tolerance=1e-10,max_iterations=100)
    @test exact.reason===:tolerance && exact.iterations==1
    @test column_cg.reason===:tolerance && column_cg.iterations>exact.iterations
    @test exact.step≈matrix\rhs rtol=1e-10
    @test column_cg.step≈exact.step rtol=1e-8

    # Eliminate an active control while preserving other columns in its block.
    active=falses(72);active[5]=true
    masked=F._lm_block_preconditioner(blocks,diagonal,sketch,active,lambda,rho)
    F._lm_precondition!(out,masked,rhs);expected=zeros(72)
    for b in blocks
        free=filter(i->!active[i],b);expected[free].=matrix[free,free]\rhs[free]
    end
    @test out≈expected rtol=1e-11 atol=1e-12
    @test out[5]==0
end
