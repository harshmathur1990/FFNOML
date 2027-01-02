@testset "hybrid parallel runtime" begin
    serial = serial_context(options=ParallelOptions(threads_per_rank=Threads.nthreads()))
    @test !serial.enabled
    @test isroot(serial)
    @test allreduce_sum(3.5,serial) == 3.5
    @test mpi_broadcast((2,3),serial) == (2,3)

    # the serial context wraps a DistributedBridge one; the launcher rank is an option of its own
    @test serial.bridge isa FFNOInversion.DistributedBridge.Context && !FFNOInversion.DistributedBridge.isparallel(serial.bridge)
    @test FFNOInversion.gpu_launcher_rank(serial) == 0 && !hasproperty(serial, :comm)

    # the decompositions are DistributedBridge's CartesianLayout: the same tiles as FFNOML's own code before the move
    # (kept here as the reference), for both decompositions, many shapes and rank counts
    function reference_tile(nx,ny,rank,nranks,grid)
        part(n,index,parts)=(q=n÷parts;r=n%parts;f=index*q+min(index,r)+1;f:f+q+(index<r)-1)
        cx=rank%grid[1]; cy=rank÷grid[1]
        ((cx,cy),part(nx,cx,grid[1]),part(ny,cy,grid[2]))
    end
    function reference_grid(nranks,nx,ny)
        candidates=[(px,nranks÷px) for px in 1:nranks if nranks%px==0 && px<=nx && nranks÷px<=ny]
        argmin(g -> abs(log((nx/g[1])/(ny/g[2]))),candidates)
    end
    for nranks in 1:12, (nx,ny) in ((200,200),(252,252),(7,5),(5,11),(13,3),(64,9),(9,64),(12,12))
        nx*ny>=nranks || continue
        grids=Any[]
        any(px -> nranks%px==0 && px<=nx && nranks÷px<=ny,1:nranks) && push!(grids,(process_grid(nranks,nx,ny),reference_grid(nranks,nx,ny)))
        nx÷nranks>=2 && push!(grids,(process_grid(nranks,nx,ny,:x_slabs),(nranks,1)))
        for (grid,expected) in grids
            @test grid==expected
            for r in 0:nranks-1
                t=tile_for_rank(nx,ny,r,nranks;grid=grid)
                @test (t.coordinates,t.xrange,t.yrange)==reference_tile(nx,ny,r,nranks,expected) && t.process_grid==expected
            end
        end
    end
    @test_throws ArgumentError process_grid(4,7,3,:x_slabs)                 # 7 ÷ 4 < 2 columns
    @test_throws ArgumentError process_grid(7,3,3)                          # no grid of 7 ranks fits (3, 3)
    @test_throws ArgumentError tile_for_rank(4,4,4,4)                       # rank outside the grid

    @test process_grid(16,200,200) == (4,4)
    tiles = [tile_for_rank(200,200,r,16) for r in 0:15]
    @test sum(length(t.xrange)*length(t.yrange) for t in tiles) == 200*200
    @test length(unique((x,y) for t in tiles for x in t.xrange for y in t.yrange)) == 200*200

    atmosphere = test_atmosphere()
    tile = tile_for_rank(2,3,1,2;grid=(2,1))
    local_atmos = local_atmosphere(atmosphere,tile)
    @test size(local_atmos.temperature) == (4,1,3)
    @test local_atmos.grid.x == atmosphere.grid.x[tile.xrange]
    field = DistributedField(local_atmos.temperature,size(atmosphere.temperature),tile)
    @test field.global_shape == (4,2,3)
    distributed = distribute_field(Float64,atmosphere.temperature,size(atmosphere.temperature),serial)
    @test gather_field(distributed,serial) == atmosphere.temperature
    padded = exchange_halos(distributed,serial,1)
    @test size(padded) == (4,4,5)
    @test padded[:,1,2:4] == atmosphere.temperature[:,1,:]

    launches = Ref(0)
    coordinator = RootGPUCoordinator(x -> (launches[] += 1; 2x))
    @test launch_gpu!(coordinator,serial,4) == 8
    @test launches[] == 1

    mktempdir() do directory
        diagnostics=initialize_gpu_control_diagnostics(serial;directory=directory,interval=0.01)
        set_diagnostic_context!(diagnostics;phase="unit_test")
        diagnostic_checkpoint!(diagnostics,"unit_test_checkpoint";value=7)
        sleep(0.04)
        stop_diagnostics!(diagnostics)
        events=read(diagnostics.event_path,String)
        @test occursin("unit_test_checkpoint",events)
        @test occursin("gpu_diagnostics_stopped",events)
        @test length(readlines(diagnostics.resource_path))>=4
    end

    cache = ThreadedSynthesisCache(Float64,4,7)
    @test length(cache.workspaces) == Threads.maxthreadid()
    @test length(unique(objectid(ws.extinction) for ws in cache.workspaces)) == Threads.maxthreadid()
end
