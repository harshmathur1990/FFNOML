using Test

# Every MPI tag of the package: the literal tags in src/ and the blocks of block_tag must not overlap, whatever the number
# of fields, levels or species, and must stay below 32767 (the smallest MPI_TAG_UB the standard allows).
@testset "MPI tags do not overlap" begin
    @test FFNOInversion.block_tag(100,10,0)==100 && FFNOInversion.block_tag(100,10,9)==109
    @test_throws ArgumentError FFNOInversion.block_tag(100,10,10)
    @test_throws ArgumentError FFNOInversion.block_tag(100,10,-1)

    # the views' channels: disjoint blocks, and an index past a block throws rather than reach the next channel
    base,width,channels=FFNOInversion._VIEW_TAG_BASE,FFNOInversion._VIEW_TAG_WIDTH,FFNOInversion._VIEW_TAG_CHANNELS
    blocks=[base+width*c:base+width*c+width-1 for c in 0:channels-1]
    @test [FFNOInversion._view_tag(c,0) for c in 0:channels-1]==first.(blocks)
    @test FFNOInversion._view_tag(channels-1,width-1)==last(blocks[end])<32767
    @test_throws ArgumentError FFNOInversion._view_tag(0,width)
    @test all(isempty(intersect(a,b)) for (i,a) in enumerate(blocks) for b in blocks[i+1:end])

    # every block_tag(base,width,...) and _view_tag(channel,...) call in src/, and every literal tag
    calls=Tuple{String,UnitRange{Int}}[]; literals=Tuple{String,Int}[]
    for file in readdir(joinpath(pkgdir(FFNOInversion),"src");join=true)
        endswith(file,".jl") || continue
        source=read(file,String); name=basename(file)
        for m in eachmatch(r"block_tag\((\d+),(\d+),",source)
            b,w=parse.(Int,m.captures); push!(calls,(name,b:b+w-1))
        end
        for m in eachmatch(r"_view_tag\((\d+),",source)
            c=parse(Int,m.captures[1]); @test 0<=c<channels; push!(calls,(name,blocks[c+1]))
        end
        for m in eachmatch(r"tag(?:::Int)?\s*=\s*(\d+)",source); push!(literals,(name,parse(Int,m.captures[1]))); end
    end
    @test count(c->first(c)=="MultiCameraRuntime.jl",calls)==16       # the views' 12 loops and the camera's 4 messages
    ranges=unique(last.(calls))
    @test all(isempty(intersect(a,b)) for (i,a) in enumerate(ranges) for b in ranges[i+1:end])
    @test !isempty(literals)
    for (file,tag) in literals
        @test (file,tag,0<tag<32767)==(file,tag,true)
        @test (file,tag,any(r->tag in r,ranges))==(file,tag,false)      # no literal tag inside a block
    end
end
