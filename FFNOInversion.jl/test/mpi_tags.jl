using Test

# The problems of the MPI tags in `sources` (file name => source): views' channels used otherwise than `channel_uses`, a
# block (block_tag, a views' channel, or the camera's messages together) overlapping another, so also one used twice, a literal tag outside 1-32766 (32767 is
# the smallest MPI_TAG_UB the standard allows) or inside a block, and a literal tag in two files or used more often than
# `repeated` allows. Spacing does not matter.
function mpi_tag_problems(sources;channel_uses,repeated)
    base,width,channels=FFNOInversion._VIEW_TAG_BASE,FFNOInversion._VIEW_TAG_WIDTH,FFNOInversion._VIEW_TAG_CHANNELS
    camera=channels-1               # the camera operator's channel: one block, a message per index
    problems=String[]; sites=Tuple{Int,UnitRange{Int}}[]; literals=Tuple{String,Int}[]; uses=Tuple{Int,String}[]
    for (name,source) in sources
        for m in eachmatch(r"\bblock_tag\(\s*(\d+)\s*,\s*(\d+)\s*,",source)
            b,w=parse.(Int,m.captures); push!(sites,(-1,b:b+w-1))
        end
        for m in eachmatch(r"\b_view_tag\(\s*(\d+)\s*,\s*(\w+)\s*\)",source)
            c=parse(Int,m.captures[1]); push!(uses,(c,m.captures[2]))
            0<=c<channels ? push!(sites,(c,base+width*c:base+width*c+width-1)) :
                push!(problems,"$name: views' channel $c does not exist")
        end
        # keyword tags, and the tags DistributedForward and Execution pass positionally
        for pattern in (r"tag(?:::Int)?\s*=\s*(\d+)",r"\boptional\(\s*:\w+\s*,[^,()]+,\s*(\d+)\s*\)",
                r"\bgather(?:_one)?\([^,()]+,\s*(\d+)\s*\)",r"\(\s*:\w+\s*,\s*(\d{3,4})\s*\)")
            for m in eachmatch(pattern,source); push!(literals,(name,parse(Int,m.captures[1]))); end
        end
    end
    sort(uses)==sort(channel_uses) || push!(problems,"views' channels used as $(sort(uses)), not $(sort(channel_uses))")
    # one reservation per loop, and one for the camera's messages together
    blocks=[r for (c,r) in sites if c!=camera]
    any(c==camera for (c,_) in sites) && push!(blocks,base+width*camera:base+width*camera+width-1)
    for (i,a) in enumerate(blocks), b in blocks[i+1:end]
        isempty(intersect(a,b)) || push!(problems,"blocks $a and $b overlap")
    end
    for (file,tag) in literals
        0<tag<32767 || push!(problems,"$file: tag $tag is out of range")
        any(r->tag in r,blocks) && push!(problems,"$file: tag $tag is inside a block")
    end
    for tag in unique(last.(literals))
        at=filter(l->last(l)==tag,literals)
        length(unique(first.(at)))==1 || push!(problems,"tag $tag is used in $(join(unique(first.(at)),", "))")
        length(at)==get(repeated,tag,1) || push!(problems,"tag $tag occurs $(length(at)) times")
    end
    isempty(literals) && push!(problems,"no literal tags found")
    problems
end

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

    # src/: the views' channels 0-11 once each, a field loop (index i) on the even ones and a level loop (index l) on the
    # odd ones, channel 12 (the camera operator) with the indices 1-4. A literal tag names one exchange: it occurs once,
    # except a send and its receive, and the allocating and in-place versions of one exchange (the halos). The transfers
    # on DistributedBridge TransferPlans (Phase 4a) have no literal tag: the library reserves their tags, on its own
    # communicator.
    channel_uses=[[(c,iseven(c) ? "i" : "l") for c in 0:11];[(12,string(k)) for k in 1:4]]
    repeated=Dict((t=>4 for t in (201:204...,211:214...))...,(t=>2 for t in (2123,2124,2131))...)
    src=joinpath(pkgdir(FFNOInversion),"src")
    sources=Dict(f=>read(joinpath(src,f),String) for f in readdir(src) if endswith(f,".jl"))
    @test mpi_tag_problems(sources;channel_uses,repeated)==String[]

    # the check finds the mistakes it is for
    changed(file,old,new)=(@assert occursin(old,sources[file]); merge(sources,Dict(file=>replace(sources[file],old=>new))))
    extra(source)=merge(sources,Dict("Extra.jl"=>source))
    for (what,variant) in (
            ("a channel's loop moved onto another's block",changed("MultiCameraRuntime.jl","_view_tag(5,l)","_view_tag(4,l)")),
            ("a views' channel used in another file",extra("f(;tag=_view_tag( 3 , l ))")),
            ("a block_tag block over a views' channel",extra("f(;tag=block_tag( 3500 , 10 , k ))")),
            ("a block_tag block equal to the camera's",extra("f(;tag=block_tag(15000,1000,k))")),
            ("a spaced tag duplicating another",changed("ProductionGradients.jl","context;tag=710)","context;tag = 2201)")),
            ("a positional tag duplicating a halo tag",extra("optional(:pgas,metadata.pgas,201)")),
            ("a literal tag in another file",extra("f(;tag = 2201)")),
            ("a literal tag inside a block",extra("f(;tag=3005)")))
        @test (what,isempty(mpi_tag_problems(variant;channel_uses,repeated)))==(what,false)
    end
end
