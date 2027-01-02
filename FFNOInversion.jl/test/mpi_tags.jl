using Test

# FFNOML sends no message of its own: every message goes through DistributedBridge (its collectives and plans, each plan
# with a tag the library reserves on its own communicator). The problems in `sources` (file name => source): an MPI call
# other than the few that `allowed` lists per file (MPI's state at start-up, and the communicator an embedded HSEMHS is
# given), a literal tag, or a communicator of FFNOML's own (`.comm`). Spacing before the dot does not matter; a space after
# it is prose ("without MPI. Forward only").
function mpi_problems(sources;allowed)
    problems=String[]
    for (name,source) in sources
        code=join((first(split(line,'#';limit=2)) for line in split(source,'\n')),'\n')     # comments may name MPI
        calls=unique(m.match for m in eachmatch(r"\bMPI\s*\.\w+",code))     # "MPI. Forward" in prose is no call
        for call in calls
            replace(call,r"\s"=>"") in get(allowed,name,String[]) || push!(problems,"$name: $call")
        end
        for m in eachmatch(r"\btag(?:::Int)?\s*=\s*\d+",code); push!(problems,"$name: literal $(m.match)"); end
        occursin(r"\.comm\b",code) && push!(problems,"$name: a communicator of FFNOML's own (.comm)")
    end
    problems
end

@testset "MPI goes through DistributedBridge" begin
    allowed=Dict("Parallel.jl"=>["MPI.Comm_size","MPI.COMM_WORLD"],
                 "Equilibrium.jl"=>["MPI.Initialized","MPI.COMM_SELF"])
    src=joinpath(pkgdir(FFNOInversion),"src")
    sources=Dict(f=>read(joinpath(src,f),String) for f in readdir(src) if endswith(f,".jl"))
    @test mpi_problems(sources;allowed)==String[]
    @test !hasproperty(FFNOInversion.serial_context(),:comm)

    # the check finds the mistakes it is for
    changed(file,old,new)=(@assert occursin(old,sources[file]); merge(sources,Dict(file=>replace(sources[file],old=>new))))
    extra(source)=merge(sources,Dict("Extra.jl"=>source))
    for (what,variant) in (
            ("a send of FFNOML's own",extra("MPI.Send(x, c; dest=1, tag=4)")),
            ("a spaced MPI call",extra("MPI .Allreduce!(x, +, c)")),
            ("a literal tag",extra("gather_field!(a, b, t, c, s; tag = 2201)")),
            ("a communicator of FFNOML's own",extra("f(context.comm)")),
            ("an allowed call in another file",changed("Gradients.jl","DistributedBridge.global_sum!(","MPI.Comm_size(MPI.COMM_WORLD); DistributedBridge.global_sum!(")))
        @test (what,isempty(mpi_problems(variant;allowed)))==(what,false)
    end
    # a comment may name MPI, and so may a sentence in a docstring
    @test isempty(mpi_problems(extra("x = 1   # MPI.Send would be wrong here");allowed))
    @test isempty(mpi_problems(extra("\"\"\"Runs without MPI. Forward only.\"\"\"\nf()=1");allowed))
end
