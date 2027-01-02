using FFNOInversion
# the bytes one transfer_plan cache hit allocates (a function, so the measurement sees no global or captured binding)
hit_allocations(c,d,grid)=@allocated FFNOInversion.transfer_plan(c,Float64,d,grid;threads=true)
# the bytes of one execution of each in-place transfer, threads on (the production settings)
wrapper_allocations(dst,src,t,c,s,::Val{:gather_field})=@allocated FFNOInversion.gather_field!(dst,src,t,c,s)
wrapper_allocations(dst,src,t,c,s,::Val{:distribute_field})=@allocated FFNOInversion.distribute_field!(dst,src,t,c,s)
wrapper_allocations(dst,src,t,c,s,::Val{:gather_levels})=@allocated FFNOInversion.gather_levels!(dst,src,t,c,s)
wrapper_allocations(dst,src,t,c,s,::Val{:distribute_levels})=@allocated FFNOInversion.distribute_levels!(dst,src,t,c,s)
# the bytes of one broadcast of an LM step (the root's radius-limited step into every rank's buffer)
step_allocations(out,raw,radius,c)=@allocated FFNOInversion._broadcast_radius_step!(out,raw,radius,c)

context=initialize_parallel(options=ParallelOptions(enabled=true,threads_per_rank=Threads.nthreads()))
try
    shape=(3,8,6)
    global_values=isroot(context) ? reshape(collect(Float64,1:prod(shape)),shape) : nothing
    field=distribute_field(Float64,global_values,shape,context)
    halo=exchange_halos(field,context,1)
    for j in axes(halo,3),i in axes(halo,2),k in axes(halo,1)
        gx=clamp(first(field.tile.xrange)+i-2,1,shape[2])
        gy=clamp(first(field.tile.yrange)+j-2,1,shape[3])
        expected_value=k+(gx-1)*shape[1]+(gy-1)*shape[1]*shape[2]
        halo[k,i,j]==expected_value || error("halo exchange mismatch on rank $(context.rank)")
    end

    # Exercise Julia threads only over rank-local memory. MPI remains on main.
    checks=zeros(Float64,Threads.maxthreadid())
    Threads.@threads :static for column in 1:size(field.values,2)*size(field.values,3)
        x=(column-1)%size(field.values,2)+1
        y=(column-1)÷size(field.values,2)+1
        checks[Threads.threadid()]+=sum(@view field.values[:,x,y])
    end
    local_sum=sum(checks)
    global_sum=allreduce_sum(local_sum,context)
    expected=sum(1.0:prod(shape))
    isapprox(global_sum,expected;rtol=0,atol=0) || error("distributed threaded reduction differs")

    gathered=gather_field(field,context)
    isroot(context) && gathered != global_values && error("typed scatter/gather parity failed")

    # Fields (n, x, y, levels) in one message per rank, batched and sequential, equal each rank's tile, and gather back.
    # The sequential plan is made at the first call with the scratch it is lent, and keeps it: the second call, with a
    # scratch too short to lend, uses the same plan.
    let F=FFNOInversion, n=5, levels=3, t=field.tile, lx=length(t.xrange), ly=length(t.yrange)
        root=isroot(context)
        full=reshape(collect(Float64,1:n*shape[2]*shape[3]*levels),n,shape[2],shape[3],levels)
        pops=root ? full : nothing
        packed=zeros(root ? n*shape[2]*shape[3]*levels : 0)
        at_once=zeros(n,lx,ly,levels)
        F.distribute_levels!(at_once,pops,t,context,packed)
        at_once==full[:,t.xrange,t.yrange,:] || error("distribute_levels! differs from the tile on rank $(context.rank)")
        back=root ? zeros(n,shape[2],shape[3],levels) : nothing
        F.gather_levels!(back,at_once.+0.5,t,context,packed)
        root && back != pops.+0.5 && error("gather_levels! differs from the scattered field")
        for scratch in (zeros(n*shape[2]*shape[3]*levels),zeros(1))
            sequential=zeros(n,lx,ly,levels)
            F.distribute_levels!(sequential,pops,t,context,scratch;schedule=:sequential)
            sequential==at_once || error("the sequential distribute_levels! differs on rank $(context.rank)")
            F.gather_levels!(back,sequential.-0.5,t,context,scratch;schedule=:sequential)
            root && back != pops.-0.5 && error("the sequential gather_levels! differs from the scattered field")
        end
        big=reshape(collect(Float64,1:3*2^19),3,2^19); copied=similar(big)
        F._threaded_copy!(copied,big)==big || error("_threaded_copy! over several tasks differs")
    end

    # The in-place transfers go through the context's cached DistributedBridge TransferPlans: each rank's tile, one plan
    # per shape (a second call makes none), and the gather back.
    let F=FFNOInversion, n=4, t=field.tile, lx=length(t.xrange), ly=length(t.yrange)
        root=isroot(context)
        full=reshape(collect(Float64,1:n*shape[2]*shape[3]),n,shape[2],shape[3])
        g=root ? full : nothing
        scratch=zeros(root ? n*shape[2]*shape[3] : 0)
        planned=zeros(n,lx,ly)
        F.distribute_field!(planned,g,t,context,scratch)
        planned==full[:,t.xrange,t.yrange] || error("the planned distribute_field! differs from the tile on rank $(context.rank)")
        plans=length(context.plans)
        F.distribute_field!(planned,g,t,context,scratch)
        length(context.plans)==plans || error("a second distribute_field! of the same shape made a new plan")
        back=root ? zeros(n,shape[2],shape[3]) : zeros(0,0,0)
        F.gather_field!(back,planned.+1,t,context,scratch)
        root && back!=g.+1 && error("the planned gather_field! differs from the scattered field")
        # a cache hit allocates nothing (measured inside a function: a call through the script's globals boxes)
        hit_allocations(context,(n,shape[2],shape[3]),t.process_grid)
        hit=hit_allocations(context,(n,shape[2],shape[3]),t.process_grid)
        hit==0 || error("a transfer plan cache hit allocated $hit bytes")
    end

    # The in-place transfers as production calls them (threaded plans) allocate nothing per execution after a warm-up,
    # on any rank, for arrays below a packing task's share of values.
    let t=field.tile, lx=length(t.xrange), ly=length(t.yrange), root=isroot(context), n=4, levels=3
        g=root ? rand(n,shape[2],shape[3]) : zeros(0,0,0); x=zeros(n,lx,ly); s=zeros(root ? n*shape[2]*shape[3] : 0)
        pg=root ? rand(n,shape[2],shape[3],levels) : zeros(0,0,0,0); px=zeros(n,lx,ly,levels)
        packed=zeros(root ? n*shape[2]*shape[3]*levels : 0)
        for (dst,src,buffer,op) in ((g,x,s,:gather_field),(x,root ? g : nothing,s,:distribute_field),
                                    (pg,px,packed,:gather_levels),(px,root ? pg : nothing,packed,:distribute_levels))
            wrapper_allocations(dst,src,t,context,buffer,Val(op))
            bytes=wrapper_allocations(dst,src,t,context,buffer,Val(op))
            bytes==0 || error("$op allocated $bytes bytes per execution on rank $(context.rank)")
        end
    end

    # The LM step broadcast at the inversion's control count (3,175,200): the root's _radius_step on every rank, bit for
    # bit, cut to the radius or not; per call only the scale factor's object broadcast allocates (a few hundred bytes),
    # where an object broadcast of the vector allocated tens of MiB; a non-finite direction fails on every rank.
    let n=3_175_200, root=isroot(context), out=zeros(n)
        raw=root ? collect(range(-3.0,2.0;length=n)) : nothing
        for radius in (1.0,10.0)
            step,alpha=FFNOInversion._broadcast_radius_step!(out,raw,radius,context)
            expected=FFNOInversion._radius_step(collect(range(-3.0,2.0;length=n)),radius)
            step===out && step==expected[1] && alpha==expected[2] || error("LM step broadcast differs (radius $radius)")
        end
        step_allocations(out,raw,1.0,context)
        bytes=step_allocations(out,raw,1.0,context)
        bytes<=4096 || error("an LM step broadcast allocated $bytes bytes on rank $(context.rank)")
        bad=root ? [1.0,NaN] : nothing
        failed=try FFNOInversion._broadcast_radius_step!(zeros(2),bad,1.0,context); false catch e; e isa ArgumentError || rethrow(); true end
        failed || error("a non-finite LM step was not refused on rank $(context.rank)")
    end

    # More distinct plans than the 109 tags the plans once had below the literal tags, and than the cache holds: the
    # least recently used plans are dropped alike on every rank (the cache never exceeds its capacity), every transfer is
    # still right, and the tagged transfers, on a communicator of their own, still work afterwards.
    let F=FFNOInversion, t=field.tile, lx=length(t.xrange), ly=length(t.yrange), root=isroot(context)
        for k in 1:130
            g=reshape(collect(Float64,1:k*shape[2]*shape[3]),k,shape[2],shape[3]).+k
            x=zeros(k,lx,ly)
            F.distribute_field!(x,root ? g : nothing,t,context,zeros(root ? k*shape[2]*shape[3] : 0))
            x==g[:,t.xrange,t.yrange] || error("plan $k: wrong tile on rank $(context.rank)")
            length(context.plans)<=F.PLAN_CACHE_CAPACITY || error("the plan cache holds $(length(context.plans)) plans")
        end
        length(context.plans)==F.PLAN_CACHE_CAPACITY || error("the plan cache did not fill: $(length(context.plans))")
        g=reshape(collect(Float64,1:2*shape[2]*shape[3]),2,shape[2],shape[3]); x=zeros(2,lx,ly)
        F.distribute_field!(x,root ? g : nothing,t,context,zeros(root ? 2*shape[2]*shape[3] : 0))
        x==g[:,t.xrange,t.yrange] || error("a distribute_field! after 130 plans differs on rank $(context.rank)")
    end
    # A magnetic atmosphere with optional fields: gather_atmosphere (allocating) and a first gather_atmosphere! (no earlier
    # destination on rank 0, where it allocates one) must return the original on rank 0, every rank running the same
    # transfers, and a second gather_atmosphere! must refill rank 0's destination in place.
    let nz=5, nx=shape[2], ny=shape[3], root=isroot(context)
        grid=Grid3D(VerticalAxis(:log10tau500,collect(range(-6.0,1.0;length=nz))),4e4 .*(0:nx-1),5e4 .*(0:ny-1),ViewGeometry())
        f(c)=[c+k+10i+100j for k in 1:nz,i in 1:nx,j in 1:ny]
        original=Atmosphere3D(grid,f(5e3),f(1.0),f(2.0),f(3.0),f(4.0);magnetic_field=MagneticField3D(f(0.1),f(0.2),f(0.3)),
            pgas=f(10.0),ne=f(20.0))
        distributed=distribute_atmosphere(Float64,root ? original : nothing,context)
        same(b)=b.temperature==original.temperature && b.vturb==original.vturb && b.pgas==original.pgas &&
            b.ne==original.ne && b.rho===nothing && b.magnetic_field.Bx==original.magnetic_field.Bx &&
            b.magnetic_field.Bz==original.magnetic_field.Bz
        gathered=gather_atmosphere(distributed,context)
        root ? (same(gathered) || error("gather_atmosphere of a magnetic atmosphere differs")) :
               (gathered===nothing || error("gather_atmosphere returned an atmosphere on rank $(context.rank)"))
        scratch=zeros(nz*nx*ny)
        first_=FFNOInversion.gather_atmosphere!(nothing,distributed,context,scratch)
        root && !same(first_) && error("a first gather_atmosphere! differs")
        root && fill!(first_.temperature,0)
        again=FFNOInversion.gather_atmosphere!(first_,distributed,context,scratch)
        root && (again===first_ && same(again) || error("a second gather_atmosphere! did not refill its destination"))
    end
    # `tag`, which distribute_field and gather_field took before the plans, is still accepted (and ignored)
    let again=gather_field(distribute_field(Float64,isroot(context) ? global_values : nothing,shape,context;tag=7),context;tag=8)
        isroot(context) && again!=global_values && error("distribute_field/gather_field with a tag differ")
    end

    # Execute the package forward model on rank-owned tiles and reassemble the
    # spectral cube. This checks that scientific code is independent of the
    # chosen MPI decomposition.
    tile=field.tile
    logtau=[-5.0,-3.0,-1.0]
    grid=Grid3D(logtau,collect(Float64,tile.xrange),collect(Float64,tile.yrange))
    zeros_local=zeros(size(field.values))
    local_atmosphere=Atmosphere3D(grid,field.values,copy(zeros_local),copy(zeros_local),
        copy(zeros_local),copy(zeros_local))
    wave=collect(range(656.1e-9,656.5e-9,length=7))
    workspace=ForwardWorkspace(Float64,local_atmosphere,wave,StokesSet(:I))
    model=MockForwardModel(MockPopulationModel(1e10),NonPRD(),MockIntensitySynthesizer(),
        IdentityObservation(),CapabilityManifest())
    local_spectrum=forward!(workspace,model,local_atmosphere)
    spectrum_field=DistributedField(local_spectrum.data,(length(wave),1,shape[2],shape[3]),tile)
    global_spectrum=gather_field(spectrum_field,context)
    if isroot(context)
        global_grid=Grid3D(logtau,collect(1.0:shape[2]),collect(1.0:shape[3]))
        zero_global=zeros(shape)
        global_atmosphere=Atmosphere3D(global_grid,global_values,copy(zero_global),copy(zero_global),
            copy(zero_global),copy(zero_global))
        reference_ws=ForwardWorkspace(Float64,global_atmosphere,wave,StokesSet(:I))
        reference=forward!(reference_ws,model,global_atmosphere)
        global_spectrum==reference.data || error("distributed forward parity failed")
    end

    launched=Ref(0)
    coordinator=RootGPUCoordinator(() -> (launched[]+=1; :ok))
    result=launch_gpu!(coordinator,context)
    isroot(context) && result != :ok && error("root GPU coordinator result differs")
    allreduce_sum(launched[],context)==1 || error("GPU launcher ran on more than one rank")
    # Adaptive meshes: feature gathers of several mesh lengths (up and down) through `_gather_scratch` lend one grow-only
    # Vector to every length's plan, so the cached plans keep one allocation, not one obsolete buffer per length.
    let F=FFNOInversion, t=field.tile, model=(;buffers=Dict{Symbol,Any}()), lengths=(30,50,20,40)
        distributed=(;global_grid=(;x=1:shape[2],y=1:shape[3]),tile=t)
        lx,ly=length(t.xrange),length(t.yrange); scratches=Any[]
        for nm in lengths
            scratch=F._gather_scratch(model,distributed,context,6nm); push!(scratches,scratch)
            f=fill(Float64(nm),6,nm,lx,ly); global_f=isroot(context) ? zeros(6,nm,shape[2],shape[3]) : f
            F.gather_field!(global_f,f,t,context,scratch)
            isroot(context) && !all(==(nm),global_f) && error("feature gather of mesh length $nm")
        end
        all(s->s===scratches[1],scratches) || error("the gather scratch was replaced when the mesh length changed")
        if isroot(context) && context.size>1
            plans=[F.transfer_plan(context,Float64,(6,nm,shape[2],shape[3]),t.process_grid;threads=true) for nm in lengths]
            all(p->p.buffer===scratches[1],plans) || error("a mesh length's plan keeps a buffer of its own")
            length(scratches[1])==6*maximum(lengths)*maximum(length(tile_for_rank(shape[2],shape[3],q,context.size;
                grid=t.process_grid).xrange)*length(tile_for_rank(shape[2],shape[3],q,context.size;grid=t.process_grid).yrange)
                for q in 0:context.size-1) || error("the gather scratch is not the largest length's")
        end
    end

    # The rank-mesh derivative products of several mesh lengths (up and down): the JVP's Float32 feature-tangent gathers
    # and the VJP's cotangent scatters (Float32, as the FSDP service sends them, and Float64) through
    # `_derivative_scratch`, one grow-only Vector per type, the Float64 one the forward's gather scratch: every length's
    # plan keeps that Vector, not a buffer per length.
    # (lengths of their own: the plans of the forward block above, cached by shape, keep that block's scratch)
    let F=FFNOInversion, t=field.tile, model=(;buffers=Dict{Any,Any}()), lengths=(31,51,21,41), root=isroot(context)
        lx,ly=length(t.xrange),length(t.yrange); tilemax=F._largest_tile(t)
        tilemax==maximum(length(q.xrange)*length(q.yrange) for q in (tile_for_rank(shape[2],shape[3],r,context.size;
            grid=t.process_grid) for r in 0:context.size-1)) || error("_largest_tile differs from the ranks' largest tile")
        seen=Dict{DataType,Vector{Any}}(Float32=>Any[],Float64=>Any[])
        for nm in lengths, S in (Float32,Float64)
            scratch=F._derivative_scratch(model,S,6nm*tilemax); push!(seen[S],scratch)
            tangent=fill(S(nm),6,nm,lx,ly); global_tangent=root ? zeros(S,6,nm,shape[2],shape[3]) : tangent
            F.gather_field!(global_tangent,tangent,t,context,scratch)                         # the JVP's gather
            root && !all(==(nm),global_tangent) && error("$S tangent gather of mesh length $nm")
            cotangent=zeros(S,6,nm,lx,ly); root && fill!(global_tangent,-nm)
            F.distribute_field!(cotangent,root ? global_tangent : nothing,t,context,scratch)  # the VJP's scatter
            all(==(-nm),cotangent) || error("$S cotangent scatter of mesh length $nm on rank $(context.rank)")
        end
        for S in (Float32,Float64)
            all(x->x===seen[S][1],seen[S]) || error("the $S derivative scratch was replaced when the mesh length changed")
            length(seen[S][1])==6*maximum(lengths)*tilemax || error("the $S derivative scratch is not the largest length's")
            if root && context.size>1
                plans=[F.transfer_plan(context,S,(6,nm,shape[2],shape[3]),t.process_grid;threads=true) for nm in lengths]
                all(p->p.buffer===seen[S][1],plans) || error("a mesh length's $S plan keeps a buffer of its own")
            end
        end
        seen[Float64][1]===F._gather_scratch(model,(;global_grid=(;x=1:shape[2],y=1:shape[3]),tile=t),context,6) ||
            error("the Float64 derivative scratch is not the forward's gather scratch")
    end

    isroot(context) && println("MPI_HYBRID_OK ranks=$(context.size) threads=$(Threads.nthreads())")
finally
    finalize_parallel!(context)
end
