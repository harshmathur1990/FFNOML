using FFNOInversion
# the bytes one transfer_plan cache hit allocates (a function, so the measurement sees no global or captured binding)
hit_allocations(c,d,grid)=@allocated FFNOInversion.transfer_plan(c,Float64,d,grid;threads=true)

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

    # Fields (n, x, y, levels) in one message per rank equal the level-by-level exchange.
    let F=FFNOInversion, n=5, levels=3, t=field.tile, lx=length(t.xrange), ly=length(t.yrange)
        root=isroot(context)
        pops=root ? reshape(collect(Float64,1:n*shape[2]*shape[3]*levels),n,shape[2],shape[3],levels) : nothing
        scratch=zeros(root ? n*shape[2]*shape[3] : 0); packed=zeros(root ? n*shape[2]*shape[3]*levels : 0)
        by_level=zeros(n,lx,ly,levels); at_once=zeros(n,lx,ly,levels)
        for l in 1:levels
            F.distribute_field!(@view(by_level[:,:,:,l]),root ? @view(pops[:,:,:,l]) : nothing,t,context,scratch;tag=40)
        end
        F.distribute_levels!(at_once,pops,t,context,packed)
        at_once==by_level || error("distribute_levels! differs from distribute_field! by level on rank $(context.rank)")
        back=root ? zeros(n,shape[2],shape[3],levels) : nothing
        F.gather_levels!(back,at_once.+0.5,t,context,packed)
        root && back != pops.+0.5 && error("gather_levels! differs from the scattered field")
        big=reshape(collect(Float64,1:3*2^19),3,2^19); copied=similar(big)
        F._threaded_copy!(copied,big)==big || error("_threaded_copy! over several tasks differs")
    end

    # Without a tag the in-place transfers go through the context's cached DistributedBridge TransferPlans: the same
    # tiles as the tagged path of the views, one plan per shape (a second call makes none), and the gather back.
    let F=FFNOInversion, n=4, t=field.tile, lx=length(t.xrange), ly=length(t.yrange)
        root=isroot(context)
        g=root ? reshape(collect(Float64,1:n*shape[2]*shape[3]),n,shape[2],shape[3]) : nothing
        scratch=zeros(root ? n*shape[2]*shape[3] : 0)
        planned=zeros(n,lx,ly); tagged=zeros(n,lx,ly)
        F.distribute_field!(planned,g,t,context,scratch)
        F.distribute_field!(tagged,g,t,context,scratch;tag=43)
        planned==tagged || error("the planned distribute_field! differs from the tagged one on rank $(context.rank)")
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
        F.distribute_field!(x,root ? g : nothing,t,context,zeros(root ? 2*shape[2]*shape[3] : 0);tag=201)
        x==g[:,t.xrange,t.yrange] || error("the tagged distribute_field! after 130 plans differs on rank $(context.rank)")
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
    isroot(context) && println("MPI_HYBRID_OK ranks=$(context.size) threads=$(Threads.nthreads())")
finally
    finalize_parallel!(context)
end
