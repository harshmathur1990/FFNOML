using FFNOInversion
import MPI
# The halos on DistributedBridge HaloExchangePlans (Phase 4b) against FFNOML's hand-written exchanges they replace (kept
# here as the reference, with their literal tags on a communicator of this test's own): the padded copy, the in-place
# exchange, both cotangents and the PSF's one-axis cotangent, bit for bit, for widths 1 and 2 and leading dimensions of
# one and two; the dot-product identity of each adjoint pair, summed over the ranks; no allocation in the in-place
# exchanges (the LM products) after a warm-up. Run on 1-4 ranks.
const F=FFNOInversion

function old_exchange_halos(values,tile,context,width)
    lx,ly=size(values,ndims(values)-1),size(values,ndims(values))
    lead=size(values)[1:end-2]
    padded=Array{eltype(values)}(undef,(lead...,lx+2width,ly+2width))
    center=(ntuple(_->Colon(),length(lead))...,width+1:width+lx,width+1:width+ly)
    @views padded[center...].=values
    cx,cy=tile.coordinates
    left=F._rank_at(tile,cx-1,cy); right=F._rank_at(tile,cx+1,cy)
    prefix=ntuple(_->Colon(),length(lead))
    left_recv=Array{eltype(values)}(undef,(lead...,width,ly)); right_recv=similar(left_recv)
    send_right=copy(@view values[prefix...,lx-width+1:lx,:]); send_left=copy(@view values[prefix...,1:width,:])
    left===nothing && (@views left_recv.=values[prefix...,1:1,:])
    right===nothing && (@views right_recv.=values[prefix...,lx:lx,:])
    if context.enabled
        MPI.Sendrecv!(send_right,left_recv,reference_comm;dest=something(right,MPI.PROC_NULL),sendtag=201,
            source=something(left,MPI.PROC_NULL),recvtag=201)
        MPI.Sendrecv!(send_left,right_recv,reference_comm;dest=something(left,MPI.PROC_NULL),sendtag=202,
            source=something(right,MPI.PROC_NULL),recvtag=202)
    end
    @views padded[prefix...,1:width,width+1:width+ly].=left_recv
    @views padded[prefix...,width+lx+1:width+lx+width,width+1:width+ly].=right_recv
    down=F._rank_at(tile,cx,cy-1); up=F._rank_at(tile,cx,cy+1)
    lower_recv=Array{eltype(values)}(undef,(lead...,lx+2width,width)); upper_recv=similar(lower_recv)
    send_up=copy(@view padded[prefix...,:,width+ly-width+1:width+ly]); send_down=copy(@view padded[prefix...,:,width+1:width+width])
    down===nothing && (@views lower_recv.=padded[prefix...,:,width+1:width+1])
    up===nothing && (@views upper_recv.=padded[prefix...,:,width+ly:width+ly])
    if context.enabled
        MPI.Sendrecv!(send_up,lower_recv,reference_comm;dest=something(up,MPI.PROC_NULL),sendtag=203,
            source=something(down,MPI.PROC_NULL),recvtag=203)
        MPI.Sendrecv!(send_down,upper_recv,reference_comm;dest=something(down,MPI.PROC_NULL),sendtag=204,
            source=something(up,MPI.PROC_NULL),recvtag=204)
    end
    @views padded[prefix...,:,1:width].=lower_recv
    @views padded[prefix...,:,width+ly+1:width+ly+width].=upper_recv
    padded
end

function old_exchange_halos_vjp(padded_bar,tile,context,width)
    P=copy(padded_bar)
    lead=size(P)[1:end-2]; prefix=ntuple(_->Colon(),length(lead))
    lx=size(P,ndims(P)-1)-2width; ly=size(P,ndims(P))-2width
    cx,cy=tile.coordinates
    down=F._rank_at(tile,cx,cy-1); up=F._rank_at(tile,cx,cy+1)
    lower=copy(@view P[prefix...,:,1:width]); upper=copy(@view P[prefix...,:,width+ly+1:width+ly+width])
    from_up=zeros(eltype(P),size(lower)); from_down=zeros(eltype(P),size(upper))
    if context.enabled
        MPI.Sendrecv!(lower,from_up,reference_comm;dest=something(down,MPI.PROC_NULL),sendtag=213,
            source=something(up,MPI.PROC_NULL),recvtag=213)
        MPI.Sendrecv!(upper,from_down,reference_comm;dest=something(up,MPI.PROC_NULL),sendtag=214,
            source=something(down,MPI.PROC_NULL),recvtag=214)
    end
    up===nothing ? (@views P[prefix...,:,width+ly:width+ly].+=sum(upper;dims=ndims(P))) :
        (@views P[prefix...,:,width+ly-width+1:width+ly].+=from_up)
    down===nothing ? (@views P[prefix...,:,width+1:width+1].+=sum(lower;dims=ndims(P))) :
        (@views P[prefix...,:,width+1:width+width].+=from_down)
    rows=width+1:width+ly
    left=F._rank_at(tile,cx-1,cy); right=F._rank_at(tile,cx+1,cy)
    lefth=copy(@view P[prefix...,1:width,rows]); righth=copy(@view P[prefix...,width+lx+1:width+lx+width,rows])
    from_right=zeros(eltype(P),size(lefth)); from_left=zeros(eltype(P),size(righth))
    if context.enabled
        MPI.Sendrecv!(lefth,from_right,reference_comm;dest=something(left,MPI.PROC_NULL),sendtag=211,
            source=something(right,MPI.PROC_NULL),recvtag=211)
        MPI.Sendrecv!(righth,from_left,reference_comm;dest=something(right,MPI.PROC_NULL),sendtag=212,
            source=something(left,MPI.PROC_NULL),recvtag=212)
    end
    right===nothing ? (@views P[prefix...,width+lx:width+lx,rows].+=sum(righth;dims=ndims(P)-1)) :
        (@views P[prefix...,width+lx-width+1:width+lx,rows].+=from_right)
    left===nothing ? (@views P[prefix...,width+1:width+1,rows].+=sum(lefth;dims=ndims(P)-1)) :
        (@views P[prefix...,width+1:width+width,rows].+=from_left)
    return P[prefix...,width+1:width+lx,rows]
end

function old_spatial_vjp(output_bar::AbstractArray{T,4},kernel,axis,tile,context) where T
    radius=(length(kernel)-1)÷2; lx,ly=size(output_bar,3),size(output_bar,4); tag=axis==4 ? 710 : 712
    padded=zeros(T,size(output_bar,1),size(output_bar,2),lx+2radius,ly+2radius)
    for l in axes(output_bar,1),s in axes(output_bar,2),i in 1:lx,j in 1:ly, offset in -radius:radius
        ii=axis==3 ? i+radius+offset : i+radius; jj=axis==4 ? j+radius+offset : j+radius
        padded[l,s,ii,jj]+=kernel[offset+radius+1]*output_bar[l,s,i,j]
    end
    local_bar=copy(@view padded[:,:,radius+1:radius+lx,radius+1:radius+ly]); cx,cy=tile.coordinates
    if axis==3
        left=F._rank_at(tile,cx-1,cy); right=F._rank_at(tile,cx+1,cy)
        send_left=copy(@view padded[:,:,1:radius,radius+1:radius+ly])
        send_right=copy(@view padded[:,:,radius+lx+1:radius+lx+radius,radius+1:radius+ly])
        if context.enabled
            from_right=zeros(T,size(send_left)); from_left=zeros(T,size(send_right))
            MPI.Sendrecv!(send_left,from_right,reference_comm;dest=something(left,MPI.PROC_NULL),
                sendtag=tag,source=something(right,MPI.PROC_NULL),recvtag=tag)
            MPI.Sendrecv!(send_right,from_left,reference_comm;dest=something(right,MPI.PROC_NULL),
                sendtag=tag+1,source=something(left,MPI.PROC_NULL),recvtag=tag+1)
            right===nothing || (@views local_bar[:,:,lx-radius+1:lx,:].+=from_right)
            left===nothing || (@views local_bar[:,:,1:radius,:].+=from_left)
        end
        left===nothing && (@views local_bar[:,:,1:1,:].+=sum(send_left,dims=3))
        right===nothing && (@views local_bar[:,:,lx:lx,:].+=sum(send_right,dims=3))
    else
        down=F._rank_at(tile,cx,cy-1); up=F._rank_at(tile,cx,cy+1)
        send_down=copy(@view padded[:,:,radius+1:radius+lx,1:radius])
        send_up=copy(@view padded[:,:,radius+1:radius+lx,radius+ly+1:radius+ly+radius])
        if context.enabled
            from_up=zeros(T,size(send_down)); from_down=zeros(T,size(send_up))
            MPI.Sendrecv!(send_down,from_up,reference_comm;dest=something(down,MPI.PROC_NULL),
                sendtag=tag,source=something(up,MPI.PROC_NULL),recvtag=tag)
            MPI.Sendrecv!(send_up,from_down,reference_comm;dest=something(up,MPI.PROC_NULL),
                sendtag=tag+1,source=something(down,MPI.PROC_NULL),recvtag=tag+1)
            up===nothing || (@views local_bar[:,:,:,ly-radius+1:ly].+=from_up)
            down===nothing || (@views local_bar[:,:,:,1:radius].+=from_down)
        end
        down===nothing && (@views local_bar[:,:,:,1:1].+=sum(send_down,dims=4))
        up===nothing && (@views local_bar[:,:,:,ly:ly].+=sum(send_up,dims=4))
    end
    local_bar
end

forward_allocations(work,v,tile,c)=@allocated F.exchange_halos!(work,v,tile,c)
adjoint_allocations(work,tile,c)=@allocated F.exchange_halos_vjp!(work,tile,c)

context=initialize_parallel(options=ParallelOptions(enabled=true,threads_per_rank=Threads.nthreads()))
reference_comm=MPI.Comm_dup(F.DistributedBridge.communicator(context.bridge))   # the reference exchanges' literal tags
r=context.rank
check(condition,what)=condition || error("rank $r: $what")
total(x)=allreduce_sum(x,context)
# ⟨u, v⟩ = ⟨p, q⟩ summed over the ranks, to rounding: relative to the sum of the products' magnitudes (the sums cancel)
same_dot(u,v,p,q)=abs(total(sum(u.*v))-total(sum(p.*q)))<=1e-13*total(sum(abs.(u.*v))+sum(abs.(p.*q)))
try
    for shape in ((3,9,8),(2,3,9,8)), width in (1,2)
        root=isroot(context)
        g=root ? reshape(collect(Float64,1:prod(shape)).^1.5./7,shape) : nothing
        field=distribute_field(Float64,g,shape,context); tile=field.tile; x=field.values
        label="shape $shape width $width"
        padded=exchange_halos(field,context,width)
        check(padded==old_exchange_halos(x,tile,context,width),"exchange_halos differs from the hand-written one ($label)")
        y=sin.(reshape(collect(1.0:length(padded)),size(padded)).+r)
        xbar=F.exchange_halos_vjp(y,tile,context,width)
        check(xbar==old_exchange_halos_vjp(y,tile,context,width),"exchange_halos_vjp differs ($label)")
        check(same_dot(padded,y,x,xbar),"exchange_halos dot-product identity ($label)")
        if length(shape)==3
            work=F.HaloWork(Float64,size(x)...,width)
            check(F.exchange_halos!(work,x,tile,context)==padded,"in-place exchange differs ($label)")
            work.padded.=y
            check(F.exchange_halos_vjp!(work,tile,context)==xbar,"in-place cotangent differs ($label)")
            F.exchange_halos!(work,view(x,:,:,:),tile,context)==padded || error("a view as the block ($label)")
            work.padded.=y; F.exchange_halos_vjp!(work,tile,context)
            a1=forward_allocations(work,x,tile,context); work.padded.=y; a2=adjoint_allocations(work,tile,context)
            check(a1==0 && a2==0,"in-place exchanges allocated $a1 and $a2 bytes ($label)")
        end
    end
    # the PSF's one-axis cotangent, against the hand-written one, and in the dot-product identity with the forward
    # convolution (the padded copy, then the owned columns' convolution) along the same axis
    shape=(2,3,9,8)
    field=distribute_field(Float64,isroot(context) ? reshape(cos.(1.0:prod(shape)),shape) : nothing,shape,context)
    tile=field.tile; x=field.values; distributed=(;tile)
    for axis in (3,4), radius in (1,2)
        kernel=[1.0/(1+abs(o)+0.1o) for o in -radius:radius]
        out_bar=sin.(reshape(collect(1.0:length(x)),size(x)).*(r+1))
        bar=F._distributed_spatial_vjp(out_bar,kernel,axis,distributed,context)
        check(bar==old_spatial_vjp(out_bar,kernel,axis,tile,context),"PSF cotangent differs (axis $axis radius $radius)")
        forward=F._convolve_padded_owned(exchange_halos(field,context,radius),kernel,axis,size(x,3),size(x,4))
        check(same_dot(forward,out_bar,x,bar),"PSF dot-product identity (axis $axis radius $radius)")
    end
    MPI.Barrier(reference_comm)
    isroot(context) && println("MPI_HALO_OK ranks=$(context.size)")
finally
    MPI.free(reference_comm)
    finalize_parallel!(context)
end
