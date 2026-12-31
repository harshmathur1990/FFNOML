using Test, FFNOInversion, LinearAlgebra, Random
import WittBifrostEOS

# The total-pressure anchor (TotalPressureAnchor, src/VerticalReconstruction.jl): HSEMHS's align_ptot! with a fixed
# reference, compared with HSEMHS itself (crossings inside the column, the reference below and above it, several
# crossings); its exact tangent and adjoint in δχ, δρ, δP and δB against central differences and the dot test, with and
# without a field; the column-mass invariant (a T-like change translates each column, δ(z_k − z_{k−1}) = 0); slanted
# columns; no allocation.

const TPA=FFNOInversion
const TPA_TABLE=get(ENV,"HSEMHS_EOS_TABLE","")
isdefined(Main,:_vr_axis) || include("vertical_reconstruction.jl")

"""P [Pa] decreasing upward on the axis, with column factors; `low` columns lie entirely below the reference (P_tot of the
middle level of column (3, 2)) and `high` ones above it; on `bumpy` columns P_tot exceeds the reference again three levels
above its crossing (three crossings)."""
function _tpa_pressure(kind,axis,nx,ny;bumpy=(),low=(),high=())
    nz=length(axis); u=[(k-1)/(nz-1) for k in 1:nz]
    P=[exp10(-1.0+6.0u[k])*(1+0.2sin(1.3x+0.7y)) for k in 1:nz,x in 1:nx,y in 1:ny]
    for (x,y) in low; P[:,x,y].*=1e-4; end
    for (x,y) in high; P[:,x,y].*=1e4; end
    for (x,y) in bumpy; P[nz÷2-3,x,y]=3*P[nz÷2,3,2]; end
    P
end
_tpa_field(nz,nx,ny;scale=0.1)=MagneticField3D(scale .* [0.03cos(0.4k+x) for k in 1:nz,x in 1:nx,y in 1:ny],
    scale .* [0.02sin(0.3k-y) for k in 1:nz,x in 1:nx,y in 1:ny],scale .* [0.05+0.01sin(0.2k+x+y) for k in 1:nz,x in 1:nx,y in 1:ny])
_tpa_lnptot(P,B)=B===nothing ? log.(P) : log.(P.+(B.Bx.^2 .+B.By.^2 .+B.Bz.^2)./(2TPA._PTOT_MU0))

"""The reference: 30 % of the way from the middle level of column (3, 2) to the next (no crossing exactly on a level, where
the shift kinks)."""
_tpa_reference(lp)=(k=size(lp,1)÷2; lp[k,3,2]+0.3*(lp[k+1,3,2]-lp[k,3,2]))

"""A workspace, χ and ρ of the vertical tests, P and B, and an anchor on P_tot of the middle of column (3, 2) (no gauge)."""
function _tpa_setup(kind;nx=5,ny=4,field=true,mu=0.7,kwargs...)
    ws,axis,chi,rho=_vr_setup(kind;nx,ny,mu)
    P=_tpa_pressure(kind,axis,nx,ny;kwargs...); B=field ? _tpa_field(length(axis),nx,ny) : nothing
    lref=_tpa_reference(_tpa_lnptot(P,B))
    a=TotalPressureAnchor(nx,ny;ln_reference=lref,gravity=274.0,pressure=P,rho=rho,field=B)
    ws,axis,chi,rho,P,B,a
end

@testset "Total-pressure anchor: HSEMHS's align_ptot! ($kind, field $field)" for kind in (:log10tau500,:log10m),field in (false,true)
    isfile(TPA_TABLE) || (@info "HSEMHS EOS table not found; skipping the comparison with align_ptot!"; continue)
    H=TPA.HSEMHS; H.ensure_mpi()
    tab=WittBifrostEOS.load_table(TPA_TABLE)
    nx,ny=6,5
    ws,axis,chi,_,P,B,_=_tpa_setup(kind;nx,ny,field,bumpy=((2,3),(5,1)),low=((1,1),),high=((6,5),))
    nz=length(axis)
    T=[5200.0+800sin(0.2k+x-y) for k in 1:nz,x in 1:nx,y in 1:ny]
    rho=[exp(WittBifrostEOS.lnrho(tab,log(T[i]),log(P[i]))[1]) for i in eachindex(T)]; rho=reshape(rho,size(T))
    lp=_tpa_lnptot(P,B); lref=_tpa_reference(lp)
    a=TotalPressureAnchor(nx,ny;ln_reference=lref,gravity=274.0,pressure=P,rho=rho,field=B)
    # ẑ (the unanchored heights) of the reconstruction, then HSEMHS's alignment of the same heights
    reconstruct_vertical!(ws,kind,axis,chi,rho,TopAnchor(zeros(nx,ny);source=:zero)); zhat=copy(ws.z)
    reconstruct_vertical!(ws,kind,axis,chi,rho,a); mine=copy(ws.z); level=copy(ws.anchor_level)
    zyx(f)=permutedims(f,(1,3,2))
    par=H.init_parallel(TPA.MPI.COMM_SELF,nx,ny,nz)
    zh=zyx(zhat); zero3=zeros(nz,ny,nx)
    Bx,By,Bz=field ? (zyx(B.Bx),zyx(B.By),zyx(B.Bz)) : (zero3,zero3,zero3)
    _,nbelow=H.PoissonTau.align_ptot!(par,zh,zyx(log.(P)),zyx(log.(T)),Bx,By,Bz,tab,274.0;ref=lref)
    H.free_parallel!(par)
    theirs=permutedims(zh,(1,3,2))
    @test maximum(abs.(mine.-theirs))<=1e-9*maximum(abs,mine)
    # the four cases occur: inside, below (code nz+1), above (code 1), and the deepest of two crossings
    @test level[1,1]==nz+1 && level[6,5]==1 && nbelow==count(==(nz+1),level)
    @test all(2<=level[x,y]<=nz for x in 1:nx,y in 1:ny if (x,y)∉((1,1),(6,5)))
    for (x,y) in ((2,3),(5,1))
        crossings=[k for k in 2:nz if (lp[k-1,x,y]<lref)!=(lp[k,x,y]<lref)]
        @test length(crossings)>=2 && level[x,y]==maximum(crossings)              # the deepest: first met going up
    end
    # P_tot = P_ref at z = 0 where it crosses inside the column
    for x in 1:nx,y in 1:ny
        k=level[x,y]; 2<=k<=nz || continue
        θ=(lref-lp[k-1,x,y])/(lp[k,x,y]-lp[k-1,x,y]); @test abs((1-θ)*mine[k-1,x,y]+θ*mine[k,x,y])<=1e-9*maximum(abs,mine)
    end
end

@testset "Total-pressure anchor: exact tangent and adjoint ($kind, field $field)" for kind in (:log10tau500,:log10m),field in (false,true)
    rng=MersenneTwister(5); nx,ny=5,4
    ws,axis,chi,rho,P,B,a=_tpa_setup(kind;nx,ny,field,bumpy=((2,3),),low=((1,1),),high=((5,4),))
    a.gauge=-123.4
    reconstruct_vertical!(ws,kind,axis,chi,rho,a); base=(copy(ws.z),copy(ws.tau),copy(ws.m)); level=copy(ws.anchor_level)
    @test level[1,1]==length(axis)+1 && level[5,4]==1
    dchi=chi.*randn(rng,size(chi)); drho=rho.*randn(rng,size(rho)); dP=P.*randn(rng,size(P))
    dB=field ? MagneticField3D(0.01randn(rng,size(P)),0.01randn(rng,size(P)),0.01randn(rng,size(P))) : nothing
    dz=zeros(size(chi)); dt=zeros(size(chi)); dm=zeros(size(chi))
    reconstruct_vertical_jvp!(dz,dt,dm,ws,kind,axis,chi,rho,dchi,drho,a;dpressure=dP,dfield=dB)
    # central differences with one Richardson step, all inputs moved together (the anchor reads P and B in place)
    function at(e)
        Pe=P.+e.*dP; Be=field ? MagneticField3D(B.Bx.+e.*dB.Bx,B.By.+e.*dB.By,B.Bz.+e.*dB.Bz) : nothing
        ae=TotalPressureAnchor(nx,ny;ln_reference=a.ln_reference,gravity=a.gravity,pressure=Pe,rho=rho.+e.*drho,field=Be,gauge=a.gauge)
        reconstruct_vertical!(ws,kind,axis,chi.+e.*dchi,rho.+e.*drho,ae)
        @test ws.anchor_level==level                                        # no bracket change inside the difference
        (copy(ws.z),copy(ws.tau),copy(ws.m))
    end
    d(h)=map((p,m)->(p.-m)./(2h),at(h),at(-h)); h=1e-5
    fd=map((x,y)->(4x.-y)./3,d(h/2),d(h))
    @test _vr_rel(dz,fd[1])<=1e-7 && _vr_rel(dt,fd[2])<=1e-7 && _vr_rel(dm,fd[3])<=1e-7
    reconstruct_vertical!(ws,kind,axis,chi,rho,a); @test (ws.z,ws.tau,ws.m)==base
    # adjoint
    zb=randn(rng,size(chi))./1e5; tb=randn(rng,size(chi)); mb=randn(rng,size(chi))./maximum(abs,base[3])
    cb=zeros(size(chi)); rb=zeros(size(chi)); Pb=zeros(size(chi)); Bb=field ? MagneticField3D(zeros(size(P)),zeros(size(P)),zeros(size(P))) : nothing
    reconstruct_vertical_vjp!(cb,rb,ws,kind,axis,chi,rho,zb,tb,mb,a;pressure_bar=Pb,field_bar=Bb)
    lhs=dot(zb,dz)+dot(tb,dt)+dot(mb,dm)
    rhs=dot(cb,dchi)+dot(rb,drho)+dot(Pb,dP)+(field ? dot(Bb.Bx,dB.Bx)+dot(Bb.By,dB.By)+dot(Bb.Bz,dB.Bz) : 0.0)
    scale=sum(abs,zb.*dz)+sum(abs,tb.*dt)+sum(abs,mb.*dm)
    @info "total-pressure anchor derivatives ($kind, field $field)" fd_rel_z=_vr_rel(dz,fd[1]) dot_rel=abs(lhs-rhs)/scale
    @test abs(lhs-rhs)<=1e-11*scale
    # column mass: with ρ fixed a change of χ and P translates every column as a whole, δ(z_k − z_{k−1}) = 0 exactly
    if kind===:log10m
        reconstruct_vertical_jvp!(dz,nothing,nothing,ws,kind,axis,chi,rho,dchi,nothing,a;dpressure=dP,dfield=dB)
        @test all(dz[k,x,y]===dz[1,x,y] for k in axes(dz,1),x in 1:nx,y in 1:ny)
        @test any(!iszero,dz)
        # forward: P changes (a temperature change at fixed ρ), the spacing stays to rounding, the column moves
        z0=copy(ws.z); P.*=(1 .+ 0.05 .* sin.(reshape(1:length(P),size(P))))
        reconstruct_vertical!(ws,kind,axis,chi,rho,a)
        @test maximum(abs.(diff(ws.z;dims=1).-diff(z0;dims=1)))<=1e-12*maximum(abs,z0) && ws.z!=z0
    end
end

# measured inside a function, after warm-up calls
function _tpa_bytes(ws,kind,axis,chi,rho,a,dz,dc,dP,dB,cb,zb,Pb,Bb)
    f()=reconstruct_vertical!(ws,kind,axis,chi,rho,a)
    j()=reconstruct_vertical_jvp!(dz,nothing,nothing,ws,kind,axis,chi,rho,dc,nothing,a;dpressure=dP,dfield=dB)
    v()=reconstruct_vertical_vjp!(cb,nothing,ws,kind,axis,chi,rho,zb,nothing,nothing,a;pressure_bar=Pb,field_bar=Bb)
    (_vr_bytes(f),_vr_bytes(j),_vr_bytes(v))
end

@testset "Total-pressure anchor: slanted columns, description, allocation" begin
    kind=:log10tau500; axis=_vr_axis(kind); nx,ny=4,3; chi,rho=_vr_fields(kind,axis,nx,ny); xs=collect(1.0:nx); ys=collect(1.0:ny)
    P=_tpa_pressure(kind,axis,nx,ny); B=_tpa_field(length(axis),nx,ny)
    a=TotalPressureAnchor(nx,ny;ln_reference=log(P[end-3,2,2]),gravity=274.0,pressure=P,rho=rho,field=B,gauge=12.0)
    out=map((ViewGeometry(0.6,30.0,:inclined),ViewGeometry(0.6,30.0,:plane_parallel))) do v
        ws=VerticalReconstructionWorkspace(Grid3D(VerticalAxis(kind,axis),xs,ys,v),nx,ny); set_top_column_mass!(ws,1e-3)
        reconstruct_vertical!(ws,kind,axis,chi,rho,a); (copy(ws.z),copy(ws.anchor_level))
    end
    @test out[1]==out[2]                       # the alignment runs along each column, the same as the vertical μ column
    @test occursin("P_ref",describe_anchor(a)) && occursin("gauge of 12.0 m",describe_anchor(a))
    @test_throws ArgumentError TotalPressureAnchor(nx,ny;ln_reference=NaN,gravity=274.0,pressure=P,rho=rho)
    @test_throws DimensionMismatch TotalPressureAnchor(nx+1,ny;ln_reference=1.0,gravity=274.0,pressure=P,rho=rho)
    ws=VerticalReconstructionWorkspace(kind,axis,nx,ny;mu=0.8); set_top_column_mass!(ws,1e-3)
    dz,dc,dP=zeros(size(P)),0.1chi,0.1P; dB=MagneticField3D(0.1B.Bx,0.1B.By,0.1B.Bz)
    cb,Pb=zeros(size(P)),zeros(size(P)); Bb=MagneticField3D(zeros(size(P)),zeros(size(P)),zeros(size(P))); zb=fill(1e-5,size(P))
    bytes=_tpa_bytes(ws,kind,axis,chi,rho,a,dz,dc,dP,dB,cb,zb,Pb,Bb)
    @info "total-pressure anchor bytes per call after warm-up (forward, jvp, vjp)" threads=Threads.nthreads() bytes
    Threads.nthreads()==1 ? (@test all(==(0),bytes)) : (@test all(<=(16_384),bytes))
end
