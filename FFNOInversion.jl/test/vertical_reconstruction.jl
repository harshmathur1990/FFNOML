using Test, FFNOInversion, LinearAlgebra

# Vertical reconstruction (src/VerticalReconstruction.jl): the discrete height and trapezoid relations in the three native
# coordinates, orientation and μ, column heights, agreement with given_geometry!, the anchors' invariants, exact tangents
# and adjoints, the z-mode τ₁ closure, slanted columns, and no allocation.

const VR=FFNOInversion

"""Nonuniform axes of `nz` levels, top first: log τ and log m increasing (0 not a level unless `with_zero`), z decreasing."""
function _vr_axis(kind;nz=29,with_zero=false)
    u=[(k-1)/(nz-1) for k in 1:nz]
    a=if kind===:log10tau500
        -6.3 .+ 7.9 .* u.^1.3 .+ 0.04 .* sin.(3.1 .* (1:nz))
    elseif kind===:log10m
        -4.7 .+ 7.2 .* u.^0.9 .+ 0.03 .* cos.(2.3 .* (1:nz))
    else
        2.1e6 .* (1 .- u.^0.55) .- 9.0e4 .+ 1.5e3 .* sin.(1.7 .* (1:nz))
    end
    if with_zero
        j=argmin(abs.(a)); a[j]=0.0
    end
    kind===:z_m ? (@assert all(<(0),diff(a))) : (@assert all(>(0),diff(a)))
    a
end

"""Positive, horizontally inhomogeneous χ₅₀₀ [m⁻¹] and ρ [kg m⁻³] on an axis (nz, nx, ny): power laws of the native
coordinate (exponentials of height on z) with column-dependent factors."""
function _vr_fields(kind,axis,nx,ny)
    nz=length(axis)
    if kind===:z_m
        chi=[2e-4*exp(-axis[k]/1.4e5)*(1+0.25sin(0.9x+0.4y+0.2k)) for k in 1:nz,x in 1:nx,y in 1:ny]
        rho=[3e-4*exp(-axis[k]/1.2e5)*(1+0.15cos(0.6x-0.5y+0.3k)) for k in 1:nz,x in 1:nx,y in 1:ny]
    elseif kind===:log10tau500
        chi=[3e-5*exp10(0.85axis[k])*(1+0.25sin(0.9x+0.4y+0.2k)) for k in 1:nz,x in 1:nx,y in 1:ny]
        rho=[2e-6*exp10(0.7axis[k])*(1+0.15cos(0.6x-0.5y+0.3k)) for k in 1:nz,x in 1:nx,y in 1:ny]
    else
        chi=[1.5e2*exp10(1.05axis[k])*(1+0.25sin(0.9x+0.4y+0.2k))*1e-6 for k in 1:nz,x in 1:nx,y in 1:ny]
        rho=[4e-5*exp10(0.95axis[k])*(1+0.15cos(0.6x-0.5y+0.3k)) for k in 1:nz,x in 1:nx,y in 1:ny]
    end
    chi,rho
end

"""A workspace with m₁ set (τ and z modes: the hydrostatic top of an isothermal P), reconstructed once."""
function _vr_setup(kind;nx=4,ny=3,mu=0.7,with_zero=false,column_z=nothing,axis=_vr_axis(kind;with_zero))
    chi,rho=_vr_fields(kind,axis,nx,ny)
    ws=VerticalReconstructionWorkspace(kind,axis,nx,ny;mu,column_z)
    kind===:log10m || hydrostatic_top_column_mass!(ws,[1.2e-2*(1+0.1x+0.05y) for k in 1:length(axis),x in 1:nx,y in 1:ny],274.0)
    ws,axis,chi,rho
end

_vr_ref(nx,ny)=[400sin(2π*x/nx)*cos(2π*y/ny)+35.0 for x in 1:nx,y in 1:ny]
function _vr_anchors(kind,axis,nx,ny)
    zr=_vr_ref(nx,ny)
    kind===:z_m && return Any[nothing]
    on=kind===:log10tau500 ? 0.0 : axis[div(length(axis),2)]
    off=kind===:log10tau500 ? -0.37 : (axis[9]+axis[10])/2
    anchors=Any[TauUnityAnchor(),TopAnchor(zr),NativeLevelAnchor(kind,axis,off,zr)]
    any(==(on),axis) && push!(anchors,NativeLevelAnchor(kind,axis,on,zr))
    anchors
end

_vr_snapshot(ws)=(copy(ws.z),copy(ws.tau),copy(ws.m))
function _vr_eval(ws,kind,axis,chi,rho,anchor)
    reconstruct_vertical!(ws,kind,axis,chi,rho,anchor); _vr_snapshot(ws)
end

"""Central difference with one Richardson step (error O(h⁴))."""
function _vr_fd(ws,kind,axis,chi,rho,dchi,drho,anchor,h)
    F(e)=_vr_eval(ws,kind,axis,chi.+e.*dchi,rho.+e.*drho,anchor)
    d(h)=map((p,m)->(p.-m)./(2h),F(h),F(-h))
    map((a,b)->(4a.-b)./3,d(h/2),d(h))
end
"""z at τ = 1 of a column (linear in τ, as the anchor)."""
function _vr_interp_tau1(z,tau)
    j=findfirst(>=(1.0),tau); j===nothing && return z[end]; j==1 && return z[1]
    z[j-1]+(z[j]-z[j-1])*(1-tau[j-1])/(tau[j]-tau[j-1])
end
_vr_rel(a,b)=(s=max(norm(b),norm(a)); s==0 ? 0.0 : norm(a.-b)/s)

@testset "Vertical reconstruction: primitives and their exact transposes" begin
    n=17; s=cumsum(0.1 .+ rand(n)); w=0.5 .+ rand(n); z=zeros(n); mu=0.63
    cumulative_height!(z,s,w,mu,12.5)
    @test z[1]==12.5 && all(<(0),diff(z))
    @test all(k->isapprox(z[k]-z[k-1],-2mu*(s[k]-s[k-1])/(w[k]+w[k-1]);rtol=1e-12),2:n)
    q=zeros(n); cumulative_trapezoid!(q,w,z,mu,0.3)
    @test q[1]==0.3 && all(k->isapprox(q[k]-q[k-1],(w[k]+w[k-1])*(z[k-1]-z[k])/(2mu);rtol=1e-12),2:n)
    # exact transposes: ⟨z̄, J δw⟩ = ⟨Jᵀ z̄, δw⟩
    dw=randn(n); zb=randn(n); dz=zeros(n); cumulative_height_jvp!(dz,s,w,dw,mu)
    wb=zeros(n); G=cumulative_height_vjp!(wb,s,w,zb,mu)
    @test isapprox(dot(zb,dz),dot(wb,dw);rtol=1e-13) && G≈sum(zb)
    dz2=randn(n); qb=randn(n); dq=zeros(n); dq1=0.7
    cumulative_trapezoid_jvp!(dq,w,z,dw,dz2,mu,dq1)
    wb2=zeros(n); zb2=zeros(n); Q=cumulative_trapezoid_vjp!(wb2,zb2,w,z,qb,mu)
    @test isapprox(dot(qb,dq),dot(wb2,dw)+dot(zb2,dz2)+Q*dq1;rtol=1e-13)
end

@testset "Vertical reconstruction: discrete relations, orientation, μ ($kind)" for kind in (:log10tau500,:log10m,:z_m)
    for anchor in _vr_anchors(kind,_vr_axis(kind),4,3)
        ws,axis,chi,rho=_vr_setup(kind); mu=ws.mu
        reconstruct_vertical!(ws,kind,axis,chi,rho,anchor)
        for y in 1:3, x in 1:4
            z=ws.z[:,x,y]; tau=ws.tau[:,x,y]; m=ws.m[:,x,y]; c=chi[:,x,y]; r=rho[:,x,y]; zs=maximum(abs,z)
            @test all(<(0),diff(z)) && all(>(0),diff(tau)) && all(>(0),diff(m)) && tau[1]>0 && m[1]>0      # top first
            # height recurrence on the native coordinate, trapezoids of the others (relative to the column's scale)
            if kind!==:z_m
                wt=kind===:log10tau500 ? c : r; sv=kind===:log10tau500 ? tau : m
                @test all(k->abs((z[k]-z[k-1])+2mu*(sv[k]-sv[k-1])/(wt[k]+wt[k-1]))<=1e-12zs,2:length(z))
            end
            @test all(k->isapprox(tau[k]-tau[k-1],(c[k]+c[k-1])*(z[k-1]-z[k])/(2mu);rtol=1e-10,atol=1e-13tau[k]),2:length(z))
            @test all(k->isapprox(m[k]-m[k-1],(r[k]+r[k-1])*(z[k-1]-z[k])/(2mu);rtol=1e-10,atol=1e-13m[k]),2:length(z))
            kind===:log10tau500 && @test tau==exp10.(axis)
            kind===:log10m && @test m==exp10.(axis) && tau[1]==c[1]/r[1]*m[1]
            kind===:z_m && @test tau[1]==c[1]*ws.top_length[x,y]/mu && z==axis
        end
    end
    # μ applied once: on τ and m axes z ∝ μ (line-of-sight coordinate fixed) and the other line-of-sight integral is
    # unchanged; on z, τ and m ∝ 1/μ
    anchor=kind===:z_m ? nothing : TopAnchor(zeros(4,3);source=:zero)
    w1,axis,chi,rho=_vr_setup(kind;mu=1.0); w2,_,_,_=_vr_setup(kind;mu=0.5)
    kind===:log10m || (set_top_column_mass!(w1,3e-6); set_top_column_mass!(w2,kind===:z_m ? 6e-6 : 3e-6))
    reconstruct_vertical!(w1,kind,axis,chi,rho,anchor); reconstruct_vertical!(w2,kind,axis,chi,rho,anchor)
    if kind===:z_m
        @test w2.z==w1.z && isapprox(w2.tau,2w1.tau;rtol=1e-14) && isapprox(w2.m,2w1.m;rtol=1e-14)
    else
        @test isapprox(w2.z,0.5w1.z;rtol=1e-14) && isapprox(w2.tau,w1.tau;rtol=1e-13) && isapprox(w2.m,w1.m;rtol=1e-13)
    end
end

@testset "Vertical reconstruction: column heights on z kept exactly" begin
    axis=_vr_axis(:z_m); nz=length(axis)
    cz=[axis[k]*(1+0.08sin(1.3x+0.7y))+2.5e3*cos(0.9x-0.4y) for k in 1:nz,x in 1:4,y in 1:3]
    ws,_,chi,rho=_vr_setup(:z_m;column_z=cz)
    z0=copy(ws.z); reconstruct_vertical!(ws,:z_m,axis,chi,rho,nothing)
    @test ws.z==cz && ws.z==z0                                                     # never written
    @test ws.top_length==[(cz[1,x,y]-cz[2,x,y])/2 for x in 1:4,y in 1:3]
    for y in 1:3, x in 1:4
        zg=copy(cz[:,x,y]); lg=zeros(nz)
        FFNOInversion.given_geometry!(zg,lg,:z_m,cz[:,x,y],rho[:,x,y],chi[:,x,y],ws.mu)
        @test zg==cz[:,x,y]
        ws.tau[1,x,y]<=1 && @test isapprox(log10.(ws.tau[:,x,y]),lg;atol=1e-12)
        k=2:nz; @test all(isapprox.(diff(ws.tau[:,x,y]),(chi[k,x,y].+chi[k.-1,x,y]).*(cz[k.-1,x,y].-cz[k,x,y])./(2ws.mu);rtol=1e-12))
    end
end

@testset "Vertical reconstruction: TauUnityAnchor equals given_geometry! ($kind)" for kind in (:log10tau500,:log10m,:z_m)
    ws,axis,chi,rho=_vr_setup(kind;nx=5,ny=4,mu=0.81)
    anchor=kind===:z_m ? nothing : TauUnityAnchor()
    reconstruct_vertical!(ws,kind,axis,chi,rho,anchor)
    lt=zeros(size(ws.z)); FFNOInversion.logtau500!(lt,ws)
    worst_z=0.0; worst_t=0.0; compared=0
    for y in 1:4, x in 1:5
        zg=kind===:z_m ? copy(axis) : zeros(length(axis)); lg=zeros(length(axis))
        FFNOInversion.given_geometry!(zg,lg,kind,axis,rho[:,x,y],chi[:,x,y],ws.mu)
        kind===:z_m && ws.tau[1,x,y]>1 && continue                                 # given resets τ₁ there
        worst_z=max(worst_z,maximum(abs,ws.z[:,x,y].-zg)/maximum(abs,zg)); worst_t=max(worst_t,maximum(abs,lt[:,x,y].-lg)); compared+=1
        kind===:z_m || @test abs(_vr_interp_tau1(ws.z[:,x,y],ws.tau[:,x,y]))<=1e-12maximum(abs,zg)      # z(τ = 1) = 0
    end
    @test compared>0 && worst_z<=1e-12 && worst_t<=1e-12
    @info "TauUnityAnchor vs given_geometry! ($kind)" columns=compared worst_z_relative=worst_z worst_logtau_dex=worst_t
    kind===:log10tau500 && @test all(lt[k,x,y]===axis[k] for k in eachindex(axis),x in 1:5,y in 1:4)  # the axis, bitwise
    # the column mass of given_column_mass (m₁ = P₁/(μ g)), on τ and z
    if kind!==:log10m
        nz=length(axis); g=274.0; P=[1.2e-2*(1+0.1x+0.05y) for k in 1:nz,x in 1:5,y in 1:4]
        hydrostatic_top_column_mass!(ws,P,g); reconstruct_vertical!(ws,kind,axis,chi,rho,anchor)
        grid=Grid3D(VerticalAxis(kind,axis),collect(1.0:5.0),collect(1.0:4.0),ViewGeometry(mu=ws.mu))
        o=ones(nz,5,4); T=5e3o
        a=Atmosphere3D(grid,T,0 .*o,0 .*o,0 .*o,0 .*o;pgas=P,rho=rho,z=kind===:z_m ? nothing : ws.z)
        kind===:z_m && (a.z=copy(ws.z))
        @test isapprox(FFNOInversion.given_column_mass(a,g),ws.m;rtol=1e-12)
    end
end

@testset "Vertical reconstruction: anchor invariants ($kind)" for kind in (:log10tau500,:log10m)
    nx,ny=5,4
    ws,axis,chi,rho=_vr_setup(kind;nx,ny,with_zero=true); zr=_vr_ref(nx,ny)
    on=kind===:log10tau500 ? 0.0 : axis[14]; j=findfirst(==(on),axis)
    off=kind===:log10tau500 ? -0.37 : (axis[9]+axis[10])/2
    # a temperature-like perturbation of χ (and, in m mode, of ρ): a bump in depth whose amplitude varies by column
    bump=[0.35exp(-((axis[k]-axis[end÷2])/1.2)^2)*(1+0.6sin(1.1x+0.5y)) for k in eachindex(axis),x in 1:nx,y in 1:ny]
    for (chi_i,rho_i) in ((chi,rho),(chi.*(1 .+bump),rho),(chi,rho.*(1 .+0.5bump)))
        a=NativeLevelAnchor(kind,axis,on,zr); reconstruct_vertical!(ws,kind,axis,chi_i,rho_i,a)
        @test all(ws.z[j,x,y]==zr[x,y] for x in 1:nx,y in 1:ny)                        # exact on a level
        a=NativeLevelAnchor(kind,axis,off,zr); reconstruct_vertical!(ws,kind,axis,chi_i,rho_i,a)
        h=zeros(nx,ny); FFNOInversion.native_level_heights!(h,a,ws.z)
        @test maximum(abs,h.-zr)<=1e-9
        reconstruct_vertical!(ws,kind,axis,chi_i,rho_i,TopAnchor(zr)); @test ws.z[1,:,:]==zr
        reconstruct_vertical!(ws,kind,axis,chi_i,rho_i,TauUnityAnchor())
        @test all(abs(_vr_interp_tau1(ws.z[:,x,y],ws.tau[:,x,y]))<=1e-12maximum(abs,ws.z[:,x,y]) for x in 1:nx,y in 1:ny)
    end
    # the corrugation survives a χ change; in m mode z does not move at all (ρ prescribed), in τ mode τ does not
    a=NativeLevelAnchor(kind,axis,on,zr)
    z0,t0,m0=_vr_eval(ws,kind,axis,chi,rho,a); z1,t1,m1=_vr_eval(ws,kind,axis,chi.*(1 .+bump),rho,a)
    kind===:log10m && @test z1==z0 && m1==m0 && t1!=t0
    kind===:log10tau500 && @test t1==t0 && z1!=z0
    # in τ mode the native-level anchor at log τ = 0 with zero reference heights is the τ = 1 convention
    if kind===:log10tau500
        zt,_,_=_vr_eval(ws,kind,axis,chi,rho,TauUnityAnchor())
        zn,_,_=_vr_eval(ws,kind,axis,chi,rho,NativeLevelAnchor(kind,axis,0.0,zeros(nx,ny);source=:zero))
        @test maximum(abs,zt.-zn)<=1e-12maximum(abs,zt)
    end
    # m mode, the default anchor level from the initial τ = 1 surface and the heights it had (source :initial): the same z
    if kind===:log10m
        zt,_,_=_vr_eval(ws,kind,axis,chi,rho,TauUnityAnchor())
        lm=zeros(nx,ny); tau_unity_log10m!(lm,ws); v=sum(lm)/length(lm)
        @test all(abs(log10(_vr_interp_tau1(ws.m[:,x,y],ws.tau[:,x,y]))-lm[x,y])<1e-14 for x in 1:nx,y in 1:ny)
        probe=NativeLevelAnchor(kind,axis,v,zeros(nx,ny)); h=zeros(nx,ny); FFNOInversion.native_level_heights!(h,probe,zt)
        zn,_,_=_vr_eval(ws,kind,axis,chi,rho,NativeLevelAnchor(kind,axis,v,h;source=:initial))
        @test maximum(abs,zn.-zt)<=1e-9
    end
end

@testset "Vertical reconstruction: anchors described for the log" begin
    axis=_vr_axis(:log10tau500)
    @test occursin("NOT kept",describe_anchor(NativeLevelAnchor(:log10tau500,axis,0.0,zeros(2,2);source=:zero)))
    @test occursin("z_reference_m",describe_anchor(TopAnchor(ones(2,2))))
    @test occursin("kinks",describe_anchor(TauUnityAnchor())) && occursin("kept exactly",describe_anchor(nothing))
    @test_throws ArgumentError NativeLevelAnchor(:log10tau500,axis,axis[end]+1,zeros(2,2))
    @test_throws ArgumentError NativeLevelAnchor(:z_m,axis,0.0,zeros(2,2))
    ws,axis2,chi,rho=_vr_setup(:log10m)
    @test_throws ArgumentError reconstruct_vertical!(ws,:log10m,axis2,chi,rho,NativeLevelAnchor(:log10tau500,axis,0.0,zeros(4,3)))
    @test_throws DimensionMismatch reconstruct_vertical!(ws,:log10m,axis2,chi,rho,TopAnchor(zeros(3,3)))
    @test_throws ArgumentError reconstruct_vertical!(ws,:log10m,axis2,chi,rho,nothing)
    wz,az,cz,rz=_vr_setup(:z_m); @test_throws ArgumentError reconstruct_vertical!(wz,:z_m,az,cz,rz,TauUnityAnchor())
    wt=VerticalReconstructionWorkspace(:log10tau500,axis,4,3;mu=1.0); c,r=_vr_fields(:log10tau500,axis,4,3)
    @test_throws ArgumentError reconstruct_vertical!(wt,:log10tau500,axis,c,r,TauUnityAnchor())   # m₁ not set
end

@testset "Vertical reconstruction: tangent vs finite differences, adjoint dot test ($kind)" for kind in (:log10tau500,:log10m,:z_m)
    nx,ny=4,3; worst_dot=0.0; worst_fd=0.0
    for anchor in _vr_anchors(kind,_vr_axis(kind;with_zero=true),nx,ny)
        ws,axis,chi,rho=_vr_setup(kind;nx,ny,with_zero=true)
        dchi=chi.*randn(size(chi)); drho=rho.*randn(size(rho))
        base=_vr_eval(ws,kind,axis,chi,rho,anchor); level=copy(ws.anchor_level)
        dz=zeros(size(chi)); dt=zeros(size(chi)); dm=zeros(size(chi))
        reconstruct_vertical_jvp!(dz,dt,dm,ws,kind,axis,chi,rho,dchi,drho,anchor)
        # adjoint, at the same state: cotangents scaled so that each output weighs about equally
        zb=randn(size(chi))./maximum(abs,base[1]); tb=randn(size(chi))./maximum(abs,base[2]); mb=randn(size(chi))./maximum(abs,base[3])
        cb=zeros(size(chi)); rb=zeros(size(chi))
        reconstruct_vertical_vjp!(cb,rb,ws,kind,axis,chi,rho,zb,tb,mb,anchor)
        lhs=dot(zb,dz)+dot(tb,dt)+dot(mb,dm); rhs=dot(cb,dchi)+dot(rb,drho)
        scale=sum(abs,zb.*dz)+sum(abs,tb.*dt)+sum(abs,mb.*dm)
        @test abs(lhs-rhs)<=1e-10scale
        fd=_vr_fd(ws,kind,axis,chi,rho,dchi,drho,anchor,1e-4)
        @test ws.anchor_level==level                                    # no τ = 1 bracket change inside the difference
        @test _vr_rel(dz,fd[1])<=1e-8 && _vr_rel(dt,fd[2])<=1e-8 && _vr_rel(dm,fd[3])<=1e-8
        worst_dot=max(worst_dot,abs(lhs-rhs)/scale); worst_fd=max(worst_fd,_vr_rel(dz,fd[1]),_vr_rel(dt,fd[2]),_vr_rel(dm,fd[3]))
        kind===:log10tau500 && @test all(==(0),dt)
        kind===:log10m && @test all(==(0),dm)
        kind===:z_m && @test all(==(0),dz)
        # skipped outputs and inputs (nothing) give the same per-quantity results, at the base state again
        @test _vr_eval(ws,kind,axis,chi,rho,anchor)==base
        dz2=zeros(size(chi)); reconstruct_vertical_jvp!(dz2,nothing,nothing,ws,kind,axis,chi,rho,dchi,drho,anchor)
        @test dz2==dz
        cb2=zeros(size(chi)); reconstruct_vertical_vjp!(cb2,nothing,ws,kind,axis,chi,rho,zb,tb,mb,anchor)
        @test cb2==cb
        # m mode with a native-level or top anchor and ρ fixed: δz ≡ 0 exactly
        if kind===:log10m && !(anchor isa TauUnityAnchor)
            reconstruct_vertical_jvp!(dz2,nothing,nothing,ws,kind,axis,chi,rho,dchi,nothing,anchor)
            @test all(==(0),dz2)
        end
    end
    @info "vertical reconstruction derivatives ($kind, every anchor)" worst_adjoint_dot_relative=worst_dot worst_tangent_vs_richardson_relative=worst_fd
end

@testset "Vertical reconstruction: z-mode τ₁ closure positive and differentiable" begin
    ws,axis,chi,rho=_vr_setup(:z_m;nx=3,ny=2)
    chi[1,1,1]*=1e7                                                        # an optically thick top: given_geometry! resets it
    reconstruct_vertical!(ws,:z_m,axis,chi,rho,nothing)
    @test ws.tau[1,1,1]>1 && ws.tau[1,1,1]==chi[1,1,1]*ws.top_length[1,1]/ws.mu && ws.top_length[1,1]==(axis[1]-axis[2])/2 && all(>(0),ws.tau[1,:,:])
    zg=copy(axis); lg=zeros(length(axis)); FFNOInversion.given_geometry!(zg,lg,:z_m,axis,rho[:,1,1],chi[:,1,1],ws.mu)
    @test lg[1]<log10(ws.tau[1,1,1])                                       # the reset, which this closure does not have
    d=zeros(size(chi)); d[1,1,1]=chi[1,1,1]; dt=zeros(size(chi))
    reconstruct_vertical_jvp!(nothing,dt,nothing,ws,:z_m,axis,chi,rho,d,nothing,nothing)
    fd=_vr_fd(ws,:z_m,axis,chi,rho,d,zero(rho),nothing,1e-3)
    @test isapprox(dt[1,1,1],chi[1,1,1]*ws.top_length[1,1]/ws.mu;rtol=1e-14) && _vr_rel(dt,fd[2])<=1e-10
    w2=VerticalReconstructionWorkspace(:z_m,axis,3,2;mu=ws.mu,top_length=5e4); set_top_column_mass!(w2,1.0)
    reconstruct_vertical!(w2,:z_m,axis,chi,rho,nothing); @test w2.tau[1,:,:]==chi[1,:,:].*5e4./ws.mu
end

@testset "Vertical reconstruction: slanted columns as vertical ones ($kind)" for kind in (:log10tau500,:log10m,:z_m)
    axis=_vr_axis(kind); nx,ny=4,3; chi,rho=_vr_fields(kind,axis,nx,ny); xs=collect(1.0:nx); ys=collect(1.0:ny)
    anchor=kind===:z_m ? nothing : NativeLevelAnchor(kind,axis,(axis[11]+axis[12])/2,_vr_ref(nx,ny))
    out=map((ViewGeometry(0.6,30.0,:inclined),ViewGeometry(0.6,30.0,:plane_parallel))) do v
        ws=VerticalReconstructionWorkspace(Grid3D(VerticalAxis(kind,axis),xs,ys,v),nx,ny)
        kind===:log10m || set_top_column_mass!(ws,[1e-4x+2e-5y for x in 1:nx,y in 1:ny])
        _vr_eval(ws,kind,axis,chi,rho,anchor)
    end
    @test is_slanted(ViewGeometry(0.6,30.0,:inclined)) && out[1]==out[2]
    # a column alone gives the same as inside the tile
    ws=VerticalReconstructionWorkspace(kind,axis,1,1;mu=0.6); kind===:log10m || set_top_column_mass!(ws,1e-4*3+2e-5*2)
    a1=anchor===nothing ? nothing : NativeLevelAnchor(kind,axis,anchor.value,fill(_vr_ref(nx,ny)[3,2],1,1))
    one=_vr_eval(ws,kind,axis,chi[:,3:3,2:2],rho[:,3:3,2:2],a1)
    @test one[1][:,1,1]==out[1][1][:,3,2] && one[2][:,1,1]==out[1][2][:,3,2] && one[3][:,1,1]==out[1][3][:,3,2]
end

# allocation, measured inside functions after warm-up
_vr_bytes(f)=(f(); f(); minimum(@allocated(f()) for _ in 1:3))
_vr_fwd(ws,kind,axis,chi,rho,a)=reconstruct_vertical!(ws,kind,axis,chi,rho,a)
_vr_jvp(dz,dt,dm,ws,kind,axis,chi,rho,dc,dr,a)=reconstruct_vertical_jvp!(dz,dt,dm,ws,kind,axis,chi,rho,dc,dr,a)
_vr_vjp(cb,rb,ws,kind,axis,chi,rho,zb,tb,mb,a)=reconstruct_vertical_vjp!(cb,rb,ws,kind,axis,chi,rho,zb,tb,mb,a)

@testset "Vertical reconstruction: no allocation after warm-up" begin
    n=40; s=cumsum(rand(n)); w=rand(n).+0.5; z=zeros(n); q=zeros(n); dw=randn(n); dz=zeros(n); wb=zeros(n); zb=zeros(n); qb=randn(n)
    prim=[_vr_bytes(()->cumulative_height!(z,s,w,0.7)),_vr_bytes(()->cumulative_height_jvp!(dz,s,w,dw,0.7)),
          _vr_bytes(()->cumulative_height_vjp!(wb,s,w,qb,0.7)),_vr_bytes(()->cumulative_trapezoid!(q,w,z,0.7,1.0)),
          _vr_bytes(()->cumulative_trapezoid_jvp!(q,w,z,dw,dz,0.7,0.1)),_vr_bytes(()->cumulative_trapezoid_vjp!(wb,zb,w,z,qb,0.7))]
    @test all(==(0),prim)
    entry=Dict{String,Int}()
    for kind in (:log10tau500,:log10m,:z_m), (nx,ny) in ((4,4),(16,16))
        axis=_vr_axis(kind;nz=64,with_zero=true)
        for anchor in _vr_anchors(kind,axis,nx,ny)
            ws,_,chi,rho=_vr_setup(kind;nx,ny,axis)
            o=zeros(size(chi)); d1,d2,d3,c1,c2=(zeros(size(chi)) for _ in 1:5); dc=0.1chi; dr=0.1rho
            name="$kind $(nameof(typeof(anchor))) $(nx)x$(ny)"
            entry[name*" forward"]=_vr_bytes(()->_vr_fwd(ws,kind,axis,chi,rho,anchor))
            entry[name*" jvp"]=_vr_bytes(()->_vr_jvp(d1,d2,d3,ws,kind,axis,chi,rho,dc,dr,anchor))
            entry[name*" jvp (dz only, dρ = 0)"]=_vr_bytes(()->_vr_jvp(d1,nothing,nothing,ws,kind,axis,chi,rho,dc,nothing,anchor))
            entry[name*" vjp"]=_vr_bytes(()->_vr_vjp(c1,c2,ws,kind,axis,chi,rho,d1,d2,d3,anchor))
            entry[name*" logtau500!"]=_vr_bytes(()->FFNOInversion.logtau500!(o,ws))
        end
    end
    if Threads.nthreads()==1
        @test all(==(0),values(entry))
    else
        @info "vertical reconstruction bytes per call after warm-up (the fixed @threads task overhead)" threads=Threads.nthreads() worst=maximum(values(entry)) best=minimum(values(entry))
        # the overhead does not grow with the tile: the same bytes for 16 and 256 columns
        @test all(entry[k]<=entry[replace(k,"16x16"=>"4x4")]+1024 for k in keys(entry) if occursin("16x16",k))
    end
end
