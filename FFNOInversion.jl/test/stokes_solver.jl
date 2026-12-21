using Test, FFNOInversion, LinearAlgebra, Random

# The polarized formal solvers (Stokes phase 4): DELO-linear is the scalar solver bit for bit without polarization and
# agrees with Muspel's DELO-linear (`stokes` branch, ported here with dense matrices); DELO-Bezier converges at fourth
# order to the same solution. Both keep an LTE medium of constant source function unpolarized, turn Q/U with the frame
# (DELO-Bezier up to its element-wise limiter), give the weak-field V, and run on duals. Then the synthesis of columns,
# views, cameras and spherical rays with a Zeeman line.
const _F=FFNOInversion

"""A gray test continuum: χ = κρ and S = T."""
struct _GrayStokesOpacity <: _F.AbstractLineOpacityModel
    kappa::Float64
end
function _F.add_opacity_emissivity!(χ,η,m::_GrayStokesOpacity,wavelength,a,x,y,populations=nothing)
    for k in axes(χ,1), l in axes(χ,2)
        c=m.kappa*a.rho[k,x,y]; χ[k,l]+=c; η[k,l]+=c*a.temperature[k,x,y]
    end
end
"""A Zeeman test line: Gaussian absorption profile (Faraday part u e^{-u²}), opacity `strength` ρ, Doppler width
`width_m` and source function 1.2 T, centred at `center_m`."""
struct _GaussStokesLine <: _F.AbstractLineOpacityModel
    center_m::Float64; width_m::Float64; strength::Float64
end
_gauss_profile(a,u)=(exp(-u^2),u*exp(-u^2))
function _F.add_opacity_emissivity!(χ,η,m::_GaussStokesLine,wavelength,a,x,y,populations=nothing)
    for k in axes(χ,1), l in axes(χ,2)
        c=m.strength*a.rho[k,x,y]*exp(-((wavelength[l]-m.center_m)/m.width_m)^2); χ[k,l]+=c; η[k,l]+=c*1.2a.temperature[k,x,y]
    end
end
const _GAUSS_PATTERN=ZeemanPattern(1.0,2.5,0.0,0.0)            # Fe I 6302.5-like normal triplet, g_eff = 2.5
"""Δλ_B / Δλ_D per tesla of the test line."""
_gauss_larmor(m)=LARMOR_COEFFICIENT*m.center_m^2/m.width_m
function _F.add_polarized_opacity!(P,zl::ZeemanLine{_GaussStokesLine},wavelength,a,x,y,populations,field;work=nothing)
    m=zl.model
    for k in axes(P,2)
        absorb=m.strength*a.rho[k,x,y]; g=field[k]
        for l in eachindex(wavelength)
            _F._add_polarized_terms!(P,k,l,absorb,absorb*1.2a.temperature[k,x,y],
                zeeman_profiles(_gauss_profile,zl.pattern,0.0,(wavelength[l]-m.center_m)/m.width_m,_gauss_larmor(m)*g.B,g))
        end
    end
    nothing
end

"""Muspel's `piecewisestokes_1D_linear!` (upstream `stokes` branch) with dense matrices, one wavelength, no sub-steps."""
function _muspel_delo(χ,η,P,z,l)
    nz=length(z); α=χ[:,l].+P[1,:,l]
    S=[[(η[k,l]+P[8,k,l])/α[k],P[9,k,l]/α[k],P[10,k,l]/α[k],P[11,k,l]/α[k]] for k in 1:nz]
    K=map(1:nz) do k
        kQ,kU,kV,rQ,rU,rV=P[2:7,k,l]./α[k]
        [0 kQ kU kV; kQ 0 rV -rU; kU -rV 0 rQ; kV rU -rQ 0]
    end
    I=inv(I4()+K[nz])*S[nz]
    for i in nz-1:-1:1
        Δτ=abs(z[i]-z[i+1])*(α[i]+α[i+1])/2
        w1=exp(-Δτ); u0=(1-w1)/Δτ; w2=u0-w1; w3=1-u0
        I=inv(I4()+w3*K[i])*((w1*I4()-w2*K[i+1])*I+w2*S[i+1]+w3*S[i])
    end
    I
end
I4()=Matrix{Float64}(I,4,4)

"""A column with a polarized line: χ, η (continuum) and P from `field` (one RayField per level) at Doppler units `v`."""
function _line_column(rng,nz,v,field;pattern=_GAUSS_PATTERN,shift=0.0)
    χc=1e-7 .* exp.(range(0,9;length=nz)); Sc=6000 .- 1500 .* range(0,1;length=nz).^2 .+ 50rand(rng,nz)
    χ=repeat(χc,1,length(v)); η=χ.*Sc
    P=polarized_opacity(Float64,nz,length(v)); strength=30 .* χc .* exp.(-range(0,3;length=nz))
    for k in 1:nz, l in eachindex(v)
        _F._add_polarized_terms!(P,k,l,strength[k],strength[k]*0.8Sc[k],
            zeeman_profiles(_gauss_profile,pattern,0.0,v[l],shift*field[k].B,field[k]))
    end
    χ,η,P
end

@testset "Stokes solver" begin
    rng=MersenneTwister(4)

    @testset "names" begin
        @test stokes_solver("DELO-linear") isa DELOLinearSolver
        @test stokes_solver(" delo-bezier") isa DELOBezierSolver
        @test_throws ArgumentError stokes_solver("bezier")
    end

    @testset "no polarization: the scalar solver bit for bit" begin
        nz,nλ=60,7; z=collect(range(2e6,0.0;length=nz))
        χ=1e-8 .* exp.(range(0,8;length=nz)) .* (1 .+ 0.1rand(rng,nz,nλ)); η=χ .* (4000 .+ 2000rand(rng,nz,nλ))
        # a transition-region-like jump: sub-steps
        χ[10,:].*=1e4; η[10,:].*=1e2; η[11:12,:].*=40
        @test _F._substeps(χ[11,1],χ[10,1],η[11,1],η[10,1])>1
        P=polarized_opacity(Float64,nz,nλ)
        for incident in (nothing,0.0,1234.5)
            out=formal_solve_stokes!(zeros(nλ,4),DELOLinearSolver(),χ,η,P,z;incident)
            @test out[:,1]==formal_solve!(zeros(nλ),ScalarFormalSolver(),χ,η,z;incident)
            @test all(iszero,out[:,2:4])
        end
    end

    @testset "the 4 x 4 solve" begin
        for _ in 1:20
            # a physical propagation matrix: |η_{Q,U,V}| <= η_I, any ρ
            d=randn(rng,3); d.*=rand(rng)/norm(d); r=2randn(rng,3); a=rand(rng)
            K=(d...,r...); x=_F._propagation_solve(a,K,(randn(rng,4)...,))
            M=I4()+a*[0 d[1] d[2] d[3]; d[1] 0 r[3] -r[2]; d[2] -r[3] 0 r[1]; d[3] r[2] -r[1] 0]
            rhs=M*collect(x); @test M\rhs≈collect(x) rtol=1e-12
            @test collect(_F._propagation_solve(a,K,(rhs...,)))≈M\rhs rtol=1e-12
        end
    end

    @testset "Muspel's DELO-linear" begin
        nz=40; z=collect(range(1.5e6,0.0;length=nz)); v=collect(range(-4,4;length=17))
        field=[ray_field(0.08,-0.05,0.1+0.002k) for k in 1:nz]
        χ,η,P=_line_column(rng,nz,v,field;shift=8.0)
        # no sub-steps here: Muspel has none
        @test all(_F._substeps(χ[k+1,l]+P[1,k+1,l],χ[k,l]+P[1,k,l],η[k+1,l]+P[8,k+1,l],η[k,l]+P[8,k,l])==1 for k in 1:nz-1, l in eachindex(v))
        out=formal_solve_stokes!(zeros(length(v),4),DELOLinearSolver(),χ,η,P,z)
        ref=reduce(hcat,[_muspel_delo(χ,η,P,z,l) for l in eachindex(v)])'
        @test out≈ref rtol=1e-12
        @test all(maximum(abs,out[:,s])>1e-3*maximum(out[:,1]) for s in 2:4)     # all of Q, U, V are there
    end

    @testset "LTE with a constant source function: unpolarized ($(typeof(solver)))" for solver in (DELOLinearSolver(),DELOBezierSolver())
        nz=50; z=collect(range(1e6,0.0;length=nz)); v=collect(range(-3,3;length=13)); B=5000.0
        field=[ray_field(0.1sin(k),0.07,0.2cos(k)) for k in 1:nz]
        χ,η,P=_line_column(rng,nz,v,field;shift=0.8)
        η.=B.*χ; P[8,:,:].=B.*P[1,:,:]; P[9:11,:,:].=B.*P[2:4,:,:]           # ε = K (B, 0, 0, 0)
        out=formal_solve_stokes!(zeros(length(v),4),solver,χ,η,P,z)
        @test all(abs.(out[:,1].-B).<1e-10B) && maximum(abs,out[:,2:4])<1e-10B
    end

    # DELO-Bezier limits the derivative of every term on its own, which a turn of the frame mixes: exact up to that
    @testset "a turn of the frame turns the emergent Q/U by twice its angle ($(typeof(solver)))" for (solver,tol) in
            ((DELOLinearSolver(),1e-10),(DELOBezierSolver(),1e-3))
        nz=40; z=collect(range(1.5e6,0.0;length=nz)); v=collect(range(-4,4;length=17))
        b=[(0.08+0.001k,-0.05,0.1) for k in 1:nz]
        function out(f)
            χ,η,P=_line_column(MersenneTwister(1),nz,v,[project_field(f,bk...) for bk in b];shift=0.6)
            formal_solve_stokes!(zeros(length(v),4),solver,χ,η,P,z)
        end
        f=stokes_frame(ViewGeometry()); o=out(f); scale=maximum(abs,o[:,2:3])
        for α in (0.4,-1.2)
            c,s=cos(α),sin(α); g=StokesFrame(c.*f.e1.+s.*f.e2,-s.*f.e1.+c.*f.e2,f.n); og=out(g)
            @test og[:,1]≈o[:,1] rtol=tol
            @test og[:,4]≈o[:,4] rtol=tol
            @test maximum(abs,og[:,2].-(o[:,2].*cos(2α).+o[:,3].*sin(2α)))<=tol*scale
            @test maximum(abs,og[:,3].-(-o[:,2].*sin(2α).+o[:,3].*cos(2α)))<=tol*scale
        end
    end

    @testset "weak field: V = -g_eff Δλ_B cos γ ∂I/∂λ ($(typeof(solver)))" for solver in (DELOLinearSolver(),DELOBezierSolver())
        nz=60; z=collect(range(1.5e6,0.0;length=nz)); v=collect(range(-3,3;length=25)); δ=1e-4
        B=0.005; shift=1.0; γ=0.6; field=[ray_field(B*sin(γ),0.0,B*cos(γ)) for _ in 1:nz]
        function solve(f,vv)
            χ,η,P=_line_column(MersenneTwister(2),nz,vv,f;shift)
            formal_solve_stokes!(zeros(length(vv),4),solver,χ,η,P,z)
        end
        out=solve(field,v); zero_field=[ray_field(0.0,0.0,0.0) for _ in 1:nz]
        dIdv=(solve(zero_field,v.+δ)[:,1].-solve(zero_field,v.-δ)[:,1])./2δ
        wfa=-effective_lande(_GAUSS_PATTERN)*shift*B*cos(γ).*dIdv
        @test norm(out[:,4].-wfa)<1e-3norm(wfa)
    end

    @testset "duals: value unchanged, the JVP against differences ($(typeof(solver)))" for solver in (DELOLinearSolver(),DELOBezierSolver())
        nz=30; z=collect(range(1e6,0.0;length=nz)); v=collect(range(-3,3;length=9))
        field=[ray_field(0.06,0.03,0.09) for _ in 1:nz]
        χ,η,P=_line_column(rng,nz,v,field;shift=0.7); χ[8,:].*=3e3      # with sub-steps
        χd=χ.*randn(rng,size(χ)).*0.1; ηd=η.*randn(rng,size(η)).*0.1; Pd=P.*randn(rng,size(P)).*0.1; zd=1e3 .*randn(rng,nz)
        D=_F.Differential{1}
        for incident in (nothing,0.0)
            dual=formal_solve_stokes!(Matrix{D}(undef,length(v),4),solver,D.(χ,tuple.(χd)),D.(η,tuple.(ηd)),
                D.(P,tuple.(Pd)),D.(z,tuple.(zd));incident)
            @test [d.value for d in dual]==formal_solve_stokes!(zeros(length(v),4),solver,χ,η,P,z;incident)
            ε=1e-6; s(t)=formal_solve_stokes!(zeros(length(v),4),solver,χ.+t.*χd,η.+t.*ηd,P.+t.*Pd,z.+t.*zd;incident)
            jvp=[d.partials[1] for d in dual]
            @test maximum(abs,(s(ε).-s(-ε))./2ε.-jvp)<=1e-6maximum(abs,jvp)
        end
    end

    @testset "native axis: weighted as the scalar column" begin
        nz,nλ=40,5; lt=collect(range(-6.0,1.0;length=nz))
        grid=Grid3D(VerticalAxis(:log10tau500,lt),[0.0],[0.0])
        a=Atmosphere3D(grid,fill(5000.0,nz,1,1),zeros(nz,1,1),zeros(nz,1,1),zeros(nz,1,1),zeros(nz,1,1);
            logtau500=reshape(lt,nz,1,1),chi500=reshape(1e-7 .* exp.(range(0,10;length=nz)),nz,1,1))
        @test _F._axis_integration(a)
        χ=1e-7 .* exp.(range(0,10;length=nz)) .* (1 .+ 0.3rand(rng,nz,nλ)); η=χ.*(5000 .+ 300rand(rng,nz,nλ))
        work=_F.ColumnWorkspace(Float64,nz,nλ)
        scalar=_F.formal_column!(zeros(nλ),ScalarFormalSolver(),copy(χ),copy(η),a,1,1,work)
        out=_F.formal_column_stokes!(zeros(nλ,4),DELOLinearSolver(),copy(χ),copy(η),polarized_opacity(Float64,nz,nλ),a,1,1,work)
        @test out[:,1]==scalar && all(iszero,out[:,2:4])
        bez=_F.formal_column_stokes!(zeros(nλ,4),DELOBezierSolver(),copy(χ),copy(η),polarized_opacity(Float64,nz,nλ),a,1,1,work)
        @test bez[:,1]≈scalar rtol=1e-2
        @test all(iszero,bez[:,2:4])
    end

    @testset "DELO-Bezier: fourth order, to DELO-linear's limit" begin
        # a smooth polarized column on z: χ_I exponential in depth, S quadratic, the terms varying smoothly
        function column(nz)
            z=collect(range(2e6,-1e5;length=nz)); nλ=2; χ=zeros(nz,nλ); η=zeros(nz,nλ); P=polarized_opacity(Float64,nz,nλ)
            for l in 1:nλ, k in 1:nz
                t=(2e6-z[k])/2.1e6; c=1e-9exp(25t)*(1+0.3l); S=1+3t+2t^2
                χ[k,l]=0.4c; η[k,l]=0.4c*S; P[1,k,l]=0.6c; P[8,k,l]=0.6c*S
                P[2:7,k,l].=0.6c.*(0.2sin(3t+l),0.1cos(2t),0.3(1-t),0.15t,-0.1,0.4cos(t+l))
                P[9:11,k,l].=0.6c*S.*(0.05t,-0.02,0.1(1-t))
            end
            χ,η,P,z
        end
        solve(solver,n)=formal_solve_stokes!(zeros(2,4),solver,column(n)...)
        ref=solve(DELOBezierSolver(),12801)
        @test maximum(abs,ref.-solve(DELOLinearSolver(),12801))<1e-6maximum(abs,ref)
        e=[maximum(abs,solve(DELOBezierSolver(),n).-ref) for n in (51,101,201)]
        @test e[1]/e[2]>12 && e[2]/e[3]>12
        el=[maximum(abs,solve(DELOLinearSolver(),n).-ref) for n in (101,201)]
        @test e[2]<0.1el[1]
        # no polarization: Q, U, V exactly zero, I the unpolarized Bezier solution
        χ,η,P,z=column(201); P[2:7,:,:].=0; P[9:11,:,:].=0
        out=formal_solve_stokes!(zeros(2,4),DELOBezierSolver(),χ,η,P,z)
        @test all(iszero,out[:,2:4])
        @test out[:,1]≈formal_solve!(zeros(2),ScalarFormalSolver(),χ.+P[1,:,:],η.+P[8,:,:],z) rtol=1e-3
        @test (formal_solve_stokes!(zeros(2,4),DELOBezierSolver(),χ,η,P,z); @allocated formal_solve_stokes!(zeros(2,4),DELOBezierSolver(),χ,η,P,z))<=
            @allocated zeros(2,4)
    end
end

_column_stokes_bytes(args...)=(_F._stokes_column!(args...); @allocated _F._stokes_column!(args...))
_ray_stokes_bytes(out,rw,model,m,λ,inc)=(_F.ray_forward!(out,rw,model,m,λ,inc); @allocated _F.ray_forward!(out,rw,model,m,λ,inc))

@testset "Stokes synthesis" begin
    nz,nx,ny=40,3,2; zz=collect(range(1.5e6,0.0;length=nz))
    line=_GaussStokesLine(630.25e-9,2.5e-12,3e5); κ=1.0
    λ=collect(range(line.center_m-1e-11,line.center_m+1e-11;length=21))
    T=[6500-1500(1-k/nz)+30x-20y for k in 1:nz, x in 1:nx, y in 1:ny]; rho=[1e-4exp(-zz[k]/1.5e5) for k in 1:nz, _ in 1:nx, _ in 1:ny]
    atmosphere(view=ViewGeometry();B=nothing)=Atmosphere3D(Grid3D(VerticalAxis(:z_m,zz),collect(1.0:nx),collect(1.0:ny),view),
        T,zeros(nz,nx,ny),zeros(nz,nx,ny),zeros(nz,nx,ny),zeros(nz,nx,ny);magnetic_field=B,rho,z=repeat(zz,1,nx,ny))
    field(f)=MagneticField3D(([f(k,x,y)[i] for k in 1:nz, x in 1:nx, y in 1:ny] for i in 1:3)...)
    contributors=[OpacityContributor(_GrayStokesOpacity(κ)),OpacityContributor(ZeemanLine(line,_GAUSS_PATTERN))]
    stokes=MixedIntensitySynthesizer(contributors,DELOLinearSolver()); scalar=MixedIntensitySynthesizer(contributors)
    cube(s=(:I,:Q,:U,:V))=SpectralCube(zeros(length(λ),length(s),nx,ny),λ,StokesSet(s))
    synth(model,a,s=(:I,:Q,:U,:V))=synthesize!(cube(s),model,NonPRD(),a).data

    @testset "no magnetic field: Stokes I bit for bit, nothing polarized" begin
        a=atmosphere(); I0=synth(scalar,a,(:I,))
        S=synth(stokes,a); @test S[:,1:1,:,:]==I0 && all(iszero,S[:,2:4,:,:])
        @test synth(stokes,a,(:I,))==I0 && synth(stokes,a,(:I,:V))[:,1:1,:,:]==I0
        @test_throws ArgumentError synth(scalar,a)
    end

    @testset "zero field, a field along the line of sight" begin
        I0=synth(scalar,atmosphere(),(:I,))
        S=synth(stokes,atmosphere(B=field((k,x,y)->(0.0,0.0,0.0))))
        @test S[:,1:1,:,:]≈I0 rtol=1e-12
        @test maximum(abs,S[:,2:4,:,:])<=1e-12maximum(I0)
        Sp=synth(stokes,atmosphere(B=field((k,x,y)->(0.0,0.0,0.05+1e-3k)))); Sm=synth(stokes,atmosphere(B=field((k,x,y)->(0.0,0.0,-0.05-1e-3k))))
        @test Sp[:,1,:,:]≈Sm[:,1,:,:] && Sp[:,4,:,:]≈-Sm[:,4,:,:] && maximum(abs,Sp[:,4,:,:])>1e-2maximum(Sp[:,1,:,:])
        @test all(iszero,Sp[:,2:3,:,:])
    end

    @testset "cameras: roll as a synthesis in the detector frame, a flip negates U" begin
        # the roll: the field in the rolled (right-handed) detector axes. A flip mirrors the detector: it measures U the
        # other way. (A synthesis in the mirrored, left-handed frame is not the same thing: with magneto-optical terms
        # the transfer is not symmetric under U -> -U alone.)
        b(k,x,y)=(0.04+1e-3x,-0.03,0.05+5e-4k)
        S=synth(stokes,atmosphere(B=field(b))); f=stokes_frame(ViewGeometry())
        for ρ in (25.0,-70.0)
            k,s=cosd(ρ),sind(ρ); d1=k.*f.e1.-s.*f.e2; d2=s.*f.e1.+k.*f.e2
            detector(kk,x,y)=(bb=b(kk,x,y); (_F._dot(bb,d1),_F._dot(bb,d2),_F._dot(bb,f.n)))
            Sd=synth(stokes,atmosphere(B=field(detector)))
            @test camera_stokes!(copy(S),StokesSet((:I,:Q,:U,:V)),CameraGeometry(pixel_m=1.0,roll_deg=ρ))≈Sd rtol=1e-10
            Sd[:,3,:,:].*=-1
            for flip in (:x,:y)
                @test camera_stokes!(copy(S),StokesSet((:I,:Q,:U,:V)),CameraGeometry(pixel_m=1.0,roll_deg=ρ,flip=flip))≈Sd rtol=1e-10
            end
        end
    end

    @testset "inclined views; nothing allocated per column" begin
        v=ViewGeometry(0.7,30.0,:inclined); a=atmosphere(v;B=field((k,x,y)->(0.04,0.02*y,-0.06)))
        S=synth(stokes,a); @test all(isfinite,S) && all(maximum(abs,S[:,s,:,:])>1e-4maximum(S[:,1,:,:]) for s in 2:4)
        work=_F._stokes_buffers!(_F.SynthesisCache(Float64,nz,length(λ)),nz,length(λ)); nλ=length(λ)
        @test _column_stokes_bytes(@view(work.stokes[1:nλ,:]),stokes.solver,Tuple(stokes.contributors),
            @view(work.extinction[:,1:nλ]),@view(work.emissivity[:,1:nλ]),
            @view(work.polarized[:,:,1:nλ]),work.field,λ,a,2,1,nothing,work.column)==0
    end

    @testset "spherical rays" begin
        z=collect(range(-1e6,4e6;length=26)); box=_F.SphericalBox(0.0,0.0;dx_m=5e5,dy_m=5e5,nx=8,ny=8)
        g(f)=[f(z[k]) for k in eachindex(z), _ in 1:8, _ in 1:8]
        mesh(magnetic)=_F.SphericalMeshAtmosphere(z,g(zz->6500.0-2e-4zz),zeros(26,8,8),zeros(26,8,8),zeros(26,8,8),
            zeros(26,8,8),g(zz->1e5exp(-zz/1.5e5)),g(zz->1e-4exp(-zz/1.5e5)),fill(1e17,26,8,8);magnetic)
        o=_F.SolarObserver(lon_deg=0.0,lat_deg=0.0); r=_F.SolarRay(o,5e-6,-3e-6)
        rw=_F.RayColumnWorkspace(); out=zeros(length(λ),4)
        m0=mesh(nothing)
        I0=_F.synthesize_ray!(zeros(length(λ)),scalar,m0,box,r,λ;max_step_m=box.dx_m,workspace=rw)
        S=_F.synthesize_ray!(out,stokes,m0,box,r,λ;max_step_m=box.dx_m,workspace=rw)
        @test S[:,1]==I0 && all(iszero,S[:,2:4])
        # a uniform field along the ray's e1 at its middle: Q; U only from the frame's turn along the ray, V none
        w=rw.geometry; i=length(w)÷2; uniform(e)=mesh(Tuple(fill(e[j],26,8,8) for j in 1:3))
        m=uniform(0.08 .* w.e1[i])
        S=_F.synthesize_ray!(zeros(length(λ),4),stokes,m,box,r,λ;max_step_m=box.dx_m,workspace=rw)
        @test maximum(abs,S[:,2])>1e-3maximum(S[:,1]) && maximum(abs,S[:,3])<1e-3maximum(abs,S[:,2])
        @test maximum(abs,S[:,4])<1e-3maximum(abs,S[:,2])
        # along the ray (toward the observer): V, odd in the field
        V(e)=_F.synthesize_ray!(zeros(length(λ),4),stokes,uniform(e),box,r,λ;max_step_m=box.dx_m,workspace=rw)[:,4]
        @test maximum(abs,V(0.05 .* w.n[i]))>1e-3maximum(S[:,1]) && V(0.05 .* w.n[i])≈-V(-0.05 .* w.n[i])
        _F.synthesize_ray!(out,stokes,m,box,r,λ;max_step_m=box.dx_m,workspace=rw)
        @test _ray_stokes_bytes(out,rw,stokes,m,λ,_F._ray_incident(:deep))==0
        # the planar reference ray: the same, sampled along a straight line
        P=_F.synthesize_planar_ray!(zeros(length(λ),4),stokes,m,box,_F.planar_ray(box,r),λ;max_step_m=box.dx_m,workspace=rw)
        @test P≈S rtol=1e-2
    end

    @testset "DELO-Bezier: columns, views and rays" begin
        bezier=MixedIntensitySynthesizer(contributors,DELOBezierSolver())
        I0=synth(scalar,atmosphere(),(:I,)); S=synth(bezier,atmosphere())
        @test S[:,1:1,:,:]≈I0 rtol=1e-3
        @test all(iszero,S[:,2:4,:,:])
        Sp=synth(bezier,atmosphere(B=field((k,x,y)->(0.0,0.0,0.05+1e-3k)))); Sm=synth(bezier,atmosphere(B=field((k,x,y)->(0.0,0.0,-0.05-1e-3k))))
        @test Sp[:,1,:,:]≈Sm[:,1,:,:] && Sp[:,4,:,:]≈-Sm[:,4,:,:] && maximum(abs,Sp[:,4,:,:])>1e-2maximum(Sp[:,1,:,:])
        @test all(iszero,Sp[:,2:3,:,:])
        # with a field, DELO-Bezier and DELO-linear on this 40-point column: the same profiles to their accuracy
        Bf=field((k,x,y)->(0.04+1e-3x,-0.03,0.05+5e-4k)); Sb=synth(bezier,atmosphere(B=Bf)); Sl=synth(stokes,atmosphere(B=Bf))
        @test maximum(abs,Sb.-Sl)<1e-2maximum(Sl[:,1,:,:])
        v=ViewGeometry(0.7,30.0,:inclined); a=atmosphere(v;B=field((k,x,y)->(0.04,0.02*y,-0.06)))
        @test all(isfinite,synth(bezier,a))
        work=_F._stokes_buffers!(_F.SynthesisCache(Float64,nz,length(λ)),nz,length(λ)); nλ=length(λ)
        @test _column_stokes_bytes(@view(work.stokes[1:nλ,:]),bezier.solver,Tuple(bezier.contributors),
            @view(work.extinction[:,1:nλ]),@view(work.emissivity[:,1:nλ]),
            @view(work.polarized[:,:,1:nλ]),work.field,λ,a,2,1,nothing,work.column)==0
        z=collect(range(-1e6,4e6;length=26)); box=_F.SphericalBox(0.0,0.0;dx_m=5e5,dy_m=5e5,nx=8,ny=8)
        g(f)=[f(z[k]) for k in eachindex(z), _ in 1:8, _ in 1:8]
        m=_F.SphericalMeshAtmosphere(z,g(zz->6500.0-2e-4zz),zeros(26,8,8),zeros(26,8,8),zeros(26,8,8),
            zeros(26,8,8),g(zz->1e5exp(-zz/1.5e5)),g(zz->1e-4exp(-zz/1.5e5)),fill(1e17,26,8,8);magnetic=Tuple(fill(c,26,8,8) for c in (0.03,-0.02,0.06)))
        r=_F.SolarRay(_F.SolarObserver(lon_deg=0.0,lat_deg=0.0),5e-6,-3e-6); rw=_F.RayColumnWorkspace(); out=zeros(length(λ),4)
        Sb=_F.synthesize_ray!(out,bezier,m,box,r,λ;max_step_m=box.dx_m,workspace=rw)
        Sl=_F.synthesize_ray!(zeros(length(λ),4),stokes,m,box,r,λ;max_step_m=box.dx_m,workspace=rw)
        @test maximum(abs,Sb.-Sl)<1e-2maximum(Sl[:,1])
        _F.synthesize_ray!(out,bezier,m,box,r,λ;max_step_m=box.dx_m,workspace=rw)
        @test _ray_stokes_bytes(out,rw,bezier,m,λ,_F._ray_incident(:deep))==0
    end
end
