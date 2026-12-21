using Test, FFNOInversion, LinearAlgebra

# The field on a ray against its Q/U frame (Stokes phase 3): the frames are right-handed and orthonormal, a turn of the
# frame by α turns the profiles' (Q, U) by 2α and leaves I and V, a camera's roll and flip turn the detector image's
# Q/U as a frame turned the other way would, and the spherical rays carry the observer's helioprojective axes.
_column_bytes(f,a)=(ray_field!(f,a,1,1); @allocated ray_field!(f,a,1,1))
_sample_bytes(o,b,w)=(sample_ray_field!(o,b,b,b,w); @allocated sample_ray_field!(o,b,b,b,w))

@testset "Field geometry" begin
    F=FFNOInversion
    v3(t)=collect(t)
    righthanded(f)=isapprox(v3(F._cross(f.e1,f.e2)),v3(f.n);atol=1e-14) &&
        all(isapprox(F._dot(a,b),a===b ? 1.0 : 0.0;atol=1e-14) for a in (f.e1,f.e2,f.n), b in (f.e1,f.e2,f.n))
    # a smooth (H, F) pair standing in for the Voigt table, enough for the frame algebra
    profile(a,u)=(exp(-u^2),u*exp(-u^2))
    pattern=ZeemanPattern(1.0,1.5,2.0,1.1)
    prof(field)=zeeman_profiles(profile,pattern,0.03,0.4,0.7,field)

    @testset "ray field" begin
        @test ray_field(0.0,0.0,0.0)==RayField(0.0,1.0,0.0,0.0,0.0)
        r=ray_field(0.0,0.0,-2.0); @test (r.B,r.cosγ,r.sin2γ,r.q,r.u)==(2.0,-1.0,0.0,0.0,0.0)
        r=ray_field(3.0,0.0,0.0); @test (r.B,r.cosγ,r.sin2γ,r.q,r.u)==(3.0,0.0,1.0,1.0,0.0)
        r=ray_field(0.0,3.0,0.0); @test (r.q,r.u)==(-1.0,0.0)
        b=(0.3,-0.5,0.7); r=ray_field(b...); γ=acos(b[3]/norm(b)); χ=atan(b[2],b[1])
        @test all(isapprox.((r.cosγ,r.sin2γ,r.q,r.u),(cos(γ),sin(γ)^2,sin(γ)^2*cos(2χ),sin(γ)^2*sin(2χ))))
        @test ray_field(Float32(1),Float32(2),Float32(3)) isa RayField{Float32}
    end

    @testset "view frames" begin
        f=stokes_frame(ViewGeometry())
        @test (f.e1,f.e2,f.n)==((1.0,0.0,0.0),(0.0,1.0,0.0),(0.0,0.0,1.0))
        for μ in (1.0,0.8,0.31), φ in (0.0,37.0,-120.0,180.0)
            v=ViewGeometry(μ,φ,:inclined); f=stokes_frame(v)
            @test righthanded(f) && f.n==view_direction(v) && f.e2[3]==0
            # the sky axes of the camera map: e1 and e2 restricted to the horizontal are its rows
            m=F._camera_matrix(v,CameraGeometry(pixel_m=1.0))
            @test m ≈ [f.e1[1] f.e1[2]; f.e2[1] f.e2[2]]
            # planar rays along n share the view's frame (μ < 1; at μ = 1 the view's azimuth turns its frame)
            μ<1 && (p=F.PlanarRay(0.0,0.0,f.n); @test all(isapprox.(v3.((p.e1,p.e2)),v3.((f.e1,f.e2));atol=1e-14)))
        end
        # field along the ray: no transverse terms; across, along e1: pure +Q; at 45° to e1 toward e2: pure +U
        f=stokes_frame(ViewGeometry(0.6,30.0,:inclined)); B=0.12
        r=project_field(f,(B.*f.n)...); @test r.B≈B && r.cosγ≈1 && abs(r.sin2γ)<1e-15
        r=project_field(f,(B.*f.e1)...); @test r.q≈1 && abs(r.u)<1e-15 && abs(r.cosγ)<1e-15
        r=project_field(f,(B/sqrt(2) .*(f.e1.+f.e2))...); @test abs(r.q)<1e-15 && r.u≈1
    end

    @testset "a turn of the frame turns Q/U by twice its angle" begin
        f=stokes_frame(ViewGeometry(0.7,-25.0,:inclined)); b=(0.031,-0.054,0.022)
        p0=prof(project_field(f,b...))
        @test abs(p0[2])>1e-3 && abs(p0[3])>1e-3 && abs(p0[4])>1e-3
        for α in (0.3,pi/4,-1.1,pi/2)
            c,s=cos(α),sin(α)
            g=StokesFrame(c.*f.e1.+s.*f.e2,-s.*f.e1.+c.*f.e2,f.n); p=prof(project_field(g,b...))
            turn(q,u)=(q*cos(2α)+u*sin(2α),-q*sin(2α)+u*cos(2α))
            @test p[1]≈p0[1] && p[4]≈p0[4] && p[7]≈p0[7]
            @test all(isapprox.(p[2:3],turn(p0[2],p0[3]);atol=1e-14)) && all(isapprox.(p[5:6],turn(p0[5],p0[6]);atol=1e-14))
        end
        # reversing the field reverses V, keeps I and the linear terms
        pm=prof(project_field(f,(-1 .*b)...))
        @test pm[1]≈p0[1] && pm[2]≈p0[2] && pm[3]≈p0[3] && pm[4]≈-p0[4] && pm[7]≈-p0[7]
    end

    @testset "camera roll and flip" begin
        f=stokes_frame(ViewGeometry(0.8,40.0,:inclined)); b=(0.04,0.017,-0.03)
        p0=prof(project_field(f,b...)); stokes=StokesSet((:I,:Q,:U,:V))
        img(p)=reshape([p[1],p[2],p[3],p[4]],1,4,1,1)
        for ρ in (0.0,23.0,-70.0,90.0), flip in (:none,:x,:y)
            c=CameraGeometry(pixel_m=1.0,roll_deg=ρ,flip=flip)
            # the detector axes in 3-D: the rows of flip * roll * (sky axes)
            k,s=cosd(ρ),sind(ρ); d1=k.*f.e1.-s.*f.e2; d2=s.*f.e1.+k.*f.e2
            flip===:x && (d1=-1 .*d1); flip===:y && (d2=-1 .*d2)
            pd=prof(project_field(StokesFrame(d1,d2,f.n),b...))
            out=camera_stokes!(img(p0),stokes,c)
            @test vec(out)≈[pd[1],pd[2],pd[3],pd[4]]
            # adjoint: <A x, y> = <x, Aᵀ y>
            x=randn(2,4,3,2); y=randn(2,4,3,2)
            @test dot(camera_stokes!(copy(x),stokes,c),y)≈dot(x,camera_stokes_adjoint!(copy(y),stokes,c))
        end
        # only one of Q and U: allowed while they do not mix
        @test camera_stokes!(ones(1,2,1,1),StokesSet((:I,:V)),CameraGeometry(pixel_m=1.0,roll_deg=30.0))==ones(1,2,1,1)
        @test camera_stokes!(ones(1,2,1,1),StokesSet((:I,:Q)),CameraGeometry(pixel_m=1.0,flip=:x))==ones(1,2,1,1)
        @test_throws ArgumentError camera_stokes!(ones(1,2,1,1),StokesSet((:I,:Q)),CameraGeometry(pixel_m=1.0,roll_deg=30.0))
    end

    @testset "columns of a view" begin
        nz=5; Bx=fill(0.02,nz,2,2); By=fill(-0.01,nz,2,2); Bz=collect(reshape(range(-0.05,0.05;length=4nz),nz,2,2))
        v=ViewGeometry(0.75,60.0,:inclined); f=stokes_frame(v)
        a=(grid=(view=v,),magnetic_field=MagneticField3D(Bx,By,Bz),temperature=zeros(nz,2,2))
        field=Vector{RayField{Float64}}(undef,nz); ray_field!(field,a,2,1)
        @test field==[project_field(f,Bx[k,2,1],By[k,2,1],Bz[k,2,1]) for k in 1:nz]
        @test _column_bytes(field,a)==0
        ray_field!(field,(grid=(view=v,),magnetic_field=nothing,temperature=zeros(nz,2,2)),1,1)
        @test all(==(RayField(0.0,1.0,0.0,0.0,0.0)),field)
    end

    @testset "spherical rays" begin
        # disc centre: +Tx is solar west, +Ty north, n̂ toward the observer
        o=F.SolarObserver(lon_deg=10.0,lat_deg=5.0); r=F.SolarRay(o,0.0,0.0); f=stokes_frame(r)
        @test righthanded(f) && all(isapprox.(v3.((f.e1,f.e2,f.n)),v3.((o.x,o.y,o.z));atol=1e-14))
        for (tx,ty) in ((3e-3,-2e-3),(-4.4e-3,1e-3))
            @test righthanded(stokes_frame(F.SolarRay(o,tx,ty)))
        end
        # the frame in each sample's box basis stays orthonormal and is the ray's, rotated
        box=F.SphericalBox(deg2rad(15),deg2rad(-5);rotation=0.3,dx_m=2e5,dy_m=2e5,nx=8,ny=8)
        z=collect(range(-1e6,4e6;length=26))
        r=F.SolarRay(o,F.hgs_to_hpc(o,F.box_point(box,3e5,-2e5,0.0))[1:2]...)
        w=F.ray_geometry!(F.RayWorkspace(),box,r,z;max_step_m=1e5)
        @test all(righthanded(StokesFrame(w.e1[i],w.e2[i],w.n[i])) for i in 1:length(w))
        # a field uniform in HGS, stored in each column's local basis, gives the same RayField as projected in HGS
        bh=(0.011,-0.024,0.017); g=r.n
        loc(x,y)=(b=F.box_basis(box,x,y); (F._dot(bh,b[1]),F._dot(bh,b[2]),F._dot(bh,b[3])))
        cx=((1:8).-4.5).*2e5
        L=[loc(x,y) for x in cx, y in cx]
        Bx=[L[i,j][1] for _ in z, i in 1:8, j in 1:8]; By=[L[i,j][2] for _ in z, i in 1:8, j in 1:8]
        Bz=[L[i,j][3] for _ in z, i in 1:8, j in 1:8]
        out=Vector{RayField{Float64}}(undef,length(w)); sample_ray_field!(out,Bx,By,Bz,w)
        ref=project_field(stokes_frame(r),bh...)
        # the field is uniform in HGS but bilinear in the local components: equal to the sampling error
        @test maximum(abs(o_.q-ref.q)+abs(o_.u-ref.u)+abs(o_.cosγ-ref.cosγ) for o_ in out)<2e-3
        @test _sample_bytes(out,Bx,w)==0
        # the planar reference ray keeps the spherical ray's frame, in the box-centre basis
        p=F.planar_ray(box,r); c=(box.xc,box.yc,box.c)
        @test all(isapprox(p.e1[i],F._dot(r.e1,c[i]);atol=1e-14) && isapprox(p.e2[i],F._dot(r.e2,c[i]);atol=1e-14) for i in 1:3)
        wp=F.planar_ray_geometry!(F.RayWorkspace(),box,p,z;max_step_m=1e5)
        @test all(==(p.e1),wp.e1) && all(==(p.e2),wp.e2)
    end
end
