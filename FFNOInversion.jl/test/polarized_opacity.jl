using Test, FFNOInversion, Libdl, LinearAlgebra
import Muspel, WittBifrostEOS

# measured inside a function, after a warm-up call: neither globals nor compilation count
_scalar_bytes(c,e,m,w,a,work)=(FFNOInversion.add_opacity_emissivity!(c,e,m,w,a,1,1;work);
    @allocated FFNOInversion.add_opacity_emissivity!(c,e,m,w,a,1,1;work))
_polarized_bytes(P,m,w,a,p,f,work)=(add_polarized_opacity!(P,m,w,a,1,1,p,f;work);
    @allocated add_polarized_opacity!(P,m,w,a,1,1,p,f;work))

# The polarized line opacity of FFNO (Muspel) lines and Kurucz LTE lines: at B = 0 it is the scalar opacity, the field
# along the ray gives V odd in B, the azimuth turns Q into U, and in a weak field η_V = -g_eff Δλ_B cos γ ∂η_I/∂λ.
@testset "Polarized line opacity" begin
    F=FFNOInversion; ext=Base.get_extension(F,:FFNOInversionMuspelExt)
    field(nz,b...)=[ray_field(b...) for _ in 1:nz]
    rel(x,y)=norm(x-y)/norm(y)

    @testset "ray field" begin
        @test ray_field(0.0,0.0,0.0)==RayField(0.0,1.0,0.0,1.0,0.0)
        r=ray_field(0.0,0.0,-2.0); @test (r.B,r.cosγ,r.sin2γ)==(2.0,-1.0,0.0)
        r=ray_field(3.0,0.0,0.0); @test (r.B,r.cosγ,r.sin2γ,r.cos2χ,r.sin2χ)==(3.0,0.0,1.0,1.0,0.0)
        r=ray_field(0.0,3.0,0.0); @test (r.cos2χ,r.sin2χ)==(-1.0,0.0)
        b=(0.3,-0.5,0.7); r=ray_field(b...); γ=acos(b[3]/norm(b)); χ=atan(b[2],b[1])
        @test all(isapprox.((r.cosγ,r.sin2γ,r.cos2χ,r.sin2χ),(cos(γ),sin(γ)^2,cos(2χ),sin(2χ))))
    end

    @testset "Voigt and Faraday-Voigt table" begin
        h=ext._shared_voigt(ext.DEFAULT_VOIGT)
        exact(a,v)=Muspel.erfcx(complex(a,-v))
        # inside the table, against erfcx: value and slope in v (the shape of a weak-field V), on dense samples
        eH=eF=eV=0.0
        for a in (1e-3,0.01,0.05,0.3,1.0,3.0,9.5), v in range(-12,12;length=4801)
            Hx,Fx=ext._voigt_faraday(h,a,v); w=exact(a,v)
            eH=max(eH,abs(Hx-real(w))); eF=max(eF,abs(Fx-imag(w)))
            _,_,_,Hv,_,_=ext._voigt_interpolant(h,a,abs(v)); eV=max(eV,abs(sign(v)*Hv-real(-2*complex(v,a)*w+2im/sqrt(pi))))
        end
        println("Voigt table errors: H $eH, F $eF, dH/dv $eV")
        @test eH<1e-4 && eF<1e-4 && eV<2e-3     # linear in v (before): 1e-2, 8e-3 and 0.19
        # odd F, even H; the scalar call is the table's H; outside the table the exact values
        @test ext._voigt_faraday(h,0.05,-1.7)==(ext._voigt_faraday(h,0.05,1.7)[1],-ext._voigt_faraday(h,0.05,1.7)[2])
        @test h(0.05,-1.7)==ext._voigt_faraday(h,0.05,1.7)[1]
        for (a,v) in ((20.0,3.0),(0.1,-600.0),(1e-6,0.5))
            @test all(ext._voigt_faraday(h,a,v).≈(real(exact(a,v)),imag(exact(a,v))))
        end
        # the gradient is the interpolant's own: finite differences of the table, also across damping and v cells
        for (a,v) in ((0.0123,0.37),(0.31,2.71),(2.2,5.03),(Float64(h.a[200]),0.5),(0.3,Float64(h.v[7])))
            _,_,Ha,Hv,Fa,Fv=ext._voigt_interpolant(h,a,v); da=1e-7; dv=1e-6
            @test Ha≈(ext._voigt_faraday(h,a+da,v)[1]-ext._voigt_faraday(h,a-da,v)[1])/2da rtol=1e-4
            @test Hv≈(ext._voigt_faraday(h,a,v+dv)[1]-ext._voigt_faraday(h,a,v-dv)[1])/2dv rtol=1e-4
            @test Fv≈(ext._voigt_faraday(h,a,v+dv)[2]-ext._voigt_faraday(h,a,v-dv)[2])/2dv rtol=1e-4
            @test Fa≈(ext._voigt_faraday(h,a+da,v)[2]-ext._voigt_faraday(h,a-da,v)[2])/2da rtol=1e-4
            @test Ha≈-Fv rtol=1e-3                             # Cauchy-Riemann, to the table's accuracy
            @test Fa≈Hv rtol=1e-3
        end
    end

    @testset "FFNO line: Ca II 8542" begin
        dir=get(ENV,"FFNO_ATOM_DIR",joinpath(@__DIR__,"..","..","inputs","atoms")); file=joinpath(dir,"atom.ca2.yaml")
        nz=5
        grid=Grid3D(VerticalAxis(:z_m,collect(range(2e6,0.0;length=nz))),[0.0],[0.0],ViewGeometry())
        a=Atmosphere3D(grid,reshape([7000.0,6000.0,5500.0,5000.0,4800.0],nz,1,1),zeros(nz,1,1),zeros(nz,1,1),
            reshape([1e3,-2e3,500.0,0.0,1e2],nz,1,1),reshape([2e3,1e3,1e3,5e2,0.0],nz,1,1);z=reshape(collect(range(2e6,0.0;length=nz)),nz,1,1))
        a.rho=reshape([1e-8,1e-7,1e-6,1e-5,1e-4],nz,1,1); a.pgas=a.rho.*3e4; a.ne=a.rho.*1e24
        nh=a.rho./F._GIVEN_MASS_PER_H_KG
        pH=[nh[k,1,1]*f for k in 1:nz,_ in 1:1,_ in 1:1,f in (0.7,1e-6,1e-7,1e-8,1e-9,0.3)]
        pC=[nh[k,1,1]*2e-6*f for k in 1:nz,_ in 1:1,_ in 1:1,f in (0.5,0.2,0.2,0.05,0.05,1e-3)]
        line=F.ffno_atom_lines(:CA,file)[5]
        model=build_muspel_line_model(a,pH,file,5,3,5;include_continuum=false)
        zl=zeeman_line(model,zeeman_pattern(line)); geff=effective_lande(zl.pattern); @test geff≈1.1
        w=collect(range(model.center_nm-0.08,model.center_nm+0.08;length=121)).*1e-9; nw=length(w)
        polar(f,wave=w)=(P=polarized_opacity(Float64,nz,length(wave)); add_polarized_opacity!(P,zl,wave,a,1,1,pC,f); P)

        # B = 0: the scalar opacity and emissivity; nothing polarized
        chi=zeros(nz,nw); eta=zeros(nz,nw); F.add_opacity_emissivity!(chi,eta,model,w,a,1,1,pC)
        P0=polar(field(nz,0.0,0.0,0.0))
        @test P0[1,:,:]≈chi rtol=1e-6
        @test P0[8,:,:]≈eta rtol=1e-6
        @test maximum(abs,P0[[2,3,4,9,10,11],:,:])<=1e-12*maximum(P0[1,:,:]) && maximum(abs,P0[5:7,:,:])<=1e-12*maximum(P0[1,:,:])

        # a field along the ray: V odd in B, I even, no Q or U
        Pp=polar(field(nz,0.0,0.0,0.1)); Pm=polar(field(nz,0.0,0.0,-0.1))
        @test Pp[4,:,:]≈-Pm[4,:,:] && Pp[7,:,:]≈-Pm[7,:,:] && Pp[1,:,:]≈Pm[1,:,:] && Pp[11,:,:]≈-Pm[11,:,:]
        @test all(iszero,Pp[[2,3,5,6,9,10],:,:]) && maximum(abs,Pp[4,:,:])>1e-2*maximum(Pp[1,:,:])

        # a field across the ray: azimuth 45° turns Q into U, in absorption, dispersion and emission
        Pq=polar(field(nz,0.1,0.0,0.0)); Pu=polar(field(nz,0.1/sqrt(2),0.1/sqrt(2),0.0))
        for (q,u) in ((2,3),(5,6),(9,10))
            @test rel(Pu[u,:,:],Pq[q,:,:])<1e-6 && maximum(abs,Pq[u,:,:])<=1e-12*maximum(abs,Pq[q,:,:])
        end
        @test all(iszero,Pq[[4,7,11],:,:]) && maximum(abs,Pq[2,:,:])>1e-3*maximum(Pq[1,:,:])

        # weak field: η_V = -g_eff Δλ_B cos γ ∂η_I/∂λ, ∂ from the B = 0 opacity on shifted grids
        B=1e-3; ΔλB=F.LARMOR_COEFFICIENT*(model.line.λ0*1e-9)^2*B; δ=geff*ΔλB
        Pw=polar(field(nz,0.0,0.0,B)); slope=(polar(field(nz,0.0,0.0,0.0),w.+δ)[1,:,:]-polar(field(nz,0.0,0.0,0.0),w.-δ)[1,:,:])/(2δ)
        @test rel(Pw[4,:,:],-geff*ΔλB*slope)<2e-2
        @test rel(Pw[11,:,:],-geff*ΔλB*(polar(field(nz,0.0,0.0,0.0),w.+δ)[8,:,:]-polar(field(nz,0.0,0.0,0.0),w.-δ)[8,:,:])/(2δ))<2e-2

        # nothing allocated per call
        P=polarized_opacity(Float64,nz,nw); @test _polarized_bytes(P,zl,w,a,pC,field(nz,0.05,-0.02,0.08),nothing)==0
    end

    @testset "Kurucz line: Fe I 6302.5" begin
        mktempdir() do dir
            lib=WittBifrostEOS.build_libwitt(dir)
            eos=WittmannEOS(lib,joinpath(@__DIR__,"..","..","scripts","pf_Kurucz.input"))
            lines=load_kurucz_linelist(joinpath(@__DIR__,"..","..","inputs","kurucz_6302.list")).lines
            line=lines[2]; @test effective_lande(zeeman_pattern(line))≈2.487
            z=[2e5,1e5,0.];nz=3;shape=(3,1,1);f(v)=reshape(Float64.(v),shape)
            a=Atmosphere3D(Grid3D(VerticalAxis(:z_m,z),[0.],[0.],ViewGeometry()),f([4800.7,5800.3,6500.9]),f([100.,300.,-200.]),
                f([200.,-100.,400.]),f([-300.,800.,-500.]),fill(1300.,shape);pgas=f([1e3,5e3,1e4]),rho=ones(shape),ne=ones(shape),z=f(z))
            thermodynamics!(a.rho,a.ne,eos,a.temperature,a.pgas)
            model=KuruczLTEModel([line],eos;include_continuum=false); zl=zeeman_line(model); geff=2.487
            w=collect(range(line.wavelength0_m-2e-11,line.wavelength0_m+2e-11;length=101)); nw=length(w)
            work=F.ColumnWorkspace(Float64,nz,nw)
            polar(f,wave=w)=(P=polarized_opacity(Float64,nz,length(wave)); add_polarized_opacity!(P,zl,wave,a,1,1,nothing,f;work); P)
            chi=zeros(nz,nw); eta=zeros(nz,nw); F.add_opacity_emissivity!(chi,eta,model,w,a,1,1;work)
            P0=polar(field(nz,0.0,0.0,0.0))
            @test P0[1,:,:]≈chi rtol=1e-12
            @test P0[8,:,:]≈eta rtol=1e-12
            @test maximum(abs,P0[[2,3,4,5,6,7,9,10,11],:,:])<=1e-12*maximum(P0[1,:,:])
            Pp=polar(field(nz,0.0,0.0,0.1)); Pm=polar(field(nz,0.0,0.0,-0.1))
            @test Pp[4,:,:]≈-Pm[4,:,:] && Pp[1,:,:]≈Pm[1,:,:] && maximum(abs,Pp[4,:,:])>1e-2*maximum(Pp[1,:,:])
            Pq=polar(field(nz,0.1,0.0,0.0)); Pu=polar(field(nz,0.1/sqrt(2),0.1/sqrt(2),0.0))
            @test rel(Pu[3,:,:],Pq[2,:,:])<1e-6 && rel(Pu[6,:,:],Pq[5,:,:])<1e-6
            B=1e-3; ΔλB=F.LARMOR_COEFFICIENT*line.wavelength0_m^2*B; δ=geff*ΔλB
            slope=(polar(field(nz,0.0,0.0,0.0),w.+δ)[1,:,:]-polar(field(nz,0.0,0.0,0.0),w.-δ)[1,:,:])/(2δ)
            @test rel(polar(field(nz,0.0,0.0,B))[4,:,:],-geff*ΔλB*slope)<1e-3
            # a line that does not split has η_I alone
            plain=KuruczLTEModel([KuruczLine(line.wavelength0_m,line.species,line.atomic_number,line.ion_stage,line.loggf,line.lower_energy_j,
                line.upper_energy_j,line.lower_g,line.upper_g,line.grad_s,line.gstark_m3_s,line.gvdwaals_m3_s,line.atomic_mass_kg,
                line.vdw_coefficient,line.vdw_exponent,line.vdw_recipe)],eos;include_continuum=false)
            zp=@test_logs (:warn,r"unpolarized") match_mode=:any zeeman_line(plain)
            Pn=polarized_opacity(Float64,nz,nw); add_polarized_opacity!(Pn,zp,w,a,1,1,nothing,field(nz,0.1,0.05,0.1);work)
            @test Pn[1,:,:]≈chi rtol=1e-12
            @test maximum(abs,Pn[[2,3,4,5,6,7],:,:])<=1e-12*maximum(chi)
            P=polarized_opacity(Float64,nz,nw); bytes=_polarized_bytes(P,zl,w,a,nothing,field(nz,0.05,-0.02,0.08),work)
            scalar=_scalar_bytes(zeros(nz,nw),zeros(nz,nw),model,w,a,work)
            println("Kurucz bytes per column: polarized $bytes, scalar $scalar")
            @test bytes<=scalar
        end
    end
end
