using Test, FFNOInversion, LinearAlgebra, Random

# Derivatives of the Stokes synthesis (Stokes phase 5): the DELO-linear and DELO-Bezier pullbacks against the solver in dual numbers
# (a dot-product test) and finite differences, then the polarized line terms' tangents and pullbacks of FFNO (Muspel)
# and Kurucz lines, and the column synthesis's JVP and VJP, also at B = 0, with the native-axis weight and in views.
const _F=FFNOInversion
_rel(x,y)=norm(x-y)/max(norm(y),floatmin())
# measured inside a function, after a warm-up call: neither globals nor compilation count
_bytes(f,args...;kwargs...)=(f(args...;kwargs...); @allocated f(args...;kwargs...))

"""A column with a polarized line of Zeeman pattern `pattern` in `field` (one `RayField` per level): χ, η and P at
Doppler units `v`, with a transition-region-like jump (sub-steps) when `jump`."""
function _adjoint_column(rng,nz,v,field;pattern=ZeemanPattern(1.0,2.5,0.0,0.0),shift=0.7,jump=true)
    χc=1e-7 .* exp.(range(0,9;length=nz)) .* (1 .+ 0.1rand(rng,nz)); Sc=6000 .- 1500 .* range(0,1;length=nz).^2 .+ 50rand(rng,nz)
    χ=repeat(χc,1,length(v)).*(1 .+ 0.05rand(rng,nz,length(v))); η=χ.*Sc
    jump && (χ[4,:].*=3e3; η[4,:].*=50)
    P=polarized_opacity(Float64,nz,length(v)); strength=30 .* χc .* exp.(-range(0,3;length=nz))
    gauss(a,u)=(exp(-u^2),u*exp(-u^2))
    for k in 1:nz, l in eachindex(v)
        _F._add_polarized_terms!(P,k,l,strength[k],strength[k]*0.8Sc[k],zeeman_profiles(gauss,pattern,0.0,v[l],shift*field[k].B,field[k]))
    end
    χ,η,P
end

@testset "Stokes solver pullback: $name" for (name,solver) in (("DELO-linear",DELOLinearSolver()),("DELO-Bezier",DELOBezierSolver()))
    rng=MersenneTwister(11); D=_F.Differential{1}; s=_F.StokesColumnWork(Float64)
    nz=12; v=collect(range(-3,3;length=9)); nλ=length(v); z=collect(range(1.2e6,0.0;length=nz)).+1e3rand(rng,nz)
    field=[ray_field(0.3sin(k),0.2cos(2k),0.4cos(k)) for k in 1:nz]
    χ,η,P=_adjoint_column(rng,nz,v,field)
    @test _F._substeps(χ[5,1]+P[1,5,1],χ[4,1]+P[1,4,1],η[5,1]+P[8,5,1],η[4,1]+P[8,4,1])>1
    _F._stokes_work!(s,nz,nλ)
    solve(χ,η,P,z;incident=nothing)=formal_solve_stokes!(zeros(eltype(χ),nλ,4),solver,χ,η,P,z;incident)
    for incident in (nothing,1234.5)
        # a direction (relative in χ, η, P; absolute in z) and a cotangent
        dχ=χ.*randn(rng,nz,nλ); dη=η.*randn(rng,nz,nλ); dP=P.*randn(rng,size(P)...); dz=1e3randn(rng,nz)
        ybar=randn(rng,nλ,4)
        dual(x,dx)=D.(x,tuple.(dx))
        out=solve(dual(χ,dχ),dual(η,dη),dual(P,dP),dual(z,dz);incident)
        @test map(o->o.value,out)==solve(χ,η,P,z;incident)            # duals: the same values
        jvp=map(o->o.partials[1],out)
        cb=zeros(nz,nλ); eb=zeros(nz,nλ); Pb=zeros(size(P)); zb=zeros(nz)
        _F._formal_solve_stokes_vjp!(cb,eb,Pb,zb,solver,χ,η,P,z,ybar,s;incident)
        lhs=dot(ybar,jvp); rhs=dot(cb,dχ)+dot(eb,dη)+dot(Pb,dP)+dot(zb,dz)
        @test lhs≈rhs rtol=1e-11
        # and the tangent against central differences
        h=1e-6; fd=(solve(χ.+h.*dχ,η.+h.*dη,P.+h.*dP,z.+h.*dz;incident)-solve(χ.-h.*dχ,η.-h.*dη,P.-h.*dP,z.-h.*dz;incident))/2h
        @test _rel(jvp,fd)<1e-6
        # each input's cotangent alone (a sum that cancels could hide one)
        for (bar,dir) in ((cb,dχ),(eb,dη),(Pb,dP))
            only=(bar===cb ? (χ.+h.*dir,η,P) : bar===eb ? (χ,η.+h.*dir,P) : (χ,η,P.+h.*dir))
            minus=(bar===cb ? (χ.-h.*dir,η,P) : bar===eb ? (χ,η.-h.*dir,P) : (χ,η,P.-h.*dir))
            @test dot(bar,dir)≈dot(ybar,(solve(only...,z;incident)-solve(minus...,z;incident))/2h) rtol=1e-6
        end
    end
    # nothing allocated
    cb=zeros(nz,nλ); eb=zeros(nz,nλ); Pb=zeros(size(P)); zb=zeros(nz); ybar=randn(rng,nλ,4)
    @test _bytes(_F._formal_solve_stokes_vjp!,cb,eb,Pb,zb,solver,χ,η,P,z,ybar,s)==0
    @test _bytes(formal_solve_stokes!,zeros(nλ,4),solver,χ,η,P,z)==0
end

# ---------------------------------------------------------------------------
# Line opacities and column synthesis, with FFNO (Muspel) and Kurucz lines
# ---------------------------------------------------------------------------

const _ATMOSPHERE_FIELDS=(:temperature,:vx,:vy,:vz,:vturb,:pgas,:rho,:ne,:z,:chi500)
"""`a` moved by `h` along the tangent `d` (an `AtmosphereCotangent`), a new atmosphere."""
function _moved(a,d,h)
    b=deepcopy(a)
    for f in _ATMOSPHERE_FIELDS
        v=getfield(b,f); v===nothing || (v.+=h.*getfield(d,f))
    end
    b.magnetic_field===nothing || foreach(n->getfield(b.magnetic_field,n).+=h.*getfield(d.magnetic_field,n),(:Bx,:By,:Bz))
    b
end
_moved(p::AbstractDict,pd,h)=Dict(k=>v.+h.*pd[k] for (k,v) in p)
"""The pairing ⟨u, v⟩ of two atmosphere tangents/cotangents and of population ones."""
function _pairing(u,v)
    total=sum(f->getfield(u,f)===nothing ? 0.0 : dot(getfield(u,f),getfield(v,f)),_ATMOSPHERE_FIELDS)
    u.magnetic_field===nothing ? total : total+sum(n->dot(getfield(u.magnetic_field,n),getfield(v.magnetic_field,n)),(:Bx,:By,:Bz))
end
_pairing(u::AbstractDict,v::AbstractDict)=sum(k->dot(u[k],v[k]),keys(u))

"""A random direction for atmosphere `a` (relative in the positive fields, absolute in velocities, heights and B) and
for the populations `p`."""
function _direction(rng,a,p)
    d=_F.AtmosphereCotangent(a)
    for f in (:temperature,:pgas,:rho,:ne,:chi500)
        v=getfield(a,f); v===nothing || (getfield(d,f).=v.*randn(rng,size(v)...))
    end
    for f in (:vx,:vy,:vz,:vturb); getfield(d,f).=1e3 .* randn(rng,size(a.temperature)...); end
    a.z===nothing || (d.z.=1e3 .* randn(rng,size(a.z)...))
    a.magnetic_field===nothing || foreach(n->getfield(d.magnetic_field,n).=0.05 .* randn(rng,size(a.temperature)...),(:Bx,:By,:Bz))
    d,Dict(k=>v.*randn(rng,size(v)...) for (k,v) in p)
end

const _PopulationLookup=_F._PopulationLookup
function _column_jvp!(s,a,d,x,y,solver,contributors,λ,p,pd,lookup,work)
    magnetic=_F._column_field!(s,a,d.magnetic_field,x,y); nl=length(λ)
    _F._stokes_column_jvp!(s.out,solver,contributors,λ,a,p,d,pd,lookup,x,y,@view(work.chi[:,1:nl]),@view(work.eta[:,1:nl]),
        @view(work.chi_bar[:,1:nl]),@view(work.eta_bar[:,1:nl]),@view(work.cj[:,1:nl]),@view(work.ej[:,1:nl]),work.zj,magnetic,work)
end
function _column_vjp!(s,abar,pbar,lookup,a,x,y,solver,contributors,λ,p,seed,work)
    magnetic=_F._column_field!(s,a,nothing,x,y); nl=length(λ)
    _F._stokes_column_vjp!(abar,pbar,lookup,@view(work.chi[:,1:nl]),@view(work.eta[:,1:nl]),@view(work.chi_bar[:,1:nl]),
        @view(work.eta_bar[:,1:nl]),work.z_bar,solver,contributors,a,p,λ,seed,x,y,magnetic,work)
    magnetic && _F._field_cotangent!(abar.magnetic_field,s,a,x,y)
end

@testset "Stokes synthesis derivatives" begin
    import Muspel, WittBifrostEOS
    rng=MersenneTwister(5)
    mktempdir() do dir
        lib=WittBifrostEOS.build_libwitt(dir)
        eos=WittmannEOS(lib,joinpath(@__DIR__,"..","..","scripts","pf_Kurucz.input"))
        fe=load_kurucz_linelist(joinpath(@__DIR__,"..","..","inputs","kurucz_6302.list")).lines[2]
        atoms=get(ENV,"FFNO_ATOM_DIR",joinpath(@__DIR__,"..","..","inputs","atoms")); ca=joinpath(atoms,"atom.ca2.yaml")

        nz,nx,ny=7,2,2; zz=collect(range(1.2e6,0.0;length=nz))
        cell(f)=[f(k,x,y) for k in 1:nz,x in 1:nx,y in 1:ny]
        T=cell((k,x,y)->4500.0+350k+60x-40y); pgas=cell((k,x,y)->10.0^(0.8+0.5k)*(1+0.03x))
        field(f)=MagneticField3D((cell((k,x,y)->f(k,x,y)[i]) for i in 1:3)...)
        Bfield=field((k,x,y)->(0.08sin(k+x),0.06cos(k*y),0.12+0.02k-0.05x))
        function atmosphere(;view=ViewGeometry(),B=Bfield,axis=:z_m)
            grid=axis===:z_m ? Grid3D(VerticalAxis(:z_m,zz),[0.0,1e5],[0.0,1e5],view) :
                Grid3D(VerticalAxis(:log10tau500,collect(range(-5.0,0.5;length=nz))),[0.0,1e5],[0.0,1e5],view)
            a=Atmosphere3D(grid,copy(T),cell((k,x,y)->300.0x),cell((k,x,y)->-200.0y),cell((k,x,y)->900sin(k+x+y)),
                cell((k,x,y)->900.0+40k);magnetic_field=B===nothing ? nothing : deepcopy(B),pgas=copy(pgas),rho=ones(nz,nx,ny),
                ne=ones(nz,nx,ny),z=repeat(zz,1,nx,ny),
                chi500=axis===:z_m ? nothing : cell((k,x,y)->1e-7*exp(1.3k)*(1+0.05x)),
                logtau500=axis===:z_m ? nothing : repeat(collect(range(-5.0,0.5;length=nz)),1,nx,ny))
            thermodynamics!(a.rho,a.ne,eos,a.temperature,a.pgas)
            a
        end
        a0=atmosphere()
        nh=a0.rho./_F._GIVEN_MASS_PER_H_KG
        pH=[nh[k,x,y]*f for k in 1:nz,x in 1:nx,y in 1:ny,f in (0.7,1e-6,1e-7,1e-8,1e-9,0.3)]
        pC=[nh[k,x,y]*2e-6*f*(1+0.1sin(k+l)) for k in 1:nz,x in 1:nx,y in 1:ny,(l,f) in enumerate((0.5,0.2,0.2,0.05,0.05,1e-3))]
        populations=Dict(:H=>pH,:CA=>pC)

        # neutral H of the FFNO line's broadening: the EOS's at (T, P), or the atmosphere's when given (`given_hydrogen`:
        # the populations' neutral levels, fixed)
        cam=build_muspel_line_model(a0,ca,5,3,5;neutral_hydrogen=_F.WittmannKuruczState(eos))
        given_hydrogen(a)=(a.h_neutral=dropdims(sum(pH[:,:,:,1:5];dims=4);dims=4); a.h_proton=pH[:,:,:,6]; a)
        zca=zeeman_line(cam,zeeman_pattern(_F.ffno_atom_lines(:CA,ca)[5]))
        zfe=zeeman_line(KuruczLTEModel([fe],eos;include_continuum=false))
        λca=collect(range(cam.center_nm-0.05,cam.center_nm+0.05;length=17)).*1e-9
        λfe=collect(range(fe.wavelength0_m-1.5e-11,fe.wavelength0_m+1.5e-11;length=17))
        cases=((name="Ca II 8542 (FFNO line)",line=zca,p=pC,λ=λca,fd=3e-4),(name="Fe I 6302 (Kurucz)",line=zfe,p=nothing,λ=λfe,fd=1e-5))

        @testset "polarized line terms: $(c.name)" for c in cases
            a=a0; nλ=length(c.λ); work=_F.ColumnWorkspace(Float64,nz,nλ)
            d,pd=_direction(rng,a,populations); x,y=2,1
            lookup(source)=_F._population_lookup(populations,pd,source)
            f=stokes_frame(a.grid.view)
            b=reduce(hcat,[[_F._component(e,a.magnetic_field.Bx[k,x,y],a.magnetic_field.By[k,x,y],a.magnetic_field.Bz[k,x,y])
                for e in (f.e1,f.e2,f.n)] for k in 1:nz]); bd=0.05randn(rng,3,nz)
            terms(a,p,b)=(P=polarized_opacity(Float64,nz,nλ); add_polarized_opacity!(P,c.line,c.λ,a,x,y,p,[ray_field(b[:,k]...) for k in 1:nz];
                work); P)
            source=c.p===nothing ? nothing : populations[:CA]
            Pd=zeros(11,nz,nλ)
            add_polarized_opacity_jvp!(Pd,c.line,c.λ,a,source,d,source===nothing ? nothing : pd[:CA],x,y,lookup,b,bd;work)
            # the FFNO line's neutral hydrogen comes from the EOS at (T, P): moved with the atmosphere
            h=c.p===nothing ? 1e-4 : 1e-3; moved(h)=terms(_moved(a,d,h),c.p===nothing ? nothing : pC.+h.*pd[:CA],b.+h.*bd)
            fd=(moved(h)-moved(-h))/2h
            println("$(c.name): polarized terms' tangent against differences ",_rel(Pd,fd))
            @test _rel(Pd,fd)<c.fd
            @test maximum(abs,Pd[4,:,:])>0 && maximum(abs,Pd[2,:,:])>0
            # the pullback: ⟨P̄, Ṗ⟩ = ⟨J^T P̄, (ȧ, ṗ, ḃ)⟩
            Pbar=randn(rng,11,nz,nλ); abar=_F.AtmosphereCotangent(a); pbar=_F._population_bar(populations); bbar=zeros(3,nz)
            add_polarized_opacity_vjp!(abar,source===nothing ? nothing : pbar[:CA],s->_F._population_lookup(populations,pbar,s),Pbar,
                c.line,c.λ,a,x,y,source,b,bbar;work)
            @test dot(Pbar,Pd)≈_pairing(abar,d)+_pairing(pbar,pd)+dot(bbar,bd) rtol=1e-10
        end

        continuum(nλ)=OpacityContributor(TabulatedOpacityModel(fill(2e-6,nz,nλ),fill(2e-6*3e13,nz,nλ)))
        synthesizer(c,solver=DELOLinearSolver())=MixedIntensitySynthesizer([continuum(length(c.λ)),OpacityContributor(c.line,c.p)],solver)
        solvers=((name="DELO-linear",solver=DELOLinearSolver()),(name="DELO-Bezier",solver=DELOBezierSolver()))
        settings=((name="vertical",kw=(;),stokes=(:I,:Q,:U,:V)),(name="B = 0",kw=(B=field((k,x,y)->(0.0,0.0,0.0)),),stokes=(:I,:Q,:U,:V)),
            (name="inclined view",kw=(view=ViewGeometry(0.6,35.0,:plane_parallel),),stokes=(:I,:Q,:U,:V)),
            (name="τ axis",kw=(axis=:log10tau500,),stokes=(:I,:Q,:U,:V)),(name="I and V",kw=(;),stokes=(:I,:V)))
        @testset "column synthesis: $(c.name), $(v.name), $(sv.name)" for c in cases, v in settings, sv in solvers
            a=atmosphere(;v.kw...); m=synthesizer(c,sv.solver); nλ=length(c.λ); ns=length(v.stokes)
            c.p===nothing || given_hydrogen(a)
            synth(a,p)=synthesize!(SpectralCube(zeros(nλ,ns,nx,ny),c.λ,StokesSet(v.stokes)),m,NonPRD(),a,p).data
            d,pd=_direction(rng,a,populations)
            out=zeros(nλ,ns,nx,ny); _F.synthesis_jvp!(out,m,a,populations,d,pd,c.λ;stokes=v.stokes)
            # the FFNO line's opacity is computed in Float32 (noise ~1e-4 at this step) and its strong line sub-steps
            # (a step of 1e-3 already changes sub-step counts): its tangent agrees to 1e-3. DELO-Bezier's Steffen derivatives
            # switch branch where a slope crosses another, a kink a step of 1e-4 can straddle: 1e-6 for the Kurucz line
            h=sv.name=="DELO-Bezier" && c.p===nothing ? 1e-6 : 1e-4
            # the contributors hold the population arrays: moved in place
            moved(h)=(pH.+=h.*pd[:H]; pC.+=h.*pd[:CA]; S=synth(_moved(a,d,h),populations); pH.-=h.*pd[:H]; pC.-=h.*pd[:CA]; S)
            fd=(moved(h)-moved(-h))/2h
            for (i,q) in enumerate(v.stokes)
                if v.name=="B = 0" && q in (:Q,:U)
                    # quadratic in B: no tangent, and differences of order h² of Stokes I's
                    @test all(iszero,out[:,i,:,:]) && norm(fd[:,i,:,:])<1e-5norm(fd[:,1,:,:])
                    continue
                end
                e=_rel(out[:,i,:,:],fd[:,i,:,:])
                println("$(c.name), $(v.name), $(sv.name): $q tangent against differences $e")
                if v.name=="B = 0" && q===:V && sv.name=="DELO-Bezier"
                    # at B = 0 every polarized term is zero at every point, and Steffen's derivative of a zero sequence is a
                    # kink: the change of V is not linear in the field there. The tangent takes the branch of zero
                    # derivatives (as the pullback does), a few per cent from the directional derivative
                    @test 0<e<0.1
                    continue
                end
                @test e<(c.p===nothing ? 2e-5 : 1e-3)
            end
            # the pullback: ⟨ȳ, J (ȧ, ṗ)⟩ = ⟨J^T ȳ, (ȧ, ṗ)⟩, the magnetic field included
            ybar=randn(rng,nλ,ns,nx,ny); cube=SpectralCube(zeros(nλ,ns,nx,ny),c.λ,StokesSet(v.stokes))
            abar=_F.AtmosphereCotangent(a); pbar=_F._population_bar(populations)
            synthesis_vjp!(abar,m,NonPRD(),a,populations,cube,ybar;population_bar=pbar)
            @test dot(ybar,out)≈_pairing(abar,d)+_pairing(pbar,pd) rtol=1e-10
            # V has a gradient in B∥ also at B = 0 (the weak-field limit): an inversion can start there
            if :V in v.stokes
                yV=zeros(nλ,ns,nx,ny); yV[:,findfirst(==(:V),v.stokes),:,:].=randn(rng,nλ,nx,ny)
                bV=_F.AtmosphereCotangent(a); synthesis_vjp!(bV,m,NonPRD(),a,populations,cube,yV)
                @test maximum(abs,bV.magnetic_field.Bz)>0
            end
        end

        @testset "bytes per column: $(c.name), $(sv.name)" for c in cases, sv in solvers
            a=atmosphere(); m=synthesizer(c,sv.solver); nλ=length(c.λ); contributors=Tuple(m.contributors); x,y=2,1
            c.p===nothing || given_hydrogen(a)
            work=_F.ColumnWorkspace(Float64,nz,nλ); s=_F._stokes_work!(work.stokes,nz,nλ)
            d,pd=_direction(rng,a,populations); lookup=_PopulationLookup(populations,pd)
            abar=_F.AtmosphereCotangent(a); pbar=_F._population_bar(populations); bar_lookup=_PopulationLookup(populations,pbar)
            jvp=_bytes(_column_jvp!,s,a,d,x,y,m.solver,contributors,c.λ,populations,pd,lookup,work)
            vjp=_bytes(_column_vjp!,s,abar,pbar,bar_lookup,a,x,y,m.solver,contributors,c.λ,populations,randn(rng,nλ,4),work)
            # the scalar column pullback of the same contributors, for comparison
            scalar=_bytes(_F._mixed_synthesis_column_vjp!,abar,pbar,bar_lookup,work.chi,work.eta,work.chi_bar,work.eta_bar,
                work.z_bar,MixedIntensitySynthesizer(m.contributors),a,populations,c.λ,randn(rng,nλ,1,nx,ny),x,y,work)
            println("$(c.name), $(sv.name): bytes per column, Stokes JVP $jvp, VJP $vjp; scalar VJP $scalar")
            @test jvp==0 && vjp==0
        end

        @testset "spherical rays: $(sv.name)" for sv in solvers
            # Fe I 6302 and the Kurucz continuum on a mesh with a field: the ray's samples, frames and field
            zm=collect(range(-2e5,1.2e6;length=16)); nm=length(zm); box=_F.SphericalBox(0.0,0.0;dx_m=5e5,dy_m=5e5,nx=6,ny=6)
            g(f)=[f(zm[k],i,j) for k in 1:nm, i in 1:6, j in 1:6]
            Tm=g((z,i,j)->6300.0-2e-3z+20i-15j); Pm=g((z,i,j)->1.2e4exp(-z/1.6e5)*(1+0.02i)); ρm=ones(nm,6,6); nem=ones(nm,6,6)
            thermodynamics!(ρm,nem,eos,Tm,Pm)
            Bm=(g((z,i,j)->0.06+0.01sin(i+z/3e5)),g((z,i,j)->-0.04+0.01cos(j)),g((z,i,j)->0.1-0.03z/1e6+0.01i))
            mesh(B)=_F.SphericalMeshAtmosphere(zm,Tm,g((z,i,j)->400.0i),g((z,i,j)->-300.0j),g((z,i,j)->800sin(z/2e5)),
                g((z,i,j)->1000.0),Pm,ρm,nem;magnetic=B)
            λ=λfe; nλ=length(λ)
            model=MixedIntensitySynthesizer([OpacityContributor(KuruczLTEModel(typeof(fe)[],eos;include_continuum=true)),
                OpacityContributor(zfe)],sv.solver)
            r=_F.SolarRay(_F.SolarObserver(lon_deg=0.0,lat_deg=0.0),4e-6,-2e-6); rw=_F.RayColumnWorkspace()
            for (name,B) in (("field",Bm),("B = 0",map(zero,Bm)))
                m=mesh(B); incident=_F.ray_trace!(rw,box,r,m.z;max_step_m=box.dx_m)
                t=_F.SphericalMeshDual(m)
                for (f,scale) in ((:log_temperature,0.02),(:vx,1e3),(:vy,1e3),(:vz,1e3),(:vturb,1e3),(:log_pgas,0.02),(:log_ne,0.02))
                    getfield(t,f).=scale.*randn(rng,size(getfield(t,f))...)
                end
                foreach(b->b.=0.03 .* randn(rng,size(b)...),t.magnetic)
                out=zeros(nλ,4); _F.ray_jvp!(out,rw,model,m,t,λ,incident)
                moved(h)=_F.ray_forward!(zeros(nλ,4),rw,model,_F.SphericalMeshAtmosphere(zm,Tm.*exp.(h.*t.log_temperature),
                    m.vx.+h.*t.vx,m.vy.+h.*t.vy,m.vz.+h.*t.vz,m.vturb.+h.*t.vturb,Pm.*exp.(h.*t.log_pgas),ρm,nem.*exp.(h.*t.log_ne);
                    magnetic=map((b,d)->b.+h.*d,B,t.magnetic)),λ,incident)
                h=sv.name=="DELO-Bezier" ? 1e-6 : 1e-5; fd=(moved(h)-moved(-h))/2h   # Bezier: Steffen's kinks, as above
                for i in (name=="B = 0" ? (1,4) : (1,2,3,4))
                    println("spherical ray, $name, $(sv.name): Stokes $i tangent against differences ",_rel(out[:,i],fd[:,i]))
                    if name=="B = 0" && i==4 && sv.name=="DELO-Bezier"
                        @test 0<_rel(out[:,i],fd[:,i])<0.1        # the kink at B = 0, as for the columns
                    else
                        @test _rel(out[:,i],fd[:,i])<2e-5
                    end
                end
                name=="B = 0" && @test all(iszero,out[:,2:3])
                seed=randn(rng,nλ,4); bar=_F.SphericalMeshDual(m); _F.ray_vjp!(bar,rw,model,m,seed,λ,incident)
                pairing=sum(f->dot(getfield(bar,f),getfield(t,f)),(:log_temperature,:vx,:vy,:vz,:vturb,:log_pgas,:log_rho,:log_ne))+
                    sum(dot.(bar.magnetic,t.magnetic))
                @test dot(seed,out)≈pairing rtol=1e-10
                name=="B = 0" && @test maximum(abs,bar.magnetic[3])>0
                @test _bytes(_F.ray_jvp!,out,rw,model,m,t,λ,incident)==0
                @test _bytes(_F.ray_vjp!,bar,rw,model,m,seed,λ,incident)==0
            end
        end

        @testset "no field: the Stokes I derivatives of the scalar synthesis" begin
            c=cases[1]; a=atmosphere(B=nothing); nλ=length(c.λ)
            m=synthesizer(c); scalar=MixedIntensitySynthesizer(m.contributors)
            d,pd=_direction(rng,a,populations)
            jS=zeros(nλ,4,nx,ny); _F.synthesis_jvp!(jS,m,a,populations,d,pd,c.λ)
            j1=zeros(nλ,1,nx,ny); _F.synthesis_jvp!(j1,scalar,a,populations,d,pd,c.λ)
            @test jS[:,1:1,:,:]==j1 && all(iszero,jS[:,2:4,:,:])
            y=randn(rng,nλ,1,nx,ny); cube=SpectralCube(zeros(nλ,1,nx,ny),c.λ,StokesSet((:I,)))
            bS=_F.AtmosphereCotangent(a); pS=synthesis_vjp!(bS,m,NonPRD(),a,populations,cube,y)
            b1=_F.AtmosphereCotangent(a); p1=synthesis_vjp!(b1,scalar,NonPRD(),a,populations,cube,y)
            for f in (:temperature,:vz,:vturb,:pgas,:ne,:z)
                @test getfield(bS,f)≈getfield(b1,f) rtol=1e-12
            end
            @test pS[:CA]≈p1[:CA] rtol=1e-12
        end
    end
end
