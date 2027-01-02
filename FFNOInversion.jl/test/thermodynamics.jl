using Test, FFNOInversion, LinearAlgebra, Libdl
import Muspel
import WittBifrostEOS
isdefined(Main,:SmoothMeshTestPopulations) || include("population_mesh_fixtures.jl")

# Thermodynamics at a prescribed density (src/Thermodynamics.jl): the safeguarded inverse EOS ρ → P and its statuses, its
# implicit derivatives and their transposes, χ₅₀₀ with a prescribed nₑ and its partials at fixed P, and no allocation.

const THERMO_LTE_TABLE=get(ENV,"HSEMHS_EOS_TABLE","")
const THERMO_NLTE_TABLE=get(ENV,"HSEMHS_NLTE_EOS_TABLE","")

"""The population mesh's inverse before the safeguarded one: plain Newton from the ideal-gas guess, 50 iterations
(`nothing` where an iterate left the table or it did not converge)."""
function _plain_newton_lnP(eos,lnT,lnrho)
    lnP=lnrho+log(1.380649e-23*exp(lnT)/eos.mass_per_H)
    for _ in 1:50
        r,d,_=WittBifrostEOS.lnrho_dY(eos,lnT,lnP)
        isfinite(r)&&isfinite(d)&&d>0 || return nothing
        step=(lnrho-r)/d; lnP+=step
        abs(step)<1e-12 && return lnP
    end
    nothing
end

"""A synthetic LTE table on ln T ∈ [0, 1], ln P ∈ [0, 10] with ln ρ = ln P + 20 tanh(ln P − 5), and a mass per H that puts
the ideal-gas guess at ln P = 0.3 for ln T = 0.5 and ln ρ = f(5.5): Newton's first step from there lands near ln P = 35,
outside the table."""
function _steep_table()
    X=collect(range(0.0,1.0;length=11)); Y=collect(range(0.0,10.0;length=401)); nX,nY=length(X),length(Y)
    f(y)=y+20tanh(y-5); fy(y)=1+20sech(y-5)^2
    V=zeros(4,3,nX,nY)
    for i in 1:nX, j in 1:nY, k in 1:3
        V[1,k,i,j]=f(Y[j]); V[3,k,i,j]=fy(Y[j])
    end
    target=f(5.5); mass=1.380649e-23*exp(0.5)/exp(0.3-target)
    WittBifrostEOS.EOSTable(X,Y,V,zeros(UInt8,nX,nY),1e30,"none",mass,Dict{String,Any}()),target
end

# measured inside functions, after warm-up calls
_thermo_bytes(f)=(f(); f(); minimum(@allocated(f()) for _ in 1:3))
function _solve_bytes(tab,lnT,lnrho)
    lnP_from_lnrho(tab,lnT,lnrho); FFNOInversion._pressure_point(tab,exp(lnT),exp(lnrho),50,1e-12,1e-9)
    a=@allocated lnP_from_lnrho(tab,lnT,lnrho)
    b=@allocated FFNOInversion._pressure_point(tab,exp(lnT),exp(lnrho),50,1e-12,1e-9)
    a,b
end

"""Points (T, ρ, P) of a smooth photosphere-to-corona grid inside the table: ρ from the table at (T, P)."""
function _thermo_grid(tab;nz=24,nx=5,ny=3)
    T=[exp(log(4.2e3)+(log(2.0e5)-log(4.2e3))*((k-1)/(nz-1))^2)*(1+0.03x-0.02y) for k in nz:-1:1,x in 1:nx,y in 1:ny]
    P=[exp(log(1e-2)+(log(2e4)-log(1e-2))*(k-1)/(nz-1))*(1+0.05y) for k in 1:nz,x in 1:nx,y in 1:ny]
    rho=[exp(WittBifrostEOS.lnrho(tab,log(T[i]),log(P[i]))[1]) for i in eachindex(T)]
    T,reshape(rho,size(T)),P
end

"""T moved to the middle of its ln T cell of the table, and that cell's width: a central difference inside one cell
avoids the jumps of the bicubic Hermite interpolant's second derivative at the nodes."""
function _midcell(tab,T)
    p=clamp(searchsortedlast(tab.X,log(T)),1,length(tab.X)-1)
    exp((tab.X[p]+tab.X[p+1])/2),tab.X[p+1]-tab.X[p]
end
_chi_point_bytes(point,itp,state,native,t,p,n)=(point(itp,state,native,t,p,n); point(itp,state,native,t,p,n);
    @allocated point(itp,state,native,t,p,n))

_pressure_solve(w,T,rho,tab)=pressure_from_density!(w,T,rho;tab=tab)
_pressure_bytes(w,T,rho,tab)=(_pressure_solve(w,T,rho,tab); _pressure_solve(w,T,rho,tab);
    minimum(@allocated(_pressure_solve(w,T,rho,tab)) for _ in 1:3))

"""Central difference with one Richardson step (error O(h⁴) for a smooth function)."""
_richardson(f,x,h)=(d(h)=(f(x+h)-f(x-h))/(2h); (4d(h/2)-d(h))/3)

@testset "Inverse EOS: bit-identical to the mesh's Newton where that converged" begin
    tab=WittBifrostEOS.load_table(THERMO_LTE_TABLE)
    same=0; different=0; worst=0.0; rescued=0
    for lnT in range(tab.X[1],tab.X[end];length=121), lnP in range(tab.Y[1],tab.Y[end];length=121), dr in (0.0,1e-3,-0.7,2.0)
        lnrho=WittBifrostEOS.lnrho(tab,lnT,lnP)[1]+dr
        old=_plain_newton_lnP(tab,lnT,lnrho); new,status=lnP_from_lnrho(tab,lnT,lnrho)
        if old===nothing
            rescued+=status===:ok
        elseif status===:ok && new===old
            same+=1
        else
            different+=1; worst=max(worst,abs(new-old))
        end
    end
    @info "inverse EOS against plain Newton" same different worst rescued
    @test same>50_000 && different==0
    # the inputs of the mesh tests: column ends of the mesh test atmosphere and the deep extension's points
    eos=tab; config=PopulationMeshConfig(bottom_m=-1e6,top_m=3e6,spacing_m=2e4,uniform_top_m=2e6,stretch=1.05,max_spacing_m=5e4)
    model=MeshPopulationModel(SmoothMeshTestPopulations([0.8 0.1 -0.2 0.3 1.1 0.9; -0.5 0.2 0.1 -0.4 0.7 1.3],[0.4,-0.6]),
        config,eos,274.0;log=false)
    atmos=mesh_test_atmosphere(); f=FFNOInversion._mesh_features(model,atmos); nz,nx,ny=size(atmos.temperature)
    inputs=Tuple{Float64,Float64}[]
    for x in 1:nx, y in 1:ny
        push!(inputs,(log(atmos.temperature[end,x,y]),log(atmos.rho[end,x,y])),(log(atmos.temperature[1,x,y]),log(atmos.rho[1,x,y])))
        for m in findall(<(atmos.z[end,x,y]),model.mesh); push!(inputs,(log(f[1,m,x,y]),f[6,m,x,y]*log(10))); end
    end
    @test all(((t,r),)->FFNOInversion._mesh_lnP(eos,t,r)===_plain_newton_lnP(eos,t,r),inputs)
    # the Differential method: the same value, and the implicit derivative of the previous implementation
    D=FFNOInversion.Differential{2}
    for (t,r) in inputs[1:7:end]
        p=FFNOInversion._mesh_lnP(eos,D(t,(1.0,0.3)),D(r,(-0.2,1.0)))
        old=_plain_newton_lnP(eos,t,r); _,_,_,rx,ry,_,_,_,_,_=WittBifrostEOS.state_d(eos,t,old)
        @test p.value===old && p.partials===((-0.2-rx*1.0)/ry,(1.0-rx*0.3)/ry)
    end
    @test_throws FFNOInversion.NonFiniteFeaturesError FFNOInversion._mesh_lnP(eos,log(300.0),log(3e-4))
end

@testset "Inverse EOS: round trip, statuses, safeguard" begin
    tables=[("LTE",WittBifrostEOS.load_table(THERMO_LTE_TABLE))]
    isfile(THERMO_NLTE_TABLE) && push!(tables,("NLTE",WittBifrostEOS.load_table(THERMO_NLTE_TABLE;model="nlte")))
    for (name,tab) in tables
        worst_rho=0.0; worst_P=0.0; n=0
        for lnT in range(tab.X[1],tab.X[end];length=97), lnP in range(tab.Y[1]+1e-9,tab.Y[end]-1e-9;length=97)
            lnrho=WittBifrostEOS.lnrho(tab,lnT,lnP)[1]; isfinite(lnrho) || continue
            p,status=lnP_from_lnrho(tab,lnT,lnrho); @test status===:ok
            worst_rho=max(worst_rho,abs(WittBifrostEOS.lnrho(tab,lnT,p)[1]-lnrho)); worst_P=max(worst_P,abs(p-lnP)); n+=1
        end
        @info "round trip ρ → P → ρ ($name table)" points=n max_dlnrho=worst_rho max_dlnP=worst_P
        @test worst_rho<=1e-12
        # outside the table: T outside its range, ρ beyond what the table's P range gives at this T
        lnT=log(6000.0)
        @test lnP_from_lnrho(tab,tab.X[1]-0.1,log(1e-6))[2]===:out_of_table
        @test lnP_from_lnrho(tab,tab.X[end]+0.1,log(1e-6))[2]===:out_of_table
        @test lnP_from_lnrho(tab,lnT,WittBifrostEOS.lnrho(tab,lnT,tab.Y[1])[1]-1.0)[2]===:out_of_table
        @test lnP_from_lnrho(tab,lnT,WittBifrostEOS.lnrho(tab,lnT,tab.Y[end])[1]+1.0)[2]===:out_of_table
        @test lnP_from_lnrho(tab,NaN,log(1e-6))[2]===:out_of_table
        # inside the table, but stopped before converging: an algorithm failure, told apart from a domain one
        lnrho=WittBifrostEOS.lnrho(tab,lnT,log(3e3))[1]
        @test lnP_from_lnrho(tab,lnT,lnrho;maxiter=1)[2]===:not_converged
        @test lnP_from_lnrho(tab,lnT,lnrho)[2]===:ok
        ws=PressureWorkspace(1,1,2); T=reshape([6000.0,6000.0],1,1,2); rho=reshape([exp(lnrho),1e-40],1,1,2)
        @test pressure_from_density!(ws,T,rho;tab,maxiter=1)==(ok=0,out_of_table=1,not_converged=1)
        @test pressure_from_density!(ws,T,rho;tab)==(ok=1,out_of_table=1,not_converged=0)
        @test ws.status[1,1,1]==FFNOInversion.THERMO_OK && isnan(ws.P[1,1,2]) && isnan(ws.P_T[1,1,2])
    end
    # plain Newton's first iterate leaves the table; the safeguarded method converges to the solution inside it
    steep,target=_steep_table()
    r,d,_=WittBifrostEOS.lnrho_dY(steep,0.5,0.3); @test !(steep.Y[1]<=0.3+(target-r)/d<=steep.Y[end])
    @test _plain_newton_lnP(steep,0.5,target)===nothing
    p,status=lnP_from_lnrho(steep,0.5,target)
    @test status===:ok && abs(p-5.5)<1e-10 && abs(WittBifrostEOS.lnrho(steep,0.5,p)[1]-target)<=1e-12
    # a guess outside the table (clamped into it) is no failure either
    p,status=lnP_from_lnrho(steep,0.5,steep.V[1,1,1,1]+1e-3); @test status===:ok && p>steep.Y[1]
end

@testset "Pressure at prescribed density: implicit derivatives, JVP and VJP" begin
    tab=WittBifrostEOS.load_table(THERMO_LTE_TABLE)
    T,_,P=_thermo_grid(tab); nz,nx,ny=size(T); width=similar(T)
    for i in eachindex(T); T[i],width[i]=_midcell(tab,T[i]); end
    rho=reshape([exp(WittBifrostEOS.lnrho(tab,log(T[i]),log(P[i]))[1]) for i in eachindex(T)],size(T))
    ws=PressureWorkspace(nz,nx,ny;density_partial=true)
    @test pressure_from_density!(ws,T,rho;tab)==(ok=nz*nx*ny,out_of_table=0,not_converged=0)
    @test maximum(abs.(log.(ws.P)./log.(P).-1))<1e-10
    Pof(t,r)=exp(lnP_from_lnrho(tab,log(t),log(r))[1])
    worst_T=0.0; worst_rho=0.0
    for i in eachindex(T)
        t=T[i]; r=rho[i]
        fdT=_richardson(s->Pof(s,r),t,min(1e-4,width[i]/8)*t); fdr=_richardson(s->Pof(t,s),r,1e-4r)
        worst_T=max(worst_T,abs(ws.P_T[i]-fdT)/abs(fdT)); worst_rho=max(worst_rho,abs(ws.P_rho[i]-fdr)/abs(fdr))
    end
    @info "implicit pressure derivatives against central differences (Richardson)" max_rel_P_T=worst_T max_rel_P_rho=worst_rho
    @test worst_T<1e-8 && worst_rho<1e-8
    # the formula in ln variables: δln P = (δln ρ − f_T δln T)/f_P
    i=17; _,_,_,fT,fP,_,_,_,_,_=WittBifrostEOS.state_d(tab,log(T[i]),log(ws.P[i]))
    @test ws.P_T[i]≈-ws.P[i]*fT/(fP*T[i]) rtol=1e-14
    @test ws.P_rho[i]≈ws.P[i]/(fP*rho[i]) rtol=1e-14
    # JVP against a directional difference, and the VJP its transpose
    dT=[sin(0.3k+x)*0.01T[k,x,y] for k in 1:nz,x in 1:nx,y in 1:ny]; dr=[cos(0.7k+x-y)*0.01rho[k,x,y] for k in 1:nz,x in 1:nx,y in 1:ny]
    dP=zeros(size(T)); pressure_jvp!(dP,ws,dT,dr)
    fd=_richardson(e->Pof(T[i]+e*dT[i],rho[i]+e*dr[i]),0.0,1e-3*min(1.0,width[i]/8/0.01))
    @test dP[i]≈fd rtol=1e-6
    Pb=[cos(1.3k+0.2x-y)/P[k,x,y] for k in 1:nz,x in 1:nx,y in 1:ny]
    Tb=zeros(size(T)); rb=zeros(size(T)); pressure_vjp!(Tb,rb,ws,Pb)
    lhs=dot(dP,Pb); rhs=dot(dT,Tb)+dot(dr,rb)
    @info "pressure JVP/VJP dot test" lhs rhs rel=abs(lhs-rhs)/abs(lhs)
    @test lhs≈rhs rtol=1e-13
    # ρ fixed: the density term drops out
    dP0=zeros(size(T)); pressure_jvp!(dP0,ws,dT); @test dP0==ws.P_T.*dT
    Tb0=zeros(size(T)); pressure_vjp!(Tb0,nothing,ws,Pb); @test dot(dP0,Pb)≈dot(dT,Tb0) rtol=1e-13
    # the VJP accumulates
    Ta=fill(0.5,size(T)); ra=fill(-0.25,size(T)); pressure_vjp!(Ta,ra,ws,Pb); @test Ta==0.5 .+ Tb && ra==-0.25 .+ rb
    @test_throws ArgumentError pressure_jvp!(dP,PressureWorkspace(nz,nx,ny),dT,dr)
    # no allocation after warm-up: the scalar kernels, the products, and none per point in the threaded solve
    @test _solve_bytes(tab,log(T[5]),log(rho[5]))==(0,0)
    @test _thermo_bytes(()->pressure_jvp!(dP,ws,dT,dr))==0
    @test _thermo_bytes(()->pressure_vjp!(Tb,rb,ws,Pb))==0
    function solve_bytes(nx,ny)
        T,rho,_=_thermo_grid(tab;nx,ny); w=PressureWorkspace(size(T)...)
        _pressure_bytes(w,T,rho,tab)
    end
    small=solve_bytes(4,4); large=solve_bytes(16,16)
    @info "pressure_from_density! bytes per call after warm-up" threads=Threads.nthreads() small_16_columns=small large_256_columns=large
    @test large-small<=0 && large<=16_384           # the threaded loop's fixed task setup only
end

@testset "χ₅₀₀ with a prescribed nₑ: partials at fixed P, no double counting" begin
    F=FFNOInversion; ext=Base.get_extension(FFNOInversion,:FFNOInversionMuspelExt)
    lte=WittBifrostEOS.load_table(THERMO_LTE_TABLE)
    mktempdir() do dir
        eos=WittmannEOS(WittBifrostEOS.build_libwitt(dir),joinpath(@__DIR__,"..","..","scripts","pf_Kurucz.input"))
        cases=Any[("Wittmann-Kurucz hydrogen, LTE table P",WittmannKuruczState(eos),lte)]
        if isfile(THERMO_NLTE_TABLE)
            nlte=WittBifrostEOS.load_table(THERMO_NLTE_TABLE;model="nlte")
            push!(cases,("NLTE table hydrogen and P",NLTEHydrogenState(nlte),nlte))
        end
        for (name,state,tab) in cases
            model=build_muspel_continuum_model(500.0;eos=state)
            # T at the middle of its EOS table cell (P and, for the NLTE state, the hydrogen come from that table; the
            # continuum's cubic B-splines are smooth); ρ from the table
            mids=[_midcell(tab,t) for t in (4600.0,5800.0,7200.0,9500.0,1.4e4)]; steps=[min(1e-5,w/8) for (_,w) in mids]
            T=reshape(first.(mids),5,1,1); P=reshape([3e4,8e3,1e3,50.0,2.0],5,1,1)
            rho=reshape([exp(WittBifrostEOS.lnrho(tab,log(T[k]),log(P[k]))[1]) for k in 1:5],5,1,1)
            ne=reshape([exp(WittBifrostEOS.state(tab,log(T[k]),log(P[k]))[2])*1.7 for k in 1:5],5,1,1)   # not the EOS's nₑ
            ws=PressureWorkspace(5,1,1); pressure_from_density!(ws,T,rho;tab)
            cw=Chi500Workspace(5,1,1;ne_partial=true); chi=zeros(5,1,1)
            @test chi500_continuum!(chi,cw,model,T,ws.P,ne)==(ok=5,out_of_range=0,hydrogen_failed=0)
            # χ is given_chi500's, bit for bit
            hi=[F.hydrogen_differential(state,T[k],ws.P[k])[1] for k in 1:5]; hp=[F.hydrogen_differential(state,T[k],ws.P[k])[4] for k in 1:5]
            @test vec(chi)==vec(F.given_chi500(T,ne,reshape(hi,5,1,1),reshape(hp,5,1,1)))
            chi_at(t,p,n)=(c=zeros(1,1,1); w=Chi500Workspace(1,1,1); chi500_continuum!(c,w,model,fill(t,1,1,1),fill(p,1,1,1),fill(n,1,1,1)); c[1])
            Pof(t,r)=exp(lnP_from_lnrho(tab,log(t),log(r))[1])
            worst=Dict(:T=>0.0,:P=>0.0,:ne=>0.0,:chain=>0.0); guard=Inf
            for k in 1:5
                t,p,n,r=T[k],ws.P[k],ne[k],rho[k]
                fdT=_richardson(s->chi_at(s,p,n),t,steps[k]*t); fdP=_richardson(s->chi_at(t,s,n),p,1e-4p); fdn=_richardson(s->chi_at(t,p,s),n,1e-4n)
                worst[:T]=max(worst[:T],abs(cw.chi_T[k]-fdT)/abs(fdT)); worst[:P]=max(worst[:P],abs(cw.chi_P[k]-fdP)/abs(fdP))
                worst[:ne]=max(worst[:ne],abs(cw.chi_ne[k]-fdn)/abs(fdn))
                # dχ/dT at fixed ρ and prescribed nₑ: the full composition χ(T, P(T, ρ), nₑ) against the backend's chain
                fd=_richardson(s->chi_at(s,Pof(s,r),n),t,steps[k]*t)
                chain=cw.chi_T[k]+cw.chi_P[k]*ws.P_T[k]
                twice=(cw.chi_T[k]+cw.chi_P[k]*ws.P_T[k])+cw.chi_P[k]*ws.P_T[k]     # P_T folded into χ_T, then applied again
                worst[:chain]=max(worst[:chain],abs(chain-fd)/abs(fd))
                guard=min(guard,abs(twice-fd)/abs(fd))
            end
            @info "χ₅₀₀ partials against central differences ($name)" max_rel_chi_T=worst[:T] max_rel_chi_P=worst[:P] max_rel_chi_ne=worst[:ne] max_rel_chain=worst[:chain] min_rel_error_if_counted_twice=guard
            @test worst[:T]<1e-7 && worst[:P]<1e-7 && worst[:ne]<1e-7
            @test worst[:chain]<1e-7
            @test guard>1e-3                       # counting the pressure term twice: 10⁴ times the tolerance
            # the range of the continuum table is checked, not clamped; outside the NLTE table there is no hydrogen
            Tbad=copy(T); Tbad[1]=1000.0; nebad=copy(ne); nebad[2]=1e30
            @test chi500_continuum!(chi,cw,model,Tbad,ws.P,nebad)==(ok=3,out_of_range=2,hydrogen_failed=0)
            @test isnan(chi[1]) && isnan(cw.chi_T[2]) && cw.status[1]==F.CHI500_OUT_OF_RANGE
            if state isa NLTEHydrogenState
                Pbad=copy(ws.P); Pbad[3]=exp(tab.Y[end]+1)
                @test chi500_continuum!(chi,cw,model,T,Pbad,ne)==(ok=4,out_of_range=0,hydrogen_failed=1)
            end
            # no allocation per point
            @test _chi_point_bytes(ext._chi500_point,model.continuum,state,ext._chi500_native(state),T[2],ws.P[2],ne[2])==0
            function chi_bytes(nx,ny)
                Tc=repeat(T,1,nx,ny); Pc=repeat(ws.P,1,nx,ny); nc=repeat(ne,1,nx,ny); c=zeros(size(Tc)); w=Chi500Workspace(size(Tc)...)
                _thermo_bytes(()->chi500_continuum!(c,w,model,Tc,Pc,nc))
            end
            small=chi_bytes(4,4); large=chi_bytes(16,16)
            @info "chi500_continuum! bytes per call after warm-up ($name)" threads=Threads.nthreads() small_16_columns=small large_256_columns=large
            @test large-small<=0 && large<=16_384
        end
        @test_throws ArgumentError chi500_continuum!(zeros(5,1,1),Chi500Workspace(5,1,1),build_muspel_continuum_model(656.0;eos=cases[1][2]),
            ones(5,1,1),ones(5,1,1),ones(5,1,1))
    end
    # the EOS-table χ₅₀₀ (experimental): its partials in the same representation
    T,rho,P=_thermo_grid(lte;nz=6,nx=2,ny=1); cw=Chi500Workspace(size(T)...;ne_partial=true); chi=zeros(size(T))
    @test chi500_table!(chi,cw,lte,T,P).ok==length(T) && all(iszero,cw.chi_ne)
    tchi(t,p)=exp(table_lnchi500(lte,log(t),log(p))[1])
    for i in (2,7,11)
        t,w=_midcell(lte,T[i]); c,cX,_,_=table_lnchi500(lte,log(t),log(P[i]))
        @test exp(c)*cX/t≈_richardson(s->tchi(s,P[i]),t,min(1e-5,w/8)*t) rtol=1e-6
        @test cw.chi_P[i]≈_richardson(s->tchi(T[i],s),P[i],1e-4P[i]) rtol=1e-6
    end
    @test table_lnchi500(lte,lte.X[1]-1,0.0)[4]===:out_of_table
end

@testset "nₑ of the EOS at (T, P): partials at fixed P, the chain at fixed ρ, χ₅₀₀ with it" begin
    F=FFNOInversion
    tables=Any[("LTE",WittBifrostEOS.load_table(THERMO_LTE_TABLE))]
    isfile(THERMO_NLTE_TABLE) && push!(tables,("NLTE",WittBifrostEOS.load_table(THERMO_NLTE_TABLE;model="nlte")))
    mktempdir() do dir
        eos=WittmannEOS(WittBifrostEOS.build_libwitt(dir),joinpath(@__DIR__,"..","..","scripts","pf_Kurucz.input"))
        for (name,tab) in tables
            state=name=="NLTE" ? NLTEHydrogenState(tab) : WittmannKuruczState(eos)
            model=build_muspel_continuum_model(500.0;eos=state)
            mids=[_midcell(tab,t) for t in (4600.0,5800.0,7200.0,9500.0,1.4e4)]; steps=[min(1e-5,w/8) for (_,w) in mids]
            T=reshape(first.(mids),5,1,1); Pin=reshape([3e4,8e3,1e3,50.0,2.0],5,1,1)
            rho=reshape([exp(WittBifrostEOS.lnrho(tab,log(T[k]),log(Pin[k]))[1]) for k in 1:5],5,1,1)
            ws=PressureWorkspace(5,1,1); pressure_from_density!(ws,T,rho;tab)
            ew=ElectronDensityWorkspace(5,1,1)
            @test electron_density_from_table!(ew,tab,T,ws.P)==(ok=5,out_of_table=0,not_converged=0)
            # nₑ is the table's field 2 (HSEMHS's nₑ at the same (T, P))
            @test vec(ew.ne)≈[exp(WittBifrostEOS.state(tab,log(T[k]),log(ws.P[k]))[2]) for k in 1:5] rtol=1e-13
            ne_at(t,p)=exp(table_lnne(tab,log(t),log(p))[1])
            Pof(t,r)=exp(lnP_from_lnrho(tab,log(t),log(r))[1])
            chi_at(t,p,n)=(c=zeros(1,1,1); w=Chi500Workspace(1,1,1); chi500_continuum!(c,w,model,fill(t,1,1,1),fill(p,1,1,1),fill(n,1,1,1)); c[1])
            cw=Chi500Workspace(5,1,1;ne_partial=true); chi=zeros(5,1,1)
            @test chi500_continuum!(chi,cw,model,T,ws.P,ew.ne).ok==5
            worst=Dict(:T=>0.0,:P=>0.0,:ne_chain=>0.0,:chi_chain=>0.0); guard=Inf
            for k in 1:5
                t,p,r=T[k],ws.P[k],rho[k]
                worst[:T]=max(worst[:T],abs(ew.ne_T[k]-_richardson(s->ne_at(s,p),t,steps[k]*t))/ew.ne[k]*t)
                worst[:P]=max(worst[:P],abs(ew.ne_P[k]-_richardson(s->ne_at(t,s),p,1e-4p))/ew.ne[k]*p)
                # dnₑ/dT at fixed ρ: nₑ(T, P(T, ρ)) against ne_T + ne_P P_T
                fd=_richardson(s->ne_at(s,Pof(s,r)),t,steps[k]*t); chain=ew.ne_T[k]+ew.ne_P[k]*ws.P_T[k]
                worst[:ne_chain]=max(worst[:ne_chain],abs(chain-fd)/abs(fd))
                # dχ/dT at fixed ρ with the EOS's nₑ: χ(T, P(T, ρ), nₑ(T, P(T, ρ))) against the backend's chain
                fdc=_richardson(s->(q=Pof(s,r); chi_at(s,q,ne_at(s,q))),t,steps[k]*t)
                dne=ew.ne_T[k]+ew.ne_P[k]*ws.P_T[k]
                chic=cw.chi_T[k]+cw.chi_P[k]*ws.P_T[k]+cw.chi_ne[k]*dne
                worst[:chi_chain]=max(worst[:chi_chain],abs(chic-fdc)/abs(fdc))
                guard=min(guard,abs(cw.chi_T[k]+cw.chi_P[k]*ws.P_T[k]-fdc)/abs(fdc))       # nₑ's dependence left out
            end
            @info "EOS nₑ partials and chains against central differences ($name)" max_rel_ne_T=worst[:T] max_rel_ne_P=worst[:P] max_rel_ne_chain=worst[:ne_chain] max_rel_chi_chain=worst[:chi_chain] min_rel_error_without_ne=guard
            @test worst[:T]<1e-7 && worst[:P]<1e-7 && worst[:ne_chain]<1e-7 && worst[:chi_chain]<1e-7
            @test guard>1e-4
            # out of the table: status and NaN, never clamped; a point without P is out of the table
            Tbad=copy(T); Tbad[1]=exp(tab.X[1]-1); Pbad=copy(ws.P); Pbad[2]=NaN
            @test electron_density_from_table!(ew,tab,Tbad,Pbad)==(ok=3,out_of_table=2,not_converged=0)
            @test isnan(ew.ne[1]) && isnan(ew.ne_P[2]) && ew.status[1]==F.THERMO_OUT_OF_TABLE
            @test table_lnne(tab,tab.X[end]+1,0.0)[4]===:out_of_table
            # no allocation per point
            function ne_bytes(nx,ny)
                Tc=repeat(T,1,nx,ny); Pc=repeat(ws.P,1,nx,ny); w=ElectronDensityWorkspace(size(Tc)...)
                _thermo_bytes(()->electron_density_from_table!(w,tab,Tc,Pc))
            end
            small=ne_bytes(4,4); large=ne_bytes(16,16)
            @info "electron_density_from_table! bytes per call after warm-up ($name)" small_16_columns=small large_256_columns=large
            @test large-small<=0 && large<=16_384
        end
    end
    @test isempty(ElectronDensityWorkspace()) && !isempty(ElectronDensityWorkspace(1,1,1))
end
