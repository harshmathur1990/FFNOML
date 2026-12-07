"""Analytic production Kurucz opacities: native forward AD of the pinned
Wittmann scalar implementation, followed by Julia forward AD of the existing
continuum, broadening, Armstrong Voigt and source-function calculations.
No atmospheric perturbations or numerical differences are used.
"""
const _KURUCZ_AD_LIBRARY=Ref{Ptr{Cvoid}}(C_NULL)
const _KURUCZ_AD_LOCK=ReentrantLock()
const _KURUCZ_AD_CONTEXTS=Dict{String,Any}()
mutable struct KuruczDifferentialContext
    handle::Ptr{Cvoid}
    pointer::Ptr{Cvoid}
end
function _kurucz_ad_library()
    lock(_KURUCZ_AD_LOCK) do
        _KURUCZ_AD_LIBRARY[]!=C_NULL && return _KURUCZ_AD_LIBRARY[]
        root=dirname(dirname(pathof(WittBifrostEOS)))
        source=read(joinpath(root,"deps","witt","witt_shim.cpp"),String)
        header=joinpath(root,"deps","witt","witt_differential.hpp")
        occursin("FIX_GASC_H2 = true",source) || error("analytic Kurucz requires the corrected Wittmann scalar source")
        firstscalar=findfirst("struct Element {",source);lastscalar=findfirst("\nint witt_ne(",source)
        firstscalar!==nothing && lastscalar!==nothing || error("unrecognized pinned Wittmann scalar source")
        scalar=replace(source[first(firstscalar):first(lastscalar)-1],r"\bdouble\b"=>"WittDifferential")
        for name in ("exp","log","log10","abs","sqrt","pow","isfinite")
            scalar=replace(scalar,"std::"*name*"("=>"witt_ad_"*name*"(")
        end
        generated=source[1:first(firstscalar)-1]*scalar*"\n} // namespace\n"*raw"""
extern "C" void* ffno_kurucz_ad_new(const char* path) {
    try { return new WittEOS(path); } catch(...) {return nullptr;}
}
extern "C" void ffno_kurucz_ad_free(void* ptr) { delete static_cast<WittEOS*>(ptr); }
extern "C" int ffno_kurucz_ad_lower(void* ptr,double t,double p,double ne,int z,int stage,
                                    double energy,double g,int given_ne,double* out) {
    try {
        const auto& e=*static_cast<WittEOS*>(ptr);
        WittDifferential T(t,1,0),P(p,0,1),N(ne);
        auto lower=given_ne ? e.kurucz_lower_population_given_ne_m3(T,P,N,z,stage,energy,g)
                            : e.kurucz_lower_population_m3(T,P,z,stage,energy,g);
        auto h=e.neutral_hydrogen_m3(T,P);
        out[0]=lower.value;out[1]=lower.dt;out[2]=lower.dp;out[3]=0;
        out[4]=h.value;out[5]=h.dt;out[6]=h.dp;
        if(given_ne) out[3]=e.kurucz_lower_population_given_ne_m3(WittDifferential(t),WittDifferential(p),
                                 WittDifferential(ne,1,0),z,stage,energy,g).dt;
        for(int i=0;i<7;++i) if(!std::isfinite(out[i])) return 2;
        return 0;
    } catch(...) {return 1;}
}
extern "C" int ffno_kurucz_ad_continuum(void* ptr,double t,double p,double* out) {
    try {
        const auto& e=*static_cast<WittEOS*>(ptr);
        WittDifferential T(t,1,0),P(p,0,1),rho,xna,ne,n[17];
        e.continuum_state_si(T,P,rho,xna,ne,n);
        WittDifferential all[20];all[0]=rho;all[1]=xna;all[2]=ne;
        for(int i=0;i<17;++i) all[i+3]=n[i];
        for(int i=0;i<20;++i) {
            if(!witt_ad_isfinite(all[i])) return 2;
            out[3*i]=all[i].value;out[3*i+1]=all[i].dt;out[3*i+2]=all[i].dp;
        }
        return 0;
    } catch(...) {return 1;}
}
"""
        digest=bytes2hex(sha256(generated*read(header,String)))
        directory=joinpath(tempdir(),"ffno-kurucz-ad-"*digest[1:20]);mkpath(directory)
        library=joinpath(directory,"libkurucz_ad."*Libdl.dlext)
        if !isfile(library)
            mktempdir(directory;prefix="build-") do stage
                input=joinpath(stage,"kurucz_ad.cpp");write(input,generated)
                output=joinpath(stage,"libkurucz_ad."*Libdl.dlext);compiler=get(ENV,"CXX","g++")
                run(`$compiler -O2 -std=c++17 -fPIC -shared -fno-fast-math -ffp-contract=off -include $header -o $output $input`)
                Base.Filesystem.rename(output,library)
            end
        end
        _KURUCZ_AD_LIBRARY[]=Libdl.dlopen(library)
    end
end
function _kurucz_ad_context(state)
    state isa NLTEKuruczState && return _kurucz_ad_context(state.wittmann)
    eos=state isa WittmannKuruczState ? state.eos : state
    path=eos.partition_functions
    lock(_KURUCZ_AD_LOCK) do
        get!(_KURUCZ_AD_CONTEXTS,path) do
            handle=_kurucz_ad_library();ptr=ccall(Libdl.dlsym(handle,:ffno_kurucz_ad_new),Ptr{Cvoid},(Cstring,),path)
            ptr==C_NULL && error("cannot initialise differentiable Kurucz EOS")
            ctx=KuruczDifferentialContext(handle,ptr)
            finalizer(ctx) do c
                c.pointer==C_NULL || ccall(Libdl.dlsym(c.handle,:ffno_kurucz_ad_free),Cvoid,(Ptr{Cvoid},),c.pointer)
                c.pointer=C_NULL
            end
            ctx
        end
    end
end
_kurucz_supported_eos(eos)=eos===nothing || eos isa Union{WittmannEOS,WittmannKuruczState,NLTEKuruczState}
function _kurucz_lower_derivatives(context,t,p,ne,line,given_ne)
    out=zeros(7)
    status=ccall(Libdl.dlsym(context.handle,:ffno_kurucz_ad_lower),Cint,
        (Ptr{Cvoid},Cdouble,Cdouble,Cdouble,Cint,Cint,Cdouble,Cdouble,Cint,Ptr{Cdouble}),
        context.pointer,t,p,ne,line.atomic_number,line.ion_stage,line.lower_energy_j,line.lower_g,given_ne ? 1 : 0,out)
    status==0 || error("analytic Kurucz populations failed at T=$t P=$p ne=$ne")
    out
end
function _kurucz_continuum_derivatives(context,t,p)
    out=zeros(3,20)
    status=ccall(Libdl.dlsym(context.handle,:ffno_kurucz_ad_continuum),Cint,
        (Ptr{Cvoid},Cdouble,Cdouble,Ptr{Cdouble}),context.pointer,t,p,out)
    status==0 || error("analytic Kurucz continuum state failed at T=$t P=$p")
    out
end

Base.atan(x::Differential)=_unary(atan,(a,_)->inv(1+a*a),x)
Base.cos(x::Differential)=_unary(cos,(a,_)->-sin(a),x)
Base.sin(x::Differential)=_unary(sin,(a,_)->cos(a),x)
Base.floor(::Type{Int},x::Differential)=floor(Int,x.value)
Base.trunc(::Type{Int},x::Differential)=trunc(Int,x.value)

"""Opacity differentials in (T, Pgas, ne, vturb, vlos), each local to depth.

The primal equations and branch choices match `_add_wittmann_kurucz!`.
The native derivatives include ionisation, partition functions and EOS closure.
"""
function _kurucz_column_differentials(model,wavelength,a,x,y)
    context=_kurucz_ad_context(model.eos);nz=size(a.temperature,1);D=Differential{5}
    chi=zeros(D,nz,length(wavelength));eta=zero(chi);nlte=model.eos isa NLTEKuruczState
    nlte && model.include_continuum && throw(ArgumentError("Kurucz NLTE state does not support a Wittmann LTE continuum"))
    for k in 1:nz
        t=_seed(a.temperature[k,x,y],Val(5),1);p=_seed(a.pgas[k,x,y],Val(5),2)
        ne=_seed(a.ne[k,x,y],Val(5),3);vt=_seed(a.vturb[k,x,y],Val(5),4);v=_seed(los_velocity(a,k,x,y),Val(5),5)
        lift(value,dt,dp,dne=0.0)=D(value,(dt,dp,dne,0.,0.))
        if model.include_continuum
            state=_kurucz_continuum_derivatives(context,t.value,p.value)
            q=[lift(state[1,j],state[2,j],state[3,j]) for j in 1:20]
            for l in eachindex(wavelength)
                extinction=100first(continuum_extinction_cm(t,wavelength[l]*1e10,q[2],q[3],q[4:20]))
                chi[k,l]+=extinction;eta[k,l]+=extinction*source_planck(wavelength[l],t)
            end
        end
        for line in model.lines
            line.atomic_number>0 || throw(ArgumentError("analytic production Kurucz requires K94 species metadata"))
            n=_kurucz_lower_derivatives(context,t.value,p.value,ne.value,line,nlte)
            lower=lift(n[1],n[2],n[3],n[4]);nh=lift(n[5],n[6],n[7])
            if nlte
                hydrogen=hydrogen_differential(model.eos.hydrogen,t.value,p.value)
                nh=lift(hydrogen[1],hydrogen[2],hydrogen[3])
            end
            a.h_neutral===nothing || (nh=D(a.h_neutral[k,x,y]))
            λ0=line.wavelength0_m;Aji=6.670e13/(λ0*1e9)^2*10^line.loggf/line.upper_g
            Bji=λ0^3/(2*_H*_C)*Aji;Bij=line.upper_g/line.lower_g*Bji
            vb=sqrt(2*_KB*t/line.atomic_mass_kg+vt^2)
            gamma=line.grad_s+line.gstark_m3_s*ne+(line.gvdwaals_m3_s+line.vdw_coefficient*t^line.vdw_exponent)*nh
            damp=gamma*λ0/(4pi*vb);upper=line.upper_g/line.lower_g*lower*exp(-(_H*_C/λ0)/(_KB*t))
            factor=_H*_C/(4pi)*Bij*line.lower_g
            for l in eachindex(wavelength)
                offset=(wavelength[l]/λ0-1)*_C/vb+v/vb
                profile=_voigt_armstrong(damp,offset)/(sqrt(pi)*vb)
                extinction=factor*(lower/line.lower_g-upper/line.upper_g)*profile
                chi[k,l]+=extinction;eta[k,l]+=extinction*source_planck(wavelength[l],t)
            end
        end
    end
    chi,eta
end
function _analytic_wittmann_jvp!(cd,ed,model,wavelength,a,d,x,y)
    chi,eta=_kurucz_column_differentials(model,wavelength,a,x,y);n=view_direction(a.grid.view)
    for k in axes(cd,1)
        tangent=(d.temperature[k,x,y],d.pgas[k,x,y],d.ne[k,x,y],d.vturb[k,x,y],
            n[1]*d.vx[k,x,y]+n[2]*d.vy[k,x,y]+n[3]*d.vz[k,x,y])
        for l in axes(cd,2),q in 1:5
            cd[k,l]+=chi[k,l].partials[q]*tangent[q];ed[k,l]+=eta[k,l].partials[q]*tangent[q]
        end
    end
    nothing
end
function _analytic_wittmann_vjp!(bar,cb,eb,model,wavelength,a,x,y)
    chi,eta=_kurucz_column_differentials(model,wavelength,a,x,y)
    for k in axes(cb,1)
        gradient=ntuple(q->sum(cb[k,l]*chi[k,l].partials[q]+eb[k,l]*eta[k,l].partials[q] for l in axes(cb,2)),5)
        bar.temperature[k,x,y]+=gradient[1];bar.pgas[k,x,y]+=gradient[2];bar.ne[k,x,y]+=gradient[3];bar.vturb[k,x,y]+=gradient[4]
        add_los_cotangent!(bar,a,k,x,y,gradient[5])
    end
    nothing
end
