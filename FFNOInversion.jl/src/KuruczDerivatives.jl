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
    lower::Ptr{Cvoid}          # ffno_kurucz_ad_lower and ffno_kurucz_ad_continuum, resolved once
    continuum::Ptr{Cvoid}
end
# the context of the last EOS: read on every column without a lock or a Dict lookup
const _KURUCZ_AD_LAST=Ref{Any}(nothing)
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
    last=_KURUCZ_AD_LAST[]
    last!==nothing && last[1]===path && return last[2]::KuruczDifferentialContext
    lock(_KURUCZ_AD_LOCK)
    try
        context=get(_KURUCZ_AD_CONTEXTS,path,nothing)
        if context===nothing
            handle=_kurucz_ad_library();ptr=ccall(Libdl.dlsym(handle,:ffno_kurucz_ad_new),Ptr{Cvoid},(Cstring,),path)
            ptr==C_NULL && error("cannot initialise differentiable Kurucz EOS")
            context=KuruczDifferentialContext(handle,ptr,Libdl.dlsym(handle,:ffno_kurucz_ad_lower),Libdl.dlsym(handle,:ffno_kurucz_ad_continuum))
            finalizer(context) do c
                c.pointer==C_NULL || ccall(Libdl.dlsym(c.handle,:ffno_kurucz_ad_free),Cvoid,(Ptr{Cvoid},),c.pointer)
                c.pointer=C_NULL
            end
            _KURUCZ_AD_CONTEXTS[path]=context
        end
        _KURUCZ_AD_LAST[]=(path,context)
        context::KuruczDifferentialContext
    finally
        unlock(_KURUCZ_AD_LOCK)
    end
end
_kurucz_supported_eos(eos)=eos===nothing || eos isa Union{WittmannEOS,WittmannKuruczState,NLTEKuruczState}
# Results on the stack: an NTuple behind a Ref passed to ccall is not heap-allocated
function _kurucz_lower_derivatives(context::KuruczDifferentialContext,t,p,ne,line,given_ne)
    out=Ref{NTuple{7,Float64}}()
    status=ccall(context.lower,Cint,(Ptr{Cvoid},Cdouble,Cdouble,Cdouble,Cint,Cint,Cdouble,Cdouble,Cint,Ref{NTuple{7,Float64}}),
        context.pointer,t,p,ne,line.atomic_number,line.ion_stage,line.lower_energy_j,line.lower_g,given_ne ? 1 : 0,out)
    status==0 || error("analytic Kurucz populations failed at T=$t P=$p ne=$ne")
    out[]
end
function _kurucz_continuum_derivatives(context::KuruczDifferentialContext,t,p)
    out=Ref{NTuple{60,Float64}}()
    status=ccall(context.continuum,Cint,(Ptr{Cvoid},Cdouble,Cdouble,Ref{NTuple{60,Float64}}),context.pointer,t,p,out)
    status==0 || error("analytic Kurucz continuum state failed at T=$t P=$p")
    out[]                       # (value, d/dT, d/dP) of rho, xna, ne and the 17 partial densities, in that order
end

Base.atan(x::Differential)=_unary(atan,(a,_)->inv(1+a*a),x)
Base.cos(x::Differential)=_unary(cos,(a,_)->-sin(a),x)
Base.sin(x::Differential)=_unary(sin,(a,_)->cos(a),x)
Base.floor(::Type{Int},x::Differential)=floor(Int,x.value)
Base.trunc(::Type{Int},x::Differential)=trunc(Int,x.value)

const _KD=Differential{5}       # (T, Pgas, ne, vturb, vlos)
@inline _kd(value,dt,dp,dne=0.0)=_KD(value,(dt,dp,dne,0.0,0.0))
@inline _kd3(s,i)=_kd(s[3i+1],s[3i+2],s[3i+3])        # the i-th (0-based) quantity of a continuum state

# What a level's opacity and emissivity differentials go to, one wavelength at a time. Sinks are immutable: the VJP
# carries its running gradient as a tuple, so the per-level loop allocates nothing.
mutable struct _KuruczJVPSink{A}     # one per column; the tangent is set level by level (no per-level allocation)
    cd::A
    ed::A
    tangent::NTuple{5,Float64}
end
@inline function _consume(s::_KuruczJVPSink,k,l,chi::_KD,eta::_KD)
    @inbounds begin
        s.cd[k,l]+=sum(chi.partials[q]*s.tangent[q] for q in 1:5);s.ed[k,l]+=sum(eta.partials[q]*s.tangent[q] for q in 1:5)
    end
    s
end
mutable struct _KuruczVJPSink{A}     # one per column; the gradient is reset per level and accumulated in place
    cb::A
    eb::A
    gradient::NTuple{5,Float64}
end
@inline function _consume(s::_KuruczVJPSink,k,l,chi::_KD,eta::_KD)
    c=@inbounds s.cb[k,l];e=@inbounds s.eb[k,l]
    s.gradient=ntuple(q->s.gradient[q]+c*chi.partials[q]+e*eta.partials[q],Val(5))
    s
end
struct _KuruczValueSink{A}          # the differentials themselves (tests)
    chi::A
    eta::A
end
@inline _consume(s::_KuruczValueSink,k,l,chi::_KD,eta::_KD)=(s.chi[k,l]+=chi;s.eta[k,l]+=eta;s)

"""Opacity and emissivity differentials of level k, in (T, Pgas, ne, vturb, vlos), passed to `sink` wavelength by
wavelength (continuum first, then each line). The primal equations and branch choices match `_add_wittmann_kurucz!`;
the native derivatives include ionisation, partition functions and EOS closure."""
# the model's fields, not the model: passing the struct re-boxed it at every level
_kurucz_level(sink,context::KuruczDifferentialContext,model,wavelength,a,k,x,y)=
    _kurucz_level(sink,context,model.lines,model.include_continuum,model.eos,wavelength,a,k,x,y)
function _kurucz_level(sink,context::KuruczDifferentialContext,lines,include_continuum::Bool,eos,wavelength,a,k,x,y)
    nlte=eos isa NLTEKuruczState
    t=_seed(a.temperature[k,x,y],Val(5),1);p=_seed(a.pgas[k,x,y],Val(5),2)
    ne=_seed(a.ne[k,x,y],Val(5),3);vt=_seed(a.vturb[k,x,y],Val(5),4);v=_seed(los_velocity(a,k,x,y),Val(5),5)
    if include_continuum
        s=_kurucz_continuum_derivatives(context,t.value,p.value)
        xna=_kd3(s,1);xne=_kd3(s,2);partial=ntuple(j->_kd3(s,j+2),Val(17))
        for l in eachindex(wavelength)
            extinction=100first(continuum_extinction_cm(t,wavelength[l]*1e10,xna,xne,partial))
            sink=_consume(sink,k,l,extinction,extinction*source_planck(wavelength[l],t))
        end
    end
    for line in lines
        line.atomic_number>0 || throw(ArgumentError("analytic production Kurucz requires K94 species metadata"))
        n=_kurucz_lower_derivatives(context,t.value,p.value,ne.value,line,nlte)
        lower=_kd(n[1],n[2],n[3],n[4])
        nh=if a.h_neutral!==nothing
            _KD(a.h_neutral[k,x,y])
        elseif nlte
            hydrogen=hydrogen_differential(eos.hydrogen,t.value,p.value);_kd(hydrogen[1],hydrogen[2],hydrogen[3])
        else
            _kd(n[5],n[6],n[7])
        end
        λ0=line.wavelength0_m;Aji=6.670e13/(λ0*1e9)^2*10^line.loggf/line.upper_g
        Bji=λ0^3/(2*_H*_C)*Aji;Bij=line.upper_g/line.lower_g*Bji
        vb=sqrt(2*_KB*t/line.atomic_mass_kg+vt^2)
        gamma=line.grad_s+line.gstark_m3_s*ne+(line.gvdwaals_m3_s+line.vdw_coefficient*t^line.vdw_exponent)*nh
        damp=gamma*λ0/(4pi*vb);upper=line.upper_g/line.lower_g*lower*exp(-(_H*_C/λ0)/(_KB*t))
        factor=_H*_C/(4pi)*Bij*line.lower_g;population=lower/line.lower_g-upper/line.upper_g
        for l in eachindex(wavelength)
            offset=(wavelength[l]/λ0-1)*_C/vb+v/vb
            extinction=factor*population*_voigt_armstrong(damp,offset)/(sqrt(pi)*vb)
            sink=_consume(sink,k,l,extinction,extinction*source_planck(wavelength[l],t))
        end
    end
    sink
end
function _kurucz_check(model)
    model.eos isa NLTEKuruczState && model.include_continuum && throw(ArgumentError("Kurucz NLTE state does not support a Wittmann LTE continuum"))
    nothing
end

"""The differentials as arrays (nz × nλ), for tests: the production JVP and VJP never build them."""
function _kurucz_column_differentials(model,wavelength,a,x,y)
    _kurucz_check(model);context=_kurucz_ad_context(model.eos);nz=size(a.temperature,1)
    sink=_KuruczValueSink(zeros(_KD,nz,length(wavelength)),zeros(_KD,nz,length(wavelength)))
    for k in 1:nz;_kurucz_level(sink,context,model,wavelength,a,k,x,y);end
    sink.chi,sink.eta
end
function _analytic_wittmann_jvp!(cd,ed,model,wavelength,a,d,x,y)
    _kurucz_check(model);context=_kurucz_ad_context(model.eos);n=view_direction(a.grid.view)
    sink=_KuruczJVPSink(cd,ed,ntuple(_->0.0,Val(5)));lines=model.lines;continuum=model.include_continuum;eos=model.eos
    for k in axes(cd,1)
        tangent=(d.temperature[k,x,y],d.pgas[k,x,y],d.ne[k,x,y],d.vturb[k,x,y],
            n[1]*d.vx[k,x,y]+n[2]*d.vy[k,x,y]+n[3]*d.vz[k,x,y])
        sink.tangent=Float64.(tangent)
        _kurucz_level(sink,context,lines,continuum,eos,wavelength,a,k,x,y)
    end
    nothing
end
function _analytic_wittmann_vjp!(bar,cb,eb,model,wavelength,a,x,y)
    _kurucz_check(model);context=_kurucz_ad_context(model.eos)
    sink=_KuruczVJPSink(cb,eb,ntuple(_->0.0,Val(5)));lines=model.lines;continuum=model.include_continuum;eos=model.eos
    for k in axes(cb,1)
        sink.gradient=ntuple(_->0.0,Val(5))
        g=_kurucz_level(sink,context,lines,continuum,eos,wavelength,a,k,x,y).gradient
        bar.temperature[k,x,y]+=g[1];bar.pgas[k,x,y]+=g[2];bar.ne[k,x,y]+=g[3];bar.vturb[k,x,y]+=g[4]
        add_los_cotangent!(bar,a,k,x,y,g[5])
    end
    nothing
end
