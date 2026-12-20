const DScalar=FFNOInversion.Differential

@inline function _interpolant_differential(itp,x::DScalar{N},y::DScalar{N}) where N
    gradient=Muspel.Interpolations.gradient(itp,x.value,y.value)
    DScalar{N}(Float64(itp(x.value,y.value)),ntuple(i->real(gradient[1])*x.partials[i]+real(gradient[2])*y.partials[i],Val(N)))
end
@inline function _interpolant_differential(itp,x::DScalar{N}) where N
    slope=only(Muspel.Interpolations.gradient(itp,x.value))
    DScalar{N}(Float64(itp(x.value)),ntuple(i->real(slope)*x.partials[i],Val(N)))
end
# inlined, with _prepare_cell_differential and _cell_pairing_differential: compiled as calls on some MPI ranks (which
# ones depends on what each compiled before) they boxed their arguments, the continuum interpolants and the closure
# once per cell and level
@inline function _continuum_differential(itp::Muspel.ExtinctionItpNLTE,t,ne,hi,hp)
    lt=log10(t); ln=log10(ne)
    atoms=_interpolant_differential(itp.σ_atoms,lt,ln)
    hm=_interpolant_differential(itp.σ_hminus,lt)
    ff=_interpolant_differential(itp.σ_h_ff,lt)
    h2=_interpolant_differential(itp.σ_h2plus,lt)
    rayleigh=Muspel.ustrip(Muspel.σ_rayleigh_h(itp.λ*Muspel.u"nm"))
    atoms*(hi+hp)+hm*ne*hi+ff*ne*hp+h2*hp*hi+rayleigh*hi+Muspel.σ_THOMSON*ne
end
# inlined: the closure in _prepare_cell_differential lives on the stack, and passing the model it holds (an immutable
# struct with arrays inside) to a call that is not inlined boxes the model and the closure at every wavelength. The
# compiler inlined this for H-alpha but not for Ca II 8542: 840 bytes per wavelength and cell, 8 GiB and a third of the
# time in GC per residual JVP on a 21 x 21 crop.
@inline function _voigt_real_differential(model,a::DScalar{N},v::DScalar{N}) where N
    u=abs(v); f=model.voigt
    if f.a_min<=a.value<=f.a_max && u.value<=f.v_max
        value=_voigt_table(f,a.value,u.value)
        gradient=_voigt_table_gradient(f,a.value,u.value)
        return DScalar{N}(value,ntuple(i->gradient[1]*a.partials[i]+gradient[2]*u.partials[i],Val(N)))
    end
    z=complex(a.value,-u.value); w=Muspel.erfcx(z); slope=2z*w-2/sqrt(pi)
    DScalar{N}(real(w),ntuple(i->real(slope)*a.partials[i]+imag(slope)*u.partials[i],Val(N)))
end
@inline function _prepare_cell_differential(model,values)
    t,n,v,h,p,u,l,b=values
    line=model.line
    alpha=model.include_continuum ? _continuum_differential(model.continuum,t,n,h,p) : zero(t)
    source=model.include_continuum ? FFNOInversion.source_planck(line.λ0*1e-9,t) : zero(t)
    # assigned once: a variable the closure below captures after reassigning it is boxed, and every wavelength's
    # arithmetic on it then dispatches at run time and allocates (about half the synthesis VJP time went to GC)
    gamma=let g=zero(t)+line.γ.natural
        for i in eachindex(line.γ.coeff)
            g+=line.γ.coeff[i]*t^line.γ.temp_exp[i]*n^line.γ.electron_exp[i]*h^line.γ.hydrogen_exp[i]
        end
        g
    end
    width=line.λ0/299792458.0*sqrt(2*FFNOInversion._KB*t/line.mass+b^2)
    energy=6.62607015e-34*299792458.0/(4pi*line.λ0*1e-9)
    # inlined into each caller's wavelength loop: called through a view-indexed loop (the production JVP writes into
    # views of the workspace) the compiler stopped inlining it, and every call boxed its argument, result and this
    # closure (about 1.2 kB per wavelength and cell; matrices: none)
    @inline function opacity(wavelength)
        lambda=wavelength*1e9
        a=gamma*lambda^2/(4pi*299792458.0*1e9*width)
        q=(lambda-model.center_nm+line.λ0*v/299792458.0)/width
        factor=energy*_voigt_real_differential(model,a,q)/(sqrt(pi)*width)
        factor*(l*line.Blu-u*line.Bul)*1e9+alpha,factor*u*line.Aul*1e-3+alpha*source
    end
end
@inline function _cell_pairing_differential(model,wavelength,cb,eb,temp,ne,vz,hi,hp,nu,nl,vturb)
    values=(temp,ne,vz,hi,hp,nu,nl,vturb)
    opacity=_prepare_cell_differential(model,ntuple(i->FFNOInversion._seed(values[i],Val(8),i),Val(8)))
    # a loop, not sum over a generator: the generator, holding the closure, was heap-allocated at every level.
    # Summed in the same order from the first term, as sum does, so the result is unchanged.
    first_k,last_k=firstindex(wavelength),lastindex(wavelength)
    c,e=opacity(wavelength[first_k]); total=cb[first_k]*c+eb[first_k]*e
    for k in first_k+1:last_k
        c,e=opacity(wavelength[k]); total+=cb[k]*c+eb[k]*e
    end
    total
end

# a function barrier, as _cell_pairing_differential is for the VJP: built inside the long loop above, the closure was
# heap-allocated and every wavelength's call boxed a copy of the model it holds (half the synthesis JVP time was GC)
function _add_cell_tangent!(cd,ed,k,model,wavelength,values)
    opacity=_prepare_cell_differential(model,values)
    for l in eachindex(wavelength)
        c,e=opacity(wavelength[l]);cd[k,l]+=only(c.partials);ed[k,l]+=only(e.partials)
    end
    nothing
end

function FFNOInversion.add_opacity_emissivity_jvp!(cd,ed,model::MuspelContinuumModel,wavelength,a,p,d,pd,x,y,lookup;work=nothing)
    a.h_neutral===nothing || throw(ArgumentError("analytic continuum tangent requires EOS hydrogen"))
    hdiff=work===nothing ? nothing : FFNOInversion.column_hydrogen_differentials(model.eos,a,x,y,_column_tp(a,x,y,work)...)
    for k in axes(cd,1)
        t=Float64(a.temperature[k,x,y]);pressure=Float64(a.pgas[k,x,y]);ne=Float64(a.ne[k,x,y])
        hydrogen=hdiff===nothing ? FFNOInversion.hydrogen_differential(model.eos,t,pressure) : hdiff[k]
        dt=d.temperature[k,x,y];dp=d.pgas[k,x,y]
        td=DScalar{1}(t,(dt,));nd=DScalar{1}(ne,(d.ne[k,x,y],))
        hi=DScalar{1}(hydrogen[1],(hydrogen[2]*dt+hydrogen[3]*dp,))
        hp=DScalar{1}(hydrogen[4],(hydrogen[5]*dt+hydrogen[6]*dp,))
        alpha=_continuum_differential(model.continuum,td,nd,hi,hp)
        for l in eachindex(wavelength)
            emiss=alpha*FFNOInversion.source_planck(wavelength[l],td)
            cd[k,l]+=only(alpha.partials);ed[k,l]+=only(emiss.partials)
        end
    end
    nothing
end

function FFNOInversion.add_opacity_emissivity_jvp!(cd,ed,model::MuspelLineOpacityModel,wavelength,a,p,d,pd,x,y,lookup;work=nothing)
    hp=model.hydrogen_populations;hpd=lookup(hp)
    state=model.neutral_hydrogen
    neutral=state===nothing ? nothing : _line_neutral_hydrogen(state,a,x,y,work)
    # _line_neutral_hydrogen left the column's (T, P) in the workspace
    hds=state===nothing || work===nothing ? nothing : FFNOInversion.column_hydrogen_differentials(state,a,x,y,work.temp,work.pgas)
    _line_column_tangent!(cd,ed,model,wavelength,a,p,d,pd,x,y,hp,hpd,state,neutral,hds)
end
# a function barrier: `lookup` is generic, so `hpd` is only known here; inside, every level is concrete (no boxing)
function _line_column_tangent!(cd,ed,model,wavelength,a,p,d,pd,x,y,hp,hpd,state,neutral,hds)
    for k in axes(cd,1)
        t=Float32(a.temperature[k,x,y]);ne=Float32(a.ne[k,x,y]);v=Float32(FFNOInversion.los_velocity(a,k,x,y))
        n=FFNOInversion.view_direction(a.grid.view)
        vd=n[1]*d.vx[k,x,y]+n[2]*d.vy[k,x,y]+n[3]*d.vz[k,x,y]
        if state===nothing
            hi=Float32(sum(@view hp[k,x,y,1:5]));hid=sum(@view hpd[k,x,y,1:5])
        else
            hi=Float32(neutral[k])
            hd=hds===nothing ? FFNOInversion.hydrogen_differential(state,a.temperature[k,x,y],a.pgas[k,x,y]) : hds[k]
            hid=hd[2]*d.temperature[k,x,y]+hd[3]*d.pgas[k,x,y]
        end
        proton=Float32(hp[k,x,y,6]);protond=hpd[k,x,y,6]
        nl,nu,scale,capped=_limited_levels(model,p,a,k,x,y)
        sd=scale<1 ? scale*(d.rho[k,x,y]/a.rho[k,x,y]-sum(@view pd[k,x,y,:])/sum(@view p[k,x,y,:])) : 0.0
        nld=model.lower_fraction*(scale*pd[k,x,y,model.lower_level]+sd*p[k,x,y,model.lower_level])
        nud=capped ? model.line.Blu/model.line.Bul*nld :
            model.upper_fraction*(scale*pd[k,x,y,model.upper_level]+sd*p[k,x,y,model.upper_level])
        values=(t,ne,v,hi,proton,Float32(nu),Float32(nl),Float32(a.vturb[k,x,y]))
        dots=(d.temperature[k,x,y],d.ne[k,x,y],vd,hid,protond,nud,nld,d.vturb[k,x,y])
        _add_cell_tangent!(cd,ed,k,model,wavelength,ntuple(i->DScalar{1}(Float64(values[i]),(Float64(dots[i]),)),8))
    end
    nothing
end
