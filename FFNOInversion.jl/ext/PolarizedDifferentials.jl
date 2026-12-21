# Tangents and pullbacks of the polarized line terms (`add_polarized_opacity!`) of FFNO (Muspel) lines and Kurucz LTE
# lines, in dual numbers as their scalar derivatives are (MuspelDifferentials.jl, KuruczDerivatives.jl), with the field
# components along the ray's Q/U frame and the ray, (b1, b2, b3), among the variables: the `RayField` and the Zeeman
# shift are computed from them in duals. The pullbacks pair the terms' cotangent with the terms first, so each level
# and wavelength costs one dual product per term.

const _F=FFNOInversion

"""(H, F) = Re, Im erfcx(a - iv) of the Muspel lines' table (`_voigt_faraday`) as dual numbers: the interpolant's own
gradient inside the table, the exact derivative dw/dζ = 2ζw - 2/√π (ζ = a - iv) outside it. H is even in v, F odd."""
@inline function _voigt_faraday_differential(f::BoundedVoigt,a::DScalar{N},v::DScalar{N}) where N
    u=abs(v.value); s=v.value<0 ? -1.0 : 1.0
    # both branches in Float64: a variable of two types, captured by the ntuple closures below, was boxed
    H,F,Ha,Hu,Fa,Fu=if _in_table(f,a.value,u)
        map(Float64,_voigt_interpolant(f,a.value,u))
    else
        z=complex(a.value,-u); w=Muspel.erfcx(z); slope=2z*w-2/sqrt(pi)
        (real(w),imag(w),real(slope),imag(slope),imag(slope),-real(slope))
    end
    (DScalar{N}(H,ntuple(i->Ha*a.partials[i]+s*Hu*v.partials[i],Val(N))),
     DScalar{N}(s*F,ntuple(i->s*Fa*a.partials[i]+Fu*v.partials[i],Val(N))))
end
"""(H, F) of a Kurucz line (`_kurucz_profile`) as dual numbers: H by Armstrong's method, F = Im erfcx(a - iv)."""
@inline function _kurucz_profile_differential(a::DScalar{N},v::DScalar{N}) where N
    H=_F._voigt_armstrong(a,v)
    z=complex(a.value,-v.value); w=Muspel.erfcx(z); slope=2z*w-2/sqrt(pi)
    H,DScalar{N}(imag(w),ntuple(i->imag(slope)*a.partials[i]-real(slope)*v.partials[i],Val(N)))
end

"""The pairing Σ P̄ P of a level's terms at one wavelength with their cotangent `Pbar`."""
@inline function _polarized_pairing(Pbar,k,l,absorb,emit,(φI,φQ,φU,φV,ψQ,ψU,ψV))
    @inbounds absorb*(Pbar[1,k,l]*φI+Pbar[2,k,l]*φQ+Pbar[3,k,l]*φU+Pbar[4,k,l]*φV+Pbar[5,k,l]*ψQ+Pbar[6,k,l]*ψU+
        Pbar[7,k,l]*ψV)+emit*(Pbar[8,k,l]*φI+Pbar[9,k,l]*φQ+Pbar[10,k,l]*φU+Pbar[11,k,l]*φV)
end
"""Add the tangent of a level's terms at one wavelength to `Pd`: the terms' partials along `tangent`."""
@inline function _add_polarized_tangent!(Pd,k,l,absorb,emit,(φI,φQ,φU,φV,ψQ,ψU,ψV),tangent::NTuple{N,Float64}) where N
    terms=(absorb*φI,absorb*φQ,absorb*φU,absorb*φV,absorb*ψQ,absorb*ψU,absorb*ψV,emit*φI,emit*φQ,emit*φU,emit*φV)
    @inbounds for j in 1:11
        acc=0.0
        for q in 1:N; acc+=terms[j].partials[q]*tangent[q]; end
        Pd[j,k,l]+=acc
    end
    nothing
end

# ---------------------------------------------------------------------------
# FFNO (Muspel) lines
# ---------------------------------------------------------------------------

# inlined into the callers' wavelength loops, as `_prepare_cell_differential` is (a closure called through a view
# boxed its arguments otherwise)
"""A level's polarized line terms as functions of the wavelength, from the duals (T, nₑ, v_los, n_H⁰, nₗ, nᵤ in
opacity, nᵤ in emissivity, v_turb, b1, b2, b3): the opacity and emissivity per unit profile and the Zeeman profiles,
as `add_polarized_opacity!` computes them (its broadening, Doppler width, damping and shift, in Float64)."""
@inline function _prepare_polarized_differential(model,pattern,values)
    t,n,v,h,nl,nua,nue,b,b1,b2,b3=values
    line=model.line
    gamma=let g=zero(t)+line.γ.natural
        for i in eachindex(line.γ.coeff)
            g+=line.γ.coeff[i]*t^line.γ.temp_exp[i]*n^line.γ.electron_exp[i]*h^line.γ.hydrogen_exp[i]
        end
        g
    end
    width=line.λ0/299792458.0*sqrt(2*_F._KB*t/line.mass+b^2)
    energy=6.62607015e-34*299792458.0/(4pi*line.λ0*1e-9)
    field=ray_field(b1,b2,b3)
    shift=_F.LARMOR_COEFFICIENT*(line.λ0*1e-9)^2*1e9*field.B/width
    norm=energy/(sqrt(pi)*width)
    absorb=norm*(nl*line.Blu-nua*line.Bul)*1e9; emit=norm*nue*line.Aul*1e-3
    voigt=model.voigt
    @inline function terms(wavelength)
        lambda=wavelength*1e9
        a=gamma*lambda^2/(4pi*299792458.0*1e9*width)
        q=(lambda-model.center_nm+line.λ0*v/299792458.0)/width
        absorb,emit,_F.zeeman_profiles((x,y)->_voigt_faraday_differential(voigt,x,y),pattern,a,q,shift,field)
    end
end

"""A Muspel line's neutral hydrogen in column (x, y) as `add_polarized_opacity!` reads it (given, from the EOS, or the
populations' neutral levels), and the EOS's (n_H⁰, ∂T, ∂P) of each level when it comes from the EOS."""
function _polarized_neutral(model,atmosphere,x,y,work)
    state=model.neutral_hydrogen
    atmosphere.h_neutral===nothing || return @view(atmosphere.h_neutral[:,x,y]),nothing
    state===nothing && return nothing,nothing
    neutral=_line_neutral_hydrogen(state,atmosphere,x,y,work)
    # _line_neutral_hydrogen left the column's (T, P) in the workspace
    neutral,work===nothing ? nothing : FFNOInversion.column_hydrogen_differentials(state,atmosphere,x,y,work.temp,work.pgas)
end
@inline _hydrogen_derivative(state,hds,a,k,x,y)=hds===nothing ? _F.hydrogen_differential(state,a.temperature[k,x,y],a.pgas[k,x,y]) :
    hds[k]

function _F.add_polarized_opacity_jvp!(Pd,zl::ZeemanLine{<:MuspelLineOpacityModel},wavelength,a,p,d,pd,x,y,lookup,b,bd;work=nothing)
    p===nothing && throw(ArgumentError("Muspel FFNO line populations are required"))
    model=zl.model; hp=model.hydrogen_populations
    neutral,hds=_polarized_neutral(model,a,x,y,work)
    _polarized_column_tangent!(Pd,zl,model,wavelength,a,p,d,pd,x,y,hp,lookup(hp),neutral,hds,b,bd)
end
# a function barrier: `lookup` is generic and `neutral` a view, a vector or nothing; inside, every level is concrete
function _polarized_column_tangent!(Pd,zl,model,wavelength,a,p,d,pd,x,y,hp,hpd,neutral,hds,b,bd)
    n=_F.view_direction(a.grid.view); given=a.h_neutral!==nothing; state=model.neutral_hydrogen
    for k in axes(Pd,2)
        vd=n[1]*d.vx[k,x,y]+n[2]*d.vy[k,x,y]+n[3]*d.vz[k,x,y]
        if neutral===nothing
            hi=Float64(sum(@view hp[k,x,y,1:5])); hid=sum(@view hpd[k,x,y,1:5])
        elseif given
            hi=Float64(neutral[k]); hid=0.0
        else
            hi=Float64(neutral[k]); hd=_hydrogen_derivative(state,hds,a,k,x,y)
            hid=hd[2]*d.temperature[k,x,y]+hd[3]*d.pgas[k,x,y]
        end
        nl,nu,scale,capped=_limited_levels(model,p,a,k,x,y)
        sd=scale<1 ? scale*(d.rho[k,x,y]/a.rho[k,x,y]-sum(@view pd[k,x,y,:])/sum(@view p[k,x,y,:])) : 0.0
        nld=model.lower_fraction*(scale*pd[k,x,y,model.lower_level]+sd*p[k,x,y,model.lower_level])
        nud=capped ? model.line.Blu/model.line.Bul*nld :
            model.upper_fraction*(scale*pd[k,x,y,model.upper_level]+sd*p[k,x,y,model.upper_level])
        values=(a.temperature[k,x,y],a.ne[k,x,y],_F.los_velocity(a,k,x,y),hi,nl,nu,nu,a.vturb[k,x,y],b[1,k],b[2,k],b[3,k])
        dots=(d.temperature[k,x,y],d.ne[k,x,y],vd,hid,nld,nud,nud,d.vturb[k,x,y],bd[1,k],bd[2,k],bd[3,k])
        _add_level_polarized_tangent!(Pd,k,zl,model,wavelength,ntuple(i->DScalar{1}(Float64(values[i]),(Float64(dots[i]),)),Val(11)))
    end
    nothing
end
function _add_level_polarized_tangent!(Pd,k,zl,model,wavelength,values)
    terms=_prepare_polarized_differential(model,zl.pattern,values)
    for l in eachindex(wavelength)
        absorb,emit,profiles=terms(wavelength[l])
        _add_polarized_tangent!(Pd,k,l,absorb,emit,profiles,(1.0,))
    end
    nothing
end

function _F.add_polarized_opacity_vjp!(atmosphere_bar,population_bar,population_lookup,Pbar,zl::ZeemanLine{<:MuspelLineOpacityModel},
        wavelength,atmosphere,x,y,populations,b,bbar;work=nothing)
    populations===nothing && throw(ArgumentError("Muspel VJP requires line populations"))
    model=zl.model; hydrogen=model.hydrogen_populations
    neutral,hds=_polarized_neutral(model,atmosphere,x,y,work)
    _polarized_column_vjp!(atmosphere_bar,population_bar,population_lookup(hydrogen),Pbar,zl,model,wavelength,atmosphere,x,y,
        populations,hydrogen,neutral,hds,b,bbar)
end
function _polarized_column_vjp!(atmosphere_bar,population_bar,hydrogen_bar,Pbar,zl,model,wavelength,a,x,y,populations,hydrogen,
        neutral,hds,b,bbar)
    given=a.h_neutral!==nothing; state=model.neutral_hydrogen
    for k in axes(Pbar,2)
        hi=neutral===nothing ? Float64(sum(@view hydrogen[k,x,y,1:5])) : Float64(neutral[k])
        nl,nu,level_scale,capped=_limited_levels(model,populations,a,k,x,y)
        values=(a.temperature[k,x,y],a.ne[k,x,y],_F.los_velocity(a,k,x,y),hi,nl,nu,nu,a.vturb[k,x,y],b[1,k],b[2,k],b[3,k])
        g=_level_polarized_pairing(Pbar,k,zl,model,wavelength,ntuple(i->_F._seed(values[i],Val(11),i),Val(11))).partials
        atmosphere_bar.temperature[k,x,y]+=g[1]
        atmosphere_bar.ne[k,x,y]+=g[2]
        _F.add_los_cotangent!(atmosphere_bar,a,k,x,y,g[3])
        if neutral===nothing
            @views hydrogen_bar[k,x,y,1:5].+=g[4]
        elseif !given
            # n_H⁰ from the EOS at this level: its derivative in T and P joins theirs
            h=_hydrogen_derivative(state,hds,a,k,x,y)
            atmosphere_bar.temperature[k,x,y]+=g[4]*h[2]
            atmosphere_bar.pgas[k,x,y]+=g[4]*h[3]
        end
        # through _limited_levels, as the scalar pullback (add_opacity_emissivity_vjp!): at the no-inversion cap the
        # opacity terms cancel, and only the emissivity's nᵤ = r nₗ is left
        lower=g[5]; upper_opacity=g[6]; upper_emissivity=g[7]
        fl=model.lower_fraction; fu=model.upper_fraction
        raw_l=fl*populations[k,x,y,model.lower_level]; raw_u=fu*populations[k,x,y,model.upper_level]; ratio=model.line.Blu/model.line.Bul
        if capped
            population_bar[k,x,y,model.lower_level]+=level_scale*ratio*upper_emissivity*fl
            through_scale=ratio*upper_emissivity*raw_l
        else
            population_bar[k,x,y,model.lower_level]+=level_scale*lower*fl
            population_bar[k,x,y,model.upper_level]+=level_scale*(upper_opacity+upper_emissivity)*fu
            through_scale=lower*raw_l+(upper_opacity+upper_emissivity)*raw_u
        end
        if level_scale<1
            @views population_bar[k,x,y,:].-=through_scale*level_scale/sum(populations[k,x,y,:])
            a.rho===nothing || (atmosphere_bar.rho[k,x,y]+=through_scale*level_scale/a.rho[k,x,y])
        end
        atmosphere_bar.vturb[k,x,y]+=g[8]
        bbar[1,k]+=g[9]; bbar[2,k]+=g[10]; bbar[3,k]+=g[11]
    end
    nothing
end
function _level_polarized_pairing(Pbar,k,zl,model,wavelength,values)
    terms=_prepare_polarized_differential(model,zl.pattern,values)
    # a loop from the first term, not sum over a generator (which was heap-allocated with its closure)
    first_l=firstindex(wavelength)
    absorb,emit,profiles=terms(wavelength[first_l]); total=_polarized_pairing(Pbar,k,first_l,absorb,emit,profiles)
    for l in first_l+1:lastindex(wavelength)
        absorb,emit,profiles=terms(wavelength[l]); total+=_polarized_pairing(Pbar,k,l,absorb,emit,profiles)
    end
    total
end

# ---------------------------------------------------------------------------
# Kurucz LTE lines
# ---------------------------------------------------------------------------

const _KP=DScalar{8}        # (T, Pgas, nₑ, v_turb, v_los, b1, b2, b3): the scalar Kurucz seeds and the field's
@inline _kp(value,dt,dp,dne=0.0)=_KP(value,(dt,dp,dne,0.0,0.0,0.0,0.0,0.0))

# What a level's terms go to, wavelength by wavelength: immutable, one per level (the pullback's carries its running
# gradient, `_consume_polarized` returns the next), so nothing is allocated
struct _PolarizedJVPSink{A}
    Pd::A
    tangent::NTuple{8,Float64}
end
@inline _consume_polarized(s::_PolarizedJVPSink,k,l,absorb,emit,profiles)=
    (_add_polarized_tangent!(s.Pd,k,l,absorb,emit,profiles,s.tangent); s)
struct _PolarizedVJPSink{A}
    Pbar::A
    gradient::NTuple{8,Float64}
end
@inline function _consume_polarized(s::_PolarizedVJPSink,k,l,absorb,emit,profiles)
    g=_polarized_pairing(s.Pbar,k,l,absorb,emit,profiles).partials
    _PolarizedVJPSink(s.Pbar,ntuple(q->s.gradient[q]+g[q],Val(8)))
end

"""The polarized terms of level k of Kurucz `lines` (with their Zeeman `patterns`) as dual numbers in (T, Pgas, nₑ,
v_turb, v_los, b1, b2, b3), passed to `sink` wavelength by wavelength: `add_polarized_opacity!`'s equations, with the
lower level's native derivatives (`_kurucz_level`)."""
function _kurucz_polarized_level(sink,context,lines,patterns,eos,wavelength,a,k,x,y,b)
    nlte=eos isa _F.NLTEKuruczState; c=299792458.0; hP=6.62607015e-34; kb=1.380649e-23
    t=_F._seed(a.temperature[k,x,y],Val(8),1); p=_F._seed(a.pgas[k,x,y],Val(8),2)
    ne=_F._seed(a.ne[k,x,y],Val(8),3); vt=_F._seed(a.vturb[k,x,y],Val(8),4); v=_F._seed(_F.los_velocity(a,k,x,y),Val(8),5)
    field=ray_field(_F._seed(b[1,k],Val(8),6),_F._seed(b[2,k],Val(8),7),_F._seed(b[3,k],Val(8),8))
    for i in eachindex(lines)
        line=lines[i]; pattern=patterns[i]
        n=_F._kurucz_lower_derivatives(context,t.value,p.value,ne.value,line,nlte)
        lower=_kp(n[1],n[2],n[3],n[4])
        nh=if a.h_neutral!==nothing
            _KP(a.h_neutral[k,x,y])
        elseif nlte
            hydrogen=_F.hydrogen_differential(eos.hydrogen,t.value,p.value); _kp(hydrogen[1],hydrogen[2],hydrogen[3])
        else
            _kp(n[5],n[6],n[7])
        end
        λ0=line.wavelength0_m; Aji=6.670e13/(λ0*1e9)^2*10^line.loggf/line.upper_g
        Bji=λ0^3/(2*hP*c)*Aji; Bij=line.upper_g/line.lower_g*Bji
        vb=sqrt(2*kb*t/line.atomic_mass_kg+vt^2)
        gamma=line.grad_s+line.gstark_m3_s*ne+(line.gvdwaals_m3_s+line.vdw_coefficient*t^line.vdw_exponent)*nh
        damp=gamma*λ0/(4pi*vb)
        nu=line.upper_g/line.lower_g*lower*exp(-(hP*c/λ0)/(kb*t))
        absorb=hP*c/(4pi)*Bij*line.lower_g*(lower/line.lower_g-nu/line.upper_g)/(sqrt(pi)*vb)
        shift=_F.LARMOR_COEFFICIENT*λ0*c*field.B/vb
        for l in eachindex(wavelength)
            offset=(wavelength[l]/λ0-1)*c/vb+v/vb
            sink=_consume_polarized(sink,k,l,absorb,absorb*_F.source_planck(wavelength[l],t),
                _F.zeeman_profiles(_kurucz_profile_differential,pattern,damp,offset,shift,field))
        end
    end
    sink
end
function _kurucz_polarized_check(model)
    model.eos===nothing && throw(ArgumentError("polarized Kurucz lines need the Wittmann EOS"))
    model.include_continuum && throw(ArgumentError("a polarized line takes the region's continuum, not its own"))
    nothing
end

function _F.add_polarized_opacity_jvp!(Pd,zl::ZeemanLine{<:KuruczLTEModel},wavelength,a,p,d,pd,x,y,lookup,b,bd;work=nothing)
    model=zl.model; _kurucz_polarized_check(model); context=_F._kurucz_ad_context(model.eos); n=_F.view_direction(a.grid.view)
    for k in axes(Pd,2)
        sink=_PolarizedJVPSink(Pd,(Float64(d.temperature[k,x,y]),Float64(d.pgas[k,x,y]),Float64(d.ne[k,x,y]),Float64(d.vturb[k,x,y]),
            Float64(n[1]*d.vx[k,x,y]+n[2]*d.vy[k,x,y]+n[3]*d.vz[k,x,y]),Float64(bd[1,k]),Float64(bd[2,k]),Float64(bd[3,k])))
        _kurucz_polarized_level(sink,context,model.lines,zl.pattern,model.eos,wavelength,a,k,x,y,b)
    end
    nothing
end
function _F.add_polarized_opacity_vjp!(bar,population_bar,population_lookup,Pbar,zl::ZeemanLine{<:KuruczLTEModel},wavelength,a,x,y,
        populations,b,bbar;work=nothing)
    model=zl.model; _kurucz_polarized_check(model); context=_F._kurucz_ad_context(model.eos)
    for k in axes(Pbar,2)
        g=_kurucz_polarized_level(_PolarizedVJPSink(Pbar,ntuple(_->0.0,Val(8))),context,model.lines,zl.pattern,model.eos,
            wavelength,a,k,x,y,b).gradient
        bar.temperature[k,x,y]+=g[1]; bar.pgas[k,x,y]+=g[2]; bar.ne[k,x,y]+=g[3]; bar.vturb[k,x,y]+=g[4]
        _F.add_los_cotangent!(bar,a,k,x,y,g[5])
        bbar[1,k]+=g[6]; bbar[2,k]+=g[7]; bbar[3,k]+=g[8]
    end
    nothing
end
