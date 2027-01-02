# ---------------------------------------------------------------------------------------------------------------------
# Thermodynamics at a prescribed density: P(T, ρ) from an HSEMHS (WittBifrostEOS) table, which gives ln ρ = f(ln T, ln P),
# with its implicit derivatives, and χ₅₀₀ with its partials at fixed P.
#
# The inverse is safeguarded Newton in ln P on the table's ln P range: Newton steps that leave the current bracket (or the
# table) are replaced by a regula falsi or bisection step, so an intermediate iterate outside the table never rejects a
# solution inside it. Each solve has a status:
#   :ok              converged: the Newton step and the residual in ln ρ are below their tolerances, ∂ln ρ/∂ln P > 0
#   :out_of_table    no solution in the table: ln T outside its range, or ln ρ outside the range f(ln T, ·) spans over the
#                    table's ln P range
#   :not_converged   the solution is in the table but was not reached (iteration limit, ∂ln ρ/∂ln P ≤ 0 at the end, or
#                    a table value that is not finite): an algorithm failure, not a domain one
#
# The derivatives are those of the converged solution of f(ln T, ln P) = ln ρ (implicit function theorem), never of the
# iterations: δln P = (δln ρ − f_T δln T)/f_P, f_T = ∂ln ρ/∂ln T|P, f_P = ∂ln ρ/∂ln P|T. In linear variables
#   P_T = ∂P/∂T|ρ = −P f_T/(f_P T),      P_ρ = ∂P/∂ρ|T = P/(f_P ρ).
# ---------------------------------------------------------------------------------------------------------------------

const THERMO_OK=0x00
const THERMO_OUT_OF_TABLE=0x01
const THERMO_NOT_CONVERGED=0x02
const _THERMO_STATUS=(:ok,:out_of_table,:not_converged)
_thermo_status(code::UInt8)=_THERMO_STATUS[code+1]

"""(ln ρ, ∂ln ρ/∂ln T, ∂ln ρ/∂ln P) of the table interpolant at (X, Y) (inside the table): field 1 of `state_d`."""
@inline function _table_lnrho_d(tab::WittBifrostEOS.EOSTable,X::Float64,Y::Float64)
    p,q,t,s,hX,hY=WittBifrostEOS.locate(tab,X,Y)
    WittBifrostEOS.hermite_d(tab,1,p,q,t,s,hX,hY)
end

"""
The safeguarded inverse of one point: (ln P, status code, f_T, f_P) at the solution. The first guess is the ideal gas of
the table's mass per H (`ln ρ + ln(k T/m_H)`, clamped into the table), the iterates Newton's while each stays inside the
bracket [lo, hi] (initially the table's ln P range, narrowed by the sign of every residual). A Newton step outside it, or
from a point with f_P ≤ 0, is replaced by regula falsi on the bracket (bisection when that point falls in the outer tenths);
the residuals at the table's ends are evaluated only then, and tell whether the solution lies outside the table.
Convergence: a Newton step below `tol`, or a bracket narrower than `tol`, and |f − ln ρ| ≤ `residual_tol` with f_P > 0 at
the returned point. Inside the bracket the iterates, and the result, are those of plain Newton.
"""
@inline function _lnP_solve(tab::WittBifrostEOS.EOSTable,lnT::Float64,lnrho::Float64,maxiter::Int,tol::Float64,residual_tol::Float64)
    X=tab.X; Y=tab.Y
    (isfinite(lnT) && isfinite(lnrho) && X[1]<=lnT<=X[end]) || return NaN,THERMO_OUT_OF_TABLE,NaN,NaN
    lo=Y[1]; hi=Y[end]; glo=NaN; ghi=NaN           # bracket, and g = ln ρ − f at its ends (NaN: not evaluated)
    x=lnrho+log(1.380649e-23*exp(lnT)/tab.mass_per_H)
    x=x<lo ? lo : x>hi ? hi : x
    for _ in 1:maxiter
        r,d,_=WittBifrostEOS.lnrho_dY(tab,lnT,x)
        (isfinite(r) && isfinite(d)) || return x,THERMO_NOT_CONVERGED,NaN,NaN
        g=lnrho-r
        g>0 ? (lo=x; glo=g) : g<0 ? (hi=x; ghi=g) : (return _lnP_finish(tab,lnT,lnrho,x,residual_tol))
        if d>0
            step=g/d; next=x+step
            if lo<=next<=hi
                abs(step)<tol && return _lnP_finish(tab,lnT,lnrho,next,residual_tol)
                x=next; continue
            end
        end
        # a safeguarded step: the residuals at the table's ends (once), which also place a solution outside the table
        if isnan(glo)
            glo=lnrho-WittBifrostEOS.lnrho_dY(tab,lnT,lo)[1]
            isfinite(glo) || return x,THERMO_NOT_CONVERGED,NaN,NaN
            glo<0 && return NaN,THERMO_OUT_OF_TABLE,NaN,NaN        # ρ below the table's lowest-P density at this T
            glo==0 && return _lnP_finish(tab,lnT,lnrho,lo,residual_tol)
        end
        if isnan(ghi)
            ghi=lnrho-WittBifrostEOS.lnrho_dY(tab,lnT,hi)[1]
            isfinite(ghi) || return x,THERMO_NOT_CONVERGED,NaN,NaN
            ghi>0 && return NaN,THERMO_OUT_OF_TABLE,NaN,NaN        # ρ above the table's highest-P density at this T
            ghi==0 && return _lnP_finish(tab,lnT,lnrho,hi,residual_tol)
        end
        width=hi-lo
        width<tol && return _lnP_finish(tab,lnT,lnrho,lo+width/2,residual_tol)
        next=lo+glo*width/(glo-ghi)
        (lo+0.1width<=next<=hi-0.1width) || (next=lo+width/2)
        x=next
    end
    x,THERMO_NOT_CONVERGED,NaN,NaN
end
@inline function _lnP_finish(tab,lnT,lnrho,x,residual_tol)
    x=clamp(x,tab.Y[1],tab.Y[end])
    r,rX,rY=_table_lnrho_d(tab,lnT,x)
    (isfinite(rX) && isfinite(rY) && rY>0 && abs(r-lnrho)<=residual_tol) || return x,THERMO_NOT_CONVERGED,NaN,NaN
    x,THERMO_OK,rX,rY
end

"""
    lnP_from_lnrho(tab, lnT, lnrho; maxiter=50, tol=1e-12, residual_tol=1e-9) -> (lnP, status)

ln P [Pa] at which the EOS table `tab` (a WittBifrostEOS `EOSTable`, LTE or NLTE) gives ln ρ [kg m⁻³] = `lnrho` at
ln T = `lnT`, and its status (`:ok`, `:out_of_table`, `:not_converged`; see the file header). Safeguarded Newton,
bracketed in the table's ln P range (`_lnP_solve`). With `Differential` arguments the result carries the implicit
derivative δln P = (δln ρ − f_T δln T)/f_P of the converged solution; the iterations are not differentiated.
"""
lnP_from_lnrho(tab::WittBifrostEOS.EOSTable,lnT::Real,lnrho::Real;maxiter::Integer=50,tol::Real=1e-12,residual_tol::Real=1e-9)=
    ((x,code,_,_)=_lnP_solve(tab,Float64(lnT),Float64(lnrho),Int(maxiter),Float64(tol),Float64(residual_tol)); (x,_thermo_status(code)))
function lnP_from_lnrho(tab::WittBifrostEOS.EOSTable,lnT::Differential{N},lnrho::Differential{N};maxiter::Integer=50,tol::Real=1e-12,
        residual_tol::Real=1e-9) where N
    x,code,rx,ry=_lnP_solve(tab,lnT.value,lnrho.value,Int(maxiter),Float64(tol),Float64(residual_tol))
    code==THERMO_OK || return Differential{N}(NaN),_thermo_status(code)
    Differential{N}(x,ntuple(i->(lnrho.partials[i]-rx*lnT.partials[i])/ry,Val(N))),:ok
end

"""
    PressureWorkspace(nz, nx, ny; density_partial=false)

P(T, ρ) of one rank's tile and its partials, allocated once and overwritten by every `pressure_from_density!`:
`P` [Pa], `P_T` = ∂P/∂T|ρ [Pa K⁻¹], `P_rho` = ∂P/∂ρ|T [Pa m³ kg⁻¹] (with `density_partial`, otherwise empty) and the
status code of every point (`THERMO_OK`, `THERMO_OUT_OF_TABLE`, `THERMO_NOT_CONVERGED`). Points that are not `:ok` hold NaN.
Persistent memory: 17 bytes per point, 25 with `P_rho`. No scratch is shared between threads: each point is written by
the one task that solves it.
"""
struct PressureWorkspace
    P::Array{Float64,3}
    P_T::Array{Float64,3}
    P_rho::Array{Float64,3}
    status::Array{UInt8,3}
end
PressureWorkspace(nz::Integer,nx::Integer,ny::Integer;density_partial::Bool=false)=PressureWorkspace(fill(NaN,nz,nx,ny),fill(NaN,nz,nx,ny),
    density_partial ? fill(NaN,nz,nx,ny) : zeros(0,0,0),fill(THERMO_NOT_CONVERGED,nz,nx,ny))
has_density_partial(ws::PressureWorkspace)=size(ws.P_rho)==size(ws.P)

"""P, P_T and P_ρ at one point (T [K], ρ [kg m⁻³]) and the status code; NaN unless `:ok`."""
@inline function _pressure_point(tab,T::Float64,rho::Float64,maxiter,tol,residual_tol)
    (T>0 && rho>0) || return NaN,NaN,NaN,THERMO_OUT_OF_TABLE
    lnP,code,rX,rY=_lnP_solve(tab,log(T),log(rho),maxiter,tol,residual_tol)
    code==THERMO_OK || return NaN,NaN,NaN,code
    P=exp(lnP)
    P,-P*rX/(rY*T),P/(rY*rho),code
end

function _pressure_column!(ws,T,rho,tab,x,y,maxiter,tol,residual_tol,density)
    @inbounds for k in axes(ws.P,1)
        P,PT,Prho,code=_pressure_point(tab,Float64(T[k,x,y]),Float64(rho[k,x,y]),maxiter,tol,residual_tol)
        ws.P[k,x,y]=P; ws.P_T[k,x,y]=PT; ws.status[k,x,y]=code
        density && (ws.P_rho[k,x,y]=Prho)
    end
    nothing
end

"""Points of each status in `codes`: (ok, out_of_table, not_converged)."""
function _thermo_counts(codes)
    ok=0; out=0; failed=0
    @inbounds for c in codes
        ok+=c==THERMO_OK; out+=c==THERMO_OUT_OF_TABLE; failed+=c==THERMO_NOT_CONVERGED
    end
    (ok=ok,out_of_table=out,not_converged=failed)
end

"""
    pressure_from_density!(ws, T, ρ; tab, maxiter=50, tol=1e-12, residual_tol=1e-9) -> (ok, out_of_table, not_converged)

P(T, ρ) and its partials at every point of the (nz, nx, ny) arrays `T` [K] and `ρ` [kg m⁻³] into the `PressureWorkspace`
`ws`, by `lnP_from_lnrho` on the EOS table `tab`, threaded over columns. Returns the number of points of each status; a
caller treats any point that is not `:ok` as a failed reconstruction (`ws.status` says where). No allocation per point.
"""
function pressure_from_density!(ws::PressureWorkspace,T::AbstractArray{<:Real,3},rho::AbstractArray{<:Real,3};
        tab::WittBifrostEOS.EOSTable,maxiter::Integer=50,tol::Real=1e-12,residual_tol::Real=1e-9)
    size(T)==size(rho)==size(ws.P) || throw(DimensionMismatch("T $(size(T)), ρ $(size(rho)) and the pressure workspace $(size(ws.P))"))
    _,nx,ny=size(ws.P); n=nx*ny; it=Int(maxiter); tl=Float64(tol); rt=Float64(residual_tol); density=has_density_partial(ws)
    if Threads.nthreads()==1 || n==1
        for c in 1:n; _pressure_column!(ws,T,rho,tab,(c-1)%nx+1,(c-1)÷nx+1,it,tl,rt,density); end
    else
        Threads.@threads :static for c in 1:n
            _pressure_column!(ws,T,rho,tab,(c-1)%nx+1,(c-1)÷nx+1,it,tl,rt,density)
        end
    end
    _thermo_counts(ws.status)
end

"""
    pressure_jvp!(dP, ws, dT, dρ=nothing) -> dP

Tangent of P(T, ρ) at the state of the last `pressure_from_density!`: dP = P_T dT + P_ρ dρ, which is
δln P = (δln ρ − f_T δln T)/f_P exactly (`dρ = nothing`: ρ fixed). Overwrites `dP`.
"""
function pressure_jvp!(dP::AbstractArray{<:Real,3},ws::PressureWorkspace,dT::AbstractArray{<:Real,3},drho=nothing)
    size(dP)==size(dT)==size(ws.P) || throw(DimensionMismatch("pressure tangent $(size(dP)), δT $(size(dT)), workspace $(size(ws.P))"))
    if drho===nothing
        @inbounds for i in eachindex(dP,dT); dP[i]=ws.P_T[i]*dT[i]; end
    else
        has_density_partial(ws) || throw(ArgumentError("a density tangent needs a PressureWorkspace with density_partial = true"))
        size(drho)==size(dP) || throw(DimensionMismatch("δρ $(size(drho)), pressure tangent $(size(dP))"))
        @inbounds for i in eachindex(dP,dT,drho); dP[i]=ws.P_T[i]*dT[i]+ws.P_rho[i]*drho[i]; end
    end
    dP
end

"""
    pressure_vjp!(T_bar, ρ_bar, ws, P_bar) -> T_bar

Transpose of `pressure_jvp!`: T̄ += P_T P̄ and, unless `ρ_bar` is `nothing`, ρ̄ += P_ρ P̄ (accumulated, as the equilibrium
adjoints accumulate into an `AtmosphereCotangent`).
"""
function pressure_vjp!(T_bar::AbstractArray{<:Real,3},rho_bar,ws::PressureWorkspace,P_bar::AbstractArray{<:Real,3})
    size(T_bar)==size(P_bar)==size(ws.P) || throw(DimensionMismatch("T̄ $(size(T_bar)), P̄ $(size(P_bar)), workspace $(size(ws.P))"))
    if rho_bar===nothing
        @inbounds for i in eachindex(T_bar,P_bar); T_bar[i]+=ws.P_T[i]*P_bar[i]; end
    else
        has_density_partial(ws) || throw(ArgumentError("a density cotangent needs a PressureWorkspace with density_partial = true"))
        size(rho_bar)==size(P_bar) || throw(DimensionMismatch("ρ̄ $(size(rho_bar)), P̄ $(size(P_bar))"))
        @inbounds for i in eachindex(T_bar,P_bar,rho_bar); T_bar[i]+=ws.P_T[i]*P_bar[i]; rho_bar[i]+=ws.P_rho[i]*P_bar[i]; end
    end
    T_bar
end

# ---------------------------------------------------------------------------------------------------------------------
# nₑ from the EOS: the table's ln nₑ(ln T, ln P) (field 2, the same interpolant HSEMHS's equilibrium writes) at the P of
# `pressure_from_density!`. Partials at FIXED P, as χ₅₀₀'s below:
#   ne_T = ∂nₑ/∂T|P = nₑ e_X/T,     ne_P = ∂nₑ/∂P|T = nₑ e_Y/P,
# so the tangent is δnₑ = ne_T δT + ne_P δP with δP = P_T δT + P_ρ δρ, and the adjoint P̄ += ne_P n̄ₑ, T̄ += ne_T n̄ₑ: the
# pressure dependence enters once, through P_T (and P_ρ).
# ---------------------------------------------------------------------------------------------------------------------

"""
    ElectronDensityWorkspace(nz, nx, ny)

nₑ [m⁻³] of the EOS at (T, P) on one rank's tile and its partials at fixed P, allocated once and overwritten by every
`electron_density_from_table!`: `ne`, `ne_T` [m⁻³ K⁻¹], `ne_P` [m⁻³ Pa⁻¹] and a status code per point (`THERMO_OK` or
`THERMO_OUT_OF_TABLE`; NaN there). Persistent memory: 25 bytes per point. `ElectronDensityWorkspace()` is the empty one of
a run whose nₑ is prescribed.
"""
struct ElectronDensityWorkspace
    ne::Array{Float64,3}
    ne_T::Array{Float64,3}
    ne_P::Array{Float64,3}
    status::Array{UInt8,3}
end
ElectronDensityWorkspace(nz::Integer,nx::Integer,ny::Integer)=ElectronDensityWorkspace(fill(NaN,nz,nx,ny),fill(NaN,nz,nx,ny),
    fill(NaN,nz,nx,ny),fill(THERMO_OUT_OF_TABLE,nz,nx,ny))
ElectronDensityWorkspace()=ElectronDensityWorkspace(zeros(0,0,0),zeros(0,0,0),zeros(0,0,0),zeros(UInt8,0,0,0))
Base.isempty(ws::ElectronDensityWorkspace)=isempty(ws.ne)

"""
    table_lnne(tab, lnT, lnP) -> (ln nₑ, ∂ln nₑ/∂ln T|P, ∂ln nₑ/∂ln P|T, status)

The EOS table's nₑ [m⁻³] at (ln T, ln P) and the derivatives of its interpolant (status `:ok` or `:out_of_table`).
"""
@inline function table_lnne(tab::WittBifrostEOS.EOSTable,lnT::Real,lnP::Real)
    X=Float64(lnT); Y=Float64(lnP)
    WittBifrostEOS.in_table(tab,X,Y) || return NaN,NaN,NaN,:out_of_table
    p,q,t,s,hX,hY=WittBifrostEOS.locate(tab,X,Y)
    n,nX,nY=WittBifrostEOS.hermite_d(tab,2,p,q,t,s,hX,hY)
    n,nX,nY,:ok
end

function _electron_column!(ws,tab,T,P,x,y)
    @inbounds for k in axes(ws.ne,1)
        t=Float64(T[k,x,y]); p=Float64(P[k,x,y])
        n,nX,nY,status=(t>0 && p>0) ? table_lnne(tab,log(t),log(p)) : (NaN,NaN,NaN,:out_of_table)
        if status===:ok
            e=exp(n); ws.ne[k,x,y]=e; ws.ne_T[k,x,y]=e*nX/t; ws.ne_P[k,x,y]=e*nY/p; ws.status[k,x,y]=THERMO_OK
        else
            ws.ne[k,x,y]=NaN; ws.ne_T[k,x,y]=NaN; ws.ne_P[k,x,y]=NaN; ws.status[k,x,y]=THERMO_OUT_OF_TABLE
        end
    end
    nothing
end

"""
    electron_density_from_table!(ws, tab, T, P) -> (ok, out_of_table, not_converged)

nₑ of the EOS table `tab` (LTE: Wittmann's; NLTE: the non-equilibrium hydrogen's) at every point of T [K] and P [Pa] into
`ws`, with its partials at fixed P; threaded over columns, no allocation. A point with no P (NaN) is out of the table.
"""
function electron_density_from_table!(ws::ElectronDensityWorkspace,tab::WittBifrostEOS.EOSTable,T::AbstractArray{<:Real,3},
        P::AbstractArray{<:Real,3})
    size(T)==size(P)==size(ws.ne) || throw(DimensionMismatch("T $(size(T)), P $(size(P)), nₑ workspace $(size(ws.ne))"))
    _,nx,ny=size(ws.ne); n=nx*ny
    if Threads.nthreads()==1 || n==1
        for c in 1:n; _electron_column!(ws,tab,T,P,(c-1)%nx+1,(c-1)÷nx+1); end
    else
        Threads.@threads :static for c in 1:n
            _electron_column!(ws,tab,T,P,(c-1)%nx+1,(c-1)÷nx+1)
        end
    end
    _thermo_counts(ws.status)
end

# ---------------------------------------------------------------------------------------------------------------------
# χ₅₀₀ and its partials. Representation: partials at FIXED P,
#   chi_T  = ∂χ/∂T|P,nₑ     chi_P = ∂χ/∂P|T,nₑ     chi_ne = ∂χ/∂nₑ|T,P,
# so that a backend with P = P(T, ρ) applies, in the adjoint, P̄ += chi_P χ̄ and then T̄ += chi_T χ̄ + P_T P̄ (and in the
# tangent δχ = chi_T δT + chi_P δP with δP = P_T δT + P_ρ δρ): the pressure dependence is counted once, through P_T.
# chi_T must NOT include chi_P P_T as well (that would count it twice).
#
# Two sources fill the same representation:
# - `chi500_continuum!` (Muspel extension): Muspel's continuum at 500 nm from (T, nₑ, n_HI, n_p), with n_HI and n_p
#   from the hydrogen state at (T, P) and nₑ the prescribed one or the EOS's (`ElectronDensityWorkspace`, whose own P
#   dependence the backend adds through chi_ne): chi_P through n_HI and n_p only.
# - `chi500_table!`: the EOS table's ln χ₅₀₀(ln T, ln P), chi_ne = 0. It carries the EOS's own nₑ: consistent with an
#   EOS nₑ, EXPERIMENTAL (selected explicitly) with a prescribed one.
# ---------------------------------------------------------------------------------------------------------------------

const CHI500_OK=0x00
const CHI500_OUT_OF_RANGE=0x01          # T or nₑ outside the continuum table's range, or (T, P) outside the EOS table
const CHI500_HYDROGEN_FAILED=0x02       # no hydrogen state at (T, P): outside the NLTE table, or T, P not finite and positive
const _CHI500_STATUS=(:ok,:out_of_range,:hydrogen_failed)

"""
    Chi500Workspace(nz, nx, ny; ne_partial=false)

The partials of χ₅₀₀ at fixed P (see the representation above) of one rank's tile, allocated once: `chi_T`, `chi_P`,
`chi_ne` (with `ne_partial`, otherwise empty) and a status code per point (`CHI500_OK`, `CHI500_OUT_OF_RANGE`,
`CHI500_HYDROGEN_FAILED`). χ₅₀₀ itself goes to the caller's array (the atmosphere's `chi500`). Points that are not ok
hold NaN. Persistent memory: 17 bytes per point, 25 with `chi_ne`.
"""
struct Chi500Workspace
    chi_T::Array{Float64,3}
    chi_P::Array{Float64,3}
    chi_ne::Array{Float64,3}
    status::Array{UInt8,3}
end
Chi500Workspace(nz::Integer,nx::Integer,ny::Integer;ne_partial::Bool=false)=Chi500Workspace(fill(NaN,nz,nx,ny),fill(NaN,nz,nx,ny),
    ne_partial ? fill(NaN,nz,nx,ny) : zeros(0,0,0),fill(CHI500_OUT_OF_RANGE,nz,nx,ny))
has_ne_partial(cw::Chi500Workspace)=size(cw.chi_ne)==size(cw.chi_T)

function _chi500_counts(codes)
    ok=0; out=0; failed=0
    @inbounds for c in codes
        ok+=c==CHI500_OK; out+=c==CHI500_OUT_OF_RANGE; failed+=c==CHI500_HYDROGEN_FAILED
    end
    (ok=ok,out_of_range=out,hydrogen_failed=failed)
end

"""
    chi500_continuum!(chi, cw::Chi500Workspace, model::MuspelContinuumModel, T, P, ne) -> (ok, out_of_range, hydrogen_failed)

χ₅₀₀ [m⁻¹] from Muspel's continuum at 500 nm (`model`, built by `build_muspel_continuum_model(500; eos = state)`) at
(T, P, the prescribed nₑ), into `chi`, and its partials at fixed P into `cw` (the representation above). Neutral hydrogen
and protons come from `model.eos`, a `WittmannKuruczState` or an `NLTEHydrogenState`, at (T, P); T and nₑ must lie in the
continuum table's range, which is checked per point (status), never clamped. Threaded over columns. Defined in the Muspel
extension.
"""
function chi500_continuum! end

"""
    table_lnchi500(tab, lnT, lnP) -> (ln χ₅₀₀, ∂ln χ/∂ln T|P, ∂ln χ/∂ln P|T, status)

The EOS table's χ₅₀₀ [m⁻¹] at (ln T, ln P) and the derivatives of its interpolant (status `:ok` or `:out_of_table`).
EXPERIMENTAL: the table's χ₅₀₀ carries the EOS's own nₑ, not a prescribed one; use it only when selected explicitly.
"""
@inline function table_lnchi500(tab::WittBifrostEOS.EOSTable,lnT::Real,lnP::Real)
    X=Float64(lnT); Y=Float64(lnP)
    WittBifrostEOS.in_table(tab,X,Y) || return NaN,NaN,NaN,:out_of_table
    p,q,t,s,hX,hY=WittBifrostEOS.locate(tab,X,Y)
    c,cX,cY=WittBifrostEOS.hermite_d(tab,3,p,q,t,s,hX,hY)
    c,cX,cY,:ok
end

"""
    chi500_table!(chi, cw::Chi500Workspace, tab, T, P) -> (ok, out_of_range, hydrogen_failed)

χ₅₀₀ from the EOS table (`table_lnchi500`) at every point into `chi`, and its partials at fixed P into `cw`:
chi_T = χ ∂ln χ/∂ln T / T, chi_P = χ ∂ln χ/∂ln P / P, chi_ne = 0. EXPERIMENTAL, as `table_lnchi500`: never a default.
"""
function chi500_table!(chi::AbstractArray{<:Real,3},cw::Chi500Workspace,tab::WittBifrostEOS.EOSTable,T::AbstractArray{<:Real,3},
        P::AbstractArray{<:Real,3})
    size(chi)==size(T)==size(P)==size(cw.chi_T) || throw(DimensionMismatch("χ $(size(chi)), T $(size(T)), P $(size(P)), workspace $(size(cw.chi_T))"))
    ne=has_ne_partial(cw)
    @inbounds for i in eachindex(chi,T,P)
        t=Float64(T[i]); p=Float64(P[i])
        c,cX,cY,status=(t>0 && p>0) ? table_lnchi500(tab,log(t),log(p)) : (NaN,NaN,NaN,:out_of_table)
        if status===:ok
            x=exp(c); chi[i]=x; cw.chi_T[i]=x*cX/t; cw.chi_P[i]=x*cY/p; cw.status[i]=CHI500_OK
            ne && (cw.chi_ne[i]=0.0)
        else
            chi[i]=NaN; cw.chi_T[i]=NaN; cw.chi_P[i]=NaN; cw.status[i]=CHI500_OUT_OF_RANGE
            ne && (cw.chi_ne[i]=NaN)
        end
    end
    _chi500_counts(cw.status)
end
