const _HYDROGEN_DIFFERENTIALS=IdDict{Any,Any}()
const _HYDROGEN_DIFFERENTIAL_LOCK=ReentrantLock()
# the context of the last state: read at every grid point without a lock or a dictionary lookup
const _HYDROGEN_DIFFERENTIAL_LAST=Ref{Any}(nothing)
function _native_hydrogen_differential(state::WittmannKuruczState)
    last=_HYDROGEN_DIFFERENTIAL_LAST[]
    last!==nothing && last[1]===state && return last[2]::WittBifrostEOS.WittDifferentialContext
    lock(_HYDROGEN_DIFFERENTIAL_LOCK)
    try
        context=get(_HYDROGEN_DIFFERENTIALS,state,nothing)
        context===nothing && (context=_HYDROGEN_DIFFERENTIALS[state]=WittBifrostEOS.WittDifferentialContext(state.eos.partition_functions))
        _HYDROGEN_DIFFERENTIAL_LAST[]=(state,context)
        context::WittBifrostEOS.WittDifferentialContext
    finally
        unlock(_HYDROGEN_DIFFERENTIAL_LOCK)
    end
end
hydrogen_differential(state::WittmannKuruczState,t,p;native=_native_hydrogen_differential(state))=
    WittBifrostEOS.hydrogen_with_derivatives(native,t,p)
function hydrogen_differential(state::NLTEHydrogenState,t,p;native=nothing)
    table=state.table; X=log(t);Y=log(p)
    WittBifrostEOS.in_table(table,X,Y) || error("analytic NLTE hydrogen requires a state inside its EOS table")
    cell=WittBifrostEOS.locate(table,X,Y)
    h,hx,hy=WittBifrostEOS.hermite_d(table,4,cell...)
    q,qx,qy=WittBifrostEOS.hermite_d(table,5,cell...)
    hi=exp(h);hp=exp(q)
    (hi,hi*hx/t,hi*hy/p,hp,hp*qx/t,hp*qy/p)      # a tuple: callers index it, and a Vector was allocated per level
end
