const _HYDROGEN_DIFFERENTIALS=IdDict{Any,Any}()
const _HYDROGEN_DIFFERENTIAL_LOCK=ReentrantLock()
function _native_hydrogen_differential(state::WittmannKuruczState)
    lock(_HYDROGEN_DIFFERENTIAL_LOCK) do
        get!(_HYDROGEN_DIFFERENTIALS,state) do
            WittBifrostEOS.WittDifferentialContext(state.eos.partition_functions)
        end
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
    [hi,hi*hx/t,hi*hy/p,hp,hp*qx/t,hp*qy/p]
end
