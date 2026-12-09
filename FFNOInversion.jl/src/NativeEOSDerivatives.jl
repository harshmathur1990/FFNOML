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

# ---------------------------------------------------------------------------------------------------------------------
# The EOS hydrogen of a grid atmosphere's columns, kept per column with the (T, P) it was computed at. Synthesis, its JVP
# and its VJP read every column's neutral H, protons and hydrogen differential, and an LM iteration runs tens of
# derivative products at one atmosphere: each called the EOS library again for every column (about 3/4 of a product's
# time). A column whose (T, P) are unchanged (isequal) gets the stored values, which are the library's own: the same bits.
# Ray atmospheres (one column, nz x 1 x 1, retraced for every ray) and non-Float64 grids are not kept.
# ---------------------------------------------------------------------------------------------------------------------
mutable struct ColumnHydrogenCache
    temp::Array{Float64,3}; pgas::Array{Float64,3}       # the (T, P) of each column's stored values
    known::Array{Bool,3}                                 # (3, nx, ny): neutral, protons, differential stored
    neutral::Array{Float64,3}; protons::Array{Float64,3}
    differential::Array{NTuple{6,Float64},3}
end
ColumnHydrogenCache(nz,nx,ny)=ColumnHydrogenCache(fill(NaN,nz,nx,ny),fill(NaN,nz,nx,ny),zeros(Bool,3,nx,ny),
    zeros(nz,nx,ny),zeros(nz,nx,ny),Array{NTuple{6,Float64},3}(undef,nz,nx,ny))
const _COLUMN_HYDROGEN=IdDict{Any,Vector{Pair{Any,ColumnHydrogenCache}}}()     # EOS => [temperature array => cache]
const _COLUMN_HYDROGEN_LOCK=ReentrantLock()
# the recent (EOS, temperature array, cache)s, read without the lock: a new vector replaces it, never changed in place
const _COLUMN_HYDROGEN_RECENT=Ref(Tuple{Any,Any,ColumnHydrogenCache}[])
const _COLUMN_HYDROGEN_GRIDS=4                           # grids kept per state, the oldest dropped first

# Every Wittmann state made from one WittmannEOS (each region's continuum and each line make their own backend) computes
# the same values: they share one cache.
_hydrogen_cache_key(state::WittmannKuruczState)=state.eos
_hydrogen_cache_key(state)=state
function _hydrogen_cache(state,atmosphere)
    T=atmosphere.temperature; key=_hydrogen_cache_key(state)
    # Float64 grids: a level's T and P are then the values every caller passes, whichever copy it reads them from
    (T isa Array{Float64,3} && atmosphere.pgas isa Array{Float64,3} && size(T,2)*size(T,3)>1) || return nothing
    for r in _COLUMN_HYDROGEN_RECENT[]
        r[1]===key && r[2]===T && return r[3]::ColumnHydrogenCache
    end
    lock(_COLUMN_HYDROGEN_LOCK) do
        grids=get!(()->Pair{Any,ColumnHydrogenCache}[],_COLUMN_HYDROGEN,key)
        i=findfirst(g->g.first===T,grids)
        c=if i===nothing
            length(grids)>=_COLUMN_HYDROGEN_GRIDS && popfirst!(grids)
            last(push!(grids,T=>ColumnHydrogenCache(size(T)...))).second
        else
            grids[i].second
        end
        recent=_COLUMN_HYDROGEN_RECENT[]
        _COLUMN_HYDROGEN_RECENT[]=[(key,T,c);recent[1:min(length(recent),_COLUMN_HYDROGEN_GRIDS-1)]]; c
    end
end
"""The cache of column (x, y) at its (T, P) `temp`, `pgas` (the atmosphere's column), or nothing: what it stored for
other values is dropped."""
function _column_hydrogen(state,atmosphere,x,y,temp,pgas)
    c=_hydrogen_cache(state,atmosphere); c===nothing && return nothing
    nz=size(c.temp,1); length(temp)==nz || return nothing
    same=true
    @inbounds for k in 1:nz
        same&=isequal(c.temp[k,x,y],Float64(temp[k])) & isequal(c.pgas[k,x,y],Float64(pgas[k]))
    end
    if !same
        @inbounds for k in 1:nz; c.temp[k,x,y]=temp[k]; c.pgas[k,x,y]=pgas[k]; end
        c.known[1,x,y]=c.known[2,x,y]=c.known[3,x,y]=false
    end
    c
end

"""`eos_neutral_hydrogen!` of column (x, y) of `atmosphere`, its (T, P) `temp`, `pgas`: the stored values when known."""
function column_neutral_hydrogen!(nh,state,atmosphere,x,y,temp,pgas;lower=similar(nh))
    c=_column_hydrogen(state,atmosphere,x,y,temp,pgas)
    c===nothing && return eos_neutral_hydrogen!(nh,state,temp,pgas;lower)
    if c.known[1,x,y]
        @inbounds for k in eachindex(nh); nh[k]=c.neutral[k,x,y]; end
    else
        eos_neutral_hydrogen!(nh,state,temp,pgas;lower)
        @inbounds for k in eachindex(nh); c.neutral[k,x,y]=nh[k]; end; c.known[1,x,y]=true
    end
    nh
end
"""`eos_protons!` of column (x, y) (`work` its continuum-state scratch), the stored values when known."""
function column_protons!(out,state,atmosphere,x,y,temp,pgas,work)
    c=_column_hydrogen(state,atmosphere,x,y,temp,pgas)
    c===nothing && return eos_protons!(out,state,temp,pgas,work)
    if c.known[2,x,y]
        @inbounds for k in eachindex(out); out[k]=c.protons[k,x,y]; end
    else
        eos_protons!(out,state,temp,pgas,work)
        @inbounds for k in eachindex(out); c.protons[k,x,y]=out[k]; end; c.known[2,x,y]=true
    end
    out
end
"""`hydrogen_differential` at every level of column (x, y) (its (T, P) `temp`, `pgas`): a vector to index by level, the
stored one when known, otherwise `nothing` (the caller evaluates level by level)."""
function column_hydrogen_differentials(state,atmosphere,x,y,temp,pgas)
    c=_column_hydrogen(state,atmosphere,x,y,temp,pgas); c===nothing && return nothing
    if !c.known[3,x,y]
        @inbounds for k in axes(c.differential,1)
            c.differential[k,x,y]=hydrogen_differential(state,temp[k],pgas[k])
        end
        c.known[3,x,y]=true
    end
    view(c.differential,:,x,y)
end
function hydrogen_differential(state::NLTEHydrogenState,t,p;native=nothing)
    table=state.table; X=log(t);Y=log(p)
    WittBifrostEOS.in_table(table,X,Y) || error("analytic NLTE hydrogen requires a state inside its EOS table")
    cell=WittBifrostEOS.locate(table,X,Y)
    h,hx,hy=WittBifrostEOS.hermite_d(table,4,cell...)
    q,qx,qy=WittBifrostEOS.hermite_d(table,5,cell...)
    hi=exp(h);hp=exp(q)
    (hi,hi*hx/t,hi*hy/p,hp,hp*qx/t,hp*qy/p)      # a tuple: callers index it, and a Vector was allocated per level
end
