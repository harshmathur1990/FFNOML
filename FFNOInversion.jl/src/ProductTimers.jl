# Per-stage wall-clock seconds of the matrix-free LM derivative products (`residual_jvp`, `residual_vjp`): where the
# time of one product goes outside the FFNO service (the service's own split is in its log). `_product_begin!` starts a
# product, each stage adds the seconds since the previous mark (`_product_lap!`, a no-op outside a product), and
# `_product_end!` logs one line with the slowest rank's and the mean rank's seconds per stage (two reductions per
# product). The LM solver logs the iteration's sums (`_product_iteration_summary!`).

const _PRODUCT_STAGES=(:controls,:equilibrium,:mesh_state,:features,:gather,:ffno,:scatter,:columns,:synthesis,
    :observation,:regularization)

mutable struct ProductTimer
    active::Bool
    clock::Float64
    seconds::Vector{Float64}        # this product, per stage, this rank
    slowest::Vector{Float64}        # this LM iteration: per stage, then the product total, the slowest ranks' sums
    products::Dict{Symbol,Int}      # this LM iteration: products per kind
end
const _PRODUCT_TIMER=ProductTimer(false,0.0,zeros(length(_PRODUCT_STAGES)),zeros(length(_PRODUCT_STAGES)+1),
    Dict{Symbol,Int}())

function _product_begin!()
    t=_PRODUCT_TIMER; t.active=true; fill!(t.seconds,0); t.clock=time(); nothing
end
function _product_lap!(stage::Symbol)
    t=_PRODUCT_TIMER; t.active || return nothing
    i=findfirst(==(stage),_PRODUCT_STAGES); now=time()
    t.seconds[i]+=now-t.clock; t.clock=now; nothing
end
function _product_end!(kind::Symbol,context)
    t=_PRODUCT_TIMER; t.active=false
    local_seconds=vcat(t.seconds,sum(t.seconds))
    slowest=allreduce_max(local_seconds,context); mean=allreduce_sum(local_seconds,context)./context.size
    t.slowest.+=slowest; t.products[kind]=get(t.products,kind,0)+1
    r(x)=round(x;digits=2)
    stages(v)=join(("$(s)=$(r(v[i]))" for (i,s) in enumerate(_PRODUCT_STAGES)),' ')
    _log_line(context,"PRODUCT kind=$kind total=$(r(slowest[end])) slowest: $(stages(slowest)) "*
        "| mean: total=$(r(mean[end])) $(stages(mean))")
    nothing
end
"""Logs the sums over this LM iteration's products (the slowest rank per product) against the iteration's
`seconds`, the rest being the forward runs, the solver's vector work, checkpoint and logging; then resets them."""
function _product_iteration_summary!(seconds,context)
    t=_PRODUCT_TIMER; r(x)=round(x;digits=1)
    counts=join(("$(k)=$(v)" for (k,v) in sort!(collect(t.products))),' ')
    stages=join(("$(s)=$(r(t.slowest[i]))" for (i,s) in enumerate(_PRODUCT_STAGES)),' ')
    _log_line(context,"PRODUCT iteration $counts products=$(r(t.slowest[end])) other=$(r(seconds-t.slowest[end])) "*
        "slowest: $stages")
    fill!(t.slowest,0); empty!(t.products); nothing
end
