# Per-stage wall-clock seconds of the matrix-free LM derivative products (`residual_jvp`, `residual_vjp`): where the
# time of one product goes outside the FFNO service (the service's own split is in its log). `_product_begin!` starts a
# product, each stage adds the seconds since the previous mark (`_product_lap!`, a no-op outside a product), and
# `_product_end!` logs one line with the slowest rank's and the mean rank's seconds per stage (two reductions per
# product). The LM solver logs the iteration's sums (`_product_iteration_summary!`). Each stage also counts the bytes
# this rank's Julia allocated in it (`Base.gc_bytes`); the iteration line gives the largest rank's MiB per stage.

const _PRODUCT_STAGES=(:controls,:equilibrium,:mesh_state,:features,:gather,:ffno,:scatter,:columns,:synthesis,
    :observation,:regularization)

mutable struct ProductTimer
    active::Bool
    clock::Float64
    bytes::Int64                    # Base.gc_bytes() at the last mark
    seconds::Vector{Float64}        # this product, per stage, this rank
    allocated::Vector{Float64}      # this product, per stage, this rank: bytes
    allocated_max::Vector{Float64}  # this LM iteration: per stage, the largest rank's sum of bytes
    slowest::Vector{Float64}        # this LM iteration: per stage, then the product total, the slowest ranks' sums
    products::Dict{Symbol,Int}      # this LM iteration: products per kind
end
const _PRODUCT_TIMER=ProductTimer(false,0.0,0,zeros(length(_PRODUCT_STAGES)),zeros(length(_PRODUCT_STAGES)),
    zeros(length(_PRODUCT_STAGES)),zeros(length(_PRODUCT_STAGES)+1),Dict{Symbol,Int}())

function _product_begin!()
    t=_PRODUCT_TIMER; t.active=true; fill!(t.seconds,0); fill!(t.allocated,0); t.clock=time(); t.bytes=Base.gc_bytes()
    nothing
end
function _product_lap!(stage::Symbol)
    t=_PRODUCT_TIMER; t.active || return nothing
    i=findfirst(==(stage),_PRODUCT_STAGES); now=time(); bytes=Base.gc_bytes()
    t.seconds[i]+=now-t.clock; t.clock=now; t.allocated[i]+=bytes-t.bytes; t.bytes=bytes; nothing
end
function _product_end!(kind::Symbol,context)
    t=_PRODUCT_TIMER; t.active=false
    local_seconds=vcat(t.seconds,sum(t.seconds))
    slowest=allreduce_max(local_seconds,context); mean=allreduce_sum(local_seconds,context)./context.size
    t.slowest.+=slowest; t.products[kind]=get(t.products,kind,0)+1
    t.allocated_max.+=allreduce_max(t.allocated,context)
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
    mib=join(("$(s)=$(r(t.allocated_max[i]/2^20))" for (i,s) in enumerate(_PRODUCT_STAGES)),' ')
    maxrss=allreduce_max([Float64(Sys.maxrss())],context)[1]
    _log_line(context,"PRODUCT iteration $counts products=$(r(t.slowest[end])) other=$(r(seconds-t.slowest[end])) "*
        "slowest: $stages")
    _log_line(context,"PRODUCT iteration julia_alloc_MiB (largest rank): $mib | maxrss_GiB (largest rank)=$(r(maxrss/2^30))")
    fill!(t.slowest,0); fill!(t.allocated_max,0); empty!(t.products); nothing
end
