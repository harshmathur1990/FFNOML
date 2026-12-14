"""Small forward-mode scalar used by native mesh and opacity tangents. Branches follow primal values."""
struct Differential{N} <: Real
    value::Float64
    partials::NTuple{N,Float64}
end
# Tuple lengths as types (`ntuple(f, Val(N))`) and the small operations inlined: with an integer N the length is known only
# through constant propagation, which the compiler skips under its limits. Which compilation skips it depends on what was
# compiled before; on one MPI rank of four, at random, the line-opacity VJP then built every tuple on the heap and
# dispatched every operation at run time: 1-4 GiB per VJP on that rank of a 4-rank 21 x 21 crop, where the others
# allocated 0.03 GiB.
@inline Differential{N}(x::Real) where N=Differential{N}(Float64(x),ntuple(_->0.0,Val(N)))
Differential{N}(x::Differential{N}) where N=x
_primal(x::Real)=Float64(x)
_primal(x::Differential)=x.value
@inline _seed(x,N,i)=Differential{N}(Float64(x),ntuple(j->Float64(i==j),Val(N)))
# the width as a type: inside a closure (ntuple(i->_seed(...),N)) an integer N is not constant, Differential{N} becomes
# abstract and every operation on it allocates
@inline _seed(x,::Val{N},i) where N=Differential{N}(Float64(x),ntuple(j->Float64(i==j),Val(N)))
Base.convert(::Type{Differential{N}},x::Real) where N=Differential{N}(x)
Base.promote_rule(::Type{Differential{N}},::Type{T}) where {N,T<:Real}=Differential{N}
Base.zero(::Type{Differential{N}}) where N=Differential{N}(0.0)
Base.zero(x::Differential)=zero(typeof(x))
Base.one(::Type{Differential{N}}) where N=Differential{N}(1.0)
Base.one(x::Differential)=one(typeof(x))
Base.isfinite(x::Differential)=isfinite(x.value)&&all(isfinite,x.partials)
Base.isnan(x::Differential)=isnan(x.value)
Base.isless(x::Differential,y::Differential)=isless(x.value,y.value)
Base.isless(x::Differential,y::Real)=isless(x.value,y)
Base.isless(x::Real,y::Differential)=isless(x,y.value)
Base.:(==)(x::Differential,y::Differential)=x.value==y.value
Base.:(<)(x::Differential,y::Differential)=x.value<y.value
Base.:(<=)(x::Differential,y::Differential)=x.value<=y.value
@inline Base.:+(x::Differential{N},y::Differential{N}) where N=Differential{N}(x.value+y.value,ntuple(i->x.partials[i]+y.partials[i],Val(N)))
@inline Base.:-(x::Differential{N}) where N=Differential{N}(-x.value,ntuple(i->-x.partials[i],Val(N)))
@inline Base.:-(x::Differential,y::Differential)=x+(-y)
@inline Base.:*(x::Differential{N},y::Differential{N}) where N=Differential{N}(x.value*y.value,ntuple(i->x.partials[i]*y.value+x.value*y.partials[i],Val(N)))
@inline Base.:/(x::Differential{N},y::Differential{N}) where N=Differential{N}(x.value/y.value,ntuple(i->(x.partials[i]-(x.value/y.value)*y.partials[i])/y.value,Val(N)))
# with a real number: the real as a Differential (as promote makes it), without promote's splatted tuple
for op in (:+,:-,:*,:/)
    @eval @inline Base.$op(x::Differential{N},y::Real) where N=Base.$op(x,Differential{N}(y))
    @eval @inline Base.$op(x::Real,y::Differential{N}) where N=Base.$op(Differential{N}(x),y)
end
for op in (:<,:<=,:(==))
    @eval Base.$op(x::Differential,y::Real)=Base.$op(promote(x,y)...)
    @eval Base.$op(x::Real,y::Differential)=Base.$op(promote(x,y)...)
end
@inline function _unary(f,derivative,x::Differential{N}) where N
    value=f(x.value); slope=derivative(x.value,value)
    Differential{N}(value,ntuple(i->slope*x.partials[i],Val(N)))
end
"""A Differential of value `value` whose partials are those of `x` times `slope`."""
@inline _chain(x::Differential{N},value,slope) where N=Differential{N}(value,ntuple(i->slope*x.partials[i],Val(N)))
# without closures passed to _unary: compiled without inlining on one rank, each call there heap-allocated its closures
@inline Base.exp(x::Differential)=(v=exp(x.value); _chain(x,v,v))
@inline Base.expm1(x::Differential)=_chain(x,expm1(x.value),exp(x.value))
@inline Base.log(x::Differential)=_chain(x,log(x.value),inv(x.value))
@inline Base.log10(x::Differential)=log(x)/log(10.0)
@inline Base.sqrt(x::Differential)=(v=sqrt(x.value); _chain(x,v,0.5/v))
@inline Base.abs(x::Differential)=x.value<0 ? -x : x
@inline Base.abs2(x::Differential)=x*x
@inline Base.:^(x::Differential,p::Real)=(a=x.value; _chain(x,a^p,p==0 ? 0.0 : p*a^(p-1)))
@inline Base.:^(x::Differential,p::Integer)=(a=x.value; _chain(x,a^p,p==0 ? 0.0 : p*a^(p-1)))

"""Analytic derivative of the EOS interpolant, not perturbations of the EOS solver."""
function WittBifrostEOS.state(eos::WittBifrostEOS.EOSTable,X::Differential{N},Y::Differential{N}) where N
    r,n,c,rx,ry,nx,ny,cx,cy,status=WittBifrostEOS.state_d(eos,X.value,Y.value)
    lift(v,dx,dy)=Differential{N}(v,ntuple(i->dx*X.partials[i]+dy*Y.partials[i],Val(N)))
    lift(r,rx,ry),lift(n,nx,ny),lift(c,cx,cy),status
end
function _mesh_lnP(eos,lnT::Differential{N},lnrho::Differential{N}) where N
    pressure=_mesh_lnP(eos,lnT.value,lnrho.value)
    density,_,_,rx,ry,_,_,_,_,_=WittBifrostEOS.state_d(eos,lnT.value,pressure)
    isfinite(ry) && ry>0 && abs(density-lnrho.value)<=1e-9 ||
        error("analytic mesh derivative requires a converged EOS pressure inversion")
    Differential{N}(pressure,ntuple(i->(lnrho.partials[i]-rx*lnT.partials[i])/ry,Val(N)))
end

"""Derivatives of a mesh extension in (base height, ln temperature, ln density)."""
function _extension_differential(extension,eos,g,extra,z,t,r,heights)
    D=Differential{3}; out=Matrix{D}(undef,3,length(heights))
    extension(out,eos,g,extra...,_seed(z,3,1),_seed(t,3,2),_seed(r,3,3),heights)
end
"""`_extension_differential` into `out` (3, length(heights)); `after` are the extension's arguments that follow the
base state (the corona's temperature and transition)."""
function _extension_differential!(out,extension,eos,g,extra,z,t,r,after,heights)
    extension(out,eos,g,extra...,_seed(z,3,1),_seed(t,3,2),_seed(r,3,3),after...,heights)
end
_extension_differential!(out,extension,eos,g,extra,z,t,r,heights)=
    _extension_differential!(out,extension,eos,g,extra,z,t,r,(),heights)
"""The cotangents `fb` (6, nmesh) of the mesh points `points` paired with an extension's derivatives (their sum, in
point order, as the generator sum it replaces)."""
function _extension_pairing(fb,extension,points)
    total=zero(eltype(extension))
    for (i,m) in enumerate(points)
        term=fb[1,m]*exp(extension[1,i])+fb[5,m]*extension[2,i]+fb[6,m]*extension[3,i]
        total=i==1 ? term : total+term
    end
    total
end
