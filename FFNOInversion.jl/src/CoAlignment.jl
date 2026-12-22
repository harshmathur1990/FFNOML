# Co-alignment of two observations: the `offset_arcsec` that moves one observation's pointing onto another's, found by
# correlating a feature map of both on the solar surface. Header pointing can be tens of arcsec off (PHI, the SST's 60
# arcsec CSYER); FFNOML takes the data as aligned, so this suggests the shift and the user writes it into the config.
#
# The convention, the same as `offset_pointing`: the offset (dx, dy) [arcsec] is added to the helioprojective (Tx, Ty) of
# every pixel of the shifted observation, in its own observer's frame.

"""
    offset_pointing(observation, offset_arcsec) -> ObservationFile

The observation with (dx, dy) [arcsec] added to its pointing: CRVAL of its image WCS, or `center_arcsec` when that alone
is known. Within a field of a few arcmin this moves every pixel by the offset to better than 10⁻³ of it.
"""
function offset_pointing(o::ObservationFile,offset_arcsec)
    dx,dy=Float64.(offset_arcsec);all(isfinite,(dx,dy)) || throw(ArgumentError("offset_arcsec must be finite"))
    wcs=copy(o.wcs);center=o.center_arcsec
    if !isempty(wcs)
        for (i,d) in ((1,dx),(2,dy)); wcs["CRVAL$i"]=Float64(wcs["CRVAL$i"])+d*ARCSEC/_header_unit(wcs,i); end
    elseif center!==nothing
        center=center.+(dx,dy)
    else
        throw(ArgumentError("$(o.path): no pointing to offset (neither an image WCS nor a field centre)"))
    end
    ObservationFile(o.path,o.format,o.dims,o.scan,o.wavelength_m,o.stokes,wcs,o.observer,center,o.date,o.instrument,
        o.prefilter,o.unit,o.has_sigma,o.source)
end

"""
    feature_map(data, wavelength_m, stokes; feature=:magnetogram) -> (x, y) map

`:magnetogram`: Σₗ wₗ Vₗ / I_c with wₗ = −dĪ/dλ of the field's mean profile Ī, the weak-field estimate of the line-of-sight
field up to a factor, for any line and any wavelength order (I_c: I at the wavelength farthest from Ī's minimum).
`:continuum`: I_c over its median. NaN where a pixel has no data.
"""
function feature_map(data::AbstractArray{<:Real,4},wavelength_m::AbstractVector,stokes::AbstractVector;feature::Symbol=:magnetogram)
    iI=findfirst(==(:I),stokes);iI===nothing && throw(ArgumentError("a feature map needs Stokes I"))
    nl=length(wavelength_m);nl==size(data,3) || throw(DimensionMismatch("$nl wavelengths for $(size(data,3)) images"))
    mean_profile=[_nan_mean(@view data[:,:,l,iI]) for l in 1:nl]
    centre=wavelength_m[argmin(mean_profile)];ic=argmax(abs.(wavelength_m.-centre))
    Ic=@view data[:,:,ic,iI]
    if feature===:continuum
        m=_nan_median(Ic);return Ic./m
    end
    feature===:magnetogram || throw(ArgumentError("feature must be :magnetogram or :continuum, not :$feature"))
    iV=findfirst(==(:V),stokes);iV===nothing && throw(ArgumentError("a magnetogram needs Stokes V; take feature = :continuum"))
    nl>=3 || throw(ArgumentError("a magnetogram needs three wavelengths or more"))
    order=sortperm(wavelength_m);λ=wavelength_m[order];Ī=mean_profile[order]
    w=zeros(nl)
    for k in 1:nl; a=max(k-1,1);b=min(k+1,nl);w[order[k]]=-(Ī[b]-Ī[a])/(λ[b]-λ[a]); end
    w./=sum(abs,w)
    out=zeros(size(data,1),size(data,2))
    for l in 1:nl; w[l]==0 || (out.+=w[l].*@view(data[:,:,l,iV])); end
    out./Ic
end

_nan_mean(a)=(s=0.0;n=0;for v in a; isfinite(v) && (s+=v;n+=1); end;n==0 ? NaN : s/n)
_nan_median(a)=(v=filter(isfinite,vec(a));isempty(v) ? NaN : sort!(v)[(length(v)+1)÷2])

"""Mean over the (2r+1)² box about each pixel, of the finite values; NaN where there are none."""
function _box_mean(a::AbstractMatrix,r::Integer)
    r==0 && return Float64.(a)
    nx,ny=size(a);out=fill(NaN,nx,ny)
    for j in 1:ny,i in 1:nx
        s=0.0;n=0
        for q in max(1,j-r):min(ny,j+r),p in max(1,i-r):min(nx,i+r); v=a[p,q]; isfinite(v) && (s+=v;n+=1); end
        n>0 && (out[i,j]=s/n)
    end
    out
end

"""Bilinear value of `a` at the 1-based (x, y), NaN outside or next to a missing pixel."""
@inline function _bilinear(a::AbstractMatrix,x,y)
    i=floor(Int,x);j=floor(Int,y);(1<=i<size(a,1) && 1<=j<size(a,2)) || return NaN
    u=x-i;v=y-j
    (1-u)*(1-v)*a[i,j]+u*(1-v)*a[i+1,j]+(1-u)*v*a[i,j+1]+u*v*a[i+1,j+1]
end

"""Pearson correlation of `u` with the target sampled at the points shifted by `shift` pixels; `nothing` when fewer than
`min_fraction` of them fall on the target."""
function _shifted_correlation(u,m,px,py,shift,min_fraction)
    su=suu=sv=svv=suv=0.0;n=0
    for k in eachindex(u)
        v=_bilinear(m,px[k]+shift[1],py[k]+shift[2]);isfinite(v) || continue
        a=u[k];su+=a;suu+=a*a;sv+=v;svv+=v*v;suv+=a*v;n+=1
    end
    n>=max(3,min_fraction*length(u)) || return nothing
    cuv=suv-su*sv/n;cuu=suu-su^2/n;cvv=svv-sv^2/n
    cuu>0 && cvv>0 ? cuv/sqrt(cuu*cvv) : nothing
end

_observer(o::ObservationFile)=(o.observer===nothing && throw(ArgumentError("$(o.path): no observer position (HGLN_OBS, "*
    "HGLT_OBS, DSUN_OBS, or a date for an Earth-bound instrument)"));SolarObserver(;lon_deg=o.observer[1],
    lat_deg=o.observer[2],distance_m=o.observer[3]))
_image_wcs(o::ObservationFile)=(isempty(o.wcs) && throw(ArgumentError("$(o.path): no image WCS, so no pixel scale or "*
    "orientation to align with (a La Palma cube has none)"));ZenithalWCS(o.wcs))
"""Length on the Sun [m] of one pixel at the field centre, for an observer at `distance_m`."""
_pixel_length(w::ZenithalWCS,distance_m)=sqrt(abs(w.cd[1]*w.cd[4]-w.cd[2]*w.cd[3]))*(distance_m-SOLAR_RADIUS_M)

"""
    suggest_offset(reference, target; feature=:magnetogram, search_arcsec=60, smooth=3, points=50, min_overlap=0.9)
        -> (; offset_arcsec, correlation, header_correlation, points, at_edge)

The `offset_arcsec` of `target` (an `ObservationFile`, see `offset_pointing`) that puts its features where `reference` sees
them on the Sun. Both need an image WCS and an observer; they may look from different places (PHI and HMI). A grid of
`points` × `points` pixels of the reference is carried to the solar surface and from there to the target's detector; a
feature map of each (`feature_map`), box-averaged over `smooth` pixels of the coarser of the two on the Sun, is compared
there by the correlation coefficient, maximised over offsets within ±`search_arcsec`, to a tenth of a target pixel. Only
offsets where `min_overlap` of the points fall on the target count.

`correlation` is that maximum, `header_correlation` the value at zero offset. Check the result: a correlation well below
0.5, or `at_edge` (the best offset on the edge of the search), means no reliable match; widen the search, take the other
feature, or check the orientation of the images, which the search takes from the headers.
"""
function suggest_offset(reference::ObservationFile,target::ObservationFile;feature::Symbol=:magnetogram,search_arcsec::Real=60,
        smooth::Integer=3,points::Integer=50,min_overlap::Real=0.9)
    search_arcsec>0 && smooth>=1 && points>=3 && 0<min_overlap<=1 || throw(ArgumentError(
        "need search_arcsec > 0, smooth ≥ 1, points ≥ 3 and 0 < min_overlap ≤ 1"))
    ow,wr=_observer(reference),_image_wcs(reference);ot,wt=_observer(target),_image_wcs(target)
    nxr,nyr=reference.dims[1:2];nxt,nyt=target.dims[1:2]
    # the reference's points on the target's detector at zero offset, where both see the surface
    stepx=max(1,(nxr-1)÷(points-1));stepy=max(1,(nyr-1)÷(points-1))
    ri=Int[];rj=Int[];px=Float64[];py=Float64[]
    for j in 1:stepy:nyr,i in 1:stepx:nxr
        p=hpc_to_hgs_surface(ow,pixel_to_world(wr,i,j)...);p===nothing && continue
        _dot(p,ot.z)*ot.distance_m>SOLAR_RADIUS_M^2 || continue                     # behind the target's limb
        tx,ty,_=hgs_to_hpc(ot,p);x,y=world_to_pixel(wt,tx,ty)
        push!(ri,i);push!(rj,j);push!(px,x);push!(py,y)
    end
    length(px)>=9 || throw(ArgumentError("$(target.path) and $(reference.path): fewer than 9 points of the reference on the "*
        "disc seen by both"))
    # an offset (dx, dy) [arcsec] moves the target's pixels by −CD⁻¹ (dx, dy) on its detector (linear over the field)
    cd=wt.cd;det=cd[1]*cd[4]-cd[2]*cd[3]
    shift(dx,dy)=(-(cd[4]*dx-cd[2]*dy)*ARCSEC/det,-(-cd[3]*dx+cd[1]*dy)*ARCSEC/det)
    reach=maximum(abs,(shift(search_arcsec,search_arcsec)...,shift(search_arcsec,-search_arcsec)...))
    # both maps box-averaged over `smooth` pixels of the coarser on the Sun
    lr,lt=_pixel_length(wr,ow.distance_m),_pixel_length(wt,ot.distance_m);coarse=max(lr,lt)
    radius(l)=max(0,round(Int,(smooth*coarse/l-1)/2))
    rr,rt=radius(lr),radius(lt)
    xr=max(1,minimum(ri)-rr):min(nxr,maximum(ri)+rr);yr=max(1,minimum(rj)-rr):min(nyr,maximum(rj)+rr)
    mr=_box_mean(feature_map(read_observation(reference;x=xr,y=yr),reference.wavelength_m,reference.stokes;feature),rr)
    u=[mr[ri[k]-first(xr)+1,rj[k]-first(yr)+1] for k in eachindex(ri)]
    margin=ceil(Int,reach)+rt+2
    xt=clamp(floor(Int,minimum(px))-margin,1,nxt):clamp(ceil(Int,maximum(px))+margin,1,nxt)
    yt=clamp(floor(Int,minimum(py))-margin,1,nyt):clamp(ceil(Int,maximum(py))+margin,1,nyt)
    (length(xt)>1 && length(yt)>1) || throw(ArgumentError("$(reference.path) lies outside $(target.path) by more than "*
        "search_arcsec = $search_arcsec"))
    mt=_box_mean(feature_map(read_observation(target;x=xt,y=yt),target.wavelength_m,target.stokes;feature),rt)
    keep=isfinite.(u);u=u[keep];qx=px[keep].-(first(xt)-1);qy=py[keep].-(first(yt)-1)
    # search on the target's pixel, then to a tenth of it about the best
    step=sqrt(abs(det))/ARCSEC;best=(-Inf,0.0,0.0)
    corr(dx,dy)=something(_shifted_correlation(u,mt,qx,qy,shift(dx,dy),min_overlap),-Inf)
    n=floor(Int,search_arcsec/step)
    for b in -n:n,a in -n:n; c=corr(a*step,b*step);c>best[1] && (best=(c,a*step,b*step)); end
    isfinite(best[1]) || throw(ArgumentError("no offset within ±$search_arcsec arcsec puts $(min_overlap) of the reference's "*
        "points on $(target.path)"))
    coarse_best=best
    for b in -10:10,a in -10:10
        dx=coarse_best[2]+a*step/10;dy=coarse_best[3]+b*step/10
        max(abs(dx),abs(dy))<=search_arcsec || continue
        c=corr(dx,dy);c>best[1] && (best=(c,dx,dy))
    end
    at_edge=max(abs(coarse_best[2]),abs(coarse_best[3]))>=(n-1)*step
    (;offset_arcsec=(best[2],best[3]),correlation=best[1],header_correlation=corr(0.0,0.0),points=length(u),at_edge)
end
