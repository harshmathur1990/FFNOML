# `[[observations]]` (docs/views.md): one entry per data file. What the file knows (wavelengths, Stokes, pointing,
# observer, date) is read from it, and the entry is written out as the `[[views]]` and `[[datasets]]` it stands for (spherical,
# or Cartesian when `geometry = "cartesian"` forces it: CartesianObservations.jl), with the synthesis grid of its
# `[[lines]]`; the run itself knows only those. The box is planned from the footprints (`map_to_box`) and then read from the
# initial atmosphere's file. A forward run's entry may have no file: then it says what a file would (wavelengths, detector,
# pointing or view).

const _OBSERVATION_KEYS=("name","file","group","storage_order","line","scan","crop","stokes","weight","noise","noise_at","continuum","pointing",
    "offset_arcsec","spectral_response","psf","integration_subpixels","mask","view","wavelength_angstrom","nx","ny",
    "include_periodic_fill")
const _FILELESS_KEYS=("wavelength_angstrom","nx","ny")
const _POINTING_TABLE_KEYS=("center_hpc_arcsec","pixel_arcsec","roll_deg","date","observer_hgs")
# points beyond the response's half-width at each end of a line's default grid
const _GRID_PADDING=4

has_observations(cfg)=!isempty(get(cfg,"observations",Any[]))
_check_keys(raw,known,what)=(unknown=setdiff(keys(raw),known);isempty(unknown) || throw(ArgumentError(
    "$what: unknown key(s) $(join(sort(collect(unknown)),", "))"));raw)

"""What an entry without a file says of its detector: the wavelengths, nx × ny pixels (0 × 0: not given), the Stokes set."""
function _fileless_observation(raw)
    name=raw["name"];wave=Float64.(_required(raw,"wavelength_angstrom")).*1e-10
    !isempty(wave) && all(x->isfinite(x) && x>0,wave) || throw(ArgumentError("observation $name: wavelength_angstrom must be positive"))
    haskey(raw,"nx")==haskey(raw,"ny") || throw(ArgumentError("observation $name: give nx and ny"))
    nx,ny=Int(get(raw,"nx",0)),Int(get(raw,"ny",0));(nx>0 && ny>0) || (nx==ny==0) || throw(ArgumentError("observation $name: nx and ny must be positive"))
    for key in ("group","storage_order","scan","crop","noise","noise_at","mask","continuum","weight","offset_arcsec")
        haskey(raw,key) && throw(ArgumentError("observation $name has no file, so $key says nothing"))
    end
    stokes=Symbol.(get(raw,"stokes",["I"]))
    ObservationFile("",:none,(nx,ny,length(wave),length(stokes),1),1,wave,stokes,Dict{String,Any}(),nothing,nothing,nothing,
        nothing,nothing,"",false,nothing)
end

"""The observation of an entry: its file, with the pointing the user gives a file without a WCS (`pointing`: the field
centre and pixel in arcsec, the roll of the image axes from solar west and north, counterclockwise, and the date or the
observer) and `offset_arcsec` added (`offset_pointing`)."""
function _entry_observation(raw,base)
    name=raw["name"];file=String(get(raw,"file","an observation without a file"))
    o=if haskey(raw,"file")
        any(k->haskey(raw,k),_FILELESS_KEYS) && throw(ArgumentError("observation $name: $(join(_FILELESS_KEYS,", ")) are for an "*
            "observation without a file"))
        open_observation(isabspath(file) ? file : normpath(joinpath(base,file));scan=Int(get(raw,"scan",1)),
            group=String(get(raw,"group","")),storage_order=String(get(raw,"storage_order","python")))
    else
        _fileless_observation(raw)
    end
    p=get(raw,"pointing",nothing)
    if haskey(raw,"view")
        p===nothing && isempty(o.wcs) || throw(ArgumentError("observation $name: view is for data without a pointing"))
        haskey(raw,"offset_arcsec") && throw(ArgumentError("observation $name: move the detector of a view with view.offset_m"))
        return o
    end
    all(>(0),o.dims[1:2]) || throw(ArgumentError("observation $name: give the detector's nx and ny"))
    if isempty(o.wcs)
        p===nothing && throw(ArgumentError("observation $name: $file has no pointing; give pointing = {pixel_arcsec, roll_deg"*
            "$(o.center_arcsec===nothing ? ", center_hpc_arcsec" : "")}"))
        _check_keys(p,_POINTING_TABLE_KEYS,"observation $name, pointing")
        c=haskey(p,"center_hpc_arcsec") ? Tuple(Float64.(p["center_hpc_arcsec"])) : o.center_arcsec
        c===nothing && throw(ArgumentError("observation $name: pointing needs center_hpc_arcsec"))
        s=Float64(_required(p,"pixel_arcsec"));s>0 || throw(ArgumentError("observation $name: pixel_arcsec must be positive"))
        wcs=Dict{String,Any}("CTYPE1"=>"HPLN-TAN","CTYPE2"=>"HPLT-TAN","CUNIT1"=>"arcsec","CUNIT2"=>"arcsec",
            "CRPIX1"=>(o.dims[1]+1)/2,"CRPIX2"=>(o.dims[2]+1)/2,"CRVAL1"=>c[1],"CRVAL2"=>c[2],"CDELT1"=>s,"CDELT2"=>s,
            "CROTA2"=>Float64(_required(p,"roll_deg")))
        date=haskey(p,"date") ? DateTime(first(string(p["date"]),19)) : o.date
        observer=haskey(p,"observer_hgs") ? _spherical_view(Dict("observer_hgs"=>p["observer_hgs"])).observer :
            haskey(p,"date") ? earth_observer(date) : o.observer
        o=ObservationFile(o.path,o.format,o.dims,o.scan,o.wavelength_m,o.stokes,wcs,observer,c,date,o.instrument,o.prefilter,
            o.unit,o.has_sigma,o.source)
    elseif p!==nothing
        throw(ArgumentError("observation $name: $file has its pointing; correct it with offset_arcsec"))
    end
    o.observer===nothing && throw(ArgumentError("observation $name: $file does not say where the observer was"))
    haskey(raw,"offset_arcsec") ? offset_pointing(o,raw["offset_arcsec"]) : o
end

"""Pixel ranges of an entry's `crop = {x = [i0, i1], y = [j0, j1]}` (1-based, inclusive)."""
function _entry_crop(raw,o)
    o.dims[1]==o.dims[2]==0 && return 1:0,1:0           # an observation without a file and without nx, ny: the whole box
    crop=_check_keys(get(raw,"crop",Dict{String,Any}()),("x","y"),"observation $(raw["name"]), crop")
    range(key,n)=(v=Int.(get(crop,key,[1,n]));length(v)==2 && 1<=v[1]<=v[2]<=n || throw(ArgumentError(
        "observation $(raw["name"]): crop $key = $v is not a pixel range of 1:$n"));v[1]:v[2])
    range("x",o.dims[1]),range("y",o.dims[2])
end

"""W m⁻² Hz⁻¹ sr⁻¹ per unit of an observation's intensities, or `nothing` for data that are not absolute."""
function _si_per_unit(unit)
    words=sort(split(replace(lowercase(unit),r"[\s*.^]+"=>" ",r"(?<=[a-z])(?=-)"=>" ")))
    words==sort(split("w m -2 hz -1 sr -1")) || words==sort(split("j s -1 m -2 hz -1 sr -1")) ? 1.0 :
        words==sort(split("erg s -1 cm -2 hz -1 sr -1")) ? 1e-3 : nothing
end

"""An entry's `spectral_response` as a dataset's, its half-width and FWHM [Å] (`nothing` when only its file knows them)."""
function _entry_response(raw,o)
    name=raw["name"]
    haskey(raw,"spectral_response") || throw(ArgumentError("observation $name: give its spectral_response ({type = \"sst_fpi\"}, "*
        "\"gaussian\" with fwhm_angstrom, \"fpi\" or \"file\" with a file), or \"none\""))
    r=raw["spectral_response"];r=r isa AbstractString ? Dict{String,Any}("type"=>r) : Dict{String,Any}(r);typ=_required(r,"type")
    if typ=="none"
        return r,0.0,Inf
    elseif typ=="gaussian"
        w=Float64(_required(r,"fwhm_angstrom"));w>0 || throw(ArgumentError("observation $name: fwhm_angstrom must be positive"))
        return r,1.5w,w
    elseif typ=="sst_fpi"
        haskey(r,"date") || o.date===nothing || (r["date"]=string(Date(o.date)))
        w0=1e10sum(extrema(o.wavelength_m))/2;date=haskey(r,"date") ? Date(first(string(r["date"]),10)) : nothing
        instrument=Symbol(lowercase(String(get(r,"instrument",sst_instrument(w0,date)))))
        d=0.005;profile,w=sst_profile(instrument,w0,d;erh=Float64(get(r,"erh",0.0)),erl=Float64(get(r,"erl",0.0)))
        return r,d*(length(profile)÷2),w
    end
    typ in ("fpi","file") || throw(ArgumentError("observation $name: unknown spectral_response type \"$typ\""))
    r,nothing,nothing
end

"""An entry's `psf` as the PSF keys of a spherical dataset's `spatial`."""
function _entry_psf(raw,o)
    name=raw["name"]
    haskey(raw,"psf") || throw(ArgumentError("observation $name: give its psf ({type = \"gaussian\", fwhm_arcsec = ...}, "*
        "{type = \"airy\", aperture_m = ...}, {type = \"file\", file = ...}), or \"none\""))
    p=raw["psf"];p=p isa AbstractString ? Dict{String,Any}("type"=>p) : Dict{String,Any}(p);typ=String(_required(p,"type"))
    metres=haskey(raw,"view") ? ("fwhm_m","fwhm_x_m","fwhm_y_m") : ()
    known=Dict("none"=>(),"gaussian"=>("fwhm_arcsec","fwhm_x_arcsec","fwhm_y_arcsec","psf_angle_deg",metres...),
        "airy"=>("aperture_m","wavelength_m","airy_radius_lambdad"),"file"=>("file","storage_order"))
    haskey(known,typ) || throw(ArgumentError("observation $name: unknown psf type \"$typ\""))
    _check_keys(p,("type",known[typ]...),"observation $name, psf")
    out=Dict{String,Any}(k=>v for (k,v) in p if !(k in ("type","file")));out["psf"]=typ
    typ=="airy" && get!(out,"wavelength_m",sum(extrema(o.wavelength_m))/2)
    typ=="file" && (out["psf_file"]=String(_required(p,"file")))
    out
end

"""
Fills the grid of `line` (start, step, count) from its observations `os` with their responses' half-widths and FWHMs [Å]:
the smallest observed step over the smallest whole number that makes it a third of that step and of the FWHM or less, from
the bluest to the reddest sample, padded on each side by the widest half-width and 4 points. A grid the user gives is
kept, and refused when it cuts off a Gaussian response by more than 10⁻³ of its weight.
"""
function _line_grid!(line,os,responses)
    keys_=("start_angstrom","step_angstrom","count");given=count(k->haskey(line,k),keys_);name=line["name"]
    lo=minimum(1e10minimum(o.wavelength_m) for o in os);hi=maximum(1e10maximum(o.wavelength_m) for o in os)
    if given==3
        first_=Float64(line["start_angstrom"]);last_=first_+(Int(line["count"])-1)*Float64(line["step_angstrom"])
        for (o,(r,_,w)) in zip(os,responses)                   # each response at the ends of its own data
            a,b=1e10.*extrema(o.wavelength_m)
            r["type"]=="gaussian" && min(a-first_,last_-b)<1.312w && throw(ArgumentError("line $name: its grid cuts off the "*
                "Gaussian response at the ends of the data: extend it to $(round(1.312w;digits=3)) Å beyond them on each side"))
        end
        return line
    end
    given==0 || throw(ArgumentError("line $name: give start_angstrom, step_angstrom and count, or none of them"))
    any(r->r[2]===nothing,responses) && throw(ArgumentError("line $name: a response from a file needs the grid it was made "*
        "for: give start_angstrom, step_angstrom and count"))
    steps=[1e10minimum(diff(sort(o.wavelength_m))) for o in os if length(o.wavelength_m)>1]
    isempty(steps) && throw(ArgumentError("line $name: one observed wavelength does not set a grid: give start_angstrom, "*
        "step_angstrom and count"))
    observed=minimum(steps);observed>0 || throw(ArgumentError("line $name: an observation repeats a wavelength"))
    step=observed/max(3,ceil(Int,3observed/minimum(r[3] for r in responses)-1e-9))
    pad=ceil(Int,maximum(r[2] for r in responses)/step-1e-9)+_GRID_PADDING
    line["start_angstrom"]=lo-pad*step;line["step_angstrom"]=step;line["count"]=ceil(Int,(hi-lo)/step-1e-6)+1+2pad
    line
end

"""The continuum of absolute data [W m⁻² Hz⁻¹ sr⁻¹]: the largest of the mean intensities at the observed wavelengths, over
the central 128 × 128 pixels of the crop that the observation's `mask` (a name, or `nothing`) does not exclude."""
function _observed_continuum(o,xr,yr,si;mask=nothing)
    middle(r)=(n=min(length(r),128);a=first(r)+(length(r)-n)÷2;a:a+n-1)
    x,y=middle(xr),middle(yr);d=read_observation(o;x,y);k=something(findfirst(==(:I),o.stokes),1)
    keep=mask===nothing ? nothing : read_observation_mask(o,mask;x,y)
    kept(l)=keep===nothing ? @view(d[:,:,l,k]) : ifelse.(@view(keep[:,:,l,k]).>0,@view(d[:,:,l,k]),NaN)
    c=maximum(x->isfinite(x) ? x : -Inf,(_nan_mean(kept(l)) for l in axes(d,3)))
    isfinite(c) && c>0 || throw(ArgumentError("$(o.path): no positive intensity outside the mask to take the continuum from; "*
        "give the line's normalization"))
    c*si
end

"""
    _expand_observations!(cfg, base) -> cfg

Replaces `[[observations]]` by the views and datasets it stands for (see the head of this file); a configuration without
it is returned as it is. A dataset's `observation` table says how `_read_camera_observations` reads its data.
"""
function _expand_observations!(cfg,base)
    haskey(cfg,"observations") || return cfg
    has_observations(cfg) || throw(ArgumentError("[[observations]] is empty"))
    for key in ("views","datasets","regions","observation")
        haskey(cfg,key) && throw(ArgumentError("[[observations]] takes the place of [$key]: give one of them"))
    end
    geometry=lowercase(String(get(cfg,"geometry","spherical")));geometry in ("spherical","cartesian") || throw(ArgumentError(
        "geometry must be \"spherical\" (the default) or \"cartesian\", got \"$geometry\""))
    flat=geometry=="cartesian"
    haskey(cfg,"lines") || throw(ArgumentError("[[observations]] name their spectral lines from [[lines]]"))
    entries=cfg["observations"];lines=Dict(String(_required(l,"name"))=>l for l in cfg["lines"])
    for raw in entries
        _check_keys(raw,_OBSERVATION_KEYS,"observation $(_required(raw,"name"))")
        # the files of a PSF or a response, relative to this file (map_to_box reads a PSF before the run resolves paths)
        for key in ("psf","spectral_response")
            p=get(raw,key,nothing);p isa AbstractDict && haskey(p,"file") && !isabspath(p["file"]) &&
                (raw[key]=merge(Dict{String,Any}(p),Dict{String,Any}("file"=>normpath(joinpath(base,p["file"])))))
        end
        haskey(raw,"view") && !flat && throw(ArgumentError("observation $(raw["name"]): view = {mu, ...} is a flat view: set "*
            "geometry = \"cartesian\", or give its pointing"))
        haskey(lines,_required(raw,"line")) || throw(ArgumentError("observation $(raw["name"]): line $(raw["line"]) is not in [[lines]]"))
    end
    forward=get(cfg,"mode","inversion")=="forward" || get(get(cfg,"solver",Dict()),"max_iterations",nothing)==0
    names=[String(raw["name"]) for raw in entries]
    length(unique(names))==length(names) && !(NORMAL_VIEW in names) && !("sun" in names) || throw(ArgumentError("observation names must be "*
        "unique, and not \"$NORMAL_VIEW\" or \"sun\""))
    for raw in entries
        haskey(raw,"file") || forward || throw(ArgumentError("observation $(raw["name"]) has no file: only a forward run synthesizes "*
            "an observation without one"))
    end
    os=[_entry_observation(raw,base) for raw in entries];crops=[_entry_crop(raw,o) for (raw,o) in zip(entries,os)]
    responses=[_entry_response(raw,o) for (raw,o) in zip(entries,os)]
    # one Stokes set for the run
    stokes=[Symbol.(get(raw,"stokes",String.(o.stokes))) for (raw,o) in zip(entries,os)]
    for (raw,o,s) in zip(entries,os,stokes)
        issubset(s,o.stokes) || throw(ArgumentError("observation $(raw["name"]): stokes = $(String.(s)), but its file has $(String.(o.stokes))"))
        s==stokes[1] || throw(ArgumentError("observations $(entries[1]["name"]) and $(raw["name"]) have the Stokes components "*
            "$(String.(stokes[1])) and $(String.(s)); a run fits one set: choose it with stokes in each"))
    end
    units=Symbol(get(get(cfg,"outputs",Dict()),"intensity_units","si"));haskey(INTENSITY_UNITS,units) || throw(ArgumentError(
        "outputs.intensity_units must be \"si\" or \"cgs\""))
    si=[_si_per_unit(o.unit) for o in os]
    for (name,line) in lines
        of=findall(raw->raw["line"]==name,entries);isempty(of) && throw(ArgumentError("line $name has no observation"))
        _line_grid!(line,os[of],responses[of]);get!(line,"sources",[Dict{String,Any}("mode"=>"ffno")])
        haskey(line,"normalization") && continue
        k=findfirst(i->si[i]!==nothing,of);k===nothing && throw(ArgumentError("line $name: its data are relative "*
            "($(join(unique("\"$(os[i].unit)\"" for i in of),", "))): give normalization, the quiet Sun's continuum in "*
            "[outputs] intensity_units"))
        any(i->haskey(entries[i],"file"),of) || throw(ArgumentError("line $name: its observations have no file: give normalization"))
        line["normalization"]=_observed_continuum(os[of[k]],crops[of[k]]...,si[of[k]];mask=get(entries[of[k]],"mask",nothing))*
            INTENSITY_UNITS[units][2]
    end
    wcs=[_cropped_wcs(o,xr,yr) for (o,(xr,yr)) in zip(os,crops)]
    views,seen,spatials=flat ? _flat_geometry!(cfg,entries,os,wcs,crops) : _spherical_geometry(entries,os,wcs,crops)
    datasets=Dict{String,Any}[]
    for (raw,o,(xr,yr),(response,_,_),unit,view,spatial) in zip(entries,os,crops,responses,si,seen,spatials)
        name=String(raw["name"]);common=Dict{String,Any}("name"=>name,"view"=>view,"lines"=>[String(raw["line"])],
            "weight"=>Float64(get(raw,"weight",1.0)),"wavelength_angstrom"=>1e10.*sort(o.wavelength_m),"spectral_response"=>_sorted_response(response,o.wavelength_m),
            "include_periodic_fill"=>Bool(get(raw,"include_periodic_fill",false)))
        for key in ("flat_drift_pixels","frame_reference"); haskey(spatial,key) && (common[key]=pop!(spatial,key)); end
        common["spatial"]=spatial;push!(datasets,common);haskey(raw,"file") || continue
        # data × scale: in units of the line's normalization
        scale=if haskey(raw,"continuum")
            c=Float64(raw["continuum"]);isfinite(c) && c>0 || throw(ArgumentError("observation $name: continuum must be positive"));1/c
        elseif unit!==nothing
            unit*INTENSITY_UNITS[units][2]/Float64(lines[raw["line"]]["normalization"])
        elseif uppercase(o.unit)=="I_CONT"
            1.0
        else
            throw(ArgumentError("observation $name: its intensities are in \"$(o.unit)\": give continuum, the quiet Sun's "*
                "continuum in that unit"))
        end
        data=Dict{String,Any}("file"=>o.path,"scan"=>o.scan,"group"=>String(get(raw,"group","")),
            "storage_order"=>String(get(raw,"storage_order","python")),"x"=>[first(xr),last(xr)],"y"=>[first(yr),last(yr)],"scale"=>scale,
            "rotation_m_s"=>_rotation_velocity(o,(first(xr)+last(xr))/2,(first(yr)+last(yr))/2))
        haskey(raw,"mask") && (data["mask"]=String(raw["mask"]))
        if haskey(raw,"noise")
            data["noise"]=_entry_noise(raw["noise"],length(stokes[1]),name)
            data["noise_at"]=[Dict{String,Any}("angstrom"=>Float64.(_required(n,"angstrom")),
                "noise"=>_entry_noise(_required(n,"noise"),length(stokes[1]),name)) for n in get(raw,"noise_at",Any[])]
        elseif haskey(raw,"noise_at")
            throw(ArgumentError("observation $name: noise_at changes noise at some wavelengths: give noise too"))
        elseif !o.has_sigma && !forward
            throw(ArgumentError("observation $name: its file does not say how noisy the data are; give noise = 0.005 (a "*
                "fraction of the continuum), or one value per Stokes component"))
        end
        common["observation"]=data
    end
    # the observer whose frame the user works in: the first observation's unless [frame] reference names another or "sun"
    # (a Cartesian run has taken it already: _flat_geometry!)
    if !flat
    frame=_check_keys(get(cfg,"frame",Dict{String,Any}()),("reference",),"[frame]")
    reference=String(get(frame,"reference",names[1]))
    reference=="sun" || reference in names || throw(ArgumentError("[frame] reference = \"$reference\" is not an observation "*
        "($(join(names,", "))) or \"sun\""))
    reference=="sun" || (get!(cfg,"spherical",Dict{String,Any}())["reference"]=reference);delete!(cfg,"frame")
    end
    delete!(cfg,"observations")
    cfg["views"]=views;cfg["datasets"]=datasets
    get!(cfg,"observation",Dict{String,Any}())["stokes"]=String.(stokes[1])
    cfg
end

"""A response with a file of transmissions per measured sample, its rows put in the order of the sorted wavelengths the
data are read in (`_read_observation_dataset`); other responses as they are."""
function _sorted_response(response,wavelength)
    haskey(response,"file") && String(response["type"])=="file" && !issorted(wavelength) || return response
    merge(response,Dict{String,Any}("row_order"=>sortperm(wavelength)))
end

"""The image WCS of an observation's crop (empty without one)."""
function _cropped_wcs(o,xr,yr)
    wcs=copy(o.wcs);isempty(wcs) && return wcs
    wcs["CRPIX1"]=Float64(wcs["CRPIX1"])-(first(xr)-1);wcs["CRPIX2"]=Float64(wcs["CRPIX2"])-(first(yr)-1)
    wcs
end

"""The spherical views of the entries, one per observer, the view of each and its dataset's `spatial` keys."""
function _spherical_geometry(entries,os,wcs,crops)
    views=[Dict{String,Any}("name"=>String(raw["name"]),"geometry"=>"spherical","observer_hgs"=>Dict{String,Any}("lon_deg"=>o.observer[1],
        "lat_deg"=>o.observer[2],"distance_m"=>o.observer[3])) for (raw,o) in zip(entries,os)]
    spatials=[merge(Dict{String,Any}("wcs"=>w,"nx"=>length(xr),"ny"=>length(yr),
        "integration_subpixels"=>Int(get(raw,"integration_subpixels",1))),_entry_psf(raw,o)) for (raw,o,w,(xr,yr)) in zip(entries,os,wcs,crops)]
    views,[v["name"] for v in views],spatials
end

"""The Cartesian views of the entries, each once and the normal view (μ = 1) not among them, the view of each entry and its
dataset's `spatial` keys. The reference (`[frame] reference`: an observation, by default the first, or `"sun"`) is the
run's main view, along which its columns run; `"sun"` keeps them vertical."""
function _flat_geometry!(cfg,entries,os,wcs,crops)
    names=[String(raw["name"]) for raw in entries];reference=String(get(pop!(cfg,"frame",Dict{String,Any}()),"reference",names[1]))
    reference=="sun" || reference in names || throw(ArgumentError("[frame] reference = \"$reference\" is not an observation "*
        "($(join(names,", "))) or \"sun\""))
    first_=something(findfirst(==(reference),names),1);given=[haskey(raw,"view") for raw in entries]
    any(given) && !all(given) && throw(ArgumentError("in Cartesian geometry the observations have all a pointing or all a view"))
    shapes=[length.(c) for c in crops]
    flats=all(given) ? [_flat_from_view(raw,all(>(0),s) ? s : nothing) for (raw,s) in zip(entries,shapes)] :
        _flat_from_pointing(names,ZenithalWCS.(wcs),shapes,[SolarObserver(;lon_deg=o.observer[1],lat_deg=o.observer[2],
            distance_m=o.observer[3]) for o in os],first_)
    views=Dict{String,Any}[];seen=String[]
    for (i,f) in enumerate(flats)
        j=findfirst(==(f.view),[flats[k].view for k in 1:i-1])
        push!(seen,is_vertical(f.view) ? NORMAL_VIEW : j===nothing ? names[i] : seen[j])
        !is_vertical(f.view) && j===nothing && push!(views,Dict{String,Any}("name"=>names[i],"geometry"=>"cartesian",
            "mu"=>f.view.mu,"azimuth_deg"=>f.view.azimuth_deg))
    end
    spatials=map(entries,os,flats,shapes) do raw,o,f,(nx,ny)
        s=merge(Dict{String,Any}("pixel_m"=>f.pixel_m,"roll_deg"=>f.roll_deg,"flip"=>String(f.flip),"offset_m"=>collect(f.offset_m),
            "nx"=>nx,"ny"=>ny,"integration_subpixels"=>Int(get(raw,"integration_subpixels",1))),_flat_psf(_entry_psf(raw,o),f))
        f.center_pixel===nothing || (s["center_pixel"]=collect(f.center_pixel))
        f.drift_pixels===nothing || !isfinite(f.drift_pixels) || (s["flat_drift_pixels"]=f.drift_pixels)
        s
    end
    reference=="sun" || (spatials[first_]["frame_reference"]=true)      # its image axes are the frame's (`_reference_frame`)
    # the columns are the reference's pixels; an input with its own x axis, or a snapshot, brings its spacing
    reference=="sun" || (cfg["observation"]=Dict{String,Any}("view"=>seen[first_]))
    r=flats[first_];atmos=get(cfg,"atmosphere",Dict{String,Any}())
    if lowercase(String(get(atmos,"atmos_model_format","hdf5")))=="hdf5" && !haskey(get(atmos,"datasets",Dict()),"x_m")
        g=get(cfg,"grid",Dict());dx,dy=_flat_spacing(r;dx=get(g,"dx_m",nothing),dy=get(g,"dy_m",nothing))
        grid=get!(cfg,"grid",Dict{String,Any}());grid["dx_m"]=dx;grid["dy_m"]=dy
    end
    views,seen,spatials
end

"""The noise of each of the `n` Stokes components, from one number or one per component."""
function _entry_noise(value,n,name)
    v=value isa Real ? fill(Float64(value),n) : Float64.(value)
    length(v)==n && all(x->isfinite(x) && x>0,v) || throw(ArgumentError("observation $name: noise is one positive number or $n, "*
        "one per Stokes component, got $value"))
    v
end

"""The data of an expanded observation, in units of its line's normalization, wavelengths increasing; samples the file has
no data for are masked."""
function _read_observation_dataset(d,stokes::StokesSet)
    e=d["observation"];o=open_observation(e["file"];scan=e["scan"],group=e["group"],storage_order=e["storage_order"]);order=sortperm(o.wavelength_m);wave=o.wavelength_m[order]
    s=[findfirst(==(c),o.stokes) for c in stokes.components];xr=e["x"][1]:e["x"][2];yr=e["y"][1]:e["y"][2]
    tolsxy(a)=permutedims(a[:,:,order,s],(3,4,1,2)).*e["scale"]
    intensity=tolsxy(read_observation(o;x=xr,y=yr))
    sigma=if haskey(e,"noise")
        σ=[e["noise"][k] for _ in wave,k in eachindex(s)]
        for n in e["noise_at"],(l,λ) in enumerate(wave)
            # the limits inclusive to the round-off of metres to Å (6173.3e-10 m is 6173.300000000001 Å)
            n["angstrom"][1]*(1-1e-12)<=1e10λ<=n["angstrom"][2]*(1+1e-12) && (σ[l,:].=n["noise"])
        end
        repeat(reshape(σ,size(σ)...,1,1),1,1,length(xr),length(yr))
    else
        tolsxy(h5open(f->_hdf5_scan(_hdf5_group(f,o.source.group)["sigma"],xr,yr,o.scan,o.source.julia),o.path,"r"))
    end
    valid=isfinite.(intensity).&isfinite.(sigma).&(sigma.>0);intensity[.!valid].=0;sigma[.!valid].=1
    mask=haskey(e,"mask") ? permutedims(read_observation_mask(o,e["mask"];x=xr,y=yr)[:,:,order,s],(3,4,1,2)).*valid : Float64.(valid)
    any(>(0),mask) || throw(ArgumentError("observation $(d["name"]): no data in its crop"))
    (intensity=intensity,sigma=sigma,mask=mask,wavelength=wave)
end

"""
Plans the box of an expanded configuration when `[spherical.box]` does not give it, and writes it there with `[grid]`
(`dx_m`, `dy_m` given there are kept): the first observation sets the centre and the rotation, the finest footprint of all
of them the spacing, and the box holds every observation's rays.
"""
function _plan_observation_box!(cfg,base;margin_cells::Integer=2)
    haskey(get(cfg,"spherical",Dict()),"box") && return cfg
    mc=_multi_camera_config!(deepcopy(cfg),base;forward_only=true);s=mc.spherical;ncart=length(mc.views)
    mesh=_population_mesh(get(cfg,"population",Dict{String,Any}()),_configured_vertical(_required(cfg,"atmosphere"));spherical=true)
    mesh===nothing && throw(ArgumentError("planning the box needs the fixed population mesh ([population.mesh]), or give [spherical.box]"))
    z=reverse(Float64.(population_mesh(mesh)));grid=get!(cfg,"grid",Dict{String,Any}())
    views=map(enumerate(mc.view_names[ncart+1:end])) do (v,name)
        sets=[d for d in mc.datasets if d["view"]==name];headers=[_spherical_pointing(d) for d in sets]
        observer=_spherical_observer(name,mc.spherical_views[v],[(d["name"],h) for (d,h) in zip(sets,headers)])
        kernels=Matrix{Float64}[];detectors=map(sets,headers) do d,h
            wcs=ZenithalWCS(h);k=d["spatial"]["integration_subpixels"]
            push!(kernels,_spherical_psf(d,detector_pixel_angle(wcs),k,observer.distance_m))
            SphericalDetector(wcs,_detector_shape(d,h,nothing)...;integration=k,halo=(size(last(kernels)).-1).÷2)
        end
        (;observer,detectors,kernels)
    end
    dx,dy=get(grid,"dx_m",nothing),get(grid,"dy_m",nothing)
    plan(v;kw...)=plan_spherical_box(v.observer,v.detectors,v.kernels,z;rsun_m=s.rsun_m,max_step_m=s.max_step_m,margin_cells,kw...).view.box
    b=plan(views[1];dx_m=dx,dy_m=dy)
    if length(views)>1
        center=(b.lon,b.lat);rotation=b.rotation;all_=[b;[plan(v;center,rotation,dx_m=dx,dy_m=dy) for v in views[2:end]]]
        dx,dy=minimum(x.dx_m for x in all_),minimum(x.dy_m for x in all_)
        all_=[plan(v;center,rotation,dx_m=dx,dy_m=dy) for v in views]
        b=SphericalBox(b.lon,b.lat;rotation,rsun_m=s.rsun_m,dx_m=dx,dy_m=dy,nx=maximum(x.nx for x in all_),ny=maximum(x.ny for x in all_))
    end
    get!(cfg,"spherical",Dict{String,Any}())["box"]=Dict{String,Any}("center_hgs_deg"=>[rad2deg(b.lon),rad2deg(b.lat)],
        "rotation_deg"=>rad2deg(b.rotation),"nx"=>b.nx,"ny"=>b.ny)
    grid["dx_m"]=b.dx_m;grid["dy_m"]=b.dy_m
    cfg
end

# the keys `[[observations]]`, `[frame]`, `[outputs] views` and `[[lines]]` replaced: (table, key or nothing, what to write now)
const _REMOVED_KEYS=(
    (nothing,"regions","write each spectral window as [[lines]] with a name (without psf_type and psf_file)"),
    (nothing,"datasets","describe each data file, or instrument to synthesize, in [[observations]]"),
    (nothing,"views","[[observations]] say where they are seen from; list views no observation has in [outputs] views"),
    ("inputs","observation_file","name the file in [[observations]] (file)"),
    ("observation","datasets","an [[observations]] file has intensity and sigma under these names; a mask or noise_at replaces the weights"),
    ("observation","gaussian_psf","give spectral_response and psf in [[observations]]"),
    ("observation","view","the reference observation is the main view: [frame] reference"),
    ("observation","stokes","give stokes in [[observations]], or [physics] stokes in a run without observations"),
    ("observation",nothing,"the data and their geometry are in [[observations]]"),
    ("atmosphere","columns","[frame] reference = \"sun\" keeps the columns of a Cartesian run vertical; an observation's name runs them along its line of sight"),
    ("outputs","normal_view","[outputs] views = [\"normal\"] writes the view from directly above"))

"""Refuses the keys a user no longer writes, naming what replaced them (docs/views.md)."""
function _refuse_removed_keys(cfg)
    for (table,key,now) in _REMOVED_KEYS
        t=table===nothing ? cfg : get(cfg,table,nothing);t isa AbstractDict || continue
        found=key===nothing ? true : haskey(t,key)
        found && throw(ArgumentError((table===nothing ? "[[$key]]" : key===nothing ? "[$table]" : "[$table] $key")*" was removed: $now"))
    end
    cfg
end

"""A run without `[[observations]]`: lines of the FFNO by default, and the Stokes set of `[physics] stokes`. It has nothing to
fit and no frame but the vertical."""
function _plain_run!(cfg)
    haskey(cfg,"frame") && throw(ArgumentError("[frame] refers to [[observations]], and there are none"))
    get(cfg,"mode","inversion")=="forward" || get(get(cfg,"solver",Dict()),"max_iterations",nothing)==0 || throw(ArgumentError(
        "an inversion fits [[observations]], and there are none"))
    haskey(cfg,"lines") || throw(ArgumentError("give the spectral windows to synthesize as [[lines]]"))
    foreach(l->get!(l,"sources",[Dict{String,Any}("mode"=>"ffno")]),cfg["lines"])
    cfg["observation"]=Dict{String,Any}("stokes"=>pop!(get(cfg,"physics",Dict{String,Any}()),"stokes",["I"]))
    cfg
end

"""The run configuration of a TOML file, its `[[observations]]` expanded, and whether it had any. `expanded`: the file may be
in the internal form already (`load_expanded_config`)."""
function _read_run_toml(path;expanded::Bool=false)
    cfg=TOML.parsefile(path);observed=haskey(cfg,"observations")
    if !expanded
        _refuse_removed_keys(cfg);observed || _plain_run!(cfg)
        observed && haskey(get(cfg,"physics",Dict()),"stokes") && throw(ArgumentError("[physics] stokes is for runs without "*
            "observations: give stokes in [[observations]]"))
    end
    _expand_observations!(cfg,dirname(abspath(path)));_expand_output_views!(cfg)
    cfg,observed
end

"""`[grid]` of a run with `[[observations]]`: the spacing of the box its initial atmosphere file records."""
function _observation_grid!(cfg)
    file=get(get(cfg,"inputs",Dict()),"initial_atmosphere_file",nothing);file isa AbstractString && isfile(file) || return cfg
    box=read_spherical_box(file);box===nothing && return cfg
    grid=get!(cfg,"grid",Dict{String,Any}());get!(grid,"dx_m",box.dx_m);get!(grid,"dy_m",box.dy_m)
    cfg
end
