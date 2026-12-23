# Observation files of every kind an `[[observations]]` entry names, read into one description: what the file says about
# the data (wavelengths, Stokes components, scans), where the instrument pointed (a TAN WCS of the images) and who looked
# (the observer), so that the user does not write any of it. Opening reads headers and tables only; `read_observation`
# reads one scan on a pixel crop.
#   fits      SOLARNET cubes: SSTRED's `_im.fits` (the pointing, wavelengths and times in its WCS-TAB table; air wavelengths
#             although the axis is called WAVE), or an image WCS (HPLN-TAN, HPLT-TAN) with a linear wavelength axis, WAVE
#             (vacuum, as the FITS standard defines it) or AWAV (air); Solar Orbiter/PHI's level-2 Stokes files;
#             SDO/HMI's hmi.S_720s, one file per filter position and Stokes component
#   hdf5      intensity (time, Stokes, wavelength, y, x), or without time; wavelength_m, optional sigma; WCS keys as attributes;
#             at the root of the file, or in a group of it
#   lapalma   `.icube`/`.fcube` with the sidecar (LaPalma.jl): no pixel scale and no orientation

"""One observation: `dims` = (nx, ny, wavelengths, Stokes, scans); `wavelength_m` in air; `wcs`, the image WCS of the scan
as FITS keys (empty when the file has none); `observer`, HGS longitude, latitude [deg] and distance [m], or `nothing`;
`center_arcsec`, the field centre when that alone is known; `prefilter`, centre and FWHM [m]; `notes`, what was derived."""
struct ObservationFile
    path::String
    format::Symbol
    dims::NTuple{5,Int}
    scan::Int
    wavelength_m::Vector{Float64}
    stokes::Vector{Symbol}
    wcs::Dict{String,Any}
    observer::Union{Nothing,NTuple{3,Float64}}
    center_arcsec::Union{Nothing,NTuple{2,Float64}}
    date::Union{Nothing,DateTime}
    instrument::Union{Nothing,Symbol}
    prefilter::Union{Nothing,NTuple{2,Float64}}
    unit::String
    has_sigma::Bool
    source::Any                                  # the La Palma cube; the FITS axes' order; the HDF5 group ("" at the root) and axis order
end

"""
    earth_observer(date) -> (lon_deg, lat_deg, distance_m)

The Earth's centre in heliographic Stonyhurst coordinates (longitude 0) at `date` (UTC): the latitude B₀ and the distance
from the low-precision solar coordinates of Meeus, Astronomical Algorithms, ch. 25 and 29 (0.01° and 10⁻⁴ au).
"""
function earth_observer(date::DateTime)
    jd=datetime2julian(date);T=(jd-2451545)/36525
    L=280.46646+36000.76983T+0.0003032T^2;M=357.52911+35999.05029T-0.0001537T^2;e=0.016708634-0.000042037T-0.0000001267T^2
    C=(1.914602-0.004817T-0.000014T^2)*sind(M)+(0.019993-0.000101T)*sind(2M)+0.000289sind(3M)
    lambda=L+C-0.00569-0.00478sind(125.04-1934.136T)
    distance=1.000001018*(1-e^2)/(1+e*cosd(M+C))
    node=73.6667+1.3958333*(jd-2396758)/36525              # of the solar equator on the ecliptic, inclination 7.25°
    (0.0,asind(sind(lambda-node)*sind(7.25)),distance*ASTRONOMICAL_UNIT_M)
end

"""The TAN WCS (FITS keys) of an nx × ny image whose first and last pixel centres lie at the helioprojective `corners`
[arcsec]: (x, y) at pixels (1, 1), (nx, 1), (1, ny), (nx, ny)."""
function _corner_wcs(corners,nx,ny)
    c11,cn1,c1n,cnn=corners;center=(c11.+cn1.+c1n.+cnn)./4
    dx=(cn1.-c11.+cnn.-c1n)./(2(nx-1));dy=(c1n.-c11.+cnn.-cn1)./(2(ny-1))      # one pixel along each image axis
    Dict{String,Any}("CTYPE1"=>"HPLN-TAN","CTYPE2"=>"HPLT-TAN","CUNIT1"=>"arcsec","CUNIT2"=>"arcsec","CRPIX1"=>(nx+1)/2,
        "CRPIX2"=>(ny+1)/2,"CRVAL1"=>center[1],"CRVAL2"=>center[2],"CD1_1"=>dx[1],"CD1_2"=>dy[1],"CD2_1"=>dx[2],"CD2_2"=>dy[2])
end

"""The kind of an observation file, from its first bytes."""
function observation_format(path)
    isfile(path) || throw(ArgumentError("observation file not found: $path"))
    head=open(io->read(io,9),path)
    startswith(String(copy(head)),"SIMPLE  =") && return :fits
    length(head)>=8 && head[1:8]==UInt8[0x89,0x48,0x44,0x46,0x0d,0x0a,0x1a,0x0a] && return :hdf5
    is_lapalma(path) && return :lapalma
    throw(ArgumentError("$path is not a FITS, HDF5 or La Palma file"))
end

"""
    open_observation(path; scan=1, group="", storage_order="python") -> ObservationFile

What the file says about scan `scan` (1-based). An observer not in the file is the Earth at the date, for data of
ground-based and Earth-orbiting instruments; a file that names another spacecraft must give HGLN_OBS, HGLT_OBS, DSUN_OBS.
`group`: the group of an HDF5 file that holds the observation; attributes it does not have are the file's.
`storage_order`: `"julia"` for an HDF5 file with the axes as HDF5.jl shows them, such as FFNOInversion's output files.
"""
function open_observation(path::AbstractString;scan::Integer=1,group::AbstractString="",storage_order::AbstractString="python")
    f=observation_format(path)
    f===:hdf5 || isempty(group) || throw(ArgumentError("$path: only an HDF5 file has groups"))
    storage_order in ("python","julia") || throw(ArgumentError("storage_order must be \"python\" or \"julia\""))
    f===:fits && occursin(r"hmi\.S_\d+s.*[IQUV][0-5]\.fits",basename(path)) && return _open_hmi_observation(String(path),Int(scan))
    f===:fits ? _open_fits_observation(String(path),Int(scan)) : f===:hdf5 ? _open_hdf5_observation(String(path),Int(scan),String(group),storage_order=="julia") :
        _open_lapalma_observation(String(path),Int(scan))
end
"""The air wavelength [nm] whose vacuum wavelength (`_air_to_vacuum_nm`) is `v`, to round-off: a synthesis written in vacuum
comes back on its own air grid (`_vacuum_to_air_nm` is that inverse to only ~1e-9)."""
function _air_of_vacuum_nm(v)
    a=_vacuum_to_air_nm(v)
    for _ in 1:4; a-=_air_to_vacuum_nm(a)-v; end
    a
end
_check_scan(path,scan,n)=1<=scan<=n || throw(ArgumentError("$path: scan $scan of $n"))
_iso_date(s)=(t=tryparse(DateTime,first(strip(String(s)),19));t)
_header_get(h,k)=haskey(h,k) && h[k]!==nothing && h[k]!="" ? h[k] : nothing

const _EARTH_BOUND=("SST","SWEDISH","DKIST","GREGOR","GONG","SDO","HMI","AIA","HINODE","IRIS","CRISP","CHROMIS","EARTH")
"""The observer of a header: its HGLN_OBS, HGLT_OBS, DSUN_OBS; else (Earth-bound instruments) the Earth at `date`."""
function _header_observer(path,h,date)
    k=("HGLN_OBS","HGLT_OBS","DSUN_OBS");have=map(x->_header_get(h,x)!==nothing,k)
    all(have) && return Tuple(Float64.(getindex.(Ref(h),k)))
    where_=uppercase(join((String(string(something(_header_get(h,x),""))) for x in ("TELESCOP","INSTRUME","OBSRVTRY")),' '))
    any(x->occursin(x,where_),_EARTH_BOUND) && date!==nothing || return nothing
    earth_observer(date)
end

"""The observer's velocity [m/s] away from the point (tx, ty) [rad] of the Sun, from the header's velocity relative to the
Sun (radial outward, westward, northward)."""
_receding(number,tx,ty)=number("OBS_VR")-number("OBS_VW")*tx-number("OBS_VN")*ty

# HMI's six filter positions, I0 at +172 mÅ to I5 at -172 mÅ from 6173.3433 Å (Schou et al. 2012, Sol. Phys. 275, 229)
const _HMI_WAVELENGTH_M=(6173.3433 .+(172.0 .-68.8 .*(0:5))./1e3).*1e-10

"""
An SDO/HMI Stokes set (`hmi.S_720s`): 24 FITS files named `...I0.fits` to `...V5.fits`, of which `path` is any one. The
filter positions are put in order of wavelength and corrected for SDO's velocity away from the field centre, to an
observer at rest. Intensities are in DN/s.
"""
function _open_hmi_observation(path,scan)
    m=match(r"^(.*[._])([IQUV])([0-5])(\.fits(?:\.gz)?)$",path)
    m===nothing && throw(ArgumentError("$path: an HMI Stokes set is named by one of its files, ....I0.fits to ....V5.fits"))
    files=[string(m[1],s,i,m[4]) for i in 5:-1:0,s in "IQUV"];missing_=filter(!isfile,vec(files))      # ascending wavelength
    isempty(missing_) || throw(ArgumentError("$path: $(length(missing_)) of the 24 files of this HMI set are missing, e.g. $(first(missing_))"))
    _check_scan(path,scan,1);shape,h=_hmi_image(files[1],hdu->(size(hdu),FITSIO.read_header(hdu)))
    number(k)=(v=_header_get(h,k);v===nothing ? throw(ArgumentError("$path: no $k in the header")) : Float64(v))
    wcs=Dict{String,Any}(k=>h[k] for k in keys(h) if occursin(_IMAGE_WCS_KEY,k));nx,ny=shape
    tx,ty=pixel_to_world(ZenithalWCS(wcs),(nx+1)/2,(ny+1)/2);date=_iso_date(something(_header_get(h,"DATE-OBS"),""))
    # SDO is within 0.02° of the Earth's Stonyhurst longitude; its headers give Carrington coordinates
    ObservationFile(path,:hmi,(nx,ny,6,4,1),scan,reverse(_HMI_WAVELENGTH_M)./(1+_receding(number,tx,ty)/299792458.0),
        [:I,:Q,:U,:V],wcs,(0.0,number("CRLT_OBS"),number("DSUN_OBS")),nothing,date,:hmi,nothing,
        strip(string(something(_header_get(h,"BUNIT"),""))),false,files)
end
"""`f` of the image HDU of an HMI file (the second when it is compressed)."""
_hmi_image(f,file)=FITSIO.FITS(g->f(g[findfirst(i->g[i] isa FITSIO.ImageHDU && ndims(g[i])==2,1:length(g))]),file)
_hmi_image(file::String,f)=_hmi_image(f,file)

const _IMAGE_WCS_KEY=r"^(CTYPE|CUNIT|CRPIX|CRVAL|CDELT)[12]$|^(PC|CD)[12]_[12]$|^CROTA2$|^LONPOLE$"

# PHI's filtergraph: the wavelengths of its tables hold at 61 °C and move with the temperature of its oven. The slope is
# within the flight model's calibration, 37.9 ± 4.9 mÅ/K (Solanki et al. 2020, A&A 642, A11); slope and reference put the
# line of a 2022-03-08 file (56 °C, the spacecraft approaching the Sun at 22 km/s) 0.13 km/s from its place, 9 km/s without.
const _PHI_REFERENCE_C=61.0
const _PHI_SLOPE_M_PER_C=37.625e-13

"""
A PHI level-2 Stokes file (`solo_L2_phi-hrt-stokes_*`, `phi-fdt-stokes`): axes (wavelength, Stokes, x, y), of which the header
names the image's only (CTYPE1, CTYPE2, though they are the array's third and fourth). The wavelengths are the
filtergraph's settings (table PHI_PERIMAGE_information), corrected for its temperature and for the spacecraft's velocity
relative to the Sun toward the field centre, so that they are those of an observer at rest. Intensities are in units of the
quiet Sun's continuum (BUNIT I_CONT).
"""
function _open_phi_observation(path,f,h,shape,scan)
    length(shape)==4 && shape[2]==4 || throw(ArgumentError("$path: a PHI Stokes file has the axes wavelength, four Stokes, x, y; "*
        "this one has size $shape (take the phi-hrt-stokes or phi-fdt-stokes product)"))
    _check_scan(path,scan,1);nl,ns,nx,ny=shape
    set=parse.(Int,strip.(string.(read(f["PHI_PERIMAGE_information"],"PHI_FG_setWavelength"))))     # mÅ, one per exposure
    groups=Vector{Int}[];for v in set; isempty(groups) || abs(v-last(groups)[1])>10 ? push!(groups,[v]) : push!(last(groups),v); end
    length(groups)==nl || throw(ArgumentError("$path: $(length(groups)) filtergraph settings for $nl wavelengths"))
    number(k)=(v=_header_get(h,k);v===nothing ? throw(ArgumentError("$path: no $k in the header")) : Float64(v))
    wcs=Dict{String,Any}(k=>h[k] for k in keys(h) if occursin(_IMAGE_WCS_KEY,k))
    tx,ty=pixel_to_world(ZenithalWCS(wcs),(nx+1)/2,(ny+1)/2)
    correction=(number("FGOV1PT1")-_PHI_REFERENCE_C)*_PHI_SLOPE_M_PER_C
    wave=[(sum(g)/length(g)*1e-13+correction)/(1+_receding(number,tx,ty)/299792458.0) for g in groups]
    date=_iso_date(something(_header_get(h,"DATE-AVG"),_header_get(h,"DATE-OBS"),""))
    ObservationFile(path,:fits,(nx,ny,nl,ns,1),scan,wave,[:I,:Q,:U,:V],wcs,_header_observer(path,h,date),nothing,date,
        occursin("FDT",uppercase(string(h["DETECTOR"]))) ? :phi_fdt : :phi_hrt,nothing,strip(string(something(_header_get(h,"BUNIT"),""))),
        false,[:wave,:stokes,:x,:y])
end

function _open_fits_observation(path,scan)
    FITSIO.FITS(path) do f
        hdu=f[1];h=FITSIO.read_header(hdu);n=ndims(hdu);shape=size(hdu)
        uppercase(strip(string(something(_header_get(h,"INSTRUME"),""))))=="PHI" && return _open_phi_observation(path,f,h,shape,scan)
        role(i)=(t=uppercase(first(split(string(something(_header_get(h,"CTYPE$i"),"")),'-')));
            t in ("HPLN","SOLX") ? :x : t in ("HPLT","SOLY") ? :y : t in ("WAVE","AWAV") ? :wave : t=="STOKES" ? :stokes :
            t in ("UTC","TIME","TAI") ? :time : :unknown)
        roles=[role(i) for i in 1:n];bad=[i for i in 1:n if roles[i]===:unknown && shape[i]>1]
        isempty(bad) || throw(ArgumentError("$path: axis $(first(bad)) has CTYPE $(repr(_header_get(h,"CTYPE$(first(bad))"))); "*
            "an observation's axes are HPLN, HPLT, WAVE, STOKES and UTC"))
        axis(r)=findfirst(==(r),roles);len(r)=(i=axis(r);i===nothing ? 1 : shape[i])
        axis(:x)===nothing || axis(:y)===nothing ? throw(ArgumentError("$path: no HPLN and HPLT image axes")) : nothing
        (axis(:x),axis(:y))==(1,2) || throw(ArgumentError("$path: x and y are axes $(axis(:x)) and $(axis(:y)); give the image "*
            "cube (SSTRED's _im.fits), whose first two axes are x and y, not the spectral one (_sp.fits)"))
        nx,ny,nl,ns,nt=len(:x),len(:y),len(:wave),len(:stokes),len(:time);_check_scan(path,scan,nt)
        date=_iso_date(something(_header_get(h,"DATE-AVG"),_header_get(h,"DATE-OBS"),""));wave_axis=axis(:wave)
        tab=something(_header_get(h,"PS1_0"),"");wcs=Dict{String,Any}();wave=Float64[]
        # the axis's frame: WAVE is vacuum and AWAV air (FITS standard), but SSTRED writes air wavelengths in its WAVE table
        # (the line cores of its cubes lie at the laboratory air wavelengths)
        vacuum=wave_axis!==nothing && startswith(uppercase(strip(string(_header_get(h,"CTYPE$wave_axis")))),"WAVE")
        if occursin("TAB",string(_header_get(h,"CTYPE1"))) && !isempty(tab)          # SSTRED: coordinates in a table
            vacuum=false
            name=String(h["PS1_1"]);parts=split(name,'+');c=read(f[String(tab)],name)
            i(p)=(k=findfirst(==(p),parts);k===nothing ? throw(ArgumentError("$path: no $p in the coordinate table $name")) : k)
            length(c)==length(parts)*4*nl*nt || throw(ArgumentError("$path: coordinate table of size $(size(c)) for a "*
                "cube of $nl wavelengths and $nt scans"))
            c=reshape(c,length(parts),2,2,nl,nt);middle=(nl+1)÷2
            at(a,b)=(c[i("HPLN"),a,b,middle,scan],c[i("HPLT"),a,b,middle,scan])
            wcs=_corner_wcs((at(1,1),at(2,1),at(1,2),at(2,2)),nx,ny);wave=c[i("WAVE"),1,1,:,scan]
            unit=wave_axis===nothing ? "nm" : string(something(_header_get(h,"CUNIT$wave_axis"),"nm"))
            if "TIME" in parts && _header_get(h,"DATEREF")!==nothing
                reference=_iso_date(h["DATEREF"])
                reference===nothing || (date=reference+Millisecond(round(Int,1000sum(c[i("TIME"),1,1,:,scan])/nl)))
            end
        else
            for k in keys(h)
                occursin(_IMAGE_WCS_KEY,k) && (wcs[k]=h[k])
            end
            wave_axis===nothing && throw(ArgumentError("$path: no wavelength axis (CTYPE WAVE)"))
            get_(k,d)=Float64(something(_header_get(h,"$k$wave_axis"),d));unit=string(something(_header_get(h,"CUNIT$wave_axis"),""))
            wave=[get_("CRVAL",NaN)+(k-get_("CRPIX",1))*get_("CDELT",NaN) for k in 1:nl]
        end
        scale=Dict("nm"=>1e-9,"Angstrom"=>1e-10,"angstrom"=>1e-10,"m"=>1.0,"um"=>1e-6)
        haskey(scale,strip(unit)) || throw(ArgumentError("$path: wavelength unit $(repr(unit))"))
        wave=wave.*scale[strip(unit)];all(isfinite,wave) && all(>(0),wave) || throw(ArgumentError("$path: the header gives no wavelengths"))
        vacuum && (wave=_air_of_vacuum_nm.(wave.*1e9).*1e-9)                         # every observation's wavelengths are air
        s=axis(:stokes);components=if s===nothing
            [:I]
        else
            code=[round(Int,Float64(something(_header_get(h,"CRVAL$s"),1))+(k-Float64(something(_header_get(h,"CRPIX$s"),1)))*
                Float64(something(_header_get(h,"CDELT$s"),1))) for k in 1:ns]
            all(in(1:4),code) || throw(ArgumentError("$path: Stokes codes $code are not I, Q, U, V"));[:I,:Q,:U,:V][code]
        end
        p=map(k->_header_get(h,k),("WAVELNTH","WAVEMIN","WAVEMAX","WAVEUNIT"))
        prefilter=any(isnothing,p) ? nothing : (Float64(p[1])*10.0^p[4],(Float64(p[3])-Float64(p[2]))*10.0^p[4])
        instrument=_header_get(h,"INSTRUME");instrument=instrument===nothing ? nothing : Symbol(lowercase(strip(string(instrument))))
        ObservationFile(path,:fits,(nx,ny,nl,ns,nt),scan,wave,components,wcs,_header_observer(path,h,date),nothing,date,
            instrument,prefilter,strip(string(something(_header_get(h,"BUNIT"),""))),false,roles)
    end
end

# HDF5 datasets: (time, Stokes, wavelength, y, x) as NumPy writes them, so (x, y, wavelength, Stokes, time) here, or with
# `julia` in that order here, as FFNOInversion's own output files; the time axis may be missing
_hdf5_shape(d,julia)=(s=julia ? reverse(size(d)) : size(d);ndims(d)==4 ? (s...,1) : s)
function _hdf5_scan(d,x,y,scan,julia)
    julia || return Float64.(ndims(d)==4 ? d[x,y,:,:] : d[x,y,:,:,scan])
    permutedims(Float64.(ndims(d)==4 ? d[:,:,y,x] : d[scan,:,:,y,x]),(4,3,2,1))
end
_hdf5_group(f,group)=isempty(group) ? f : haskey(f,group) ? f[group] : throw(ArgumentError("$(HDF5.filename(f)): no group $group"))
function _open_hdf5_observation(path,scan,group,julia)
    h5open(path,"r") do file
        f=_hdf5_group(file,group)
        haskey(f,"intensity") && haskey(f,"wavelength_m") || throw(ArgumentError("$path: an HDF5 observation holds intensity "*
            "(time, Stokes, wavelength, y, x) and wavelength_m"))
        shape=_hdf5_shape(f["intensity"],julia);length(shape)==5 || throw(ArgumentError("$path: intensity has $(length(shape)) axes, not "*
            "(time, Stokes, wavelength, y, x) or (Stokes, wavelength, y, x)"))
        _check_scan(path,scan,shape[5]);wave=vec(Float64.(read(f["wavelength_m"])))
        length(wave)==shape[3] || throw(DimensionMismatch("$path: $(length(wave)) wavelengths for $(shape[3]) samples"))
        haskey(f,"sigma") && _hdf5_shape(f["sigma"],julia)!=shape && throw(DimensionMismatch("$path: sigma has size "*
            "$(size(f["sigma"])), the intensity $(size(f["intensity"]))"))
        h=Dict{String,Any}(k=>read(a[k]) for a in (attributes(file),attributes(f)) for k in keys(a))
        # vacuum wavelengths (a synthesis written with wavelength_frame = "vacuum") into air, as every observation's
        lowercase(string(get(h,"wavelength_frame","air")))=="vacuum" && (wave=_air_of_vacuum_nm.(wave.*1e9).*1e-9)
        wcs=Dict{String,Any}(k=>v for (k,v) in h if occursin(r"^(CTYPE|CUNIT|CRPIX|CRVAL|CDELT)[12]$|^(PC|CD)[12]_[12]$|^CROTA2$",k))
        date=_iso_date(something(_header_get(h,"DATE-AVG"),_header_get(h,"DATE-OBS"),""))
        # names as an array, or as one string such as "I,Q,U,V" (FFNOInversion's synthesis files)
        names(s)=s isa AbstractString ? split(s,r"[,\s]+";keepempty=false) : vec(collect(s))
        stokes=haskey(h,"stokes") ? Symbol.(names(h["stokes"])) : shape[4]==1 ? [:I] : [:I,:Q,:U,:V][1:min(shape[4],4)]
        length(stokes)==shape[4] || throw(ArgumentError("$path: $(shape[4]) Stokes components, named $(join(stokes,", "))"))
        instrument=_header_get(h,"INSTRUME")
        ObservationFile(path,:hdf5,shape,scan,wave,stokes,wcs,_header_observer(path,h,date),nothing,date,
            instrument===nothing ? nothing : Symbol(lowercase(string(instrument))),nothing,string(get(h,"BUNIT","")),haskey(f,"sigma"),(;group,julia))
    end
end

function _open_lapalma_observation(path,scan)
    c=open_lapalma(path);_check_scan(path,scan,c.nscans);s=c.sidecar
    m=match(r"(\d{4}-\d\d-\d\d)T\d\d:\d\d:\d\d",basename(path));day=m===nothing ? nothing : DateTime(m[1])
    date=day!==nothing && c.times isa AbstractArray{<:Real} && ndims(c.times)==2 ?
        day+Millisecond(round(Int,1000sum(@view c.times[:,scan])/size(c.times,1))) : m===nothing ? nothing : DateTime(m.match)
    center=haskey(s,"xcent0") && haskey(s,"ycent0") ? (Float64(s["xcent0"]),Float64(s["ycent0"])) : nothing
    ObservationFile(path,:lapalma,size(c),scan,c.wavelength_m,c.header.stokes,Dict{String,Any}(),
        date===nothing ? nothing : earth_observer(date),center,date,nothing,nothing,"",false,c)
end

"""
    read_observation(observation; x=1:nx, y=1:ny) -> (x, y, wavelength, Stokes) Float64, NaN where the file has no data

The scan's intensities on the pixels (x, y), in the file's unit.
"""
function read_observation(o::ObservationFile;x::AbstractUnitRange=1:o.dims[1],y::AbstractUnitRange=1:o.dims[2])
    first(x)>=1 && last(x)<=o.dims[1] && first(y)>=1 && last(y)<=o.dims[2] || throw(ArgumentError(
        "$(o.path): pixels $x × $y outside $(o.dims[1]) × $(o.dims[2])"))
    o.format===:lapalma && return Float64.(read_lapalma(o.source;scan=o.scan,x,y))
    if o.format===:hdf5
        return h5open(f->_hdf5_scan(_hdf5_group(f,o.source.group)["intensity"],x,y,o.scan,o.source.julia),o.path,"r")
    end
    if o.format===:hmi
        out=Array{Float64}(undef,length(x),length(y),6,4)
        for s in 1:4,l in 1:6; out[:,:,l,s].=_hmi_image(hdu->read(hdu,x,y),o.source[l,s]); end
        return out
    end
    FITSIO.FITS(f->_read_fits_cube(f[1],o,x,y),o.path)
end
"""The scan's (x, y, wavelength, Stokes) of an HDU with the axes of the observation's own."""
function _read_fits_cube(hdu,o,x,y)
    roles=o.source;ranges=[r===:x ? x : r===:y ? y : r===:time ? (o.scan:o.scan) : 1:size(hdu,i) for (i,r) in enumerate(roles)]
    a=read(hdu,ranges...);kept=[r for r in (:x,:y,:wave,:stokes) if r in roles]
    rest=[i for (i,r) in enumerate(roles) if !(r in kept)]
    a=permutedims(a,[[findfirst(==(r),roles) for r in kept];rest])
    Float64.(reshape(a,length(x),length(y),o.dims[3],o.dims[4]))
end

"""
    read_observation_mask(observation, name; x=1:nx, y=1:ny) -> (x, y, wavelength, Stokes)

The mask `name` of the observation's file, zero where a sample is excluded: a dataset (HDF5) or an extension (FITS) of the
intensity's shape, or of its images' (x, y), which then holds for every wavelength and Stokes component.
"""
function read_observation_mask(o::ObservationFile,name::AbstractString;x::AbstractUnitRange=1:o.dims[1],y::AbstractUnitRange=1:o.dims[2])
    spread(a)=repeat(reshape(Float64.(a),length(x),length(y),1,1),1,1,o.dims[3],o.dims[4])
    wrong(shape)=throw(DimensionMismatch("$(o.path): mask $name has size $shape; it needs the intensity's or $(o.dims[1:2])"))
    mask=if o.format===:hdf5
        h5open(o.path,"r") do file
            f=_hdf5_group(file,o.source.group);julia=o.source.julia;haskey(f,name) || throw(ArgumentError("$(o.path): no mask dataset $name"));d=f[name]
            ndims(d) in (4,5) && _hdf5_shape(d,julia)==o.dims ? _hdf5_scan(d,x,y,o.scan,julia) : size(d)==(julia ? reverse(o.dims[1:2]) : o.dims[1:2]) ? spread(julia ? permutedims(d[y,x]) : d[x,y]) : wrong(size(d))
        end
    elseif o.format===:fits
        FITSIO.FITS(o.path) do f
            hdu=try f[name] catch; throw(ArgumentError("$(o.path): no mask extension $name")) end
            size(hdu)==size(f[1]) ? _read_fits_cube(hdu,o,x,y) : size(hdu)==o.dims[1:2] ? spread(read(hdu,x,y)) : wrong(size(hdu))
        end
    else
        throw(ArgumentError("$(o.path): masks are read from HDF5 datasets and FITS extensions"))
    end
    all(m->isfinite(m) && m>=0,mask) || throw(ArgumentError("$(o.path): mask $name must be finite and nonnegative"))
    mask
end
