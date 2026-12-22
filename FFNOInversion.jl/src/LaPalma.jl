# La Palma cubes (SSTRED's cube format, `.icube`/`.fcube`) and the IDL SAVE files beside them (`_times+wvl.idlsave`):
# what an observation file of that kind needs. The layout is the one SSTRED writes and the La Palma explorer reads
# (github.com/cdiazbas/explorer, src/explorer/data/formats/lp.py and idlsave.py).

const LAPALMA_HEADER_BYTES=512
const _LAPALMA_TYPES=Dict("1"=>UInt8,"2"=>Int16,"3"=>Int32,"4"=>Float32)

"""
The 512-byte ASCII header of a La Palma cube, e.g. `stokes=[I,Q,U,V], ns=4 :  datatype=2 (integer), dims=3, nx=966,
ny=980, nt=...`: the element type (datatype 1, 2, 3, 4: UInt8, Int16, Int32, Float32), the frame size nx × ny, the
number of frames nt (wavelengths × Stokes × scans for an image cube), the Stokes components, and the byte order
(`endian=l`: little).
"""
struct LaPalmaHeader
    eltype::DataType
    nx::Int
    ny::Int
    nt::Int
    stokes::Vector{Symbol}
    little::Bool
end

"""The header text of `raw` (the first 512 bytes), or `nothing` when they are not a La Palma header."""
function _lapalma_header_text(raw::AbstractVector{UInt8})
    n=something(findlast(!=(0x00),raw),0)
    text=String(raw[1:n])
    occursin("datatype=",text) && occursin("dims=",text) && all(c->32<=UInt8(c)<=126,codeunits(text)) || return nothing
    text
end

"""Whether `path` starts with a La Palma header (its content decides, not its name)."""
is_lapalma(path::AbstractString)=isfile(path) && filesize(path)>=LAPALMA_HEADER_BYTES &&
    _lapalma_header_text(open(io->read(io,LAPALMA_HEADER_BYTES),path))!==nothing

function read_lapalma_header(path::AbstractString)
    raw=open(io->read(io,LAPALMA_HEADER_BYTES),path)
    length(raw)==LAPALMA_HEADER_BYTES || throw(ArgumentError("$path: shorter than a La Palma header"))
    text=_lapalma_header_text(raw)
    text===nothing && throw(ArgumentError("$path: not a La Palma cube (no datatype= and dims= in its 512-byte header)"))
    kv=Dict(String(m[1])=>strip(m[2]) for m in eachmatch(r"(\w+)=([^,:\[]+)",text))
    for k in ("datatype","nx","ny","nt")
        haskey(kv,k) || throw(ArgumentError("$path: La Palma header without $k: $text"))
    end
    T=get(_LAPALMA_TYPES,first(split(kv["datatype"])),nothing)
    T===nothing && throw(ArgumentError("$path: La Palma datatype $(kv["datatype"]) (1 byte, 2 int16, 3 int32, 4 float32 are known)"))
    m=match(r"stokes=\[([^\]]*)\]",text); ns=parse(Int,get(kv,"ns","1"))
    stokes=m===nothing ? (ns==1 ? [:I] : [:I,:Q,:U,:V][1:ns]) : Symbol.(strip.(split(m[1],',')))
    length(stokes)==ns || throw(ArgumentError("$path: stokes=$(m[1]) but ns=$ns"))
    LaPalmaHeader(T,parse(Int,kv["nx"]),parse(Int,kv["ny"]),parse(Int,kv["nt"]),stokes,strip(get(kv,"endian","l"))=="l")
end

# ---------------------------------------------------------------------------------------------------------------------
# IDL SAVE (uncompressed): big-endian XDR records; the VARIABLE records are read (scalars and arrays of numbers and
# strings), the rest skipped. As scipy.io.readsav: names lower case, arrays in IDL's (column-major) order, so a Julia
# array has IDL's dimensions as they are.
# ---------------------------------------------------------------------------------------------------------------------

const _IDL_TYPES=Dict(1=>UInt8,2=>Int16,3=>Int32,4=>Float32,5=>Float64,6=>ComplexF32,9=>ComplexF64,12=>UInt16,13=>UInt32,
    14=>Int64,15=>UInt64)

_idl_long(io)=ntoh(read(io,Int32))
_idl_align!(io)=(p=position(io); p%4==0 || seek(io,p+4-p%4); io)
function _idl_string(io)
    n=_idl_long(io); s=n>0 ? String(read(io,n)) : ""
    _idl_align!(io); s
end

"""One scalar of IDL type `t` (2-byte types and bytes take 4 bytes; a string its length twice)."""
function _idl_scalar(io,t)
    t==1 && (_idl_long(io)==1 || error("IDL SAVE: malformed byte"); b=read(io,UInt8); skip(io,3); return b)
    t==2 && (skip(io,2); return ntoh(read(io,Int16)))
    t==12 && (skip(io,2); return ntoh(read(io,UInt16)))
    if t==7
        n=_idl_long(io); n>0 || return ""
        n=_idl_long(io); s=String(read(io,n)); _idl_align!(io); return s
    end
    T=get(_IDL_TYPES,t,nothing); T===nothing && error("IDL SAVE: type code $t is not read")
    ntoh(read(io,T))
end

"""An array of IDL type `t` described by `desc` (its element count and dimensions, IDL order)."""
function _idl_array(io,t,desc)
    dims=Tuple(desc.dims[1:desc.ndims])
    if t in (2,12)                                    # 2-byte types: one per 4 bytes
        raw=Vector{t==2 ? Int16 : UInt16}(undef,2desc.nelements); read!(io,raw); a=ntoh.(raw[2:2:end])
    elseif t==1
        _idl_long(io); a=read(io,desc.nelements)        # the byte count first
    elseif haskey(_IDL_TYPES,t)
        a=Vector{_IDL_TYPES[t]}(undef,desc.nelements); read!(io,a); a.=ntoh.(a)
    else
        a=[_idl_scalar(io,t) for _ in 1:desc.nelements]
    end
    _idl_align!(io)
    reshape(a,dims)
end

function _idl_arraydesc(io)
    start=_idl_long(io)
    if start==8
        skip(io,4); nbytes=_idl_long(io); n=_idl_long(io); nd=_idl_long(io); skip(io,8); nmax=_idl_long(io)
        dims=[Int(_idl_long(io)) for _ in 1:nmax]
    elseif start==18                                  # 64-bit sizes
        skip(io,8); nbytes=ntoh(read(io,UInt64)); n=ntoh(read(io,UInt64)); nd=_idl_long(io); skip(io,8)
        dims=[Int(ntoh(read(io,UInt64))) for _ in 1:8]
    else
        error("IDL SAVE: unknown array descriptor $start")
    end
    (nbytes=Int(nbytes),nelements=Int(n),ndims=Int(nd),dims=dims)
end

"""
    read_idlsave(path; names=nothing) -> Dict{String,Any}

The variables of an (uncompressed) IDL SAVE file, by lower-case name: numbers and strings, scalars and arrays (IDL's
dimension order). `names`: only these. Structures, pointers and compressed files are refused.
"""
function read_idlsave(path::AbstractString;names=nothing)
    out=Dict{String,Any}()
    open(path) do io
        String(read(io,2))=="SR" || throw(ArgumentError("$path: not an IDL SAVE file"))
        fmt=read(io,2); fmt==UInt8[0,4] || throw(ArgumentError("$path: compressed IDL SAVE files are not read; save it uncompressed"))
        while !eof(io)
            rectype=_idl_long(io); next=Int(ntoh(read(io,UInt32)))+Int(ntoh(read(io,UInt32)))<<32; skip(io,4)
            rectype==6 && break                        # END_MARKER
            if rectype==2                              # VARIABLE
                name=lowercase(_idl_string(io))
                t=_idl_long(io); flags=_idl_long(io)
                flags&2==2 && throw(ArgumentError("$path: system variable $name"))
                flags&32==32 && (seek(io,next); continue)      # structures: not needed here
                if t!=0 && (names===nothing || name in names)
                    desc=flags&4==4 ? _idl_arraydesc(io) : nothing
                    _idl_long(io)==7 || error("IDL SAVE: $name has no VARSTART 7")
                    out[name]=desc===nothing ? _idl_scalar(io,t) : _idl_array(io,t,desc)
                end
            end
            seek(io,next)
        end
    end
    out
end

# ---------------------------------------------------------------------------------------------------------------------
# image cubes
# ---------------------------------------------------------------------------------------------------------------------

"""
A La Palma image cube (`<stem>_im.icube`/`.fcube`) with its sidecar (`<stem>_im_times+wvl.idlsave`): frames of nx × ny
(x fastest), frame (scan t, Stokes s, wavelength l) at (t ns + s) nl + l (0-based); the wavelengths [m], the times (`times`: seconds of the day per wavelength and scan, else
`time`), the scale (physical = raw / fac) and the no-data value (`nan_rplcmnt`) of the sidecar, and its other scalars
(`sidecar`: e.g. SSTRED's `xcent0`, `ycent0`, the field centre [arcsec], and `mu`).
"""
struct LaPalmaCube
    path::String
    header::LaPalmaHeader
    nl::Int
    nscans::Int
    wavelength_m::Vector{Float64}
    times::Any
    scale::Float64
    blank::Union{Nothing,Float64}
    sidecar::Dict{String,Any}
end

Base.size(c::LaPalmaCube)=(c.header.nx,c.header.ny,c.nl,length(c.header.stokes),c.nscans)

"""The sidecar of an image cube: `<stem>_im_times+wvl.idlsave` (or `_times_wvl`), `nothing` if absent."""
function lapalma_sidecar(path::AbstractString)
    m=match(r"^(.*_im)(?:\.[^.]+)*?\.[if]cube$",basename(path))
    m===nothing && return nothing
    for s in ("_times+wvl.idlsave","_times_wvl.idlsave")
        f=joinpath(dirname(path),m[1]*s); isfile(f) && return f
    end
    nothing
end

"""
The wavelengths [m] of a sidecar's `lambda`: nm (SSTRED's CRISP and CHROMIS sidecars), or Å for values of 2000 and more.
"""
function _lapalma_wavelength_m(lambda)
    v=Float64.(vec(lambda)); all(isfinite,v) && all(>(0),v) || throw(ArgumentError("La Palma sidecar lambda: non-positive or non-finite"))
    maximum(v)<2000 ? v.*1e-9 : v.*1e-10
end

"""
    open_lapalma(path; sidecar=lapalma_sidecar(path), nl=nothing) -> LaPalmaCube

An image cube and its sidecar. The wavelength count comes from the sidecar's `lambda` (or `nl`), the scan count from the
frames; `fac` scales an integer cube (physical = raw / fac), `nan_rplcmnt` marks samples with no data.
"""
function open_lapalma(path::AbstractString;sidecar=lapalma_sidecar(path),nl=nothing)
    h=read_lapalma_header(path); ns=length(h.stokes)
    s=sidecar===nothing ? Dict{String,Any}() : read_idlsave(sidecar)
    wave=haskey(s,"lambda") ? _lapalma_wavelength_m(s["lambda"]) : Float64[]
    n=something(nl,isempty(wave) ? nothing : length(wave),Some(nothing))
    n===nothing && throw(ArgumentError("$path: no sidecar ($(something(sidecar,"<stem>_im_times+wvl.idlsave"))) gives the wavelengths; pass nl"))
    h.nt%(n*ns)==0 || throw(ArgumentError("$path: $(h.nt) frames are not a whole number of scans of $n wavelengths × $ns Stokes"))
    expected=LAPALMA_HEADER_BYTES+h.nx*h.ny*h.nt*sizeof(h.eltype)
    filesize(path)>=expected || throw(ArgumentError("$path: $(filesize(path)) bytes, its header needs $expected"))
    fac=Float64(get(s,"fac",1.0)); fac>0 && isfinite(fac) || throw(ArgumentError("$path: sidecar fac = $fac"))
    blank=haskey(s,"nan_rplcmnt") ? Float64(s["nan_rplcmnt"]) : nothing
    times=get(s,"times",nothing) isa AbstractArray{<:Real} ? s["times"] : get(s,"time",nothing)
    scalars=Dict{String,Any}(k=>v for (k,v) in s if !(v isa AbstractArray) && !(k in ("fac","nan_rplcmnt")))
    LaPalmaCube(String(path),h,n,h.nt÷(n*ns),wave,times,1/fac,blank,scalars)
end

"""
    read_lapalma(cube; scan=1, x=1:nx, y=1:ny) -> Array{Float32,4}

One scan of the cube on the pixels (x, y): (x, y, wavelength, Stokes), scaled to physical units, NaN where the sidecar's
no-data value is. Only those rows are read.
"""
function read_lapalma(c::LaPalmaCube;scan::Integer=1,x::AbstractUnitRange=1:c.header.nx,y::AbstractUnitRange=1:c.header.ny)
    h=c.header; T=h.eltype; ns=length(h.stokes)
    1<=scan<=c.nscans || throw(ArgumentError("scan $scan of $(c.nscans)"))
    first(x)>=1 && last(x)<=h.nx && first(y)>=1 && last(y)<=h.ny || throw(ArgumentError("pixels $x × $y outside $(h.nx) × $(h.ny)"))
    out=Array{Float32}(undef,length(x),length(y),c.nl,ns); row=Vector{T}(undef,length(x))
    swap(v)=h.little ? ltoh(v) : ntoh(v)
    open(c.path) do io
        for s in 1:ns, l in 1:c.nl
            frame=((scan-1)*ns+(s-1))*c.nl+(l-1)
            for (b,j) in enumerate(y)
                seek(io,LAPALMA_HEADER_BYTES+(frame*h.nx*h.ny+(j-1)*h.nx+first(x)-1)*sizeof(T)); read!(io,row)
                for (a,r) in enumerate(row)
                    v=swap(r)
                    out[a,b,l,s]=c.blank!==nothing && v==c.blank ? NaN32 : Float32(v*c.scale)
                end
            end
        end
    end
    out
end
