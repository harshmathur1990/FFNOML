using Test
using FFNOInversion

# La Palma cubes and their IDL SAVE sidecars (src/LaPalma.jl), on files written here in SSTRED's layout: the header,
# both byte orders, the frame order (scan, Stokes, wavelength), the sidecar's scale, no-data value and wavelengths.

"""IDL SAVE bytes of `vars` (name => value: numbers, strings, vectors and matrices of them), as IDL writes them."""
function _idlsave_bytes(vars)
    io=IOBuffer(); write(io,"SR",UInt8[0,4])
    long(x)=write(io,hton(Int32(x)))
    pad()=(p=position(io)%4; p==0 || write(io,zeros(UInt8,4-p)))
    str(s)=(long(ncodeunits(s)); write(io,s); pad())
    code(::Type{Int16})=2; code(::Type{Int32})=3; code(::Type{Float32})=4; code(::Type{Float64})=5; code(::Type{String})=7
    function scalar(v)
        v isa String && return (long(ncodeunits(v)); long(ncodeunits(v)); write(io,v); pad())
        v isa Int16 ? (write(io,zeros(UInt8,2)); write(io,hton(v))) : write(io,hton(v))
    end
    function record(body,rectype)
        start=position(io); long(rectype); write(io,zeros(UInt8,12)); body()
        stop=position(io); seek(io,start+4); write(io,hton(UInt32(stop))); seek(io,stop)
    end
    for (name,v) in vars
        record(2) do
            str(uppercase(name)); T=v isa AbstractArray ? eltype(v) : typeof(v); long(code(T))
            if v isa AbstractArray
                long(4); long(8); long(0); long((T===String ? 0 : sizeof(T))*length(v)); long(length(v)); long(ndims(v))
                long(0); long(0)
                long(8); foreach(d->long(d),(size(v)...,ones(Int,8-ndims(v))...))
                long(7); foreach(scalar,v); pad()
            else
                long(0); long(7); scalar(v)
            end
        end
    end
    record(()->nothing,6)
    take!(io)
end

"""A La Palma image cube of `raw` (nx, ny, nl, ns, nscans) in `order` (:little or :big) with its header."""
function _lapalma_cube(path,raw::Array{Int16,5};order=:little,stokes=nothing)
    nx,ny,nl,ns,nt=size(raw)
    st=stokes===nothing ? "" : "stokes=[$(join(stokes,','))], ns=$ns :  "
    h="$(st)datatype=2 (integer), dims=3, nx=$nx, ny=$ny, nt=$(nl*ns*nt), endian=$(order===:little ? 'l' : 'b')"
    open(path,"w") do io
        write(io,h,zeros(UInt8,512-ncodeunits(h))); write(io,order===:little ? htol.(vec(raw)) : hton.(vec(raw)))
    end
    path
end

@testset "IDL SAVE: numbers, strings, arrays" begin
    mktempdir() do dir
        times=[100.0 200.0; 101.0 201.0; 102.0 202.0]
        vars=["lambda"=>[656.2,656.28,656.36],"fac"=>1.0f11,"nan_rplcmnt"=>Int16(-1),"times"=>times,
              "time"=>["07:28:46.966","07:29:00.120"],"xcent0"=>-223.98,"counts"=>Int16[3,-4,5]]
        f=joinpath(dir,"s.idlsave"); write(f,_idlsave_bytes(vars))
        s=FFNOInversion.read_idlsave(f)
        @test s["lambda"]==[656.2,656.28,656.36] && s["fac"]===1.0f11 && s["nan_rplcmnt"]===Int16(-1)
        @test s["times"]==times && s["time"]==["07:28:46.966","07:29:00.120"] && s["xcent0"]==-223.98
        @test s["counts"]==Int16[3,-4,5]
        @test keys(FFNOInversion.read_idlsave(f;names=("fac",)))==Set(["fac"])
        bad=joinpath(dir,"c.idlsave"); b=_idlsave_bytes(vars); b[4]=0x06; write(bad,b)
        @test_throws ArgumentError FFNOInversion.read_idlsave(bad)
    end
end

@testset "La Palma cube ($order, $(ns) Stokes)" for order in (:little,:big), ns in (1,4)
    mktempdir() do dir
        nx,ny,nl,nt=5,4,3,2
        raw=Int16[100x+10y+l+20s+50t for x in 1:nx,y in 1:ny,l in 1:nl,s in 1:ns,t in 1:nt]; raw[2,3,1,1,2]=-1
        stem=joinpath(dir,"nb_6563_2024-05-21T07:28:41=0-1_corrected_im")
        cube=_lapalma_cube(stem*".icube",raw;order,stokes=ns==4 ? ["I","Q","U","V"] : nothing)
        write(stem*"_times+wvl.idlsave",_idlsave_bytes(["lambda"=>[6562.6,6562.8,6563.0],"fac"=>100.0f0,
            "nan_rplcmnt"=>Int16(-1),"times"=>[100.0 200.0;101.0 201.0;102.0 202.0],"xcent0"=>12.5,"mu"=>0.9]))
        @test FFNOInversion.is_lapalma(cube) && !FFNOInversion.is_lapalma(stem*"_times+wvl.idlsave")
        h=FFNOInversion.read_lapalma_header(cube)
        @test h.eltype===Int16 && (h.nx,h.ny,h.nt)==(nx,ny,nl*ns*nt) && h.little==(order===:little)
        @test h.stokes==(ns==4 ? [:I,:Q,:U,:V] : [:I])
        c=FFNOInversion.open_lapalma(cube)
        @test size(c)==(nx,ny,nl,ns,nt) && c.wavelength_m≈[6562.6,6562.8,6563.0].*1e-10      # Å
        @test c.sidecar["xcent0"]==12.5 && c.sidecar["mu"]==0.9 && size(c.times)==(nl,nt)
        d=FFNOInversion.read_lapalma(c;scan=2,x=2:4,y=2:3)
        @test size(d)==(3,2,nl,ns)
        expected=Float32.(raw[2:4,2:3,:,:,2]./100)
        @test isnan(d[1,2,1,1]) && all(d[i]==expected[i] for i in eachindex(d) if i!=LinearIndices(d)[1,2,1,1])
        @test_throws ArgumentError FFNOInversion.read_lapalma(c;scan=3)
        @test_throws ArgumentError FFNOInversion.open_lapalma(cube;sidecar=nothing)                # no wavelengths
        @test size(FFNOInversion.open_lapalma(cube;sidecar=nothing,nl=nl))==(nx,ny,nl,ns,nt)
        @test_throws ArgumentError FFNOInversion.open_lapalma(cube;sidecar=nothing,nl=4)           # not whole scans
    end
end
