using Test, FFNOInversion, Dates, HDF5
isdefined(Main,:_lapalma_cube) || include("lapalma.jl")

# Every kind of observation file in one description (src/ObservationFiles.jl).

@testset "the Earth's heliographic position against SunPy 7.1" begin
    for (t,lat,d) in (("2013-01-05T00:00:00",-3.49464,147101517661.1),("2017-06-08T12:00:00",0.24000,151843816929.5),
            ("2022-06-24T09:11:21",2.09256,152055538845.2),("2024-09-08T00:00:00",7.25224,150723158797.7),
            ("2026-12-06T12:00:00",0.21981,147411264291.5))
        e=FFNOInversion.earth_observer(DateTime(t)); @test e[1]==0 && abs(e[2]-lat)<0.01 && abs(e[3]/d-1)<1e-4
    end
end

@testset "observation files: an SSTRED FITS cube, its pointing in a table" begin
    F=FFNOInversion; FI=F.FITSIO; nx,ny,nl,ns,nt=8,6,3,4,2
    data=Float32[x+10y+100l+1000s+1e4t for x in 1:nx,y in 1:ny,l in 1:nl,s in 1:ns,t in 1:nt]; data[2,3,1,1,2]=NaN32
    p=0.06; turn=20.0; corner(a,b,t)=(u=((a-1.5)*(nx-1)*p,(b-1.5)*(ny-1)*p); (800+t+cosd(turn)*u[1]-sind(turn)*u[2],300+sind(turn)*u[1]+cosd(turn)*u[2]))
    table=zeros(4,2,2,nl,nt)
    for t in 1:nt,l in 1:nl,b in 1:2,a in 1:2; table[:,a,b,l,t].=(corner(a,b,t)...,854.0+0.01l,3600.0*t+l); end
    mktempdir() do dir
        file=joinpath(dir,"nb_im.fits")
        keys=["CTYPE1","CTYPE2","CTYPE3","CTYPE4","CTYPE5","PS1_0","PS1_1","CUNIT3","CRPIX4","CRVAL4","CDELT4","DATEREF","DATE-AVG",
            "INSTRUME","TELESCOP","BUNIT","WAVELNTH","WAVEMIN","WAVEMAX","WAVEUNIT"]
        values=Any["HPLN-TAB","HPLT-TAB","WAVE-TAB","STOKES","UTC--TAB","WCS-TAB","HPLN+HPLT+WAVE+TIME","nm",1.0,1.0,1.0,
            "2022-06-24T00:00:00.000000","2022-06-24T01:30:00","CRISP","Swedish 1-meter Solar Telescope (SST)","W m^-2 Hz^-1 sr^-1",
            854.1,853.635,854.565,-9]
        FI.FITS(file,"w") do f
            write(f,data;header=FI.FITSHeader(keys,values,fill("",length(keys))))
            write(f,["HPLN+HPLT+WAVE+TIME"],Any[reshape(table,:,1)];name="WCS-TAB")
        end
        o=F.open_observation(file;scan=2)
        @test o.format===:fits && o.dims==(nx,ny,nl,ns,nt) && o.stokes==[:I,:Q,:U,:V] && o.instrument===:crisp
        @test o.wavelength_m≈[854.01,854.02,854.03].*1e-9 && all(o.prefilter.≈(854.1e-9,0.93e-9))
        @test o.date==DateTime("2022-06-24T02:00:02") && all(o.observer.≈F.earth_observer(o.date)) && startswith(o.unit,"W m^-2")
        w=F.ZenithalWCS(o.wcs)                                  # the WCS gives the table's corners back, turned image included
        for (a,b,i,j) in ((1,1,1,1),(2,1,nx,1),(1,2,1,ny),(2,2,nx,ny))
            @test all(isapprox.(F.pixel_to_world(w,i,j)./F.ARCSEC,corner(a,b,2);atol=1e-4))
        end
        d=F.read_observation(o;x=2:4,y=3:5); @test size(d)==(3,3,nl,ns) && isnan(d[1,1,1,1]) && d[2,1,1,1]==data[3,3,1,1,2] && d[3,3,3,4]==data[4,5,3,4,2]
        @test_throws ArgumentError F.open_observation(file;scan=3)
        @test_throws ArgumentError F.read_observation(o;x=0:2)
        # an instrument that is not near the Earth has to say where it is
        away=joinpath(dir,"far.fits"); values[14]="METIS"; values[15]="Solar Orbiter"
        FI.FITS(away,"w") do f
            write(f,data;header=FI.FITSHeader(keys,values,fill("",length(keys))))
            write(f,["HPLN+HPLT+WAVE+TIME"],Any[reshape(table,:,1)];name="WCS-TAB")
        end
        @test F.open_observation(away).observer===nothing
    end
end

@testset "observation files: HDF5 and La Palma" begin
    F=FFNOInversion
    mktempdir() do dir
        file=joinpath(dir,"o.h5"); data=rand(5,4,3,1,2)
        h5open(file,"w") do f
            f["intensity"]=data; f["wavelength_m"]=[6302.0,6302.1,6302.2].*1e-10; f["sigma"]=ones(size(data)); a=attributes(f)
            for (k,v) in ("CTYPE1"=>"HPLN-TAN","CTYPE2"=>"HPLT-TAN","CUNIT1"=>"arcsec","CUNIT2"=>"arcsec","CRPIX1"=>3.0,"CRPIX2"=>2.5,
                "CRVAL1"=>100.0,"CRVAL2"=>-50.0,"CDELT1"=>0.5,"CDELT2"=>0.5,"HGLN_OBS"=>30.0,"HGLT_OBS"=>-5.0,"DSUN_OBS"=>6e10); a[k]=v; end
        end
        o=F.open_observation(file;scan=2)
        @test o.format===:hdf5 && o.dims==(5,4,3,1,2) && o.stokes==[:I] && o.has_sigma && o.observer==(30.0,-5.0,6e10)
        @test F.ZenithalWCS(o.wcs).crpix==(3.0,2.5) && F.read_observation(o;x=2:3)==data[2:3,:,:,:,2]
        raw=Int16[100x+10y+l+50t for x in 1:5,y in 1:4,l in 1:3,s in 1:1,t in 1:2]; stem=joinpath(dir,"nb_8542_2024-05-21T07:28:41=0-1_corrected_im")
        cube=_lapalma_cube(stem*".icube",raw)
        write(stem*"_times+wvl.idlsave",_idlsave_bytes(["lambda"=>[854.1,854.2,854.3],"fac"=>100.0f0,"nan_rplcmnt"=>Int16(-1),
            "time"=>[3600.0 7200.0;3601.0 7201.0;3602.0 7202.0],"times"=>["01:00:01","02:00:01"],"xcent0"=>12.5,"ycent0"=>-3.0]))
        o=F.open_observation(cube;scan=2)
        @test o.format===:lapalma && isempty(o.wcs) && o.center_arcsec==(12.5,-3.0) && o.date==DateTime("2024-05-21T02:00:01")
        @test o.wavelength_m≈[854.1,854.2,854.3].*1e-9 && isapprox(F.read_observation(o;y=2:3),raw[:,2:3,:,:,2]./100;rtol=1e-6)
        write(joinpath(dir,"x.txt"),"hello there"); @test_throws ArgumentError F.open_observation(joinpath(dir,"x.txt"))
    end
end

@testset "observation files: a Solar Orbiter/PHI Stokes file" begin
    F=FFNOInversion; FI=F.FITSIO; nl,nx,ny=3,6,5
    data=Float32[100l+1000s+x+10y for l in 1:nl,s in 1:4,x in 1:nx,y in 1:ny]
    header=["INSTRUME"=>"PHI","DETECTOR"=>"HRT","BUNIT"=>"I_CONT","CTYPE1"=>"HPLN-TAN","CTYPE2"=>"HPLT-TAN","CUNIT1"=>"arcsec",
        "CUNIT2"=>"arcsec","CRPIX1"=>3.5,"CRPIX2"=>3.0,"CRVAL1"=>-300.0,"CRVAL2"=>50.0,"CDELT1"=>0.5,"CDELT2"=>0.5,"DATE-AVG"=>
        "2022-03-08T00:00:32.683","HGLN_OBS"=>1.19,"HGLT_OBS"=>-4.32,"DSUN_OBS"=>7.311e10,"FGOV1PT1"=>55.99,"OBS_VR"=>-22034.0,
        "OBS_VW"=>42644.0,"OBS_VN"=>-283.0]
    mktempdir() do dir
        file=joinpath(dir,"solo_L2_phi-hrt-stokes.fits")
        FI.FITS(file,"w") do f
            write(f,data;header=FI.FITSHeader(first.(header),Any[last.(header)...],fill("",length(header))))
            write(f,["PHI_FG_setWavelength"],Any[Int64[6173021,6173022,6173021,6173021,6173091,6173091,6173091,6173091,6173387,6173387,
                6173387,6173387]];name="PHI_PERIMAGE_information")
        end
        o=F.open_observation(file)
        @test o.dims==(nx,ny,nl,4,1) && o.instrument===:phi_hrt && o.observer==(1.19,-4.32,7.311e10) && o.unit=="I_CONT"
        # the oven 5.01 °C below its reference, the spacecraft approaching at 22 km/s
        tx=-300*F.ARCSEC; v=-22034-42644*tx+283*50*F.ARCSEC
        @test o.wavelength_m≈([6173.02125,6173.091,6173.387].*1e-10 .-5.01*37.625e-13)./(1+v/299792458) rtol=1e-9
        @test F.read_observation(o;x=2:3,y=4:5)==[100l+1000s+x+10y for x in 2:3,y in 4:5,l in 1:nl,s in 1:4]
        @test_throws ArgumentError F.open_observation(file;scan=2)
    end
end

@testset "observation files: an SDO/HMI Stokes set" begin
    F=FFNOInversion; FI=F.FITSIO; nx,ny=5,4
    header=["INSTRUME"=>"HMI_COMBINED","TELESCOP"=>"SDO/HMI","BUNIT"=>"DN/s","CTYPE1"=>"HPLN-TAN","CTYPE2"=>"HPLT-TAN","CUNIT1"=>"arcsec",
        "CUNIT2"=>"arcsec","CRPIX1"=>3.0,"CRPIX2"=>2.5,"CRVAL1"=>-30.0,"CRVAL2"=>80.0,"CDELT1"=>0.504,"CDELT2"=>0.504,"CROTA2"=>0.013,
        "DATE-OBS"=>"2022-03-07T23:58:34.200","CRLT_OBS"=>-7.26,"DSUN_OBS"=>1.4846e11,"OBS_VR"=>3228.0,"OBS_VW"=>28800.0,"OBS_VN"=>490.0]
    value(s,i,x,y)=Float32(1000s+100i+10x+y)
    mktempdir() do dir
        name(s,i)=joinpath(dir,"hmi.S_720s.20220308_000000_TAI.$s$i.fits")
        for (k,s) in enumerate("IQUV"),i in 0:5
            FI.FITS(name(s,i),"w") do f
                write(f,Float32[value(k,i,x,y) for x in 1:nx,y in 1:ny];header=FI.FITSHeader(first.(header),Any[last.(header)...],fill("",length(header))))
            end
        end
        o=F.open_observation(name('Q',3))                       # any file of the set
        @test o.format===:hmi && o.dims==(nx,ny,6,4,1) && o.stokes==[:I,:Q,:U,:V] && o.observer==(0.0,-7.26,1.4846e11)
        v=3228-28800*(-30F.ARCSEC)-490*80F.ARCSEC
        @test issorted(o.wavelength_m)
        @test o.wavelength_m≈[6173.1713,6173.2401,6173.3089,6173.3777,6173.4465,6173.5153].*1e-10 ./(1+v/299792458) rtol=1e-9
        d=F.read_observation(o;x=2:3,y=1:2); @test d[1,2,1,1]==value(1,5,2,2) && d[2,1,6,4]==value(4,0,3,1)     # shortest wavelength: I5
        rm(name('V',2)); @test_throws ArgumentError F.open_observation(name('I',0))
    end
end
