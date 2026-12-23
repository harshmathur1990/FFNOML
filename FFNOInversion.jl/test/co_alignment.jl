using Test, FFNOInversion, HDF5, Random

# The pointing offset between two observations of the same magnetic features (src/CoAlignment.jl).

@testset "co-alignment: a known pointing error between two observers" begin
    F=FFNOInversion; rng=MersenneTwister(4)
    # magnetic patches fixed on the solar surface (HGS longitude, latitude [rad]), seen by any observer
    patches=[(deg2rad(-3+6rand(rng)),deg2rad(-3+6rand(rng)),rand(rng,(-1,1))*(0.5+rand(rng))) for _ in 1:150]
    field(p)=(q=F.hgs_spherical(p);sum(b*exp(-((q[1]-l)^2+(q[2]-m)^2)/(2*deg2rad(0.12)^2)) for (l,m,b) in patches))
    header(n,scale,turn)=Dict{String,Any}("CTYPE1"=>"HPLN-TAN","CTYPE2"=>"HPLT-TAN","CUNIT1"=>"arcsec","CUNIT2"=>"arcsec",
        "CRPIX1"=>(n+1)/2,"CRPIX2"=>(n+1)/2,"CRVAL1"=>0.0,"CRVAL2"=>0.0,"CDELT1"=>scale,"CDELT2"=>scale,"CROTA2"=>turn)
    # what a detector with the true pointing `wcs` records, in a file whose header is off by −error
    function write_file(path,wcs,observer,n,wave,error)
        w=F.ZenithalWCS(wcs);o=F.SolarObserver(;lon_deg=observer[1],lat_deg=observer[2],distance_m=observer[3])
        b=[field(F.hpc_to_hgs_surface(o,F.pixel_to_world(w,i,j)...)) for i in 1:n,j in 1:n]
        x=(wave.-6173.34e-10)./0.08e-10;profile=1 .-0.6exp.(-x.^2);v=-0.1x.*exp.(-x.^2)
        intensity=zeros(1,4,length(wave),n,n)
        for j in 1:n,i in 1:n,l in eachindex(wave); intensity[1,1,l,j,i]=profile[l];intensity[1,4,l,j,i]=b[i,j]*v[l]; end
        h5open(path,"w") do f
            f["intensity"]=permutedims(intensity,(5,4,3,2,1));f["wavelength_m"]=collect(wave)
            for (k,value) in wcs; attributes(f)[k]=k=="CRVAL1" ? value-error[1] : k=="CRVAL2" ? value-error[2] : value; end
            for (k,value) in zip(("HGLN_OBS","HGLT_OBS","DSUN_OBS"),observer); attributes(f)[k]=value; end
        end
        F.open_observation(path)
    end
    wave=6173.34e-10.+(-0.15:0.06:0.15).*1e-10
    mktempdir() do dir
        reference=write_file(joinpath(dir,"a.h5"),header(100,0.6,0.0),(0.0,0.0,1.496e11),100,reverse(wave),(0.0,0.0))
        error=(14.3,-21.7)                                       # half the distance, 10° aside, a turned detector
        wcs=header(300,0.5,25.0);o=F.SolarObserver(;lon_deg=10.0,lat_deg=2.0,distance_m=7.5e10)
        centre=F.hgs_to_hpc(o,F.hgs_cartesian(0.0,0.0,F.SOLAR_RADIUS_M));wcs["CRVAL1"]=centre[1]/F.ARCSEC;wcs["CRVAL2"]=centre[2]/F.ARCSEC
        target=write_file(joinpath(dir,"b.h5"),wcs,(10.0,2.0,7.5e10),300,wave,error)
        s=F.suggest_offset(reference,target;search_arcsec=40,min_overlap=0.8)
        @test all(abs.(s.offset_arcsec.-error).<0.3) && s.correlation>0.95 && s.header_correlation<0.5 && !s.at_edge
        moved=F.offset_pointing(target,s.offset_arcsec)          # applied, nothing is left to correct
        again=F.suggest_offset(reference,moved;search_arcsec=5,min_overlap=0.8)
        @test all(abs.(again.offset_arcsec).<0.2) && again.header_correlation>0.95
        @test F.suggest_offset(reference,target;search_arcsec=10,min_overlap=0.8).correlation<0.9     # out of reach
        @test_throws ArgumentError F.suggest_offset(reference,target;feature=:nothing)
        @test_throws ArgumentError F.offset_pointing(target,(NaN,0.0))
    end
end
