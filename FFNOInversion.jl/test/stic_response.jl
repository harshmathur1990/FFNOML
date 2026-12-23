using Test, FFNOInversion, HDF5, TOML

# The fpi response against STiC's own (fixtures/stic_fpi.toml holds the input and output of its src/fpi.cc), and the
# balance of the datasets' weights.

@testset "fpi response: STiC's src/fpi.cc ($name)" for (name,c) in TOML.parsefile(joinpath(@__DIR__,"fixtures","stic_fpi.toml"))
    F=FFNOInversion; n=length(c["spectrum"]); wave=(c["w0"].+c["dw"].*(0:n-1)).*1e-10
    mktempdir() do dir
        file=joinpath(dir,"profile.nc")                      # the variables of STiC's NetCDF-4 (HDF5) file
        h5open(file,"w") do f; f["iprof"]=Float64.(c["iprof"]); f["pref"]=Float64.(c["pref"]); end
        profile,prefilter=F.read_stic_profile(file)
        R=spectral_response(wave,wave;type=:fpi,profile,prefilter)
        # STiC evaluates the prefilter on a vacuum scale, 3e-6 relative here; on that scale the two agree to 1e-15
        @test maximum(abs.(R*c["spectrum"].-c["degraded"])./c["degraded"])<5e-6
        # observed points are rows of the full response, and a point between two grid points is between their values
        k=[5,20,n-3]; @test spectral_response(wave,wave[k];type=:fpi,profile,prefilter)==R[k,:]
        mid=(wave[20]+wave[21])/2; @test spectral_response(wave,[mid];type=:fpi,profile,prefilter)≈(R[20:20,:].+R[21:21,:])./2
        @test_throws ArgumentError spectral_response(wave,[wave[1]-2e-10];type=:fpi,profile,prefilter)
        @test_throws ArgumentError spectral_response(wave.^1.5,wave[1:1];type=:fpi,profile,prefilter)
        @test_throws ArgumentError spectral_response(wave,wave;type=:fpi)
    end
end

@testset "datasets: equal weights count equally whatever their sizes" begin
    F=FFNOInversion; ranges=[1:900,901:1000,1001:1050]; mask=ones(1050); mask[1:100].=0
    r=vcat(fill(2.0,900),fill(3.0,100),fill(5.0,50))
    term(w)=(b=F._balance_datasets!(copy(mask),ranges,w); sum(abs2,b.*r)/count(>(0),b))
    @test term([1.0,1.0,1.0])≈(4+9+25)/3 && term([2.0,2.0,2.0])≈term([1.0,1.0,1.0])
    @test term([3.0,1.0,0.0])≈(3*4+9)/4                      # weight 0: left out
    @test F._balance_datasets!([1.0,1.0,0.0],[1:3],[0.7])≈[1.0,1.0,0.0]      # one dataset: its weight cancels
    @test_throws ArgumentError F._balance_datasets!(copy(mask),ranges,[0.0,0.0,0.0])
end
