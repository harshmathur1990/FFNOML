using Test, FFNOInversion, Dates

# `spectral_response = {type = "sst_fpi"}`: the SST etalon profiles made for a line's own grid.

# red_fpi_profile(offsets, w0, ...) of SSTRED (master acb53f0) run in IDL 9.3 with its red_get_fpi_params
const _SST_OFFSETS=[-0.4,-0.2,-0.1,-0.05,0.0,0.03,0.08,0.15,0.3]
const _SSTRED_REFERENCE=[(:crisp,6302.0,[0.0008602023689,0.008335473105,0.05304277007,0.21791005,0.9148165135,0.4539656155,0.08747584253,0.01903145939,0.002291545924]),
    (:crisp,6563.0,[0.001097207889,0.0106649133,0.06681785454,0.261673845,0.9257466563,0.5104895916,0.109058281,0.02424860285,0.002934510312]),
    (:crisp,8542.0,[0.006840156017,0.04822272845,0.2074591242,0.5321849851,0.9574629798,0.7519806264,0.2987223351,0.0936656665,0.01634868847]),
    (:crisp2,6563.0,[0.0003398018867,0.004020096484,0.03365099847,0.1740010447,0.8059643523,0.4072479198,0.06015340283,0.0102785816,0.0009687643704]),
    (:crisp2,8542.0,[0.007458556513,0.05364794669,0.2309842717,0.5665281497,0.9305064316,0.7654575984,0.3296762201,0.1046442461,0.01798784661]),
    (:chromis,3934.0,[0.01315859234,0.08393876248,0.3166342923,0.6632275257,0.9811422877,0.8400145086,0.4281635871,0.1561509735,0.02997111219]),
    (:chromis,4862.0,[0.04300552533,0.2014776457,0.5307155179,0.8186825337,0.9875096784,0.9199583494,0.6410694795,0.3238088277,0.0872540524])]

@testset "SST etalons: SSTRED's red_fpi_profile ($instrument $w0)" for (instrument,w0,reference) in _SSTRED_REFERENCE
    @test FFNOInversion.sst_transmission(instrument,w0).(_SST_OFFSETS)≈reference rtol=2e-6      # IDL interpolates in Float32/64
end

@testset "sst_fpi: instrument, prefilter, profile and response for a line" begin
    F=FFNOInversion
    @test F.sst_instrument(3934)===:chromis && F.sst_instrument(8542)===:crisp
    @test F.sst_instrument(8542,Date(2022,6,24))===:crisp && F.sst_instrument(8542,Date(2025,9,1))===:crisp2
    @test F.sst_prefilter(:crisp,8540.2,8544.0)==(8542.6,8.0,3.0) && F.sst_prefilter(:crisp,8540.2,8544.0,Date(2017,6,1))==(8541.0,9.3,3.0)
    @test F.sst_prefilter(:chromis,3932.0,3935.0)==(3934.1,4.1,3.0)
    @test_throws ArgumentError F.sst_prefilter(:crisp,7000.0,7003.0)
    for (instrument,w0) in ((:crisp,6302.0),(:crisp,8542.0),(:crisp2,8542.0),(:chromis,3934.0),(:chromis,4862.0))
        p,fwhm=F.sst_profile(instrument,w0,0.01); q,_=F.sst_profile(instrument,w0,0.02)
        @test isodd(length(p)) && sum(p)≈1 && argmax(p)==(length(p)+1)÷2
        @test 0.04<fwhm<0.25 && abs(count(>(maximum(p)/2),p)*0.01-fwhm)<=0.02
        n=length(q)÷2; m=length(p)÷2; k=min(n,m÷2)                     # another step: the same curve
        @test p[(-2k:2:2k).+(m+1)]./p[m+1]≈q[(-k:k).+(n+1)]./q[n+1] rtol=1e-12
    end
    @test_throws ArgumentError F.sst_profile(:crisp,6302.0,0.1)                # coarser than the profile
    @test F.sst_profile(:crisp,8542.0,0.02;erh=-0.025)[2]>F.sst_profile(:crisp,8542.0,0.02)[2]
    @test_throws ArgumentError F.sst_transmission(:hmi,6173.0)
    # as a dataset asks for it
    wave=collect(8540.2:0.02:8544.2).*1e-10; raw(;kw...)=Dict{String,Any}("name"=>"c","spectral_response"=>
        merge(Dict{String,Any}("type"=>"sst_fpi"),Dict{String,Any}(String(k)=>v for (k,v) in kw)))
    s=F._sst_response(raw(),wave); @test s.instrument===:crisp && s.prefilter[1]≈8542.6e-10
    @test F._sst_response(raw(date="2025-09-01T08:00:00"),wave).instrument===:crisp2
    @test F._sst_response(raw(prefilter=[8542.0,9.0,2]),wave).prefilter[2]≈9e-10
    @test_throws ArgumentError F._sst_response(raw(dat="2025-09-01"),wave)
    # a flat spectrum keeps its shape apart from the prefilter's slope, and a narrow line is broadened to the profile
    R=spectral_response(wave,wave[60:140];type=:fpi,profile=s.profile,prefilter=s.prefilter)
    @test R*ones(length(wave))≈ones(81) rtol=5e-3
    spike=zeros(length(wave)); spike[100]=1; @test (R*spike)[41]≈maximum(s.profile) rtol=1e-3
end
