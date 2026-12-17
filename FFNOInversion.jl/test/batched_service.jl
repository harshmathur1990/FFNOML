using Test, Sockets, FFNOInversion
@testset "Batched service analytic capability and single-device support" begin
    socket=TCPSocket()
    metadata=PopulationMetadata(FFNO_INPUT_CHANNELS,("H level 1",),"test-hash")
    try
        client(backend)=FSDPServiceClient(socket,nothing,nothing,"gpuhost",29971,"test-token",1,
            Dict(:H=>metadata),ReentrantLock(),false,backend)
        batched=FSDPFFNOModel(client(:BATCHED_AD),:H,metadata)
        @test batched.service.world_size==1
        @test FFNOInversion.supports_analytic_derivatives(batched)
        provenance=Dict{String,Any}("capabilities"=>["fsdp_distributed_h_slab"])
        FFNOInversion._population_service_provenance!(provenance,RootDistributedPopulationModel(batched,1))
        @test provenance["population_service_backend"]=="BATCHED_AD"
        @test provenance["population_service_devices"]==1
        @test provenance["capabilities"]==["batched_whole_volume"]
        legacy=FSDPFFNOModel(client(:BATCHED_FORWARD),:H,metadata)
        @test !FFNOInversion.supports_analytic_derivatives(legacy)
        @test_throws ArgumentError FSDPFFNOModel(client(:FULL_SHARD_H_SLAB),:H,metadata)
    finally
        close(socket)
    end
end
