using Test, Sockets, FFNOInversion
@testset "FFNO service: one rank, analytic derivatives, provenance" begin
    socket=TCPSocket()
    metadata=PopulationMetadata(FFNO_INPUT_CHANNELS,("H level 1",),"test-hash")
    try
        client(backend)=FSDPServiceClient(socket,nothing,nothing,"gpuhost",29971,"test-token",1,
            Dict(:H=>metadata),ReentrantLock(),false,backend)
        passes=FSDPFFNOModel(client(:FFNO_PASSES),:H,metadata)
        @test passes.service.world_size==1
        @test FFNOInversion.supports_analytic_derivatives(passes)
        provenance=Dict{String,Any}("capabilities"=>["fsdp_distributed_h_slab"])
        FFNOInversion._population_service_provenance!(provenance,RootDistributedPopulationModel(passes,1))
        @test provenance["population_service_backend"]=="FFNO_PASSES"
        @test provenance["population_service_devices"]==1
        @test provenance["capabilities"]==["fsdp_distributed_h_slab"]
        @test !FFNOInversion.supports_analytic_derivatives(FSDPFFNOModel(client(:BATCHED_FORWARD),:H,metadata))
    finally
        close(socket)
    end
end
