using Test
using Sockets

@testset "Phase 6 persistent FSDP service protocol" begin
    listener=listen(ip"127.0.0.1",0); port=Int(getsockname(listener)[2])
    server=@async begin
        peer=accept(listener)
        fields=split(readline(peer)); @test fields[1:2]==["PREDICT","H"]
        nz,nx,ny,levels=parse.(Int,fields[3:6])
        features=FFNOInversion._read_float32_array(peer,(6,nz,nx,ny))
        z=FFNOInversion._read_float32_array(peer,(nz,nx,ny))
        @test all(isfinite,features) && all(isfinite,z)
        println(peer,"OK PREDICT $nz $nx $ny $levels")
        FFNOInversion._write_float32_array(peer,fill(2.5f0,nz,nx,ny,levels)); flush(peer)

        fields=split(readline(peer)); @test fields[1:2]==["VJP","H"]
        nz,nx,ny,levels=parse.(Int,fields[3:6])
        FFNOInversion._read_float32_array(peer,(6,nz,nx,ny))
        FFNOInversion._read_float32_array(peer,(nz,nx,ny))
        population_bar=FFNOInversion._read_float32_array(peer,(nz,nx,ny,levels))
        @test all(population_bar.==3)
        println(peer,"OK VJP $nz $nx $ny $levels")
        FFNOInversion._write_float32_array(peer,fill(4f0,6,nz,nx,ny))
        FFNOInversion._write_float32_array(peer,fill(5f0,nz,nx,ny)); flush(peer)

        # the population mesh's VJP: the ninth field tells the service to skip the height cotangent
        fields=split(readline(peer)); @test fields[1:2]==["VJP","H"] && length(fields)==9 && fields[9]=="FIXED_HEIGHTS"
        nz,nx,ny,levels=parse.(Int,fields[3:6])
        FFNOInversion._read_float32_array(peer,(6,nz,nx,ny))
        FFNOInversion._read_float32_array(peer,(nz,nx,ny))
        FFNOInversion._read_float32_array(peer,(nz,nx,ny,levels))
        println(peer,"OK VJP $nz $nx $ny $levels")
        FFNOInversion._write_float32_array(peer,fill(6f0,6,nz,nx,ny)); flush(peer)   # no height cotangent

        # inputs named by a key: sent with the first request, SAME_INPUTS (and not sent) while the key is the same
        fields=split(readline(peer)); @test fields[1:2]==["JVP","H"] && length(fields)==8
        nz,nx,ny,levels=parse.(Int,fields[3:6])
        FFNOInversion._read_float32_array(peer,(6,nz,nx,ny)); FFNOInversion._read_float32_array(peer,(nz,nx,ny))
        @test all(FFNOInversion._read_float32_array(peer,(6,nz,nx,ny)).==1)
        println(peer,"OK JVP $nz $nx $ny $levels"); FFNOInversion._write_float32_array(peer,fill(7f0,nz,nx,ny,levels)); flush(peer)
        fields=split(readline(peer)); @test fields[1:2]==["VJP","H"] && fields[9:end]==["FIXED_HEIGHTS","SAME_INPUTS"]
        @test all(FFNOInversion._read_float32_array(peer,(nz,nx,ny,levels)).==3)       # the cotangent only
        println(peer,"OK VJP $nz $nx $ny $levels"); FFNOInversion._write_float32_array(peer,fill(8f0,6,nz,nx,ny)); flush(peer)
        fields=split(readline(peer)); @test fields[1:2]==["JVP","H"] && length(fields)==8   # a new key: sent again
        FFNOInversion._read_float32_array(peer,(6,nz,nx,ny)); FFNOInversion._read_float32_array(peer,(nz,nx,ny))
        FFNOInversion._read_float32_array(peer,(6,nz,nx,ny))
        println(peer,"OK JVP $nz $nx $ny $levels"); FFNOInversion._write_float32_array(peer,fill(9f0,nz,nx,ny,levels)); flush(peer)

        strip(readline(peer))=="SHUTDOWN" || error("missing service shutdown")
        println(peer,"BYE"); flush(peer); close(peer); close(listener)
    end

    socket=connect(ip"127.0.0.1",port)
    metadata=PopulationMetadata(FFNO_INPUT_CHANNELS,("H level 1",),"test-hash")
    undersized=FSDPServiceClient(socket,nothing,nothing,"127.0.0.1",port,"token",0,
        Dict(:H=>metadata),ReentrantLock(),false)
    @test_throws ArgumentError FSDPFFNOModel(undersized,:H,metadata,0)
    service=FSDPServiceClient(socket,nothing,nothing,"127.0.0.1",port,"token",2,
        Dict(:H=>metadata),ReentrantLock(),false)
    model=FSDPFFNOModel(service,:H,metadata,0)
    grid=Grid3D([-4.0,-2.0],[0.0,5.0e4],[0.0,5.0e4])
    shape=(2,2,2); zero3=zeros(shape)
    atmosphere=Atmosphere3D(grid,fill(5500.0,shape),copy(zero3),copy(zero3),copy(zero3),copy(zero3);
        rho=fill(1e-7,shape),ne=fill(1e17,shape),z=reshape(repeat([-2e5,0.0],4),shape))
    populations=zeros(Float64,shape...,1)
    predict_populations!(populations,model,atmosphere)
    @test all(populations.==2.5)
    feature_bar=zeros(Float64,6,shape...); z_bar=zeros(Float64,shape)
    population_vjp!(feature_bar,z_bar,model,atmosphere,fill(3.0,shape...,1))
    @test all(feature_bar.==4) && all(z_bar.==5)
    FFNOInversion.population_vjp_fixed_heights!(feature_bar,z_bar,model,atmosphere,fill(3.0,shape...,1))
    @test all(feature_bar.==6) && all(z_bar.==0)
    @test model.calls==3
    key=zeros(1); tangent=zeros(shape...,1)
    FFNOInversion.set_population_inputs_key!(model,key)
    population_jvp!(tangent,model,atmosphere,ones(6,shape...)); @test all(tangent.==7)
    FFNOInversion.set_population_inputs_key!(model,key)
    FFNOInversion.population_vjp_fixed_heights!(feature_bar,z_bar,model,atmosphere,fill(3.0,shape...,1)); @test all(feature_bar.==8)
    FFNOInversion.set_population_inputs_key!(model,zeros(1))
    population_jvp!(tangent,model,atmosphere,ones(6,shape...)); @test all(tangent.==9) && model.calls==6
    # Exercise the probe's composite cleanup path, including models sharing
    # one persistent service. The server expects exactly one SHUTDOWN.
    composite=CompositeDistributedPopulationModel(Dict(
        :H=>RootDistributedPopulationModel(model,1),
        :shared=>RootDistributedPopulationModel(model,1)))
    close_distributed_population_model!(composite,serial_context())
    @test service.closed && !isopen(socket)
    close_fsdp_service!(service) # closing an already closed service is harmless
    wait(server)
end

@testset "FSDP service reports the port it bound" begin
    # As ffno/service/fsdp_service.py: the client asks for port 0, the service binds a free port and writes "PORT TOKEN"
    # to the manifest's port_file; the client connects to that port. With a fixed port the client connects to it directly.
    mktempdir() do directory
        launcher=joinpath(directory,"launcher.sh")   # stays up until the fake service has answered SHUTDOWN (at most 2 min)
        write(launcher,"#!/bin/bash\nfor i in {1..1200}; do [[ -e \"\$1.done\" ]] && exit 0; sleep 0.1; done; exit 1\n")
        chmod(launcher,0o755)
        checkpoint=joinpath(directory,"model.pt"); touch(checkpoint)
        spec=FSDPModelSpec(:H,checkpoint,PopulationMetadata(FFNO_INPUT_CHANNELS,("H level 1",),"test-hash"))
        manifests=Set{String}()       # those of earlier launches
        # returns its port and its checks (a @test in this task would not reach the testset)
        function fake_service(listener)
            checks=Pair{String,Bool}[]
            manifest=""
            while isempty(manifest)
                found=filter(f->endswith(f,".toml") && !(f in manifests),readdir(directory;join=true))
                isempty(found) ? sleep(0.05) : (manifest=only(found))
            end
            push!(manifests,manifest)
            service=FFNOInversion.TOML.parsefile(manifest)["service"]
            # a launch's files are named by host, pid and time, not by the pid alone; the handshake's secret is not in the
            # names (they are on the launcher's command line), and only this user can read the manifest that holds it
            token=service["token"]; port_file=service["port_file"]; stem=first(splitext(manifest))
            push!(checks,"named by host and pid"=>startswith(basename(manifest),"ffno-fsdp-service-$(gethostname())-$(getpid())-"),
                "port file and log beside it"=>port_file==stem*".port" && isfile(stem*".log"),
                "secret not in the names"=>!occursin(token,manifest),
                "random secret, manifest private"=>length(token)==32 && filemode(manifest)&0o777==0o600)
            if listener===nothing
                push!(checks,"asks for any port"=>service["port"]==0)
                listener=listen(ip"127.0.0.1",0)
                write(port_file,"$(getsockname(listener)[2])\n")
            end
            port=Int(getsockname(listener)[2]); peer=accept(listener)
            push!(checks,"handshake"=>strip(readline(peer))=="HELLO $(service["token"])")
            println(peer,"READY 2 1 1 FFNO_PASSES"); flush(peer)
            push!(checks,"shutdown"=>strip(readline(peer))=="SHUTDOWN")
            println(peer,"BYE"); flush(peer); close(peer); close(listener)
            touch(manifest*".done"); port,checks
        end
        server=@async fake_service(nothing)
        client=withenv("FFNO_FSDP_SERVICE_PORT"=>nothing) do
            launch_fsdp_service([spec];launcher,host="127.0.0.1",timeout_seconds=60,diagnostics_directory=directory)
        end
        @test client.world_size==1
        @test isempty(close_fsdp_service!(client;timeout_seconds=30))   # the fake service returns after SHUTDOWN
        served,checks=fetch(server)
        @test client.port==served!=0 && length(checks)==7
        for (what,ok) in checks; @test (what,ok)==(what,true); end
        first_launch=readdir(directory)

        # a second launch from the same process (the same pid) writes files of its own beside the first's
        fixed=listen(ip"127.0.0.1",0); port=Int(getsockname(fixed)[2])
        server=@async fake_service(fixed)
        client=launch_fsdp_service([spec];launcher,host="127.0.0.1",port,timeout_seconds=60,diagnostics_directory=directory)
        @test isempty(close_fsdp_service!(client;timeout_seconds=30))
        served,checks=fetch(server)
        @test client.port==served==port && length(checks)==6
        for (what,ok) in checks; @test (what,ok)==(what,true); end
        @test length(manifests)==2 && all(f->isfile(joinpath(directory,f)),first_launch)
    end
end

mutable struct DeadServiceTestEquilibrium <: FFNOInversion.AbstractEquilibriumBackend
    closed::Bool
end
FFNOInversion.close_equilibrium!(b::DeadServiceTestEquilibrium)=(b.closed=true; nothing)

@testset "Phase 6 FSDP service that dies mid-request" begin
    # The GPU service accepts a PREDICT, then dies (as job 2622023's workers did with
    # SIGSEGV). The prediction error must survive cleanup, and cleanup must still close the
    # socket, stop the launcher process, close the log and close the equilibrium.
    listener=listen(ip"127.0.0.1",0); port=Int(getsockname(listener)[2])
    server=@async begin
        peer=accept(listener)
        fields=split(readline(peer)); nz,nx,ny=parse.(Int,fields[3:5])
        FFNOInversion._read_float32_array(peer,(6,nz,nx,ny))
        FFNOInversion._read_float32_array(peer,(nz,nx,ny))
        close(peer); close(listener)
    end
    socket=connect(ip"127.0.0.1",port)
    log_path,log_stream=mktemp()
    process=run(`sleep 600`;wait=false)
    metadata=PopulationMetadata(FFNO_INPUT_CHANNELS,("H level 1",),"test-hash")
    service=FSDPServiceClient(socket,process,log_stream,"127.0.0.1",port,"token",2,
        Dict(:H=>metadata),ReentrantLock(),false)
    model=FSDPFFNOModel(service,:H,metadata,0)
    populations=CompositeDistributedPopulationModel(Dict(:H=>RootDistributedPopulationModel(model,1)))
    equilibrium=DeadServiceTestEquilibrium(false)
    grid=Grid3D([-4.0,-2.0],[0.0,5.0e4],[0.0,5.0e4])
    shape=(2,2,2); zero3=zeros(shape)
    atmosphere=Atmosphere3D(grid,fill(5500.0,shape),copy(zero3),copy(zero3),copy(zero3),copy(zero3);
        rho=fill(1e-7,shape),ne=fill(1e17,shape),z=reshape(repeat([-2e5,0.0],4),shape))
    out=zeros(Float64,shape...,1)

    primary=try
        try
            predict_populations!(out,model,atmosphere)
        catch
            withenv("FFNO_FSDP_SHUTDOWN_TIMEOUT"=>"1") do
                close_model_resources!(populations,equilibrium,serial_context())
            end
            rethrow()
        end
        nothing
    catch exception
        exception
    end
    wait(server)
    @test primary isa ErrorException
    @test occursin("truncated FSDP service response",primary.msg)
    @test service.closed && !isopen(socket)
    @test !process_running(process)
    @test !isopen(log_stream)
    @test equilibrium.closed
    @test isempty(close_fsdp_service!(service))           # idempotent
    rm(log_path;force=true)
end

@testset "Population model request order" begin
    models=Dict(:H=>1,:CA=>2)
    @test FFNOInversion._population_model_order(models)==[:CA,:H]
    withenv("FFNO_POPULATION_MODEL_ORDER"=>"H, CA") do
        @test FFNOInversion._population_model_order(models)==[:H,:CA]
    end
    withenv("FFNO_POPULATION_MODEL_ORDER"=>"H") do
        @test_throws ArgumentError FFNOInversion._population_model_order(models)
    end
end
