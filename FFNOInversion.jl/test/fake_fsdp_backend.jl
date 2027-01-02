using Sockets, Test, FFNOInversion

# A population service on a local socket, speaking the FSDP protocol: PREDICT returns a constant (or the temperature
# feature scaled to 1 at 5000 K) on every level; VJP returns zeros. The production-backend checks accept it. It keeps
# the last inputs for a request marked SAME_INPUTS (the client then sends none) and sends no height cotangent for one
# marked FIXED_HEIGHTS, as the service does.
function fake_fsdp_population_backend(;levels=1,value=1.0f10,temperature_scaled=false)
    listener=listen(ip"127.0.0.1",0); port=Int(getsockname(listener)[2])
    server=@async begin
        peer=accept(listener); features=nothing
        try
            while true
                fields=split(readline(peer)); operation=fields[1]
                if operation=="PREDICT"
                    nz,nx,ny,nlevels=parse.(Int,fields[3:6])
                    @test nlevels==levels
                    if !("SAME_INPUTS" in fields)
                        features=FFNOInversion._read_float32_array(peer,(6,nz,nx,ny))
                        FFNOInversion._read_float32_array(peer,(nz,nx,ny))
                    end
                    println(peer,"OK PREDICT $nz $nx $ny $nlevels")
                    base=temperature_scaled ? value.*(@view(features[1,:,:,:]))./5000f0 :
                        fill(value,nz,nx,ny)
                    predicted=repeat(reshape(base,nz,nx,ny,1),1,1,1,nlevels)
                    FFNOInversion._write_float32_array(peer,predicted); flush(peer)
                elseif operation=="VJP"
                    nz,nx,ny,nlevels=parse.(Int,fields[3:6])
                    if !("SAME_INPUTS" in fields)
                        features=FFNOInversion._read_float32_array(peer,(6,nz,nx,ny))
                        FFNOInversion._read_float32_array(peer,(nz,nx,ny))
                    end
                    FFNOInversion._read_float32_array(peer,(nz,nx,ny,nlevels))
                    println(peer,"OK VJP $nz $nx $ny $nlevels")
                    FFNOInversion._write_float32_array(peer,zeros(Float32,6,nz,nx,ny))
                    "FIXED_HEIGHTS" in fields || FFNOInversion._write_float32_array(peer,zeros(Float32,nz,nx,ny))
                    flush(peer)
                elseif operation=="MEMORY"
                    # two GPUs on this host: peak allocated, reserved and total bytes
                    println(peer,"OK MEMORY 2\n$(gethostname()) 0 3221225472 4294967296 85899345920\n"*
                        "$(gethostname()) 1 2147483648 4294967296 85899345920"); flush(peer)
                elseif operation=="SHUTDOWN"
                    println(peer,"BYE"); flush(peer); break
                else
                    error("unexpected fake FSDP operation: $operation")
                end
            end
        finally
            close(peer); close(listener)
        end
    end
    socket=connect(ip"127.0.0.1",port)
    metadata=PopulationMetadata(FFNO_INPUT_CHANNELS,Tuple("level $index" for index in 1:levels),
        "fake-fsdp-checkpoint")
    service=FSDPServiceClient(socket,nothing,nothing,"127.0.0.1",port,"test-token",2,
        Dict(:H=>metadata),ReentrantLock(),false)
    RootDistributedPopulationModel(FSDPFFNOModel(service,:H,metadata,0),levels),server
end
