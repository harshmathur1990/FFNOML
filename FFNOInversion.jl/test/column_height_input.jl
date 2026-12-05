using Test, FFNOInversion, HDF5, TOML
F=FFNOInversion
@testset "independent source column heights" begin
 g=Grid3D(VerticalAxis(:z_m,[300.,200.,100.]),[0.,10.],[0.,10.])
 z=repeat(reshape([300.,200.,100.],3,1,1),1,2,2);z[:,2,1].+=[70.,30.,10.]
 onefield=ones(3,2,2)
 a=Atmosphere3D(g,6000onefield,zero(onefield),zero(onefield),zero(onefield),zero(onefield);z=copy(z),rho=onefield,ne=onefield,pgas=onefield,chi500=.01onefield,column_heights=true)
 @test check_coordinate_consistency(a)
 F._given_columns!(a)
 @test a.z==z
 @test a.logtau500[:,1,1]!=a.logtau500[:,2,1]
 a.column_heights=false
 @test_throws ArgumentError check_coordinate_consistency(a)
 a.column_heights=true;a.z[2,1,1]=400
 @test_throws ArgumentError check_coordinate_consistency(a)
end

@testset "column height input and distribution" begin
    mktempdir() do directory
        path=joinpath(directory,"atmos.h5")
        z=repeat(reshape([300.,200.,100.],3,1,1),1,2,2);z[:,1,2].+=[70.,30.,10.]
        h5open(path,"w") do f
            f["z_m"]=[300.,200.,100.];f["x_m"]=[0.,10.];f["y_m"]=[0.,10.]
            f["z_columns_m"]=z
            for name in ("temperature","vx","vy","vz","rho","ne","pgas")
                f[name]=fill(name=="temperature" ? 6000. : name in ("vx","vy","vz") ? 0. : 1.,3,2,2)
            end
        end
        cfg=TOML.parsefile(joinpath(@__DIR__,"..","..","examples","inversion_run","forward_z.toml"))
        cfg["inputs"]["initial_atmosphere_file"]=path
        cfg["atmosphere"]["storage_order"]="julia"
        cfg["atmosphere"]["datasets"]=Dict(n=>n for n in ("z_m","x_m","y_m","z_columns_m","temperature","vx","vy","vz","rho","ne","pgas"))
        cfg["grid"]=Dict("dx_m"=>10.,"dy_m"=>10.)
        cfg["regions"]=cfg["regions"][1:2]
        cfg["equilibrium"]["eos_table_file"]=get(ENV,"HSEMHS_EOS_TABLE","/mn/stornext/d9/data/harshm/data/hsemhs/cache/eos_table_fullz.h5")
        configpath=joinpath(directory,"forward.toml")
        open(io->TOML.print(io,cfg),configpath,"w")
        c=load_config(configpath);a=F.read_inversion_inputs(c).atmosphere
        @test a.column_heights
        @test a.z==permutedims(z,(1,3,2))
        context=serial_context()
        d=distribute_atmosphere(Float64,a,context);b=gather_atmosphere(d,context)
        @test b.column_heights && b.z==a.z
        local_a=local_atmosphere(a,tile_for_rank(2,2,0,1))
        @test local_a.column_heights && local_a.z==a.z
        cfg["view"]=Dict("mu"=>0.8)
        open(io->TOML.print(io,cfg),configpath,"w")
        @test_throws ArgumentError load_config(configpath)
    end
end
