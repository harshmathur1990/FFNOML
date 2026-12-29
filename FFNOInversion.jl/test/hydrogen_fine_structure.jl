using Test
using FFNOInversion
import Muspel
import YAML

# The hydrogen fine-structure atom (inputs/atoms/atom.h_fs_tiago2.yaml) on the FFNO's n levels: built by its script from
# atom.h6_tiago2.yaml, its lines put on the parent levels with the shares g / 2n², and, with every component at its
# parent line's centre, its lines add up to the parent line in opacity, emissivity, tangent and adjoint.
@testset "Hydrogen fine-structure atom and its population shares" begin
    F=FFNOInversion
    dir=get(ENV,"FFNO_ATOM_DIR",joinpath(@__DIR__,"..","..","inputs","atoms"))
    parent_file=joinpath(dir,"atom.h6_tiago2.yaml"); fs_file=joinpath(dir,"atom.h_fs_tiago2.yaml")

    # the file is the script's output
    mktempdir() do tmp
        out=joinpath(tmp,"atom.yaml")
        run(pipeline(`$(Base.julia_cmd()) --project=$(joinpath(@__DIR__,"..")) $(joinpath(@__DIR__,"..","scripts","build_hydrogen_fine_structure_atom.jl")) $parent_file $out`;stderr=devnull))
        @test read(out,String)==read(fs_file,String)
    end

    parent=YAML.load_file(parent_file); fs=YAML.load_file(fs_file)
    plevels=parent["atomic_levels"]; levels=fs["atomic_levels"]
    energy(l)=Float64(l["energy"]["value"])
    n_of(id)=isqrt(plevels[id]["g"]÷2)
    # the sublevels' g-weighted mean energy is the parent's; their offsets are the Dirac fine structure, within the Lamb shift
    for (pid,plevel) in plevels
        sub=[l for l in values(levels) if l["parent"]==pid]
        @test sum(l["g"] for l in sub)==plevel["g"]
        @test sum(l["g"]*energy(l) for l in sub)/plevel["g"]≈energy(plevel) atol=1e-6
        plevel["stage"]==1 || continue
        n=n_of(pid); n==1 && continue
        dirac(j)=-109677.583*(1/137.035999)^2/n^4*(n/(j+1/2)-3/4)
        mean=sum(l["g"]*dirac((l["g"]-1)/2) for l in sub)/plevel["g"]
        for l in sub
            @test energy(l)-energy(plevel)≈dirac((l["g"]-1)/2)-mean atol=0.036*(2/n)^3+1e-4
        end
    end
    # the components' sum(g_l f) is the parent line's g_l f
    gf=Dict{Tuple{String,String},Float64}()
    for t in fs["radiative_bound_bound"]
        u,l=t["transition"]; key=(levels[u]["parent"],levels[l]["parent"])
        gf[key]=get(gf,key,0.0)+levels[l]["g"]*t["f_value"]
    end
    @test length(gf)==length(parent["radiative_bound_bound"])==10
    for t in parent["radiative_bound_bound"]
        u,l=t["transition"]; @test gf[(u,l)]≈plevels[l]["g"]*t["f_value"] rtol=1e-12
    end

    # the lines on the FFNO's levels: parent indices, shares g / 2n², J and LS Landé factors, the parent's reference shifted
    lines=F.ffno_atom_lines(:H,fs_file); plines=F.ffno_atom_lines(:H,parent_file)
    @test length(lines)==74 && all(l->l.level_count==6,lines)
    @test all(l->l.lower_fraction≈(2l.lower_j+1)/(2l.lower_level^2) && l.upper_fraction≈(2l.upper_j+1)/(2l.upper_level^2),lines)
    halpha=filter(l->(l.lower_level,l.upper_level)==(2,3),lines); ph=only(filter(l->(l.lower_level,l.upper_level)==(2,3),plines))
    @test length(halpha)==7 && all(l->!l.resonance,halpha) && all(l->l.resonance,filter(l->l.lower_level==1,lines))
    @test all(l->l.reference_vacuum_nm-ph.reference_vacuum_nm≈l.atom_vacuum_nm-ph.atom_vacuum_nm,halpha)
    @test maximum(l->abs(l.atom_vacuum_nm-ph.atom_vacuum_nm),halpha)<0.02
    lyman=filter(l->(l.lower_level,l.upper_level)==(1,2),lines)
    @test sort([l.upper_j for l in lyman])==[0.5,1.5] && all(l->l.upper_lande≈(l.upper_j==0.5 ? 2/3 : 4/3) && l.lower_lande==2,lyman)
    @test effective_lande(zeeman_pattern(only(filter(l->(l.lower_j,l.upper_j)==(1.5,2.5),halpha))))≈1.1   # 3d 2D5/2 - 2p 2P3/2
    # a region selects every component
    region=SpectralRegionConfig(656.192e-9,0.002e-9,88,1.0,:none,nothing,[SpectralSourceConfig(:ffno,nothing)])
    @test sort([l.line_index for l in ffno_region_lines(region,lines)])==sort([l.line_index for l in halpha])

    # synthesis: the components at the parent's centre add up to the parent line; also through the population limits
    nz=5
    grid=Grid3D(VerticalAxis(:z_m,collect(range(4e6,0.0;length=nz))),[0.0],[0.0],ViewGeometry())
    a=Atmosphere3D(grid,reshape([9000.0,8000.0,7000.0,6000.0,5500.0],nz,1,1),zeros(nz,1,1),zeros(nz,1,1),
        reshape([1e3,-2e3,500.0,0.0,1e2],nz,1,1),reshape([2e3,1e3,1e3,5e2,0.0],nz,1,1);z=repeat(reshape(collect(range(4e6,0.0;length=nz)),nz,1,1),1,1,1))
    a.rho=reshape([1e-9,1e-8,1e-7,1e-6,1e-5],nz,1,1); a.pgas=a.rho.*3e4; a.ne=a.rho.*1e24
    nh=a.rho./F._GIVEN_MASS_PER_H_KG
    p=[nh[k,1,1]*f for k in 1:nz,_ in 1:1,_ in 1:1,f in (0.7,1e-3,1e-4,1e-5,1e-6,0.3)]
    p[1,1,1,:].*=1000.0                                   # over the population limit
    p[2,1,1,3]=p[2,1,1,2]*5.0                             # inverted: capped
    w=collect(range(656.30e-9,656.65e-9;length=41)); nw=length(w)
    chi_bar=reshape(sin.(1:nz*nw),nz,nw).*1e3; eta_bar=reshape(cos.(1:nz*nw),nz,nw).*1e-9
    d=F.AtmosphereCotangent(a); d.temperature.=50.0; d.ne.=a.ne.*1e-2; d.vz.=30.0; d.vturb.=10.0; d.rho.=a.rho.*1e-3
    pd=p.*reshape([0.01,-0.02,0.03,0.0,0.0,-0.01],1,1,1,6)
    function products(models)
        chi=zeros(nz,nw); eta=zeros(nz,nw); cd=zeros(nz,nw); ed=zeros(nz,nw)
        bar=F.AtmosphereCotangent(a); pbar=zeros(size(p))
        for m in models
            F.add_opacity_emissivity!(chi,eta,m,w,a,1,1,p)
            F.add_opacity_emissivity_jvp!(cd,ed,m,w,a,p,d,pd,1,1,q->q===p ? pd : zeros(size(q)))
            F.add_opacity_emissivity_vjp!(bar,pbar,q->q===p ? pbar : zeros(size(q)),chi_bar,eta_bar,m,w,a,1,1,p)
        end
        chi,eta,cd,ed,bar,pbar
    end
    # neutral H of the broadening given with the atmosphere (a copy of the populations' neutral levels), so that only the
    # line levels see the shares
    a.h_neutral=dropdims(sum(p[:,:,:,1:5];dims=4);dims=4); a.h_proton=p[:,:,:,6]
    model(file,line;kw...)=build_muspel_line_model(a,file,line.line_index,line.lower_level,line.upper_level;
        center_nm=ph.atom_vacuum_nm,population_limit=1.09,no_inversion=true,kw...)
    whole=products([model(parent_file,ph)])
    parts=products([model(fs_file,l;lower_fraction=l.lower_fraction,upper_fraction=l.upper_fraction) for l in halpha])
    close(x,y)=maximum(abs,x-y)<=2e-5*maximum(abs,y)
    @test all(close(parts[i],whole[i]) for i in 1:4)
    @test close(parts[6],whole[6]) && all(close(getfield(parts[5],f),getfield(whole[5],f)) for f in (:temperature,:ne,:rho,:vz,:vturb))
    @test any(!iszero,whole[6][:,:,:,2]) && any(!iszero,whole[6][:,:,:,3]) && whole[5].rho[1]!=0
    # the components share one parsed atom and one Voigt table (and a line holds no continuum of its own)
    ext=Base.get_extension(F,:FFNOInversionMuspelExt)
    a1,a2=(model(fs_file,l) for l in halpha[1:2])
    @test a1.voigt===a2.voigt && !hasfield(typeof(a1),:continuum)
    @test ext._shared_atom(fs_file)===ext._shared_atom(fs_file) && a1.line===ext._shared_atom(fs_file).lines[halpha[1].line_index]
    # the shares cost nothing in the opacity loop
    bytes(m)=begin chi=zeros(nz,nw); eta=zeros(nz,nw); F.add_opacity_emissivity!(chi,eta,m,w,a,1,1,p)
        minimum(@allocated(F.add_opacity_emissivity!(chi,eta,m,w,a,1,1,p)) for _ in 1:3) end
    @test bytes(model(fs_file,halpha[1];lower_fraction=halpha[1].lower_fraction,upper_fraction=halpha[1].upper_fraction))<=bytes(model(parent_file,ph))
end
