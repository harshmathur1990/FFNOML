using Test
using FFNOInversion

# Zeeman patterns in LS coupling, as Muspel's `stokes` branch computes them (its tests' cases), and the Landé factors of
# the lines: from the FFNO atoms' level labels and from the Kurucz list's Landé columns.
@testset "Zeeman patterns and Landé factors" begin
    F=FFNOInversion
    pattern(Sl,Ll,Jl,Su,Lu,Ju)=ZeemanPattern(Jl,lande_ls(Sl,Ll,Jl),Ju,lande_ls(Su,Lu,Ju))
    groups(p)=(p.sigma_r_strength,p.sigma_r_shift,p.pi_strength,p.pi_shift,p.sigma_b_strength,p.sigma_b_shift)
    @test lande_ls(0,0,0)==1 && lande_ls(1,0,1)==2 && lande_ls(1,1,1)==1.5 && lande_ls(1//2,1,3//2)≈4/3
    @test effective_lande(1,1,1,1)==1 && effective_lande(2,2.5,1,1)==effective_lande(1,1,2,2.5)

    # strengths: each group adds up to 1; the normal triplet has one component of strength 1 in each
    @test zeeman_strength(1,1,1,1)==0.5 && zeeman_strength(2,2,1,1)==0.1
    @test zeeman_strength(1,0,1,0)==zeeman_strength(1,0,0,0)==zeeman_strength(1,0,-1,0)==1
    for J in (1,10)
        sums=zeros(3)
        for Ml in -J:J,Mu in -J:J; abs(Mu-Ml)<=1 && (sums[Mu-Ml+2]+=zeeman_strength(J,J,Ml,Mu)); end
        @test all(≈(1),sums)
    end
    @test_throws DomainError zeeman_strength(0,0,1,0)
    @test_throws DomainError zeeman_strength(3,0,1,0)
    @test_throws DomainError zeeman_strength(1,1,2,0)

    # patterns: normal and anomalous Zeeman; the shifts g_u M_u - g_l M_l
    @test groups(pattern(0,1,1,0,1,0))==([1],[-1],[1],[0],[1],[1])
    @test groups(pattern(0,1,0,0,1,1))==([1],[-1],[1],[0],[1],[1])
    @test groups(pattern(1,1,1,1,1,1))==([0.5,0.5],[-1.5,-1.5],[0.5,0.5],[0,0],[0.5,0.5],[1.5,1.5])
    for conf in ((3.5,3,4,2.5,4,4),(9.5,10,16,10.5,10,16))
        p=pattern(conf...)
        @test length(p.sigma_r_strength)==length(p.sigma_b_strength) && maximum(p.pi_shift)≈-minimum(p.pi_shift)
        @test sum(p.sigma_r_strength)≈1 && sum(p.pi_strength)≈1 && sum(p.sigma_b_strength)≈1
        # the strength-weighted mean σ shift is the effective Landé factor
        @test sum(p.sigma_b_strength.*p.sigma_b_shift)≈effective_lande(p) && sum(p.sigma_r_strength.*p.sigma_r_shift)≈-effective_lande(p)
    end
    @test_throws ArgumentError ZeemanPattern(1,NaN,0,1.0)
    @test F.LARMOR_COEFFICIENT*(630.25e-9)^2≈4.67e-13*(6302.5)^2*1e-10*1e4 rtol=1e-3   # Δλ_B = 4.67e-13 λ²[Å] B[G] Å

    # term symbols in atom and Kurucz labels
    @test ls_term("CA II 3P6 4S 2SE")==(1//2,0) && ls_term("CA II 3P6 3D 2DE 5/2")==(1//2,2) && ls_term("CA II 3P6 4P 2PO 3")==(1//2,1)
    @test ls_term("CA III 3P6 1SE")==(0,0) && ls_term("FeI 3d6 4s 5s e5DE 2")==(2,2) && ls_term("FEI 3D6 4S 4P z7DE 3")==(3,2)
    @test ls_term("O II 2P2(3PE) 3P 4PO")==(3//2,1) && ls_term("HE I 1S 5F 3FO 4")==(1,3)
    @test ls_term("s6D)5s e5D")==(2,2) && ls_term("5Dsp3P z5P")==(2,1)
    @test ls_term("CA III GROUND TERM")===nothing && ls_term("H BF N=1")===nothing

    # the FFNO atoms: Ca II 8542 (3d 2D5/2 - 4p 2P3/2) has g_eff = 1.1, 8498 (2D3/2 - 2P3/2) 16/15; the H n levels none
    dir=get(ENV,"FFNO_ATOM_DIR",joinpath(@__DIR__,"..","..","inputs","atoms"))
    ca=FFNOInversion.ffno_atom_lines(:CA,joinpath(dir,"atom.ca2.yaml"))
    @test effective_lande(zeeman_pattern(ca[5]))≈1.1 && effective_lande(zeeman_pattern(ca[4]))≈16/15
    @test all(l->l.lower_fraction==l.upper_fraction==1,ca)
    @test all(l->isnan(l.lower_lande),FFNOInversion.ffno_atom_lines(:H,joinpath(dir,"atom.h6_tiago2.yaml")))
    # an explicit lande entry overrides the label
    mktempdir() do tmp
        path=joinpath(tmp,"x.yaml")
        write(path,"element: {symbol: Ca}\natomic_levels:\n  a: {energy: {value: 0.0, unit: cm^-1}, g: 2, stage: 2, label: CA II 4S 2SE, lande: 2.002}\n  b: {energy: {value: 25000.0, unit: cm^-1}, g: 4, stage: 2, label: CA II 4P 2PO 3/2}\nradiative_bound_bound:\n  - {transition: [b, a], f_value: 0.6}\n")
        line=only(FFNOInversion.ffno_atom_lines(:CA,path))
        @test (line.lower_j,line.upper_j,line.lower_lande)==(0.5,1.5,2.002) && line.upper_lande≈4/3
    end

    # Kurucz: the list's Landé columns, in the order of the levels' energies (Fe I 6301.5 g_eff 1.669, 6302.5 2.487)
    kurucz=load_kurucz_linelist(joinpath(@__DIR__,"..","..","inputs","kurucz_6302.list")).lines
    @test (kurucz[1].lower_lande,kurucz[1].upper_lande)==(1.835,1.503)
    @test effective_lande(zeeman_pattern(kurucz[1]))≈1.669 && effective_lande(zeeman_pattern(kurucz[2]))≈2.487
    # without the columns: LS from the labels; a J = 0 level's 0 stands
    short=first(readlines(joinpath(@__DIR__,"..","..","inputs","kurucz_6302.list")))[1:144]
    @test F._kurucz_lande(short,145,2.0,"s6D)5s e5D")==lande_ls(2,2,2) && F._kurucz_lande(short,145,2.0,"unknown")===NaN
    @test F._kurucz_lande(short*"    0 2487",145,0.0,"e5D")==0
end
