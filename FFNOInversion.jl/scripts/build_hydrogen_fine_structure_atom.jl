# The hydrogen fine-structure atom for polarized synthesis from FFNO populations: every n <= 5 level of a parent n-level
# atom (atom.h6_tiago2.yaml, the FFNO's) split into its n l j sublevels, and each parent line into its fine-structure
# components, which are then Zeeman-split in LS coupling.
#
#   energies   the parent's level energy plus the sublevel's NIST offset from the g-weighted mean of its n (so the
#              g-weighted mean of the sublevels is the parent's energy)
#   f          the parent line's f shared out by the exact non-relativistic hydrogenic line strengths of the components,
#              so that sum(g_l f) over the components equals the parent's g_l f
#   broadening the parent line's entries, profile type (Doppler for Lyman α and β) and wavelength grid, copied as written
#
# Populations: a sublevel holds g / (2 n²) of its parent's (`parent` of each level, `parent_atom` of the file); the FFNO
# predicts the parent's levels. The file is for line synthesis only: no bound-free transitions (the continuum is
# Muspel's) and no collisions.
#
# usage: julia --project=FFNOInversion.jl FFNOInversion.jl/scripts/build_hydrogen_fine_structure_atom.jl PARENT.yaml OUT.yaml

import YAML

# NIST ASD H I level energies [cm⁻¹] (Kramida 2010), n <= 5: (n, l, 2j) => energy
const NIST=Dict(
    (1,0,1)=>0.0,
    (2,1,1)=>82258.9191133,(2,0,1)=>82258.9543992821,(2,1,3)=>82259.2850014,
    (3,1,1)=>97492.211200,(3,0,1)=>97492.221701,(3,2,3)=>97492.319433,(3,1,3)=>97492.319611,(3,2,5)=>97492.355566,
    (4,1,1)=>102823.8485825,(4,0,1)=>102823.8530211,(4,1,3)=>102823.8943175,(4,2,3)=>102823.894250,(4,2,5)=>102823.9094871,
    (4,3,5)=>102823.90949,(4,3,7)=>102823.917091,
    (5,1,1)=>105291.62867,(5,0,1)=>105291.63094,(5,1,3)=>105291.65209,(5,2,3)=>105291.651993,(5,2,5)=>105291.659796,
    (5,3,5)=>105291.65983494,(5,3,7)=>105291.66370,(5,4,7)=>105291.66373033,(5,4,9)=>105291.66607200)
const ORBITAL="SPDFG"

# ∫ R_nl R_n'l' r³ dr squared [a₀²], exact: R_nl = N ρ^l e^(-ρ/2) L^(2l+1)_(n-l-1)(ρ), ρ = 2r/n, N² = (2/n)³ (n-l-1)! / (2n (n+l)!)
function radial_squared(n,l,m,k)
    poly(n,l)=[(i,(-1)^i*binomial(big(n+l),n-l-1-i)//factorial(big(i))*(2//big(n))^(l+i)) for i in 0:n-l-1]   # r^(l+i) coefficients
    norm2(n,l)=(2//big(n))^3*factorial(big(n-l-1))//(2n*factorial(big(n+l)))
    a=1//big(n)+1//big(m); total=big(0)//1
    for (i,c) in poly(n,l),(j,d) in poly(m,k)
        p=l+i+k+j+3; total+=c*d*factorial(big(p))//a^(p+1)
    end
    norm2(n,l)*norm2(m,k)*total^2
end

# {a b c; d e f}² exact, arguments doubled (Racah's formula)
function sixj_squared(a,b,c,d,e,f)
    Δ2(x,y,z)=factorial(big((x+y-z)÷2))*factorial(big((x-y+z)÷2))*factorial(big((-x+y+z)÷2))//factorial(big((x+y+z)÷2+1))
    s=big(0)
    for t in max(a+b+c,a+e+f,d+b+f,d+e+c)÷2:min(a+b+d+e,a+c+d+f,b+c+e+f)÷2
        s+=(-1)^t*factorial(big(t+1))//(factorial(big(t-(a+b+c)÷2))*factorial(big(t-(a+e+f)÷2))*factorial(big(t-(d+b+f)÷2))*
            factorial(big(t-(d+e+c)÷2))*factorial(big((a+b+d+e)÷2-t))*factorial(big((a+c+d+f)÷2-t))*factorial(big((b+c+e+f)÷2-t)))
    end
    Δ2(a,b,c)*Δ2(a,e,f)*Δ2(d,b,f)*Δ2(d,e,c)*s^2
end

# line strength of n l j -> n' l' j' (j doubled), in units of e² a₀²
strength(n,l,j,m,k,i)=abs(l-k)==1 && abs(j-i)<=2 ? (j+1)*(i+1)*sixj_squared(2l,j,1,i,2k,2)*max(l,k)*radial_squared(n,l,m,k) : big(0)//1

sublevels(n)=[(l,j) for l in 0:n-1 for j in (2l-1,2l+1) if j>0]
level_id(n,l,j)="lev$(n)$(lowercase(ORBITAL[l+1]))$(j)"
label(n,l,j)="H I $(n)$(ORBITAL[l+1]) 2$(ORBITAL[l+1])$(iseven(l) ? "E" : "O") $(j)/2"

function main(parent_path,out_path)
    parent=YAML.load_file(parent_path); text=read(parent_path,String)
    levels=parent["atomic_levels"]
    nof=Dict(id=>Int(level["g"]==1 ? 0 : isqrt(level["g"]÷2)) for (id,level) in levels if level["stage"]==1)
    all(2nof[id]^2==levels[id]["g"] for id in keys(nof)) || error("the parent's neutral levels must be hydrogen's n levels, g = 2n²")
    idof=Dict(n=>id for (id,n) in nof)
    maximum(values(nof))<=5 || error("NIST energies are tabulated to n = 5")
    blocks=split(text,r"\n  - transition: ")[2:end]           # the line entries as written, after their transition
    io=IOBuffer()
    println(io,"%YAML 1.1\n---\n# Hydrogen fine-structure atom, n <= 5, built from $(basename(parent_path)) by",
        " FFNOInversion.jl/scripts/build_hydrogen_fine_structure_atom.jl (see there):\n# sublevel energies = parent energy +",
        " NIST offset, f = parent f x hydrogenic component strengths, broadening and wavelengths the parent line's.\n",
        "# A sublevel holds g / g_parent of its parent level's population. For line synthesis only.\n")
    println(io,"element:\n  symbol: H\n  abundance: $(parent["element"]["abundance"])\n  atomic_mass: {value: $(parent["element"]["atomic_mass"]["value"]), unit: u}\n")
    println(io,"parent_atom: $(basename(parent_path))\n\natomic_levels:")
    for n in sort!(collect(values(nof)))
        sub=sublevels(n); mean=sum((j+1)*NIST[(n,l,j)] for (l,j) in sub)/(2n^2)
        e0=Float64(levels[idof[n]]["energy"]["value"])
        for (l,j) in sub
            println(io,"  $(level_id(n,l,j)): {energy: {value: $(round(e0+NIST[(n,l,j)]-mean;digits=7)), unit: cm^-1}, g: $(j+1), stage: 1, label: $(label(n,l,j)), parent: $(idof[n])}")
        end
    end
    for (id,level) in levels
        level["stage"]==2 || continue
        println(io,"  $id: {energy: {value: $(level["energy"]["value"]), unit: cm^-1}, g: $(level["g"]), stage: 2, label: $(level["label"]), parent: $id}")
    end
    println(io,"\nradiative_bound_bound:")
    for (t,block) in zip(parent["radiative_bound_bound"],blocks)
        a,b=t["transition"]; nu,nl=minmax(nof[a],nof[b]) |> reverse
        # profile, broadening, wavelengths as written (the entry's indented lines); f replaced
        body=[line for line in split(block,'\n')[2:end] if startswith(line,"    ") && !occursin("f_value",line)]
        components=[(l,j,k,i,strength(nu,l,j,nl,k,i)) for (l,j) in sublevels(nu) for (k,i) in sublevels(nl)]
        components=filter(c->c[5]>0,components); total=sum(c[5] for c in components)
        # the hydrogenic f of the n line, f = (2/3) ΔE S / g_l (atomic units), against the parent's
        hydrogenic=2/3*(1/nl^2-1/nu^2)/2*Float64(total)/(2nl^2)
        println(stderr,"$nu -> $nl: $(length(components)) components, hydrogenic f $(round(hydrogenic;sigdigits=5)), parent $(t["f_value"])")
        for (l,j,k,i,s) in components
            f=Float64(2nl^2*big(t["f_value"])*s/total/(i+1))
            println(io,"  - transition: [$(level_id(nu,l,j)), $(level_id(nl,k,i))]\n    f_value: $(repr(f))")
            foreach(line->println(io,line),body)
        end
    end
    println(io,"\nradiative_bound_free: []")
    write(out_path,String(take!(io)))
end

main(ARGS...)
