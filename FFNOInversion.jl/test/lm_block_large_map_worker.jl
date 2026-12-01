# Opt-in preconditioner storage/scaling check; no atmosphere or GPU network is allocated.
using FFNOInversion, LinearAlgebra, Test
F=FFNOInversion
nx=parse(Int,get(ENV,"LM_LARGE_NX","252"));ny=nx
specs=ControlMapSpec{Float64}[]
for variable in (:temperature,:vx,:vy,:vz,:vturb)
    push!(specs,ControlMapSpec(variable,NodeField(fill(5000.,10,nx,ny),collect(range(-8.,1.5;length=10)));
        lower=0.1,upper=20000.,scale=1000.))
end
layout=ControlMapLayout(specs);n=layout.parameter_count
blocks=F._lm_control_blocks(layout,64)
@test length(blocks)==nx*ny
@test all(b->length(b)==50,blocks)
sketch=Matrix{Float64}(undef,n,2)
for i in 1:n
    sketch[i,1]=sin(i);sketch[i,2]=cos(i)
end
diagonal=ones(n);active=falses(n)
elapsed=@elapsed m=F._lm_block_preconditioner(blocks,diagonal,sketch,active,0.01,0.5)
rhs=ones(n);out=similar(rhs)
apply_seconds=@elapsed F._lm_precondition!(out,m,rhs)
@test all(isfinite,out)
@test dot(rhs,out)>0
b=first(blocks)
matrix=0.51I+0.5.*sketch[b,:]*sketch[b,:]'
@test out[b]≈matrix\rhs[b] rtol=1e-11
bytes=Base.summarysize(m)
@test bytes<64n # Includes sketch, indices, inverse diagonal, small factors and metadata.
println("LM_BLOCK_LARGE_MAP_OK controls=$n blocks=$(length(blocks)) storage_bytes=$bytes setup_seconds=$elapsed apply_seconds=$apply_seconds")
