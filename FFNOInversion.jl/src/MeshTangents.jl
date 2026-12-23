_spline_second_tangent(x,Y,M,xd,Yd)=(n=length(x);C=size(Y,1);
    _spline_second_tangent!(zeros(C,n),zeros(C,n),zeros(n),zeros(C,n),x,Y,M,xd,Yd))
"""`_spline_second_tangent` into `out` (C, n), with work arrays `rhs` (C, n), `cp` (n), `dp` (C, n)."""
function _spline_second_tangent!(out,rhs,cp,dp,x,Y,M,xd,Yd)
    n=length(x);C=size(Y,1);fill!(rhs,0.0)
    for i in 2:n-1,c in 1:C
        lo=x[i]-x[i-1];hi=x[i+1]-x[i];ld=xd[i]-xd[i-1];hd=xd[i+1]-xd[i]
        sl=(Y[c,i]-Y[c,i-1])/lo;sh=(Y[c,i+1]-Y[c,i])/hi
        rhs[c,i]=6*((Yd[c,i+1]-Yd[c,i]-sh*hd)/hi-(Yd[c,i]-Yd[c,i-1]-sl*ld)/lo)-
            ld*M[c,i-1]-2(ld+hd)*M[c,i]-hd*M[c,i+1]
    end
    _spline_solve!(out,x,rhs,cp,dp)
end

"""The work arrays of `_mesh_column_geometry_jvp!` for one task, reused column after column."""
MeshTangentScratch(nz::Integer,nm::Integer)=(values=zeros(6,nz),vd=zeros(6,nz),M=zeros(6,nz),R=zeros(6,nz),cp=zeros(nz),
    dp=zeros(6,nz),Md=zeros(6,nz),rhs=zeros(6,nz),Zj=Vector{Differential{1}}(undef,nz),Vj=Matrix{Differential{1}}(undef,6,nz),
    Mj=Matrix{Differential{1}}(undef,6,nz),deep=sizehint!(Int[],nm),top=sizehint!(Int[],nm),
    extension=Matrix{Differential{3}}(undef,3,nm))

function _mesh_column_geometry_jvp!(out,model,a,x,y,f,fd,zd;scratch=MeshTangentScratch(size(a.temperature,1),length(model.mesh)))
    s=scratch
    zc=@view(a.z[:,x,y]);values=_mesh_column_variables!(s.values,a,x,y);nz=length(zc);D=Differential{1}
    vd=s.vd; for k in 1:nz,c in 1:6; vd[c,k]=Float64(fd[c,k]); end
    for k in 1:nz; vd[1,k]/=a.temperature[k,x,y]; end
    cubic=model.interpolation===:cubic
    if cubic
        M=_spline_second!(s.M,s.R,s.cp,s.dp,zc,values);Md=_spline_second_tangent!(s.Md,s.rhs,s.cp,s.dp,zc,values,M,zd,vd)
        Zj=s.Zj; Vj=s.Vj; Mj=s.Mj
        for k in 1:nz
            Zj[k]=D(zc[k],(zd[k],))
            for c in 1:6; Vj[c,k]=D(values[c,k],(vd[c,k],)); Mj[c,k]=D(M[c,k],(Md[c,k],)); end
        end
    end
    deep=empty!(s.deep);top=empty!(s.top);k=1
    for m in eachindex(model.mesh)
        kind,k,w=_mesh_locate(zc,model.mesh[m],k)
        kind===:deep && (push!(deep,m);continue)
        kind===:top && model.corona_temperature>0 && model.mesh[m]>zc[1] && (push!(top,m);continue)
        wd=kind===:top ? 0.0 : ((1-w)*zd[k]+w*zd[k+1])/(zc[k]-zc[k+1])
        for c in 1:6
            derivative=kind===:top ? vd[c,1] : cubic ?
                only(_spline_value(Zj,Vj,Mj,c,k,D(w,(wd,))).partials) :
                (1-w)*vd[c,k]+w*vd[c,k+1]+wd*(values[c,k+1]-values[c,k])
            out[c,m]=derivative*(c==1 ? f[1,m] : 1.0)
        end
    end
    for (indices,base,corona) in ((deep,nz,false),(top,1,true))
        isempty(indices) && continue
        result=view(s.extension,:,1:length(indices))
        corona ? _extension_differential!(result,_mesh_corona!,model.eos,model.gravity,(),zc[base],values[1,base],
                values[6,base]*_LN10,(model.corona_temperature,model.corona_transition),view(model.mesh,indices)) :
            _extension_differential!(result,_mesh_deep!,model.eos,model.gravity,(model.nabla,),zc[base],values[1,base],
                values[6,base]*_LN10,view(model.mesh,indices))
        direction=(zd[base],vd[1,base],vd[6,base]*_LN10)
        for (j,m) in enumerate(indices)
            for (c,q) in ((1,1),(5,2),(6,3))
                tangent=sum(result[q,j].partials[i]*direction[i] for i in 1:3)
                out[c,m]=tangent*(c==1 ? f[1,m] : 1.0)
            end
            for c in 2:4;out[c,m]=vd[c,base];end
        end
    end
    out
end

function population_jvp_geometry!(out,model::MeshPopulationModel,a,feature_dot,z_direction)
    population_jvp!(out,model,a,feature_dot;z_direction)
end
