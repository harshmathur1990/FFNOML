function _spline_second_tangent(x,Y,M,xd,Yd)
    n=length(x);C=size(Y,1);rhs=zeros(C,n)
    for i in 2:n-1,c in 1:C
        lo=x[i]-x[i-1];hi=x[i+1]-x[i];ld=xd[i]-xd[i-1];hd=xd[i+1]-xd[i]
        sl=(Y[c,i]-Y[c,i-1])/lo;sh=(Y[c,i+1]-Y[c,i])/hi
        rhs[c,i]=6*((Yd[c,i+1]-Yd[c,i]-sh*hd)/hi-(Yd[c,i]-Yd[c,i-1]-sl*ld)/lo)-
            ld*M[c,i-1]-2(ld+hd)*M[c,i]-hd*M[c,i+1]
    end
    _spline_solve!(zeros(C,n),x,rhs)
end

function _mesh_column_geometry_jvp!(out,model,a,x,y,f,fd,zd)
    zc=@view(a.z[:,x,y]);values=_mesh_column_variables(a,x,y);nz=length(zc);D=Differential{1}
    vd=Float64.(fd);vd[1,:]./=a.temperature[:,x,y]
    cubic=model.interpolation===:cubic
    if cubic
        M=_spline_second(zc,values);Md=_spline_second_tangent(zc,values,M,zd,vd)
        Zj=[D(zc[k],(zd[k],)) for k in 1:nz]
        Vj=[D(values[c,k],(vd[c,k],)) for c in 1:6,k in 1:nz]
        Mj=[D(M[c,k],(Md[c,k],)) for c in 1:6,k in 1:nz]
    end
    deep=Int[];top=Int[];k=1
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
        extension=corona ? ((out,eos,g,z,t,r,zs)->_mesh_corona!(out,eos,g,z,t,r,
            model.corona_temperature,model.corona_transition,zs)) : _mesh_deep!
        extra=corona ? () : (model.nabla,)
        result=_extension_differential(extension,model.eos,model.gravity,extra,zc[base],values[1,base],
            values[6,base]*_LN10,model.mesh[indices])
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
