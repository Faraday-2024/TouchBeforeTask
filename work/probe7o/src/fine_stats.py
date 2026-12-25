from util import *
f='loss task check error speed'.split()
v=pack(read('fine'),['world','policy'],f,768)
plans=['coarse','fine','strata','threshold']
addgroups(v,plans,{'main':['stable','slow','medium','fast']})
for (w,p),x in v.items():np.testing.assert_allclose(x[:,0],x[:,1]+.01+.01*x[:,2],rtol=0,atol=1.e-12)
out=contrast('fine',v,f,['main','stable','slow','medium','fast'],plans,[('fine',p)for p in plans if p!='fine'],1794101,f)
summarize(v,['main','stable','slow','medium','fast'],plans,f,f)
view(out,['main'],['loss','task','check'])
u=v['main','fine'].mean(0)
for p in ['threshold','strata']:
    a=v['main',p].mean(0)
    print(p,'fee break-even with frozen policies',128*(u[1]-a[1])/(a[2]-u[2]))

