from util import *
f='loss fee check late early speed finalSpeed nll error alarm high clarity truth first after'.split()
v=pack(read('live'),['world','policy'],f,512)
plans=sorted({p for w,p in v})
for (w,p),x in v.items():
    np.testing.assert_allclose(x[:,0],(x[:,-1]+x[:,-2])/2,atol=1e-12)
    np.testing.assert_allclose(x[:,1],x[:,2]*.01,atol=1e-12)
    if p=='swap':assert np.array_equal(x[:,2].reshape(-1,2)[:,::-1],v[w,'adapt'][:,2].reshape(-1,2))
    if w=='fake':assert np.array_equal(x[:,[1,2,3,4,5,6,7,11]],v['medium',p][:,[1,2,3,4,5,6,7,11]])
addgroups(v,plans,{'main':['stable','slow','medium','fast']})
v={k:x.reshape(256,2,len(f)).mean(1)for k,x in v.items()}
out=contrast('live',v,f,['main','stable','slow','medium','fast','accelerate','settle','blip','fake'],plans,[('adapt',p)for p in plans if p!='adapt'],1770101,['loss','check','late','speed','nll','error','alarm','after'])
summarize(v,['main'],plans,f,'loss check late speed nll error clarity'.split())
summarize(v,['stable','slow','medium','fast','accelerate','settle','blip','fake'],['adapt','single','schedule'],f,'loss check early late speed error alarm after'.split())
view(out,['main'],['loss'])
for w in ['stable','slow','medium','fast','accelerate','settle','blip','fake']:
    b=min(plans,key=lambda p:v[w,p][:,0].mean())
    print(w,b,round(v[w,b][:,0].mean(),6))

