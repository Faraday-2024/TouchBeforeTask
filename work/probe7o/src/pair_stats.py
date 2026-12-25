from util import *
f="loss profit task fee old oracle emp brier rate_mse prob_mse sign alarm locate exact hit peak nll clarity exposure posterior".split()
data=read('pairs')
for r in data:r['policy']+=r['steps']
v=pack(data,['world','policy'],f,256)
plans=sorted({p for _,p in v})
for (w,p),x in v.items():
    assert np.allclose(x[:,0]+x[:,1],x[:,4],rtol=0,atol=1e-12)
    assert np.allclose(x[:,0],x[:,2]+x[:,3]+.04,rtol=0,atol=1e-12)
    if w=='fake':assert np.array_equal(x[:,[11,14,15,16,17,18,19]],v['pair',p][:,[11,14,15,16,17,18,19]])
    if w=='pair':assert np.all(x[:,12]<=x[:,11])
addgroups(v,plans,{'main':['stable','single','pair'],'changed':['single','pair']})
pairs=[('disagree'+str(n),p+str(n))for n in (32,64,128)for p in ('clear','random','chase','unclear')]
out=contrast('pairs',v,f,['main','changed','pair','single','stable','weak','xor','triple','fake'],plans,pairs,1734101,'loss profit prob_mse alarm locate sign'.split())
summarize(v,['main','pair','stable','changed'],['disagree32','disagree64','disagree128','clear128','random128','chase128','unclear128'],f,'loss profit task prob_mse alarm locate clarity'.split())
summarize(v,['single','weak','triple','xor','fake'],['disagree128','clear128'],f,'loss profit prob_mse sign alarm locate'.split())
view([r for r in out if r['method']=='disagree128'and r['other']in ['clear128','random128']],['main','pair','changed'],['loss','prob_mse','locate'])
print('no-information deployment loss',.08)
for w in ['main','stable','single','pair','fake']:
    x=v[w,'disagree128'];print(w,'mean empirical error',np.mean(x[:,6]-x[:,2]),'no second test',np.mean(x[:,4]))

