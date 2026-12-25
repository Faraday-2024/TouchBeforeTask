from util import *
f='loss task oracle old fee mse sign ambiguous checks alarm pre first locate posterior extended margin prior_mse'.split()
v=pack(read('expand'),['world','policy'],f,256)
plans=sorted({p for _,p in v})
for (w,p),x in v.items():
    np.testing.assert_allclose(x[:,0],x[:,1]+x[:,4]+.01,rtol=0,atol=1e-12)
    if w=='meter':
        assert np.array_equal(x[:,[4,8,9,10,11,14,15]],v['xor3',p][:,[4,8,9,10,11,14,15]])
    if p=='even':assert np.all(x[:,8]==0)
    if p in ('fixed','odd'):assert np.all(x[:,8]==16)
assert np.array_equal(v['xor3','even'][:,[8,9,10,11,13,15]],v['twin','even'][:,[8,9,10,11,13,15]])
np.testing.assert_allclose(v['xor3','even'][:,6]+v['twin','even'][:,6],1.,atol=1.e-12)
addgroups(v,plans,{'alias':['xor3','twin'],'simple':['stable','pair'],'complex':['xor2','xor3']})
out=contrast('expand',v,f,['alias','simple','xor3','xor2','weak','meter','pair','stable'],plans,[('gate',p)for p in plans if p!='gate'],1745101,'loss sign mse alarm checks locate'.split())
summarize(v,['alias','xor3','xor2','simple','weak','meter'],['old','even','fixed','odd','uniform','open','gate','wait'],f,'loss mse sign checks pre alarm locate posterior'.split())
view(out,['alias'],['loss','locate'])
for w in ['stable','pair','xor2','xor3','twin','weak','meter']:
    x=v[w,'gate'];print(w,'alarms at 128 / 144',x[:,10].sum(),x[:,9].sum(),'old',x[:,3].mean(),'oracle',x[:,2].mean())

