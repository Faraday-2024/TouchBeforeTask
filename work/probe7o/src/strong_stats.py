from util import *
f='loss reads checks alarm peak clarity_sum finalSpeed last'.split()
v=pack(read('strong'),['world','policy'],f,512)
methods=sorted({p for w,p in v})
for (w,p),x in v.items():
    if p in ('shuffle','block'):
        np.testing.assert_allclose(x[:,[1,2,5]],v[w,'adapt'][:,[1,2,5]],rtol=0,atol=1.e-12)
    if p=='blind':assert np.all(x[:,1]==0)
    if p=='always':assert np.all(x[:,2]==1)
    if w=='fake':assert np.array_equal(x[:,[1,2,4,5,6,7]],v['medium',p][:,[1,2,4,5,6,7]])
addgroups(v,methods,{'main':['stable','slow','medium','fast']})
out=contrast('strong',v,f,['main','stable','slow','medium','fast','accelerate','settle','blip','fake'],methods,[('adapt',p)for p in methods if p!='adapt'],1785101,['loss','reads','checks','alarm'])
summarize(v,['main'],methods,f,'loss reads checks alarm finalSpeed last'.split())
summarize(v,['stable','slow','medium','fast','accelerate','settle','fake'],['adapt','threshold','optional','blind'],f,'loss reads checks alarm'.split())
view(out,['main'],['loss','checks'])
grid=np.array([[float(r[k])for k in ('original','fine','buy0','buy1')]for r in read('strong_grid')])
print('sensitivity',grid.mean(0),'loss changed',np.sum(grid[:,0]!=grid[:,1]),'mean absolute change',np.abs(grid[:,0]-grid[:,1]).mean())

