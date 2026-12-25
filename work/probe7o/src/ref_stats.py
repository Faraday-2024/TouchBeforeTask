from util import *
f='loss action ordinary fee postCost old oracle checks accept wrong miss share setting rate change model eligible'.split()
data=read('reference')
for r in data:r['policy']+=r['horizon']
v=pack(data,['world','policy'],f,256)
plans=sorted({p for _,p in v})
for (w,p),x in v.items():
    np.testing.assert_allclose(x[:,0],x[:,1]+x[:,2]+x[:,3]+.01,rtol=0,atol=1e-12)
    if w.startswith('meter'):
        for j in (2,5+6,12,13,15,16):
            assert np.array_equal(x[:,j],v['real'+w[5:],p][:,j])
    if w=='shared':
        for j in (7,8,11,12,13,15,16):
            assert np.array_equal(x[:,j],v['real3',p][:,j])
real=['realPair','real2','real3'];fake=['meterPair','meter2','meter3']
addgroups(v,plans,{'real':real,'fake':fake,'main':real+fake})
pairs=[(x+h,y+h)for x in ('plan','guard')for y in ('plan','ratio','fixed','keep','adopt','now')if x!=y for h in ['128','4096']]
out=contrast('ref',v,f,['main','real','fake','stable','weak','shared','real3','meter3'],plans,pairs,1759101,['loss','checks','wrong','miss','accept'])
for h in ['128','4096']:
    summarize(v,['main','real','fake'],[p+h for p in ['plan','guard','ratio','fixed','adopt','keep']],f,'loss postCost old checks accept wrong miss'.split())
summarize(v,['shared','weak','stable','real3','meter3'],[p+'4096'for p in ['plan','guard','ratio']],f,'loss old checks accept wrong miss'.split())
view(out,['main'],['loss'])
check=read('ref_grid')
print('grid comparisons',len(check),'changes',*[sum(int(r[j])for r in check)for j in ('changed','changedSafe')])

