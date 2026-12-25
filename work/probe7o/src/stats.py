from util import *
fields='loss train deploy checks fee wrong miss alarm mse held chosen w8 wfinal wpeak open8 seen8 lateMSE when chosenMSE trigger'.split()
v=pack(read('main'),['world','policy'],fields,192)
opt=float(min((r for r in read('validation')if r['family']=='discount'),key=lambda r:float(r['loss']))['setting'])
if opt in [.8,.92,1.]:
    for (w,p),a in list(v.items()):
        if p=={.8:'short',.92:'default',1.:'long'}[opt]:v[w,'fixed']=a
plans=sorted({p for w,p in v})
for (w,p),arr in v.items():
    at=lambda k:arr[:,fields.index(k)]
    np.testing.assert_allclose(at('loss'),(48*at('train')+8*at('deploy'))/56,rtol=0,atol=1.e-12)
    np.testing.assert_allclose(at('train'),at('wrong')*.24+at('miss')*.08+at('checks')*.04/(12*48),rtol=0,atol=1.e-12)
    if p in ('random','cycle','always','randomFixed','randomBlend'):assert np.all(at('checks')==48)
    if w=='fake':
        for c in ('checks','chosen','w8','wfinal','wpeak','open8','seen8','when','trigger'):
            assert np.array_equal(at(c),v['sooner',p][:,fields.index(c)])
        assert np.array_equal(at('open8'),v['sooner',p][:,fields.index('open8')])
for i,r in enumerate(read('trace')):
    prior=float(r['prior']);a,b,m=(float(r[h])for h in ('pLong','pShort','pMix'))
    assert abs(prior*b+(1-prior)*a-m)<1e-12
    q=prior*b/m
    assert abs(q-float(r['after']))<1e-12
    if i:assert abs(prev*30/32+1/32-prior)<1e-12
    prev=q
addgroups(v,plans,{'stable':['early','late'],'shift':['later','sooner'],'brief':['briefLate','briefSoon'],'main':['stable','shift']})
pairs=[('adapt',b)for b in ['fixed','default','long','short','blend','always']]+[('always','random'),('always','cycle'),('random','randomFixed'),('random','randomBlend')]
out=contrast('main',v,fields,['main','stable','shift','brief','constant','novel','fake','sooner','later'],plans,pairs,1720101,['loss','held','mse','deploy','checks','chosen','lateMSE','alarm'])
summarize(v,['main'],plans,fields,'loss checks held mse chosen w8 deploy'.split())
summarize(v,['stable','shift','brief','constant','novel','fake'],['adapt','fixed','blend'],fields,'loss checks held mse w8 trigger alarm'.split())
view(out,['main'],['loss','held'])
