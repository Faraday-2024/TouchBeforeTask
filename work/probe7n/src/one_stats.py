from common import *
W=weights(256,1636101)
fields='loss checks fee wrong miss alarm curve_mse brier when release distinct alarm_after blind'.split()
keys=['phase','world','policy']
v=pack(read('one'),keys,fields,256)
methods=sorted({k[2]for k in v})
for ph in ['0','1','-1']:
    c=.16 if ph=='1' else .08
    for name in methods:
        if ph!='-1':v[ph,'main',name]=np.mean([v[ph,x,name]for x in ['early','late','center','split']],0)
        v[ph,'old',name]=np.mean([v[ph,x,name]for x in ['old2','old6','old9']],0)
        for (p,w,m),x in list(v.items()):
            if ph!=p or m!=name:continue
            np.testing.assert_allclose(x[:,0],x[:,2]+(.32-c)*x[:,3]+c*x[:,4],atol=1e-12,rtol=0)
            np.testing.assert_allclose(x[:,2],x[:,1]*1.28/384,atol=1e-12,rtol=0)
            if w=='early':
                idx=[1,2,8,9,10,12]
                assert np.array_equal(x[:,idx],v[p,'spoof',m][:,idx])
for k in list(v):
    p,w,m=k
    if p=='0':
        v['both',w,m]=.75*v['0',w,m]+.25*v['1',w,m]
        if w.startswith('old'):
            v['full',w,m]=.8*v['both',w,m]+.2*v['-1',w,m]
s=table(v,fields,keys);write('one_mean',s)
out=[]
for p,w,m in v:
    if m not in ('future','option8','variance') or p=='-1':continue
    for b in methods:
        if b==m:continue
        for metric in ['loss','curve_mse','checks','wrong','miss']:
            j=fields.index(metric)
            a=v[p,w,m][:,j];q=v[p,w,b][:,j]
            out.append(dict(phase=p,world=w,method=m,other=b,metric=metric,value=a.mean(),base=q.mean(),**stats(q-a,W)))
write('one_paired',out)
for w in ('main','old','constant','return','spoof'):
    print(w,'TRAIN / TEST / BOTH / MSE / CHECKS / COVERAGE / FALSE')
    for m in methods:
        if w not in ('main','old')and m not in ('now','future','option','option8'):continue
        z=v['0',w,m].mean(0)
        print(m,*['%.6f'%y for y in [z[0],v['1',w,m][:,0].mean(),v['both',w,m][:,0].mean(),v['1',w,m][:,6].mean(),z[1],z[10],z[5]]])
for x in out:
    if x['world']=='main' and ((x['method']=='future'and x['other'] in ('cycle','random','now','fixed','variance')) or (x['method']=='option8' and x['other'] in ('option','future','cycle')))and x['metric']=='loss':print(x['phase'],x['method'],x['other'],*[round(x[k],6)for k in ['gain','low','high']])
