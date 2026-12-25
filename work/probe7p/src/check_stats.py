from analysis import *
x,p=build(read('check'),512)
for (w,r),u in x.items():
    if r in ('full','local','lateOnly'):
        for key in ['early','late','fee']:
            j=fields.index(key)
            np.testing.assert_allclose(x[w,'planner'][:,j],u[:,j],atol=1e-12,rtol=0)
a=contrast('check',x,fields,['main','never','recover','brief','renew'],p,[('planner',v)for v in p if v!='planner'],1824101,'loss early late task expect alarm'.split())
summarize(x,['main'],p,fields,'loss early late task expect alarm'.split())
view(a,['main','recover'],['loss'])
for r in read('menu'):
    if r['h']=='96' or r['price']=='0.01':print(*r.values())
    if r['h']=='1' or float(r['price'])>=.04 or float(r['alpha'])==0:assert int(r['first'])==-1
