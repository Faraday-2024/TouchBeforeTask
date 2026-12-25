"""Reconstruct experimental spending and compare paired stop rules."""
from decision13 import *
def stats(verify):
    groups={}
    n=512
    with open('results/decisions.csv') as f:
        for z in csv.DictReader(f):
            key=z['case'],z['policy'],int(z['h']),z['stop']
            if key not in groups:
                fields=list(z)[5:];groups[key]=np.full((n,len(fields)),np.nan)
            j=int(z['rep'])
            arr=groups[key]
            assert np.isnan(arr[j,0])
            arr[j]=[float(z[k]) for k in fields]
    w=weights(n,1499101)
    keyset=set()
    for (case,p,h,s),a in groups.items():
        keyset.add((p,h,s))
        assert np.isfinite(a).all()
        np.testing.assert_allclose(a[:,0],a[:,1]+a[:,-1]*.04/h,rtol=0,atol=1e-12)
        np.testing.assert_array_equal(a[:,5:9]@np.arange(1,5),a[:,-1])
        if s.isnumeric():assert (a[:,-1]==int(s)).all()
        if h==256 and s.isnumeric():np.testing.assert_array_equal(a[:,1:],groups[case,p,1024,s][:,1:])
    log('Verified',len(groups)*n,'uniformly metered decision records')
    summary=[];pair=[]
    for g,cases in PANEL.items():
        val={}
        for p,h,s in sorted(keyset):
            v=np.mean([groups[c,p,h,s] for c in cases],axis=0)
            val[p,h,s]=v
            rec=dict(zip(fields,v.mean(0)))
            if g=='null':rec['exact']=''
            summary.append(dict(group=g,policy=p,h=h,stop=s,**rec))
        for h in FUTURE:
            for stage in ['192','value','bound']:
                us=val['dec48',h,stage]
                for p,hh,s in sorted(keyset):
                    if hh!=h or (p=='dec48' and s==stage):continue
                    if s not in ['0','192','bound','value'] and g!='main':continue
                    if s=='0' and p!='dec48':continue
                    if g not in ['main','hold','cancel'] and (h!=1024 or stage!='192' or s not in ['192','0']):continue
                    pair.append(dict(group=g,policy='dec48',h=h,stop=stage,ref=p,vs=s,metric='loss',**info(val[p,h,s][:,0]-us[:,0],w)))
    table('decision_summary',summary,verify);table('decision_paired',pair,verify)
if __name__=='__main__':once('decision_stats',stats)

