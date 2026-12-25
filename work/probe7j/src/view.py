"""Build the two independent mixture projections from individual paired records."""
from evaluate import *
import json
def curve(x0,x1,seed,table0,table1):
    w=weights(len(x0),seed)
    a=w@x0
    b=w@x1
    grid=[]
    for t in range(101):
        p=t/100
        mean=(1-p)*x0.mean()+p*x1.mean()
        lo,hi=np.quantile((1-p)*a+p*b,[.025,.975])
        grid.append([round(v*1000,8) for v in [mean,lo,hi]])
    for r,v in [(table0,grid[0]),(table1,grid[-1])]:
        np.testing.assert_allclose([float(r[k])*1000 for k in ['diff','lo','hi']],v,rtol=0,atol=1.e-7)
    return grid
def get(data,**kw):return next(x for x in data if all(x[k]==v for k,v in kw.items()))
def main():
    b=rows('burst','diagnostics')
    loss={(r['case'],r['policy'],int(r['rep'])):float(r['loss']) for r in b}
    def mean(cases,arm):
        return np.array([[loss[c,arm,j] for j in range(48)] for c in cases]).mean(0)
    def delta(cases):return mean(cases,'memory')-mean(cases,'pair')
    def rec(label):
        return get(rows('burst_paired','diagnostics'),group=label,metric='loss',policy='pair',ref='memory')
    first=curve(delta(STATIC),delta(MAIN),1067101,rec('static'),rec('main'))
    order=rows('order','diagnostics')
    linked={(r['memory'],r['past'],r['future_kind'],int(r['rep'])):float(r['loss']) for r in order}
    def diff(match):
        return np.array([[linked['reset',p,q,j]-linked['keep',p,q,j] for j in range(256)]
             for p,q in ([('fast','fast'),('slow','slow')] if match else [('slow','fast'),('fast','slow')])]).mean(0)
    def find(label):
        return get(rows('order_paired','diagnostics'),group='all',future_kind='pooled',comparison=label,metric='loss')
    second=curve(diff(False),diff(True),1047307,find('keep_on_switch'),find('keep_on_match'))
    combined=rows('combine','diagnostics')
    ix={(r['case'],r['policy'],int(r['rep'])):r for r in combined}
    def gap(change,field):
        def val(t,a,j):return float(ix['pair_'+t,a,j][field])
        x=np.array([[val(t,'recent',j)-val(t,'memory',j) for j in range(96)]
             for t in (['fs','sf'] if change else ['ff','ss'])]).mean(0)
        return x if field=='right' else -x
    def contrast(label,f):
        return get(rows('combine_paired','diagnostics'),group=label,policy='pair_recent',ref='pair_memory',metric=f)
    extra=[curve(gap(False,k),gap(True,k),1099207,contrast('same',k),contrast('swap',k)) for k in ['right','loss']]
    template=Path('docs/view.html').read_text(encoding='utf8')
    assert template.count('__DATA__')==1
    page=template.replace('__DATA__',json.dumps([first,second]+extra)).encode('utf8')
    target=Path('../../outputs/07j-interactive.html')
    if '--verify' in sys.argv:assert target.read_bytes()==page
    else:
        with target.open('xb') as file:file.write(page)
    print('Matched data and source intervals',len(page),'bytes.')
if __name__=='__main__':main()
