"""Exploratory correction: nine distinct constant response tables plus original controls."""
from experiment7e import *
from scoring7e import levels,resamples,ci,groups,combine
from equivalence import policy
import io
PAIRS={'s%d_p%d'%(a,b):(a,b) for a in [0,60,100] for b in [0,40,100]}
POLICIES=['value','grid']+list(PAIRS)
class Fixed(Weighted):
    def __init__(self,tab,policies,n,cut):
        super().__init__(tab,policies,n,cut)
        self.static=np.isin(self.pols,list(PAIRS))
        self.uses|=self.static
        self.isvalue|=self.static
        self.constant=np.array([PAIRS.get(x,(100,100)) for x in self.pols],int)
    def request(self,mem):
        a=super().request(mem)
        q=np.flatnonzero(self.static&(self.mode>=0))
        k=self.mode[q]
        self.amount[q]=self.constant[q,k]
        a[q]=self.tab.acts[k,self.amount[q],mem[q,0],mem[q,1]]
        return a

def emit(name,rows):
    buf=io.StringIO(newline='')
    writer=csv.DictWriter(buf,fieldnames=rows[0].keys())
    writer.writeheader()
    writer.writerows(rows)
    path=Path('diagnostics')/(name+'.csv')
    data=buf.getvalue().encode('utf8')
    if '--verify' in sys.argv:
        assert path.read_bytes()==data
        print('Matching table:',path,flush=True)
    else:
        path.parent.mkdir(exist_ok=True)
        with path.open('xb') as f:f.write(data)

def main():
    lib,_,te,scale=load()
    tab=Tables(lib)
    w=World(te,lib.m,scale,64,789301)
    for k in range(2):
        all_tables={policy(tab,k,b,True) for b in range(101)}
        represented={policy(tab,k,pair[k],True) for pair in PAIRS.values()}
        assert all_tables==represented and len(represented)==3
    cases=levels(35,65,85)
    rows=[]
    for case in cases:
        event=environment(w,lib.m,case)
        tape,s=interact(tab,w.obs[...,0],w.read,w.feedback,POLICIES,Fixed)
        np.testing.assert_array_equal(tape[:,POLICIES.index('s100_p100')],tape[:,0])
        records,_=score(w,case,event,POLICIES,tape,s)
        rows+=records
        print(stamp(),case,'full-weight arm verified',flush=True)
    data=groups(rows,'policy')
    weights=resamples(64,789511)
    results=[]
    mixes={'primary':cases,'low':cases[:2],'middle':cases[2:4],'high':cases[4:]}
    for name,scenes in mixes.items():
        def get(pol,f):return combine(data,scenes,pol,f)
        for pol in POLICIES:
            delta=get(pol,'loss')-get('grid','loss')
            result=dict(case=name,policy=pol,**ci(delta,weights))
            for field in ['loss','lost','task','review','buy','changes','different','use']:
                result[field]=get(pol,field).mean()
            np.testing.assert_allclose(result['loss'],result['lost']+
                PRICE*(result['task']+result['review']+result['buy'])/T,rtol=0,atol=1e-12)
            results.append(result)
    emit('constant_series',rows)
    emit('constant_summary',results)
if __name__=='__main__':main()
