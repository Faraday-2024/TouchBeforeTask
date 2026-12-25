"""Replay final comparisons with separately instantiated controllers, no time labels in online decisions."""
import numpy as np
from online import AgentBatch
from suspicion import SuspicionAgent
from active import PRICE,bank,save
from belief import Model6,MISS
from exact import Exact
from experiment import World,T
from extra import phases
from gate import TEST,REPS
from analyze import read,col,subset

def main():
    tr,_,te,scale=bank()
    m=Model6(tr,scale)
    w=World(te,m,scale,REPS,TEST)
    w.set_scene('mix')
    phase=phases(w)
    i,j=np.where((phase==3)&np.vstack([np.ones(REPS,bool),phase[:-1]!=3]))
    keep=i+149<T
    i,j=i[keep],j[keep]
    window=i[:,None]+np.arange(150)
    keep=(phase[window,j[:,None]]==3).all(1)
    start,rep=i[keep],j[keep]
    window=window[keep]
    idx=np.arange(REPS)
    source=subset(read('gate'),scene='mix')
    curve=[]
    events=[]
    for name in ['gate','info','passive','gated_fixed']:
        group=subset(source,method=name)
        if name=='gate':
            controller=SuspicionAgent(m,REPS)
        else:
            controller=AgentBatch(Exact(m),REPS,weight=0 if name=='passive' else 2.)
        period=int(group[0]['period'])
        offset=(np.random.default_rng(TEST+709).random(REPS)*period).astype(int)
        pred=np.empty((T,REPS),int)
        spent=np.zeros((T,REPS),bool)
        loss=np.zeros(REPS)
        for t in range(T):
            pred[t]=controller.b.argmax(1)
            action=controller.request(w.obs[t,:,:,0])
            measured=np.where(action==0,MISS,w.read[t,idx,(action>2).astype(int),(action-1)%2])
            pick=controller.select(measured)
            audit=controller.review()
            if name=='gated_fixed':
                slot=(t+offset)%period==0
                audit=np.where(slot&np.isin(pred[t],[1,2]),controller.best,-1)
            spent[t]=audit>=0
            readout=np.where(audit<0,MISS,w.read[t,idx,pick,audit])
            controller.observe(audit,readout,w.feedback[t,idx,pick])
            loss+=w.y[t,idx,pick]-w.y[t].min(1)+PRICE*((action!=0).astype(float)+spent[t])
        np.testing.assert_allclose(loss/T,col(group,'loss'),atol=1e-12,rtol=0)
        np.testing.assert_array_equal(spent.sum(0),col(group,'audits'))
        pre=(pred[start[:,None]-np.arange(1,11),rep[:,None]]==w.state[start-1,rep,None]).all(1)
        ok=pred[window,rep[:,None]]==0
        spans=np.lib.stride_tricks.sliding_window_view(ok,10,axis=1).all(-1)
        latency=np.where(pre&spans.any(1),spans.argmax(1)+10,151)
        hit=latency<=150
        np.testing.assert_array_equal(np.bincount(rep[hit],minlength=REPS),col(group,'success'))
        np.testing.assert_array_equal(np.bincount(rep[hit&ok[:,-20:].all(1)],minlength=REPS),col(group,'held'))
        for t in range(151):
            curve.append(dict(method=name,step=t,eligible=len(start),success=int((latency<=t).sum())))
        for r in range(len(rep)):
            events.append(dict(method=name,rep=rep[r],start=start[r],sensor=w.state[start[r]-1,rep[r]],
                        correct_before=int(pre[r]),delay_capped=latency[r],paid=int(spent[window[r],rep[r]].sum())))
        print(name,'replayed',T*REPS,'steps. Confirmed',int(hit.sum()),'of',len(hit))
    save('policy_curve.csv',curve)
    save('policy_events.csv',events)
    boot=np.random.default_rng(1237).integers(0,REPS,size=(20000,REPS))
    ref=subset(source,method='gate')
    for method in ['info','passive','gated_fixed']:
        diff=col(ref,'success')-col(subset(source,method=method),'success')
        ci=np.quantile(diff[boot].sum(1)/col(ref,'eligible')[boot].sum(1),[.025,.975])
        print('Reversal rate difference vs',method,ci)
if __name__=='__main__':
    main()
