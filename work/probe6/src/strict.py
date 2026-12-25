"""Did an agent previously believe the channel was bad? Check before claiming reversal."""
import numpy as np
from active import bank,save
from experiment import World,T
from intervene import SEED,REPS
from belief import MISS,Model6
from online import AgentBatch
from exact import Exact
from analyze import read,subset,col

def main():
    tr,_,te,scale=bank()
    m=Model6(tr,scale)
    w=World(te,m,scale,REPS,SEED)
    w.set_scene('mix')
    windows=read('windows')
    x=Exact(m)
    idx=np.arange(REPS)
    trials=[]
    curve=[]
    for method in ['four','passive','same_random']:
        agent=AgentBatch(x,REPS,0. if method=='passive' else 2.)
        label=np.zeros((T,REPS),int)
        tape=np.zeros((T,REPS),bool)
        for t in range(T):
            label[t]=x.index[agent.b.argmax(1)]
            act=agent.request(w.obs[t,:,:,0])
            p=agent.select(np.where(act>0,w.read[t,idx,(act>2).astype(int),(act-1)%2],MISS))
            audit=agent.review()
            if method=='same_random':
                audit=np.where(times[t],np.where(agent.c<4,w.which[t],agent.best),-1)
            tape[t]=audit>=0
            agent.observe(audit,np.where(audit>=0,w.read[t,idx,p,audit],MISS),w.feedback[t,idx,p])
        if method=='four': times=tape
        for row in subset(windows,method=method):
            j=int(row['rep'])
            start=int(row['start'])
            sensor=int(row['sensor'])
            pre=np.all(label[start-10:start,j]==sensor)
            recovered=int(row['delay_capped'])<=150
            success=pre and recovered
            held=success and np.all(label[start+130:start+150,j]==0)
            trials.append(dict(**row,correct_before=int(pre),reversal=int(success),still_correct=int(held)))
        rs=subset(trials,method=method)
        for t in range(0,151):
            hit=col(rs,'correct_before')*(col(rs,'delay_capped')<=t)
            curve.append(dict(method=method,t=t,success=int(hit.sum()),total=len(rs)))
        print(method,len(rs),[int(col(rs,k).sum()) for k in ['correct_before','reversal','still_correct']])
    save('strict.csv',trials)
    save('strict_curve.csv',curve)
if __name__=='__main__':
    main()
