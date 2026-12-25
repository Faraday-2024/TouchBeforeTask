"""One online step, with the two objects' 2-bit codes and visible feedback only."""
import numpy as np
from active import bank
from belief import Model6,MISS
from exact import Exact
from online import AgentBatch,Rare

def step(agent,left,right,probe,commit,read_result):
    a=int(agent.request(np.array([[left,right]]))[0])
    first=MISS if a==0 else probe(int(a>2),(a-1)%2)
    pick=int(agent.select(np.array([first]))[0])
    commit(pick)
    extra=int(agent.review()[0])
    read=MISS if extra<0 else probe(pick,extra)
    feedback=read_result(pick)
    agent.observe(np.array([extra]),np.array([read]),np.array([feedback]))
    return a,pick,extra,agent.b[0].copy()

if __name__=='__main__':
    tr,_,_,scale=bank()
    m=Model6(tr,scale)
    model=Exact(m) # use Rare(m) to allow low-prior composite faults
    agent=AgentBatch(model)
    # Constructed observations for interface illustration only.
    print(step(agent,1,1,lambda pad,channel:2,lambda pick:None,lambda pick:2.898))
