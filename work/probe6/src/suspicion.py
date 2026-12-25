"""Single-purpose policy for new streams. Inherits only observable inputs."""
import numpy as np
from online import AgentBatch
from exact import Exact

class SuspicionAgent(AgentBatch):
    def __init__(self,model,n=1):
        super().__init__(Exact(model),n=n,weight=2.)

    def review(self):
        proposal=super().review()
        label=self.b.argmax(1)
        return np.where((label==1)|(label==2),proposal,-1)

if __name__=='__main__':
    from active import bank
    from belief import Model6
    from example import step
    tr,_,_,scale=bank()
    agent=SuspicionAgent(Model6(tr,scale))
    def commit(pick):
        print('Committed to pad',pick)
    print(step(agent,1,1,lambda pad,channel:2,commit,lambda pick:2.898))
