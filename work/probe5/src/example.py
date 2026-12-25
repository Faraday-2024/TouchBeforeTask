"""Two histories differ only in observed outcome values. Run with python src/example.py."""
from controller import Recheck
for cost in [2.89819504321661,4.569792106374789]:
    agent=Recheck()
    print('Observed cost',round(cost,4))
    for t in range(5):
        action=agent.start(1,1)
        selected,check=agent.choose(2)
        assert action=='slide_L' and selected==0 and not check
        print(t+1,'health after feedback',round(agent.update(cost),5))
    print('Current business probe:',agent.start(0,1))
    side,check=agent.choose()
    print('Chosen pad:',side,'extra audit:',check,'net estimated savings:',round(agent.net,6))
