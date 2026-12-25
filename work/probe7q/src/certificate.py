"""Rational upper bound on the value of the last possible future inspection.
Uses conditional survival and direct cost, no executive or Bellman code.
"""
from fractions import Fraction as F
import csv
def schedule(theta):
    law=[F(0)]+[F(3,8)*F(5,6)**(t-2)/6+F(3,8)*theta/8*(21<=t<=28) for t in range(2,33)]
    return law+[1-sum(law)]
def profile(law,t):
    u=sum(law[t+1:])
    stay=[sum(law[j+1:])/u for j in range(t,32)]
    knots=[F(0),F(1)]
    # Without future observations the gain for posterior p after i more rounds is max(0,1-2*(1-p)*survival).
    # Relative value is convex between consecutive uninspected kinks, so a maximum is at a kink.
    for s in stay:
        if s>=F(1,2):knots.append(1-1/(2*s))
    def save(p):
        x=p*4+(1-p)
        z=p+4*(1-p)
        return sum((max(0,x-2*(1-p)*q)+max(0,z-8*(1-p)*q))/5-max(0,1-2*(1-p)*q) for q in stay)
    value,p=max((save(p),p) for p in knots)
    return value,p
def main():
    rows=[]
    for label,w in [('D',0),('equal',F(1,2)),('B',1)]:
        law=schedule(w);bound=0
        for t in range(31,-1,-1):
            a,p=profile(law,t)
            bound=max(bound,a)
            rows.append(dict(prior=label,t=t+1,maximum=float(a),p=float(p),exact=str(a),fromNow=float(bound),forbidden=int(bound<F(3,2))))
        g=[r for r in rows if r['prior']==label and r['forbidden']]
        print(label,'no check ever (all beliefs) starting',min(r['t']for r in g),'peak from period 25',next(r['fromNow'] for r in rows if r['prior']==label and r['t']==25),flush=True)
    with open('results/certificate.csv','x',encoding='utf8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
if __name__=='__main__':main()
