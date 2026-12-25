"""Post-hoc paired differences for the stronger simple comparator."""
from evaluate import read_csv,arr,interval,np,csv,Path
boot=np.random.default_rng(725808).integers(0,128,size=(20000,128))
rows=[]
for name in ['rev_s','rev_p']:
    data=read_csv('scores_'+name)
    def score(p):
        return arr([v for v in data if v['method']=='sign' and v['plan']==p],'correct')
    for alt in ['coin','base']:
        rows.append(dict(case=name,other=alt,**interval(score('suspect')-score(alt),boot)))
Path('diagnostics').mkdir(exist_ok=True)
with open('diagnostics/sign_pairs.csv','w',encoding='utf8',newline='') as f:
    w=csv.DictWriter(f,fieldnames=rows[0].keys());w.writeheader();w.writerows(rows)
