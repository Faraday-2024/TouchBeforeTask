from verified_stats import *
x,p=collect('strong',512)
w=['mixed','stable','lag','both','late']
a=contrast('strong',x,fields,w,p,[('choose',r) for r in p if r!='choose'],1869101,'loss task fee alarm solved anchor tail normal'.split())
summarize(x,w,p,fields,'loss task fee normal anchor alarm found solved changed'.split())
view(a,w,['loss'])
print('price cuts, block 10, no prior purchases')
for r in read('prices'):
    if r['block']=='10' and float(r['stuck']) in (0.,.25,.5,1.) and float(r['fee'])in (.015,.025,.04,.08):
        print(*r.values())
