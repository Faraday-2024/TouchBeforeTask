from pathlib import Path
import tempfile,sys,subprocess,os,shutil
here=Path(__file__).resolve().parent
src=here.parent/'src'
sys.path.insert(0,str(src))
from common import *
with tempfile.TemporaryDirectory(prefix='extra-',dir=here)as tmp:
    os.chdir(tmp);Path('results').mkdir()
    prefix,body=(src/'reopen.cpp').read_text(encoding='utf8').split('int main(){')
    Path('joined.cpp').write_text(prefix+(here/'compare.cpp').read_text(encoding='utf8'),encoding='utf8')
    subprocess.run(['g++','-std=c++17','-Wall','-Wextra','-O3','-I',str(src),'joined.cpp','-o','test.exe'],check=True)
    subprocess.run([str(Path(tmp,'test.exe'))],check=True)
    fields='checks stopped reopen access wrong miss alarm train deploy total'.split()
    keys=['world','policy']
    W=weights(384,1686101)
    v=pack(read('control'),keys,fields,384)
    methods=sorted({k[1]for k in v})
    for p in methods:
        for w,i,j in [('stable','early','late'),('shift','later','sooner'),('brief','briefLate','briefSoon'),('main','stable','shift')]:
            v[w,p]=.5*(v[i,p]+v[j,p])
    out=[]
    for (w,p),x in v.items():
        if p=='decay':continue
        base=v[w,'decay']
        if p=='all_decay':
            assert np.all(x[:,0]==48)
            assert np.array_equal(x[base[:,0]==48],base[base[:,0]==48])
        for j in (0,7,8,9):
            out.append(dict(world=w,other=p,metric=fields[j],value=base[:,j].mean(),base=x[:,j].mean(),**stats(x[:,j]-base[:,j],W)))
    write('control_mean',table(v,fields,keys));write('control_paired',out)
    for r in out:
        if r['world'] in ('main','stable','shift','constant','brief') and r['metric']=='total':print(r['world'],r['other'],*[round(r[k],7)for k in ('value','base','gain','low','high')])
    for f in Path('results').glob('*.csv'):
        target=here/f.name
        if target.exists():assert target.read_bytes()==f.read_bytes(),target
        else:shutil.copyfile(f,target)
        print('OK',f.name,hashlib.sha256(f.read_bytes()).hexdigest())
    os.chdir(here)
