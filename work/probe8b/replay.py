"""Replay all 11 result tables with frozen codes from the unpacked evidence archive."""
import os,sys,csv,subprocess,shutil,tempfile,math
from pathlib import Path
base=Path(__file__).resolve().parent
def compare(f):
    a=list(csv.reader((base/f).open()))
    b=list(csv.reader(Path(f).open()))
    assert len(a)==len(b)
    for i,(r,s)in enumerate(zip(a,b)):
        assert len(r)==len(s)
        for v,w in zip(r,s):
            if v!=w:assert math.isclose(float(v),float(w),abs_tol=1e-6,rel_tol=1e-6),(f,i,v,w)
    print('verified',f,len(a)-1,flush=True)
def run():
    a=base.parent/'08a_sensory'
    if not a.exists():a=base.parent/'probe8a'
    subprocess.run([sys.executable,'-B',str(base/'verify.py')],check=True)
    with tempfile.TemporaryDirectory()as tmp:
        work=Path(tmp)/'08b_pairs'
        old=Path(tmp)/'08a_sensory/data'
        old.mkdir(parents=True)
        shutil.copyfile(a/'data/experience.npz',old/'experience.npz')
        work.mkdir()
        for d in ['data','docs','src']:shutil.copytree(base/d,work/d)
        for d,files in [('results',['vectors.npz','vectors.sha256','probes.sha256','outcomes.sha256']),('narrow',['vectors.npz','probes.npy','keys.npz','work.npy'])]:
            (work/d).mkdir()
            for f in files:shutil.copyfile(base/d/f,work/d/f)
        os.chdir(work)
        try:
            import hashlib,numpy as np
            def execute(key):
                proc=subprocess.run([sys.executable,'-B','src/'+key+'.py'],capture_output=True)
                if proc.returncode:raise RuntimeError(proc.stderr.decode(errors='replace')[-2000:])
            for prog in ['choices','narrow_lookup']:execute(prog)
            for fn in ['results/choice.npz','results/near.npz','narrow/choice.npz']:
                with np.load(fn)as x,np.load(base/fn)as y:
                    assert set(x.files)==set(y.files)
                    for key in x.files:assert np.array_equal(x[key],y[key]),(fn,key)
                print('identical selections',fn,flush=True)
            with open('results/choices.sha256','x')as f:
                for p in ['results/choice.npz','results/near.npz']:print(hashlib.sha256(Path(p).read_bytes()).hexdigest()+'  '+p,file=f)
            for prog in ['score','narrow_score']:execute(prog)
            files=[p for d in ['results','narrow'] for p in Path(d).glob('*.csv')]
            assert len(files)==11
            for f in sorted(files):compare(f)
        finally:os.chdir(base)
    print('ALL TABLES OK')
if __name__=='__main__':run()
