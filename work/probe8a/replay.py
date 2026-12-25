"""Run from the unpacked project root. No writes into stored results."""
import os,sys,tempfile,shutil,csv,subprocess,math,hashlib
from pathlib import Path
base=Path(__file__).resolve().parent
def check(csvfile):
    with open(base/csvfile)as x,open(csvfile)as y:
        rows=list(csv.reader(x));replay=list(csv.reader(y))
        assert len(rows)==len(replay),csvfile
        for a,b in zip(rows,replay):
            assert len(a)==len(b)
            for p,q in zip(a,b):
                if p!=q:
                    assert math.isclose(float(p),float(q),abs_tol=1.e-7,rel_tol=1.e-7),(csvfile,p,q)
    print(csvfile,len(rows)-1,flush=True)
def run():
    manifest=base/'SHA256SUMS'
    if manifest.exists():
        for entry in manifest.read_text(encoding='utf8').splitlines():
            digest,name=entry.split('  ',1)
            assert hashlib.sha256((base/name).read_bytes()).hexdigest()==digest,name
        print('archive hashes OK')
    with tempfile.TemporaryDirectory()as folder:
        os.chdir(folder)
        try:
            for name in ('src','logs','checkpoints'):shutil.copytree(base/name,name)
            for name in ('results','data'):Path(name).mkdir()
            files=['data/'+n for n in ['experience.npz','held.npz','new_x.npy','new_held.npz']]
            files+=['results/'+n for n in ['frozen.sha256','extra.sha256','repeat.sha256','codes.npz','ablations.npz','fresh.npz','repeated.npz']]
            jobs=['evaluate','fresh_eval','support','lookup','lookup_score','explore']
            if '--real' in sys.argv:
                if (base/'data/robot_original.zip').exists():files.append('data/robot_original.zip')
                jobs.append('records')
            for f in files:shutil.copyfile(base/f,f)
            for name in jobs:
                p=subprocess.run([sys.executable,'-B','src/'+name+'.py'],capture_output=True)
                if p.returncode:raise RuntimeError(p.stderr.decode(errors='replace')[-1800:])
            for f in sorted(Path('results').glob('*.csv')):check(f)
            print('REPLAY OK',len(jobs))
        finally:os.chdir(base)
if __name__=='__main__':run()
