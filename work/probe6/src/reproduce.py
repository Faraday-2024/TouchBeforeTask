"""Run all stages in isolation, with only the frozen bank as input."""
from pathlib import Path
import hashlib
import shutil
import sys
import tempfile
import subprocess
import numpy as np

ROOT=Path(__file__).resolve().parent.parent
FILES=["results/calibration.csv","results/diagnosis.csv","results/episodes.csv","results/locked.csv","results/schedules.npy","results/timeline.npy","results/trace.npy","results/summary.csv","results/states.csv","results/pairs.csv","results/replay.csv","results/challenge.csv","results/challenge_cal.csv","results/challenge_phase.csv","results/challenge_summary.csv","results/challenge_pairs.csv","results/phase_summary.csv","results/intervention.csv","results/intervention_summary.csv","results/intervention_pairs.csv","results/curves.csv","results/windows.csv","results/strict.csv","results/strict_curve.csv","results/gate.csv","results/gate_summary.csv","results/gate_pairs.csv","results/gate_cal.csv","results/policy_curve.csv","results/policy_events.csv"]
def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def main():
    print(sys.version,np.__version__,flush=True)
    assert digest(ROOT/'results/bank.csv')=='a0ecf4a7efa37eb4da656fe2b11e540c3f55ac3a0a531a2c35401ae0d8402401'
    with tempfile.TemporaryDirectory(prefix='rerun-',dir=ROOT) as temp:
        work=Path(temp)
        (work/'results').mkdir()
        shutil.copyfile(ROOT/'results/bank.csv',work/'results/bank.csv')
        for name in ['experiment','analyze','replay','extra','intervene','curves','strict','gate','verify_gate','check','example','suspicion']:
            subprocess.run([sys.executable,'-B','-u',str(ROOT/'src'/(name+'.py'))],cwd=work,check=True)
        assert {p.name for p in (work/'results').iterdir()}=={'bank.csv'}|{Path(f).name for f in FILES}
        diff=[f for f in FILES if digest(work/f)!=digest(ROOT/f)]
        print('Compared',len(FILES),'files. Non-identical outputs:',diff,flush=True)
        if diff: raise SystemExit(1)

if __name__=='__main__':
    main()
