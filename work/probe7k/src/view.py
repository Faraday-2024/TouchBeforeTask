"""Local chart, generated only from the two paired summary tables."""
from pathlib import Path
import sys,csv,json
def table(name):
    with Path('diagnostics',name+'.csv').open(encoding='utf8') as f:
        return {(r['policy'],r['group']):r for r in csv.DictReader(f)}
def main():
    values=table('prefix_summary')
    blind=table('blind')
    axes=['32','128','512','end']
    policies=['cheap','single','score','organic','gate']
    report=[]
    for lead in axes:
        parts=[]
        for name in policies:
            b=blind[name,lead]
            s=values[name,lead]
            counts=[int(b[k]) for k in ['unchanged','blind','separated']]
            assert sum(counts)==256
            assert abs(sum(counts[:2])/256-float(s['identical']))<1.e-10
            summary={k:float(s[k]) for k in ['upper','context_accuracy','context_brier','trust_accuracy','reviews','fee','loss']}
            summary['counts']=counts
            summary['cause']=[round(256*float(s[k])) for k in ['task','first','second','cheap']]
            assert sum(summary['cause'])==counts[2]
            parts.append(summary)
        report.append(parts)
    template=Path('docs/view.html').read_text(encoding='utf8')
    assert template.count('__DATA__')==1
    page=template.replace('__DATA__',json.dumps(report)).encode('utf8')
    target=Path('../../outputs/07k-interactive.html')
    if '--verify' in sys.argv:assert target.read_bytes()==page
    else:
        with target.open('xb') as f:f.write(page)
    print('All 20 summary cells and rendered data verified',len(page))
if __name__=='__main__':main()
