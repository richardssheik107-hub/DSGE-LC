"""Compare two historical output directories with two clean replays. No network or Word."""
from pathlib import Path
import hashlib,csv,argparse,sys,subprocess,os
HERE=Path(__file__).resolve().parent
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def compare(base,cost,output):
    from verify_release import load,validate
    validate()
    reference=load('measurement')['local_output_sha256']
    rows=[]
    for label,new in [('计算结果',base),('经营成本核对',cost)]:
        root=Path(os.environ.get('LC_PHASE1_HOME',HERE.parents[1]/'local/lc_phase1'))/label
        if not new.is_dir() or (root.exists() and root.samefile(new)):raise ValueError('Use a separate replay directory')
        has_original=root.is_dir() and any(root.iterdir())
        files={p.name for p in root.iterdir() if p.is_file()} if has_original else set(reference[label])
        nums={p.name for p in new.iterdir() if p.is_file()}
        assert len(files)>=60
        for f in sorted(files|nums):
            a=(digest(root/f) if has_original else reference[label][f]) if f in files else ''
            b=digest(new/f) if f in nums else ''
            rows.append([label,f,a,b,'一致' if a==b else '差异'])
        print(label,len(files),len(nums),'mismatch',sum(str(r[-1])=='差异' and r[0]==label for r in rows))
    if output.exists():raise FileExistsError(output)
    with output.open('x',encoding='utf-8-sig',newline='') as w:
        writer=csv.writer(w,lineterminator='\n')
        writer.writerow(['目录','文件','工作副本SHA256','独立复算SHA256','结论'])
        writer.writerows(rows)
    diff=[r[:2] for r in rows if r[-1]!='一致']
    if diff:raise ValueError(diff)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--base',type=Path)
    p.add_argument('--cost',type=Path)
    p.add_argument('--csv',type=Path)
    p.add_argument('--replay',type=Path,help='Empty target. Recompute both sets and verify each output.')
    a=p.parse_args()
    if a.replay:
        d=a.replay.resolve()
        if d.exists() and any(d.iterdir()):raise ValueError('Choose an unused directory')
        a.base=d/'计算结果'
        a.cost=d/'经营成本核对'
        a.csv=d/'独立复算核验.csv'
        for task,params in [('run_all.py',['--out',a.base]),('run_cost_checks.py',['--base',a.base,'--out',a.cost])]:
            subprocess.run([sys.executable,'-B','-X','utf8',task,*map(str,params)],cwd=HERE,check=True)
        if not os.environ.get('LC_PHASE1_HOME'):print('Missing local reference folders fall back to the published SHA256 commitments.')
    if any(k is None for k in (a.base,a.cost,a.csv)):raise ValueError('Set --replay or provide --base, --cost, --csv')
    compare(a.base,a.cost,a.csv)
