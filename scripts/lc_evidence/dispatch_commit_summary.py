"""#790. Signed equal-window comparisons. Physical and nonlinear conditions stay separate."""
import argparse
from pathlib import Path

import numpy as np

from . import dispatch_commit_screen as run
from .record import ROOT, read, digest, fingerprints, require


PUBLIC = ROOT/'docs/validation'/run.REG.name
FILES = [*run.FILES,Path(__file__).resolve()]
DAYS = run.DAYS
CHECKS = ('violation','phase_violation','stationarity','weight_error','gap')
NAMES = run.NAMES


def counts(x):
    require(x.ndim==3 and x.shape[1:]==(8,8) and x.dtype==bool,'Parent and both realized draws')
    return [int(x.any(axis=(1,2)).sum()),int(x.any(axis=2).sum()),int(x.sum())]


def load(lab,edition):
    path = lab/'commit790'
    code = run.signature()
    controls = read(lab/'carry761'/f'details{edition}.json')
    require(run.canonical(controls)==read(run.cap.PUBLIC)['private_sha'],'Old physical masks')
    evidence = {}
    n = np.zeros(4,dtype=int)
    violations = {k:0. for k in CHECKS}
    lower = np.inf
    entries = {}
    modes = ('unrestricted','physical_logs')
    for d in DAYS:
        layer = 64 if d=='2026-03' else 8
        flags = np.zeros((2,4,layer,8,8),dtype=bool)
        accepted = np.zeros_like(flags)
        original = np.array([v['code'] for v in controls[d]]).reshape(layer,8,8)
        seen = set()
        for lane in range(8):
            p = path/d/f'{edition}{lane}.json'
            v = read(p)
            require(v['id']==790 and v['date']==d and v['lane']==lane and v['edition']==edition
                    and v['source']==code and digest(p.with_suffix('.npz'))==v['proof'],
                    'Same solver, paired inputs and witnesses')
            evidence[d+'-'+str(lane)] = digest(p)
            for item in v['data']:
                i,s,t = item['address']
                require(i in range(lane,layer,8) and (i,s,t) not in seen and 0<=item['near']<=8
                        and 0<=s<8 and 0<=t<8,'Original address order')
                seen.add((i,s,t))
                flags[:,:,i,s,t] = run.pattern(item)
                for b,r in enumerate(item['rows']):
                    if not r['base']:
                        require(b and len(r)==1,'Known physical exclusion')
                        continue
                    for j,key in enumerate(run.CASES,1):
                        row = r[key]
                        if 'subset' in row:
                            require(not row['ok'] and (
                                (row['subset']=='without_log' and b and not item['rows'][0][key]['ok'])
                                or (row['subset']=='individual' and j==3 and
                                    not (r['owner']['ok'] and r['buyer']['ok']))),
                                'Every skipped LP has a containing rejection')
                            continue
                        stats = row['quality']
                        for k in CHECKS:
                            violations[k] = max(violations[k],stats[k])
                        n[0] += 1
                        if row['ok']:
                            a = row['actual']
                            n[1] += 1
                            n[2] += bool(a['boundary'])
                            require(stats['original_violation']<=run.solver.TOL,'Original primal rows')
                            passed = (a['owner_ok'] and a['buyer_ok'] and a['flow_ok']
                                      and not a['boundary'])
                            n[3] += bool(passed)
                            accepted[b,j,i,s,t] = passed
                        else:
                            lower = min(lower,stats['lower_bound'])
        require(len(seen)==64*layer and flags[0,0].all() and np.array_equal(flags[1,0],original>0)
                and np.all(flags[1]<=flags[0]) and np.all(flags[:,3]<=flags[:,1:3].all(axis=1)),
                'Unchanged #759, #761 masks and all nested tests')
        report = {m:dict(zip(NAMES,[counts(mask) for mask in flags[b]],strict=True))
                  for b,m in enumerate(modes)}
        report.update(n=layer*64,owner_only=int((flags[0,1]&~flags[0,2]).sum()),
                      buyer_only=int((flags[0,2]&~flags[0,1]).sum()),
                      conflict=int((flags[0,1]&flags[0,2]&~flags[0,3]).sum()),
                      old_and_new=int(((original==3)&flags[1,3]).sum()),
                      old_only=int(((original==3)&~flags[1,3]).sum()),
                      new_only=int(((original<3)&flags[1,3]).sum()))
        entries[d] = dict(report=report,flags=flags,nonlinear=accepted)
    audit = dict(solved=int(n[0]),feasible=int(n[1]),boundary=int(n[2]),nonlinear=int(n[3]),
                 min_rejection=float(lower),worst=violations)
    return entries,audit,evidence


def panel(rows,days):
    def one(mode,key):
        q = [rows[d][mode][key] for d in days]
        return dict(count=np.sum(q,axis=0).tolist(),
                    weight=float(np.mean([a[-1]/rows[d]['n'] for d,a in zip(days,q,strict=True)])),
                    windows=sum(a[-1]>0 for a in q))
    data = {k:{n:one(k,n) for n in NAMES} for k in ('unrestricted','physical_logs')}
    return dict(total=len(days),**data,**{n:sum(rows[d][n] for d in days) for n in
            ('n','owner_only','buyer_only','conflict','old_and_new','old_only','new_only')})


def verified(body):
    require(body['id']==790 and body['source']==run.canonical(fingerprints(FILES))
            and len(bytes.fromhex(body['archive']))==32 and tuple(body['windows'])==DAYS,
            'Same sources, controls and private manifests')
    for ed in ('A','B'):
        s = body['checks'][ed]
        require(max(s['worst'].values())<=run.solver.TOL<s['min_rejection'] and
                0<=s['boundary']+s['nonlinear']<=s['feasible']<=s['solved'],
                'Filed numerical decisions, without selecting favorable witnesses')
    full = body['all']
    r = body['windows']
    base = read(run.cap.PUBLIC)
    rising = base['accumulation']
    require(len(rising)==9 and full==panel(r,DAYS) and body['rising']==panel(r,rising)
            and body['others']==panel(r,[d for d in DAYS if d not in rising])
            and full['unrestricted']['base']['count']==[216,1728,13824]
            and full['physical_logs']['base']['count'][-1]==6343
            and full['old_and_new']+full['old_only']==4743,'Original monthly counts and reference')
    for d,a in r.items():
        x,y = [a[m] for m in ('unrestricted','physical_logs')]
        require(a['n']==x['base'][2]==(4096 if d=='2026-03' else 512) and
                a['old_and_new']+a['new_only']==y['joint'][2]
                and x['owner'][2]-a['owner_only']==x['buyer'][2]-a['buyer_only']
                    ==x['joint'][2]+a['conflict']
                and all(np.all(np.array(y[k])<=x[k]) for k in NAMES),'Consistent branch counts')
        for v in (x,y):
            for name in ('buyer','owner'):
                require(all(0<=m<=n<=b for m,n,b in zip(v['joint'],v[name],v['base'])),
                        'Common and individual conditions')
            for k in NAMES:
                p,f,t = v[k]
                require(p<=f<=8*p and f<=t<=8*f,'Parent and first-branch supports')
    return [full[k]['joint'] for k in ('unrestricted','physical_logs')]


def both(lab,publish):
    path = lab/'commit790'
    require(path.resolve()==path and not path.is_relative_to(ROOT),'Private proof folder')
    a,c1,e1 = load(lab,'A')
    b,c2,e2 = load(lab,'B')
    archive = {}
    windows = {}
    for d in DAYS:
        require(a[d]['report']==b[d]['report'] and np.array_equal(a[d]['flags'],b[d]['flags']),
                'Every decision matched')
        archive[d] = dict(flags=a[d]['flags'].tolist(),exact_A=a[d]['nonlinear'].tolist(),
                          exact_B=b[d]['nonlinear'].tolist())
        x = a[d]['nonlinear']|b[d]['nonlinear']
        report = a[d]['report']
        windows[d] = dict(report,interior_joint=[counts(g) for g in x[:,3]])
    file = path/'manifest.json'
    run.store(file,dict(decisions=archive,input_A=e1,input_B=e2))
    rising = read(run.cap.PUBLIC)['accumulation']
    body = dict(id=790,source=run.canonical(fingerprints(FILES)),archive=digest(file),
                checks=dict(A=c1,B=c2),windows=windows,all=panel(windows,DAYS),
                rising=panel(windows,rising),others=panel(windows,[d for d in DAYS if d not in rising]))
    print(verified(body))
    run.store(path/'combined.json',body)
    if publish:
        run.store(PUBLIC,body)


if __name__=='__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('--lab',type=lambda s:Path(s).resolve())
    cli.add_argument('--publish',action='store_true')
    args = cli.parse_args()
    if args.lab is None:
        require(not args.publish,'Read-only summary')
        print(verified(read(PUBLIC)))
    else:
        both(args.lab,args.publish)
