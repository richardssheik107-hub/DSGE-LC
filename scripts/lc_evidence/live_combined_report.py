"""Read-only all-branch check for the combined quantity and debt boundary."""
import argparse
from pathlib import Path

import numpy as np

from . import live_combined as run,live_roll_report as stats
from .record import VERIFY,read,require,finish,fingerprints,private_directory,write_json,check_hashes

OUT = VERIFY/run.DOC.name
FILES = list(dict.fromkeys([*run.FILES,*stats.FILES,Path(__file__).resolve()]))
P = run.P


def update(t,x,v,choices):
    report = dict(complete=len(choices)==8,solved=len(choices))
    if len(choices)<8:
        return report
    z = t.allocation(x[None],v[0])
    states = t.move(x[None],z)[0]
    def errors(u):
        return run.check.parent(t,x[None],z,states,u,False)
    before,slack = errors(v[1])
    threshold = run.base.check.threshold
    require(all(e<=threshold(k) for k,e in before.items()) and min(slack.values())>0.,
            'As-solved parent')
    u = np.stack(choices)
    e,b = errors(u)
    failed = sorted(k for k,w in e.items() if not w<=threshold(k))
    bad = sorted(k for k,w in b.items() if not w>0.)
    a,z = t.allocation(states,v[1]),t.allocation(states,u)
    return dict(**report,consistent=not failed and not bad,original=before['raw'],updated=e['raw'],
                scaled=e['scaled'],failed=failed,bad=bad,
                revision=[float(abs(z[k]/a[k]-1.).max()) for k in ['spot','q','physical','forward']])


def replay(study,index,archive,version,dest):
    t,ref,draws,signals = run.build(study,index,version)
    dates = run.base.ev.clock(run.base.old.data.panel(study),4)
    table,attempts,rechecks,panels = [],{},[],[]
    def read_step(branch):
        key = chain+str(branch)
        t.s = original.copy()
        u,r = run.step(t,v,ref,branch,archive/f'c{index}',index,key,parent,False)
        require(attempts.get(key,r)==r,'Prefix reproducibility')
        attempts[key] = r
        return u

    for role,tapes in draws.items():
        levels,records = [],[]
        for i,tape in enumerate(tapes):
            parent,v,chain = t.origin,ref,''
            t.s = t.center.copy()
            market = [stats.price(t,v)]
            for k,j in enumerate(tape):
                original = t.s.copy()
                if role=='modal' and i==0 and k in P['checkpoints']:
                    u = [read_step(branch) for branch in range(8)]
                    result = update(t,original,v,[w[0][0] for w in u if w is not None])
                    rechecks.append(dict(month=k,**result))
                v = read_step(j)
                chain += str(j)
                if v is None:
                    break
                parent = attempts[chain][-1]['artifact']
                market.append(stats.price(t,v))
                table.append(dict(role=role,i=i,step=k+1,
                    **dict(zip(('p','q','stock','forward','inv'),market[-1],strict=True))))
            n = len(market)-1
            records.append(dict(steps=n,first_failure=n+1 if n<16 else None))
            levels.append(stats.flow(market))
        complete = all(a['steps']==16 for a in records)
        item = dict(role=role,complete=complete,records=records,reached=sum(len(a)==16 for a in levels))
        if complete:
            matrix = np.stack(levels)[:,2:]
            def assess(x):
                return stats.score(dates['actual'],dates['cover'],np.mean(x,axis=0))
            item.update(score=assess(matrix),first_half=assess(matrix[:len(matrix)//2]),
                        counts=int((abs(matrix[:,:,5])<=1.e-8).sum()))
        panels.append(item)
    rows = [w for seq in attempts.values() for w in seq]
    good = [w['check'] for w in rows if w['accepted']]
    summary = stats.summary(rows)
    summary.update(dynamic=sum(w['dynamic_binding'] for w in good),
                   leaf=sum(w['leaf_binding'] for w in good),
                   kkt=max(w['complementarity'] for w in good))
    obj = dict(index=index,case=run.base.P['cases'][index],origin=t.origin,signals=signals,
               sha256_lf=fingerprints(FILES),tries=summary,unique=len(attempts),
               scenarios=panels,checkpoints=rechecks)
    private_directory(dest)
    return finish(dest,obj,{'paths.csv':table})


def validate(doc):
    check_hashes(doc,FILES)
    require([v['index'] for v in doc['cases']]==P['cases'],'Both regimes')
    for c in doc['cases']:
        q = c['tries']
        require(q['tries']>=c['unique']>=q['solved']>0 and
                max(q['worst'],q['kkt'])<=run.base.op.T['raw'] and
                q['checked']==1168*(q['tries']-q['exceptions']),'Depth and solvability')
        require([s['role'] for s in c['scenarios']]==P['roles'],'All ensembles')
        for s in c['scenarios']:
            rows = s['records']
            require(len(rows)==(2 if s['role']=='modal' else run.base.P['draws']) and
                    all((r['steps']==16 if r['first_failure'] is None else
                         0<=r['steps']==r['first_failure']-1<16) for r in rows) and
                    s['reached']==sum(r['steps']==16 for r in rows) and
                    (s['reached']==len(rows))==s['complete']==('score' in s)==('first_half' in s),
                    'Whole sample rule')
            if s['complete']:
                for a in [s['score'],s['first_half']]:
                    require(abs(a['joint']-np.sqrt(np.mean(np.square(a['relative']))))<=1.e-11,
                            'Four targets')
        n = c['scenarios'][0]['records'][0]['steps']
        require([a['month'] for a in c['checkpoints']]==[k for k in P['checkpoints'] if k<=n],
                'Fixed calendar')
        for a in c['checkpoints']:
            require(a['complete']==('consistent' in a)==(a['solved']==8),'Replan status')
            if a['complete']:
                require(a['original']<=run.base.op.T['raw'] and
                        a['consistent']==(not a['failed'] and not a['bad']) and
                        (not a['consistent'] or a['updated']<=run.base.op.T['raw']),'Repricing')
    return doc


def join(dest):
    cases = []
    for i in P['cases']:
        r = read(dest/f'c{i}'/'audit.json')
        check_hashes(r,FILES)
        cases.append({k:v for k,v in r.items() if k!='sha256_lf'})
    return validate(dict(sha256_lf=fingerprints(FILES),cases=cases))


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--study',type=Path,required=True)
    p.add_argument('--version',choices=['A','B'],required=True)
    p.add_argument('--archive',type=Path,required=True)
    p.add_argument('--dest',type=Path,required=True)
    p.add_argument('--index',type=int,nargs='+',choices=P['cases'])
    p.add_argument('--public',action='store_true')
    a = p.parse_args()
    if a.index:
        for i in a.index:
            r = replay(a.study,i,a.archive,a.version,a.dest/f'c{i}')
            print(i,r['tries'],[s['reached'] for s in r['scenarios']],flush=True)
    else:
        obj = join(a.dest)
        write_json(a.dest/'audit.json',obj)
        if a.public:
            write_json(OUT,obj)
