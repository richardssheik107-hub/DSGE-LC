"""Validate E35 recursions against the same input tapes. Do not rescore survivor subsets."""
import argparse
from pathlib import Path

import numpy as np

from . import live_credit as run,live_roll_report as before
from .record import VERIFY,read,require,finish,fingerprints,private_directory,write_json,check_hashes

OUT = VERIFY/run.DOC.name
P = run.P
FILES = list(dict.fromkeys([*run.FILES,*before.FILES,Path(__file__).resolve()]))


def checkpoint(t,v,ref,folder,index,chain,parent,tree):
    root = t.s.copy()
    z = t.allocation(root[None],v[0])
    chosen,states,rev = [],[],[]
    for j in range(8):
        s = chain+str(j)
        t.s = root.copy()
        b,details = run.step(t,v,ref,j,folder,index,s,parent,False)
        tree[s] = details
        if b is not None:
            chosen.append(b[0][0])
            states.append(t.s.copy())
            old = t.allocation(t.s[None],v[1][j:j+1])
            rev.append(before.price(t,b)[:4]/[old[k][0] for k in ['spot','q','physical','forward']]-1.)
    t.s = root
    d = dict(month=len(chain),complete=len(chosen)==8,solved=len(chosen))
    if not d['complete']:
        return d
    def verify(choices):
        return run.check.parent(t,t.s[None],z,np.stack(states),choices,False)
    limits = run.base.check.threshold
    e,low = verify(v[1])
    require(all(a<=limits(k) for k,a in e.items()) and min(low.values())>0.,'As-solved branches')
    updated,low = verify(np.stack(chosen))
    fail = sorted(k for k,b in updated.items() if not b<=limits(k))
    bad = sorted(k for k,b in low.items() if not b>0.)
    return dict(**d,consistent=not fail and not bad,original=e['raw'],updated=updated['raw'],
                scaled=updated['scaled'],failed=fail,bad=bad,
                discrepancy=np.max(abs(np.asarray(rev)),axis=0).tolist())


def replay(study,index,archive,version,dest):
    t,ref,draws,info = run.build(study,index,version)
    folder = archive/f'c{index}'
    y = run.base.ev.clock(run.base.old.data.panel(study),4)
    tree,tests,diary,scenarios = {},[],[],[]
    for label,tapes in draws.items():
        data,records = [],[]
        for i,tape in enumerate(tapes):
            t.s = t.center.copy()
            v,parent,chain = ref,t.origin,''
            levels = [before.price(t,v)]
            nroot = 0
            for k,j in enumerate(tape):
                if i==0 and label=='modal' and k in P['checkpoints']:
                    tests.append(checkpoint(t,v,ref,folder,index,chain,parent,tree))
                chain += str(j)
                v,attempts = run.step(t,v,ref,j,folder,index,chain,parent,False)
                tree[chain] = attempts
                if v is None:
                    break
                parent = attempts[-1]['artifact']
                levels.append(before.price(t,v))
                z = t.allocation(t.s[None],v[0])
                slack = float(z['next_bonds'][0,2]-t.m.p.debt_floors[2])
                nroot += int(slack<=run.base.op.T['raw'])
                diary.append(dict(group=label,replica=i,month=k+1,slack=slack,
                                  **dict(zip(('spot','q','physical','f','inv'),levels[-1],strict=True))))
            steps = len(levels)-1
            records.append(dict(steps=steps,failure=None if steps==16 else steps+1,binding=nroot))
            data.append(before.flow(levels))
        common = min(len(v) for v in data)
        result = dict(role=label,complete=common==16,records=records,
                      reached=sum(len(v)==16 for v in data),common=common)
        if common==16:
            values = np.stack(data)[:,2:]
            result['score'] = before.score(y['actual'],y['cover'],values.mean(0))
            result['sensitivity'] = [before.score(y['actual'],y['cover'],a)['joint'] for a in values]
            result['first_half'] = before.score(y['actual'],y['cover'],values[:len(values)//2].mean(0))['joint']
        scenarios.append(result)
    allsteps = [a for u in tree.values() for a in u]
    used = [r for r in allsteps if r['accepted']]
    verdict = before.summary(allsteps)
    verdict.update(reused=sum(a['inherited'] for a in used),
                   dynamic=sum(a['check']['dynamic_binding'] for a in used),
                   terminal=sum(a['check']['leaf_binding'] for a in used),
                   kkt=max((a['check']['complementarity'] for a in used),default=None))
    obj = dict(index=index,case=run.base.P['cases'][index],origin=t.origin,signals=info,
               sha256_lf=fingerprints(FILES),tries=verdict,unique=len(tree),
               scenarios=scenarios,checkpoints=tests)
    private_directory(dest)
    return finish(dest,obj,{'paths.csv':diary})

def validate(doc):
    check_hashes(doc,FILES)
    require(doc['original']==fingerprints([before.OUT]),'Earlier replay')
    require([c['case'] for c in doc['cases']]==run.base.P['cases'],'Every portfolio and depth')
    for i,c in enumerate(doc['cases']):
        prev = c['former']
        require(i==c['index'] and c['origin']==prev['origin'] and c['signals']==prev['signals'],
                'Common shocks and opening')
        r = c['tries']
        require(0<r['solved']<=c['unique']<=r['tries'] and 0<=r['reused']<=r['solved']
                and max(r['worst'],r['kkt'])<=run.base.op.T['raw'],'Valid E35')
        require([s['role'] for s in c['scenarios']]==(P['panels'] if i<2 else P['depth4']),'All panels')
        for s in c['scenarios']:
            rows = s['records']
            n = 2 if s['role']=='modal' else run.base.P['draws']
            require(len(rows)==n==len(prev['steps'][s['role']]) and
                    all(0<=a['binding']<=a['steps']<=16 and
                        a['failure']==(None if a['steps']==16 else a['steps']+1) for a in rows),
                    'No omitted path')
            require(s['common']==min(a['steps'] for a in rows) and
                    s['reached']==sum(a['steps']==16 for a in rows) and
                    s['complete']==(s['reached']==n)==('score' in s),'Score only an uninterrupted set')
            if s['complete']:
                ratio = np.array(s['score']['relative'])
                require(len(s['sensitivity'])==n and
                        abs(s['score']['joint']-np.sqrt(np.mean(ratio**2)))<=1.e-11,
                        'Four targets')
        n = c['scenarios'][0]['records'][0]['steps']
        require([z['month'] for z in c['checkpoints']]==[k for k in P['checkpoints'] if k<=n],
                'Prescribed checkpoints')
        for j in c['checkpoints']:
            require(j['complete']==(j['solved']==8)==('consistent' in j),'Full repricing only')
            if j['complete']:
                require(j['original']<=run.base.op.T['raw'] and
                        j['consistent']==(not j['failed'] and not j['bad']) and
                        (not j['consistent'] or j['updated']<=run.base.op.T['raw']),'Cross-date residual')
    return doc


def join(dest):
    cases = []
    original = before.validate(read(before.OUT))
    for i,b in enumerate(original['cases']):
        r = read(dest/f'c{i}'/'audit.json')
        check_hashes(r,FILES)
        item = {k:v for k,v in r.items() if k!='sha256_lf'}
        item['former'] = dict(origin=b['origin'],signals=b['signals'],
            steps={s['role']:[r['steps'] for r in s['records']] for s in b['scenarios']})
        cases.append(item)
    return validate(dict(sha256_lf=fingerprints(FILES),original=fingerprints([before.OUT]),cases=cases))


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--study',type=Path,required=True)
    p.add_argument('--version',choices=['A','B'],required=True)
    p.add_argument('--archive',type=Path,required=True)
    p.add_argument('--dest',type=Path,required=True)
    p.add_argument('--index',type=int,nargs='+',choices=range(4))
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
