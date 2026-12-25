"""Verify archived rolling decisions and replace the entire next-period rule at checkpoints."""
import argparse
import hashlib
from pathlib import Path

import numpy as np

from . import live_roll as run
from .record import VERIFY,require,read,check_hashes,fingerprints,finish,private_directory,write_json

P = run.P
OUT = VERIFY/run.DOC.name
FILES = [*run.FILES,Path(__file__).resolve()]


def summary(a):
    chosen = [r for r in a if r['accepted']]
    return dict(tries=len(a),solved=len(chosen),
                fallback=sum(r['seed']=='anchor' for r in chosen),
                checked=sum(r['check']['branches'] for r in a if 'check' in r),
                worst=max([r['limit'] for r in chosen],default=None),
                economic=sum(bool(r['check']['bad']) for r in a if 'check' in r),
                residual=sum(bool(r['check']['failed']) for r in a if 'check' in r),
                exceptions=sum('error' in r for r in a),
                digest=hashlib.sha256(''.join(sorted(r['audit'] for r in a)).encode()).hexdigest())


def price(t,v):
    z = t.allocation(t.s[None],v[0])
    return np.array([z[k][0] for k in ['spot','q','physical','forward','inv']])


def flow(a):
    x = np.asarray(a)
    require(len(a)>=1 and (x[:,:4]>0).all(),'Positive physical outcomes')
    return np.column_stack([np.diff(np.log(x[:,:3]),axis=0),np.log(x[1:,3]/x[1:,0]),
                            x[1:,2]/x[1:,1],x[1:,4]/x[1:,1]])


def checkpoint(t,v,ref,folder,index,chain,parent,tree):
    original = t.s.copy()
    z = t.allocation(original[None],v[0])
    fresh,states,revisions = [],[],[]
    for j in range(8):
        t.s = original.copy()
        child = chain+str(j)
        a,details = run.step(t,v,ref,j,folder,index,child,parent,False)
        tree[child] = details
        if a is not None:
            fresh.append(a[0][0])
            states.append(t.s.copy())
            previous = t.allocation(t.s[None],v[1][j:j+1])
            revisions.append(price(t,a)[:4]/[previous[k][0] for k in ['spot','q','physical','forward']]-1.)
    t.s = original
    record = dict(month=len(chain),solved=len(states),complete=len(states)==8)
    if not record['complete']:
        return record
    check = run.check
    def evaluate(b):
        return check.parent(t,t.s[None],z,np.stack(states),b,False)
    errors,room = evaluate(v[1])
    require(all(e<=check.threshold(k) for k,e in errors.items()) and min(room.values())>0.,
            'Original child decisions')
    other,margins = evaluate(np.stack(fresh))
    failed = sorted(k for k,w in other.items() if not w<=check.threshold(k))
    bad = sorted(k for k,w in margins.items() if not w>0.)
    return dict(**record,original=errors['raw'],updated=other['raw'],scaled=other['scaled'],
                discrepancy=np.max(abs(np.array(revisions)),axis=0).tolist(),failed=failed,bad=bad,
                consistent=not failed and not bad)


def score(y,levels,data):
    a = run.old.metrics(y,data[:,:4])
    relative = np.linalg.norm(y-data[:,:4],axis=0)/np.linalg.norm(y,axis=0)
    a.update(relative=relative.tolist(),cover=float(data[:,4].mean()),
             cover_rmse=float(np.sqrt(np.mean((data[:,4]-levels)**2))))
    return a


def replay(study,index,archive,version,dest):
    t,ref,draws,signals = run.prepare(study,index,version)
    t.sources = fingerprints(run.FILES)
    folder = archive/f'c{index}'
    baseline = run.check_tree(t,t.state(ref),ref)
    require(not baseline['bad'] and not baseline['failed'],'Anchor admissibility')
    dates = run.ev.clock(run.old.data.panel(study),4)
    direct,levels = dates['actual'],dates['cover']
    tree,scenarios,diary,inputs,checks = {},[],[],[],[]
    for name,tapes in draws.items():
        data,records = [],[]
        for i,tape in enumerate(tapes):
            chain = ''
            parent,v = t.origin,ref
            t.s = t.center.copy()
            market = [price(t,v)]
            failure = None
            for k,j in enumerate(tape):
                inputs.append(dict(role=name,replication=i,k=k+1,branch=j))
                if name=='modal' and i==0 and k in P['checkpoints']:
                    checks.append(checkpoint(t,v,ref,folder,index,chain,parent,tree))
                chain += str(j)
                old = t.s.copy()
                v,info = run.step(t,v,ref,j,folder,index,chain,parent,False)
                tree[chain] = info
                if v is None:
                    failure = k+1
                    break
                parent = info[-1]['artifact']
                market.append(price(t,v))
                require(t.s.shape==old.shape==(27,),'Inherited states')
            stop = len(market)-1
            require(stop==16 if not failure else failure==stop+1,'Contiguous path')
            records.append(dict(steps=stop,failure=failure))
            y = flow(market)
            data.append(y)
            for k,row in enumerate(y):
                diary.append(dict(role=name,i=i,step=k+1,**{f'm{l}':float(z) for l,z in enumerate(row)}))
        common = min(len(v) for v in data)
        output = dict(role=name,complete=common==16,records=records,
                      reached=sum(len(v)==16 for v in data),common=common)
        if common>2:
            # June and July are burn-in observations for the 1:2:1 realization.
            aa = np.stack([a[2:common] for a in data])
            length = common-2
            output.update(months=length,matched=score(direct[:length],levels[:length],aa.mean(0)),
                          zero_free=int((abs(aa[:,:,5])<=1.e-8).sum()))
            if common==16:
                output['joint'] = output['matched']['joint']
        scenarios.append(output)
    flat = [r for v in tree.values() for r in v]
    obj = dict(index=index,case=P['cases'][index],origin=t.origin,signals=signals,
               sha256_lf=fingerprints(FILES),tries=summary(flat),unique=len(tree),
               scenarios=scenarios,checkpoints=checks)
    private_directory(dest)
    return finish(dest,obj,{'prefix.csv':diary,'branches.csv':inputs})

def validate(obj):
    check_hashes(obj,FILES)
    require([r['index'] for r in obj['cases']]==list(range(len(P['cases']))),'All cases')
    for c in obj['cases']:
        d = c['case'][0]
        require(c['case']==P['cases'][c['index']] and
                c['tries']['tries']>=c['unique']>=c['tries']['solved']>0 and
                c['tries']['worst']<=run.op.T['raw'],'Root checks')
        require([s['role'] for s in c['scenarios']]==
                (['modal','both','prior'] if d==3 else ['modal']),'Same designs')
        for s in c['scenarios']:
            r = s['records']
            require(len(r)==(2 if s['role']=='modal' else P['draws']) and
                    s['reached']==sum(a['failure'] is None for a in r) and
                    all((a['steps']==16 if a['failure'] is None else
                         0<=a['steps']==a['failure']-1<16) for a in r) and
                    min(a['steps'] for a in r)==s['common'],'Failure handling')
            require(s['complete']==(s['common']==16)==('joint' in s) and
                    ('matched' in s)==(s['common']>2),'No selective scoring')
            if 'matched' in s:
                a = s['matched']
                require(s['months']==s['common']-2 and
                        abs(a['joint']-np.sqrt(np.mean(np.square(a['relative']))))<=1.e-11,
                        'Paired losses')
        b = c['scenarios'][0]['records'][0]
        require([row['month'] for row in c['checkpoints']]==
                [k for k in P['checkpoints'] if k<=b['steps']],'Fixed checkpoints')
        for row in c['checkpoints']:
            require(row['complete']==(row['solved']==8)==('consistent' in row),'All branches')
            if row['complete']:
                require(row['original']<=run.op.T['raw'] and
                        row['consistent']==(not row['failed'] and not row['bad']) and
                        (not row['consistent'] or row['updated']<=run.op.T['raw']),
                        'One-step consistency')
    return obj


def join(dest):
    cases = []
    for i in range(len(P['cases'])):
        a = read(dest/f'c{i}'/'audit.json')
        check_hashes(a,FILES)
        cases.append({k:v for k,v in a.items() if k!='sha256_lf'})
    return validate(dict(sha256_lf=fingerprints(FILES),cases=cases))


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
