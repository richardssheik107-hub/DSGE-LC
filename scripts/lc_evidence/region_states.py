"""Matched history effects. Use exactly the previously checked six-month prefixes."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
from itertools import islice
from pathlib import Path

import numpy as np

from . import region_audit as au
from .record import HERE,write_json,read,require,digest,fingerprints

rp=au.rp
SCOPE=HERE/'region_states_scope.json'
PLAN=read(SCOPE)
DEST='历史起点'
FILES=[*au.FILES,SCOPE,Path(__file__).resolve()]


def jobs():
    for i in range(len(PLAN['states'])):
        for _,g,seed,paths in islice(rp.paired(),PLAN['blocks']):
            yield 'state'+str(i),g,seed,paths[:,:PLAN['H']]


def prefixes(m,root,idx):
    out=[]
    for signs in PLAN['states']:
        g=int(np.flatnonzero(np.all(m.eps==signs,axis=1)).item())
        n=PLAN['history_length']
        paths=np.full((1,rp.T),g)
        a,_,_=au.read_part(root/rp.HB,idx,'constant',g,0,paths,[])
        path=a[au.table(a)['branch']==-1]
        require(au.timeline(m,path,paths)<1e-12 and au.table(path)['accepted'][:n].all(),
                'Failed history')
        # Predetermined coordinates at decision 7, plus last observed exogenous states.
        x=path[n,-17:].copy()
        x[:4]=path[n-1,-17:-13]
        out.append(dict(signs=signs,constant=g,months=n,state=x.tolist()))
    return out


def init(base,root,records,hashes,code):
    global model,info,starts,sig
    model,info=rp.policy.load(base,root)
    require(fingerprints(FILES)==hashes,'Code drift')
    starts=records
    sig=code


def track(job):
    root,kind,g,seed,tapes=job
    k=int(kind[-1])
    m=model
    anchor=np.array(starts[k]['state'])
    tag=f'{kind}_{g:04d}'
    folder=root/tag
    spec=dict(tag=tag,kind=kind,group=g,seed=seed,weights=info['weights'],code=sig)
    if (folder/'audit.json').exists():
        meta=read(folder/'audit.json')
        require(meta['spec']==spec and meta['history']==digest(folder/'history.npz')
                and meta['bad']==digest(folder/'failures.json'),'Checkpoint changed')
        return tag,meta
    rp.folder_init(folder)
    data=[]
    failures=[]
    worst=[]
    for i,tape in enumerate(tapes):
        x=anchor.copy()
        x[:4]=anchor[:4]*m.p.shock_persistence+m.eps[tape[0]]*m.p.shock_scales
        s=m.unpack_state(x)
        for h,j in enumerate(tape):
            if h:
                s=rp.F.next_state(s,c,m.eps[j],m.p)
            c,v,raw=rp.ck.sample.observe(m,s,len(data)%rp.PLAN['checks']==0)
            bad=bool(v['domain'])
            require(bad or (len(raw['residuals'])==431 and raw['branch_count']==16),'Raw conditions')
            q=1/c.gross_rate
            v.update({key:raw['residuals'].get(key) for key in rp.E35})
            v.update(index=i,h=h,branch=-1,draw=j,domain=bad,J_choice=c.investment,
                     pJ=m.p.pj_bar*np.exp(s.z[2]),required=m.p.collateral_bar*np.exp(s.z[3]),
                     bond_price=q,SDF_I=q-v[rp.E35[1]] if not bad else None,
                     SDF_F=q-v[rp.E35[3]] if not bad else None,output=c.output,
                     wealth_I=s.bonds[1],wealth_F=s.bonds[3])
            data.append([v[name] for name in rp.FIELDS])
            worst.append(v['worst'])
            if not v['accepted']:
                failures.append(dict(index=i,h=h,branch=-1,sequence=tape[:h+1].tolist(),
                    prefix=starts[k],state=s.as_dict(),decision=c.as_dict(),domain=raw['domain_errors'],
                    errors=raw['residuals'],settlement=float(v['settlement']),worst=v['worst']))
            if bad:
                break
    a=np.asarray(data,float)
    with (folder/'history.npz').open('xb') as f:
        np.savez(f,fields=np.array(rp.FIELDS),data=a,seq=np.asarray(tapes,dtype=np.int16),
                 archive=np.asarray([],dtype='U64'),worst=np.asarray(worst))
    write_json(folder/'failures.json',failures)
    stats=rp.describe(a)
    require(stats['failed']==len(failures),'Failure count')
    meta=dict(spec=spec,planned=int(tapes.size),paths=len(tapes),stats=stats,
              history=digest(folder/'history.npz'),bad=digest(folder/'failures.json'))
    write_json(folder/'audit.json',meta)
    return tag,meta


def run(base,root,workers):
    directory=root/DEST
    rp.folder_init(directory)
    t0=datetime.now().astimezone().isoformat()
    hashes=fingerprints(FILES)
    m,info,idx=au.header(base,root,rp.HB)
    records=prefixes(m,root,idx)
    sig=digest(Path(__file__))
    parts={}
    tasks=[(directory,*v) for v in jobs()]
    n=bad=0
    print('History comparison',t0,len(tasks),flush=True)
    with ProcessPoolExecutor(max_workers=workers,initializer=init,
            initargs=(base,root,records,hashes,sig)) as pool:
        for tag,meta in pool.map(track,tasks):
            parts[tag]=meta
            n+=meta['stats']['n']
            bad+=meta['stats']['failed']
            if len(parts)%10==0 or meta['stats']['failed']:
                print(tag,len(parts),n,bad,datetime.now().isoformat(),flush=True)
    require(len(parts)==len(tasks) and hashes==fingerprints(FILES) and
            rp.policy.load(base,root)[1]['weights']==info['weights'],'Source drift')
    write_json(directory/'index.json',dict(sha256_lf=hashes,weights=info['weights'],
        prefixes=records,plan=PLAN,parts=parts,t0=t0,t1=datetime.now().astimezone().isoformat(),workers=workers))
    print('Done',n,bad,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--base',type=Path,required=True)
    p.add_argument('--root',type=Path,required=True)
    p.add_argument('--workers',type=int,default=10)
    x=p.parse_args()
    run(x.base,x.root,x.workers)
