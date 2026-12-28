"""#679–681. Reassemble dedicated ceilings and next-period inventory service arguments."""
from pathlib import Path
import numpy as np
from . import live_tree as _factory
from . import dispatch_carry_release as carry, dispatch_reserve_slots as slots
from .record import require, private_directory, read, digest, write_json

FILES=list(dict.fromkeys([*carry.FILES,carry.PUBLIC,*slots.FILES,Path(__file__).resolve()]))
advance=carry.advance
titles=carry.titles
same=titles.same
ROUTES=('q_sc','q_mica','q_salt')


def extra(t,parent,here,next_period):
    out=slots.extra(t,parent,here,next_period)
    _,f=next_period
    _,z=here
    m=t.m
    p=m.p
    Q,P=parent['q'],parent['spot']
    n=len(Q)
    discount=p.beta*(z['consumption'][:,None,1]/f['consumption'][:,1].reshape(n,8))**p.gamma[1]
    k=m.factor*m.c0.spot/m.c0.q
    def nxt(r):
        return r.reshape(n,8)/Q[:,None]
    out.update(own_next=nxt(f['q']-f['batch_new']),free_next=nxt(f['inv']),
               fresh_next=nxt(f['batch_new']-f['client']-f['earmarked']),
               charge=np.full(n,m.share),purchase=nxt(f['ds']),
               discount=discount*k*Q[:,None]/P[:,None],change=k*Q/P,
               holding=p.storage_quadratic*Q/P,
               end=np.column_stack([z[key] for key in ROUTES])/Q[:,None])
    same(out['own_next']+.99*z['inv'][:,None]/Q[:,None]-out['free_next'],out['purchase'])
    return out


def gather(base,root,archive):
    a=advance.complete(advance.release,root)
    b=advance.complete(titles.revoke.release,root)
    s=titles.joint.release.review(root)
    seq=advance.release.stream(base,root,a)
    tables={arm:[] for arm in titles.ARMS}
    for i,day in enumerate(titles.DAYS):
        chunk={k:[] for k in tables}
        for k in range(8):
            date,pair,j,t,x,v,prob,tree=next(seq)
            require((date,pair)==(day,k),'Chronological pairing')
            path,_,tag,_=s[day,k]
            dest,_,seal,_=b[day,k]
            surprise=titles.joint.solve.load(path,tag['sha'],4-j)
            revoke=titles.revoke.release.solve.load(dest,seal['sha'],j)
            groups=carry.inputs.states.levels(t,x,v,j,prob,*tree,*surprise,*revoke,extra=extra)
            def start(x,v,allocate):
                z=allocate(x[j-1],v[j-1])
                return np.repeat(np.column_stack([z[key] for key in ROUTES])/z['q'][:,None],8,axis=0)
            d=start(x,v,t.allocation)
            h=start(*tree,prob.allocation)
            for arm,(p,z,f,e) in groups.items():
                e['start']=d if arm in ('D','S') else h
                e['spotratio']=z['spot']/p['spot']
                e['printed']=z['inv']/p['q']
                same(e['start'].sum(1),1.)
                same(e['end'].sum(1),z['q']/p['q'])
                chunk[arm].append(e)
        for arm,rows in chunk.items():
            arr={key:np.concatenate([r[key] for r in rows]) for key in rows[0]}
            ref=archive[arm][i]
            same(arr['printed'],ref['original'])
            same(arr['holding']+arr['change']+arr['discount'].mean(1),ref['slope'])
            same(arr['charge'][:,None]*(arr['fresh_next']+arr['own_next']-arr['free_next']),ref['index'])
            tables[arm].append(arr)
    require(next(seq,None) is None,'All original dated trees')
    return tables


def save(root,archive,body):
    folder=root/'joint679'
    path=folder/'panel.npz'
    data={f'{a}_{i}_{k}':v for a,seq in archive.items() for i,r in enumerate(seq) for k,v in r.items()}
    if not folder.exists():
        with (private_directory(folder)/'panel.npz').open('xb') as f:
            np.savez_compressed(f,**data)
        write_json(folder/'summary.json',dict(digest=digest(path),report=body))
    require(read(folder/'summary.json')==dict(digest=digest(path),report=body),'Preserve original sources')
    with np.load(path,allow_pickle=False) as z:
        require(set(data)==set(z.files),'All supply and storage fields')
        for k,v in data.items():
            np.testing.assert_array_equal(z[k],v)


def load(root,body):
    path=root/'joint679/panel.npz'
    require(read(path.parent/'summary.json')==dict(digest=digest(path),report=body),'Signed joint ledger')
    data={a:[{} for i in range(22)] for a in titles.ARMS}
    with np.load(path,allow_pickle=False) as z:
        for key in z.files:
            a,i,k=key.split('_',2)
            data[a][int(i)][k]=z[key]
    return data
