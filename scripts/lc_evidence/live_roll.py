"""Contiguous inherited decisions on sign histories conditioned on real input proxies."""
import argparse
from pathlib import Path
from types import MethodType

import numpy as np

from . import live_opening_replay as ev
from .record import (ROOT,digest,require,fingerprints,read,check_hashes,
                     private_directory,write_json)

DOC = ROOT/'references/lc_evidence_live_roll_20261225.json'
P = read(DOC)
op,check,old = ev.op,ev.report.independent,ev.old
FILES = list(dict.fromkeys([*old.FILES,*ev.report.FILES,old.OUT,ev.DOC,
                             Path(ev.__file__).resolve(),DOC,Path(__file__).resolve()]))


def signs(n):
    require(3<=n<=16,'Sign enumeration size')
    return 2*((np.arange(1<<n)[:,None] >> np.arange(n-1,-1,-1)) & 1)-1


def weights(y,sig,sd):
    """A retrospective distance, no innovations estimated from prices or quantities."""
    require(y.shape[1]==2 and np.isfinite(y).all() and min(*sig,*sd)>0.,'Observed proxies')
    d = signs(len(y))
    projected = (d[:,:-2]+2*d[:,1:-1]+d[:,2:])*(sig[0]/4.)
    a = (((projected-y[2:,0])/sd[0])**2).sum(1)
    demand = np.exp(.5*(a.min()-a))
    u = ((np.array([-1.,1.])*sig[1]-y[:,1:])/sd[1])**2
    cost = np.exp(.5*(u.min(1,keepdims=True)-u))
    require(min(demand.min(),cost.min())>0.,'Positive signal weights')
    return d,demand/demand.sum(),cost/cost.sum(1,keepdims=True)


def draw(y,sig,sd):
    d,q,p = weights(y,sig,sd)
    n,h = P['draws'],len(y)
    rng = np.random.default_rng(P['seed'])
    b = 2*rng.integers(0,2,h)-1
    raw = rng.random((n//2,2*h+1))
    u = np.stack([raw,1.-raw],axis=1).reshape(n,2*h+1)
    def encode(orders,cost,equip):
        return ((orders+1)*2+(cost+1)+(equip+1)//2).tolist()
    best = d[np.argmax(q)]
    modal = [encode(best,2*p.argmax(1)-1,e) for e in (b,-b)]
    def sample(a,c):
        j = np.searchsorted(np.cumsum(a),u[:,0],side='right')
        return encode(d[j],2*(u[:,1:h+1]>=c)-1,2*(u[:,h+1:]>=.5)-1)
    law = dict(modal=modal,both=sample(q,p[:,0]),prior=sample(np.full(len(q),1./len(q)),.5))
    info = dict(demand_ess=float(1./(q@q)),demand_modes=int((q==max(q)).sum()),
                cost_min_ess=float(1./(p*p).sum(1).max()),cost_modes=int((p[:,0]==p[:,1]).sum()))
    return law,info


def state(t,v):
    x = [t.s.copy()[None]]
    for u in v[:-1]:
        x.append(t.move(x[-1],t.allocation(x[-1],u)).reshape(-1,t.ns))
    return x


def prepare(study,index,version):
    depth,mode,term = P['cases'][index]
    t,v = op.build(study,version,mode,term,depth)
    t.s = t.center.copy()
    t.state = MethodType(state,t)
    m = t.m
    require(m.ns==27 and not t.extra and t.lam==1. and
            np.array_equal(m.eps[1::2,:3],signs(3)) and
            np.array_equal(m.eps[::2,:3],signs(3)) and
            np.array_equal(m.prob,np.full(16,1./16.)) and
            np.array_equal(t.prob,np.full(8,1./8.)) and
            np.array_equal(m.p.shock_scales,np.asarray(m.primitive)*[.25,1.,1.,1.]),
            'Unchanged physical kernel')
    _,sd = ev.inputs(study)
    panel = old.data.panel(study)
    y = np.asarray([[a['material_622'],a['composite']] for a in panel[1:]])
    require(y.shape==(16,2),'Month-to-month independent transitions')
    draws,info = draw(y,np.array(m.primitive[:2]),sd)
    if depth>3:
        draws = {'modal':draws['modal']}
    return t,v,draws,info


def check_tree(t,x,v):
    maximum = dict(initial=check.peak(t.s-x[0][0]))
    minimum = {}
    d = len(v)-1
    for j,(s,u) in enumerate(zip(x,v,strict=True)):
        require(s.shape==(8**j,27) and u.shape==(8**j,t.nu),'Full future')
        for k in range(0,len(u),80 if j<d else 768):
            stop = min(len(u),k+(80 if j<d else 768))
            a,b = s[k:stop],u[k:stop]
            z,e,l,*_ = check.controls(t,a,b)
            check.combine(maximum,e)
            check.combine(minimum,l,True)
            if j<d:
                sl = slice(8*k,8*stop)
                e,l = check.parent(t,a,z,x[j+1][sl],v[j+1][sl],j+1==d)
                check.combine(maximum,e)
                check.combine(minimum,l,True)
            else:
                check.combine(maximum,check.leaf(t,a,b,z))
    failed = {k:w for k,w in maximum.items() if not w<=check.threshold(k)}
    bad = {k:w for k,w in minimum.items() if not w>0.}
    return dict(failed=failed,bad=bad,minimum=min(minimum.values()),branches=16*(8**d-1)//7,
                raw=maximum['raw'],scaled=maximum['scaled'],maximum=max(maximum.values()))


def child(v,j):
    require(0<=j<8,'Branch index')
    return [u[j*8**i:(j+1)*8**i].copy() for i,u in enumerate(v[1:])]


def consume(t,folder,rec):
    if 'artifact' not in rec:
        require(rec['error'] and not rec['accepted'],'Unreported exception')
        return None
    f = folder/'solution.npz'
    require(digest(f)==rec['artifact'],'Unchanged rolling decisions')
    with np.load(f,allow_pickle=False) as h:
        x,v = [[h[f'{p}{j}'] for j in range(rec['depth']+1)] for p in ('x','v')]
    for a,b in zip(x,t.state(v),strict=True):
        np.testing.assert_allclose(a,b,rtol=0.,atol=1.e-11)
    err = check_tree(t,x,v)
    require(err==rec['check'] and t.errors(x,v)['limit']==rec['limit'] and
            rec['accepted']==bool(not err['bad'] and not err['failed'] and rec['limit']<=op.T['raw']),
            'Frozen replay')
    return v if rec['accepted'] else None

def attempt(t,d,seed,folder,record):
    private_directory(folder)
    result = dict(**record,accepted=False)
    policy = None
    try:
        with np.errstate(all='raise',under='ignore'):
            x,v = t.correct(d,seed)
            err = t.errors(x,v)['limit']
            independent = check_tree(t,x,v)
        f = folder/'solution.npz'
        with f.open('xb') as fd:
            np.savez_compressed(fd,**{k+str(i):a for k,q in [('x',x),('v',v)] for i,a in enumerate(q)})
        result.update(check=independent,artifact=digest(f),limit=err,
                      accepted=bool(not independent['bad'] and not independent['failed'] and err<=op.T['raw']))
        if result['accepted']:
            policy = v
    except (ValueError,ArithmeticError,RuntimeWarning,AssertionError,np.linalg.LinAlgError) as e:
        result.update(error=type(e).__name__,message=str(e)[:200])
    result['trace'] = t.trace
    write_json(folder/'audit.json',result)
    return result,policy


def step(t,v,base,j,out,index,chain,parent,solve):
    s = t.s.copy()
    x = t.move(s[None],t.allocation(s[None],v[0]))[0]
    t.s = x[j].copy()
    require(abs(t.s[1]-.75*s[1]-t.m.primitive[1]*t.m.eps[2*j+1,1])<1.e-11,
            'Realized cost transition')
    answer = []
    for name,seed in [('subtree',child(v,j)),('anchor',base)]:
        folder = out/chain/name
        rec = dict(index=index,depth=len(base)-1,prefix=chain,seed=name,parent=parent,anchor=t.origin,
                   policy=t.artifact,sha256_lf=t.sources)
        if solve and not (folder/'audit.json').exists():
            a,u = attempt(t,len(base)-1,seed,folder,rec)
        else:
            a = read(folder/'audit.json')
            require(rec=={k:a[k] for k in rec},'Path provenance')
            if solve:
                u = None
                if a['accepted']:
                    require(digest(folder/'solution.npz')==a['artifact'],'Resume witness')
                    with np.load(folder/'solution.npz',allow_pickle=False) as h:
                        np.testing.assert_allclose(t.s,h['x0'][0],atol=1.e-11,rtol=0.)
                        u = [h[f'v{i}'] for i in range(len(base))]
            else:
                u = consume(t,folder,a)
        answer.append(dict(audit=digest(folder/'audit.json'),**{k:a[k] for k in
                    ('artifact','check','limit','error','accepted','seed') if k in a}))
        if u is not None:
            return u,answer
    return None,answer


def run(study,index,archive,groups,side):
    t,base,draws,_ = prepare(study,index,'A')
    t.sources = fingerprints(FILES)
    folder = archive/f'c{index}'
    for role in groups:
        for i,tape in enumerate(draws[role]):
            v,parent,chain = base,t.origin,''
            t.s = t.center.copy()
            for k,j in enumerate(tape):
                if side and i==0 and role=='modal' and k in P['checkpoints']:
                    root = t.s.copy()
                    for other in range(8):
                        if other==j:
                            continue
                        t.s = root.copy()
                        r,_ = step(t,v,base,other,folder,index,chain+str(other),parent,True)
                        print('Sibling',index,k,other,r is not None,flush=True)
                    t.s = root
                chain += str(j)
                v,answer = step(t,v,base,j,folder,index,chain,parent,True)
                print('Rolling',index,role,i,k+1,len(answer),v is not None,flush=True)
                if v is None:
                    break
                parent = answer[-1]['artifact']


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--study',type=Path,required=True)
    p.add_argument('--index',type=int,choices=range(4),required=True)
    p.add_argument('--archive',type=Path,required=True)
    p.add_argument('--group',nargs='+',choices=['modal','both','prior'],required=True)
    p.add_argument('--siblings',action='store_true')
    args = p.parse_args()
    require(not args.archive.resolve().is_relative_to(ROOT),'Restricted storage')
    run(args.study,args.index,args.archive,args.group,args.siblings)
