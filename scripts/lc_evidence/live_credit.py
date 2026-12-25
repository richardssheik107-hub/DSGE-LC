"""E35 experiment. No change to the borrowing limit, cash budgets or kernel."""
import argparse
from pathlib import Path
from types import MethodType

import numpy as np

from . import live_roll as base,live_credit_verify as check
from .record import ROOT,require,digest,read,fingerprints,private_directory,write_json

DOC = ROOT/'references/lc_evidence_live_credit_20261225.json'
P = read(DOC)
FILES = list(dict.fromkeys([*base.FILES,*check.FILES,DOC,Path(__file__).resolve()]))


def euler(slack,gap,Y,beta,scaled):
    # gap is already normalized if the caller asked for scaled equations.
    a = slack/Y
    b = gap if scaled else gap/beta
    return np.where(a.real<b.real,a if scaled else slack,gap)


def cap(delta,slack,Y):
    s = -slack/Y
    return np.where(s.real>delta.real,s,delta)


def equations(t,x,z,future,scaled):
    r = t.unconstrained(x,z,future,scaled)
    p = t.m.p
    slack = z['next_bonds'][:,2]-p.debt_floors[2]
    r[:,8] = euler(slack,r[:,8],t.m.c0.output,p.beta,scaled)
    return r


def residual(t,x,v,child=None,scaled=True):
    # The parent residual calls self.equations, including the new E35 row.
    r = t.inner(x,v,child,scaled)
    if child is None:
        z = t.allocation(x,v)
        slack = z['next_bonds'][:,2]-t.m.p.debt_floors[2]
        r[:,t.consumption] = cap(r[:,t.consumption],slack,t.m.c0.output)
    return r


def build(study,index,version):
    t,v,draws,info = base.prepare(study,index,version)
    require(list(draws)==(P['panels'] if len(v)==4 else P['depth4']) and
            base.P['checkpoints']==P['checkpoints'] and t.closure=='worker','Matched design')
    t.unconstrained,t.inner = t.equations,t.residual
    t.equations,t.residual = MethodType(equations,t),MethodType(residual,t)
    t.consumption = 3+list(t.fixed).index(9)
    t.sources,t.old_sources = fingerprints(FILES),fingerprints(base.FILES)
    t.archive = study/'实据校核_20261225'/'逐月延续A'/f'c{index}'
    x = t.state(v)
    original = check.tree(t,x,v)
    require(t.consumption==9 and not original['failed'] and not original['bad'] and
            t.errors(x,v)['limit']<=base.op.T['raw'] and
            not (original['dynamic_binding'] or original['leaf_binding']),'Original interior root')
    return t,v,draws,info


def warm(t,chain,depth,source):
    # Only use an old iterate when the actual 27-dimensional state matches.
    # After any changed decision, an old month is not a restart at the old state.
    for label in ['subtree','anchor']:
        path = t.archive/chain/label
        if not (path/'audit.json').is_file():
            continue
        r = read(path/'audit.json')
        if r['parent']!=source or not r.get('artifact'):
            continue
        require(r['anchor']==t.origin and r['prefix']==chain and r['policy']==t.artifact and
                r['sha256_lf']==t.old_sources and digest(path/'solution.npz')==r['artifact'],
                'Parent decision provenance')
        with np.load(path/'solution.npz',allow_pickle=False) as ar:
            if not np.array_equal(ar['x0'][0],t.s):
                continue
            return r['artifact'],[ar[f'v{i}'] for i in range(depth+1)]
    return None,None


def solve(t,d,guess,path,meta):
    private_directory(path)
    a = dict(**meta,accepted=False)
    try:
        with np.errstate(all='raise',under='ignore'):
            x,v = t.correct(d,guess)
            limit = t.errors(x,v)['limit']
            verify = check.tree(t,x,v)
        f = path/'solution.npz'
        if meta['seed']=='frozen' and all(np.array_equal(u,w) for u,w in zip(v,guess,strict=True)):
            # A reference to the prior witness is sufficient for an unchanged fit.
            key = meta['source']
            a['inherited'] = True
        else:
            with f.open('xb') as fd:
                np.savez_compressed(fd,**{p+str(j):w for p,b in [('x',x),('v',v)] for j,w in enumerate(b)})
            key = digest(f)
            a['inherited'] = False
        a.update(limit=limit,artifact=key,check=verify,accepted=bool(
            limit<=base.op.T['raw'] and not verify['failed'] and not verify['bad']))
    except (ArithmeticError,AssertionError,RuntimeWarning,ValueError,np.linalg.LinAlgError) as e:
        a.update(error=type(e).__name__,message=str(e)[:180])
    a['trace'] = t.trace
    write_json(path/'audit.json',a)
    return a,v if a['accepted'] else None


def consume(t,r,guess,path,validate):
    if not r.get('artifact'):
        require(r['error'] and not r['accepted'],'Missing witness')
        return None
    if r['inherited']:
        require(r['seed']=='frozen' and r['source']==r['artifact'],'Shared solution')
        v = guess
        x = t.state(v)
    else:
        require(digest(path/'solution.npz')==r['artifact'],'Witness hash')
        with np.load(path/'solution.npz',allow_pickle=False) as ar:
            x,v = [[ar[f'{p}{j}'] for j in range(r['depth']+1)] for p in ('x','v')]
        for u,w in zip(x,t.state(v),strict=True):
            np.testing.assert_allclose(u,w,rtol=0.,atol=1.e-11)
    if validate:
        b = check.tree(t,x,v)
        limit = t.errors(x,v)['limit']
        require(b==r['check'] and r['limit']==limit and
                r['accepted']==bool(limit<=base.op.T['raw'] and not b['failed'] and not b['bad']),
                'Independent equilibrium decision')
    return v if r['accepted'] else None

def step(t,v,ref,j,folder,index,chain,parent,run):
    d = len(ref)-1
    x = t.move(t.s[None],t.allocation(t.s[None],v[0]))[0]
    t.s = x[j].copy()
    key,old = warm(t,chain,d,parent)
    start = [('frozen',old)] if old is not None else []
    start.extend([('subtree',base.child(v,j)),('anchor',ref)])
    records = []
    for name,seed in start:
        path = folder/chain/name
        meta = dict(sha256_lf=t.sources,depth=d,index=index,policy=t.artifact,parent=parent,
                    prefix=chain,seed=name,source=key if name=='frozen' else None)
        if run and not (path/'audit.json').exists():
            a,u = solve(t,d,seed,path,meta)
        else:
            a = read(path/'audit.json')
            require({k:a[k] for k in meta}==meta,'Unique prefix and initial iterate')
            u = consume(t,a,seed,path,not run)
        records.append(dict(audit=digest(path/'audit.json'),**{k:a[k] for k in
                    ('artifact','check','limit','error','accepted','seed','inherited') if k in a}))
        if u is not None:
            return u,records
    return None,records


def run(study,index,archive,roles):
    t,ref,draws,_ = build(study,index,'A')
    folder = archive/f'c{index}'
    for name in roles:
        for i,tape in enumerate(draws[name]):
            parent,chain,v = t.origin,'',ref
            t.s = t.center.copy()
            for k,j in enumerate(tape):
                if name=='modal' and i==0 and k in P['checkpoints']:
                    original = t.s.copy()
                    for h in range(8):
                        if h!=j:
                            t.s = original.copy()
                            other,_ = step(t,v,ref,h,folder,index,chain+str(h),parent,True)
                            print('Alternative',index,k,h,other is not None,flush=True)
                    t.s = original
                chain += str(j)
                v,records = step(t,v,ref,j,folder,index,chain,parent,True)
                print('Credit',index,name,i,k+1,records[-1]['seed'],v is not None,flush=True)
                if v is None:
                    break
                parent = records[-1]['artifact']


if __name__=='__main__':
    a = argparse.ArgumentParser()
    a.add_argument('--study',type=Path,required=True)
    a.add_argument('--index',type=int,choices=range(4),required=True)
    a.add_argument('--archive',type=Path,required=True)
    a.add_argument('--group',nargs='+',choices=P['panels'],required=True)
    args = a.parse_args()
    require(not args.archive.resolve().is_relative_to(ROOT),'Restricted storage')
    run(args.study,args.index,args.archive,args.group)
