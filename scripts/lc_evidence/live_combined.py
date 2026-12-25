"""#415. Re-plan with the #400 responsive quantity boundary and E35 feasibility jointly."""
import argparse
from pathlib import Path
from types import MethodType

import numpy as np

from . import live_credit as credit,live_combined_verify as check,live_leaf_report as end
from .record import ROOT,read,digest,require,private_directory,write_json,fingerprints,check_hashes

base = credit.base
DOC = ROOT/'references/lc_evidence_live_combined_20261225.json'
P = read(DOC)
FILES = list(dict.fromkeys([*credit.FILES,*end.FILES,*check.FILES,DOC,Path(__file__).resolve()]))


def build(study,index,version):
    t,_,draws,info = credit.build(study,index,version)
    require(index in P['cases'] and list(draws)==P['roles'] and P['checkpoints']==credit.P['checkpoints'],
            'Original tapes and targets')
    home = study/'实据校核_20261225'
    root = home/'末期调整A'/f'{t.mode}_worker'/'d3'
    r = read(root/'audit.json')
    check_hashes(r,end.branch.FILES)
    prev = read(home/f'末期复验{version}'/f'{t.mode}_worker_3.json')
    check_hashes(prev,end.FILES)
    require(prev['passed'] and prev['original']==t.origin and prev['source']==t.artifact and
            prev['audit']==digest(root/'audit.json') and
            prev['artifact']==r['artifact']==digest(root/'solution.npz'),'Verified revised anchor')
    # credit.residual calls this inner residual at every node. At the leaf
    # the D cap is applied after the #400 marginal projection. Interior
    # equations still call credit.equations through the original bound method.
    t.original_residual = t.inner
    t.inner = MethodType(end.branch.conditional,t)
    t.sources,t.origin = fingerprints(FILES),prev['artifact']
    with np.load(root/'solution.npz',allow_pickle=False) as ar:
        x,v = [[ar[f'{p}{i}'] for i in range(4)] for p in ('x','v')]
    for a,b in zip(x,t.state(v),strict=True):
        np.testing.assert_allclose(a,b,atol=1.e-11,rtol=0)
    baseline = check.tree(t,x,v)
    require(not baseline['bad'] and not baseline['failed'] and
            t.errors(x,v)['limit']<=base.op.T['raw'],'Reassessed revised anchor')
    return t,v,draws,info


def recover(t,path,meta,full):
    r = read(path/'audit.json')
    require({k:r[k] for k in meta}==meta,'Attempt origin')
    if 'artifact' not in r:
        require(r['error'] and not r['accepted'],'Missing witness')
        return r,None
    require(digest(path/'solution.npz')==r['artifact'],'Unchanged tree')
    with np.load(path/'solution.npz',allow_pickle=False) as a:
        v = [a[f'v{j}'] for j in range(4)]
        np.testing.assert_allclose(a['x0'][0],t.s,rtol=0,atol=1.e-11)
        if full:
            x = t.state(v)
            for j,s in enumerate(x):
                np.testing.assert_allclose(a[f'x{j}'],s,rtol=0,atol=1.e-11)
            b = check.tree(t,x,v)
            e = t.errors(x,v)['limit']
            require(b==r['check'] and e==r['limit'] and
                    r['accepted']==bool(e<=base.op.T['raw'] and not b['failed'] and not b['bad']),
                    'Archived decision')
    return r,v if r['accepted'] else None


def solve(t,path,meta,seed):
    private_directory(path)
    r = dict(**meta,accepted=False)
    try:
        with np.errstate(all='raise',under='ignore'):
            x,v = t.correct(3,seed)
            e = t.errors(x,v)['limit']
            b = check.tree(t,x,v)
        f = path/'solution.npz'
        with f.open('xb') as fd:
            np.savez_compressed(fd,**{k+str(i):s for k,w in [('x',x),('v',v)] for i,s in enumerate(w)})
        r.update(artifact=digest(f),check=b,limit=e,
                 accepted=bool(e<=base.op.T['raw'] and not b['failed'] and not b['bad']))
    except (ArithmeticError,RuntimeWarning,AssertionError,ValueError,np.linalg.LinAlgError) as exc:
        r.update(error=type(exc).__name__,message=str(exc)[:180])
    r['trace'] = t.trace
    write_json(path/'audit.json',r)
    return r,v if r['accepted'] else None


def step(t,v,ref,j,folder,index,chain,parent,run):
    x = t.move(t.s[None],t.allocation(t.s[None],v[0]))[0]
    t.s = x[j].copy()
    records = []
    for name,seed in [('subtree',base.child(v,j)),('anchor',ref)]:
        path = folder/chain/name
        meta = dict(sha256_lf=t.sources,index=index,policy=t.artifact,parent=parent,
                    prefix=chain,seed=name,anchor=t.origin,depth=3)
        if run and not (path/'audit.json').exists():
            a,u = solve(t,path,meta,seed)
        else:
            a,u = recover(t,path,meta,not run)
        records.append(dict(audit=digest(path/'audit.json'),**{k:a[k] for k in
                    ('artifact','check','limit','error','accepted','seed') if k in a}))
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
                print('Combined',index,name,i,k+1,records[-1]['seed'],v is not None,flush=True)
                if v is None:
                    break
                parent = records[-1]['artifact']


if __name__=='__main__':
    a = argparse.ArgumentParser()
    a.add_argument('--study',type=Path,required=True)
    a.add_argument('--index',type=int,choices=P["cases"],required=True)
    a.add_argument('--archive',type=Path,required=True)
    a.add_argument('--group',nargs='+',choices=P['roles'],required=True)
    args = a.parse_args()
    require(not args.archive.resolve().is_relative_to(ROOT),'Restricted storage')
    run(args.study,args.index,args.archive,args.group)
