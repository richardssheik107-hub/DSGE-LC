"""Fresh paired initial inventories, frozen R7. Every decision includes all conditional successors."""
import argparse
from pathlib import Path
import numpy as np

from . import operations_risk as risk
from .record import (VERIFY,check_hashes,digest,fingerprints,finish,private_directory,
                     read,require,write_json)

OUT = VERIFY/'lc_evidence_operations_start_20261220.json'
FILES = [*risk.FILES,risk.OUT,Path(__file__).resolve()]
PLAN = dict(ratios=[0,.25,.50,1.,1.50],months=69,paths=6,seed=20261221047,
            case=10,policy='R7',sample=34,first_branch_count=16)


def validate(v):
    check_hashes(v,FILES)
    prior = risk.validate(read(risk.OUT))
    require(v['plan']==PLAN and prior['weights']['order7.npz']==v['policy']
            and [g['ratio'] for g in v['groups']]==PLAN['ratios'],'Design or policy')
    for g in v['groups']:
        require(g['impact']['n']==16 and g['paths']['n']==PLAN['months']*PLAN['paths']
                and len(g['path_corr'])==PLAN['paths'] and -1<=g['pooled']<=1
                and 0<g['first_low']<=g['first_high'] and g['stock']>0,'Coverage')
        for t in (g['impact'],g['paths']):
            require(0<=t['failed']<=t['n'] and (t['failed']==0)==(t['first'] is None)
                    and (t['failed']>0 or (t['peak']<=1e-8 and t['settlement']<=1e-12 and
                    min(t['floor'],t['slack'],t['urgency'])>0)),'No silent exclusion')
    return v


def run(folder,out):
    file = folder/'order7.npz'
    identity = digest(file)
    require(identity==read(risk.OUT)['weights'][file.name],'R7 changed')
    m = risk.jets.load(file)
    f = risk.rat.Frozen(m,True)
    n,T = PLAN['paths'],PLAN['months']
    tape = np.random.default_rng(PLAN['seed']).integers(16,size=(n,T))
    groups,entries = [],[]
    for level in PLAN['ratios']:
        seed = m.base.copy()
        seed[18] *= level
        tag = str(level)
        starts = np.tile(seed,(16,1))
        starts[:,:4] += m.eps*np.asarray(m.p.shock_scales)
        initial,seq,obs = [],[],[]
        base = risk.inspect(m,f,starts,tag,-1,initial)
        # Check that scalar evaluation agrees with the batched compression.
        for i,x in enumerate(starts):
            a = f(x)
            require(max(np.max(abs(v[i]-a[k][0])) for k,v in base.items())<1e-12,'Scalar check')
        x = starts[tape[:,0]].copy()
        for t in range(T):
            z = risk.inspect(m,f,x,tag,t,seq)
            obs.append(np.column_stack([np.log(z['spot']),np.log(z['q']),z['inv']/z['q']]))
            if t+1<T:
                x = m.successors(x,z)[np.arange(n),tape[:,t+1]]
        obs = np.array(obs)
        p,q = np.diff(obs[-35:,:,:2],axis=0).T
        r = [float(np.corrcoef(a,b)[0,1]) for a,b in zip(p,q,strict=True)]
        p,q = [a-a.mean(axis=1,keepdims=True) for a in (p,q)]
        item = dict(ratio=level,impact=risk.summarize(initial),paths=risk.summarize(seq),
                 inherited=float(seed[18]),first_low=float(min(base['inv'])),first_high=float(max(base['inv'])),
                 first_ratio=[float(g(base['inv']/base['q'])) for g in (min,max)],
                 stock=float(obs[-35:,:,2].mean()),path_corr=r,
                 pooled=float(np.sum(p*q)/np.linalg.norm(p)/np.linalg.norm(q)))
        entries.extend(initial+seq)
        groups.append(item)
        print(level,item['paths']['failed'],item['paths']['peak'],item['pooled'],flush=True)
    require(digest(file)==identity,'Policy changed')
    rec = validate(dict(sha256_lf=fingerprints(FILES),plan=PLAN,policy=identity,groups=groups))
    return finish(private_directory(out),rec,{'raw.csv':entries,
        'innovations.csv':[dict(path=i,time=t,branch=k) for i,row in enumerate(tape) for t,k in enumerate(row)]})


if __name__=='__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ('folder','out'):
        cli.add_argument('--'+key,type=Path)
    cli.add_argument('--publish',action='store_true')
    opt = cli.parse_args()
    if opt.folder or opt.out:
        require(opt.folder and opt.out,'Need both paths')
        rec = run(opt.folder,opt.out)
        if opt.publish:
            write_json(OUT,rec)
    else:
        require(not opt.publish,'Recompute first')
        rec = validate(read(OUT))
    print(sum(t['paths']['failed'] for t in rec['groups']))
