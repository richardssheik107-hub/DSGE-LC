"""Why do two shocks both induce destocking? Exact sign pairs in the R7 archive."""
import argparse
from pathlib import Path

import numpy as np

from . import conditional_channels as ch
from .record import (VERIFY,check_hashes,close,fingerprints,finish,read,require,
                     private_directory,write_json)

OUT = VERIFY/'lc_evidence_stock_channels_20261220.json'
FILES = [*ch.FILES,ch.OUT,Path(__file__).resolve()]
PLAN = dict(models=['R26','O114','R116'],first=35,stop=63,paths=32,
            innovations=['demand','material'],fields=['spot','q','inv','locked','physical',
            'own','toll','earmarked','client'],epsilon=1.e-12,groups=ch.GROUPS,
            note='Pair current signs at a common inherited state holding the other three fixed. '
                 'Stored decisions only. Positive branch less negative branch in levels. '
                 'The covariance exercise uses all branches, no historical shock inference.')


def pairing(eps,j):
    E = np.asarray(eps)
    require(E.shape==(16,4) and np.all(abs(E)==1) and len(np.unique(E,axis=0))==16
            and j in (0,1),'Sign support')
    ids = {tuple(row):k for k,row in enumerate(E)}
    a = np.where(E[:,j]==1)[0]
    target = E[a].copy()
    target[:,j] = -1
    b = np.array([ids[tuple(row)] for row in target])
    require(len(set(a)|set(b))==16,'Sign pairing')
    return a,b


def pairs(z,eps,j):
    a,b = pairing(eps,j)
    fields = dict(z,locked=z['earmarked']+z['client'])
    data = {}
    diff = {}
    for field in PLAN['fields']:
        x = np.array(fields[field])
        require(x.ndim==3 and x.shape[-1]==16 and np.isfinite(x).all(),'Branch field')
        g = x[...,a]-x[...,b]
        diff[field] = g
        tol = PLAN['epsilon']
        data[field] = dict(mean=float(g.mean()),minimum=float(g.min()),maximum=float(g.max()),
                           positive=int((g>tol).sum()),negative=int((g<-tol).sum()),
                           flat=int((np.abs(g)<=tol).sum()))
        close(float(g.mean()),2*float(np.mean(x*np.asarray(eps)[:,j])),1.e-11)
    for name,k,h in [('q','own','toll'),('physical','inv','locked'),('locked','client','earmarked')]:
        require(abs(diff[name]-diff[k]-diff[h]).max()<1.e-11,'Paired flows')
    return data


def allocation(p,s,i,s0,i0,eps):
    require(s.shape==i.shape==p.shape and s0.shape==i0.shape==s.shape[:2]+(1,) and
            np.all(s>i) and np.all(s0>i0) and min(i.min(),i0.min())>0,'Stock shapes')
    total = np.log(s/s0)
    gap = s-s0
    mult = np.divide(np.log1p(gap/s0),gap,out=1./s.copy(),where=gap!=0)
    free = (i-i0)*mult
    held = (s-i-(s0-i0))*mult
    require(abs(free+held-total).max()<1.e-12,'Stocks')
    scale = float(np.sqrt(np.mean(ch.center(p)**2)*np.mean(ch.center(total)**2)))
    require(scale>0,'Dispersion')
    return {key:ch.parts(p,x,eps,scale) for key,x in [('plant',total),('free',free),('locked',held)]}


def validate(v):
    check_hashes(v,FILES)
    parent = ch.validate(read(ch.OUT))
    require(v['plan']==PLAN and list(v['results'])==PLAN['models'],'Scope')
    for name,r in v['results'].items():
        ref = parent['results'][name]
        require(ref['complete'] and ref['n']==14336 and r['files']==ref['files'] and
                list(r['effects'])==PLAN['innovations'],'Input decisions')
        for group in r['effects'].values():
            require(list(group)==PLAN['fields'],'Fields')
            for g in group.values():
                require(g['minimum']-1.e-12<=g['mean']<=g['maximum']+1.e-12 and
                        np.isfinite([g['minimum'],g['maximum']]).all()
                        and sum(g[k] for k in ['positive','negative','flat'])==7168
                        and min(g[k] for k in ['positive','negative','flat'])>=0,'Pair summary')
                require((g['maximum']>PLAN['epsilon'])==(g['positive']>0) and
                        (g['minimum']<-PLAN['epsilon'])==(g['negative']>0),'Sign counts')
            for name0,a,b in [('q','own','toll'),('physical','inv','locked'),
                              ('locked','client','earmarked')]:
                close(group[name0]['mean'],group[a]['mean']+group[b]['mean'],1.e-11)
        u = r['parts']
        require(list(u)==['plant','free','locked'] and abs(u['plant']['total'])<=1+1.e-11,'Total')
        for x in u.values():
            close(x['total'],sum(x[k] for k in ch.GROUPS),1.e-11)
            require(len(x['by_mask'])==15,'All nonconstant masks')
            close(x['total'],x['history']+sum(x['by_mask']),1.e-11)
        for k in ['total',*ch.GROUPS,'by_mask']:
            require(abs(np.array(u['plant'][k])-u['free'][k]-u['locked'][k]).max()<1.e-11,'Partition')
    return v


def run(e,out):
    private_directory(out)
    ref = ch.ref.validate(read(ch.ref.OUT))['cases']
    prior = ch.validate(read(ch.OUT))['results']
    v = dict(sha256_lf=fingerprints(FILES),plan=PLAN,results={})
    for name,folder in zip(PLAN['models'],ch.ARCHIVE,strict=True):
        path = ch.read_archive(e/folder,ref[name])
        errors = []
        z,before,eps,meta = ch.gather(e,path,name,ref[name],errors)
        require(not errors and meta['complete'] and all(q==prior[name][k] for k,q in meta.items()),
                'Archive failures')
        def old(field):
            return np.array([[path[j,t-1][field] for t in range(35,63)] for j in range(32)])[:,:,None]
        require(np.all(old('spot')==before['spot']),'Previous quote')
        p = np.log(z['spot']/old('spot'))
        parts = allocation(p,z['physical'],z['inv'],old('physical'),old('inv'),eps)
        effects = {k:pairs(z,eps,j) for j,k in enumerate(PLAN['innovations'])}
        v['results'][name] = dict(parts=parts,effects=effects,files=meta['files'])
        print(name,[round(parts['plant'][k],5) for k in ['total',*ch.GROUPS]],flush=True)
    return finish(out,validate(v),{})


if __name__=='__main__':
    cli = argparse.ArgumentParser()
    for key in ['e','out']:
        cli.add_argument('--'+key,type=Path,required=True)
    cli.add_argument('--publish',action='store_true')
    args = cli.parse_args()
    result = run(args.e,args.out)
    if args.publish:
        write_json(OUT,result)
