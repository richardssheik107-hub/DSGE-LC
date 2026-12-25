"""Euler accounting for the release of free and encumbered product, including the leaf."""
import argparse
from pathlib import Path
import numpy as np

from . import live_opening_report as report
from .record import (ROOT,VERIFY,read,check_hashes,digest,write_json,fingerprints,require,private_directory)

DOC = ROOT/'references/lc_evidence_live_release_20261225.json'
OUT = VERIFY/DOC.name
P = read(DOC)
T = P['tolerance']
op = report.op
FILES = list(dict.fromkeys([*report.FILES,report.OUT,DOC,Path(__file__).resolve()]))


def expectation(M,value):
    require(M.min()>0 and M.shape==(len(value)//8,8),'Producer SDF')
    return (M*value.reshape(-1,8)).mean(1)


def iterate(costs,discounts,leaf):
    n = len(leaf)
    require(n==8**len(costs) and len(costs)==len(discounts),'Terminal size')
    result = [np.column_stack([np.zeros((n,len(P['terms'])-1)),leaf])]
    for cash,m in zip(reversed(costs),reversed(discounts),strict=True):
        nxt = result[-1].reshape(len(m),8,-1)
        x = np.einsum('ij,ijk->ik',m,nxt)/8.
        x[:,:-1] += cash
        result.append(x)
    return result[::-1]


def carry(t,x,v):
    d,m = len(v)-1,t.m
    p = m.p
    q0,price = m.c0.q,m.c0.spot
    denom = q0*m.kI
    require(abs(denom-4*price)<1e-11,'Reference marginal cost')
    z = [t.allocation(a,u) for a,u in zip(x,v,strict=True)]
    free = [(a[:,18]-b['inv'])/q0 for a,b in zip(x,z,strict=True)]
    protected = [b['physical']-b['inv'] for b in z]
    gross = [(a[:,18]+m.e*a[:,19]/p.inventory_survival-b['physical'])/q0
             for a,b in zip(x,z,strict=True)]
    for j in range(d):
        np.testing.assert_allclose(np.repeat(protected[j],8),
                    m.e*x[j+1][:,19]/p.inventory_survival,rtol=0,atol=1e-11)
    parts,discounts = [],[]
    survival = p.inventory_survival
    error = 0.
    for j in range(d):
        a,b = z[j],z[j+1]
        M = p.beta*(a['consumption'][:,1,None]/b['consumption'][:,1].reshape(-1,8))**p.gamma[1]
        expected = expectation(M,b['spot'])
        F = a['forward']
        raw = op.gate.floor.opportunity(t,x,v,j,0,len(v[j]),a)
        zeros = abs(a['inv'])<=T
        dual = np.where(zeros,raw,0.)
        require(raw.min()>=-T and abs(raw*a['inv']).max()<=T and abs(raw-dual).max()<=T,
                'Inventory complementarity')
        cost = np.column_stack((a['spot']-F,(1.-survival*M.mean(1))*F,
              -survival*(expected-F*M.mean(1)),np.full(len(F),p.storage_linear),
              p.storage_quadratic*a['inv'],-m.share*a['U'],
              -survival*(1-m.share)*expectation(M,b['U']),-dual))/denom
        if t.mode=='free':
            require(abs(cost[:,2]).max()<=T,'Producer futures pricing')
        error = max(error,float(abs(cost.sum(1)+expectation(M,free[j+1])-free[j]).max()))
        parts.append(cost)
        discounts.append(M)
    sums = iterate(parts,discounts,free[-1])
    co = np.zeros(len(P['terms']))
    layers = []
    for j,(a,s) in enumerate(zip(z,sums,strict=True)):
        # Independent state-price sum; pathwise consumption ratios telescope.
        pv = (p.beta/8.)**j*(z[0]['consumption'][0,1]/a['consumption'][:,1])**p.gamma[1]
        if j<d:
            co[:-1] += pv@parts[j]
        else:
            co[-1] = pv@free[j]
        error = max(error,float(abs(s.sum(1)-free[j]).max()))
        layers.append(dict(n=len(s),release=float(free[j].mean()),physical=float(gross[j].mean()),
                     reserve=float((gross[j]-free[j]).mean()),zero=int((abs(a['inv'])<=T).sum()),
                     hurry=int((a['hurry']>T).sum()),sell=int((free[j]>T).sum()),
                     marginal=float(pv.sum()),terms=s.mean(0).tolist()))
    error = max(error,float(abs(co-sums[0][0]).max()))
    require(error<=T and abs(gross[0][0]-t.opening+z[0]['physical'][0]/q0)<T,'Stock identity')
    return dict(layers=layers,root=co.tolist(),max_error=error)


def one(study,version,run):
    d,mode,term = (run[k] for k in ('depth','mode','term'))
    t,v = op.build(study,version,mode,term,d)
    require(t.origin==run['original'] and t.artifact==run['source'],'Archive reference')
    out = [dict(tag='low',witness=t.origin,opening=t.opening,**carry(t,t.state(v),v))]
    for i,r in enumerate(run['trials']):
        if not r['accepted'] or r['tag']=='intermediate':
            continue
        folder = study/'实据校核_20261225'/'期初B'/mode/term/f'd{d}'/f'r{i:03}'
        info = read(folder/'audit.json')
        check_hashes(info,op.FILES)
        file = folder/'solution.npz'
        require(info['passed'] and r['source']==digest(folder/'audit.json') and
                r['solution']==info['artifact']==digest(file) and info['opening']==r['opening'],
                'Frozen target')
        t.opening = r['opening']
        with np.load(file,allow_pickle=False) as ar:
            v = [ar[f'v{j}'] for j in range(d+1)]
            x = t.state(v)
            for j,s in enumerate(x):
                np.testing.assert_allclose(s,ar[f'x{j}'],atol=1e-11,rtol=0)
        out.append(dict(tag=r['tag'],witness=r['solution'],opening=t.opening,**carry(t,x,v)))
    return dict(mode=mode,term=term,depth=d,records=out,
                omitted=op.P['cases'][run['reached']:])

def validate(obj):
    check_hashes(obj,FILES)
    ref = report.validate(read(report.OUT))
    for a,b in zip(obj['runs'],ref['runs'],strict=True):
        require(all(a[k]==b[k] for k in ('mode','term','depth')) and
                [c['tag'] for c in a['records']]+a['omitted']==['low',*op.P['cases']] and
                len(a['records'])==b['reached']+1,'Registered set')
        originals = [b['original']]+[r['solution'] for r in b['trials']
                                        if r['accepted'] and r['tag']!='intermediate']
        for r,source in zip(a['records'],originals,strict=True):
            require(r['max_error']<=T and r['witness']==source and len(r['layers'])==a['depth']+1,
                    'Frozen tree')
            np.testing.assert_allclose(r['root'],r['layers'][0]['terms'],rtol=0.,atol=T)
            for j,l in enumerate(r['layers']):
                require(l['n']==8**j and len(l['terms'])==len(P['terms']) and
                        abs(sum(l['terms'])-l['release'])<=T and
                        abs(l['release']+l['reserve']-l['physical'])<=T and
                        all(v>=-T for v in l['terms'][3:5]) and all(v<=T for v in l['terms'][5:8]),
                        'Marginal decomposition')
    return obj


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--study',type=Path,required=True)
    p.add_argument('--version',choices=['A','B'],required=True)
    p.add_argument('--dest',type=Path,required=True)
    p.add_argument('--public',action='store_true')
    a = p.parse_args()
    private_directory(a.dest)
    ref = report.validate(read(report.OUT))
    r = validate(dict(sha256_lf=fingerprints(FILES),terms=P['terms'],
                      runs=[one(a.study,a.version,b) for b in ref['runs']]))
    write_json(a.dest/'audit.json',r)
    if a.public:
        write_json(OUT,r)
