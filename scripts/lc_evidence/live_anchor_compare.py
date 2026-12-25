"""#440. Compare market-anchored conditional corrections against published numbers."""
import argparse
from pathlib import Path

import numpy as np

from . import live_dated_signals as s
from .record import (ROOT, VERIFY, read, require, check_hashes, fingerprints,
                     private_directory, finish, write_json)

DOC = ROOT/'references/lc_evidence_live_anchor_compare_20261225.json'
P = read(DOC)
OUT = VERIFY/DOC.name
FILES = [*s.FILES,s.OUT,DOC,Path(__file__).resolve()]
same = s.same
MATCH = [('survey','notice'),('both','notice_price'),('replace_p','both'),
         ('replace_q','both'),('replace_pq','notice_price'),
         ('add_wedges','notice_price'),('add_wedges_carry','carry_lag')]


def publish(g,b):
    z = np.zeros_like(g)
    return {key:np.column_stack(parts) for key,parts in zip(P['controls'],
            [(z,z,z,z),(z,g,z,z),(b,g,z,z),(z,g,z,b),(b,g,z,b)],strict=True)}


def stack(z,g,b,width):
    estimates = publish(g,b)
    survey,_ = s.infer(z,g,b,'survey',width)
    m,_ = s.infer(z,g,b,'both',width)
    estimates.update(survey=survey[:,3:7],both=m[:,3:7])
    y = m[:,3:7].copy()
    y[:,0] += b-m[:,2]
    estimates['replace_p'] = y.copy()
    y[:,1] += g-m[:,0]
    estimates['replace_pq'] = y.copy()
    same(y[:,0],b+m[:,7]-m[:,8])
    same(y[:,1],g+m[:,4]-m[:,0])
    estimates['replace_q'] = m[:,3:7].copy()
    estimates['replace_q'][:,1] = y[:,1]
    estimates['add_wedges'] = y.copy()
    estimates['add_wedges'][:,2:] = 0.
    estimates['add_wedges_carry'] = estimates['add_wedges'].copy()
    estimates['add_wedges_carry'][:,3] = b
    require(set(estimates)==set(P['controls']+P['models']),'Available benchmarks')
    return estimates


def deletions(calendar):
    """Deleting calendar month k also removes growth rates ending in k+1."""
    a = np.flatnonzero(calendar)
    one = ~np.eye(len(a),dtype=bool)
    links = np.unique(np.r_[a,a+1])[:,None]
    close = (links!=a[None,:])&(links!=a[None,:]+1)
    require(min(close.sum(1))>=len(a)-2 and max(close.sum(1))<len(a),'No gap bridging')
    return one,close


def assess(obs,fit,mask):
    y = obs[mask]
    norm = (y**2).sum(0)
    require(norm.min()>0.,'Nonzero comparator')
    loss = {k:(v[mask]-y)**2 for k,v in fit.items()}
    def score(r):
        ratio = r.sum(0)/norm
        return dict(relative=np.sqrt(ratio).tolist(),joint=float(np.sqrt(ratio.mean())))
    compare = {}
    for k,ref in MATCH:
        diff = loss[k]-loss[ref]
        paired = dict(wins=int(((diff/norm).sum(1)<0.).sum()))
        if len(y)>3:
            changes = diff.sum(0)/norm
            paired.update(components=changes.tolist(),mse=float(changes.mean()))
            for label,mat in zip(['one','linked'],deletions(mask),strict=True):
                den = mat@(y*y)
                require(den.min()>0.,'Nontrivial omission')
                delta = ((mat@diff)/den).mean(1)
                paired[label] = [int((delta<0.).sum()),len(delta),float(delta.min()),float(delta.max())]
        compare[k] = paired
    return dict(n=len(y),paired=compare,table={} if len(y)==3 else {k:score(r) for k,r in loss.items()})


def variation(obs,fit,mask):
    y = obs[mask]
    def joint(x):
        return float(np.sqrt((((x[mask]-y)**2).sum(0)/(y*y).sum(0)).mean()))
    return {k:joint(v) for k,v in fit.items()}


def run(study,version):
    r = s.validate(read(s.OUT))
    src = s.inner.validate(read(s.inner.OUT))
    folder = study/'实据校核_20261225'/('内生排产'+version)
    g,b,w,y = s.inputs(study,version)
    results,table = {},[]
    main = s.QUOTES[0]
    for mode in s.inner.P['modes']:
        for d,j in s.inner.P['layers']:
            name = s.inner.table_key(mode,d,j)
            z = s.inner.load(folder,src,mode,d,j)
            primary = stack(z,g,b[main],s.P['sensitivity'][0])
            panels = {k:assess(y[main],primary,w[k]) for k in P['windows']}
            alternatives = [variation(y[q],stack(z,g,b[q],s.P['sensitivity'][0]),w['early'])
                            for q in s.QUOTES[1:]]
            widths = [variation(y[main],stack(z,g,b[main],h),w['early']) for h in s.P['sensitivity']]
            for k in ('both','survey'):
                for t in P['windows'][:-1]:
                    same(panels[t]['table'][k]['relative'],r['cases'][name]['scores'][k][t]['relative'])
            for i,m in enumerate(s.DATES[1:]):
                for k,v in primary.items():
                    table.append(dict(layer=name,month=m,early=int(w['early'][i]),rule=k,
                                     spot=v[i,0],q=v[i,1],stock=v[i,2],basis=v[i,3]))
            results[name] = dict(panels=panels,quotes=alternatives,widths=widths)
    return dict(sha256_lf=fingerprints(FILES),cases=results),table


def validate(r):
    check_hashes(r,FILES)
    prior = s.validate(read(s.OUT))
    require(list(r['cases'])==list(prior['cases']),'Previous decisions')
    for k,c in r['cases'].items():
        require(list(c['panels'])==P['windows'] and len(c['quotes'])==3 and len(c['widths'])==5,
                'Subgroups')
        for panel,n in zip(c['panels'].values(),[22,13,9,15,3],strict=True):
            require(panel['n']==n,'Dates')
            t = panel['table']
            if n==3:
                require(not t and all(list(x)==['wins'] for x in panel['paired'].values()),'Tiny sample')
                continue
            require(set(t)==set(P['controls']+P['models']),'All cases')
            same(t['zero']['joint'],1.)
            for a,b in MATCH:
                q = panel['paired'][a]
                same(q['mse'],np.mean(q['components']))
                same(q['mse'],t[a]['joint']**2-t[b]['joint']**2)
                require(q['one'][1]==n and n<=q['linked'][1]<=2*n and 0<=q['wins']<=n,
                        'Leave one out')
            same(t['add_wedges']['relative'][:2],t['replace_pq']['relative'][:2])
            same(t['add_wedges']['relative'][2:],[1.,1.])
        for key,t in c['panels']['early']['table'].items():
            same(t['joint'],c['widths'][0][key])
        for a,v in zip(c['quotes'],prior['cases'][k]['alternatives']['both'],strict=True):
            same(a['both'],v['joint'])
    return r


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--study',type=Path,required=True)
    p.add_argument('--version',choices=['A','B'],required=True)
    p.add_argument('--dest',type=Path,required=True)
    p.add_argument('--public',action='store_true')
    a = p.parse_args()
    require(not a.dest.resolve().is_relative_to(ROOT),'Private forecasts')
    result,table = run(a.study,a.version)
    validate(result)
    finish(private_directory(a.dest),result,{'mapping.csv':table})
    if a.public:
        write_json(OUT,result)
