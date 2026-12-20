"""Lower limits on volatility dispersion needed to overturn the rounded historical gap.

Allow a covariance matrix per shock date, including the entire prehistory.
Keep each dated response column, centering, sign timing and the calendar fixed.
No evidence that historical demand shocks followed the maximizing pattern.
"""
import argparse
from pathlib import Path

import numpy as np

from . import cost_windows as prior
from .record import (VERIFY,check_hashes,close,digest,fingerprints,finish,private_directory,
                     read,require,write_json)

cf = prior.cf
OUT = VERIFY/'lc_evidence_cost_dispersion_20261220.json'
FILES = [*prior.FILES,prior.OUT,Path(__file__).resolve()]
PLAN = dict(rules=[0,1],dates=[37,64],names=['constant_dates','common','diagonal','matrix'],
            windows={'all':[0,64],'earlier':[0,37],'within':[37,64],'first_year':[37,49],
                     'last_quarter':[61,64]},thresholds=[1,2,4,9,16,25,100],cases=3456,
            note='Minimum upper/lower VARIANCE ratio. Selectable dates may add risk to an '
                 'identity floor. Same response, no autocovariance of dated primitive signals. '
                 'Match of one necessary weighted inequality only. No claim of full feasibility.')


def grams(x):
    p,l,q,k = x[:4]-x[:4].mean(axis=1,keepdims=True)
    def mul(y,z):
        a = np.einsum('tni,tnj->nij',y,z)
        return (a+a.swapaxes(1,2))*.5
    a = mul(l,p+prior.PLAN['lq']*q)-prior.PLAN['pp']*mul(p,p)-prior.PLAN['kk']*mul(k,k)
    return a,mul(q,q)


def limits(h):
    require(h.ndim==3 and h.shape[1:]==(3,3) and np.isfinite(h).all()
            and abs(h-h.swapaxes(1,2)).max()<1.e-13,'Symmetric forms')
    gap = -np.trace(h.sum(0))
    require(gap>0,'A positive gap is required at equal variances')
    total = np.trace(h,axis1=1,axis2=2)
    diag = np.diagonal(h,axis1=1,axis2=2)
    eigen = np.linalg.eigvalsh(h)
    gains = np.column_stack((np.maximum(total,0.),np.maximum(diag,0.).sum(1),
                             np.maximum(eigen,0.).sum(1)))
    require(abs(gap+eigen.sum())<gap*1.e-10 and
            np.min(np.diff(gains,axis=1))>=-gap*1.e-10,'Nested covariance classes')
    def at(z):
        return None if z<=gap*1.e-12 else float(1.+gap/z)
    ans = {}
    for win,(i,j) in PLAN['windows'].items():
        z = gains[i:j].sum(axis=0)
        fixed = np.maximum(np.linalg.eigvalsh(h[i:j].sum(axis=0)),0.).sum()
        require(fixed<=z[2]+gap*1.e-10,'Calendar flexibility')
        ans[win] = dict(zip(PLAN['names'],map(at,[fixed,*z]),strict=True))
    return ans


def witness(a,b,lo,hi,kind,ratio):
    g = a-lo*b
    i,j = PLAN['windows'][hi]
    subset = g[i:j]
    mats = np.tile(np.eye(3),(len(g),1,1))
    if kind=='matrix' or kind=='constant_dates':
        y,v = np.linalg.eigh(subset if kind=='matrix' else subset.sum(0,keepdims=True))
        add = (v*(y>0.)[:,None,:])@v.swapaxes(1,2)
    elif kind=='diagonal':
        add = np.eye(3)[None,:,:]*(np.diagonal(subset,axis1=1,axis2=2)>0.)[:,None,:]
    else:
        require(kind=='common','Risk class')
        add = np.eye(3)[None,:,:]*(np.trace(subset,axis1=1,axis2=2)>0.)[:,None,None]
    mats[i:j] += (ratio-1.)*add
    e = np.linalg.eigvalsh(mats)
    require(e.min()>=1.-1.e-8 and e.max()<=ratio+1.e-8,'Dispersion bounds')
    value = float((mats*a).sum()/(mats*b).sum())
    close(value,lo,1.e-8)
    return value


def summarize(items):
    out = {}
    for win in PLAN['windows']:
        out[win] = {}
        for name in PLAN['names']:
            z = [x[win][name] for x in items]
            v = np.array([n if n is not None else np.inf for n in z])
            index = int(v.argmin())
            out[win][name] = dict(n=len(z),finite=int(np.isfinite(v).sum()),
                ratios=[int(np.sum(v<=k)) for k in PLAN['thresholds']],
                minimum=z[index],argmin=index if np.isfinite(v[index]) else None)
    return out


def validate(v):
    check_hashes(v,FILES)
    require(v['plan']==PLAN and [r['rule'] for r in v['data']]==PLAN['rules'],'Scope')
    baseline = read(prior.OUT)
    for r in v['data']:
        close(r['floor'],baseline['full'][r['rule']]['floor'],1.e-11)
        require(list(r['bounds'])==list(PLAN['windows']),'Windows')
        for name,z in r['bounds'].items():
            require(list(z)==PLAN['names'],'Classes')
            for k,y in z.items():
                require(y['n']==PLAN['cases'] and y['ratios']==sorted(y['ratios']) and
                        len(y['ratios'])==len(PLAN['thresholds']) and
                        0==y['ratios'][0]<=y['ratios'][-1]<=y['finite']<=y['n'],'Thresholds')
                if y['finite']:
                    require(0<=y['argmin']<y['n'] and y['minimum']>1.,'Attainment')
                    close(y['witness'],r['floor'],1.e-8)
                    for n,t in zip(y['ratios'],PLAN['thresholds'],strict=True):
                        require((n>0)==(y['minimum']<=t),'Threshold minimum')
                else:
                    require(y['argmin'] is None and y['minimum'] is None,'Nonattainment')
            a,c,d,m = [z[k]['ratios'] for k in PLAN['names']]
            require(all(x<=y<=f and p<=f for p,x,y,f in zip(a,c,d,m,strict=True)),'Nesting')
        require(r['bounds']['all']['constant_dates']['finite']==0,'Stationary check')
    return v


def run(e,out):
    private_directory(out)
    old = prior.validate(read(prior.OUT))
    archive,sha = cf.cr.archived(e)
    require(cf.cr.validate(read(cf.cr.OUT))['source']==sha,'Inputs')
    samples = []
    for group in archive:
        for r,file,_ in group:
            require(r['minimum']>0 and digest(file)==r['pulse'],'Response')
            x,_ = cf.cr.p.replay(np.load(file,allow_pickle=False),r['case'],PLAN['dates'])
            a,b = grams(x)
            full = cf.forms(x)
            total = full[2]+prior.PLAN['lq']*full[4]-prior.PLAN['pp']*full[0]-prior.PLAN['kk']*full[1]
            require(abs(a.sum(0)-total).max()<1.e-13 and abs(b.sum(0)-full[5]).max()<1.e-13,'Dates')
            samples.append((a,b))
    data,table = [],[]
    for rule in PLAN['rules']:
        lo = old['full'][rule]['floor']
        score = [limits(a-lo*b) for a,b in samples]
        summary = summarize(score)
        for win,choices in summary.items():
            for name,y in choices.items():
                if y['finite']:
                    a,b = samples[y['argmin']]
                    y['witness'] = witness(a,b,lo,win,name,y['minimum'])
        data.append(dict(rule=rule,floor=lo,bounds=summary))
        table.extend(dict(rule=rule,design=i,window=win,**v)
                     for i,z in enumerate(score) for win,v in z.items())
        print(rule,[c['minimum'] for c in summary['all'].values()],flush=True)
    v = dict(plan=PLAN,data=data,sha256_lf=fingerprints(FILES))
    return finish(out,validate(v),{'dispersion.csv':table})


if __name__=='__main__':
    cli = argparse.ArgumentParser()
    for k in ['e','out']:
        cli.add_argument('--'+k,type=Path,required=True)
    cli.add_argument('--publish',action='store_true')
    args = cli.parse_args()
    result = run(args.e,args.out)
    if args.publish:
        write_json(OUT,result)
