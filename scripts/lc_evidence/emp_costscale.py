"""Isolated local scale stress using pre-comparison input quotes, never observed P."""
import argparse
from dataclasses import replace
from pathlib import Path
from types import FunctionType,SimpleNamespace

import numpy as np

from . import emp216_source as source
from .record import (ROOT,VERIFY,check_hashes,fingerprints,finish,months,
                     private_directory,read,require,write_json)

S = source.e.S
s = S.sp
DOC = ROOT/'references/lc_evidence_emp_costscale_20261225.json'
OUT = VERIFY/DOC.name
PLAN = read(DOC)
FILES = list(dict.fromkeys([*source.FILES,source.OUT,DOC,Path(__file__).resolve()]))


def scales(root):
    data = [r for r in S.cal.source(root,'inputs') if r['month']>=PLAN['period'][0]]
    require([r['month'] for r in data]==months(*PLAN['period'])+months(*PLAN['followup']),
            '35 contiguous levels')
    n = len(months(*PLAN['period']))
    a,b,c,d = S.cal.positive([[r[k] for k in
            ('cost_spodumene_cny_t','cost_lepidolite_cny_t','sc6_cny_t','cpi')] for r in data]).T
    w,q = s.anchor.PLAN['shares'][:2]
    prices = dict(composite=(a*w+b*q)/(w+q),spodumene=a,mica=b,sc6=c)
    p = s.Local(0).p
    require(p.shock_persistence[1]==.75 and p.shock_scales[1]==.01,'Original scale')
    values = {'original':dict(sigma=.01)}
    trail = []
    for k,v in prices.items():
        z = np.log(v/d)
        u = z[1:]-.75*z[:-1]
        train = u[:n-1]
        constant = train.mean()
        delta = u-constant
        sigma = float(train.std(ddof=1))
        require(len(train)==17 and len(u[n-1:])==17 and sigma>0.,'Training and review')
        values[k] = dict(sigma=sigma,minimum=float(np.ptp(train)*.5),
                         outside_base=int((abs(delta[:n-1])>.01).sum()),
                         outside_scenario=int((abs(delta[:n-1])>sigma).sum()),
                         later_outside=int((abs(delta[n-1:])>sigma).sum()),
                         later_rms=float(np.sqrt(np.mean(delta[n-1:]**2))))
        trail.extend(dict(field=k,month=r['month'],train=int(j<n-1),innovation=float(delta[j]))
                     for j,r in enumerate(data[1:]))
    return values,trail


class Stress(s.Local):
    def __init__(self,index,name,sigma):
        def empirical(case):
            m = s.anchor.Empirical(s.anchor.spec(name))
            M = m.base_model
            raw = list(M.p.shock_scales)
            raw[1] = sigma
            M.p = replace(M.p,shock_scales=tuple(raw))
            M.p.validate()
            return m
        prior = s.Local.__init__
        scope = dict(prior.__globals__,anchor=SimpleNamespace(Empirical=empirical,spec=s.anchor.spec))
        FunctionType(prior.__code__,scope)(self,index)
        require(self.p.shock_scales[1]==sigma and abs(self.shock[1,1]*self.scale[1]-sigma)<1.e-14,
                'Cost injection')


def solve(i,name,sigma):
    m = Stress(i,name,sigma)
    sol,info = m.select()
    g,audit = s.screens(m,sol)
    W = g[5]@m.shock
    A = abs(W).sum()
    support = m.signs@W
    require(abs(A-support.max())+abs(A+support.min())<1.e-12,'Support')
    band = sigma/(1.-m.p.shock_persistence[1])
    floor = np.min(1.+m.expo*np.expm1(-band))
    require(np.array_equal(m.signs[:,:4],np.repeat(m.eps,len(m.extra),axis=0)),
            'Kernel unchanged')
    return dict(bound=float(A),price_sd=float(np.linalg.norm(W)),
                cost_loading=float(W[1]),remaining=float(A-abs(W[1])),
                production_loading=float(g[4]@m.shock[:,1]),
                base_case=info['case'],original=audit['original'],price_gate=info['portfolio_error'],
                success=info['portfolio_success'],margin=info['margin'],branches=len(support),
                min_input_multiplier=float(floor),active=bool(floor>0),positions=info['holdings'])


def compare(root,join):
    exposures = {}
    for key in source.PLAN['views']:
        for (rank,q),_,p,w,x,y in source.prices(root,join,key):
            if rank==10:
                for label,obs,spot in [('original',p,x),('wind',w,y)]:
                    v = obs[:,0]-spot[:-1]
                    exposures[key,q,label] = v
                    if key=='prior':
                        exposures['to_sep25',q,label] = v[:16]
    return exposures


def run(root,join,out):
    private_directory(out)
    settings,trail = scales(root)
    results,comparisons = [],[]
    for name in PLAN['scenarios']:
        for field in PLAN['sources']:
            sigma = settings[field]['sigma']
            for i in PLAN['cases']:
                meta = dict(incidence=name,field=field,index=i,sigma=sigma)
                try:
                    result = solve(i,name,sigma)
                except (ValueError,AssertionError,np.linalg.LinAlgError,RuntimeError,FloatingPointError) as exc:
                    results.append(dict(meta,valid=False,reason=str(exc)[:300],failure=type(exc).__name__))
                    print('failed',meta,str(exc)[:100],flush=True)
                    continue
                results.append(dict(meta,valid=True,**result))
                print(name,field,i,sigma,result['bound'],result['min_input_multiplier'],flush=True)
    # Do not open the market table until all local scenarios have been solved.
    check = compare(root,join)
    for r in results:
        if not r['valid']:
            continue
        for (period,quote,label),v in check.items():
            bound = r['bound']
            comparisons.append(dict(incidence=r['incidence'],field=r['field'],index=r['index'],
                          period=period,quote=quote,spot=label,n=len(v),outside=int((abs(v)>bound).sum()),
                          bound=bound,min_half_range=float(np.ptp(v)*.5),
                          min_ratio=float(np.ptp(v)*.5/bound)))
    summaries = []
    for name in PLAN['scenarios']:
        for field in PLAN['sources']:
            group = [r for r in results if r['field']==field and r['incidence']==name and r['valid']]
            selected = [a for a in comparisons if a['field']==field and a['incidence']==name]
            best = dict(incidence=name,field=field,valid=len(group))
            if group:
                best.update(min_multiplier=min(t['min_input_multiplier'] for t in group),
                            maximum=max(t['bound'] for t in group),
                            min_all=min(x['min_ratio'] for x in selected),
                            original={key:min(x['outside'] for x in selected if x['period']==key
                             and x['spot']=='original' and x['quote']=='close')
                             for key in ('prior','extended','to_sep25')})
            summaries.append(best)
    report = dict(plan=PLAN,sha256_lf=fingerprints(FILES),settings=settings,solutions=results,
                  comparison=summaries,estimation=False,nonlinear=False,
                  failures=sum(not r['valid'] for r in results))
    return finish(out,report,{'comparison.csv':comparisons,'scales.csv':trail})


def validate(v):
    check_hashes(v,FILES)
    require(v['plan']==PLAN and not v['estimation'] and not v['nonlinear']
            and v['failures']==sum(not a['valid'] for a in v['solutions'])
            and len(v['solutions'])==40 and len(v['comparison'])==10,'Study')
    for r in v['solutions']:
        if r['valid']:
            require(r['original']<1.e-8 and r['price_gate']<1.e-7 and r['margin']>0 and
                    r['active']==(r['min_input_multiplier']>0) and
                    abs(r['cost_loading'])<=r['bound']+1.e-12 and
                    r['sigma']==v['settings'][r['field']]['sigma'],'Local solution')
        else:
            require(r['failure'] and r['reason'],'Failure')
    return v


if __name__=='__main__':
    p = argparse.ArgumentParser()
    for k in ('root','join','out'):
        p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--publish',action='store_true')
    a = p.parse_args()
    v = validate(run(a.root,a.join,a.out))
    if a.publish:
        write_json(OUT,v)
    else:
        require(v==read(OUT),'Reproduction')
