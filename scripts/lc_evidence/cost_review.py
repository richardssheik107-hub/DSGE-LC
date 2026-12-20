"""Compare the three input calendars against identical dated market restrictions.

This is a linear diagnostic. Report every failed cell. Price serial covariance
and the ordinary first-order correlation do not share their denominator.
"""
import argparse
from collections import Counter
from pathlib import Path

import numpy as np

from . import cost_calendar as cc, prepared_lines as p
from .record import (VERIFY,check_hashes,close,digest,fingerprints,finish,private_directory,
                     read,require,write_json)

OUT = VERIFY/'lc_evidence_cost_review_20261220.json'
FILES = list(dict.fromkeys([*cc.FILES,*p.FILES,p.OUT,Path(__file__).resolve()]))
PLAN = dict(rules=['instant',*cc.PLAN['cost']],clock=p.PLAN['clock'],cases=1152,
            eps=1.e-9,compare=p.DIFF['price'],organize=cc.PLAN['planning'],
            note='First-order only. Normalize serial covariance by output variance. '
                 'Market intervals use the same 27 changes, without interpolating orders.')
KEYS = ['P','K','R','now_Q','lag_Q','auto','now_R','now_K','diagonal','ceiling',
        'plan_sdS','plan_Rplan','plan_miss','plan_lag_gap','sd_q','sd_p','bound_q','bound_p',
        'current_demand','current_cost','current_build','lag_demand','lag_cost','lag_build']


def targets():
    ref = p.la.validate(read(p.la.OUT))
    limits = ref['restriction']['full'][0]
    require([limits['p'],limits['k']]==p.PLAN['coefficient'] and limits['n']==27,'Certificate')
    t, = [s['target'] for s in ref['scenarios'] if [s['px'],s['pt']]==[3,.12]]
    return dict(t,auto=limits['cov']),limits


def archived(e):
    old = cc.sr.validate(read(cc.sr.OUT))
    require(cc.sr.portable(read(e/'建设安排/audit.json'))==old,'Original setup')
    prepared = e/'排产准备/audit.json'
    require(p.validate(read(p.OUT))['prepared_archive']==digest(prepared),'Prepared archive')
    new = cc.sc.validate(read(prepared))
    a = [(r,e/'建设安排'/f'load{i:03}.npy',False) for i,r in enumerate(old['cases'])]
    a.extend((r,e/'排产准备'/f'group{i:03}.npy',True) for i,r in enumerate(new['cases']))
    n = PLAN['cases']
    require(len(a)==n,'Reference count')
    src = e/'成本到达/audit.json'
    data = cc.validate(read(src))
    for i,r in enumerate(data['cases']):
        case = dict(a[i%n][0]['case'])
        case.setdefault('organize',0.)
        require(r['case']==dict(case,material=cc.PLAN['cost'][i//n]),'Mismatched pair')
    b = [(r,e/'成本到达'/f'pair{i:04}.npy',True) for i,r in enumerate(data['cases'])]
    return [a,b[:n],b[n:]],digest(src)


def contributions(x):
    n = x.shape[1]
    P,L,Q = x[:3]
    def center(a):
        return a-a.mean(0)
    q = center(Q)
    extra = {}
    for name,a in [('q',Q),('p',P)]:
        extra['sd_'+name] = float(np.linalg.norm(center(a))/np.sqrt(n-1))
        # Centering cannot increase the norm. Each row is bounded by its L1 norm.
        extra['bound_'+name] = float(np.linalg.norm(abs(a).sum((1,2)))/np.sqrt(n-1))
    for tag,a in [('current',P),('lag',L)]:
        u = center(a)
        r = (u*q).sum((0,1))/(np.linalg.norm(u)*np.linalg.norm(q))
        for k,v in zip(['demand','cost','build'],r,strict=True):
            extra[tag+'_'+k] = float(v)
    return extra


def score(entry,file,positive):
    if 'error' in entry:
        return None,entry['error']
    require(digest(file)==entry['pulse'],'Missing pulse')
    if entry['minimum']<=0:
        return None,'nonpositive support'
    v = p.case_stats(entry,file,positive)
    x,_ = p.replay(np.load(file,allow_pickle=False),entry['case'],PLAN['clock'])
    v.update(contributions(x))
    for tag,k in [('current','now_Q'),('lag','lag_Q')]:
        close(sum(v[tag+'_'+s] for s in ['demand','cost','build']),v[k],1.e-10)
    close(v['P'],v['sd_p']/v['sd_q'],1.e-10)
    return {k:float(v[k]) for k in KEYS},''


def summarize(data,target,lim):
    if not data:
        return dict(n=0)
    def bounds(k):
        x = np.array([v[k] for v in data])
        return [float(x.min()),float(x.max())]
    rng = {k:bounds(k) for k in KEYS}
    cap = rng['ceiling'][1]+lim['p']*lim['price_variance'][1]+lim['k']*lim['capacity_limit']**2
    def inside(v,ks):
        return all(p.distance(v,target,k)<=PLAN['eps'] for k in ks)
    def signs(v):
        return v['now_Q']>0 and v['lag_Q']>0
    return dict(n=len(data),span=rng,both=sum(signs(v) for v in data),
                now=sum(v['now_Q']>0 for v in data),lag=sum(v['lag_Q']>0 for v in data),
                marginal_ops=sum(signs(v) and inside(v,['K','R']) for v in data),
                price=sum(inside(v,PLAN['compare']) for v in data),
                joint=sum(inside(v,p.DIFF['joint']) for v in data),
                max_cov=cap,gap=lim['cov'][0]-cap,
                same_date=sum(v['ceiling']+lim['p']*lim['price_variance'][1]+
                              lim['k']*lim['capacity_limit']**2>=lim['cov'][0] for v in data))


def contrast(rows,ref,t):
    pairs = [(v,w) for v,w in zip(rows,ref,strict=True) if v and w]
    if not pairs:
        return dict(n=0)
    changes = {}
    for k in p.DIFF['joint']:
        z = [p.distance(w,t,k)-p.distance(v,t,k) for v,w in pairs]
        changes[k] = dict(improve=sum(d>PLAN['eps'] for d in z),worse=sum(d< -PLAN['eps'] for d in z),
                          median=float(np.median(z)))
    return dict(n=len(pairs),diff=changes,**{k:dict(Counter(p.paired(v,w,t,p.DIFF[k])
                for v,w in pairs)) for k in ['price','joint']})


def validate(v):
    check_hashes(v,FILES)
    require(v['plan']==PLAN and list(v['summary'])==PLAN['rules'],'Version')
    target,lim = targets()
    for rule,row in v['summary'].items():
        s = row['total']
        require(s['n']+len(row['failed'])==PLAN['cases'] and
                sum(x['n'] for x in row['strength'])==s['n'] and
                sum(x['n'] for x in row['demand'])==s['n'],'Coverage')
        if s['n']:
            close(s['gap']+s['max_cov'],target['auto'][0],1.e-10)
            close(s['max_cov'],s['span']['ceiling'][1]+lim['p']*lim['price_variance'][1]+
                  lim['k']*lim['capacity_limit']**2,1.e-10)
            require(0<=s['joint']<=s['price']<=s['n'] and s['marginal_ops']<=s['both']<=
                    min(s['now'],s['lag']) and 0<=row['nonlinear_fail']<=16*PLAN['cases'],'Counts')
        b = row['paired']
        require(b['n']<=s['n'] and (not b['n'] or
                all(sum(b[k].values())==b['n'] for k in ['price','joint'])),'Matched sample')
    return v

def run(e,out):
    private_directory(out)
    archives,src = archived(e)
    target,lim = targets()
    summary,table = {},[]
    for rule,block in zip(PLAN['rules'],archives,strict=True):
        results,fails = [],[]
        for i,(entry,path,positive) in enumerate(block):
            v,reason = score(entry,path,positive)
            results.append(v)
            if reason:
                fails.append(dict(id=i,error=reason))
            table.append(dict(rule=rule,id=i,reason=reason,**(v or dict.fromkeys(KEYS))))
        if rule=='instant':
            ref = results
        def group(index):
            return summarize([results[i] for i in index if results[i]],target,lim)
        full = group(range(len(results)))
        info = [r[0] for r in block if 'error' not in r[0]]
        summary[rule] = dict(total=full,failed=fails,
            nonlinear_fail=sum(a['raw']['failed'] for a in info),
            nonlinear_checked=len(info)*16,optimizer_true=sum(a['test']['optimizer'] for a in info),
            strength=[group(range(j*288,(j+1)*288)) for j in range(4)],
            demand=[group(i for i,r in enumerate(block) if r[0]['case']['schedule']==k)
                    for k in ['current','three']],paired=contrast(results,ref,target))
        print(rule,len(fails),full.get('both'),full.get('gap'),flush=True)
    v = dict(sha256_lf=fingerprints(FILES),plan=PLAN,summary=summary,source=src)
    return finish(out,validate(v),{'cost.csv':table})


if __name__=='__main__':
    cli = argparse.ArgumentParser()
    for k in ['e','out']:
        cli.add_argument('--'+k,type=Path,required=True)
    cli.add_argument('--publish',action='store_true')
    args = cli.parse_args()
    result = run(args.e,args.out)
    if args.publish:
        write_json(OUT,result)
