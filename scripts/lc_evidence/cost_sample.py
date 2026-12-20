"""Short-window simulation check for the matched arrival calendars.

Only simulation uncertainty is measured. Dates and thresholds are from 54e.
At each history even allow the entire predeclared grid as an oracle.
"""
import argparse
from hashlib import sha256
from pathlib import Path

import numpy as np
from scipy.stats import beta

from . import cost_review as review
from .record import (VERIFY,check_hashes,digest,fingerprints,finish,
                     private_directory,read,require,write_json)

OUT = VERIFY/'lc_evidence_cost_sample_20261220.json'
FILES = [*review.FILES,review.OUT,Path(__file__).resolve()]
PLAN = dict(draws=[512,2048,8192],seed=202612206104,dates=[37,64],probability=.95,
            signs=4,panels=3456,events=['both','correlations','serial','three',
            'four','capacity','ratio','absolute'],checks=[26,114,116,285,1149],
            note='Fixed first-order responses. Same tapes across all designs. A history '
                 'is a hit if any single design satisfies all components of the event. '
                 'Only the final joint event gets a one-sided binomial MC bound. No empirical p-value.')


def signs():
    rng = np.random.default_rng(PLAN['seed'])
    return 2*rng.integers(2,size=(PLAN['draws'][-1],PLAN['dates'][1],4),dtype=np.int8)-1


def matrix(loads):
    # Construct delayed coefficients directly; no call to the prior convolution code.
    start,end = PLAN['dates']
    require(loads.shape==(69,21,4) and np.isfinite(loads).all(),'Impulse file')
    order = [(0,0),(0,1),(1,0),(15,0)]
    mat = np.zeros((4,end-start,end,4))
    for j,(index,lag) in enumerate(order):
        v = loads[:,index,:]
        for i,t in enumerate(range(start-lag,end-lag)):
            mat[j,i,:t+1] = v[t::-1]
            mat[j,i,:t] -= v[t-1::-1]
    # The fourth direction is zero for these real outcomes in the local system.
    require(abs(mat[:,:,:,3]).max()<1.e-12,'Real loading on the collateral shock')
    return (mat-mat.mean(1,keepdims=True)).reshape(4,end-start,-1)


def metrics(p,l,q,k):
    def cross(v,w):
        return np.einsum('ij,ij->i',v,w)
    pp,ll,qq,kk = [cross(v,v) for v in [p,l,q,k]]
    require(min(pp.min(),ll.min(),qq.min())>0,'Degenerate sample')
    return dict(now_Q=cross(p,q)/np.sqrt(pp*qq),lag_Q=cross(l,q)/np.sqrt(ll*qq),
                auto=cross(p,l)/qq,P=np.sqrt(pp/qq),K=np.sqrt(kk/qq),
                Q_sd=np.sqrt(qq/(q.shape[1]-1)))


def gates(v,t,lim):
    positive = (v['now_Q']>0)&(v['lag_Q']>0)
    corr = (v['now_Q']>=t['now_Q'][0])&(v['lag_Q']>=t['lag_Q'][0])
    serial = v['auto']>=t['auto'][0]
    triple = corr&serial
    four = triple&(v['P']>=t['P'][0])
    capacity = four&(v['K']<=lim['capacity_limit'])
    ratio = capacity&(v['P']<=t['P'][1])
    absolute = capacity&(v['Q_sd']>=t['Q_sd'][0])
    return np.stack([positive,corr,serial,triple,four,capacity,ratio,absolute])


def upper(count,n):
    require(0<=count<=n and n>0,'Binomial domain')
    if count==n:
        return 1.
    return float(beta.ppf(PLAN['probability'],count+1,n-count))


def experiment(tapes,mat):
    # Preserve original four-dimensional draws, including the zero collateral loading.
    z = tapes@mat.reshape(-1,mat.shape[-1]).T
    return metrics(*z.reshape(len(tapes),4,mat.shape[1]).transpose(1,0,2))


def profile(hits):
    return {str(n):{k:int(v[:n].sum()) for k,v in zip(PLAN['events'],hits,strict=True)}
            for n in PLAN['draws']}


def validate(v):
    check_hashes(v,FILES)
    require(v['plan']==PLAN and v['tapes']==sha256(signs().tobytes()).hexdigest(),'Version')
    require(v['attempted']==PLAN['panels'] and v['eligible']+len(v['failed'])==v['attempted']
            and v['eligible']>0,'Coverage')
    for table in [v['oracle'],*v['rules'].values()]:
        last = dict.fromkeys(PLAN['events'],0)
        for n in PLAN['draws']:
            r = table[str(n)]
            require(all(last[k]<=r[k]<=n for k in PLAN['events']),'Nested samples')
            require(r['absolute']<=r['capacity']<=r['four']<=r['three']<=r['correlations']<=r['both']
                    and r['three']<=r['serial'] and r['ratio']<=r['capacity'],'Event hierarchy')
            last = r
    n = PLAN['draws'][-1]
    for k,x in v['oracle'][str(n)].items():
        s = [t[str(n)][k] for t in v['rules'].values()]
        require(v['max_per_design'][k]<=max(s)<=x<=sum(s),'Any one case, no mixing')
    require(abs(v['upper']-upper(v['oracle'][str(n)]['capacity'],n))<1.e-12,'MC uncertainty')
    return v

def run(e,out):
    private_directory(out)
    archives,source = review.archived(e)
    old = review.validate(read(review.OUT))
    require(old['source']==source and PLAN['dates']==review.PLAN['clock'],'Same market dates')
    target,lim = review.targets()
    sim = signs()
    tapes = sim.reshape(len(sim),-1).astype(float)
    groups,table,failed,individual = {},[],[],[]
    peak = np.zeros(len(PLAN['events']),dtype=int)
    selected = []
    for rule,designs in zip(review.PLAN['rules'],archives,strict=True):
        hits = np.zeros((len(peak),len(sim)),dtype=bool)
        for i,(entry,path,positive) in enumerate(designs):
            if 'error' in entry or entry['minimum']<=0.:
                failed.append(dict(rule=rule,id=i,reason=entry.get('error','nonpositive support')))
                continue
            require(digest(path)==entry['pulse'],'Archives')
            loads = np.load(path,allow_pickle=False)
            mat = matrix(loads)
            check,_ = review.p.replay(loads,entry['case'],PLAN['dates'])
            ctr = check[:4]-check[:4].mean(1,keepdims=True)
            require(np.max(abs(mat.reshape(4,27,64,4)[:,:,:,:3]-ctr))<1.e-12,'Independent dates')
            v = experiment(tapes,mat)
            event = gates(v,target,lim)
            hits |= event
            peak = np.maximum(peak,np.sum(event,axis=1))
            counts = profile(event)[str(len(sim))]
            table.append(dict(rule=rule,id=i,**counts))
            if i in PLAN['checks']:
                selected.append(dict(rule=rule,id=i,events=profile(event),
                    percentiles={k:np.quantile(x,[.05,.5,.95]).tolist() for k,x in v.items()}))
            # Save triggering histories by index. The signs and full moments are reproducible.
            for j in np.flatnonzero(event[5]):
                individual.append(dict(rule=rule,id=i,draw=int(j),**{k:float(z[j]) for k,z in v.items()}))
            if (i+1)%288==0:
                print(rule,i,int(hits[5].sum()),flush=True)
        groups[rule] = hits
        require(sum(r['rule']==rule for r in table)==old['summary'][rule]['total']['n'],'Eligible cases')
    union = np.logical_or.reduce(list(groups.values()))
    report = dict(sha256_lf=fingerprints(FILES),plan=PLAN,tapes=sha256(sim.tobytes()).hexdigest(),
                  attempted=sum(map(len,archives)),eligible=len(table),failed=failed,selected=selected,
                  max_per_design=dict(zip(PLAN['events'],peak.tolist(),strict=True)),oracle=profile(union),
                  rules={k:profile(v) for k,v in groups.items()},upper=upper(int(union[5].sum()),len(sim)))
    data = {'counts.csv':table}
    if individual:
        data['matches.csv'] = individual
    return finish(out,validate(report),data)


if __name__=='__main__':
    cli = argparse.ArgumentParser()
    for k in ['e','out']:
        cli.add_argument('--'+k,type=Path,required=True)
    cli.add_argument('--publish',action='store_true')
    args = cli.parse_args()
    result = run(args.e,args.out)
    if args.publish:
        write_json(OUT,result)
