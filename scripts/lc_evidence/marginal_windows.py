"""Same-history, overlapping observation windows for all predeclared timing experiments."""
import argparse
from pathlib import Path

import numpy as np

from . import marginal_news as mn
from .record import (check_hashes,close,digest,fingerprints,finish,private_directory,read,
                     require,rows)

FILES = [*mn.FILES,Path(__file__).resolve()]
PLAN = dict(experiments=mn.PLAN,seeds=[202612230201,202612230202,202612230203,202612230204],
            generator='PCG64',per_seed=131072,batch=2048,
            rows=dict(production=[37,64],stock=[53,69],futures=[48,68]),
            tail='Count observed or more extreme values in each stated direction. '
            'A joint count requires the same draw in all three overlapping windows. '
            'No pooling of designs, no fitted shocks and no claim of an omnibus p-value.')
METRICS = ['pq','lag','rise','output','ps','qs','now','future','ratio','error_corr']
PAIRS = [('p','q'),('lag','q'),('p','relative'),('q','relative'),
         ('p_s','stock'),('q_s','stock'),('current','spread'),('spread','future'),
         ('spread','current'),('spread','surprise')]
N = PLAN['per_seed']*len(PLAN['seeds'])


def load(folder):
    v = mn.validate_set(read(folder/'audit.json'))
    d = rows(folder/'responses.csv',v['local_sha256']['responses.csv'])
    n = len(v['experiments'])
    require(len(d)==n*69*4,'Missing dates')
    x = np.zeros((n,69,16,4))
    for k,r in enumerate(d):
        i,j = divmod(k,69*4)
        h,s = divmod(j,4)
        require((i,h,s)==tuple(int(r[t]) for t in ('case','t','news')),'Out-of-order impulse')
        x[i,h,:,s] = [float(r['v'+str(t)]) for t in range(16)]
    return v,x


def panels(a):
    require(a.shape==(69,16,4) and abs(a[:,:,3]).max()<1.e-11,'Inactive shock')
    def level(key,start,end):
        j = np.arange(start,end)[:,None]-np.arange(len(a))
        return np.where((j>=0)[:,:,None],a[j,key],0.).reshape(end-start,276)
    def delta(key,start,end):
        return level(key,start,end)-level(key,start-1,end-1)
    q = delta(1,37,64)
    current = delta(0,48,68)
    spread = level(4,48,68)-level(0,48,68)
    future = delta(0,49,69)
    surprise = future-spread
    close(abs(surprise.reshape(20,69,4)-np.eye(69)[49:69,:,None]*a[0,0]).max(),0.,1.e-10)
    t = dict(p=delta(0,37,64),q=q,lag=delta(0,36,63),
             relative=delta(11,37,64)-delta(10,37,64),p_s=delta(0,53,69),
             q_s=delta(1,53,69),stock=delta(2,53,69),current=current,
             spread=spread,future=future,surprise=surprise)
    return {k:(x-x.mean(0))/np.sqrt(len(x)-1) for k,x in t.items()}


def score(s):
    return [s[k] if i<6 else s['chain'][k] for i,k in enumerate(METRICS)]


def compute(inputs):
    def dot(u,v):
        return np.einsum('ij,ij->i',u,v)
    scale = {k:np.sqrt(dot(x,x)) for k,x in inputs.items()}
    out = np.column_stack([scale[i]/scale[j] if k=='ratio' else
                           dot(inputs[i],inputs[j])/(scale[i]*scale[j])
                           for k,(i,j) in zip(METRICS,PAIRS,strict=True)])
    require(np.isfinite(out).all(),'Undefined statistic')
    return out


def targets():
    obs = read(mn.ms.OUT)['market']
    w = obs['stocks']
    return dict(pq=obs['route']['pq'],lag=obs['route']['lag'],rise=obs['rise'],output=obs['output'],
                ps=[min(z['ps'] for z in w.values()),max(z['ps'] for z in w.values())],
                qs=[min(z['qs'] for z in w.values()),max(z['qs'] for z in w.values())],
                **{k:obs['chain'][k] for k in METRICS[6:]})


def tails(x,t):
    u = dict(zip(METRICS,x.T,strict=True))
    good = {k:u[k]>=t[k] for k in METRICS[:4]+['now']}
    good.update(future=u['future']<=t['future'],ratio=u['ratio']<=t['ratio'],
                error_corr=u['error_corr']<=t['error_corr'],
                ps=(u['ps']>=t['ps'][0]) & (u['ps']<=t['ps'][1]),
                qs=(u['qs']>=t['qs'][0]) & (u['qs']<=t['qs'][1]))
    # ps and qs are descriptive data-source ranges, not measurement-error intervals.
    good['price_quantity'] = good['pq'] & good['lag']
    good['composition'] = good['rise'] & good['output']
    good['inventory'] = good['ps'] & good['qs']
    good['contract'] = good['now'] & good['future']
    good['errors'] = good['now'] & good['error_corr']
    good['price_contract'] = good['contract'] & good['price_quantity']
    good['production_contract'] = good['price_contract'] & good['composition']
    good['all'] = good['production_contract'] & good['inventory']
    good['signs'] = (x[:,:4]>0).all(1) & (u['ps']<0) & (u['now']>0)
    return {k:int(np.count_nonzero(a)) for k,a in good.items()}


def sample(p,seed,count,batch):
    require(count>0 and count%batch==0,'Block size')
    rng = np.random.Generator(np.random.PCG64(seed))
    slices = np.cumsum([0]+[len(x) for x in p.values()])
    mat = np.ascontiguousarray(np.vstack(list(p.values())).T)
    out = []
    for _ in range(count//batch):
        signs = 2*rng.integers(0,2,size=(batch,276),dtype=np.int8)-1
        panel = signs.astype(float)@mat
        out.append(compute({k:panel[:,slices[j]:slices[j+1]] for j,k in enumerate(p)}))
    return np.concatenate(out)


def one(a,z,t,idx):
    p = panels(a)
    ref = compute({k:x.reshape(1,-1) for k,x in p.items()})[0]
    close(abs(ref-score(z['score'])).max(),0.,1.e-9)
    history = []
    records = []
    for seed in PLAN['seeds']:
        x = sample(p,seed,PLAN['per_seed'],PLAN['batch'])
        history.append(x)
        records.append(dict(case=idx,seed=seed,**tails(x,t)))
    x = np.vstack(history)
    counts = tails(x,t)
    require(all(counts[k]==sum(r[k] for r in records) for k in counts),'Seed tally')
    return dict(n=len(x),counts=counts,quantiles=np.quantile(x,[.025,.5,.975],axis=0).tolist()),records


def validate(v):
    check_hashes(v,FILES)
    require(v['plan']==PLAN and v['name'] in mn.PLAN['names'] and v['observed']==targets() and
            len(v['cases'])==len(list(mn.cases())) and len(set(PLAN['seeds']))==4,'Plan')
    for item in v['cases']:
        c = item['counts']
        q = np.array(item['quantiles'])
        require(q.shape==(3,len(METRICS)) and (np.diff(q,axis=0)>=0.).all(),'Order')
        require(item['n']==N and all(0<=n<=N for n in c.values()),'Counts')
        require(c['all']<=c['production_contract']<=c['price_contract']<=c['contract']<=
                min(c['now'],c['future']) and c['price_contract']<=c['price_quantity']<=
                min(c['pq'],c['lag']) and c['all']<=c['inventory']<=min(c['ps'],c['qs'])
                and c['production_contract']<=c['composition']<=min(c['rise'],c['output']),'Nested')
    return v


def run(folder,out):
    private_directory(out)
    w,x = load(folder)
    name = w['name']
    results = dict(name=name,plan=PLAN,inputs=digest(folder/'audit.json'),sha256_lf=fingerprints(FILES),
                   observed=targets(),cases=[])
    data = []
    for i,z in enumerate(w['experiments']):
        r,log = one(x[i],z,results['observed'],i)
        results['cases'].append(r)
        data.extend(log)
        if i%11==0 or i==98:
            print(name,i+1,r['counts']['price_contract'],r['counts']['all'],flush=True)
    return finish(out,validate(results),{'seeds.csv':data})


if __name__=='__main__':
    cli = argparse.ArgumentParser()
    for key in ('folder','out'):
        cli.add_argument('--'+key,type=Path,required=True)
    args = cli.parse_args()
    run(args.folder,args.out)
