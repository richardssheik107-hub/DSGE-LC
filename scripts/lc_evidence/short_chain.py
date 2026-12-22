"""How much information do 20 dated triplets provide? Fixed, matched local experiments."""
import argparse
from pathlib import Path

import numpy as np

from . import lag_invoice as lag
from .record import (VERIFY, check_hashes, close, digest, fingerprints, finish, private_directory,
                     read, require, write_json)

OUT = VERIFY/'lc_evidence_short_chain_20261222.json'
FILES = [*lag.FILES,lag.OUT,Path(__file__).resolve()]
PLAN = dict(seed=202612228401,paths=16384,months=69,block=512,dates=[48,67],moments='real_close',
            note='All 21 fixed settlement x stock rules. Same 4 signs and dates. '
                 'Descriptive simulation frequencies at the observed points, not p-values. '
                 'No estimation or policy choice. No shocks inferred from the historical sample.')


def build(a):
    # Map each sign history to current change, basis and next change, respectively.
    j = np.arange(48,68)[:,None]-np.arange(69)
    def u(k,idx):
        return np.where((k>=0)[:,:,None],a[k,idx],0.)
    x = u(j,0)
    return np.stack([x-u(j-1,0),u(j,4)-x,u(j+1,0)-x]).reshape(60,-1)


def measure(batch):
    x,h,y = (batch-batch.mean(axis=2,keepdims=True)).transpose(1,0,2)
    def norm(z):
        return np.linalg.norm(z,axis=1)
    def corr(u,v):
        return (u*v).sum(1)/(norm(u)*norm(v))
    vals = dict(now=corr(x,h),future=corr(h,y),serial=corr(x,y),ratio=norm(h)/norm(x),
                surprise=norm(y-h)/np.sqrt(19),spread=norm(h)/np.sqrt(19))
    require(all(np.isfinite(v).all() for v in vals.values()),'Nonfinite sample')
    return vals


def experiment(a,signs,actual):
    mat = build(a)
    chunks = []
    for block in np.split(signs,PLAN['paths']//PLAN['block']):
        sample = (block.reshape(len(block),-1)@mat.T).reshape(-1,3,20)
        chunks.append(measure(sample))
    v = {k:np.concatenate([s[k] for s in chunks]) for k in chunks[0]}
    # The full forecast innovation is in the leading spot row, not a fitted residual.
    innovation = signs[:,49:69]@a[0,0]
    close(float(np.max(abs(np.std(innovation,axis=1,ddof=1)-v['surprise']))),0.,1e-10)
    now = v['now']>=actual['now']
    future = v['future']<=actual['future']
    counts = {k:int(mask.sum()) for k,mask in dict(now=now,future=future,joint=now&future,
              surprise=v['surprise']>=actual['surprise'],spread=v['spread']>=actual['spread']).items()}
    quantile = {k:np.quantile(s,[0,.025,.5,.975,1]).tolist() for k,s in v.items()}
    return counts,quantile


def validate(v):
    check_hashes(v,FILES)
    require(v['plan']==PLAN and len(v['cases'])==21,'Design')
    require(v['market']==read(lag.cr.OUT)['market'][PLAN['moments']],'History')
    ref = read(lag.OUT)['results']
    for row,prior in zip(v['cases'],ref,strict=True):
        require(row['rule']==prior['rule'] and row['adjust']==prior['adjust'] and
                row['sha']==prior['sha'] and prior['support'],'Policy')
        n = row['count']
        require(0<=n['joint']<=min(n['now'],n['future']) and
                all(0<=m<=PLAN['paths'] for m in n.values()),'Simulated counts')
        for k,q in row['quantile'].items():
            require(q==sorted(q) and len(q)==5,'Quantile')
            if k in ('now','future','serial'):
                require(-1<=q[0]<=q[-1]<=1,'Correlation')
        require(row['quantile']['surprise'][-1] <=
                .5*prior['chain']['error_width']*np.sqrt(20/19)+1.e-10,'Variance bound')
    return v


def run(source,out):
    private_directory(out)
    ref = lag.validate(read(lag.OUT))
    actual = lag.cr.validate(read(lag.cr.OUT))['market'][PLAN['moments']]
    signs = np.random.default_rng(PLAN['seed']).integers(2,size=(PLAN['paths'],69,4))*2.-1.
    v = dict(sha256_lf=fingerprints(FILES),market=actual,plan=PLAN,cases=[])
    np.save(out/'signs.npy',signs,allow_pickle=False)
    v['signs_sha256'] = digest(out/'signs.npy')
    table = []
    for r in ref['results']:
        path = source/f"{r['rule']}_{r['adjust']}.npy"
        require(digest(path)==r['sha'],'Pulse')
        a = np.load(path,allow_pickle=False)
        counts,quantile = experiment(a,signs,actual)
        case = dict(rule=r['rule'],adjust=r['adjust'],sha=r['sha'])
        table.append(dict(**case,**counts))
        v['cases'].append(dict(**case,count=counts,quantile=quantile))
    return finish(out,validate(v),{'counts.csv':table})


if __name__=='__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('--source',type=Path,required=True)
    cli.add_argument('--out',type=Path,required=True)
    cli.add_argument('--publish',action='store_true')
    args = cli.parse_args()
    out = run(args.source,args.out)
    if args.publish:
        write_json(OUT,out)
