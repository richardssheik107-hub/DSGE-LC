"""#600. A common calendar boundary for the fraction of reserves outside survey scope."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np

from . import delivery_lag_title as title, delivery_lag_chain as chain
from .record import ROOT, check_hashes, digest, fingerprints, read, require

REG = ROOT/'references/lc_evidence_delivery_lag_calendar_20261226.json'
PUBLIC = ROOT/'docs/validation/lc_evidence_delivery_lag_calendar_20261226.json'
FILES = list(dict.fromkeys([*title.FILES,title.PUBLIC,*chain.FILES,REG,Path(__file__).resolve()]))
lag,flow = title.lag,title.flow


def links(days):
    def number(day):
        y,m = map(int,day.split('-'))
        require(1<=m<=12,'Calendar month')
        return 12*y+m
    d = np.diff([number(day) for day in days])
    require(len(days)>0 and np.all(d>0),'One chronological entry per target')
    return np.r_[False,d==1]


def transition(t,pairs,arm,layer,survey):
    def col(k):
        return np.concatenate([pairs[j][arm]['values'][k] for j in range(8)])
    q = col('output')
    prior = q/np.exp(col('log_output'))
    require(len(q)==8**(layer+1) and min(prior)>0.,'All original branch denominators')
    h = (col('closing')-col('opening'))/prior
    start = (t.m.e/t.m.loss)*col('due')/prior
    end = (t.m.e/t.m.loss)*col('due_next')/prior
    flow.check(h-(q-col('due')-col('ds')-col('loss'))/prior,'Own physical balances',title.EPS)
    flow.check(end-start-col('protected')/prior,'Common carry identity',title.EPS)
    flow.check(h+start-end-col('flexible')/prior,'Flexible stock identity',title.EPS)
    obs = lag.physical.survey(survey,1.-t.m.loss)
    return tuple(map(float,(h.mean(),start.mean(),end.mean(),obs[1])))


def rebuild(base,i,m,edition,reference):
    code = f'i{i}_{m}'
    path = base/'载荷核查572'/code/edition/'audit.json'
    require(path.resolve().is_relative_to(base),'Local archive')
    pin = digest(path)
    note = read(path)
    check_hashes(note,lag.FILES)
    require(lag.projection(note)==reference and note['audit']['accepted']==176,
            'Complete original survey coverage')
    t,get,stamp,_,terms = lag.src.prepare(base,i,m,edition)
    root = base/'前期载荷571'
    sealed,lanes = lag.attest(root,i,m,stamp)
    require(note['lanes']==lanes and stamp['local']==note['local'],'Signed proposal and lane membership')
    panel = lag.score.seq.market.panel(base.parent,edition)
    require(lag.physical.market.observation_data(panel)==note['scored']['market'],'Original observations')
    output = {'544':[],'571':[]}
    for day in lag.DAYS:
        pairs = {}
        layer = lag.physical.market.opening(day)[1]-1
        for k in range(8):
            key,x,v = get(day,k)
            folder = lag.src.prev.path(root,i,m,k%lag.src.LANES)/day/f'pair{k}'
            require(layer==key['layer'] and sealed[day,k]['passed'] and
                    sealed[day,k]['receipt']==digest(folder/'audit.json'),'Sealed candidate')
            row,new = lag.src.prev.load(t,folder,key,False)
            require(row['passed'] and new is not None,'Both independent checks')
            X,V = new
            lag.src.prev.identity(t,x[0][0],X[0][0],terms[day]['response']['nearest']['control'])
            pairs[k] = lag.physical.collect(t,x,v,X,V,layer)
        for code,arm in (('544','544'),('571','558')):
            output[code].append(transition(t,pairs,arm,layer,panel[day]))
    require(digest(path)==pin,'Frozen audit')
    return output


def summarize(entries):
    data = np.asarray(entries,dtype=float)
    require(data.shape==(22,4),'Full 22 targets')
    shared = links(lag.DAYS)
    require(int((~shared).sum())==2,'Only one gap')
    return chain.chain(*data.T,shared)


def portable(q):
    check_hashes(q,FILES)
    previous = read(title.PUBLIC)
    title.portable(previous)
    require(q['id']==read(REG)['id']==600 and set(q)=={'id','groups','sha256_lf'}
            and set(q['groups'])==set(previous['groups']),'Same four policy groups')
    for k,z in q['groups'].items():
        require(set(z)=={'544','571'},'Both source histories')
        for arm,counts in z.items():
            chain.validate(counts,22,2)
            require(counts['direction']['independent']==previous['groups'][k][arm]['mean']['separate'],
                    'Independent direction bound reproduced')


def release(base):
    root = Path(base).resolve()
    require(not root.is_relative_to(ROOT) and root.is_dir(),'Separate signed archive')
    proof = fingerprints(FILES)
    title.portable(read(title.PUBLIC))
    src = read(lag.PUBLIC)
    groups = {}
    for i,m in lag.DESIGNS:
        k = f'i{i}_{m}'
        a,b = [rebuild(root,i,m,e,src['groups'][k]) for e in 'AB']
        require(a==b,'Every flow coordinate identical across source editions')
        groups[k] = {arm:summarize(v) for arm,v in a.items()}
        print('Verified #600',k,file=sys.stderr,flush=True)
    q = dict(id=600,sha256_lf=proof,groups=groups)
    portable(q)
    return q

if __name__=='__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('--base',type=Path)
    cli.add_argument('--check',action='store_true')
    args = cli.parse_args()
    require(args.base or args.check,'Authorized archive or portable check required')
    q = release(args.base) if args.base else read(PUBLIC)
    portable(q)
    if args.check:
        require(q==read(PUBLIC),'Same release')
        print('Verified #600','authorized' if args.base else 'portable')
    else:
        print(json.dumps(q,indent=2,allow_nan=False))
