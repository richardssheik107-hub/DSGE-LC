"""#596. How much of the stock mismatch can a different reservation scope cover?"""
import argparse
import json
from pathlib import Path
import sys

import numpy as np

from . import delivery_lag_diagnosis as original, delivery_lag_ownership as ownership
from .record import ROOT, check_hashes, digest, fingerprints, read, require

REG = ROOT/'references/lc_evidence_delivery_lag_title_20261226.json'
PUBLIC = ROOT/'docs/validation/lc_evidence_delivery_lag_title_20261226.json'
FILES = list(dict.fromkeys([*original.FILES, original.PUBLIC, *ownership.FILES, REG, Path(__file__).resolve()]))
lag, flow = original.lag, original.flow
EPS = read(REG)['tolerance']
MEAN = ('full','client','free','same','separate','opposite','unresolved',
        'unresolved_scheduled','unresolved_flexible')


def possible(low,high,b):
    require(np.isfinite([low,high,b]).all() and low<=high, 'Ordered finite range')
    if b>EPS:
        return high>EPS
    if b< -EPS:
        return low< -EPS
    return low<=EPS and high>=-EPS


def average(q,start,end,r0,r1,due,ds,loss,y,b,tau):
    """Original probabilities. Hold only the mean net exit fixed when substituting y."""
    h = float(np.mean(end-start))
    a,c = float(np.mean(r0)),float(np.mean(r1))
    flexible = h+a-c
    client = h+tau*(a-c)
    wrong = (b>EPS and h< -EPS) or (b< -EPS and h>EPS)
    co = y-b
    exit_mean = float(np.mean(due+ds+loss))
    flow.check(np.mean(q)-exit_mean-h,'Mean output and exit on the original denominator',EPS)
    needed = wrong and ((b>EPS and y-exit_mean< -EPS) or (b< -EPS and y-exit_mean>EPS))
    return dict(full=int(possible(h,h,b)),client=int(possible(client,client,b)),
                free=int(possible(flexible,flexible,b)),same=int(possible(min(h,flexible),max(h,flexible),b)),
                separate=int(possible(h-c,h+a,b)),opposite=int(wrong),unresolved=int(needed),
                unresolved_scheduled=int(needed and np.mean(due+loss)>co+EPS),
                unresolved_flexible=int(needed and np.mean(ds+loss)>co+EPS))


def inspect(t,pairs,arm,layer,survey):
    z,rate = flow.coordinates(pairs,arm,layer)
    def col(k):
        return np.concatenate([pairs[j][arm]['values'][k] for j in range(8)])
    prev = col('output')/np.exp(col('log_output'))
    due,ds,start,end,loss = [col(k)/prev for k in ('due','ds','opening','closing','loss')]
    r0,r1 = t.m.e*due/t.m.loss,t.m.e*col('due_next')/t.m.loss/prev
    flow.check(r1-r0-col('protected')/prev,'Same commitment timing and reservation change',EPS)
    flow.check(end-start-r1+r0-col('flexible')/prev,'Unencumbered balances',EPS)
    obs = lag.physical.survey(survey,rate)
    args = (z[:,0],start,end,r0,r1,due,ds,loss,*map(float,obs[:2]),float(t.m.tau))
    result = ownership.assess(*args)
    ref = flow.day(z,obs[:4])
    require(result['feasible']==ref['production_feasible'] and
            result['full_direction']==ref['fixed_direction_feasible'] and
            result['full_level']==ref['fixed_exit_match'], 'Reproduce each #580 slice')
    return dict(mean=average(*args),fixed=result)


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
            output[code].append(inspect(t,pairs,arm,layer,panel[day]))
    require(digest(path)==pin,'Frozen audit')
    return output


def summarize(entries):
    require(len(entries)==22,'Every original target')
    return {kind:{k:sum(v[kind][k] for v in entries) for k in entries[0][kind]} for kind in ('mean','fixed')}


def validate(s,ref,phys):
    require(set(s)=={'mean','fixed'},'Original and relaxed weights')
    a,b = s['mean'],s['fixed']
    ownership.validate(b,22)
    require(set(a)==set(MEAN) and all(type(v) is int and 0<=v<=22 for v in a.values()) and
            max(a['full'],a['client'],a['free'])<=a['same']<=a['separate'] and
            max(a['unresolved_scheduled'],a['unresolved_flexible'])<=a['unresolved']<=a['opposite']
            and a['full']+a['opposite']<=22 and a['opposite']==phys['opposite_accumulation']
            and a['unresolved']==phys['exit_change_required'] and
            b['feasible']==ref['production_feasible'] and b['full_level']==ref['fixed_exit_match']
            and b['full_direction']==ref['fixed_direction_feasible'],'Original #572 and #580 partitions')


def portable(q):
    check_hashes(q,FILES)
    ref,src = read(original.PUBLIC),read(lag.PUBLIC)
    original.portable(ref)
    require(EPS==flow.EPS==lag.physical.EPS and q['id']==read(REG)['id']==596
            and set(q)=={'id','groups','sha256_lf'} and set(q['groups'])==set(ref['groups']),
            'Same policy and thresholds')
    for k,z in q['groups'].items():
        require(set(z)=={'544','571'},'Two histories')
        for label,v in z.items():
            validate(v,ref['groups'][k]['envelope'][label],
                     src['groups'][k]['physical']['diagnostics']['net_exit'][label])


def release(base):
    root = Path(base).resolve()
    require(not root.is_relative_to(ROOT) and root.is_dir(),'Separate signed archive')
    proof = fingerprints(FILES)
    original.portable(read(original.PUBLIC))
    src = read(lag.PUBLIC)
    groups = {}
    for i,m in lag.DESIGNS:
        k = f'i{i}_{m}'
        a,b = [rebuild(root,i,m,e,src['groups'][k]) for e in 'AB']
        require(a==b,'Every assessment reproduced across source editions')
        groups[k] = {arm:summarize(v) for arm,v in a.items()}
        print('Verified #596',k,file=sys.stderr,flush=True)
    q = dict(id=596,sha256_lf=proof,groups=groups)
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
        print('Verified #596','authorized' if args.base else 'portable')
    else:
        print(json.dumps(q,indent=2,allow_nan=False))
