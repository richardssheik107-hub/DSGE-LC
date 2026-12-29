"""#755. Necessary sibling restrictions for a production plan and one realization."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from . import (dispatch_execution_clock as prior, dispatch_defer_inputs as archive,
               dispatch_headroom_release as headroom, dispatch_forward_orders as orders)
from .record import ROOT, VERIFY, fingerprints, read, require, write_json


REG = ROOT/'references/lc_evidence_dispatch_plan_support_20261229.json'
PUBLIC = VERIFY/REG.name
FILES = list(dict.fromkeys([*prior.FILES, prior.PUBLIC, *headroom.FILES, headroom.PUBLIC,
                            *orders.FILES, *archive.FILES, REG, Path(__file__).resolve()]))
DAYS = tuple(prior.DAYS)
MODES = ('base','slots','ore','both')
GROUPS = dict(all=22, early=8, joint=6)
EVENTS = ('2025-03','2025-08','2025-09','2026-03')
EPS = 1.e-10


def signature():
    return sha256(json.dumps(fingerprints(FILES), sort_keys=True).encode()).hexdigest()


def close(a,b,tol=EPS):
    np.testing.assert_allclose(a,b,atol=tol,rtol=0.)


def support(w, low, high, observed):
    """Sharp interval projection within the relaxed sibling box.

    p is the common prior production in survey tonnes. With realized child s,
    set q_s in [q-, q+] intersected with [p*l_s, p*u_s]. Other children need
    only reach the weighted aggregate. Each observation and bound refers to
    the same p. All comparisons here are scalar linear inequalities in p.
    """
    w, low, high, observed = map(np.asarray,(w,low,high,observed))
    n = len(w)
    require(n > 0 and w.shape == low.shape == (n,8) and high.shape == (n,4,8)
            and observed.shape == (n,6) and all(np.isfinite(t).all() for t in (w,low,high,observed))
            and np.all(w > 0) and np.all(low > 0) and np.all(high >= low[:,None,:]-EPS)
            and np.all(observed[:,:3] > observed[:,3:]) and np.all(observed[:,3:] >= 0),
            'Nonempty physical boxes and positive observations')
    close(w.sum(1), np.ones(n))
    w, low = w[:,None,:], low[:,None,:]
    p,h,q,dp,dh,dq = observed.T[:,:,None,None]
    # Lower and upper values of the prior output that permit realized output.
    a = np.maximum(p-dp,(q-dq)/high)
    b = np.minimum(p+dp,(q+dq)/low)
    ok = a <= b+EPS*p
    full_l = (w*low).sum(-1,keepdims=True)
    full_u = (w*high).sum(-1,keepdims=True)
    rest_l, rest_u = full_l-w*low, full_u-w*high
    require((rest_l > 0).all() and (rest_u > 0).all(), 'Positive remaining sibling mass')
    # The lowest attainable plan is max(p*full_l, p*rest_l + w*q-).
    # The highest is min(p*full_u, p*rest_u + w*q+).
    left = np.maximum(np.maximum(a,(h-dh)/full_u),(h-dh-w*(q+dq))/rest_u)
    right = np.minimum(np.minimum(b,(h+dh)/full_l),(h+dh-w*(q-dq))/rest_l)
    both = left <= right+EPS*p
    require(np.all(both <= ok), 'The joint test includes realized production')
    return ok, both


def physical(raw, spare):
    """Closed outer bounds. Keep every toll lot, sales and descendant flow."""
    q = raw['q'].sum(axis=1)
    t = raw['toll'].sum(axis=1)
    require(spare.shape == raw['own'].shape == (len(q),3) and (spare>=0).all()
            and raw['floor'].shape == (len(q),2), 'Installed own slots and two ore balances')
    low = np.maximum.reduce((raw['batch'],t,q-raw['free_floor']))
    bounds = []
    for mode in MODES:
        room = raw['room'] + (spare if mode in ('slots','both') else 0.)
        if mode in ('base','slots'):
            room[:,:2] = np.minimum(room[:,:2],raw['floor'])
        bounds.append(q+room.sum(1))
    high = np.stack(bounds,axis=1)
    require(np.all(q >= low-EPS) and np.all(q[:,None] <= high+EPS), 'Original realized production included')
    return low, high


def parent(t, x, v, j):
    raw = headroom.old.cells.extract(t,x,v,j)
    m = t.m
    z = t.allocation(x[j-1],v[j-1])
    f = t.allocation(x[j],v[j])
    p = z['q']
    plan = z['planned']
    close(x[j][:,4],np.repeat(p,8))
    close(x[j][:,17],np.repeat(plan,8))
    w = orders._forecast(m.p,z['consumption'][:,1],f['consumption'][:,1],plan,f['q'])
    q_base = f['q'].reshape(-1,8)/p[:,None]
    h_base = plan/p
    close((w*q_base).sum(1),h_base,1.e-8)
    K = x[j][:,6]+x[j][:,9:11]@m.p.ramp_weights
    a = np.column_stack([f['a_'+k] for k in headroom.old.ROUTES])
    spare = m.usable*(K[:,None]-a)*m.other
    close(raw['own']+raw['room']+spare,K[:,None]*m.usable*m.other,1.e-8)
    low, high = physical(raw,spare)
    return dict(w=w,q_base=q_base,h_base=h_base,low=low.reshape(-1,8)/p[:,None],
                high=high.reshape(-1,8,4).transpose(0,2,1)/p[:,None,None])


def extract(study,edition):
    prior.verify(read(prior.PUBLIC))
    headroom.verify(read(headroom.PUBLIC))
    panel = prior.forecast.load(study,edition)
    base = study/'交付与存量_20261226'
    root = study/'交付与货权_20261227'
    clock = prior.timing.observed(base)
    close(clock['plan'],panel['plan'])
    close(clock['steel'],panel['actual'][:,1])
    mask = dict(all=np.ones(len(DAYS),bool),early=clock['early'],joint=clock['joint'])
    require(tuple(panel['dates']) == DAYS and {k:int(v.sum()) for k,v in mask.items()} == GROUPS,
            'Original survey calendar and visibility masks')
    values = np.column_stack([panel['production'][k] for k in ('q0','h','q1','q0_half','h_half','q1_half')])
    data = []
    seq = archive.generate(base,root,'i1_near',edition,0,1)
    for i,d in enumerate(DAYS):
        for k in range(8):
            day, key, j, t, (x,v), seal = next(seq)
            require((day,key,j,seal['arm']) == (d,k,2 if d == '2026-03' else 1,'both'),
                    'Original D opening and target layer')
            with archive.market.model.installed(t,'both'):
                r = parent(t,x,v,j)
            n = len(r['w'])
            ids = slice(8*n*k,8*n*(k+1))
            close(np.log(r['q_base'].ravel()),panel['branches'][i][ids,1])
            close(np.log(np.repeat(r['h_base'],8)),panel['branch_plan'][i][ids])
            r.update(day=np.full(n,d),pair=np.full(n,k),parent=np.arange(n),
                     observed=np.tile(values[i],(n,1)),early=np.full(n,mask['early'][i]),
                     joint=np.full(n,mask['joint'][i]))
            data.append(r)
        print(edition,d,'parents',sum(len(r['w']) for r in data),flush=True)
    require(next(seq,None) is None and len(data) == 176, 'Full D stream')
    ledger = {k:np.concatenate([r[k] for r in data]) for k in data[0]}
    require(ledger['w'].shape == (232,8), 'Eight outcomes per parent')
    ledger['pass_q'],ledger['pass_joint'] = support(*(ledger[k] for k in ('w','low','high','observed')))
    return ledger


def summarize(ledger):
    days = ledger['day']
    require(tuple(dict.fromkeys(days)) == DAYS, 'Complete target roster')
    def block(dates):
        results = {}
        for i,mode in enumerate(MODES):
            values = {}
            for field in ('pass_q','pass_joint'):
                ratios = [ledger[field][days == d,i].mean() for d in dates]
                values[field] = dict(months=sum(int(k>0) for k in ratios),weight=float(np.mean(ratios)))
            results[mode] = values
        return results
    groups = {}
    for name,n in GROUPS.items():
        dates = DAYS if name == 'all' else tuple(dict.fromkeys(days[ledger[name]]))
        require(len(dates)==n,'Published timing group')
        groups[name] = block(dates)
    for key in ('pass_q','pass_joint'):
        x = ledger[key]
        for i,j in ((0,1),(0,2),(1,3),(2,3)):
            require((x[:,i] <= x[:,j]).all(),'Nested physical support')
    return dict(id=755,source=signature(),groups=groups,
                events={d:block([d])['base'] for d in EVENTS})


def verify(result):
    spec = read(REG)
    require(result['id']==spec['id']==755 and result['source']==signature() and spec['rule']=='i1_near'
            and spec['arm']=='both' and spec['groups']==GROUPS and tuple(spec['modes'])==MODES
            and spec['tolerance']==EPS and tuple(spec['events'])==EVENTS
            and set(result)=={'id','source','groups','events'} and set(result['groups'])==set(GROUPS)
            and tuple(result['events'])==EVENTS,'Source signatures and registered groups')
    def check(item,n):
        require(set(item)=={'pass_q','pass_joint'},'Two registered comparisons')
        for obj in item.values():
            require(set(obj)=={'months','weight'} and type(obj['months']) is int and 0<=obj['months']<=n
                    and type(obj['weight']) is float and 0.<=obj['weight']<=1.
                    and obj['weight'] <= obj['months']/n+EPS and (obj['weight']==0.)==(obj['months']==0),
                    'Only aggregate support counts and weights')
        for k in ('months','weight'):
            require(item['pass_q'][k]>=item['pass_joint'][k],'Joint support subset')
    for name,n in GROUPS.items():
        group = result['groups'][name]
        require(tuple(group)==MODES,'Four physical bounds')
        for item in group.values():
            check(item,n)
        for i,j in ((0,1),(0,2),(1,3),(2,3)):
            for field in ('pass_q','pass_joint'):
                for k in ('months','weight'):
                    require(group[MODES[i]][field][k]<=group[MODES[j]][field][k],'Nested summaries')
    for item in result['events'].values():
        check(item,1)
    return result['source']


def run(study,out,edition,publish):
    require(not out.resolve().is_relative_to(ROOT) and (not publish or edition=='B'),'Local directory and A/B order')
    out.mkdir(exist_ok=True,parents=True)
    ledger = extract(study,edition)
    result = summarize(ledger)
    verify(result)
    file = out/(edition+'.npz')
    if not file.exists():
        with file.open('xb') as h:
            np.savez(h,**ledger)
    for path in ([file] if edition=='A' else [out/'A.npz',file]):
        with np.load(path,allow_pickle=False) as old:
            require(set(old.files)==set(ledger) and all(np.array_equal(old[k],v) for k,v in ledger.items()),
                    'Identical branches, survey values, masks, bounds and decisions')
    if publish and not PUBLIC.exists():
        write_json(PUBLIC,result)
    if PUBLIC.exists():
        require(result==read(PUBLIC),'Same public result')
    print('Local comparison',edition,verify(result),flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--study',type=Path)
    parser.add_argument('--out',type=Path)
    parser.add_argument('--edition',choices=('A','B'))
    parser.add_argument('--publish',action='store_true')
    args = parser.parse_args()
    require(len({bool(args.study),bool(args.out),bool(args.edition)})==1 and (not args.publish or args.study),
            'Full local archive options or none')
    if args.study:
        run(args.study,args.out,args.edition,args.publish)
    else:
        print('Portable checks only',verify(read(PUBLIC)))
