"""#594. Inspect twice the first accepted step, leaving every #582 trial untouched."""
import argparse
import json
from pathlib import Path
import numpy as np

from . import delivery_worker_progress as previous
from .record import ROOT, read, require, fingerprints, check_hashes

REG = ROOT/'references/lc_evidence_delivery_worker_direction_20261226.json'
PUBLIC = ROOT/'docs/validation/lc_evidence_delivery_worker_direction_20261226.json'
FILES = list(dict.fromkeys([*previous.FILES,previous.PUBLIC,REG,Path(__file__).resolve()]))
p = read(REG)
d = previous.d
w = d.w
gate = previous.gate
KEYS = ('cases','direction_match','armijo_only','portfolio_sensitive','worker_change',
        'terminal_change','portfolio_no_worker_change','worker_down','portfolio_up')


def split(rows):
    require(len(rows)==5, 'Four transitions plus terminal')
    totals = np.zeros(3)
    for j,a in enumerate(rows):
        require(a.shape==(8**j,32) and np.isrealobj(a) and np.isfinite(a).all(), 'Real finite rows')
        tags = np.full(32,2)
        tags[6 if j<4 else 10] = 0
        if j<4:
            tags[11:13] = 1
        totals += np.bincount(tags,weights=(a*a).mean(axis=0),minlength=3)
    require(np.isfinite(totals).all(), 'Finite component losses')
    return totals


def dominates(before,after,alpha):
    require(0.<alpha<=1. and all(np.shape(a)==(3,) and np.isfinite(a).all() and
            np.min(a)>=0 for a in (before,after)), 'Step and components')
    gain = 1.-2.*d.PLAN['sufficient']*alpha
    return bool(sum(after)>gain*sum(before) and
                after[0]+after[2]<=gain*(before[0]+before[2]))


def rows(t,x,v):
    z = [t.allocation(a,b) for a,b in zip(x,v,strict=True)]
    return [t.equations(x[j],z[j],z[j+1],True) for j in range(4)]+[t.residual(x[4],v[4])]


def probe(t,seed,trace):
    x,v = t.init(4,[a.copy() for a in seed])
    initial = d.measure(t,x,v)
    gate.same(initial,{k:trace[0][k] for k in initial})
    alpha = trace[1]['alpha']
    require(0<alpha<=.5,'A previous rejected trial exists')
    raw = rows(t,x,v)
    before = split(raw)
    update = t.eliminate(x,v)
    # Canonical Schur blocks, without the accelerated terminal shortcut.
    h = p['derivative_step']
    # The transition allocates from the state dtype, including at the fixed opening.
    xc = [a.astype(complex) for a in x]
    deriv = rows(t,*t.trial(xc,v,update,1j*h))
    require(all(np.isfinite(a).all() for a in deriv),'All complex trial layers must be finite')
    diff = max(abs(a.imag/h+b).max() for a,b in zip(deriv,raw,strict=True))
    ref = max(abs(a).max() for a in raw)
    require(ref>0. and np.isfinite(diff),'Nonzero initial vector and real direction error')
    X,V = t.trial(x,v,update,alpha)
    actual = d.measure(t,X,V)
    require(d.rule(initial,actual,step_size(v,V),alpha) and
            np.allclose([actual['squares'],actual['limit']],
                        [trace[1]['squares'],trace[1]['limit']],atol=1.e-14,rtol=1.e-8),
            'Reproduce the first accepted decrease')
    X,V = t.trial(x,v,update,2*alpha)
    rejected = d.measure(t,X,V)
    delta = step_size(v,V)
    require(not d.rule(initial,rejected,delta,2*alpha),'Witness the rejected step in #582')
    after = split(rows(t,X,V))
    require(np.allclose([sum(before),sum(after)],[initial['squares'],rejected['squares']],
                        atol=1.e-24,rtol=1.e-10),'Complete equation accounting')
    guards = delta<=d.PLAN['step'] and rejected['limit']<=max(w.RAW,d.PLAN['guard']*initial['limit'])
    changed = initial['masks']!=rejected['masks']
    sensitive = guards and dominates(before,after,2*alpha)
    return dict(cases=1,direction_match=int(diff<=p['direction_relative']*ref),armijo_only=int(guards),
                portfolio_sensitive=int(sensitive),worker_change=int(changed),
                terminal_change=int(initial['masks'][-1]!=rejected['masks'][-1]),
                portfolio_no_worker_change=int(sensitive and not changed),
                worker_down=int(after[0]<before[0]),portfolio_up=int(after[1]>before[1]))


def step_size(v,V):
    return max(float(abs(a[:,:24]-b[:,:24]).max()) for a,b in zip(v,V,strict=True))


def cases(base,ix,mode,edition):
    t,source,stamp,_,_ = w.src.prepare(base,ix,mode,edition)
    for lane in (0,1):
        old,prior,_ = d.extension.folders(base,ix,mode,lane)
        require(read(prior/'index.json')['history']==stamp,'Same starting positions')
        folder = d.folder(base,ix,mode,lane)
        for item in read(folder/'certified'/'index.json')['items']:
            day,k = item['day'],item['pair']
            rec,_ = gate.receipt(folder/day/f'pair{k}'/'audit.json',item['receipt'])
            key,_,v = source(day,k)
            path = old/day/f'pair{k}'
            a,_ = w.src.load(t,path,key,False)
            require(key['sign']==rec['sign'] and w.key_for(key,a,path)['seed']==rec['seed'],
                    'Unchanged rejected pair and direct seed')
            seed = w.arrays(path/'direct.npz',rec['seed'])[1] if rec['seed'] else v
            t.s = w.src.root(t,key,1.)
            with w.kkt.installed(t), np.errstate(all='raise',under='ignore'):
                yield probe(t,seed,rec['trace'])


def validate(z,n):
    require(set(z)==set(KEYS) and n==z['cases'] and all(type(a) is int and 0<=a<=n for a in z.values())
            and z['portfolio_no_worker_change']<=z['portfolio_sensitive']<=z['armijo_only']
            and z['terminal_change']<=z['worker_change']
            and 0<=z['portfolio_sensitive']-z['portfolio_no_worker_change']<=z['worker_change']
            and z['portfolio_no_worker_change']+z['worker_change']<=n,'Original loss and worker counts')


def portable(q):
    check_hashes(q,FILES)
    src = read(previous.PUBLIC)
    previous.portable(src)
    require(set(q)=={'id','sha256_lf','counts'} and q['id']==p['id']==594,
            'Only the original numerical failures')
    validate(q['counts'],sum(g['cases'] for g in src['groups'].values()))


def release(base):
    root = Path(base).resolve()
    require(not root.is_relative_to(ROOT) and root.is_dir(),'Private archive')
    proof = fingerprints(FILES)
    result = []
    src = read(previous.PUBLIC)
    previous.portable(src)
    for name,(i,m) in gate.RULES.items():
        summary = previous.summarize(root,i,m)
        gate.same(summary,src['groups'][name])
        if summary['cases']:
            a,b = [list(cases(root,i,m,e)) for e in ('A','B')]
            gate.same(a,b)
            require(len(a)==summary['cases'],'Complete group')
            result.extend(a)
    q = dict(id=594,sha256_lf=proof,counts={k:sum(x[k] for x in result) for k in KEYS})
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
        gate.same(q,read(PUBLIC))
        print('Verified #594','authorized' if args.base else 'portable')
    else:
        print(json.dumps(q,indent=2,allow_nan=False))
