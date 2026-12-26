"""#592. Move a four-period terminal debt test one month into the dynamic tree."""
import argparse
from pathlib import Path
import numpy as np

from . import delivery_worker_reconcile as g
from .record import ROOT, read, digest, require, check_hashes, fingerprints, write_json, private_directory

REG = ROOT/'references/lc_evidence_delivery_worker_fifth_20261226.json'
FILES = list(dict.fromkeys([*g.FILES,g.PUBLIC,REG,Path(__file__).resolve()]))
P = read(REG)
w = g.w
I,M = P['rule']
LABEL = f'i{I}_{M}'


def month(day):
    y,m = map(int,day.split('-'))
    return 12*y+m


def select(flags):
    require(len(flags)==176 and sum(flags.values())==12, 'Original binding and control population')
    active = sorted(key for key,v in flags.items() if v)
    controls = {key for key,v in flags.items() if not v}
    pairs = []
    for rank in P['ranks']:
        a = active[rank]
        b = min((x for x in controls if x[1]==a[1]),
                key=lambda x:(abs(month(x[0])-month(a[0])),x[0]))
        controls.remove(b)
        pairs.extend((a,b))
    require(len(pairs)==len(set(pairs))==8,'Eight distinct scheduled witnesses')
    return pairs


def design(base):
    q = read(g.PUBLIC)
    g.portable(q)
    rules = read(g.report.PUBLIC)['groups']
    require(P['id']==592 and P['required']==w.RAW and [k for k,v in rules.items()
            if v['audit']['accepted']==176]==[LABEL],'Complete #575 design and original gate')
    records = {}
    for lane in range(2):
        _,prior,_ = g.ext.folders(base,I,M,lane)
        history = read(prior/'index.json')['history']
        for (day,k),(a,b) in g.report.certify(prior,history,lane).items():
            p = prior/day/f'pair{k}'
            rec,check = read(p/'audit.json'),read(p/'check.json')
            require(digest(p/'audit.json')==a['receipt'] and digest(p/'check.json')==b['receipt']
                    and b['passed'] and g.gate(rec,check,2*k+1)=='accepted', 'Complete original source')
            dynamic,leaf = g.binding(check)
            require(not dynamic, 'The reference has no worker dynamic binding')
            records[day,k] = leaf
    return select(records)


def prepare(base,index,edition):
    pairs = design(base)
    day,k = pairs[index]
    old,prior,_ = g.ext.folders(base,I,M,k%2)
    t,source,stamp,_,_ = w.src.prepare(base,I,M,edition)
    require(read(prior/'index.json')['history']==stamp,'Rebuilt inherited proposal')
    key,_,_ = source(day,k)
    a,b = [p/day/f'pair{k}' for p in (old,prior)]
    first,initial = w.src.load(t,a,key,False)
    r,(_,v) = w.load(t,b,key,w.key_for(key,first,a),initial,True)
    check = read(b/'check.json')
    require(g.binding(check)==(False,index%2==0) and
            g.gate(r,check,key['sign'])=='accepted','Original matched status')
    t.s = w.src.root(t,key,1.)
    meta = dict(id=592,slot=index,day=day,pair=k,source=digest(b/'check.json'),key=key,
                sha256_lf=fingerprints(FILES))
    return t,meta,v


def run(t,v,p,meta):
    private_directory(p)
    t.trace = []
    r = dict(meta)
    with w.kkt.installed(t),np.errstate(all='raise',under='ignore'):
        try:
            x,u = t.init(P['depth'],[a.copy() for a in v])
            require(len(x)==len(u)==6 and len(x[-1])==32768 and
                    all(np.array_equal(a,b) for a,b in zip(u[:-1],v,strict=True)),
                    'Original controls retained for initialization')
            t.trace.append(dict(alpha=0.,step=0.,**t.measure(x,u)))
            print('initial',t.trace[-1]['limit'],flush=True)
            with w.fast.accelerated(t) as counters:
                for j in range(P['iterations']):
                    if t.trace[-1]['limit']<=P['internal']:
                        break
                    x,u,record = w.trial(t,x,u,t.eliminate(x,u))
                    t.trace.append(record)
                    print('step',j,record['alpha'],record['limit'],flush=True)
            r.update(limit=t.measure(x,u)['limit'],counters=counters)
        except (ValueError,ArithmeticError,RuntimeWarning,np.linalg.LinAlgError) as err:
            r.update(failure=type(err).__name__,detail=str(err)[:220])
        else:
            require(r['limit']==t.trace[-1]['limit'],'Exact final iteration')
            r['artifact'] = w.src.old.a.s.deep.snapshot(p/'five.npz',x,u)
    r['trace'] = t.trace
    check_hashes(meta,FILES)
    write_json(p/'audit.json',r)


def review(t,p,meta):
    from . import delivery_worker_fifth_verify as audit
    rec = read(p/'audit.json')
    require(all(rec[k]==v for k,v in meta.items()) and (p/'five.npz').is_file()==('artifact' in rec),
            'Fixed selected pair and decisions')
    checks = []
    if 'failure' not in rec:
        fn = p/'five.npz'
        require(digest(fn)==rec['artifact'],'Unchanged tree')
        with np.load(fn,allow_pickle=False) as z:
            require(set(z.files)=={k+str(j) for k in 'xv' for j in range(6)}, 'Complete two-array path')
            x,v = [[z[k+str(j)] for j in range(6)] for k in 'xv']
        with w.kkt.installed(t):
            require(t.measure(x,v)['limit']==rec['trace'][-1]['limit']==rec['limit'], 'Original terminal gate')
        key=meta['key']
        checks = audit.verify(t,x,v,key['cover'],key['sign'],key['ratio'],key['delta'])
    r = dict(source=digest(p/'audit.json'),sha256_lf=fingerprints(audit.FILES),checks=checks)
    if not (p/'review.json').exists():
        write_json(p/'review.json',r)
    g.same(read(p/'review.json'),r)


def execute(base,slot,action):
    root = base.resolve()
    p = root/'终端后移592'/f'slot{slot}'
    require(not root.is_relative_to(ROOT) and p.resolve().is_relative_to(root)
            and slot in range(8),'Separate complete archive')
    t,meta,v = prepare(root,slot,'A' if action=='run' else 'B')
    if action=='run':
        run(t,v,p,meta)
    else:
        review(t,p,meta)


if __name__=='__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('--base',type=Path,required=True)
    cli.add_argument('--slot',type=int,choices=range(8),required=True)
    cli.add_argument('--action',choices=('run','verify'),required=True)
    execute(**vars(cli.parse_args()))
