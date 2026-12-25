"""#405. Keep inherited free inventory at the leaf, with all dynamic decisions re-solved."""
import argparse
from pathlib import Path
from types import MethodType

import numpy as np

from . import live_opening_report as report
from .record import (ROOT, check_hashes, digest, fingerprints, private_directory, read, require,
                     write_json)

op = report.op
audit = report.independent
DOC = ROOT/'references/lc_evidence_live_flat_end_20261225.json'
P = read(DOC)
T = P['tolerance']
FILES = list(dict.fromkeys([*report.FILES, DOC, Path(__file__).resolve()]))
peak = audit.peak


def blend(m, desired, previous, weight):
    """Quantity target. Do not normalize by survival or clip small inherited quantities."""
    if weight == 1.:
        return previous
    source = m.positive_anchor[17]*np.exp(desired)-m.qref
    return (1.-weight)*np.where(source.real>0., source, 0.)+weight*previous


def boundary(t, x):
    goal = t.old_start(x)
    y = blend(t.m, goal[:, 17], x[:, 18], t.flat)
    goal[:, 17] = np.log((t.m.qref+y)/t.m.positive_anchor[17])
    return goal


def equality(t, x, v, child=None, scaled=True):
    out = t.old_residual(x, v, child, scaled)
    if child is None and t.flat == 1.:
        error = t.m.positive_anchor[17]*np.exp(v[:, 17])-t.m.qref-x[:, 18]
        out[:, t.place] = error/t.m.qref if scaled else error
    return out


def attach(t):
    """Local instance only. Keep the original targets for Q, route activity and all other rows."""
    require(not hasattr(t, 'flat') and t.lam == 1. and t.id == 6 and not t.extra and
            t.fixed[t.place-3]==17 and t.mode in P['modes'] and t.closure in P['terms'] and
            all(T[k]==op.T[k] for k in ('raw', 'scaled', 'settlement')), 'Unmodified #397 tree')
    t.flat = 1.
    t.old_start, t.old_residual = t.start, t.residual
    t.start = MethodType(boundary, t)
    t.residual = MethodType(equality, t)


def source(study, mode, term, depth, opening):
    home = study/'实据校核_20261225'
    summary = read(home/'期初复验A'/f'{mode}_{term}_{depth}.json')
    check_hashes(summary, report.FILES)
    t, v = op.build(study, 'A', mode, term, depth)
    require(t.origin==summary['original'] and t.artifact==summary['source'] and
            t.anchor==summary['anchor'] and summary['marks']==op.covers(study) and
            (summary['mode'], summary['term'], summary['depth'])==(mode,term,depth), 'Source report')
    origin = t.origin
    if opening != 'low':
        matches = [(i,r) for i,r in enumerate(summary['trials']) if r['tag']==opening and r['accepted']]
        require(len(matches)==1, 'A unique accepted previous opening is needed')
        i, r = matches[0]
        folder = home/'期初B'/mode/term/f'd{depth}'/f'r{i:03}'
        t.opening = r['opening']
        origin = r['solution']
        require(t.opening==summary['marks'][opening] and r['independent'] and
                digest(folder/'audit.json')==r['source'] and digest(folder/'solution.npz')==origin,
                'Accepted high opening')
        with np.load(folder/'solution.npz', allow_pickle=False) as data:
            v = [data[f'v{j}'] for j in range(depth+1)]
    if depth == P['depth']:
        require(origin==P['seeds_d4'][mode+'_'+term][P['openings'].index(opening)], 'Prespecified source')
    x = t.state(v)
    require(op.diagnose(t, x, v)['passed'], 'Unchanged source still passes')
    return t, x, v, origin


def leaf(t, x, v, z):
    """Independent equations at all leaf signs. Reconstruct goals from coefficients, not start()."""
    m = t.m
    dx = x-t.center
    dx[:, 12:14] += (x[:, 14:16]-t.h[:2])*(z['spot']-x[:, 16])[:, None]
    goal = (dx/m.scale)@t.policy.T
    old = np.maximum(m.positive_anchor[17]*np.exp(goal[:, 17])-m.qref, 0.)
    target = (1.-t.flat)*old+t.flat*x[:, 18]
    physical_error = z['inv']-target
    goods = m.positive_anchor*np.exp(v[:, :m.npositive])
    log_error = v[:,17]-np.log((target+m.qref)/m.positive_anchor[17])
    # Recover unchanged, unbounded activity targets without changing the production rule.
    delta = v[:, :m.npositive]-goal
    if t.closure=='shared':
        delta[:, 8:11] -= delta[:, 7:8]
    goods[:, 19:22] = m.positive_anchor[19:22]*np.exp(goal[:, 19:22])
    unbounded = m.recover(x, goods, z['h'])
    activities = np.column_stack([z['entry_'+r]-unbounded['entry_'+r] for r in ('sc','mica','salt')])
    keep = np.setdiff1d(np.arange(m.npositive), [3,4,7,17,19,20,21])
    # The inherited stock is pre-survival. Loss replacement remains in the material balance.
    replacement = z['inv']-m.p.inventory_survival*x[:, 18]
    allowance = target-x[:, 18]+(1.-m.p.inventory_survival)*x[:, 18]
    return dict(flat_quantity=peak(physical_error), flat_scaled=peak(physical_error/m.qref, log_error),
                free_floor=peak(np.minimum(z['inv'], 0.), np.minimum(x[:,18], 0.)),
                replacement=peak(replacement-allowance), activity=peak(activities),
                activity_scaled=peak(activities/m.marginal_scale), fixed=peak(delta[:,keep]),
                leaf_holdings=peak(z['h']-t.h), leaf_raw=peak(t.residual(x, v, scaled=False)),
                leaf_scaled=peak(t.residual(x, v, scaled=True)))


def independent(t, x, v):
    """Repeat cash, original marginal conditions and all signs, including both terminal twins."""
    maxima = dict(initial=peak(x[0]-audit.opening(t)))
    minima = {}
    branches = leaves = 0
    depth = len(v)-1
    for j,(s,u) in enumerate(zip(x,v,strict=True)):
        require(s.shape==(8**j,t.ns) and u.shape==(8**j,t.nu), 'State support')
        chunk = 512 if j==depth else 48
        for i in range(0,len(s),chunk):
            end = min(len(s),i+chunk)
            a,b = s[i:end], u[i:end]
            z, err, low, *_ = audit.controls(t, a, b)
            if j==depth:
                audit.combine(err, leaf(t,a,b,z))
            else:
                sl = slice(8*i,8*end)
                later, floors = audit.parent(t, a, z, x[j+1][sl], v[j+1][sl], False)
                audit.combine(err,later)
                audit.combine(low,floors,True)
                branches += len(a)*16
                if j+1==depth:
                    full = t.m.successors(a,z).reshape(-1,t.ns)
                    choices = np.repeat(v[j+1][sl],2,axis=0)
                    audit.combine(err,leaf(t,full,choices,t.allocation(full,choices)))
                    leaves += len(full)
            audit.combine(maxima,err)
            audit.combine(minima,low,True)
    require(branches==16*(8**depth-1)//7 and leaves==2*8**depth,'All conditional branches')
    passed = min(minima.values())>0. and all(u<=audit.threshold(k) for k,u in maxima.items())
    return dict(branches=branches, leaf_signs=leaves, errors=maxima, minima=minima, ok=bool(passed))


def reload(t, folder, r):
    require(r['opening']==t.opening and r['source']==t.artifact and r['origin']==t.origin and
            r['mode']==t.mode and r['term']==t.closure and r['reference']==t.anchor and
            digest(folder/'solution.npz')==r['artifact'], 'Unchanged inheritance and solution')
    t.flat = r['weight']
    with np.load(folder/'solution.npz', allow_pickle=False) as data:
        v = [data[f'v{i}'] for i in range(r['depth']+1)]
        x = t.state(v)
        for i,node in enumerate(x):
            np.testing.assert_allclose(node, data[f'x{i}'], rtol=0., atol=T['state'])
    return x,v


def attempt(t, seed, identity, step, out):
    folder = private_directory(out)
    t.trace = []
    r = dict(**identity, weight=step, passed=False)
    t.flat = step
    answer = None
    try:
        with np.errstate(all='raise', under='ignore'):
            x,v = t.correct(r['depth'],seed)
            with (folder/'solution.npz').open('xb') as file:
                np.savez_compressed(file, **{k+str(i):a for k,seq in [('x',x),('v',v)]
                                            for i,a in enumerate(seq)})
            r.update(artifact=digest(folder/'solution.npz'))
            x,v = reload(t,folder,r)
            original = op.diagnose(t,x,v)
            r.update(review=original)
            checks = independent(t,x,v)
            r.update(check=checks, passed=bool(original['passed'] and checks['ok']))
            if r['passed']:
                answer = v
    except (ValueError, ArithmeticError, RuntimeWarning, np.linalg.LinAlgError, AssertionError) as e:
        r.update(error=type(e).__name__,detail=str(e)[:200])
    r.update(trace=t.trace)
    write_json(folder/'audit.json',r)
    brief = dict(step=folder.name, weight=step, passed=r['passed'], iterations=max(0,len(t.trace)-1),
                 error=r.get('error'), artifact=r.get('artifact'), archive=digest(folder/'audit.json'),
                 limit=r.get('review',{}).get('errors',{}).get('limit'),
                 branches=r.get('check',{}).get('branches'))
    print(r['mode'],r['term'],r['tag'],step,brief['passed'],brief['limit'],
          r.get('detail','')[:100],flush=True)
    return answer,brief


def folder(dest, mode, term, depth, opening):
    return dest/f'd{depth}'/mode/term/opening


def solve(study, mode, term, depth, opening, dest):
    t,_,v,parent = source(study,mode,term,depth,opening)
    attach(t)
    home = private_directory(folder(dest,mode,term,depth,opening))
    uid = dict(source=t.artifact, origin=t.origin, parent=parent, reference=t.anchor, tag=opening,
               mode=mode, term=term, depth=depth, opening=t.opening, sha256_lf=fingerprints(FILES))
    runs = []
    def advance(prior,step):
        answer,one = attempt(t,prior,uid,step,home/f'p{len(runs):03}')
        runs.append(one)
        return answer
    final = advance(v,1.)
    if final is None:
        h,cap,minimum,n = P['increments']
        weight = 0.
        for _ in range(n):
            trial = min(1.,weight+h)
            next_v = advance(v,trial)
            if next_v is None:
                h = (trial-weight)*.5
                if h<minimum:
                    break
            else:
                v,weight = next_v,trial
                if weight==1.:
                    final = v
                    break
                if runs[-1]['iterations']<=5:
                    h = min(h*2.,cap)
    write_json(home/'result.json',dict(**uid, complete=final is not None, attempts=runs))


if __name__=='__main__':
    command = argparse.ArgumentParser()
    command.add_argument('--study', type=Path, required=True)
    command.add_argument('--dest', type=Path, required=True)
    command.add_argument('--depth', type=int, choices=[P['depth'],P['extension']], default=P['depth'])
    for name,key in [('mode','modes'),('term','terms'),('opening','openings')]:
        command.add_argument('--'+name,nargs='+',choices=P[key],default=P[key])
    args = command.parse_args()
    for tag in args.opening:
        for mode in args.mode:
            for term in args.term:
                solve(args.study,mode,term,args.depth,tag,args.dest)
