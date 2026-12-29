"""#900. One-month marks and updates to spot expectations at fixed maturities."""
import argparse
from pathlib import Path

import numpy as np

from . import (dispatch_industry_depth as depth, dispatch_industry_opening_review as review,
               dispatch_v2_reference as ref)
from .record import ROOT, VERIFY, digest, fingerprints, read, require, write_json

clock, spot = review.run, review.spot
REG = ROOT/'references/lc_evidence_dispatch_hours_expectation_20261230.json'
PUBLIC = VERIFY/REG.name
FILES = list(dict.fromkeys([
    *ref.FILES, *depth.FILES, *review.FILES, ref.PUBLIC, depth.PUBLIC, review.PUBLIC, spot.PUBLIC,
    *(VERIFY/f'lc_evidence_dispatch_{s}_20261229.json'
      for s in ('v2_calendar_book', 'industry_third', 'industry_reprice')),
    REG, Path(__file__).resolve(), ROOT/'tests/test_lc_dispatch_hours_expectation.py',
    ROOT/'docs/900_lc_dispatch_hours_expectation.md']))
KEYS = ('mark', 'log_mean', 'mean_log', 'jensen', 'pricing', 'minus_forward')
EPS, TOL = 1.e-12, 1.e-9


def signature():
    spec = read(REG)
    require(spec['id'] == 900 and tuple(spec['components']) == KEYS
            and tuple(spec['quote']) == clock.NEW and spec['quote_tolerance'] == TOL
            and spec['identity_tolerance'] == EPS and len(depth.DAYS) == 7
            and spec['groups'] == {'D': [22,232,1856], 'quote': [2,16,128]}
            and spec['depth'] == [7,896], 'Registered clock, tolerances and coverage')
    return ref.canonical(fingerprints(FILES))


def near(a, b, tol=EPS):
    require(np.max(abs(np.asarray(a)-b)) <= tol, 'Broken pricing or expectation identity')


def decompose(v, j):
    """Exit at layer j. Compute both contracts from the underlying spot, not the exit mark."""
    require(j in (1,2) and len(v) >= j+3, 'Two distinct maturities after exit')
    for h in range(j-1, j+3):
        require(v[h].shape == (8**h,32) and np.isfinite(v[h]).all(), 'Eight-child layout')
    values = []
    for remaining in (1,2):
        end = v[j+remaining]
        px = np.exp(end[:,4])
        quote = px
        for h in range(j+remaining, j-1, -1):
            child, parent = v[h], v[h-1]
            weights = np.exp(-2*child[:,10]).reshape(-1,8)
            near(parent[:,6], 2*parent[:,10]+np.log(weights.mean(1)), TOL)
            weights /= weights.sum(1, keepdims=True)
            near(parent[:,5], np.log((weights*np.exp(child[:,4]).reshape(-1,8)).sum(1)), TOL)
            after = quote
            quote = (weights*after.reshape(-1,8)).sum(1)
        entry, exit_ = np.log(quote).repeat(8), np.log(after)
        mark = exit_-entry

        def forecasts(n):
            x = px.reshape(-1,8**n)
            # Normalize the telescoping CRRA product only once for the forward comparison.
            w = np.exp(-2*end[:,10]).reshape(x.shape)
            mat = np.column_stack((np.log(x.mean(1)), np.log(x).mean(1),
                                   np.log((w*x).sum(1)/w.sum(1))))
            return mat.repeat(8**(n-remaining), axis=0)

        post, pre = forecasts(remaining), forecasts(remaining+1)
        level, logs, forward = (post-pre).T
        adjust = (exit_-post[:,0])-(entry-pre[:,0])
        order = level-logs
        near(mark, level+adjust)
        near(mark, logs+order+adjust)
        near(logs.reshape(-1,8).mean(1), 0.)
        near(np.exp(level).reshape(-1,8).mean(1), 1.)
        require(level.reshape(-1,8).mean(1).max() <= EPS, 'Conditional Jensen bound')
        values.append([mark, level, logs, order, adjust, mark-forward])
    return dict(zip(KEYS, np.stack(values, axis=-1), strict=True))


def tilt(x, entering, signs, reverse):
    """For eight siblings mix uniform probabilities with conditional extrema."""
    require(x.shape == (*entering.shape,8) and entering.shape[0] == 8
            and signs.shape == (8,) and entering.min() > 0., 'Aligned incoming probability')
    near(entering.sum(1), 1.)
    lo, hi, mid = [(entering*op(x, axis=-1)).sum(1) for op in (np.min,np.max,np.mean)]
    width = hi.min()-lo.max()
    require(width > EPS, 'No strict common support for this construction')
    target = (lo.max()+hi.min())/2 - int(reverse)*signs*width/4
    up = target >= mid
    alpha = (target-mid)/(np.where(up,hi,lo)-mid)
    idx = np.where(up[:,None], x.argmax(-1), x.argmin(-1))
    p = (1-alpha[:,None,None])/8 + alpha[:,None,None]*np.eye(8)[idx]
    require(p.min() > 0., 'Strictly positive law')
    near(p.sum(-1), 1.)
    near((entering*(x*p).sum(-1)).sum(1), target)
    return p


def reprice(c, child, p, payoff):
    kernel = .99*(c/child)**2
    alternative = kernel/(8*p)
    mass = p*alternative
    near(mass, kernel/8)
    near(mass.sum(-1), kernel.mean(-1))
    require(alternative.min() > 0., 'Positive financial discount factors')
    return (mass*payoff).sum(-1)/mass.sum(-1)


def witness(v, j, marks, reverse):
    """One law per parent and mode for all eight exits and both maturities."""
    n = 8**(j-1)
    require(marks.shape == (n*8,2), 'Every exit address')
    out = []
    for a, mark in enumerate(marks.reshape(n,8,2)):
        signs = np.sign(mark)
        require(np.all(signs != 0) and np.all(signs.min(0) == -1) and
                np.all(signs.max(0) == 1), 'Both strict signs per leg')
        x = np.exp(v[j+1][:,4]).reshape(n,8,1,8)[a]
        y = np.exp(v[j+2][:,4]).reshape(n,8,8,8)[a]
        p = tilt(x, np.ones((8,1)), signs[:,0], reverse)
        r = tilt(y, p[:,0], signs[:,1], reverse)
        means = np.column_stack(((p*x).sum((1,2)), (p[:,0]*(r*y).sum(-1)).sum(1)))
        updates = np.log(means/means.mean(0))
        if reverse:
            require(np.all(updates*signs < -EPS), 'Both revisions strictly reversed')
        else:
            near(updates, 0.)
        c = np.exp(v[j][:,10]).reshape(n,8,1,1)[a]
        c1 = np.exp(v[j+1][:,10]).reshape(n,8,1,8)[a]
        c2 = np.exp(v[j+2][:,10]).reshape(n,8,8,8)[a]
        f = reprice(c, c1, p, x)
        nxt = reprice(c1.reshape(8,8,1), c2, r, y)
        h = reprice(c, c1, p, nxt.reshape(8,1,8))
        both = np.column_stack((f,h))
        prior = np.average(both, axis=0, weights=c.ravel()**-2)
        error = abs(np.log(both/prior)-mark).max()
        require(error <= TOL, 'Unchanged marks at all exits')
        out.append([min(p.min(),r.min()), error, *abs(updates).min(0), *abs(updates).max(0)])
    return np.array(out)


def controls(path, sha, j):
    require(digest(path) == sha, 'Signed finite controls')
    with np.load(path, allow_pickle=False) as f:
        x,v = [[f[name+str(i)] for i in range(j+3)] for name in ('x','v')]
    for i in range(j+2):
        near(x[i+1][:,16], (.5640752645146356*np.exp(v[i][:,5])).repeat(8), TOL)
    return x,v


def original(base, root, book, d, k, j):
    lane = f'lane{k%4}'
    rel = Path(lane)/d/f'pair{k}'
    keyfile = base/'前期载荷571/i1_near'/rel/'audit.json'
    key = read(keyfile)['key']
    folder = root/'runs607/both/i1_near'
    audit = folder/rel/'audit.json'
    step = read(audit)['steps'][-1]
    seal = dict(id=607, arm='both', rule='i1_near', day=d, pair=k, sign=2*k+1,
                month=key['month'], layer=j, source=digest(keyfile), audit=digest(audit),
                tree=step['sha'], step=step['label'], index=digest(folder/lane/'index.json'),
                review=digest(folder/lane/'review.json'))
    require(ref.canonical(seal) == book[d,k]['inputs']['seal'], 'Original #816 tree and clock')
    return controls(folder/rel/(step['label']+'.npz'), step['sha'], j)


def depth_hashes(root, d, k):
    # Complete the existing #858 hash chain. Six-period estimates do not enter this contrast.
    if k and d != depth.DAYS[0]:
        return []
    folder = root/'runs636'/f'pair{k}'
    if not k:
        folder = next(p for p in (root/'runs627/both').glob('rank[0-6]')
                      if read(p/'registration.json')['day'] == d)
    if k in depth.CORRECTED:
        return [read(p/'trial.json')['sha'] for p in (folder,root/'runs654'/f'pair{k}')]
    return [read(folder/'trial.json')['sha']]


def collect(v, j, expected):
    result = decompose(v,j)
    near(result['mark'], expected, TOL)
    for key in ('flat','reverse'):
        result[key] = witness(v,j,expected,key == 'reverse')
    return result


def summarize(group):
    months = [{k: np.concatenate([z[k] for z in rows]) for k in rows[0]} for rows in group.values()]
    whole = {k: np.concatenate([z[k] for z in months]) for k in months[0]}
    mu = {k: np.mean([z[k].mean(0) for z in months], axis=0).tolist() for k in KEYS}
    result = dict(size=[len(months),len(whole['flat']),len(whole['mark'])], means=mu)
    for key, n in [('branch',1),('parent',8)]:
        a,b = (whole[k].reshape(-1,n,2).mean(1) for k in ('mark','log_mean'))
        require(min(abs(a).min(),abs(b).min()) > EPS, 'No ambiguous sign')
        result[key] = (a*b < 0.).sum(0).tolist()
    for key in ('flat','reverse'):
        x = whole[key]
        result[key] = dict(parents=len(x), min_probability=float(x[:,0].min()),
                           max_error=float(x[:,1].max()), min_abs=x[:,2:4].min(0).tolist(),
                           max_abs=x[:,4:6].max(0).tolist())
    return result


def edition(lab, ed):
    base,root = (lab.parent.parent/p for p in ('交付与存量_20261226','交付与货权_20261227'))
    book = ref.book(lab,ed)
    require(ref.canonical([book[k] for k in ref.PAIRS]) == read(ref.PUBLIC)['reference'],
            'Full original reference')
    src = lab/'夜间_20261229'/'同码现货'/f'rows{ed}.json'
    require(digest(src) == read(spot.PUBLIC)['private'], 'Exact #873 edition')
    rows = read(src)
    require(set(rows) == set(ref.DAYS), 'Original 22 targets')
    baseline, quote, shifts, links = {}, {}, [], []
    for d in ref.DAYS:
        j = 1+int(d == '2026-03')
        legs = np.asarray(rows[d]['model'])[:,4:6].reshape(8,8**j,2)
        for k in range(8):
            x,v = original(base,root,book,d,k,j)
            data = collect(v,j,legs[k])
            baseline.setdefault(d,[]).append(data)
            if d in depth.DAYS:
                old,new = depth.opening(base,root,d,k,j,book)
                links.append([d,k,[old[1],new[1],*depth_hashes(root,d,k)]])
                xx,vv = controls(*new[:2],j)
                near(x[0],xx[0],0.)
                for a,b in zip(x,xx,strict=True):
                    near(a[:,:4], b[:,:4], 0.)
                shifts.append(decompose(vv,j)['mark']-data['mark'])
    require(ref.canonical(links) == read(depth.PUBLIC)['controls'], 'Matched #858 controls')
    audit = read(review.PUBLIC)
    seals = []
    for d in clock.NEW+clock.OLD:
        for k in range(8):
            row,sha = clock.sealed(lab,d,k,audit['run'])
            seals.append(sha)
            if d in clock.NEW:
                require(row['numerical'] and row['check']['support'], 'Signed #875 marks')
                home = clock.folder(lab)/d/f'pair{k}'
                _,v = controls(home/'tree.npz',read(home/'trial.json')['sha'],1)
                quote.setdefault(d,[]).append(collect(v,1,np.asarray(row['check']['values'])[:,8:10]))
    require(ref.canonical(seals) == audit['seals'], 'All new and archive signatures')
    delta = np.concatenate(shifts)
    return dict(D=summarize(baseline), quote=summarize(quote),
                depth=dict(size=[len(depth.DAYS),len(delta)], max_abs=abs(delta).max(0).tolist()),
                arrays=ref.canonical([baseline,quote,shifts]))


def replay(lab):
    require(not lab.resolve().is_relative_to(ROOT), 'Private archives outside repository')
    code = signature()
    a,b = [edition(lab,ed) for ed in 'AB']
    require(a == b and code == signature(), 'Exact A/B equality and stable fingerprints')
    report = dict(id=900, code=code, editions=2, **a)
    return dict(report, aggregate=ref.canonical(report))


def pair(a):
    x = np.asarray(a, dtype=float)
    require(x.shape == (2,) and np.isfinite(x).all(), 'Two finite legs')
    return x


def verify(report):
    require(set(report) == {'id','code','editions','D','quote','depth','arrays','aggregate'}
            and report['id'] == 900 and report['code'] == signature() and report['editions'] == 2
            and len(bytes.fromhex(report['arrays'])) == 32
            and report['aggregate'] == ref.canonical({k:v for k,v in report.items() if k != 'aggregate'}),
            'Exact source and aggregate fingerprints')
    spec = read(REG)
    for name, size in spec['groups'].items():
        g = report[name]
        require(set(g) == {'size','means','branch','parent','flat','reverse'}
                and g['size'] == size and set(g['means']) == set(KEYS), 'Aggregate-only cohort')
        l,a,n,j,w,_ = [pair(g['means'][k]) for k in KEYS]
        near(n,0.)
        near(a,n+j)
        near(l,a+w)
        require(a.max() <= EPS, 'Mean log-of-level revision')
        for key, total in [('branch',size[2]),('parent',size[1])]:
            require(len(g[key]) == 2 and all(type(x) is int and 0 <= x <= total for x in g[key]),
                    'Sign count denominator')
        for mode in ('flat','reverse'):
            z = g[mode]
            require(set(z) == {'parents','min_probability','max_error','min_abs','max_abs'}
                    and z['parents'] == size[1] and 0 < z['min_probability'] <= .125
                    and 0 <= z['max_error'] <= TOL, 'Complete positive witness')
            low, high = pair(z['min_abs']), pair(z['max_abs'])
            require(np.all(low <= high) and low.min() >= 0.
                    and (low.min() > EPS if mode == 'reverse' else high.max() <= EPS),
                    'Both legs reverse or both vanish')
    require(set(report['depth']) == {'size','max_abs'} and report['depth']['size'] == spec['depth']
            and pair(report['depth']['max_abs']).min() >= 0., 'Matched five-step comparison')
    return dict(id=900, editions=2, D=report['D']['size'], quote=report['quote']['size'],
                parent_opposite=report['D']['parent'])


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--lab', type=lambda s:Path(s).resolve())
    p.add_argument('--publish', action='store_true')
    args = p.parse_args()
    require(args.lab or not args.publish, 'Publication requires both private replays')
    result = replay(args.lab) if args.lab else read(PUBLIC)
    summary = verify(result)
    if PUBLIC.exists():
        require(result == read(PUBLIC), 'Preserve existing signed results')
    elif args.publish:
        write_json(PUBLIC,result)
    print(summary)
