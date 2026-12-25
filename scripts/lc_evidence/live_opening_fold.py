"""#399. Bordered continuation in log price and inherited cover on the exact #397 d3 tree."""
import argparse
from pathlib import Path

import numpy as np
from . import live_opening_verify as audit
from .record import (ROOT, VERIFY, check_hashes, digest, fingerprints, private_directory,
                     read, require, write_json)

src = audit.src
DOC = ROOT/'references/lc_evidence_live_opening_fold_20261225.json'
OUT = VERIFY/DOC.name
P = read(DOC)
S = P['step']
FILES = list(dict.fromkeys([*src.FILES, *audit.FILES, DOC, Path(__file__).resolve()]))


def point(opening, v):
    return np.array([v[0][0, 4], opening])


def interpolate(a, b, fraction):
    return [x+fraction*(y-x) for x, y in zip(a, b, strict=True)]


def predictor(old, last, distance):
    z0, v0 = old
    z, v = last
    d = z-z0
    size = np.linalg.norm(d)
    require(size > S['pin_tolerance'], 'Repeated arc point')
    normal = d/size
    target = z+distance*normal
    return normal, target, interpolate(v0, v, 1.+distance/size)


def eliminate(t, x, v):
    """Use the unmodified descendant Schur blocks, avoiding a fixed-stock solve at the root."""
    result = {}
    for level in (3, 2, 1):
        n = len(v[level])
        g = np.empty((n, t.nu))
        h = np.empty((n, t.nu, t.ns))
        step = 32 if level == 3 else 4
        for k in range(0, n, step):
            sl = slice(k, min(k+step, n))
            child = None
            if level != 3:
                child = [a[8*k:8*sl.stop].reshape(sl.stop-k, 8, *a.shape[1:])
                         for a in (v[level+1], *result[level+1])]
            g[sl], h[sl] = t.block(x[level][sl], v[level][sl], child)
        result[level] = (g, h)
    return result


def root(t, x, v, correction, finite=False):
    """Price is control 4. Cover is in months of steady output so derivative of x18 is Qbar."""
    g, h = correction[1]
    n = t.nu+1
    def local(delta, update):
        state = np.broadcast_to(x[0], (len(delta), t.ns)).astype(delta.dtype)
        state[:, 18] += delta[:, -1]*t.m.c0.q
        controls = v[0]+delta[:, :-1]
        z = t.allocation(state, controls)
        y = t.move(state, z)
        trial = v[1]+np.einsum('nbs,bas->nba', y-x[1], h)+update[:, None, None]*g
        child = t.allocation(y.reshape(-1, t.ns), trial.reshape(-1, t.nu))
        return t.equations(state, z, child, True)
    eps = 1.e-25
    direction = np.eye(n+1)*1j*eps
    r = local(direction[:, :n], direction[:, -1])
    jac = r[:-1].imag.T/eps
    rhs = -(r[-1].real+r[-1].imag/eps)
    diagnostic = {}
    if finite:
        eye = np.eye(n)*1.e-6
        fd = (local(eye, np.zeros(n))-local(-eye, np.zeros(n))).T/2.e-6
        a = jac[:, :-1]
        u, eig, right = np.linalg.svd(a)
        _, aug, null = np.linalg.svd(jac)
        tangent = null[-1]
        orientation = np.sign(tangent[4])
        diagnostic = dict(min_sv=float(eig[-1]), augmented=float(aug[-1]),
                          fixed_price=float(np.linalg.svd(np.delete(jac, 4, axis=1), compute_uv=False)[-1]),
                          sign=int(np.linalg.slogdet(a)[0]), row=int(abs(u[:, -1]).argmax()),
                          col=int(abs(right[-1]).argmax()), cover_tangent=float(tangent[-1]*orientation),
                          price_tangent=float(tangent[4]*orientation),
                          fd=float(np.max(abs(fd-jac)/(1.+abs(jac)))))
    return jac, rhs, diagnostic


def border(jac, rhs, normal, gap):
    """One free initial state, one extra numerical row. Every old economic row is retained."""
    n = len(rhs)
    a = np.zeros((n+1, n+1))
    a[:-1] = jac
    a[-1, [4, n]] = normal
    return np.linalg.solve(a, np.r_[rhs, -gap])


def candidate(t, x, v, prior, corrections, move, alpha, pin):
    opening = float(prior+move[-1]*alpha) if pin is None else pin
    require(opening*t.m.c0.q > t.protected, 'Admissible initial stock')
    s = x[0].copy()
    s[0, 18] = opening*t.m.c0.q-t.protected
    xx, vv = [s], [v[0]+move[:-1]*alpha]
    for j in range(1, 4):
        xx.append(t.move(xx[-1], t.allocation(xx[-1], vv[-1])).reshape(-1, t.ns))
        g, H = corrections[j]
        vv.append(v[j]+alpha*g+np.einsum('nas,ns->na', H, xx[-1]-x[j]))
    return opening, xx, vv


def correct(t, normal, target, v, trace):
    pin = float(target[1]) if normal[0] == 0. else None
    t.opening = float(target[1])
    x = t.state(v)
    def merit(level, state, control):
        gap = float((point(level, control)-target)@normal)
        m = t.measure(state, control)
        return dict(limit=float(m['limit']), arc=gap, merit=max(float(m['merit']), abs(gap)))
    status = merit(t.opening, x, v)
    trace.append(dict(iteration=0, accepted=True, alpha=0., opening=t.opening, **status))
    for j in range(1, S['iterations']+1):
        if max(status['limit'], abs(status['arc'])) <= S['arc_tolerance']:
            break
        changes = eliminate(t, x, v)
        jac, rhs, _ = root(t, x, v, changes)
        step = border(jac, rhs, normal, status['arc'])
        for back in range(S['backtrack']+1):
            alpha = 2.**(-back)
            try:
                level, xx, vv = candidate(t, x, v, t.opening, changes, step, alpha, pin)
                now = merit(level, xx, vv)
            except (ArithmeticError, ValueError, RuntimeWarning) as e:
                trace.append(dict(iteration=j, alpha=alpha, accepted=False, error=type(e).__name__))
                continue
            success = now['merit'] < status['merit']
            trace.append(dict(iteration=j, alpha=alpha, accepted=success, opening=level, **now))
            if success:
                x, v, t.opening, status = xx, vv, level, now
                break
        else:
            break
    return x, v, status['arc']


def signature(t, x, v):
    return root(t, x, v, eliminate(t, x, v), finite=True)[2]


def reload(t, folder):
    rec = read(folder/'audit.json')
    t.opening = rec['opening']
    verify = audit.verify(t, folder)
    require(verify['verified'] and verify['branches'] == 1168, 'Independent economic check')
    with np.load(folder/'solution.npz', allow_pickle=False) as f:
        x = [f[f'x{i}'] for i in range(4)]
        v = [f[f'v{i}'] for i in range(4)]
    for a, b in zip(x, t.state(v), strict=True):
        np.testing.assert_allclose(a, b, rtol=0., atol=1.e-11)
    return x, v, verify


def brief(t, file, x, v, checked, diag):
    z = t.allocation(x[0], v[0])
    record = read(file/'audit.json')
    return dict(tag=record['tag'], passed=True, artifact=record['artifact'], cover=t.opening,
                logp=float(v[0][0, 4]), initial=[float(z[k][0]) for k in
                                              ['spot', 'forward', 'q', 'physical', 'inv', 'j', 'c']],
                raw=float(record['errors']['limit']), branches=checked['branches'],
                verification=float(max(checked['maxima'].values())), floor=float(min(checked['minima'].values())),
                inactive=sum(leaf['no_expedite'] for leaf in checked['levels']),
                zeros=sum(leaf['zero'] for leaf in checked['levels']),
                tight=sum(leaf['any'] for leaf in record['cap']), **diag)


def attempt(t, dest, tag, normal, target, seed, inherited, source):
    f = private_directory(dest)
    trace = []
    info = dict(mode=t.mode, term=t.closure, origin=t.origin, reference=t.anchor, depth=3, tag=tag,
                source=t.artifact, sha256_lf=inherited, passed=False, normal=normal.tolist(),
                target=target.tolist(), fold_sha256_lf=source, trace=trace)
    try:
        with np.errstate(all='raise', under='ignore'):
            x, v, gap = correct(t, normal, target, seed, trace)
            test = src.diagnose(t, x, v)
        with (f/'solution.npz').open('xb') as handle:
            np.savez_compressed(handle, **{key+str(i): a for key, seq in [('x', x), ('v', v)]
                                          for i, a in enumerate(seq)})
        info.update(test, opening=t.opening, arc=gap, artifact=digest(f/'solution.npz'))
        info['passed'] = bool(info['passed'] and abs(gap) <= S['arc_tolerance'])
    except (ArithmeticError, ValueError, RuntimeWarning, AssertionError, np.linalg.LinAlgError) as e:
        info.update(opening=t.opening, error=type(e).__name__, detail=str(e)[:140])
    write_json(f/'audit.json', info)
    summary = dict(tag=tag, passed=False, cover=t.opening, error=info.get('error', ''),
                   limit=info.get('errors', {}).get('limit'), artifact=info.get('artifact'))
    point_out = None
    if info['passed']:
        try:
            x, v, verify = reload(t, f)
            diag = signature(t, x, v)
            summary = brief(t, f, x, v, verify, diag)
            point_out = (point(t.opening, v), v)
        except (ValueError, ArithmeticError, AssertionError, RuntimeWarning, np.linalg.LinAlgError) as e:
            summary['error'] = type(e).__name__
    summary.update(path=dest.name, iterations=max([0, *[z['iteration'] for z in trace]]),
                   trials=len(trace), archive=digest(f/'audit.json'))
    write_json(f/'result.json', summary)
    print(t.closure, dest.name, tag, summary['passed'], summary['cover'], summary.get('logp'),
          summary.get('limit'), summary.get('cover_tangent'), flush=True)
    return summary, point_out


def bracket(left, right, level):
    a, v = left
    b, w = right
    require((a[1]-level)*(b[1]-level) <= 0. and a[1] != b[1], 'No extrapolation')
    weight = (level-a[1])/(b[1]-a[1])
    target = a+weight*(b-a)
    target[1] = level
    return np.array([0., 1.]), target, interpolate(v, w, weight)


def run(study, dest, term):
    dest = private_directory(dest)
    t, _ = src.build(study, 'A', 'near', term, 3)
    base = study/'实据校核_20261225/期初B/near'/term/'d3'
    original, code = fingerprints(src.FILES), fingerprints(FILES)
    prior = []
    for f in sorted(base.glob('r*/audit.json')):
        r = read(f)
        require(r['sha256_lf'] == original, 'Previous experiment version')
        prior.append(dict(path=f.parent.name, archive=digest(f), cover=r['opening'], passed=r['passed']))
    seeds, records = [], []
    for j, sha in zip(P['seed_indices'], P['seeds'][term], strict=True):
        path = base/f'r{j:03}'
        require(digest(path/'solution.npz') == sha, 'Source digest')
        x, v, veri = reload(t, path)
        seeds.append((point(t.opening, v), v))
        records.append(dict(path=path.name, **brief(t, path, x, v, veri, signature(t, x, v))))
    old, last = seeds
    fixed = float(last[0][1])
    high = src.covers(study)['april_primary']
    increment = S['start']
    reached, precise, previous_high = False, None, fixed
    attempts = []
    def hit(tag, args):
        rec, pair = attempt(t, dest/f'p{len(attempts):03}', tag, *args, original, code)
        attempts.append(rec)
        return pair
    reason = 'step budget'
    for j in range(S['attempts']):
        follow = hit('arc', predictor(old, last, increment))
        if follow is None:
            increment /= 2.
            if increment < S['min']:
                reason = 'step floor'
                break
            continue
        iterations = attempts[-1]['iterations']
        if not reached and (last[0][1]-high)*(follow[0][1]-high) <= 0.:
            hit('april_primary', bracket(last, follow, high))
            reached = True
        if previous_high > fixed and last[0][1] > fixed >= follow[0][1]:
            hi, lo = last, follow
            for k in range(3):
                exact = hit('repeat', bracket(hi, lo, fixed))
                if exact is not None:
                    a = audit.opening(t)
                    expected = read(base/'r007/audit.json')['opening']
                    t.opening = expected
                    b = audit.opening(t)
                    gap = float(np.max(abs(a-b)))
                    delta = float(abs(exact[0][0]-seeds[1][0][0]))
                    require(gap < S['pin_tolerance'] and t.opening == fixed, 'Same initial state')
                    precise = dict(path=attempts[-1]['path'], initial_gap=gap, log_spot_gap=delta,
                                   distinct=delta > 1.e-6)
                    break
                if k == 2:
                    break
                half = .5*np.linalg.norm(hi[0]-lo[0])
                middle = hit('bisect', predictor(lo, hi, -half))
                if middle is None:
                    break
                if middle[0][1] >= fixed:
                    hi = middle
                else:
                    lo = middle
            reason = 'returned' if precise else 'repeat failed'
            break
        old, last = last, follow
        previous_high = max(previous_high, float(last[0][1]))
        if iterations <= 4:
            increment = min(increment*1.5, S['max'])
    report = dict(term=term, source=prior, seeds=records, attempts=attempts, stopped=reason, exact=precise,
                  max_attained=previous_high, april_attempt=reached, sha256_lf=code, plan=P)
    write_json(dest/'result.json', report)
    return report


def check(r):
    check_hashes(r, FILES)
    term = r['term']
    require(r['plan'] == P and term in P['terms'] and [x['artifact'] for x in r['seeds']] == P['seeds'][term],
            'Preset and initial roots')
    trials = r['attempts']
    require([a['path'] for a in trials] == [f'p{i:03}' for i in range(len(trials))] and
            1 <= sum(x['tag'] == 'arc' for x in trials) <= S['attempts'], 'Attempt chronology')
    for point0 in [*r['seeds'], *trials]:
        if point0['passed']:
            require(point0['raw'] <= src.T['raw'] and point0['branches'] == 1168 and point0['floor'] > 0 and
                    point0['verification'] <= src.T['raw'] and point0['augmented'] > 0., 'Full verification')
    exact = r['exact']
    if exact:
        left, right = r['seeds'][1], trials[-1]
        require(r['stopped'] == 'returned' and right['tag'] == 'repeat' and right['passed'] and
                right['path'] == exact['path'] and exact['initial_gap'] <= S['pin_tolerance'] and
                left['cover'] == right['cover'] < r['max_attained'] and
                abs(left['logp']-right['logp']) == exact['log_spot_gap'] and
                exact['distinct'] == (exact['log_spot_gap'] > 1.e-6), 'Matched economic inputs')
    return r


def bundle(dest):
    reports = [check(read(dest/term/'result.json')) for term in P['terms'] if (dest/term/'result.json').is_file()]
    require(reports and reports[0]['term'] == 'worker', 'Primary attempt required')
    return dict(design=P, reports=reports, sha256_lf=fingerprints(FILES), estimated=False)


if __name__ == '__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('--study', type=Path)
    cli.add_argument('--dest', type=Path, required=True)
    cli.add_argument('--term', choices=P['terms'])
    cli.add_argument('--publish', action='store_true')
    args = cli.parse_args()
    if args.term:
        require(args.study and not args.publish, 'Run a term or publish a frozen bundle')
        check(run(args.study, args.dest/args.term, args.term))
    else:
        report = bundle(args.dest)
        if args.publish:
            write_json(OUT, report)
        else:
            require(read(OUT) == report, 'Expected #399 witnesses')
