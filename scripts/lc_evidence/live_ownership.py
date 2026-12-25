"""#395. Identify feasible smelter-stock measurements without changing the trees or weights."""
import argparse
from itertools import product
from pathlib import Path

import numpy as np

from . import emp_supply, live_cap, live_replay as old, live_cover as cover, live_zero as zero
from .record import (ROOT, VERIFY, check_hashes, digest, fingerprints, finish, months,
                     private_directory, read, require, rows, write_json)

PLAN = ROOT/'references/lc_evidence_live_ownership_20261225.json'
OUT, P = VERIFY/PLAN.name, read(PLAN)
T = P['tol']
EXTRA = PLAN.with_name('lc_evidence_live_ownership_support_20261225.json')
FILES = list(dict.fromkeys([*old.FILES, old.OUT, cover.OUT, zero.OUT, PLAN, EXTRA, Path(__file__).resolve()]))
END = months('2024-08', '2025-09')
KEYS = ('lag', 'now', 'fixed', 'level', 'cover_change', 'all_lag', 'all_level')
MAP = (0, 1, 2, 3, 4, 0, 3)
PRIMARY = ('material_622', 2, 1, 'both')


def bounds(tau):
    return {'gross': ((1., 1.), (1., 1.)), 'producer': ((1., 1.), (1.-tau, 1.-tau)),
            'free': ((1., 1.), (0., 0.)), 'protected': ((0., 0.), (1., 1.)),
            'all_own': ((1., 1.), (1.-tau, 1.)), 'all_free': ((1., 1.), (0., 1.)),
            'box': ((0., 1.), (0., 1.)), 'cone': ((0., np.inf), (0., np.inf))}


def project(X, y, region):
    """Exact two-column projection. Check the interior and all nonempty edges."""
    lo, hi = np.array(region).T
    beta = np.linalg.lstsq(X, y, rcond=None)[0]
    candidates = [np.clip(beta, lo, hi)]
    for j in range(2):
        k = 1-j
        den = X[:, k]@X[:, k]
        for v in sorted(set(region[j])):
            if not np.isfinite(v):
                continue
            b = np.empty(2)
            b[j] = v
            slope = (X[:, k]@(y-X[:, j]*v))/den if den > 0 else lo[k]
            b[k] = np.clip(slope, lo[k], hi[k])
            candidates.append(b)
    b = min(candidates, key=lambda c: np.sum((X@c-y)**2))
    grad = X.T@(X@b-y)
    error = float(abs(b-np.clip(b-grad, lo, hi)).max())
    require(error <= T['kkt'] and np.isfinite(b).all(), 'Two-dimensional projection')
    return b, error


def ceiling(X, y):
    """Max strict matches over nonnegative rays. Normalize a+b=1 for directions only."""
    a, b = X.T
    different = a != b
    cut = -b[different]/(a-b)[different]
    cut = np.unique(np.r_[0., cut[(cut > 0.) & (cut < 1.)], 1.])
    ratio = np.r_[cut, (cut[1:]+cut[:-1])/2.]
    # Zero has no sign. Use the exact inequalities at both endpoints and interiors.
    matches = (X@np.stack([ratio, 1.-ratio])*y[:, None] > 0)
    impossible = (X*y[:, None] <= 0).all(1)
    return int(matches.sum(0).max()), impossible


def rms(x):
    return float(np.sqrt(np.mean(x*x)))


def signed(x, y):
    return int(((x*y > 0.) & (abs(x) > T['sign']) & (abs(y) > T['sign'])).sum())


def survey(study, label):
    panel = old.data.panel(study)
    live = study/'实据校核_20261225'
    source = live/('覆盖'+label)
    ref = read(cover.OUT)
    require(ref == read(source/'audit.json'), 'Coverage archive')
    c = rows(source/'coverage.csv', ref['local_sha256']['coverage.csv'])
    require([r['month'] for r in c] == months('2023-06', '2025-09'), 'Production calendar')
    for a, b in zip(panel, c[11:], strict=True):
        require(a['month'] == b['month'] and a['label'] == b['label'] and
                a['U'] == float(b['smelter_t']) and a['q'] == float(b['primary_t']), 'Crosswalk')
    q0 = np.median([float(r['primary_t']) for r in c[:11]])
    q = np.array([p['q'] for p in panel])
    allq = np.array([float(row['total_t']) for row in c[11:]])
    u = np.array([p['U'] for p in panel])
    require(q0 > 0 and min(q) > 0 and min(u) > 0 and (allq >= q).all(), 'Physical units')
    change = np.diff(u)
    target = np.column_stack([change/q[:-1], change/q[1:], change/q0, u[1:]/q[1:],
                              np.diff(u/q), change/allq[:-1], u[1:]/allq[1:]])[2:]
    require(target.shape == (14, 7) and [p['month'] for p in panel[3:]] == END, 'Last link')
    return panel, target


def archive(live, case):
    k, mode, term = case
    if k:
        return live/'时序树A'/f's{k:02}'/mode/term/'d5'
    if mode == 'free':
        return live/'库存底线A'/'c006'/term/'d5'/'direct'
    return live/'限仓树A/c006/near'/term/'d5'


def peak(*xs):
    return max(float(np.max(abs(x))) for x in xs)


def stock(m, x, v):
    y = m.positive_anchor*np.exp(v[:, :m.npositive])
    a = m.p.inventory_survival
    q, c, spot, price, ci, i = y[:, [0, 2, 4, 5, 8, 17]].T
    i = i-m.qref
    h = m.e*((1.-m.late)*c+m.late*x[:, 5])/a
    oldfree = x[:, 18]
    rush = m.u*np.maximum(0., m.share*(q+a*oldfree-i-h)-a*oldfree)
    require(i.min() >= -T['corner'] and min(q.min(), h.min(), (h+i).min()) > 0, 'Stock domain')
    return dict(q=q, c=c, spot=spot, price=price, ci=ci, i=i, h=h, old=oldfree, rush=rush)


def balance(m, x, v, goods, next_x, future):
    """Verify ownership, survival and inventory Euler terms at all dynamic nodes."""
    a, d, s, k = m.p.inventory_survival, m.share, m.tau, m.kI
    p, g, f = m.p, goods, future
    n = len(x)
    h = v[:, m.npositive:m.npositive+2]
    z = m.recover(x, m.positive_anchor*np.exp(v[:, :m.npositive]),
                  np.column_stack([h, -h.sum(1)]))
    z = live_cap.dispatch(m, z, v[:, -6:]*m.c0.spot)
    collateral = z['next_bonds'][:, 3]*z['bond_price']-z['collateral']*g['spot']*abs(h.sum(1))
    require(min(collateral) > 0, 'Positive collateral room')
    i, early, q = g['i'], g['h'], g['q']
    fresh = (1.-m.e)*x[:, 19]
    err = peak(i-z['inv'], i+early-z['physical'], s*early-z['client'],
               (1.-s)*early-z['earmarked'], z['toll']-s*fresh-s*early,
               q-z['toll']+a*g['old']-i-z['ds']-(1.-s)*(early+fresh),
               q+a*g['old']+m.e*x[:, 19]-z['physical']-z['ds']-x[:, 19],
               a*early[:, None]-m.e*next_x[:, 19].reshape(n, 8),
               i[:, None]-next_x[:, 18].reshape(n, 8), g['rush']-z['U'],
               h[:, None, :]-next_x[:, 14:16].reshape(n, 8, 2),
               g['price'][:, None]-next_x[:, 16].reshape(n, 8),
               next_x[:, 3].reshape(n, 8)-p.shock_persistence[3]*x[:, 3, None]-p.shock_scales[3])
    w = p.beta*(g['ci'][:, None]/f['ci'].reshape(n, 8))**p.gamma[1]
    def pv(field):
        return (w*field.reshape(n, 8)).mean(1)
    carry = g['spot']-a*pv(f['spot'])
    service = -d*g['rush']-a*(1.-d)*pv(f['rush'])
    adjust = k*(i-g['old']-pv(f['i']-f['old']))
    store = p.storage_linear+p.storage_quadratic*i
    gap = carry+service+adjust+store
    contact = abs(i) <= T['corner']
    dual = peak(i*gap, np.minimum(i, gap), np.where(contact, 0., gap))
    require(max(err, dual) <= T['raw'], 'Ledger or E24')
    return dict(ledger=err, dual=dual, collateral=float(min(collateral)), zero=int(contact.sum()),
                strict=int((contact & (gap > T['raw'])).sum())), np.column_stack(
                    [carry, service, adjust, store, gap])/g['spot'][:, None]


def tree(live, m, case, trial):
    path = archive(live, case)
    rec = read(path/'audit.json')
    require(rec['passed'] and rec['depth'] == 5 and trial['passed'] and
            rec.get('source', rec.get('policy')) == trial['policy'] and
            rec['artifact'] == trial['solution'] == digest(path/'solution.npz'), 'Archive')
    with np.load(path/'solution.npz', allow_pickle=False) as data:
        x = [data[f'x{j}'] for j in range(6)]
        v = {j: data[f'v{j}'] for j in (2, 3, 4, 5)}
    blocks = np.stack([np.repeat(x[j+1][:, :2], 8**(3-j), axis=0)-
                       np.repeat(x[j][:, :2], 8**(4-j), axis=0)*m.p.shock_persistence[:2]
                       for j in range(4)], axis=1)
    signs = zero.histories(m.eps[1::2], 4)
    schedule = old.schedule(signs, trial['scale'], old.news.kernel(trial['profile']))
    require(peak(blocks-schedule) <= T['replay'], 'Shocks recovered from state changes')
    data = {j: stock(m, x[j], v[j]) for j in (2, 3, 4, 5)}
    records, components = {}, {}
    for j in (3, 4):
        records[str(j)], components[j] = balance(m, x[j], v[j], data[j], x[j+1], data[j+1])
        last = data[j-1]
        err = peak(np.repeat(m.p.inventory_survival*last['h'], 8)-m.e*x[j][:, 19],
                   np.repeat(last['i'], 8)-x[j][:, 18])
        require(err <= T['raw'], 'Protected and free goods inherited intact')
        records[str(j)]['inherited'] = err
    q0 = m.c0.q
    f, g = data[3], data[4]
    prev = {key: np.repeat(val, 8) for key, val in f.items()}
    oldlevels, now = [np.column_stack([a['i'], a['h']]) for a in (prev, g)]
    diff = now-oldlevels
    lag, current = prev['q'][:, None], g['q'][:, None]
    panel = np.stack([diff/lag, diff/current, diff/q0, now/current, now/current-oldlevels/lag], axis=1)
    outcome = np.column_stack([np.log(g['spot']/prev['spot']), np.log(g['q']/prev['q']),
                               np.log(now.sum(1)/oldlevels.sum(1)), np.log(g['price']/g['spot'])])
    corner = abs(g['i']) <= T['corner']
    require(records['4']['zero'] == trial['zeros'], 'Zero histories')
    groups = {}
    for sequence in signs[corner]:
        key = '/'.join(zero.code(sequence[:, j]) for j in (0, 1))
        groups[key] = groups.get(key, 0)+1
    def span(x):
        return [float(x.min()), float(x.max())]
    info = dict(stages=records, demand_cost=groups, gross_min=float(now.sum(1).min()),
                protected_over_q=span(now[corner, 1]/g['q'][corner]) if corner.any() else None,
                components=[span(x[corner]) for x in components[4].T] if corner.any() else None)
    return panel, blocks, outcome, corner, components[4], info



def compare(X, y, tau, detailed=False):
    """All reported optima are ex-post lower bounds, not fitted observation rules for use."""
    res = {}
    loss = rms(y)
    require(loss > 0., 'Scale')
    directions, impossible = ceiling(X, y)
    lo, hi = np.minimum(X, 0.).sum(1), np.maximum(X, 0.).sum(1)
    outside = (y < lo-T['sign']) | (y > hi+T['sign'])
    for name, region in bounds(tau).items():
        pair, gap = project(X, y, region)
        fitted = X@pair
        error = rms(fitted-y)
        if detailed:
            res[name] = dict(a=float(pair[0]), b=float(pair[1]), rmse=error,
                             nrmse=error/loss, mae=float(abs(fitted-y).mean()),
                             signs=signed(fitted, y), kkt=gap)
        else:
            res[name] = error/loss
    intervals = rms(np.clip(y, lo, hi)-y)
    if detailed:
        return dict(loss=loss, impossible=int(impossible.sum()), max_direction=directions,
                    outside=int(outside.sum()), flexible=intervals/loss, fit=res)
    return dict(**res, flexible=intervals/loss, impossible=int(impossible.sum()),
                outside=int(outside.sum()), max_direction=directions)


def pack(X, target):
    y = target[:, 0]
    gross = X.sum(1)
    impossible = (X*y[:, None] <= 0).all(1)
    lo, hi = np.minimum(X, 0.).sum(1), np.maximum(X, 0.).sum(1)
    wrong = (y < lo-T['sign']) | (y > hi+T['sign'])
    return X, y, gross, impossible, wrong


def calendar(X, target, weights, corner, panel, g, case):
    a, y, gross, impossible, wrong = pack(X[:, 0], target)
    mass = weights@corner
    empty = weights@(corner*panel[:, 0].sum(1))
    remain = weights@((~corner)*panel[:, 0].sum(1))
    require(peak(gross-empty-remain) <= T['replay'], 'Corner attribution')
    ids = [int(np.argmax(abs(y))), int(np.argmax(abs(y-gross))), int(np.argmax(mass))]
    tab = []
    for j, t in enumerate(END):
        rec = dict(**case, month=t, impossible=int(impossible[j]), outside=int(wrong[j]),
                   mass=mass[j], corner_contribution=empty[j], interior_contribution=remain[j],
                   opportunity_contribution=(weights[j]*corner)@g[:, -1])
        for n, (k, r) in enumerate(zip(KEYS, MAP, strict=True)):
            rec.update({k+'_U': target[j, n], k+'_I': X[j, r, 0], k+'_H': X[j, r, 1]})
        tab.append(rec)
    rec = dict(largest_change=END[ids[0]], worst_raw=END[ids[1]], peak_month=END[ids[2]],
               mean_zero=float(mass.mean()), max_zero=float(mass.max()),
               corner_rms=rms(empty), interior_rms=rms(remain),
               peak_corner_contribution=float(np.max(abs(empty))),
               corner_gap_weighted=float((weights@(corner*g[:, -1])).sum()/mass.sum()) if mass.sum() else None,
               half=[dict(raw=rms(gross[k:k+7]-y[k:k+7])/rms(y[k:k+7]),
                          directions=ceiling(a[k:k+7], y[k:k+7])[0]) for k in (0, 7)])
    return rec, tab


def summary(results):
    def extent(z):
        return [float(min(z)), float(np.median(z)), float(max(z))]
    out = {}
    for k in ('gross', 'producer', 'free', 'protected', 'all_own', 'all_free', 'box',
              'cone', 'flexible', 'impossible', 'outside', 'max_direction'):
        out[k] = extent([u[k] for u in results])
    out['n'] = len(results)
    return out


def support(components, X, target, tau):
    # Additional diagnostics registered after the conditional-mean comparison.
    level = components[:, 3].sum(1)
    change = components[:, 0]
    lo = float(np.minimum(change, 0.).sum(1).min())
    hi = float(np.maximum(change, 0.).sum(1).max())
    outside = (target[:, 0] < lo-T['sign']) | (target[:, 0] > hi+T['sign'])
    result = dict(maximum=float(level.max()), minimum=float(level.min()),
                  shortfall_lower=[float(np.floor(100*(target[:, j].min()-level.max()))/100)
                                   for j in (3, 6)],
                  change=[lo, hi], outside=int(outside.sum()))
    for j in (0, 3):
        y = target[:, j]
        design = X[:, j]
        result[KEYS[j]] = compare(design-design.mean(0), y-y.mean(), tau)
    return result


def run(study, label, dest):
    private_directory(dest)
    panel, target = survey(study, label)
    live = study/'实据校核_20261225'
    folder = live/('实绩代入'+label)
    baseline = old.validate(read(old.OUT))
    require(read(folder/'audit.json') == baseline, 'Replay generation')
    files = baseline['local_sha256']
    central = rows(folder/'paths.csv', files['paths.csv'])
    previous = rows(folder/'scores.csv', files['scores.csv'])
    require(len(central) == 12*4*14 and len(previous) == 12*384, 'Unaltered comparison grid')
    prior = {(r['profile'], r['mode'], r['term'], r['proxy'], int(r['memory']),
              float(r['width']), r['role']): r for r in previous if r['spot']=='spot' and r['quote']=='close'}
    require(len(prior) == 12*96, 'Full sensitivity')
    m = emp_supply.Local(0).core
    demand, cost = old.news.filtered(), read(old.tree.sc.cost.OUT)['settings']['composite']['sigma']
    all_scores, dates, central_log, reports = [], [], [], []
    worst = 0.
    for case, trial in zip(old.TRIALS, baseline['trials'], strict=True):
        outputs, shocks, y, corner, components, counts = tree(live, m, case, trial)
        profile, mode, term = old.SCHEDULE[case[0]], case[1], case[2]
        tag = dict(profile=profile, mode=mode, term=term)
        require(all(trial[k] == v for k, v in tag.items()), 'Ordering')
        scores = {}
        for name, lag in product(old.P['proxies'], old.P['memory']):
            d, c = old.deviations(shocks, old.windows(panel, name), (demand[name], cost), lag)
            for width, role in product(old.P['width'], old.P['roles']):
                key = (name, lag, width, role)
                w = old.kernel(d, c, role, width)
                X = (w@outputs.reshape(4096, 10)).reshape(14, 5, 2)
                predicted, mass = w@y, w@corner
                neff = 1./(w*w).sum(1)
                record = prior[profile, mode, term, *key]
                actual = old.observed(panel, 'spot', 'close')
                original = rms(predicted[:, 2]-actual[:, 2])
                worst = max(worst, abs(original-float(record['upstream_rmse'])),
                            abs(mass.mean()-float(record['mean_mass'])), abs(neff.min()-float(record['min_n'])))
                main = compare(X[:, 0], target[:, 0], m.tau)
                all_scores.append(dict(**tag, proxy=name, memory=lag, width=width, role=role,
                                       prior_log_rmse=original, mass=mass.mean(), **main))
                if key[:3] == PRIMARY[:3]:
                    old_rows = [r for r in central if (r['profile'], r['mode'], r['term'], r['role']) ==
                                (profile, mode, term, role)]
                    require([r['end'] for r in old_rows] == END, 'History dates')
                    check = np.column_stack([predicted, neff, mass])
                    retained = np.array([[float(r[k]) for k in [*old.KEYS, 'neff', 'share']] for r in old_rows])
                    worst = max(worst, peak(check-retained))
                    central_log.extend(old_rows)
                if key == PRIMARY:
                    for j, (metric, index) in enumerate(zip(KEYS, MAP, strict=True)):
                        scores[metric] = compare(X[:, index], target[:, j], m.tau, True)
                    pair = np.concatenate([X[:, 0], X[:, 3]])
                    truth = np.r_[target[:, 0], target[:, 3]]
                    joint, kkt = project(pair, truth, bounds(m.tau)['box'])
                    residual = (pair@joint-truth).reshape(2, 14)
                    joint_score = dict(pair=joint.tolist(), change=rms(residual[0]), level=rms(residual[1]),
                                       combined=rms(residual), kkt=kkt)
                    dated, detail = calendar(X, target, w, corner, outputs, components, tag)
                    extra = support(outputs, X, target, m.tau)
                    dates.extend(detail)
        reports.append(dict(**tag, solution=trial['solution'], original=trial['central']['both']['rmse'][2],
                            tree=counts, checks=scores, joint=joint_score, calendar=dated, support=extra))
        print(case, counts['stages']['4']['zero'], flush=True)
    require(len(reports)==12 and len(dates)==168 and len(central_log)==672 and len(all_scores)==1152 and
            worst <= T['replay'], 'Score replay '+str(worst))
    groups = dict(all=summary(all_scores),
                  conditional=summary([r for r in all_scores if r['role'] == 'both']),
                  central=summary([r for r in all_scores if tuple(r[k] for k in
                                  ('proxy','memory','width','role')) == PRIMARY]))
    shared = {k: [t for t in END if sum(r[k] for r in dates if r['month']==t) == 12]
              for k in ('impossible', 'outside')}
    return finish(dest, dict(sha256_lf=fingerprints(FILES), plan=P, tau=float(m.tau), shared=shared,
                  replay=float(worst), cases=reports, sensitivity=groups),
                  {'original.csv': central_log, 'months.csv': dates, 'bounds.csv': all_scores})


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--study', type=Path, required=True)
    parser.add_argument('--label', choices=('A', 'B'), default='A')
    parser.add_argument('--dest', type=Path, required=True)
    parser.add_argument('--public', action='store_true')
    args = vars(parser.parse_args())
    certify = args.pop('public')
    result = run(**args)
    if certify:
        write_json(OUT, result)
    print(result['replay'], result['sensitivity']['central'])
