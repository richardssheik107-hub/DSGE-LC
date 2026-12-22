"""Do proposed route contractions implicate the third technology or the spot price?"""
import argparse
import csv
from itertools import product
from pathlib import Path

import numpy as np

from . import outage_study as study
from .record import (VERIFY, check_hashes, close, digest, fingerprints, finish, measurement,
                     private_directory, read, require, write_json)

oc, on = study.oc, study.on
summer = oc.plant.summer
OUT = VERIFY/'lc_evidence_outage_support_20261223.json'
FILES = list(dict.fromkeys([*study.FILES, study.OUT, *summer.FILES, Path(__file__).resolve()]))
DATES = [f'2024-{i:02d}' for i in range(6, 10)]
TRAJECTORIES = ['mica', 'sc', 'salt']
OUTPUTS = ['q_'+k for k in TRAJECTORIES] + ['spot']
CALENDARS = {'dated': oc.TIMINGS,
             'broad': [(t, t-l) for t in range(5, 10) for l in study.PLAN['leads']]}
PLAN = dict(dates=DATES, timings={u: [list(z) for z in v] for u, v in CALENDARS.items()},
            outputs=OUTPUTS, units=['daily', 'monthly'], price=['average', 'last'],
            price_rule='CPI-deflated spot. Direction only. No same-month causal timing.',
            contrasts=['three_signs', 'three_ratio', 'average', 'last', 'joint_average', 'joint_last'],
            rule='All route declines can be mixed without an overall scale. '
                 'No increases, demand changes, rerouting rules or fitted innovation series. '
                 'Strict signs tested for price. Rounding windows for quantities only.')


def observations(base):
    summer.validate(read(summer.OUT))
    observed = oc.targets()
    panel = {r['month']: r for r in summer.cost.panel(base)}
    daily = measurement(base/'第一阶段_产业依据与方程检验/研究复核', 'daily_local.csv', '计算结果')
    dates = summer.rc.calendar_days(DATES)
    src = [panel[t] for t in DATES]
    bounds = []
    for item in TRAJECTORIES:
        q = [float(row[item+'_t']) for row in src]
        bounds.extend([summer.bounds(a, b, summer.PLAN['round_t']) for a, b in zip(q[:-1], q[1:], strict=True)])
    monthly = -np.array(bounds)[:, ::-1]
    rates = monthly + np.tile(np.diff(np.log(dates)), 3)[:, None]
    volumes = dict(daily=rates, monthly=monthly)
    price = []
    for row in src:
        p = sorted((v['date'], float(v['P'])) for v in daily if v['date'][:7]==row['month'] and v['P'])
        mean = float(row['monthly_spot'])
        close(np.mean([z[1] for z in p]), mean, 1.e-6)
        price.append([mean/float(row['cpi']), p[-1][1]/float(row['cpi'])])
    log_drop = -np.diff(np.log(price), axis=0)
    require(abs(log_drop).min()>1.e-8, 'Price close to zero')
    for key, val in volumes.items():
        require(np.all(val[:, 0]*val[:, 1]>0) and np.max(abs(val[:6]-observed[key]))<1.e-12,
                'Quantity signs or overlap')
    return dict(quantities={k: v.tolist() for k, v in volumes.items()},
                directions={name: np.sign(row).tolist()
                            for name, row in zip(PLAN['price'], log_drop.T, strict=True)})


def responses(root, audit):
    """Use only the registered first-order response file. Check every index."""
    file = root/'linear.csv'
    require(digest(file)==audit['local_sha256']['linear.csv'], 'Response file')
    with file.open(encoding='utf-8-sig', newline='') as f:
        source = csv.DictReader(f)
        for name in on.pd.NAMES:
            ans = {}
            for key in study.SCENARIOS:
                data = []
                for h in range(study.WINDOW+1):
                    row = next(source)
                    require(row['case']==name and (row['route'], int(row['lead']), int(row['duration']))==key
                            and int(row['h'])==h, 'Timing or experiment changed')
                    if h <= 9:
                        data.append([float(row[k]) for k in OUTPUTS])
                ans[key] = np.array(data)
            yield name, ans
        require(next(source, None) is None, 'Unregistered observations')


def window(response, calendar):
    rows, dates = [], []
    for route, (start, notice), duration in product(on.ROUTES, CALENDARS[calendar], study.PLAN['durations']):
        g = response[(route, start-notice, duration)]
        levels = np.array([g[t-notice] if t>=notice else np.zeros(len(OUTPUTS)) for t in range(6, 10)])
        rows.append(-np.diff(levels, axis=0).T.ravel())
        dates.append(f'{route}/{start}/{notice}/{duration}')
    return np.array(rows), dates


def exposure(X, sample, unit):
    bounds = np.array(sample['quantities'][unit])
    signed = np.sign(bounds[:, 0])
    weighted = X[:, :9]*signed
    yield 'three_signs', weighted, None
    yield 'three_ratio', weighted, np.sort(bounds*signed[:, None], axis=1)
    for name in PLAN['price']:
        signs = np.array(sample['directions'][name])
        combined = np.column_stack([weighted, X[:, 9:]*signs])
        yield name, combined, None
        yield 'joint_'+name, combined, np.sort(bounds*signed[:, None], axis=1)


def joint(Z, box):
    """Stack nine quantity boxes and three free price signs with a common slack."""
    lo, hi = box.T
    q, p = Z[:, :9], Z[:, 9:]
    return np.column_stack((np.vstack((q.T, -q.T, p.T)), np.r_[-lo, hi, np.zeros(3)]))


def certify_mixed(A, r):
    m, n = A.shape
    lam = oc.weights(r['mixture'], n-1)
    w = oc.weights(r['dual'], m)
    require(r['scale'] >= 0 and w@A[:, -1] < 1.e-9, 'Joint dual condition')
    gain = np.min(A @ np.r_[lam, r['scale']])
    upper = np.max(w @ A[:, :-1])
    close(gain, r['gap'], 1.e-9)
    close(gain, upper, 1.e-9)
    require(r['decision']==oc.verdict(gain, upper), 'Joint decision')
    return r


def solve_mixed(A):
    m, n = A.shape
    normal = np.r_[np.ones(n-1), 0.]
    opts = dict(method='highs', options={'primal_feasibility_tolerance': 1.e-10,
                'dual_feasibility_tolerance': 1.e-10})
    p = oc.program(np.r_[np.zeros(n), -1.], A_ub=np.column_stack([-A, np.ones(m)]),
                   b_ub=np.zeros(m), A_eq=np.r_[normal, 0.][None], b_eq=[1.],
                   bounds=[(0., None)]*n+[(None, None)], **opts)
    d = oc.program(np.r_[np.zeros(m), 1.], A_ub=np.column_stack([A.T, -normal]),
                   b_ub=np.zeros(n), A_eq=np.r_[np.ones(m), 0.][None], b_eq=[1.],
                   bounds=[(0., None)]*m+[(None, None)], **opts)
    require(p.success and d.success, 'Joint program')
    return certify_mixed(A, dict(mixture=p.x[:-2].tolist(), dual=d.x[:-1].tolist(),
                         scale=float(p.x[-2]), gap=float(-p.fun), decision=oc.verdict(-p.fun, d.fun)))


def july_bounds(X, labels):
    """July minus June log spot. Positive when a route shortage supports prices."""
    grouped = {}
    for start in range(5, 10):
        mask = [int(k.split('/')[1])==start for k in labels]
        p = -X[mask, 9]
        grouped[str(start)] = [float(p.min()), float(p.max())]
    return grouped


def compact(values):
    return {str(i): v for i, v in enumerate(values) if v!=0.}


def stored(cert):
    return dict(cert, mixture=compact(cert['mixture']), dual=compact(cert['dual']))


def unpack(cert, n, m):
    def restore(which, length):
        require(set(cert[which]).issubset({str(i) for i in range(length)}), 'Weight outside support')
        return oc.weights([cert[which].get(str(i), 0.) for i in range(length)], length).tolist()
    return dict(cert, mixture=restore('mixture', n), dual=restore('dual', m))


def check_case(name, curves, target, audit, outrows=None, checks=None):
    require(outrows is not None or checks is not None, 'Need output or certificate')
    results = {}
    for calendar in CALENDARS:
        X, labels = window(curves, calendar)
        if calendar=='dated':
            prev = audit['cases'][name]['calendar']['table']
            ref = np.array([[r[k] for k in oc.COORDS] for r in prev])
            require([r['timing'] for r in prev]==labels and np.max(abs(ref-X[:, :6]))<1.e-10,
                    'Dated scenarios changed')
        if outrows is not None:
            outrows.extend(dict(case=name, calendar=calendar, timing=k,
                                **{f'drop{i}': value for i, value in enumerate(row)})
                           for k, row in zip(labels, X, strict=True))
        for unit in PLAN['units']:
            for study_id, Z, box in exposure(X, target, unit):
                key = f'{calendar}/{unit}/{study_id}'
                if study_id.startswith('joint_'):
                    if checks is None:
                        results[key] = stored(solve_mixed(joint(Z, box)))
                    else:
                        certify_mixed(joint(Z, box), unpack(checks[key], len(X), 21))
                elif checks is None:
                    results[key] = stored(oc.solve(Z, box))
                else:
                    full = unpack(checks[key], len(X), Z.shape[1]*(1+(box is not None)))
                    oc.certificate(Z, full, box)
    if checks is None:
        results['july_spot'] = july_bounds(X, labels)
    else:
        for start, pair in july_bounds(X, labels).items():
            require(np.max(abs(np.array(pair)-checks['july_spot'][start]))<1.e-10, 'July direction')
    # Largest single calendar response in a 0.01-log local contraction, relative
    # to the most conservative absolute printed change. Bound holds by convexity.
    for unit in PLAN['units']:
        b = np.array(target['quantities'][unit])
        peak = study.STEP*abs(X[:, :9]).max(0)/np.min(abs(b), axis=1)
        if checks is None:
            results[unit+'_ratio_upper'] = peak.tolist()
        else:
            require(np.max(abs(peak-checks[unit+'_ratio_upper']))<1.e-9, 'Magnitude comparison')
    return results


def validate(v, replay=False):
    check_hashes(v, FILES)
    audit = study.validate(read(study.OUT))
    require(v['plan']==PLAN and list(v['cases'])==on.pd.NAMES and list(v['local_sha256'])==['directions.csv']
            and len(v['local_sha256']['directions.csv'])==64, 'Certificate inventory')
    sample = v['sample']
    for unit, src in oc.targets().items():
        box = np.array(sample['quantities'][unit])
        require(box.shape==(9, 2) and np.all(box[:, 0]*box[:, 1]>0)
                and np.max(abs(box[:6]-src))<1.e-12 and np.all(box[:, 1]>box[:, 0]),
                'Quantity target')
    offset = np.tile(np.diff(np.log(summer.rc.calendar_days(DATES))), 3)
    require(np.max(abs(np.array(sample['quantities']['monthly']) + offset[:, None]
                       - sample['quantities']['daily']))<1.e-12, 'Calendar mismatch')
    for label in PLAN['price']:
        z = np.array(sample['directions'][label])
        require(z.shape==(3,) and np.all(abs(z)==1), 'Price direction')
    for name, rec in v['cases'].items():
        bounds = np.array(list(rec['july_spot'].values()))
        require(len(rec)==27 and list(rec['july_spot'])==['5', '6', '7', '8', '9']
                and bounds.shape==(5, 2) and np.all(bounds[:, 1]>=bounds[:, 0]), 'Incomplete calendar')
        for unit in PLAN['units']:
            bounds = np.array(rec[unit+'_ratio_upper'])
            require(bounds.shape==(9,) and np.isfinite(bounds).all() and np.all(bounds>=0), 'Scale bound')
            for calendar, k in product(CALENDARS, PLAN['contrasts']):
                r = rec[f'{calendar}/{unit}/{k}']
                n = len(CALENDARS[calendar])*len(on.ROUTES)*len(study.PLAN['durations'])
                unpack(r, n, {'three_signs':9, 'three_ratio':18, 'average':12, 'last':12, 'joint_last':21, 'joint_average':21}[k])
                require(np.isfinite(r['gap']) and r['decision']==oc.verdict(r['gap'], r['gap']), 'Decision')
                if k.startswith('joint') or k=='three_ratio':
                    require(r['scale'] is not None and r['scale']>=0, 'Shape scale')
                else:
                    require(r['scale'] is None, 'Unexpected scale')
        if replay:
            # Optional original-equations tangent replay without the licensed panel.
            model = on.News(name)
            curves = {key: model.linear(on.shock(*key, study.WINDOW))[1][:10, [on.NAMES.index(k) for k in OUTPUTS]]
                      for key in study.SCENARIOS}
            check_case(name, curves, sample, audit, checks=rec)
    return v


def run(base, root, out):
    private_directory(out)
    audit = study.validate(read(study.OUT))
    sample = observations(base)
    v = dict(plan=PLAN, sha256_lf=fingerprints(FILES), sample=sample, cases={})
    table = []
    for name, curves in responses(root, audit):
        rec = check_case(name, curves, sample, audit, outrows=table)
        check_case(name, curves, sample, audit, checks=rec)
        v['cases'][name] = rec
    return finish(out, v, {'directions.csv': table})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ['base', 'root', 'out']:
        parser.add_argument('--'+key, type=Path)
    parser.add_argument('--publish', action='store_true')
    parser.add_argument('--replay', action='store_true')
    a = parser.parse_args()
    if a.base is None:
        require(not a.root and not a.out and not a.publish, 'No local inputs')
        validate(read(OUT), replay=a.replay)
        print('Model and direction certificates checked' if a.replay else 'Receipt only')
    else:
        require(a.root and a.out and not a.replay, 'Need local output and the saved experiment')
        v = validate(run(a.base, a.root, a.out))
        if a.publish:
            write_json(OUT, v)
        if OUT.exists():
            require(v==validate(read(OUT)), 'Local support changed')
        print('Local additional-route and spot checks complete')


if __name__=='__main__':
    main()
