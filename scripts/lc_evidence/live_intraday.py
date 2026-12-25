"""#392. Joint adjacent-spread feasibility with a single quotation per day and expiry."""
import argparse
from itertools import product
from pathlib import Path
import warnings

import numpy as np
from scipy import sparse
from scipy.optimize import linprog, OptimizeWarning

from . import live_striptest as strip, emp_steel_timing_source as quotes
from .record import (ROOT, VERIFY, check_hashes, digest, fingerprints, months, private_directory,
                     read, require, rows, write_csv, write_json)

DOC = ROOT/'references/lc_evidence_live_intraday_20261225.json'
OUT = VERIFY/DOC.name
P = read(DOC)
FILES = list(dict.fromkeys([*strip.FILES, strip.OUT, *quotes.FILES, DOC, Path(__file__).resolve()]))
TIMES = months(*P['sample'])
T = P['gates']
UNITS = 1.e4
RANKS = range(1, 11)


def observations(run, base):
    clocks, _, raw, _ = quotes.market(run)
    anchor = rows(base/'strip.csv', read(strip.prev.curve.OUT)['local_sha256']['strip.csv'])
    records = {r['day']: r for r in anchor}
    dates = {m: [d for d in clocks if d.startswith(m)] for m in TIMES}
    table, flags, arrays = [], {}, {}
    for rank in RANKS:
        block = np.empty((len(TIMES), 4, 4))
        for i, m in enumerate(TIMES):
            day = dates[m][rank-1]
            control = records[day]
            require(int(control['rank']) == rank, 'Trading clock')
            for j in range(4):
                k = str(j+1)
                code = 'LC'+quotes.shift(m, j+1)[2:].replace('-', '')
                row = raw[code][day]
                c, s, low, high, qty, oi = [float(row[u]) for u in 'cslhvp']
                require(code == control['code'+k] and low <= c <= high and min(s, low, qty, oi) > 0 and
                        [c, s, qty, oi] == [float(control[u+k]) for u in
                                           ('close', 'settle', 'vol', 'interest')] and
                        (low <= s <= high) == bool(int(control['in_range'+k])), 'Quote or liquidity')
                table.append(dict(rank=rank, date=day, leg=k, contract=code, close=c, settle=s,
                                  low=low, high=high, volume=qty, oi=oi, abnormal=int(not low <= s <= high)))
                block[i, j] = [c, s, low, high]
        c, s, low, high = block.transpose(2, 0, 1)
        bad = (s < low) | (s > high)
        affected = bad[:-1, 1:].any(1) | bad[1:, :-1].any(1)
        flags[str(rank)] = dict(quotes=int(bad.sum()), links=int(affected.sum()))
        arrays[rank] = bounds(c, s, low, high)
    return arrays, flags, table


def bounds(c, s, low, high):
    require(c.shape == s.shape == low.shape == high.shape and
            (low <= c).all() and (c <= high).all() and min(low.min(), s.min()) > 0., 'Observed box')
    left, right = np.minimum(c, s), np.maximum(c, s)
    return {name: (np.log(lo), np.log(hi)) for name, (lo, hi) in zip(P['scenarios'],
            [(c, c), (s, s), (left, right), (np.maximum(left, low), np.minimum(right, high)),
             (low, high)], strict=True)}


def shape(prices):
    return np.diff(prices[1:, :3]-prices[:-1, 1:], axis=1)


def calendar(n):
    """Column t*4+j is reused by all returns and both slope differences."""
    a = np.zeros((2*(n-1), 4*n))
    for t, leg in product(range(n-1), range(2)):
        a[2*t+leg, 4*t+leg+np.array([1, 2, 4, 5])] = [1., -1., -1., 1.]
    return a


class Envelope:
    """Eliminate an arbitrary level in each link. Retain correlated signs and a joint bias."""
    def __init__(self, G, free, n=26):
        self.G, self.free, self.n = np.asarray(G), bool(free), n
        require(self.G.shape[0] == 2 and np.isfinite(G).all() and n >= 2, 'Generator map')
        k = self.G.shape[1]
        D = self.D = calendar(n)
        columns = [sparse.csr_matrix(D), sparse.kron(sparse.eye(n-1), -self.G*UNITS)]
        if free:
            columns.append(sparse.csr_matrix(-np.tile(np.eye(2), (n-1, 1))))
        matrix = sparse.hstack(columns)
        self.A = sparse.hstack([sparse.vstack([matrix, -matrix]), -np.ones((4*(n-1), 1))],
                               format='csc')
        self.objective = np.zeros(self.A.shape[1])
        self.objective[-1] = 1.
        rest = [(-1., 1.)]*((n-1)*k)+([(-np.inf, np.inf)]*2 if free else [])+[(0., np.inf)]
        self.bounds = np.array([(0., 0.)]*(4*n)+rest)

    def solve(self, lower, upper):
        require(lower.shape == upper.shape == (self.n, 4) and (lower <= upper).all(), 'Box dimensions')
        mid = (lower+upper)/2
        half = (upper-lower)/2
        rhs = shape(mid).ravel()*UNITS
        self.bounds[:4*self.n, 1] = half.ravel()*UNITS
        self.bounds[:4*self.n, 0] = -half.ravel()*UNITS
        # SciPy forwards these two additional HiGHS controls to the solver.
        with warnings.catch_warnings():
            warnings.filterwarnings('ignore', category=OptimizeWarning,
                                    message='Unrecognized options detected: .*threads.*parallel.*')
            r = linprog(self.objective, A_ub=self.A, b_ub=np.r_[-rhs, rhs], bounds=self.bounds,
                        method='highs-ds', options={'threads': 1, 'parallel': False,
                        'primal_feasibility_tolerance': T['solver'],
                        'dual_feasibility_tolerance': T['solver']})
        require(r.success, 'Intraday program: '+str(r.message))
        n = self.n
        start = 4*n
        end = start+(n-1)*self.G.shape[1]
        quotes = mid+r.x[:start].reshape(n, 4)/UNITS
        signs = r.x[start:end].reshape(n-1, -1)
        shift = r.x[end:end+2]/UNITS if self.free else np.zeros(2)
        value = float(r.fun/UNITS)
        # For Ax <= -rhs + delta, projection normals are the NONNEGATIVE
        # multipliers on the upper residual less those on the lower residual.
        p = np.diff(r.ineqlin.marginals.reshape(2, n-1, 2), axis=0)[0]
        if self.free:
            p -= p.mean(0)
        p /= max(1., abs(p).sum())
        # Lower bound for every feasible tape: P(D mid) minus support of
        # each shared price cell and the monthly common vectors of factors.
        low = ((p*shape(mid)).sum()-abs(p.ravel()@self.D)@half.ravel()-abs(p@self.G).sum())
        dev = shape(quotes)-signs@self.G.T-shift
        primal = max(0., float((lower-quotes).max()), float((quotes-upper).max()),
                     float(abs(signs).max()-1.), float(abs(dev).max()-value), -value)
        gap = abs(float(low)-value)
        dual = max(0., float(abs(p).sum()-1.), float(abs(p.sum(0)).max()) if self.free else 0.)
        require(max(gap, primal, dual) <= T['dual'], 'Incomplete primal or dual witness')
        return dict(value=value, lower=float(low), primal=primal, gap=gap, dual=dual), (quotes, signs, shift, p)


def policy(live, label, record):
    i = record['index']
    if record['family'] == 'timing':
        path = live/('分期解'+label)/f's{i:02}.npz'
    else:
        parts = {'A': 5, 'B': 4}[label]
        path = live/('双标尺'+label)/str(i % parts)/f'p{i:03}.npz'
    require(digest(path) == record['policy'], 'Policy before pricing')
    with np.load(path, allow_pickle=False) as z:
        return strip.generators(z)


def distribution(values):
    x = np.asarray(values)
    return dict(n=len(x), feasible=int((x <= T['feasible']).sum()),
                minimum=float(x.min()), median=float(np.median(x)), maximum=float(x.max()))


def summarize(results):
    summary = {}
    for rank in RANKS:
        groups = {}
        for scenario, shift in product(P['scenarios'], P['offset']):
            v = [r for r in results if (r['rank'], r['scenario'], r['offset']) == (rank, scenario, shift)]
            cohorts = {'timing': [r for r in v if r['family'] == 'timing'],
                       'supply': [r for r in v if r['family'] == 'supply']}
            if rank == P['primary']:
                cohorts['unique'] = [r for r in v if r['family'] == 'timing' or
                                     r['index'] not in strip.prev.tim.PARENTS]
            groups[scenario+'_'+shift] = {k: distribution([r['value'] for r in a])
                                          for k, a in cohorts.items()}
        summary[str(rank)] = groups
    return summary


def run(run, live, label, out):
    out = private_directory(out)
    reference = strip.validate(read(strip.OUT))
    data, flags, table = observations(run, live/('曲线'+label))
    old = rows(live/('三合约'+label)/'panels.csv', reference['local_sha256']['panels.csv'])
    original = {(r['family'], int(r['index']), int(r['rank']), r['quote']): r
                for r in old if r['quote'] != 'within' and r['months'] == '26'}
    results = []
    count = (216+9*58)*10
    same = {}
    errors = dict(anchors=0., nesting=0., duplicate=0.)
    reports = {key: np.zeros((count, *dims)) for key, dims in
               [('levels', (26, 4)), ('innovations', (25, 8)), ('shift', (2,)), ('dual', (25, 2))]}
    for entry in reference['scenarios']:
        family, i = entry['family'], entry['index']
        full = family == 'timing' or i in P['supply_checks']
        G = policy(live, label, entry)
        fixed = {}
        for mode in P['offset']:
            solver = Envelope(G, mode == 'free')
            for rank in RANKS if full else [P['primary']]:
                values = {}
                for scenario in P['scenarios']:
                    row, (tape, shocks, bias, dual) = solver.solve(*data[rank][scenario])
                    j = len(results)
                    results.append(dict(family=family, index=i, rank=rank, scenario=scenario, offset=mode, **row))
                    reports['levels'][j] = tape
                    reports['innovations'][j, :, :G.shape[1]] = shocks
                    reports['shift'][j] = bias
                    reports['dual'][j] = dual
                    values[scenario] = row['value']
                    if scenario in ('close', 'settle'):
                        prior = original[family, i, rank, scenario]
                        compare = float(prior['add' if mode == 'free' else 'maximum'])
                        errors['anchors'] = max(errors['anchors'], abs(compare-row['value']))
                    if mode == 'free':
                        errors['nesting'] = max(errors['nesting'], row['value']-fixed[rank][scenario])
                for key in ('between', 'intersection', 'range'):
                    errors['nesting'] = max(errors['nesting'], values[key]-values['close'])
                errors['nesting'] = max(errors['nesting'], values['between']-values['settle'],
                                        values['between']-values['intersection'],
                                        values['range']-values['intersection'])
                if family == 'timing' and strip.prev.tim.CASES[i][1] == 'original':
                    same[strip.prev.tim.CASES[i][0], rank, mode] = values
                if family == 'supply' and i in reference['same']:
                    pair = same[i, rank, mode]
                    errors['duplicate'] = max(errors['duplicate'], max(
                        abs(values[k]-pair[k]) for k in P['scenarios']))
                if mode == 'fixed':
                    fixed[rank] = values
        if i % 20 == 0:
            print(family, i, len(results), flush=True)
    require(len(results) == count and max(errors.values()) <= T['identity'], 'Design or anchor mismatch')
    file = out/'witness.npz'
    with file.open('xb') as u:
        np.savez_compressed(u, **reports)
    write_csv(out/'quotes.csv', table)
    write_csv(out/'runs.csv', results)
    record = dict(sha256_lf=fingerprints(FILES), plan=P, flags=flags, groups=summarize(results),
                  count=count, errors=errors, maxima={k: max(r[k] for r in results)
                  for k in ('primal', 'dual', 'gap')}, local_sha256={k: digest(out/k)
                  for k in ('quotes.csv', 'runs.csv', 'witness.npz')})
    write_json(out/'audit.json', record)
    return record


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    for arg in ('run', 'live', 'out'):
        parser.add_argument('--'+arg, type=Path, required=True)
    parser.add_argument('--label', choices=('A', 'B'), default='A')
    parser.add_argument('--public', action='store_true')
    args = vars(parser.parse_args())
    save = args.pop('public')
    report = run(**args)
    if save:
        write_json(OUT, report)
    print(report['maxima'], report['groups']['10']['intersection_free'], flush=True)
