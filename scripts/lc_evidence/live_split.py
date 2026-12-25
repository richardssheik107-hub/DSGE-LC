"""Two observed inventory stages and the term structure, fixed retrospective panel."""
import argparse
from itertools import product
from math import log
from pathlib import Path

import numpy as np

from . import live_stock as stock
from .record import (ROOT, VERIFY, check_hashes, close, digest, fingerprints, finish, months,
                     private_directory, read, require, rows, write_json)

PLAN = ROOT/'references/lc_evidence_live_split_plan_20261225.json'
require(digest(PLAN, True) == '50f8e00003f5d95558dac09c9eb2edcd93848e5a0f08d99826b86dca98e53573',
        'Changed split design')
RULE = read(PLAN)
MONTHS = months(*RULE['months'])
CURVE = VERIFY/'lc_evidence_live_curve_20261225.json'
FILES = [Path(__file__).resolve(), PLAN, CURVE, stock.OUT, *stock.FILES]
OUT = VERIFY/'lc_evidence_live_split_20261225.json'
PRICES = ['b', 's', 'k']
STOCKS = ['U', 'D', 'O', 'T', 'A', 'R', 'W', 'V', 'I']
LEVELS = ['dU', 'dD', 'dT', 'C', 'B', 'X']
CHECK = ['U', 'D', 'T', 'R', 'W', 'V', 'X', 'I']


def load(study):
    """Return dict indexed by rank, then 17 dated levels in tons, yuan/ton and CPI index units."""
    stock.verify(read(stock.OUT))
    panel, ends, _, _, _ = stock.load(study)
    strip = rows(study/'实据校核_20261225/曲线A/strip.csv', read(CURVE)['local_sha256']['strip.csv'])
    output = {}
    for rank in RULE['ranks']:
        tape = [x for x in strip if int(x['rank']) == rank and x['month'] in MONTHS]
        require([x['month'] for x in tape] == MONTHS, 'Daily/weekly support')
        out = []
        for x, y in zip(tape, panel[rank][:17], strict=True):
            t = x['month']
            z = ends[t]
            require(t == y['month'] and x['day'] == y['day'] and x['code1'] == y['contract']
                    and x['code2'] == 'LC'+stock.shifted(t, 2)[2:].replace('-', '')
                    and z['date'] == y['smm_label'] and z['date'] > x['day'], 'Calendar or contract')
            item = dict(month=t, rank=rank, day=x['day'], label=z['date'], code1=x['code1'], code2=x['code2'])
            for k in ('spot', 'q', 'cpi', 'wind', 'close1', 'close2', 'settle1', 'settle2'):
                item[k] = float(x[k])
                require(item[k] > 0, 'Valid prices and output')
            for k, field in [('q', 'q'), ('spot', 'spot'), ('cpi', 'cpi'), ('wind', 'p216_lc_battery_wind'),
                             ('close1', 'close'), ('settle1', 'settle')]:
                close(item[k], float(y[field]))
            require(all(float(x[f+str(j)]) > 0 for j in (1,2) for f in ['vol', 'interest']), 'Inactive leg')
            item.update(in_range1=int(x['in_range1']), in_range2=int(x['in_range2']))
            u, d, o, total = [float(z[k+'_t']) for k in ('smelter', 'downstream', 'other', 'stock')]
            require(min(u, d, o) > 0 and u+d+o == total and float(z['total_minus_three']) == 0, 'Layer sum')
            close(u, float(y['smm']))
            close(float(x['mysteel']), float(y['mysteel']))
            item.update(U=u, D=d, O=o, T=u+d, A=total, R=u/d, W=u/(u+d), V=u/total, I=float(x['mysteel']))
            out.append(item)
        output[rank] = out
    return output


def split(a, b):
    """Fixed previous U/T weights at the new two-stage total, divided by previous Q."""
    u0, d0, q = a['U'], a['D'], a['q']
    u, d = b['U'], b['D']
    require(min(u0, d0, q, u, d) > 0, 'Positive stage stocks and prior production')
    w = u0/(u0+d0)
    t = (u+d-u0-d0)/q
    x = (u-w*(u+d))/q
    du, dd = (u-u0)/q, (d-d0)/q
    c, other = w*t, (1-w)*t
    close(du, c+x, 1.e-12)
    close(dd, other-x, 1.e-12)
    close(du+dd, t, 1.e-12)
    return dict(dU=du, dD=dd, dT=t, C=c, B=other, X=x)


def links(table, spot='spot', quote='close'):
    """Sixteen adjacent links. Uppercase STOCKS are log changes; LEVELS are changes divided by Qprev."""
    require(spot in RULE['spots'] and quote in RULE['quotes'], 'Unknown price variant')
    result = []
    for a, z in zip(table, table[1:]):
        require(z['month'] == stock.shifted(a['month'], 1) and z['code1'] == a['code2'], 'Month gap')
        f, g = z[quote+'1'], z[quote+'2']
        b, s = log(f/z[spot]), log(g/f)
        p = log(z[spot]/a[spot])-log(z['cpi']/a['cpi'])
        original = log(z['spot']/a['spot'])-log(z['cpi']/a['cpi'])
        r = dict(rank=z['rank'], spot=spot, quote=quote, prev=a['month'], month=z['month'],
                 day=z['day'], label=z['label'], b=b, s=s, k=b-s, p=p, p_orig=original,
                 qg=log(z['q']/a['q']), ok=int(z['in_range1'] and z['in_range2']),
                 **{name: log(z[name]/a[name]) for name in STOCKS}, **split(a, z))
        close(r['U'], r['T'] + r['W'], 1.e-12)
        close(r['R'], r['U'] - r['D'], 1.e-12)
        close(r['U'], r['A'] + r['V'], 1.e-12)
        result.append(r)
    return result



def stats(panel, mode='real'):
    """Price-specific common denominators for additive splits; separate residual correlations."""
    require(mode in RULE['modes'] and len(panel) >= 8, 'Mode or observations')
    def col(name):
        return np.array([r[name] for r in panel], dtype=float)
    names = PRICES+STOCKS+LEVELS
    controls = [np.ones(len(panel))]
    if mode != 'raw':
        controls += [col('p_orig' if mode == 'fixed' else 'p'), col('qg')]
    design = np.column_stack(controls)
    data = np.column_stack([col(k) for k in names])
    beta, _, rank, _ = np.linalg.lstsq(design, data, rcond=None)
    require(rank == len(controls), 'Dependent controls')
    residual = data - design @ beta
    lengths = np.linalg.norm(residual, axis=0)
    require(np.min(lengths) > 1.e-12 and np.isfinite(lengths).all(), 'Degenerate links')
    scales = dict(zip(names, lengths, strict=True))
    unit = residual / lengths
    rho = dict(zip(names[3:], (unit[:, 3:].T @ unit[:, :3]).tolist(), strict=True))
    result = {}
    for x, (b, s, k) in rho.items():
        cs, ck = s*scales['s']/scales['b'], k*scales['k']/scales['b']
        close(cs+ck, b, 1.e-11)
        result.update({x+'_b': b, x+'_s': s, x+'_k': k, x+'_cs': float(cs), x+'_ck': float(ck)})
    for j, price in enumerate(PRICES):
        for prefix, name, total, part, sign in [
                ('logU', 'U', 'T', 'W', 1), ('levelU', 'dU', 'C', 'X', 1), ('levelD', 'dD', 'B', 'X', -1)]:
            a = rho[total][j]*scales[total]/scales[name]
            h = sign*rho[part][j]*scales[part]/scales[name]
            close(a+h, rho[name][j], 1.e-11)
            result[prefix+'_scale_'+price] = float(a)
            result[prefix+'_share_'+price] = float(h)
        for item, control in [('R', 'T'), ('W', 'T'), ('X', 'dT')]:
            c = float(unit[:, names.index(item)] @ unit[:, names.index(control)])
            den = ((1-c*c)*(1-rho[control][j]**2))**.5
            require(den > 1.e-12, 'Degenerate partial correlation')
            result[item+'_adj_'+price] = (rho[item][j]-c*rho[control][j])/den
    return result


def cuts(data):
    yield 'full', '', data
    for length in (1, 2, 3):
        for i in range(len(MONTHS)-length+1):
            excluded = MONTHS[i:i+length]
            yield 'drop'+str(length), excluded[0], [x for x in data if x['month'] not in excluded
                                                   and x['prev'] not in excluded]


def profile(sample):
    def summarize(v):
        b = np.array([r[v+'_b'] for r in sample])
        s = np.array([r[v+'_s'] for r in sample])
        k = np.array([r[v+'_k'] for r in sample])
        return dict(b=[float(b.min()), float(b.max())], s=[float(s.min()), float(s.max())],
                    k=[float(k.min()), float(k.max())], negative=[int(np.sum(z < 0)) for z in (b, s, k)],
                    negative_positive=int(np.sum((b < 0) & (s > 0))),
                    positive_negative=int(np.sum((b > 0) & (s < 0))))
    return dict(cases=len(sample), n=[min(r['n'] for r in sample), max(r['n'] for r in sample)],
                metrics={key: summarize(key) for key in CHECK+['X_adj']})


def run(study, out):
    destination = private_directory(out)
    panel = load(study)
    levels = [r for group in panel.values() for r in group]
    flags = [[r['rank'], r['month']] for r in levels if not r['in_range1'] or not r['in_range2']]
    data, estimates, highlights = [], [], {}
    for rank, price, quote in product(RULE['ranks'], RULE['spots'], RULE['quotes']):
        series = links(panel[rank], price, quote)
        data.extend(series)
        todo = [('real', family, drop, part) for family, drop, part in cuts(series)]
        if rank == 10:
            todo.append(('raw', 'full', '', series))
            if price == 'wind':
                todo.append(('fixed', 'full', '', series))
        if quote == 'settle' and any(not r['ok'] for r in series):
            todo.append(('real', 'range', '', [r for r in series if r['ok']]))
        for mode, family, drop, part in todo:
            coefficients = stats(part, mode)
            row = dict(rank=rank, spot=price, quote=quote, mode=mode, family=family, drop=drop,
                       n=len(part), **coefficients)
            estimates.append(row)
            if (rank == 10 and family == 'full') or family == 'range':
                highlights[f'{rank}.{price}.{quote}.{mode}.{family}'] = dict(n=len(part), **coefficients)

    summary = {}
    for family in ['full', 'drop1', 'drop2', 'drop3']:
        pool = [r for r in estimates if r['mode'] == 'real' and r['family'] == family]
        summary[family] = profile(pool)
        summary[family+'_rank10'] = profile([r for r in pool if r['rank'] == 10])
        summary[family+'_primary'] = profile([r for r in pool if r['rank'] == 10 and
                                             r['spot'] == 'spot' and r['quote'] == 'close'])
    evidence = dict(sha256_lf=fingerprints(FILES), months=RULE['months'], counts=[len(levels), len(data),
                    len(estimates)], flags=flags, main=highlights, sensitivity=summary)
    return finish(destination, evidence, {'levels.csv': levels, 'links.csv': data, 'stats.csv': estimates})


def verify(report):
    check_hashes(report, FILES)
    require(report['counts'] == [170, 640, 1968] and report['flags'] == [[7, '2025-08']]
            and len(report['main']) == 12 and len(report['sensitivity']) == 12, 'Wrong support')
    for cohort, m in report['main'].items():
        require(m['n'] == (15 if cohort.endswith('range') else 16), 'Invalid observations')
        for field in STOCKS+LEVELS:
            close(m[field+'_b'], m[field+'_cs'] + m[field+'_ck'])
        for leg in PRICES:
            for name, field in [('logU', 'U'), ('levelU', 'dU'), ('levelD', 'dD')]:
                close(m[field+'_'+leg], m[name+'_scale_'+leg] + m[name+'_share_'+leg])
    for name, count in zip(['full', 'drop1', 'drop2', 'drop3'], [1, 17, 16, 15], strict=True):
        for suffix, scale in [('', 40), ('_rank10', 4), ('_primary', 1)]:
            group = report['sensitivity'][name+suffix]
            require(group['cases'] == count*scale and group['n'][0] >= 12, 'Wrong omissions')
            for r in group['metrics'].values():
                require(r['negative_positive'] + r['positive_negative'] <= group['cases']
                        and all(-1 <= r[f][0] <= r[f][1] <= 1 for f in PRICES), 'Bad comparison')
    return True


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--study', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--publish', action='store_true')
    args = p.parse_args()
    result = run(args.study, args.out)
    verify(result)
    if args.publish:
        write_json(OUT, result)
    else:
        require(result == read(OUT), 'Unexpected release')
    print(result['counts'])
