"""#726. Compact equal-month accounting bounds, never refit or publish raw rows."""
import argparse
from pathlib import Path

import numpy as np

from . import (dispatch_absorption_inputs as src, dispatch_absorption_bounds as bounds,
               dispatch_appointment_market as market)
from .record import ROOT, read, require, write_json


PUBLIC = ROOT/'docs/validation/lc_evidence_dispatch_absorption_20261229.json'
FILES = list(dict.fromkeys([*src.FILES, *bounds.FILES, *market.FILES, market.PUBLIC, Path(__file__).resolve()]))
A, B, EPS = bounds.A, bounds.B, bounds.EPS
SCENARIOS = ('frozen', 'matched')


def signature():
    return src.linked.choice.signature(FILES)


def prepare(data, den):
    shape = data['q'].shape
    require(shape in ((512, 2), (4096, 2)) and den.shape == (shape[0], 1) and (den > 0.).all(),
            'Original D pre-target denominator on the full paired support')
    src.linked.balance._rows(data, shape)
    panel = {k: v/den for k, v in data.items()}
    panel['batch'] = panel['q']-panel['unassigned']
    require(all(np.isfinite(v).all() and v.min() >= -EPS for v in panel.values()), 'Nonnegative flow panel')
    src.linked.rows.same(panel['batch']-2.*panel['toll'],
                         panel['free']-A*panel['prev_free']-panel['unassigned']+panel['flex'])
    for v in panel.values():
        src.linked.rows.same(v[:, 0].reshape(-1, 8)-v[::8, :1])
    return panel


def first(panel, survey, match):
    mid, lo, hi = survey
    x = {k: v[::8, 0] for k, v in panel.items()}
    net = x['picked']+x['flex']+B*x['prev_physical']
    q = mid[1] if match else x['q']
    delta = mid[3]-mid[2]
    gap = net-q+delta*q/mid[1]
    lower, upper = gap-B*q, gap+B*q
    # Extremes of the balance-only requirement. Physical filters are separate.
    if match:
        low = net+(lo[3]-hi[2]-(1.+B)*hi[1])/lo[0]
        high = net+(hi[3]-lo[2]-(1.-B)*lo[1])/hi[0]
        require(hi[3]-lo[2] < (1.-B)*lo[1], 'Strictly positive measured net exit')
    else:
        low = net-q+((lo[3]-hi[2])/hi[1]-B)*q
        high = net-q+((hi[3]-lo[2])/lo[1]+B)*q
    require((low <= lower+EPS).all() and (upper <= high+EPS).all(), 'Rounded balance envelope')
    z = np.maximum(lower, 0.)
    required, extra = lower > EPS, upper < -EPS
    enough = (q >= x['batch']-EPS) & (x['free']+q-x['q'] >= -EPS)
    direct = enough & (z <= x['flex']+EPS) & (z <= upper+EPS)
    one = {k: v[::8] for k, v in panel.items()}
    center, printed = bounds.screen(one, survey, match)
    np.testing.assert_array_equal(direct, center)
    metrics = dict(net_mae=abs(gap/q), must_cut=required, must_add=extra, zero_in_band=~(required | extra),
                   robust_cut=low > EPS, robust_add=high < -EPS,
                   min_cut=z, min_cut_printed=np.maximum(low, 0.), min_fraction=z/x['flex'],
                   min_fraction_printed=np.maximum(low, 0.)/x['flex'], min_add=np.maximum(-upper, 0.),
                   available=enough, feasible=center, feasible_printed=printed,
                   cut_and_feasible=center & required, upper_contract_comparison=z > x['picked']+EPS)
    return metrics


def second(panel, survey, match, need):
    # Independent center calculation. The carried lot z is a subset of seller
    # stock. Its loss is not charged again when the remainder leaves next month.
    mid = survey[0]
    q, free, flex = (panel[k] for k in ('q', 'free', 'flex'))
    rates = np.array([(mid[3]-mid[2])/mid[1], (mid[5]-mid[3])/mid[4]])
    out = np.broadcast_to(mid[[1, 4]], q.shape) if match else q
    shift = out-q
    gap = rates*out-(panel['physical']-panel['prev_physical'])-shift
    gap[:, 1] += B*shift[:, 0]
    low, high = gap-B*out, gap+B*out
    zl, zh = np.maximum(0., low[:, 0]), np.minimum(flex[:, 0], high[:, 0])
    dl = np.maximum(0., -free[:, 1]-A*shift[:, 0]-shift[:, 1])
    physical = ((out >= panel['batch']-EPS).all(1) & (free[:, 0]+shift[:, 0] >= -EPS)
                & (zl <= zh+EPS))
    minimum = np.maximum(dl, zl+low[:, 1])
    maximum = zh+high[:, 1]
    need = np.repeat(need, 8)
    out_stats = dict(must_cut=need)
    for key, displace in [('additive', False), ('displace', True)]:
        center, rounded = bounds.screen(panel, survey, match, displace)
        direct = physical & (minimum <= np.minimum(maximum, flex[:, 1] if displace else 0.)+EPS)
        np.testing.assert_array_equal(center, direct)
        out_stats.update({key: center, key+'_printed': rounded, key+'_requiring_cut': center & need})
    possible = out_stats['displace']
    out_stats['min_displacement_mass'] = np.where(possible, minimum, 0.)
    return out_stats


def stats(arrays):
    return {key: float(np.mean(value)) for key, value in arrays.items()}


def pool(items, flags):
    return dict(n=len(items), mean=stats({k: [s[k] for s in items] for k in items[0]}),
                support={k: sum(v[k] > 0. for v in items) for k in flags},
                universal={k: sum(v[k] == 1. for v in items) for k in flags})


def calculate(folder):
    values = list(src.load(folder))
    pairs = src.linked.seq.pairs()
    months = [i for i, (_, x, _) in enumerate(values) if x[6] > x[4]]
    require(len(months) == 11 and [values[i][0] for i in months if i not in pairs] ==
            ['2025-03', '2026-06'], 'Exact accumulation subset and two censored starts')
    details = {}
    for i, (day, row, arms) in enumerate(values):
        den = arms['D']['prev_q'][:, :1]
        panels = {k: prepare(z, den) for k, z in arms.items()}
        if i not in months:
            continue
        record = details[day] = {}
        for a, panel in panels.items():
            for case in SCENARIOS:
                match = case == 'matched'
                name = a+'_'+case
                one = first(panel, bounds.box(row), match)
                item = record[name] = dict(single=stats(one), branches=len(one['must_cut']))
                if i in pairs:
                    two = second(panel, bounds.box(row, values[i+1][1]), match, one['must_cut'])
                    item.update(pair=stats(two), paths=len(two['must_cut']))
        print('Reviewed build windows', len(details), flush=True)
    result = {}
    for name in next(iter(details.values())):
        all_rows = [d[name] for d in details.values()]
        first_rows = [u['single'] for u in all_rows]
        pair_rows = [u['pair'] for u in all_rows if 'pair' in u]
        result[name] = dict(branches=sum(u['branches'] for u in all_rows),
                            paths=sum(u.get('paths', 0) for u in all_rows),
                            single=pool(first_rows, ('must_cut', 'must_add', 'robust_cut', 'robust_add',
                                                     'feasible', 'feasible_printed', 'zero_in_band')),
                            pair=pool(pair_rows, ('additive', 'additive_printed', 'displace', 'displace_printed')))
    return dict(id=726, source=signature(), scenarios=result), details


def verify(body):
    spec = read(src.REG)
    old = read(market.PUBLIC)
    require(body['id'] == spec['id'] == 726 and B == spec['band'] == .01
            and A == spec['survival'] == .99 and signature() == body['source']
            and set(body['scenarios']) == {a+'_'+c for a in src.ARMS for c in SCENARIOS},
            'Original physical experiment and source')
    for name, report in body['scenarios'].items():
        require(report['branches'] == 1152 and report['paths'] == 8192, 'Full build support')
        for key, n in [('single', 11), ('pair', 9)]:
            rec = report[key]
            require(rec['n'] == n and all(np.isfinite(v) and v >= 0. for v in rec['mean'].values()),
                    'Finite aggregate')
            for k, count in rec['support'].items():
                full = rec['universal'][k]
                require(type(count) is type(full) is int and 0 <= full <= count <= n and
                        full/n-EPS <= rec['mean'][k] <= count/n+EPS, 'Window mass and support')
        u, v = report['single']['mean'], report['pair']['mean']
        require(abs(u['must_cut']+u['must_add']+u['zero_in_band']-1.) < EPS and
                u['robust_cut'] <= u['must_cut'] and u['robust_add'] <= u['must_add']
                and u['min_cut_printed'] <= u['min_cut']+EPS and u['feasible'] <= u['feasible_printed']
                and v['additive'] <= v['displace'] <= v['displace_printed']
                and v['additive'] <= v['additive_printed'] <= v['displace_printed'],
                'Nested balance and inventory tests')
        if name.endswith('_frozen'):
            arm = 'D' if name.startswith('D_') else 'candidate'
            require(abs(u['net_mae']-old['balance']['current']['build'][arm]['mae']) < EPS,
                    'Same frozen survey balance as #706')
    return src.linked.choice.hash_object(body)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', type=Path)
    args = parser.parse_args()
    if args.out:
        require(not args.out.resolve().is_relative_to(ROOT), 'Private results outside source')
        body, detail = calculate(args.out)
        print('Replayed signed paths', verify(body))
        for file, payload in [('details.json', detail), ('summary.json', body)]:
            path = args.out/file
            if not path.exists():
                write_json(path, payload)
            require(read(path) == payload, 'Identical replay')
    else:
        print('Portable aggregate checks', verify(read(PUBLIC)))
