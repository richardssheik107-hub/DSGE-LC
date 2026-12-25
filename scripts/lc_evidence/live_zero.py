"""#383. Separate dynamic producer stockouts from gross stocks and continuation projections."""
import argparse
from collections import Counter
from pathlib import Path

import numpy as np

from . import live_floor_verify as floor, live_quota_verify as quota
from .record import ROOT, VERIFY, digest, fingerprints, finish, private_directory, read, require

DOC = ROOT/'references/lc_evidence_live_zero_20261225.json'
OUT = VERIFY/DOC.name
P = read(DOC)
FILES = list(dict.fromkeys([*floor.FILES, *quota.FILES, DOC, Path(__file__).resolve()]))
DATE, EPS = P['date'], P['tolerance']
ROUTES = ('sc', 'mica', 'salt')
SIGNS = ('demand', 'material', 'construction')


def histories(labels, depth):
    """First monthly sign is the most significant bit of each separate history."""
    path = np.arange(8**depth)[:, None]//8**np.arange(depth-1, -1, -1) % 8
    return np.asarray(labels)[path, :3]


def code(row):
    return ''.join('+' if s > 0 else '-' for s in row)


def span(x):
    z = np.asarray(x)
    return [float(z.min()), float(np.median(z)), float(z.max())] if len(z) else None


def overlap(a, b):
    return dict(both=int((a & b).sum()), first_only=int((a & ~b).sum()),
                second_only=int((~a & b).sum()), neither=int((~a & ~b).sum()))


def flip(j, k, depth=DATE):
    return 1 << (3*(depth-1-j)+2-k)


def partial_threshold(gap, weights, selected, slope, fee, sales, d):
    """Move next stock up in the indicated states. Preserve flexible sales and rush."""
    mass = (weights*selected).sum(1)
    load = slope*mass
    step = np.divide(gap, load, out=np.zeros_like(gap), where=load > 0.)
    change = step[:, None]*selected
    good = ((gap > EPS) & (load > 0.) & (change < sales).all(1) & (d*change < fee).all(1))
    return np.where(good, step, np.nan)


def pricing(t, x, z, y, f):
    m, p = t.m, t.m.p
    n, a, d = len(x), p.inventory_survival, m.share
    k = m.factor*m.c0.spot/m.c0.q
    current, price = z['inv'], z['spot']
    def grid(name):
        return f[name].reshape(n, 16)
    def rush(state, goods):
        delivery = m.e*((1.-m.late)*goods['c']+m.late*state[:, 5])/a
        return d*(goods['q']-goods['inv']-delivery)-(1.-d)*a*state[:, 18]
    cost = rush(x, z)
    nxt = rush(y, f).reshape(n, 16)
    require(min(cost.min(), nxt.min()) > 0., 'Positive emergency production')
    w = (p.beta/16)*(f['consumption'][:, 1].reshape(n, 16)/z['consumption'][:, 1, None])**-p.gamma[1]
    b = w.sum(1)
    def pv(quantity):
        return (w*quantity).sum(1)
    after = grid('inv')
    sold = grid('ds')
    difference = after-current[:, None]
    components = dict(carry=price-a*pv(grid('spot')),
                      storage=p.storage_linear+p.storage_quadratic*current,
                      expedite=-m.u*(d*cost+a*(1.-d)*pv(nxt)),
                      adjust=k*(current-x[:, 18]-pv(difference)))
    gap = sum(components.values())
    quoted = price-a*z['bond_price']*z['forward']
    direct = floor.carry(m, x, z, y, f)[0]
    require(floor.peak(quoted-components['carry'], direct-gap) < EPS and
            floor.validity(current, gap) <= EPS, 'E24 at actual discount weights')
    zero = abs(after) <= EPS
    ans = dict(gap=gap, gap_over_price=gap/price,
               children_zero=zero.sum(1), expected_free=pv(after)/b/z['q'],
               price_step_over_price=gap/(a*b*price), quote_error=abs(quoted-components['carry']))
    ans.update({key: val/price for key, val in components.items()})
    slope = k-a*d*(1.-d)*m.u
    for key, mask in [('all_step_over_q', np.ones_like(zero)), ('zero_step_over_q', zero)]:
        delta = partial_threshold(gap, w, mask, slope, nxt, sold, d)
        valid = np.isfinite(delta)
        # Re-evaluate the two future marginal terms directly, never edit the policy.
        add = np.where(valid, delta, 0.)[:, None]*mask
        benefit = pv(a*(grid('spot')+(1.-d)*m.u*(nxt-d*add))+k*(difference+add))
        residual = price+components['storage']+k*(current-x[:, 18])-d*m.u*cost-benefit
        require(np.all(abs(residual[valid]) < 1.e-11), 'Mechanical indifference threshold')
        ans[key] = delta/z['q']
    return ans


def conditional(t, x, z, child):
    arrays = []
    for k in range(0, len(x), 128):
        sl = slice(k, min(k+128, len(x)))
        goods = {name: value[sl] for name, value in z.items()}
        y = floor.old.transition(t.m, x[sl], goods, t.extra).reshape(-1, t.ns)
        f = t.allocation(y, np.repeat(child[k*8:sl.stop*8], 2, axis=0))
        arrays.append(pricing(t, x[sl], goods, y, f))
    return {k: np.concatenate([a[k] for a in arrays]) for k in arrays[0]}


def project(t, x, z):
    cash = x.copy()
    cash[:, 12:14] += (x[:, 14:16]-t.h[:2])*(z['spot']-x[:, 16])[:, None]
    target = t.start(cash)[:, 17]
    return floor.projected(target, t.m.positive_anchor[17], t.m.qref)[1]


def physical(t, x, z, prev):
    m, p = t.m, t.m.p
    q = z['q']
    values = dict(free=z['inv']/q, gross=z['physical']/q, pledged=z['earmarked']/q,
                  client=z['client']/q, survived=p.inventory_survival*x[:, 18]/q,
                  price=z['spot']/m.c0.spot, output=q/m.c0.q, spot=z['spot'], q=q,
                  basis=z['forward']/z['spot']-1., sales=z['ds']/q, plan=z['planned']/q,
                  volume=abs(z['h']).max(1)/q, cost=z['m']/p.m_bar, omega=z['omega'],
                  peak_dual=z['mult'].max(1))
    for key in ('spot', 'q', 'omega', 'c', 'm'):
        values['change_'+key] = z[key]/np.repeat(prev[key], 8)-1.
    for j, key in enumerate(('producer', 'downstream', 'financial')):
        values[key] = z['h'][:, j]/q
    for j, r in enumerate(ROUTES):
        a = m.usable*z['a_'+r]
        work = z['toll_'+r]
        values['own_'+r] = (z['q_'+r]-work)/(a*m.other[j])
        values['toll_'+r] = work/(a*m.ded*m.mix[j])
        if j < 2:
            values['arrival_'+r] = z['raw_buy'][:, j]
            values['ore_use_'+r] = z['raw_use'][:, j]
            values['initial_'+r] = 1.+z['raw_start'][:, j]
            values['final_'+r] = 1.+z['raw_end'][:, j]
    require(floor.peak(values['gross']-values['free']-values['pledged']-values['client'],
                       z['h'].sum(1), z['raw_loss']) < 1.e-11, 'Ownership, clearing and no receipt shock')
    return values


def describe(matrix, mask):
    return {k: span(v[mask]) for k, v in matrix.items() if np.isfinite(v[mask]).all()}


def distribution(s, matrix, dyn):
    empty = abs(matrix['free']*matrix['q']) <= EPS
    hits = np.flatnonzero(empty)
    hist = {k: dict(Counter(code(row) for row in s[hits, :, i])) for i, k in enumerate(SIGNS)}
    pairs = dict(Counter(code(row[:, 0])+'/'+code(row[:, 1]) for row in s[hits]))
    out = dict(nodes=len(s), zero=len(hits), probability=float(empty.mean()),
               parents=len(np.unique(hits//8)), individual=hist, demand_material=pairs,
               active=int((matrix['peak_dual'][hits] > EPS).sum()), ranges=describe(matrix, empty))
    if dyn:
        out.update(strict=int((matrix['gap'][hits] > EPS).sum()),
                   children=dict(Counter(str(v) for v in matrix['children_zero'][hits])),
                   sensitivity={}, flips={})
        for k in ['all_step_over_q', 'zero_step_over_q']:
            v = matrix[k][hits]
            v = v[np.isfinite(v)]
            out['sensitivity'][k] = dict(n=len(v), range=span(v))
        for i, key in enumerate(SIGNS):
            out['flips'][key] = []
            for j in range(DATE):
                other = hits ^ flip(j, i)
                out['flips'][key].append(dict(remain=int(empty[other].sum()),
                    free=span(matrix['free'][other]), price_ratio=span(matrix['spot'][other]/matrix['spot'][hits]),
                    output_ratio=span(matrix['q'][other]/matrix['q'][hits])))
    return empty, out


def study(t, where, depth, is_limit):
    witness = (quota if is_limit else floor).verify(t, where)
    require(witness['verified'] and not t.extra, 'Verified no-downstream-buffer example')
    with np.load(where/'solution.npz', allow_pickle=False) as f:
        x = f['x4']
        z = t.allocation(x, f['v4'])
        prev = t.allocation(f['x3'], f['v3'])
        data = physical(t, x, z, prev)
        data['projected'] = project(t, x, z)
        if depth == DATE+1:
            data.update(conditional(t, x, z, f['v5']))
        else:
            require(floor.peak(data['projected']-z['inv']) <= EPS, 'Stored terminal projection')
    sequence = histories(t.m.eps[1::2], DATE)
    mask, report = distribution(sequence, data, depth > DATE)
    alt = data['projected'] <= EPS
    check = dict(artifact=witness['artifact'], record=digest(where/'audit.json'),
                 kernel=witness['branches' if is_limit else 'full_branches'],
                 comparison=overlap(mask, alt))
    if depth > DATE:
        check.update(terminal_zeros=witness['leaf_zeros'], interior_zeros=witness['interior_zeros'],
                     previous_zeros=[q['zero'] for q in witness['levels'][:DATE]],
                     quote_max=float(data['quote_error'].max()),
                     kkt_max=witness['checks']['stock_violation'])
    table = []
    for i in range(len(sequence)):
        row = dict(index=i, zero=int(mask[i]), project_zero=int(alt[i]))
        row.update({k: code(sequence[i, :, j]) for j, k in enumerate(SIGNS)})
        for name, arr in data.items():
            v = arr[i]
            row[name] = v.item() if np.isfinite(v) else ''
        table.append(row)
    return mask, dict(**report, **check), data, table


def run(run, live, out):
    dest = private_directory(out)
    masks, rows, details, tables = {}, {}, {}, {}
    def consume(name, model, path, depth, limited=False):
        mask, row, detail, table = study(model, path, depth, limited)
        masks[name], rows[name], details[name], tables[name+'.csv'] = mask, row, detail, table
        print(name, row['nodes'], row['zero'], row['demand_material'], flush=True)

    for closure in P['closures']:
        t = floor.src.Floor(run, live/'双标尺A', 5, P['case'], closure)
        for d in P['depths']:
            key = closure+str(d)
            path = live/f'库存底线A/c006/{closure}/d{d}/direct'
            consume(key, t, path, d)
    t = quota.src.Quota(run, live/'双标尺A', 5, P['case'], 'worker', live/'仓量A', 'near')
    consume('near4', t, live/'限仓树A/c006/near/worker/d4', 4, True)
    comparisons = {}
    for name in ('worker5', 'shared5'):
        combinations = {}
        for alt in masks:
            if name == alt:
                continue
            mask = masks[name]
            data = details[alt]
            combinations[alt] = dict(sets=overlap(mask, masks[alt]),
                                     other_free=span(data['free'][mask]),
                                     other_volume=span(data['volume'][mask]))
        comparisons[name] = combinations
    return finish(dest, dict(sha256_lf=fingerprints(FILES), cases=rows, matched=comparisons), tables)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    for key in ('run', 'live', 'out'):
        p.add_argument('--'+key, type=Path, required=True)
    r = p.parse_args()
    run(**vars(r))
