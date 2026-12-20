"""Match physical stock in reserved.py with observed plant stock under explicit relaxations."""
import argparse
from itertools import product
from pathlib import Path

import numpy as np

from . import reserved_grid as grid, stock_partition as sp, stock_turnover_support as lp
from .record import (HERE, VERIFY, check_hashes, close, fingerprints, finish, months,
                     private_directory, read, require, write_json)

SPEC = HERE/'reserved_matching_scope.json'
PLAN = read(SPEC)
OUT = VERIFY/'lc_evidence_reserved_matching_20261220.json'
FILES = list(dict.fromkeys([*grid.FILES, grid.OUT, *sp.FILES, sp.OUT, *lp.FILES,
                            SPEC, Path(__file__).resolve()]))
METHODS = ('peak', 'mass', 'symmetric', 'joint', 'free')
TOL = 1e-8


def envelope(case):
    g = case['support']
    upper, q = g['upper'], g['lower']['q']
    require(q > 0 and upper['free'] >= 0 and upper['order'] > 0, 'Linear bounds')
    return dict(case=case['id'], free=upper['free']/q, order=upper['order']/q,
                direct=g['maximum_ratio_bound'], crossing=g['crossed'],
                sustained=g['min_relevant'] > 0, raw_failed=case['raw_failed'])


def required_free(q, s, a, e):
    """A pointwise necessary bound even when the order size is not restricted."""
    X = q[1:]+a*s[:-1]-s[1:]
    return np.maximum(0., (s[:-1]-e*X/a)/q[:-1])


def exact_clock(q, s, a, e, late, cap, orders, objective, q_error=0.):
    """Solve the relaxed balance equations in units of nominal monthly output.

    q[0] belongs to the prior month. All n closing balances are constrained.
    No initial closing stock, terminal shipment or future orders are imputed.
    """
    n = len(s)
    require(n >= 3 and len(q) == n+1 and min(q) > 0 and min(s) > 0, 'Sample')
    require(0 < a <= 1 and 0 <= e <= 1 and 0 <= late <= 1 and cap >= 0 and
            (orders is None or orders >= 0) and objective in METHODS, 'Model scenario')
    require(0 <= q_error < 1 and (q_error == 0 or objective == 'peak'), 'Uncertainty')
    V = np.eye(3*n+3)
    U, C, I, z = V[:n+1], V[n+1:2*n+2], V[2*n+2:-1], V[-1]
    Q, new, free = q[:, None]*U, q[:, None]*C, q[1:, None]*I
    due = (1-late)*new[1:]+late*new[:-1]
    survey = free+e*due/a
    lhs, rhs = [], []

    def add(A, b):
        A = np.atleast_2d(A)
        lhs.append(A)
        rhs.append(np.broadcast_to(b, (len(A),)))

    diff = z if objective == 'joint' else 0.
    add(U-diff, 1.+q_error)
    add(-U-diff, -1.+q_error)
    add(I-(z if objective == 'free' else cap*U[1:]), 0.)
    if orders is not None:
        add(C-orders*U, 0.)
    # D^s>=0. All processor items are included in pre-built stock or due input.
    add((survey[1:]+due[:-1]-Q[2:]-a*survey[:-1])/q[2:, None], 0.)
    implied = survey/s[:, None]
    add(implied-(z if objective in ('symmetric', 'joint') else 0.), 1.)
    if objective == 'mass':
        add(-survey.sum(axis=0)/sum(s)-z, -1.)
    else:
        add(-implied-(z if objective != 'free' else 0.), -1.)
    cert = lp.certificate(np.vstack(lhs), np.concatenate(rhs))
    x = np.array(cert['x'])
    volume, order, liquid = Q@x, new@x, free@x
    date1 = late*order[:-1]+(1-late)*order[1:]
    held = liquid+e*date1/a
    flex = volume[2:]+a*liquid[:-1]-held[1:]-(1-e)*date1[:-1]
    require(min(flex/q[2:]) >= -TOL and min(held) >= -TOL, 'Flow')
    close(max(abs(flex+date1[:-1]-volume[2:]-a*held[:-1]+held[1:])/q[2:]), 0.)
    if orders is not None:
        require(max((order-orders*volume)/q) <= TOL, 'Order ceiling')
    if objective != 'free':
        require(max((liquid-cap*volume[1:])/q[1:]) <= TOL, 'Free ceiling')
    measured = max(abs(1-volume/q))
    if objective != 'joint':
        require(measured <= q_error+TOL, 'Output envelope')
    mismatch = 1-held/s
    if objective in ('peak', 'mass'):
        require(min(mismatch) >= -TOL, 'Unmatched stock cannot be negative')
    if objective == 'free':
        require(max(abs(mismatch)) < TOL, 'Exact survey match')
    calc = {'peak': max(mismatch), 'mass': 1-sum(held)/sum(s),
            'symmetric': max(abs(mismatch)), 'joint': max(measured, max(abs(mismatch))),
            'free': max(liquid/q[1:])}
    close(cert['value'], calc[objective], TOL)
    return cert


def flexible_horizon(q, s, a, e, H, order_limit):
    """Signed in i, manufactured prepaid portion in p, delivery d. i <= p < d <= i+H.

    The LP minimizes the peak free ratio, without ever assigning a future order to
    a past stock. Each shipment uses the original signed amount including normal
    production at delivery. All quantities in the LP are fractions of origin output.
    """
    n = len(s)
    require(H >= 1 and len(q) >= n+H-1 and min(q) > 0 and min(s) > 0 and
            0 < a <= 1 and 0 <= e <= 1, 'Date bounds')
    current = q[-n:]
    disp = current[1:]+a*s[:-1]-s[1:]
    require(min(disp) >= 0, 'Negative shipment')
    batches = [(i, p, d) for i in range(1-H, n) for d in range(max(i+1, 1), i+H+1)
               for p in range(i, min(d, n))]
    c = len(batches)+1
    t = np.zeros(c)
    t[-1] = 1.
    cover, used, placed = np.zeros((n, c)), np.zeros((n-1, c)), np.zeros((n+H-1, c))
    for k, (i, p, d) in enumerate(batches):
        unit = q[len(q)-n+i]
        placed[i+H-1, k] = 1.
        if d < n:
            used[d-1, k] = unit
        for j in range(max(p, 0), min(d, n)):
            cover[j, k] = e*a**(j-d)*unit
    A = [cover/current[:, None], -cover/current[:, None]-t, used/current[1:, None]]
    b = [s/current, -s/current, disp/current[1:]]
    if order_limit is not None:
        A.append(placed)
        b.append(np.full(len(placed), order_limit))
    cert = lp.certificate(np.vstack(A), np.concatenate(b))
    # Replay by production and release date, independently of the inventory rows.
    early, shipments, assigned = np.zeros(n), np.zeros(n), np.zeros(n+H-1)
    opening = 0.
    for (i, p, d), w in zip(batches, cert['x'][:-1], strict=True):
        lot = q[len(q)-n+i]*w
        assigned[i+H-1] += w
        if p >= 0:
            early[p] += e*lot/a**(d-p)
        else:
            opening += e*lot/a**(d+1)
        if d < n:
            shipments[d] += lot
    if order_limit is not None:
        require(max(assigned) <= order_limit+TOL, 'Double booking')
    held = []
    balance = opening
    for prepaid, due in zip(early, shipments, strict=True):
        balance = balance*a+prepaid-e*due
        held.append(balance)
    held = np.array(held)
    free = s-held
    flex = disp-shipments[1:]
    check = free[1:]+early[1:]+(1-e)*shipments[1:]+flex-current[1:]-a*free[:-1]
    require(min(min(held/current), min(free/current), min(flex/current[1:])) >= -TOL, 'Physical limits')
    close(max(abs(check)/current[1:]), 0., TOL)
    close(max(free/current), cert['value'], TOL)
    return cert


def options(ref):
    return [(ref['free'], ref['order']), (ref['free'], None), (0., None)]


def match(q, s, case, ref, cal, shift, proofs):
    a = PLAN['survival']
    e, late = case['advance'], case['second']
    current = q[-len(s):]
    floor = required_free(current, s, a, e)
    item = dict(calendar=cal, output_shift=shift, n=len(s), pointwise_free=float(max(floor)),
                required_order=float(max((s-ref['free']*current)*a/(e*((1-late)*current+late*q[:-1])))),
                cases=[])
    for label, (limit, order) in zip(PLAN['scales'], options(ref), strict=True):
        detail = dict(scale=label)
        errors = [(v, 0.) for v in METHODS]+[('peak', u) for u in PLAN['fixed_output_errors']]
        for target, width in errors:
            if target == 'free' and not limit:
                detail['free'] = item['cases'][1]['free']
                continue
            cert = exact_clock(q, s, a, e, late, limit, order, target, width)
            proofs.append(dict(grid='selected', calendar=cal, output_shift=shift, n=len(s), scenario=label,
                               case=ref['case'], target=target, output_error=width, **cert))
            key = target if not width else 'q'+str(round(width*100))
            detail[key] = cert['value']
        detail['matched'] = detail['peak'] < TOL
        item['cases'].append(detail)
    if shift == 0 and len(s) == len(months(*PLAN['panel'])):
        raw = (ref['free']*current+e/a*ref['order']*((1-late)*current+late*q[:-1]))
        short = 1-raw/s
        keep = np.array([k not in PLAN['holiday_block'] for k in months(*PLAN['panel'])])
        # Two direct witnesses. New orders bound a single month, physical delivery
        # binds a pair even with arbitrarily large orders. No optimization here.
        labels = months(*PLAN['panel'])
        cap = ref['free']
        pair_points = s[1:]+a*(1-e)*s[:-1]/e
        flow_gap = 1-(current[1:]+a*cap*current[:-1]/e)/pair_points
        guards = []
        for losses, valid, shift0 in ((short, keep, 0), (flow_gap, keep[1:] & keep[:-1], 1)):
            high = max(0., float(max(losses)))
            guards.append(dict(peak=high, joint=high/(2-high),
                               end=labels[shift0+int(np.argmax(losses))],
                               outside_winter=max(0., float(max(losses[valid])))))
        item['guards'] = guards
        item['mass_guard'] = float(sum(np.maximum(0., s-raw))/sum(s))
        item['pointwise'] = dict(failed=int(sum(short > TOL)), worst=float(max(short)),
                                 best=float(min(short)), outside_winter=float(max(short[keep])),
                                 min_deleting_one=float(np.sort(short)[-2]))
    return item


def grid_check(q, s, cases, cal, proofs):
    results = []
    for row in cases:
        cap = envelope(row)
        e, l = row['design']['advance'], row['design']['second']
        cert = exact_clock(q, s, PLAN['survival'], e, l, cap['free'], cap['order'], 'peak')
        proofs.append(dict(grid='all', calendar=cal, output_shift=0, n=len(s), scenario='selected',
                           case=row['id'], target='peak', output_error=0., **cert))
        results.append(dict(**cap, uncovered=cert['value'],
                            above_direct=int(sum(s/q[1:] > cap['direct']+TOL)),
                            matched=cert['value'] < TOL))
    return dict(calendar=cal, cases=results)


def extend(q, s, cal, ref, proofs, advance=None):
    a, n = PLAN['survival'], len(s)
    x = q[-n:]
    disp = x[1:]+a*s[:-1]-s[1:]
    result = []
    scales = PLAN['advanced'] if advance is None else [advance]
    for e, limited in product(scales, (True, False)):
        cap = ref['order'] if limited else None
        checks = []
        for H in PLAN['horizons']:
            cert = flexible_horizon(q, s, a, e, H, cap)
            proofs.append(dict(case=ref['case'], calendar=cal, advance=e, limited=limited, months=H, **cert))
            # Every reserved unit must be deliverable inside H months. The latest
            # due dates allow each eligible order to cover the most stock today.
            out_room = sum(e/a**(j+1)*disp[j:j+n-H] for j in range(H))
            by_out = max(0., float(max((s[:-H]-out_room)/x[:-H])))
            by_order = 0.
            if limited:
                room = sum(e*cap*q[len(q)-n-j:len(q)-j]/a**(H-j) for j in range(H))
                by_order = max(0., float(max((s-room)/x)))
            require(cert['value']+TOL >= max(by_out, by_order), 'Dated lower bound')
            checks.append(dict(months=H, free=cert['value'], release=by_out,
                               signing=by_order, matches=cert['value'] <= ref['free']+TOL))
        first = next((w['months'] for w in checks if w['matches']), None)
        result.append(dict(calendar=cal, advance=e, limited=limited, first=first, periods=checks))
    return result


def validate(v):
    check_hashes(v, FILES)
    ref = grid.validate(read(grid.OUT))
    require(v['plan'] == PLAN and v['selected'] == ref['scope']['chosen'], 'Scope')
    chosen = next(x for x in ref['cases'] if x['design'] == v['selected'])
    require(v['envelope'] == envelope(chosen) and v['upstream_failures'] == ref['failures'], 'Linear source')
    require(v['maximum_gap'] < TOL and v['maximum_violation'] < TOL, 'LP certificates')
    for row, cal in zip(v['grid'], PLAN['calendar'], strict=True):
        require(row['calendar'] == cal, 'Calendar')
        for item, design in zip(row['cases'], ref['cases'], strict=True):
            require(all(item[k] == val for k, val in envelope(design).items()), 'Envelope')
            require(0 <= item['uncovered'] <= 1+TOL and
                    item['matched'] == (item['uncovered'] < TOL), 'Count failures')
    order = product(PLAN['calendar'], [(27, 0), (25, -1), (25, 0), (25, 1)])
    for row, (cal, (n, offset)) in zip(v['alignment'], order, strict=True):
        require((row['calendar'], row['n'], row['output_shift']) == (cal, n, offset), 'Dates')
        for item, label in zip(row['cases'], PLAN['scales'], strict=True):
            require(item['scale'] == label and item['peak']+TOL >= max(item['mass'], item['symmetric'])
                    and item['symmetric']+TOL >= item['joint']
                    and item['matched'] == (item['peak'] < TOL), 'Nested error bounds')
            require(item['free']+TOL >= row['pointwise_free'], 'Dispatch inequality')
            prior = item['peak']
            for width in PLAN['fixed_output_errors']:
                val = item['q'+str(round(100*width))]
                require(val <= prior+TOL, 'Wider output uncertainty')
                prior = val
        strict, loose, zero = row['cases']
        require(loose['peak'] <= min(strict['peak'], zero['peak'])+TOL and
                loose['free'] <= strict['free']+TOL, 'Order relaxation')
        if n == 27:
            cross = next(t for t in v['grid'] if t['calendar'] == cal)
            peak = next(t['uncovered'] for t in cross['cases'] if t['case'] == chosen['id'])
            close(peak, strict['peak'])
            require(peak+TOL >= row['pointwise']['worst'] and strict['mass']+TOL >= row['mass_guard'],
                    'Order bound')
            for refcase, probe in zip((strict, loose), row['guards'], strict=True):
                require(probe['outside_winter'] <= probe['peak']+TOL and
                        refcase['joint']+TOL >= probe['joint'] and refcase['peak']+TOL >= probe['peak'],
                        'Two independent guards')
                close(probe['peak']/(2-probe['peak']), probe['joint'])
    # Additional comparison with the alternative fixed after the main grid.
    other = v['supplement']
    alt = next(t for t in ref['cases'] if t['design'] == dict(v['selected'], advance=.25))
    require(other['case'] == alt['design'] and other['bounds'] == envelope(alt)
            and other['bounds']['sustained'], 'Supported comparison')
    for match0, all0 in zip(other['full'], v['grid'], strict=True):
        require(match0['calendar'] == all0['calendar'] and match0['n'] == 27
                and match0['output_shift'] == 0, 'Comparison calendar')
        close(match0['cases'][0]['peak'], next(k['uncovered'] for k in all0['cases']
                                               if k['case'] == alt['id']))
        for item, label in zip(match0['cases'], PLAN['scales'], strict=True):
            require(item['scale'] == label and item['mass'] <= item['peak']+TOL and
                    item['joint'] <= item['symmetric']+TOL and
                    item['matched'] == (item['peak'] < TOL), 'Comparison tests')
    check_extension(v['extension'], v['envelope']['free'], PLAN['advanced'])
    check_extension(other['extension'], other['bounds']['free'], [.25])
    require(v['timing_count'] == 2*len(ref['cases'])+10*23 and v['extended_count'] == 12*9, 'Coverage')
    return v


def check_extension(items, cap, scales):
    for row, args in zip(items, product(PLAN['calendar'], scales, (True, False)), strict=True):
        require((row['calendar'], row['advance'], row['limited']) == args, 'Extended date coverage')
        old = float('inf')
        for t, H in zip(row['periods'], PLAN['horizons'], strict=True):
            require(t['months'] == H and t['free'] <= old+TOL and
                    t['free']+TOL >= max(t['release'], t['signing']) and
                    t['matches'] == (t['free'] <= cap+TOL), 'Longer maturity')
            old = t['free']
        require(row['first'] == next((w['months'] for w in row['periods'] if w['matches']), None), 'First')



def run(base, out):
    ref = grid.validate(read(grid.OUT))
    sp.validate(read(sp.OUT))
    chosen = next(t for t in ref['cases'] if t['design'] == ref['scope']['chosen'])
    case, limits = chosen['design'], envelope(chosen)
    alt = next(t for t in ref['cases'] if t['design'] == dict(case, advance=.25))
    other = dict(case=alt['design'], bounds=envelope(alt), full=[], extension=[])
    m = grid.rv.Reserved(**case)
    close(m.loss, PLAN['survival'])
    keys, _, q, *_ = sp.mix.public_inputs(base)
    observed = months(*PLAN['panel'])
    n = len(observed)
    require(n == 27 and keys[-n:] == observed and len(q) >= n+max(PLAN['horizons'])-1, 'Panel')
    cases, alignments, extensions, proofs, schedules, data = [], [], [], [], [], []
    for cal in PLAN['calendar']:
        s, dates = sp.stock(base, observed, cal == 'nearest', m.loss)
        panel = q[-n-1:]
        cases.append(grid_check(panel, s, ref['cases'], cal, proofs))
        alignments.append(match(panel, s, case, limits, cal, 0, proofs))
        for shift in (-1, 0, 1):
            idx = np.arange(len(q)-n, len(q)-1)+shift
            alignments.append(match(q[idx], s[1:-1], case, limits, cal, shift, proofs))
        extensions.extend(extend(q, s, cal, limits, schedules))
        other['full'].append(match(panel, s, other['case'], other['bounds'], cal, 0, proofs))
        other['extension'].extend(extend(q, s, cal, other['bounds'], schedules, advance=.25))
        for i, month in enumerate(keys):
            k = i+n-len(keys)
            data.append(dict(calendar=cal, month=month, output=q[i],
                             survey_date=dates[k] if k >= 0 else None, stock=s[k] if k >= 0 else None))
    v = validate(dict(sha256_lf=fingerprints(FILES), plan=PLAN, selected=case, envelope=limits,
                      upstream_failures=ref['failures'], grid=cases, alignment=alignments,
                      extension=extensions, supplement=other, timing_count=len(proofs), extended_count=len(schedules),
                      maximum_violation=max(t['violation'] for t in proofs+schedules),
                      maximum_gap=max(t['gap'] for t in proofs+schedules)))
    return finish(private_directory(out), v, {'calendar.csv': data, 'matching.csv': proofs,
                                              'schedules.csv': schedules})


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--base', type=Path)
    cli.add_argument('--out', type=Path)
    cli.add_argument('--publish', action='store_true')
    opt = cli.parse_args()
    if opt.base or opt.out:
        require(opt.base and opt.out, 'Need two paths')
        result = run(opt.base, opt.out)
        if opt.publish:
            write_json(OUT, result)
    else:
        require(not opt.publish, 'Recompute first')
        result = validate(read(OUT))
    print(result['envelope'])
    print(result['alignment'][0])
    print([r['first'] for r in result['extension']])
