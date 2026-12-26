"""#537. Cross-check the one-step resource inversion against a known #532 parent."""
from pathlib import Path

import numpy as np

from . import delivery_prior_resource as prior
from .record import ROOT, read, require

rev = prior.rev
verify = rev.original.verify
DOC = ROOT / 'references/lc_evidence_delivery_history_resources_20261226.json'
P = read(DOC)
EPS, STATE = P['tolerance'], P['state_tolerance']
FILES = list(dict.fromkeys([*prior.FILES, *[ROOT/name for name in P['sources']], DOC, Path(__file__).resolve()]))


def measurement(m, old, z, cover, denom):
    """Opening J and end I are distinct free stocks, both excluding custody."""
    require(denom in ('ratio', 'level') and np.isfinite(cover) and cover > 0,
            'Registered survey normalization')
    Q, I = z['q'][0], z['inv'][0]
    divisor = Q if denom == 'ratio' else m.c0.q
    require(min(Q, m.c0.q, m.loss) > 0 and m.loss == m.p.inventory_survival and old[18] >= 0,
            'Positive output units, survival and admissible opening stock')
    H = I + m.e*((1-m.late)*z['c'][0]+m.late*old[5])/m.loss
    gap = H-cover*divisor
    require(max(abs(gap), abs(gap/divisor), abs(gap/m.c0.q)) <= EPS,
            'Measured target in the specified normalization')
    return dict(end_custody=float(abs(H-z['physical'][0])),
                physical=float(abs(m.loss*old[18]+m.e*old[19]+Q-z['ds'][0]-old[19]-H)))


def euler(p, consumption, later, price, room):
    """D can be on its floor. The other three Euler equations hold with equality."""
    gamma = np.asarray(p.gamma)
    require(later.shape == (16, 4) and consumption.shape == (4,) and
            np.min(later) > 0 and min(consumption) > 0 and price > 0, 'All 16 consumption vectors')
    mass = p.beta*np.mean((consumption/later)**gamma, axis=0)
    gap = price-mass
    return dict(bond_WIF=float(max(abs(gap[[0, 1, 3]]))),
                debt_D=float(max(0., -room, -gap[2], abs(min(room, gap[2])), abs(room*gap[2]))))


def bill(m, old, state):
    """Known cost to compare with the remaining activity and adjustment envelope."""
    p = m.p
    K = old[6] + old[9:11] @ p.ramp_weights
    a, Q = state[20:23], state[4]
    activity = m.cscale*K*(a/K)**m.eta/m.eta + .5*m.chi*(a-old[20:23])**2/K
    return float(m.shares @ activity + .5*(p.adjustment_q*(Q-old[4])**2 + m.k*(Q-old[17])**2))


def gate(state, floors, collateral):
    """Screen the actual parent before applying an interior inverse formula."""
    for key, slack in zip(('project', 'stock', 'worker', 'producer', 'downstream', 'collateral'),
                          (state[8], state[18], *(state[11:14]-floors), collateral), strict=True):
        if slack <= EPS:
            return ('ineligible' if abs(slack) <= STATE else 'ambiguous'), key+'_boundary'
    return None


def select(reverse, production, result):
    """The known neutral parent is neither of the two signed histories."""
    for key, assay in (('reverse', reverse), ('production', production)):
        if assay['status'] != 'compatible':
            return assay['status'], key+'_'+assay['reason']
    if not result['branches']:
        return result['status'], result['reason']
    current = result['branches']['initial']
    return current['status'], current['reason']


def recovery(z, old, state, m, result, actual_bill):
    """Compare the true parent even when the alternative-news union passes."""
    v = result['branches']['initial']
    observed = dict(net=z['spot'][0]-m.share*z['U'][0], prior_stock=old[18],
                    toll=z['toll'][0], spot=z['spot'][0], due=old[19], sales=z['ds'][0],
                    wage=z['w'][0], omega=z['omega'][0], output=z['output'][0],
                    rush=z['hurry'][0], aggregate_toll_rent=m.mix @ z['mult'][0, 3:],
                    forcing=m.p.adjustment_q*(state[4]-old[4])+m.k*(state[4]-old[17]))
    errors = {key: float(abs(v[key]-val)) for key, val in observed.items() if key in v}
    for i, owner in enumerate('WIDF'):
        errors['consumption_'+owner] = float(abs(z['consumption'][0, i]-result['consumption'][i]))
    if 'available' in v:
        errors.update(available=float(abs(v['available']-actual_bill)),
                      envelope=float(max(0., v['cost_lower']-actual_bill, actual_bill-v['cost_upper'])))
    return errors


def inspect(t, x, v, item, denom):
    """One authenticated #532 tree. Return a private JSON-ready record, without changing t.s."""
    require(len(x) == len(v) == 6 and all(a.shape == (8**j, width) and
            a.dtype.kind in 'fiu' and np.isfinite(a).all()
            for group, width in ((x, 27), (v, 32)) for j, a in enumerate(group)),
            'Complete finite depth-five layout')
    m, p, old = t.m, t.m.p, x[0][0]
    require(EPS == prior.EPS == rev.EPS and STATE == prior.STATE == rev.STATE and
            t.closure == 'worker' and not t.extra and m.link == m.end == 0,
            'Original timing, worker closure and inversion tolerances')
    neutral = verify.timed.center(t)
    neutral[18] = old[18]
    rev.check(old, neutral, STATE, 'Only opening free stock can vary')
    z, static, margins, *_ = verify.credit.controls(t, x[0], v[0])
    dynamic, future_margins = verify.parent(t, x[0], z, x[1], v[1], False)
    require(all(y <= verify.threshold(k) for group in (static, dynamic) for k, y in group.items())
            and min(*margins.values(), *future_margins.values()) > 0,
            'Admissible parent and actual first decisions required for a positive control')
    errors = measurement(m, old, z, float(item['amount']), denom)
    signed = verify.timed.transition(t, x[0], z)[0]
    rev.check(signed, m.successors(x[0], z)[0], STATE, 'Independent signed transition')
    rev.check(signed[1::2], x[1], STATE, 'Stored descendants in the original order')
    u = np.repeat(v[1], 2, axis=0)
    state = signed[0]
    direct = rev.direct.independent(m, x[0], v[0])
    future = rev.direct.independent(m, signed, u)
    actual_bill = bill(m, old, state)
    errors.update({k: float(y) for k, y in direct['static'].items()})
    errors.update(cash=float(np.max(abs(direct['balances'][0]-z['next_bonds'][0]))),
                  consumption=float(max(abs(direct['cons'][0]-z['consumption'][0]))))
    errors.update(euler(p, direct['cons'][0], future['cons'], direct['bp'][0],
                        state[13]-p.debt_floors[2]))
    collateral = float(direct['margin'][0])
    row = dict(id=P['id'], denom=denom, branch='initial', actual_bill=actual_bill,
               direct_error=max(errors.values()), collateral=collateral, errors=errors,
               union_status=None, history_status=None, initial_status=None)
    stop = gate(state, p.debt_floors, collateral)
    if stop:
        status, reason = stop
    else:
        r = rev.reconstruct(t, signed, u)
        production = prior.production.independent(t, signed, u, r)
        result = prior.independent(t, signed, u, r)
        status, reason = select(r, production, result)
        initial = result['branches'].get('initial', {})
        row.update(reverse_status=r['status'], production_status=production['status'],
                   union_status=result['status'], history_status=result['history_status'],
                   initial_status=initial.get('status'), initial=initial,
                   implied_consumption=result.get('consumption'))
        if initial:
            errors.update(recovery(z, old, state, m, result, actual_bill))
        if status == 'compatible' and max(errors.values()) <= EPS:
            # Keep the original #494 and #504 full positive-control assertions as well.
            try:
                replay = prior.positive(t, signed, u, x[0], v[0])
            except ValueError as error:
                status, reason = 'mismatch', 'original_replay'
                row['replay_error'] = str(error)
            else:
                require(replay['branch'] == 'initial', 'No imposed presample transition')
                errors['original_replay'] = replay['max_error']
    require(np.isfinite(list(errors.values())).all(), 'Finite positive-control diagnostics')
    peak = max(errors.values())
    if row['direct_error'] > EPS:
        status, reason = 'mismatch', 'direct_replay'
    elif status == 'compatible' and peak > EPS:
        status, reason = 'mismatch', 'inverse_replay'
    return dict(row, status=status, reason=reason, passed=status == 'compatible',
                false_exclusion=status == 'contradicted', max_error=peak)
