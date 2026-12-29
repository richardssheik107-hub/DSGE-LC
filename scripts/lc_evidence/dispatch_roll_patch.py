"""#805. Exact cash and plan-cost bounds for one frozen #722 splice."""
import argparse
from pathlib import Path

import numpy as np

from . import dispatch_inherited_price as inherited
from .record import ROOT, VERIFY, digest, fingerprints, read, require, write_json


REG = ROOT/'references/lc_evidence_dispatch_roll_patch_20261229.json'
PUBLIC = VERIFY/REG.name
FILES = list(dict.fromkeys([*inherited.FILES, inherited.PUBLIC, REG, Path(__file__).resolve()]))
canonical = inherited.canonical
renew = inherited.renew
TOL = inherited.TOL
ARITH = 1.e-12
RESOURCE = 'E38.final_resources_redundant_audit'
BUDGET = ('E33.budget_W', 'E33.budget_I', 'E33.budget_D', 'E33.budget_F')
FROZEN = ('q','c','j','spot','forward','charge','fee','cq','cj','storage','adjustment',
          'ac','held','dispatch_bill','inv','picked','due','ds','consumption','w','pb',
          'output','bond_price','raw_buy','raw_end','planned','gate_out')


def signature():
    spec = read(REG)
    require((spec['id'], spec['basis'], spec['rule'], spec['arm'], spec['pair']) ==
            (805, [655, 670, 721, 722, 782], 'i1_near', 'both', 4)
            and tuple(spec['signs']) == renew.SIGNS
            and (spec['kept'], spec['expanded']) == (8, 16)
            and spec['thresholds'] == dict(inherited.TAU, arithmetic=ARITH)
            and all(renew.screen.ck.threshold(k) == TOL for k in (RESOURCE, *BUDGET)),
            'Registered signed case, budget and resource tolerances')
    return canonical(fingerprints(FILES))


def cash_interval(spot, residual, F, quote, old_h, holding_radius):
    """Outer interval for a common incoming face change from all child budgets."""
    spot, residual = np.asarray(spot), np.asarray(residual)
    lo, hi = quote
    require(spot.shape == residual.shape and spot.ndim == 1 and len(spot) > 0 and
            all(np.isfinite(x).all() for x in (spot, residual)) and
            np.isfinite([F, lo, hi, old_h, holding_radius]).all() and
            F > 0. and 0. < lo <= hi and holding_radius >= 0.,
            'One unchanged price and budget residual per successor')
    center = np.sort(old_h*(np.asarray(quote)-F))
    covers = np.maximum(abs(spot-lo), abs(spot-hi))
    # A face, position and quote also pass the original inherited-state
    # tolerances. Keep an outward allowance for all three in the budget.
    extra = inherited.TAU['transition']+abs(old_h)*inherited.TAU['inherited']+ARITH
    error = TOL+extra+(holding_radius+inherited.TAU['transition'])*covers
    left = float(np.max(center[0]+residual-error))
    right = float(np.min(center[1]+residual+error))
    return left, right


def plan_expense(Q, old_plan, new_plan, k):
    """The exact change in the child's real cost of the inherited plan."""
    delta = new_plan-old_plan
    return k*delta*(.5*delta-(Q-old_plan))


def resource_bound(Q, old, radius, k):
    """Unavoidable maximum residual over the entire inherited plan interval."""
    Q, old = np.asarray(Q), np.asarray(old)
    require(Q.shape == old.shape and Q.ndim == 1 and len(Q) > 1 and
            all(np.isfinite(a).all() for a in (Q, old)) and (Q > 0.).all() and
            np.isfinite([*radius,k]).all() and radius[0] <= radius[1] and k > 0.,
            'Observed outputs, old E38 residuals and finite plan interval')
    lo, hi = int(Q.argmin()), int(Q.argmax())
    distinct = float(Q[hi]-Q[lo])
    min_change = max(radius[0], -radius[1], 0.)
    baseline_gap = float(abs(old[hi]-old[lo]))
    raw_lower = float(max(0., .5*(k*min_change*distinct-baseline_gap)-ARITH))
    return dict(output_range=distinct, residual_pair_gap=baseline_gap,
                min_plan_move=min_change, residual_lower=raw_lower,
                excluded=bool(raw_lower > TOL))


def bounds(key, spot, Q, resource, cash, holdings, buyer_face, buyer_floor, k):
    """First repair the inherited quote and cash, then bound the plan and E38."""
    values = key['values']
    F, H = key['F'], key['H']
    quote = inherited.quote_bound(values, F, key['limit'], key['unit'],
                                  key['spot_scale'], key['quantity_scale'])
    middle, radius = quote['median'], quote['radius']
    prices = middle-radius, middle+radius
    base_q = TOL*min(1., key['quantity_scale'])
    base_p = TOL*min(1., key['spot_scale'])
    pin = (prices[0]-values[0]-base_p, values[1]-prices[1]-base_p)
    require(values[0] < values[2] < values[1] and min(pin) > key['unit']*base_q+ARITH
            and np.isfinite([*holdings,buyer_face,buyer_floor]).all() and len(holdings) == 3,
            'Original near-limit rank, side and strict projection separation')
    h_D = holdings[1]
    d_h = base_q+abs(h_D-key['limit'])
    f_h = 2.*base_q+inherited.TAU['bond_clear']+abs(holdings[2])
    cash = np.asarray(cash)
    require(cash.shape == (len(spot), 2), 'Buyer and financier child budgets')
    buyer = cash_interval(spot, cash[:, 0], F, prices, h_D, d_h)
    financier = cash_interval(spot, cash[:, 1], F, prices, holdings[2], f_h)
    require(buyer[0] <= buyer[1] and financier[0] <= financier[1],
            'Nonempty common face envelopes in the registered signed case')
    face_cap = key['next_face']+financier[1]
    plan = inherited.plan_bound(H, key['forecast'], key['qref'], key['old_fin'], key['wealth'],
                                face_cap, key['gamma_F'], key['financier'])
    interval = plan['shift']-plan['radius']-ARITH, plan['shift']+plan['radius']+ARITH
    seller = resource_bound(Q, resource, interval, k)
    slack = tuple(float(buyer_face-buyer_floor+x) for x in buyer)
    return dict(quote=quote, quote_interval=list(prices), plan=plan, plan_interval=list(interval),
                buyer_face_change=list(buyer), financier_face_change=list(financier),
                buyer_slack=list(slack), debt_excluded=bool(slack[1] < -TOL), resource=seller)


def replay(t, state, controls, old, old_errors, key, holdings):
    """Reprice the central splice and re-evaluate frozen outgoing-face accounts."""
    m = t.m
    mid, plan = sorted(key['values'])[1], key['forecast']
    dF = mid-key['F']
    revised_state = state.copy()
    revised_state[:, 12:14] += np.asarray(holdings[:2])*dF
    revised_state[:, 16] = mid
    revised_state[:, 17] = plan
    updated = t.allocation(revised_state, controls)
    require(all(np.max(abs(updated[name]-old[name])) <= ARITH for name in FROZEN),
            'Settlement and plan splice must preserve frozen real inputs')
    ledger = renew.screen.accounts.detail(t, revised_state, dict(updated, next_bonds=old['next_bonds']))
    expense = plan_expense(old['q'], key['H'], plan, m.k)
    after = ledger['errors']
    budget = np.column_stack([after[name] for name in BUDGET])
    earlier = np.column_stack([old_errors[name] for name in BUDGET])
    expected = np.column_stack([np.zeros_like(expense), expense,
                                np.zeros_like(expense), np.zeros_like(expense)])
    e38 = after[RESOURCE]
    # Check inherited cash for all owners independently of the resource ledger.
    def incoming(x):
        faces = np.c_[x[:, 11:14], -x[:, 11:14].sum(1)]
        hedges = np.c_[np.zeros(len(x)), x[:, 14:16], -x[:, 14:16].sum(1)]
        return faces+hedges*(old['spot']-x[:, 16])[:, None]
    settlement = renew.screen.peak(incoming(revised_state)-incoming(state))
    comparison = renew.screen.peak(e38-old_errors[RESOURCE]+expense,
                                   budget-earlier-expected, updated['extra']-old['extra']-expense,
                                   settlement)
    require(comparison <= ARITH, 'Original accounts and independent planning-cost identity')
    return dict(central_resource_peak=float(np.max(abs(e38))), central_account_difference=float(comparison))


def case(t, ctx, next_controls, root_record, reference):
    _, root, y, kept, _, _ = ctx
    independent = inherited.witness(t, ctx, next_controls, root_record)
    require(all(independent[x] == reference[x] for x in ('inputs','bounds')),
            'Same published #782 valuations and inherited states')
    key = independent['inputs']
    positions = independent['actual']['holding']
    controls = np.repeat(next_controls, 2, axis=0)
    old = t.allocation(y, controls)
    ledger = renew.screen.accounts.detail(t, y, old)['errors']
    cash = np.column_stack((ledger[BUDGET[2]], ledger[BUDGET[3]]))
    compact = t.allocation(kept, next_controls)
    for name in ('spot','q','consumption','next_bonds'):
        inherited.close(old[name][1::2], compact[name])
        inherited.close(old[name][::2], compact[name])
    inherited.close(y[:, 11:14], np.broadcast_to(root['next_bonds'][0, :3], (16, 3)))
    inherited.close(y[:, 14:16], np.broadcast_to(root['h'][0, :2], (16, 2)))
    require(renew.screen.peak(ledger[RESOURCE], cash) <= TOL,
            'The continued successor accounts pass before the splice')
    buyer = float(root['next_bonds'][0, 2])
    floor = float(t.m.p.debt_floors[2])
    answer = bounds(key, old['spot'], old['q'], ledger[RESOURCE], cash, positions,
                    buyer, floor, t.m.k)
    cross = replay(t, y, controls, old, ledger, key, positions)
    require(cross['central_resource_peak']+ARITH >= answer['resource']['residual_lower'],
            'Central ledger check lies inside the signed resource envelope')
    return dict(**answer, **cross, original_buyer_slack=buyer-floor,
                central_buyer_slack=buyer-floor+positions[1]*answer['quote']['shift'],
                inputs=dict(price=old['spot'].tolist(), quantity=old['q'].tolist(),
                            resource=ledger[RESOURCE].tolist(), cash=cash.tolist()))


def evaluate(study, lab, edition):
    path = lab/'roll721'/'parent.json'
    stamp = digest(path)
    base, root = study/'交付与存量_20261226', study/'交付与货权_20261227'
    t, x, v, fresh, proof, header = inherited.archived(base, root, lab, edition)
    reference = read(inherited.PUBLIC)
    inherited.verify(reference)
    result = {}
    with inherited.prior.six.d5.model.installed(t, 'both'), inherited.prior.parent.solve.tp.terminal(t):
        renew._layout(t, x, v, fresh)
        for index, sign in enumerate(renew.SIGNS):
            ctx = renew._context(t, x[0], x[1], v[0], sign)
            report = renew._evaluate(t, ctx, v[0], fresh, sign)
            require(report == proof['renewed'][index] and not report['passed'],
                    'Unchanged signed failure on the original root')
            result[str(sign)] = case(t, ctx, fresh, report, reference['comparison']['renewed'])
    require(digest(path) == stamp, 'Unchanged #722 parent receipt')
    return dict(parent=stamp, header=header, cases=result)


def summarize(details, source):
    rows = list(details['cases'].values())
    return dict(id=805, source=source, private_sha=canonical(details), signs=list(renew.SIGNS),
                kept=8, expanded=16,
                quote_move_lower=min(z['quote']['lower'] for z in rows),
                plan_move_lower=min(z['resource']['min_plan_move'] for z in rows),
                quote_cash_face_move_lower=min(-z['buyer_face_change'][1] for z in rows),
                minimum_original_buyer_slack=min(z['original_buyer_slack'] for z in rows),
                minimum_central_buyer_slack=min(z['central_buyer_slack'] for z in rows),
                minimum_buyer_slack_bound=min(z['buyer_slack'][0] for z in rows),
                budget_excluded=sum(z['debt_excluded'] for z in rows),
                resource_lower=min(z['resource']['residual_lower'] for z in rows),
                resource_central_peak=max(z['central_resource_peak'] for z in rows),
                resource_excluded=sum(z['resource']['excluded'] for z in rows),
                central_audit_error=max(z['central_account_difference'] for z in rows))


def verify(body):
    expect = read(inherited.PUBLIC)
    inherited.verify(expect)
    numeric = ('quote_move_lower','plan_move_lower','quote_cash_face_move_lower',
               'minimum_original_buyer_slack','minimum_central_buyer_slack','minimum_buyer_slack_bound',
               'resource_lower','resource_central_peak','central_audit_error')
    header = dict(id=805, source=signature(), signs=list(renew.SIGNS), kept=8, expanded=16)
    require(set(body) == set(header)|set(numeric)|{'private_sha','budget_excluded','resource_excluded'}
            and all(body[k] == v for k,v in header.items())
            and inherited.prior.sha(body['private_sha'])
            and all(type(body[k]) in (int,float) and np.isfinite(body[k]) for k in numeric)
            and all(type(body[k]) is int and 0 <= body[k] <= 2
                    for k in ('budget_excluded','resource_excluded')),
            'Finite aggregate and signed frozen inputs')
    require(body['quote_move_lower'] == expect['comparison']['renewed']['bounds']['quote']['lower']
            and 0. < body['plan_move_lower'] <= abs(expect['comparison']['renewed']['bounds']['plan']['shift'])
            and body['quote_cash_face_move_lower'] > 0.
            and body['resource_lower'] <= body['resource_central_peak']+ARITH
            and 0. <= body['central_audit_error'] <= ARITH
            and (body['resource_excluded'] == 2) == (body['resource_lower'] > TOL)
            and (body['minimum_buyer_slack_bound'] <= -TOL or body['budget_excluded'] == 0),
            'Same quote movement and classified cash and resource lower bounds')
    return canonical(body)


def run(study, lab, edition, publish):
    folder = lab/'roll805'
    require(edition in ('A','B') and (not publish or edition == 'B')
            and lab.is_absolute() and folder.resolve() == folder and not folder.is_relative_to(ROOT)
            and study.is_absolute() and not study.is_relative_to(ROOT), 'Paired local archive inputs')
    source = signature()
    details = evaluate(study, lab, edition)
    require(source == signature(), 'Stable read-only analysis sources')
    body = summarize(details, source)
    code = verify(body)
    folder.mkdir(exist_ok=True)
    for name, item in (('details', details), ('summary', body)):
        path = folder/f'{name}{edition}.json'
        require(path.resolve() == path, 'Dedicated private receipt')
        if not path.exists():
            write_json(path, item)
        require(read(path) == item, 'Immutable private analysis')
        if edition == 'B':
            require(read(folder/f'{name}A.json') == item, 'Independent source editions agree')
    if publish and not PUBLIC.exists():
        write_json(PUBLIC, body)
    if PUBLIC.exists():
        require(read(PUBLIC) == body, 'Unchanged portable aggregate')
    print(edition, code)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--study', type=lambda x: Path(x).resolve())
    parser.add_argument('--lab', type=lambda x: Path(x).resolve())
    parser.add_argument('--edition', choices=('A','B'))
    parser.add_argument('--publish', action='store_true')
    args = parser.parse_args()
    require(bool(args.study) == bool(args.lab) == bool(args.edition)
            and (not args.publish or args.edition == 'B'), 'Paired input arguments or portable verification')
    if args.lab:
        run(**vars(args))
    else:
        print('Portable aggregate', verify(read(PUBLIC)))
