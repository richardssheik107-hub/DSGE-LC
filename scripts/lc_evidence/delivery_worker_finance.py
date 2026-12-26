"""#584. Financial feasibility of frozen #574 choices under the original collateral support."""

from itertools import product
from pathlib import Path

import numpy as np

from . import delivery_worker_verify as verified
from .record import ROOT, require

DOC = ROOT / 'references/lc_evidence_delivery_worker_finance_20261226.json'
FILES = [*verified.FILES, DOC, Path(__file__).resolve()]
H, RAW, ck = verified.H, verified.RAW, verified.ck
COLLATERAL, WEALTH, BOND_CASH, INHERITED, SETTLEMENT, EXPOSURE = range(6)
SIGN_ORDER = np.asarray(list(product((-1., 1.), repeat=4)))


def _assets(t, x, v, z):
    """F's balance sheet before current margin and after the old contract settles."""
    old_first = x[:, 11:14]
    inherited = -old_first.sum(axis=1)
    old_position = np.column_stack((x[:, 14:16], -x[:, 14:16].sum(axis=1)))
    settlement = old_position * (z['spot'] - x[:, 16])[:, None]
    controls = v[:, 24:26]
    position = np.column_stack((controls, -controls.sum(axis=1)))
    bond_cash = z['bond_price'] * z['next_bonds'][:, 3]
    exposure = z['spot'] * abs(position[:, 2])
    haircut = t.m.p.collateral_bar * np.exp(x[:, 3])
    wealth = inherited + settlement[:, 2]
    require(min(z['spot'].min(), z['bond_price'].min(), z['consumption'][:, 3].min()) > 0.
            and (haircut >= 0.).all(), 'Positive prices and consumption and nonnegative collateral rate')
    require(ck.peak(position - z['h']) <= ck.threshold('position_columns')
            and ck.peak(z['h'].sum(axis=1)) <= ck.threshold('clearing')
            and ck.peak(settlement.sum(axis=1)) <= ck.threshold('settlement')
            and ck.peak(z['next_bonds'].sum(axis=1)) <= ck.threshold('bond_clear')
            and ck.peak(haircut - z['collateral']) <= ck.threshold('collateral_rule')
            and ck.peak(wealth - z['consumption'][:, 3] - bond_cash) <= ck.threshold('budget'),
            'Original financial clearing, collateral rule and F cash identity')
    result = np.column_stack((bond_cash - haircut * exposure, wealth, bond_cash,
                              inherited, settlement[:, 2], exposure))
    require(np.isfinite(result).all(), 'Finite financial identities')
    return result


def _levels(t, X, V):
    """Use #574's stored nodes and all ordered conditional children, with the same controls."""
    levels = [[] for _ in X]
    sigma = t.m.p.shock_scales[3]
    for j, (states, choices) in enumerate(zip(X, V, strict=True)):
        width = 768 if j == H else 120
        for start in range(0, len(states), width):
            stop = min(start + width, len(states))
            x, v = states[start:stop], choices[start:stop]
            z = t.allocation(x, v)
            levels[j].append(_assets(t, x, v, z))
            if j == H:
                continue
            full = ck.timed.transition(t, x, z)
            sl = slice(8 * start, 8 * stop)
            high = full[:, 1::2].reshape(-1, 27)
            low = high.copy()
            low[:, 3] -= 2. * sigma
            require(ck.peak(full - t.m.successors(x, z), high - X[j + 1][sl],
                            full[:, ::2].reshape(-1, 27) - low) <= ck.threshold('transition'),
                    'Both original collateral signs and stored successor order')
            expanded, controls = full.reshape(-1, 27), np.repeat(V[j + 1][sl], 2, axis=0)
            levels[j + 1].append(_assets(t, expanded, controls, t.allocation(expanded, controls)))
    return [np.concatenate(layer) for layer in levels]


def _match(levels, check):
    scan = check['scan']
    step = ck.threshold('initial')
    bad = scan['bad']
    minimum = scan['minimum']
    require(np.isfinite(minimum) and all(np.isfinite(v) and v <= 0. for v in bad.values())
            and (minimum == min(bad.values()) if bad else minimum > 0.), 'Original minimum strict room')
    for name, index in (('collateral', COLLATERAL), ('wealth', WEALTH)):
        found = min(level[:, index].min() for level in levels)
        require((found <= 0.) == (name in bad) and found + step >= minimum
                and (name not in bad or abs(found - bad[name]) <= step),
                'Reproduced #574 financial minima and signs for the opening twin')


def _minimum_path(t, representative, V):
    """Hold physical paths and controls fixed and take every future low collateral draw."""
    rho = t.m.p.shock_persistence[3]
    if not np.isfinite(rho) or rho < 0.:
        return None
    sigma = t.m.p.shock_scales[3]
    levels = []
    low, offset = representative[0], 0.
    tolerance = ck.threshold('transition')
    for j, (high, v) in enumerate(zip(representative, V, strict=True)):
        difference = high - low
        difference[:, 3] -= offset
        if ck.peak(difference) > tolerance:
            return None
        z = t.allocation(low, v)
        assets = _assets(t, low, v, z)
        other = _assets(t, high, v, t.allocation(high, v))
        if (ck.peak(assets[:, WEALTH:] - other[:, WEALTH:]) > tolerance
                or (assets[:, COLLATERAL] < other[:, COLLATERAL] - tolerance).any()):
            return None
        levels.append(assets)
        if j < H:
            low = ck.timed.transition(t, low, z)[:, ::2].reshape(-1, 27)
            offset = rho * offset + 2. * sigma
    return levels


def _flags(assets):
    collateral, wealth, cash, inherited, settlement, _ = assets.T
    collateral_bad, wealth_bad = collateral <= 0., wealth <= 0.
    zero_bad = collateral_bad & (cash <= 0.)
    inherited_bad = inherited <= 0.
    settlement_needed = wealth_bad & ~inherited_bad
    most_tight_collateral = collateral_bad & (collateral == collateral.min())
    most_tight_wealth = wealth_bad & (wealth == wealth.min())
    return dict(
        collateral_failure=int(collateral_bad.any()), wealth_failure=int(wealth_bad.any()),
        zero_margin_still_collateral_failure=int(zero_bad.any()),
        zero_margin_repairs_all_collateral=int(collateral_bad.any() and not zero_bad.any()),
        zero_margin_still_financial_failure=int(zero_bad.any() or wealth_bad.any()),
        inherited_nonpositive=int(inherited_bad.any()),
        wealth_failure_inherited_nonpositive=int((wealth_bad & inherited_bad).any()),
        wealth_failure_settlement_needed=int(settlement_needed.any()),
        wealth_failure_without_negative_settlement=int((wealth_bad & (settlement >= 0.)).any()),
        worst_collateral_fails_at_zero_margin=int((most_tight_collateral & zero_bad).any()),
        worst_wealth_inherited_nonpositive=int((most_tight_wealth & inherited_bad).any()),
        worst_wealth_settlement_needed=int((most_tight_wealth & settlement_needed).any()),
    )


def _summary(signed, minimum_path):
    levels = [np.concatenate(xs) for xs in zip(*signed, strict=True)]
    data = _flags(np.concatenate(levels))
    checked = minimum_path is not None
    data['minimum_collateral_path_checked'] = int(checked)
    data['layers'] = {}
    minimum_keys = {COLLATERAL: 'minimum_collateral_path_collateral_failure',
                    WEALTH: 'minimum_collateral_path_wealth_failure'}
    first_collateral = first_wealth = True
    for j, assets in enumerate(levels):
        row = _flags(assets)
        row['first_collateral_failure'] = int(first_collateral and row['collateral_failure'])
        row['first_wealth_failure'] = int(first_wealth and row['wealth_failure'])
        first_collateral &= not row['collateral_failure']
        first_wealth &= not row['wealth_failure']
        for column, name in minimum_keys.items():
            row[name] = int(checked and (minimum_path[j][:, column] <= 0.).any())
        row['minimum_collateral_path_still_fails'] = int(any(row[name] for name in minimum_keys.values()))
        data['layers'][f'layer_{j}'] = row
    for name in (*minimum_keys.values(), 'minimum_collateral_path_still_fails'):
        data[name] = int(any(row[name] for row in data['layers'].values()))
    return data


def inspect(t, X, V, key, checks):
    """Return integer pair and layer flags after a numerically closed economic rejection.

    The caller authenticates the original key, arrays, solver limit and #574
    receipts. The zero-margin and weakest-collateral checks hold all decisions
    fixed. They are financial feasibility checks on the submitted choices.
    """
    k = key['sign']
    require(len(checks) == 2 and [q['sign'] for q in checks] == [k, k - 1]
            and all(0. <= q['limit'] <= RAW and q['scan']['branches'] == 16 * (8**H - 1) // 7
                    for q in checks), 'Two numerically closed #574 opening twins')
    require(any(not q['passed'] and (q['scan']['bad'] or any(
        any(row[g] for g in ('nonpositive', 'over', 'worker_over', 'worker_old_over', 'worker_negative'))
        for row in q['margins'])) for q in checks), 'Carry out the diagnosis only for an economic rejection')
    require(np.array_equal(t.m.eps, SIGN_ORDER) and np.isfinite(t.m.p.shock_scales[3])
            and t.m.p.shock_scales[3] > 0.,
            'Original ordered collateral kernel and positive innovation size')
    signed, minimum_path = [], None
    replay = verified._replay(t, X, V, key['cover'], k, key['ratio'], key['delta'])
    for check, (context, states, sign, _) in zip(checks, replay, strict=True):
        require(check['sign'] == sign, 'Matching replayed opening collateral sign')
        levels = _levels(context, states, V)
        _match(levels, check)
        signed.append(levels)
        if sign == k - 1:
            minimum_path = _minimum_path(context, states, V)
    return _summary(signed, minimum_path)
