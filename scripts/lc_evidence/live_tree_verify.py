"""Read-only independent sampled equations for finite tree archives. No fitting or rebuilding."""
from itertools import product
from pathlib import Path

import numpy as np

from . import emp_event_ledger as ledger
from .record import ROOT, check_hashes, digest, read, require

RULE = ROOT/'references/lc_evidence_live_tree_20261225.json'
PLAN = read(RULE)
LIMIT = PLAN['stop']
SAMPLE = 32
SEED = 20261225371
MATCH = 1.e-10
FILES = [*ledger.FILES, RULE, Path(__file__).resolve()]


def indices(level, record):
    """At most 32 prespecified draws plus reported first failure and tightest node."""
    n = 8**level
    required = {0, n//2, n-1}
    rng = np.random.default_rng(np.random.SeedSequence([SEED, level]))
    while len(required) < min(SAMPLE, n):
        required.add(int(rng.integers(n)))
    for key in ('first', 'tight'):
        if record.get(key) is not None:
            require(0 <= record[key] < n, 'Invalid audit location')
            required.add(int(record[key]))
    return np.array(sorted(required), dtype=int)


def controls(m, x, v):
    n = m.npositive
    positive = np.exp(v[:, :n]+np.log(m.positive_anchor))
    holdings = np.column_stack((v[:, n], v[:, n+1], -v[:, n]-v[:, n+1]))
    return m.recover(x, positive, holdings)


def transition(m, x, z, extra):
    """All signs from primitives. The representative is the high collateral twin."""
    p = m.p
    n = len(x)
    demand = 4*(x[:, 0]-x[:, 23])
    released = p.shock_persistence[0]*x[:, 0]+.5*demand+x[:, 24]
    fixed = np.column_stack((
        released, *(p.shock_persistence[i]*x[:, i] for i in (1, 2, 3)),
        z['q'], z['c'], (1-p.depreciation)*(x[:, 6]+x[:, 10]), x[:, 8], z['j'],
        x[:, 7], (1-p.depreciation)*x[:, 9], z['next_bonds'][:, :3], z['h'][:, :2], z['forward'],
        z['planned'], z['inv'], (1-m.late)*z['c']+m.late*x[:, 5],
        z['a_sc'], z['a_mica'], z['a_salt'], released, .25*demand,
        x[:, 25:27]+z['raw_buy']-z['raw_use']))
    if extra:
        fixed = np.column_stack((fixed, z['down']))
    require(fixed.shape == (n, m.ns), 'Independent state map')
    y = np.broadcast_to(fixed[:, None, :], (n, 16, m.ns)).copy()
    y[:, :, :4] += m.eps[None, :, :]*np.asarray(p.shock_scales)
    return y


def norm(a):
    return np.max(abs(np.asarray(a).reshape(len(a), -1)), axis=1)


def books(m, x, z, extra):
    """Audit the original state. The cash correction is only for terminal continuation."""
    p = m.p
    economics = m.base if extra else m
    test = ledger.detail(economics, x[:, :27], z, np.zeros(4))
    err = dict(test['errors'])
    flow = z['ds']
    service = 1.
    floor = test['floor']
    if extra:
        change = z['down']-x[:, 27]
        fee = .5*m.K*change**2
        flow = z['ds']-change
        service = (z['down']/m.B)**m.kappa
        err['E33.budget_D'] = err['E33.budget_D'] + fee
        err['E38.final_resources_redundant_audit'] = err['E38.final_resources_redundant_audit'] - fee
        err['bond_ledger'] = err['bond_ledger'] + fee
        err.update(use=z['use']-flow, fee=z['handling']-fee,
                   service_mc=z['carry_price']-z['spot']-m.K*change)
        floor = np.minimum.reduce([floor, flow, z['down']])
    votes = x[:, 14:16]
    old_h = np.column_stack([votes, -votes.sum(1)])
    pay = old_h*(z['spot']-x[:, 16])[:, None]
    # Independently derive the transaction value from the contract-side invoice.
    due = (1-m.late)*z['c']+m.late*x[:, 5]
    preco = m.e*due/p.inventory_survival
    custody = p.storage_linear*preco
    transfer = z['spot']*z['ds']+z['point_price']*(1-m.e)*x[:, 19]+z['advance_price']*preco-custody
    b = np.column_stack((x[:, 11:14], -x[:, 11:14].sum(1)))
    labor = z['q']/p.al + z['nd'] + z['y0']/p.a0
    sales = z['pb']*z['yb']
    resources = z['cq'] + z['cj'] + z['storage'] + z['adjustment'] + z['extra']
    invoice_d = transfer + custody + z['ac'] + (fee if extra else 0.)
    incomes = np.column_stack((z['w']*labor, transfer-z['w']*z['q']/p.al-resources,
                               sales-z['w']*z['nd']-invoice_d, np.zeros(len(x))))
    incomes[:, 1:] += pay
    unadjusted = (b+incomes-z['consumption'])/z['bond_price'][:, None]
    budget = z['bond_price'][:, None]*(z['next_bonds']-unadjusted)
    wealth = b[:, 3]+pay[:, 2]
    margin = z['next_bonds'][:, 3]*z['bond_price']-p.collateral_bar*np.exp(x[:, 3])*z['spot']*abs(z['h'][:, 2])
    floor = np.minimum.reduce([floor, margin, wealth, flow, z['bond_price']])
    omega = 1./(1.+(1-p.omega_bar)*np.exp(-x[:, 0])/p.omega_bar)
    err.update(tech=z['yb']-p.ab*p.fixed_factor**p.phi*z['nd']**p.labor_share*flow**p.alpha_s*
               x[:, 19]**p.alpha_c*service, labor=z['w']*z['nd']-p.labor_share*sales,
               workers=z['nw']-labor, flexibility=z['spot']*flow-p.alpha_s*sales,
               production=z['output']-z['yb']*z['pb']**p.epsilon/omega,
               total=unadjusted.sum(1)-z['raw_bond_sum'], weight=z['omega']-omega,
               collateral=z['collateral']-p.collateral_bar*np.exp(x[:, 3]))
    price = (1-omega)*(z['w']/p.a0)**(1-p.epsilon)+omega*z['pb']**(1-p.epsilon)-1.
    supply = z['w']-p.labor_weight*labor**p.labor_elasticity_power*z['consumption'][:, 0]**p.gamma[0]
    static = np.column_stack((price, supply, unadjusted.sum(1)))
    details = dict(ledger=norm(np.column_stack(list(err.values()))), budget=norm(budget),
                   resource=abs(err['E38.final_resources_redundant_audit']),
                   settlement=abs(pay.sum(1)), market=norm(np.column_stack((
                   z['next_bonds'].sum(1), z['h'].sum(1), z['q']+p.inventory_survival*x[:, 18]-
                   z['physical']-z['ds']-(1-m.e)*x[:, 19]))))
    return test, static, details, floor


def terminal(tree, x, v, z, base):
    m = tree.m
    previous_payoff = z['spot']-x[:, 16]
    deviation = x[:, 14:16]-tree.h[:2]
    gain = previous_payoff[:, None]*deviation
    d = (x-tree.center)/m.scale
    adjustment = gain/m.scale[12:14]
    projected = d@tree.policy.T + adjustment@tree.policy[:, 12:14].T
    # Preserve absolute holdings at the leaves. No terminal asset Euler equation.
    fixed = sorted(set(range(m.npositive))- {3, 4, 7 if tree.closure == 'worker' else 10})
    policy_gap = v[:, fixed]-projected[:, fixed]
    position_gap = v[:, -2:]-tree.h[:2]
    raw = np.column_stack((base, policy_gap, position_gap))
    scaled = raw.copy()
    scaled[:, 1] /= m.c0.wage
    scaled[:, 2] /= m.c0.output
    return raw, scaled, dict(policy=norm(policy_gap), terminal_h=norm(position_gap)), norm(gain)


def dynamic(m, x, z, f, cur, nxt, base, extra):
    """Build unscaled economic equations without calling conditions or the solver."""
    p = m.p
    n = len(x)
    def view(a):
        return a.reshape(n, 16, *a.shape[1:])
    cons = view(f['consumption'])
    w = (p.beta/16)*np.exp((np.log(z['consumption'])[:, None, :]-np.log(cons))*np.array(p.gamma))
    def expectation(a, owner=1):
        return np.einsum('ij,ij...->i...', w[:, :, owner], view(a))
    def current(a):
        return np.repeat(a, 16, axis=0)
    mu = w.sum(1)
    payoff = view(f['spot'])-z['forward'][:, None]
    prices = np.einsum('ijk,ij->ik', w, payoff)[:, 1:]
    relative = prices/mu[:, 1:]
    noarb = relative[:, 1:]-relative[:, :1]
    delta = 1-p.depreciation
    rent = cur['rent']
    shadow = z['shadow']
    expected = expectation(f['shadow'])
    invest = (p.pj_bar*np.exp(x[:, 2])+p.chi_j*z['j']+p.congestion*(x[:, 7]+x[:, 8])
              +cur['dJ']-expected[:, 2])
    order = (p.adjustment_c*(z['c']-x[:, 5])-(1-m.late)*z['shadow_due']
             -expectation(m.late*f['shadow_due']+p.adjustment_c*(f['c']-current(z['c'])), 2))
    output = (z['spot']-z['w']/p.al-cur['net_mc']-m.share*cur['U']-m.k*(z['q']-x[:, 17])
              +p.adjustment_q*(expectation(f['q']-current(z['q']))-z['q']+x[:, 4]))
    planned = expectation(current(z['planned'])-f['q'])
    carry = (z['spot']-m.share*cur['U']+p.storage_linear+p.storage_quadratic*z['inv']+cur['adjust_i']
             -expectation(p.inventory_survival*(f['spot']+(1-m.share)*nxt['U'])+nxt['adjust_i']))
    invoice = z['shadow_due']+cur['prepaid']-expectation(nxt['gain'], 2)
    activate = cur['entry']-expectation(nxt['changes'])
    ore = cur['pressure']+m.kB*cur['end']-expectation(nxt['pressure'])
    raw = np.column_stack((base, output, invest, order, z['bond_price'][:, None]-mu, prices[:, 0], noarb,
                           shadow[:, 0]-rent-delta*expected[:, 0],
                           shadow[:, 1]+p.congestion*z['j']-expected[:, 3],
                           shadow[:, 2]+p.congestion*z['j']-expected[:, 1]-cur['dJ'],
                           shadow[:, 3]-p.ramp_weights[0]*rent-delta*expected[:, 4],
                           shadow[:, 4]-p.ramp_weights[1]*rent-delta*expected[:, 0],
                           planned, carry, invoice, activate, ore))
    divisors = np.r_[1., m.c0.wage, m.c0.output, m.c0.spot, p.pj_bar, m.c0.spot,
                     np.full(4, p.beta), m.c0.spot, np.full(2, m.risk_scale**2*m.c0.spot),
                     m.positive_anchor[11:16], m.qref, m.pref, m.pref, np.full(3, m.marginal_scale),
                     np.full(2, m.kR)]
    if extra:
        down = z['spot']+m.K*(z['down']-x[:, 27])-m.kappa*z['pb']*z['yb']/z['down']
        down -= expectation(f['spot'] + m.K*(f['down']-current(z['down'])), 2)
        raw = np.column_stack((raw, down))
        divisors = np.r_[divisors, m.c0.spot]
    require(raw.shape == (n, m.nu) and (divisors > 0.).all(), 'Dynamic equations')
    margin = z['next_bonds'][:, 3, None]+z['h'][:, 2, None]*payoff
    return raw, raw/divisors, dict(futures_foc=norm(prices), normalized_price=norm(relative)), margin.min(1)


def slacks(m, x, z, extra):
    """Name the constraint, preserving the full high-collateral state and all route identities."""
    p = m.p
    old = p.inventory_survival*x[:, 18]
    fresh = (1-m.e)*x[:, 19]
    early = m.e*((1-m.late)*z['c']+m.late*x[:, 5])/p.inventory_survival
    basis = z['q']+old-z['inv']-early
    capacity = x[:, 6]+x[:, 9:11]@p.ramp_weights
    wealth = -x[:, 11:14].sum(1)-x[:, 14:16].sum(1)*(z['spot']-x[:, 16])
    candidates = dict(urgency=m.share*basis-old, ordinary=(1-m.share)*basis-m.tau*fresh,
                      fresh=fresh, early=early, client=m.tau*early, pledged=(1-m.tau)*early,
                      toll=z['toll'], committed=early+fresh-z['toll'], unassigned=z['q']-early-fresh,
                      fee=z['fee']-m.share*z['U'], invoice=z['spot']-m.share*z['U'],
                      inventory=z['inv'], planned=z['planned'], receipts=z['ds'], investment=z['j'],
                      purchases=z['c'], collateral=z['bond_price']*z['next_bonds'][:, 3]
                      -p.collateral_bar*np.exp(x[:, 3])*z['spot']*abs(z['h'][:, 2]),
                      F_wealth=wealth, bond_price=z['bond_price'])
    for j, k in enumerate(('sc', 'mica', 'salt')):
        a = z['a_'+k]
        toll = z['toll_'+k]
        own = z['q_'+k]-toll
        candidates['own_'+k] = own
        candidates['toll_'+k] = toll
        candidates['own_room_'+k] = a*m.usable*m.other[j]-own
        candidates['toll_room_'+k] = a*m.usable*m.ded*m.mix[j]-toll
        candidates['hours_room_'+k] = capacity-a
        candidates['material_'+k] = p.m_bar*(1+np.expm1(x[:, 1])*m.expo[j])
        if j < 2:
            candidates['arrivals_'+k] = z['raw_buy'][:, j]
            candidates['input_'+k] = z['raw_use'][:, j]
            candidates['opening_'+k] = 1+x[:, 25+j]
            candidates['closing_'+k] = 1+z['raw_end'][:, j]
    for j, owner in enumerate('WIDF'):
        candidates['consumption_'+owner] = z['consumption'][:, j]
        if j < 3:
            candidates['debt_'+owner] = z['next_bonds'][:, j]-p.debt_floors[j]
    if extra:
        candidates.update(use=z['ds']+x[:, 27]-z['down'], downstream=z['down'])
    mat = np.column_stack(list(candidates.values()))
    return mat.min(1), [list(candidates)[k] for k in mat.argmin(1)]


def take(path, selection, m):
    """Read at most one dense level at a time and retain only sampled rows and needed children."""
    chosen = []
    with np.load(path, allow_pickle=False) as data:
        for i, pick in enumerate(selection):
            ids = pick
            if i:
                needed = (8*selection[i-1][:, None]+np.arange(8)).ravel()
                ids = np.union1d(ids, needed)
            block = []
            for name, size in [('x', m.ns), ('v', m.nu)]:
                a = data[name+str(i)]
                require(a.shape == (8**i, size) and np.isrealobj(a), 'Invalid tree shape')
                subset = a[ids]
                del a
                require(np.isfinite(subset).all(), 'Nonfinite sample')
                block.append(subset)
            chosen.append((ids, *block))
    return chosen


def baseline(tree):
    m = tree.m
    center = m.center.copy()
    center[14:16] = tree.h[:2]
    signs = np.asarray(list(product([-1., 1.], repeat=4)))
    require(set(map(tuple, m.eps)) == set(map(tuple, signs)) and
            np.array_equal(m.prob, np.full(16, 1/16)) and np.array_equal(m.eps[::2, :3], m.eps[1::2, :3]) and
            np.all(m.eps[::2, 3] == -1) and np.all(m.eps[1::2, 3] == 1) and
            m.p.shock_persistence[3] >= 0 and m.p.shock_scales[3] > 0 and
            np.max(abs(tree.policy[:, [3, 14, 15]])) < MATCH, 'Unsupported shock pairing or wealth slopes')
    require(np.array_equal(center, tree.center) and abs(tree.h.sum()) < MATCH and
            tree.closure in PLAN['closure'] and tree.extra == (m.ns == 28), 'Anchor')
    return center


def node_check(tree, x, v, child, child_terminal=False):
    m = tree.m
    z = controls(m, x, v)
    cur, static, errors, floor = books(m, x, z, tree.extra)
    independent_floor, names = slacks(m, x, z, tree.extra)
    checks = dict(slack=abs(floor-independent_floor))
    info = {}
    if child is None:
        raw, scaled, special, gain = terminal(tree, x, v, z, static)
        checks['boundary_implementation'] = norm(scaled-tree.residual(x, v))
        info.update(terminal_gain=float(gain.max()), maximum_log_deviation=float(abs(v[:, :m.npositive]).max()))
    else:
        x1, v1 = child
        n = len(x)
        y = transition(m, x, z, tree.extra)
        checks['transition'] = norm(y[:, 1::2]-x1)
        checks['model_transition'] = norm(y-m.successors(x, z))
        other = np.repeat(x1, 2, axis=1)
        other[:, ::2, 3] = y[:, ::2, 3]
        future_x = other.reshape(-1, m.ns)
        future_v = np.repeat(v1, 2, axis=1).reshape(-1, m.nu)
        f = controls(m, future_x, future_v)
        later, future_static, future_errors, later_floor = books(m, future_x, f, tree.extra)
        child_minimum, child_names = slacks(m, future_x, f, tree.extra)
        checks['child_floor'] = norm((later_floor-child_minimum).reshape(n, 16))
        if child_terminal:
            leaf, scaled_leaf, _, _ = terminal(tree, future_x, future_v, f, future_static)
            errors['leaf_equations'] = norm(leaf.reshape(n, -1))
            errors['leaf_scaled'] = norm(scaled_leaf.reshape(n, -1))
            checks['twin_boundary'] = norm((leaf[::2]-leaf[1::2]).reshape(n, -1))
        for key, values in future_errors.items():
            errors['successor_'+key] = values.reshape(n, 16).max(1)
        checks['paired_allocations'] = np.maximum.reduce([
            norm((a[::2]-a[1::2]).reshape(n, -1)) for key, a in f.items() if key != 'collateral'])
        margin = f['next_bonds'][:, 3]*f['bond_price']-f['collateral']*f['spot']*abs(f['h'][:, 2])
        checks['paired_margin'] = np.maximum(0., margin[1::2]-margin[::2]).reshape(n, 8).max(1)
        raw, scaled, special, wealth = dynamic(m, x, z, f, cur, later, static, tree.extra)
        info.update(successor_minimum=float(later_floor.min()), F_successor_wealth=float(wealth.min()),
                    maximum_h=float(abs(z['h']).max()))
        # Re-evaluate the solver only as a comparison target after independent construction.
        shape = {k: a.reshape(n, 16, *a.shape[1:]) for k, a in f.items()}
        checks['independent_raw'] = norm(raw-m.conditions(x, z, shape, False).reshape(n, -1))
        checks['independent_scaled'] = norm(scaled-m.conditions(x, z, shape, True).reshape(n, -1))
        checks['paired_equations'] = norm(scaled-tree.residual(x, v, v1))
        columns = later_floor.reshape(n, 16)
        low = np.minimum(wealth, columns.min(1))
        # The high-collateral twin is the representative for a failed pair.
        closest = 2*columns[:, 1::2].argmin(1)+1
        names = [name if floor[i] <= low[i] else 'successor_'+child_names[i*16+closest[i]]
                 for i, name in enumerate(names)]
        failing = np.argwhere(columns[:, 1::2] <= 0.)
        if len(failing):
            idx, branch = map(int, failing[0])
            k = 2*branch+1
            info.update(child_violation=dict(row=idx, branch=branch, sign_index=k,
                        slack=float(columns[idx, k]), constraint=child_names[16*idx+k]))
        floor = np.minimum(floor, low)
    errors.update(special, raw=norm(raw), scaled=norm(scaled))
    return z, errors, checks, floor, names, info


def summarize(indices, errors, checks, floor, names):
    require(all(np.isfinite(a).all() for a in [floor, *errors.values(), *checks.values()]), 'Nonfinite diagnostic')
    invalid = {}
    for k, v in errors.items():
        tol = LIMIT['settlement'] if k.endswith('settlement') else (
            LIMIT['normalized'] if k in ('scaled', 'leaf_scaled') else LIMIT['raw'])
        invalid[k] = v > tol
    invalid['nonpositive'] = floor <= 0.
    failed = np.logical_or.reduce(list(invalid.values()))
    first = None
    if failed.any():
        i = int(np.flatnonzero(failed)[0])
        first = dict(index=int(indices[i]), reasons=[k for k, mask in invalid.items() if mask[i]],
                     constraint=names[i] if floor[i] <= 0 else None)
    tight = int(floor.argmin())
    largest = {k: float(v.max()) for k, v in errors.items()}
    agreement = {k: float(v.max()) for k, v in checks.items()}
    return dict(n=len(indices), first=first, failed=int(failed.sum()), minimum=float(floor.min()),
                constraint=names[tight], tight=int(indices[tight]), maxima=largest, differences=agreement,
                verified=max(agreement.values()) <= MATCH, passed=not bool(failed.any()))


def verify(tree, folder):
    """Verify one immutable completed case, retaining failed equilibrium and domain checks."""
    path = Path(folder)
    record = read(path/'audit.json')
    source = path/'solution.npz'
    if 'sha256_lf' in record:
        from . import live_tree_run as runner
        check_hashes(record, runner.FILES)
    require(record['artifact'] == digest(source) and record['policy'] == tree.artifact and
            (tree.id, tree.closure) == (record['case'], record['closure']), 'Unmatched solution')
    center = baseline(tree)
    depth = record['depth']
    trace = record['trace']
    require(1 <= depth <= 6 and len(trace) and trace[0]['alpha'] == 0 and all(
        b['limit'] < a['limit'] and 0 < b['alpha'] <= 1 for a, b in zip(trace, trace[1:])), 'Newton trace')
    for entry in trace:
        require(len(entry['raw']) == len(entry['score']) == depth+1 and
                entry['limit'] == max(*entry['raw'], *entry['score']), 'Trace levels')
    recorded = record.get('levels', [{} for _ in range(depth+1)])
    chosen = [indices(j, rec) for j, rec in enumerate(recorded)]
    data = take(source, chosen, tree.m)
    require(np.array_equal(data[0][1][0], center), 'Wrong shock-free root')
    details = []
    root_diff = 0.
    for j, ids in enumerate(chosen):
        ref, x, v = data[j]
        ix = np.searchsorted(ref, ids)
        next_batch = None
        if j < depth:
            lookup, next_x, next_v = data[j+1]
            rows_in = np.searchsorted(lookup, 8*ids[:, None]+np.arange(8))
            next_batch = next_x[rows_in], next_v[rows_in]
        z, errors, checks, floor, names, info = node_check(tree, x[ix], v[ix], next_batch, j+1 == depth)
        if 'child_violation' in info:
            violation = info['child_violation']
            parent_index = int(ids[violation.pop('row')])
            violation.update(parent=parent_index, level=j+1, index=parent_index*8+violation['branch'])
        if j == 0 and 'root' in record:
            root = record['root']
            for key in PLAN['observables']:
                if key in z:
                    root_diff = max(root_diff, float(abs(np.asarray(root[key])-z[key][0]).max()))
            root_diff = max(root_diff, abs(float(z['bond_price'][0])-root['discount']))
        if j == 1 and 'root' in record:
            for key in ('spot', 'q', 'forward', 'inv', 'physical', 'down', 'use', 'ds'):
                if key in z:
                    root_diff = max(root_diff, float(abs(np.asarray(root[key+'_branches'])-z[key]).max()))
            root_diff = max(root_diff, abs(float(z['spot'].mean())-root['forward']-root['premium']))
            if tree.extra:
                w = z['consumption'][:, 2]**(-tree.m.p.gamma[2])
                move = (w@z['down'])/w.sum()/root['down']-1.
                root_diff = max(root_diff, abs(float(move)-root['expected_change']))
        row = summarize(ids, errors, checks, floor, names)
        row.update(info, level=j, nodes=8**j, expanded=0 if j == depth else 16*len(ids))
        for metric, dest in [('raw', 'raw'), ('score', 'scaled')]:
            original = trace[-1][metric][j]
            delta = original-row['maxima'][dest]
            if delta < -MATCH or (len(ids) == 8**j and abs(delta) > MATCH):
                row['verified'] = False
        details.append(row)
    checks_ok = bool(root_diff <= MATCH and all(r['verified'] for r in details))
    sample_ok = all(r['passed'] for r in details)
    recorded_ok = bool(record['passed']) if 'passed' in record else None
    failure = next((dict(level=r['level'], **r['first']) for r in details if r['first']), None)
    peaks = {key: max(r['maxima'].get(key, 0.) for r in details)
             for key in sorted(set().union(*(r['maxima'] for r in details)))}
    return dict(case=int(tree.id), closure=tree.closure, depth=int(depth), verified=checks_ok,
                artifact=record['artifact'], policy=record['policy'],
                sample_passed=sample_ok, recorded_passed=recorded_ok,
                passed=bool(checks_ok and sample_ok and recorded_ok), levels=details, first=failure,
                maxima=peaks, minimum=min(r['minimum'] for r in details), root_difference=float(root_diff),
                sampled=sum(r['n'] for r in details), expanded=sum(r['expanded'] for r in details),
                seed=SEED, fixed_per_level=SAMPLE, match_tolerance=MATCH)
