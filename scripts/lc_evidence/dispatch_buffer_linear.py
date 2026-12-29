"""#772. A frozen D parent, buyer stock derivatives and the original terminal target."""
import argparse
from pathlib import Path

import numpy as np

from . import dispatch_buffer_branch as source, dispatch_buffer_model as model
from . import dispatch_local_observables as active
from .record import ROOT, digest, fingerprints, read, require, write_json


FILES = list(dict.fromkeys([*source.FILES, source.PUBLIC, *model.FILES, *active.FILES, Path(__file__).resolve()]))
TOL = 1.e-8
DAY, PAIR = '2024-10', 0
canonical = source.legacy.buyer.canonical


def peak(*items):
    err = float(np.max([np.max(abs(np.asarray(x))) for x in items]))
    require(np.isfinite(err) and err <= TOL, f'Buffer local check failed: {err}')
    return err


def jacobian(fn, point):
    """Full column stencil. Both sides must lie on the same smooth extension."""
    point = np.asarray(point)
    require(point.ndim == 1 and point.dtype.kind == 'f' and np.isfinite(point).all(),
            'Finite real local point')
    axes = np.eye(len(point))
    exact, face = fn(point[None])
    require(exact.ndim == 2 and len(exact) == 1 and np.isfinite(exact).all(),
            'Finite vector residual')

    def trial(rows):
        values, selected = fn(rows)
        require(values.shape == (len(rows), exact.shape[1]) and np.isfinite(values).all()
                and selected.shape == (len(rows), face.shape[1]) and np.all(selected == face),
                'Derivative crosses a kink or changes support')
        return values

    def difference(step):
        return (trial(point+step*axes)-trial(point-step*axes))/(2.*step)

    step = 1.e-30
    derivative = trial(point+step*1j*axes).imag/step
    # Symmetric fourth-order stencil, plus convergence at a second scale.
    h = 2.e-5
    coarse, fine, finer = (difference(s) for s in (h, h/2, h/4))
    one, two = (4.*fine-coarse)/3., (4.*finer-fine)/3.
    return derivative, dict(columns=len(point), outputs=exact.shape[1],
                            stencil=peak(one-derivative), half=peak(two-derivative))


def _ledger(b, x, z):
    """Rebuild static production, dated invoices and both cash balances."""
    m, p = b.m, b.m.p
    f, stock, w, q = z['ds'], z['buyer_stock'], z['w'], z['bond_price']
    due = (1.-m.late)*z['c']+m.late*x[:, 5]
    first = m.e*due/p.inventory_survival
    invoice = z['spot']*f+(1.-m.e)*x[:, 19]*z['point_price']+first*z['advance_price']
    bill = (p.storage_linear*m.pickup_r*x[:, 5]+.5*m.flex_k*np.maximum(f-m.c0.flexible, 0.)**2
            +.5*p.adjustment_c*(z['c']-x[:, 5])**2)
    use = f+p.inventory_survival*x[:, 27]-stock
    revenue = z['flex_price']*use/p.alpha_s
    fee = p.storage_linear*stock+p.storage_quadratic*stock**2/2.
    payout = x[:, 15]*(z['spot']-x[:, 16])
    buyer = x[:, 13]+payout+revenue-invoice-w*z['nd']-bill-fee-z['consumption'][:, 2]
    worker = x[:, 11]+w*z['nw']-z['consumption'][:, 0]
    shadow = z['shadow_due']+p.beta*m.loss*m.pickup_r/m.late*p.alpha_c*revenue/z['picked']
    return peak(use-z['buyer_use'], x[:, 27]-z['buyer_open'], fee-z['buyer_fee'],
                revenue-z['pb']*z['yb'], w*z['nd']-p.labor_share*revenue,
                shadow-z['queue_shadow'], buyer-q*z['next_bonds'][:, 2],
                worker-q*z['next_bonds'][:, 0], z['next_bonds'].sum(1),
                z['gate_out']-z['ds']-z['picked'])


def _extend(values):
    return [np.column_stack((a, np.zeros(len(a)))) for a in values]


def embedding(b, x, v, expected):
    t = b.core
    X, V = _extend(x), _extend(v)
    propagated = b.state(V)
    out = []
    for i, (state, control) in enumerate(zip(X, V, strict=True)):
        z, old = b.allocation(state, control), t.allocation(x[i], v[i])
        row = dict(n=len(state), transition=peak(propagated[i]-state),
                   allocation=peak(*(z[k]-a for k, a in old.items())), cash=_ledger(b, state, z))
        terminal = i == 4
        new_child, old_child = (None, None) if terminal else (V[i+1], v[i+1])
        if terminal:
            gap = np.zeros(len(state))
        else:
            full, kept = source.legacy.raw._successors(t, x[i], old, x[i+1], v[i+1])
            grad = source.node_terms(t, old, full, kept, i <= 1)[0][:, 0]
            gap = b.raw_gap(z, kept)
            row['kernel'] = peak(grad-gap, gap-b.raw_gap(z, full), gap-expected[source.LAYER == i])
        for scaled, name in ((False, 'raw'), (True, 'scaled')):
            original = t.residual(x[i], v[i], old_child, scaled)
            actual = b.residual(state, control, new_child, scaled)
            last = np.minimum(0., gap)/(b.m.pref if scaled else 1.)
            row[name] = peak(original, actual[:, :32], original-actual[:, :32], actual[:, 32]-last)
        out.append(row)
    require([r['n'] for r in out] == [*source.COUNTS, 4096], 'All original nodes and leaves')
    return out


def _local(b, leaf, trials):
    """Map independent x,v and eight child controls into quantities and both residual units."""
    m = b.m
    n = len(trials)
    x, v = trials[:, :28], trials[:, 28:61]
    z = b.allocation(x, v)
    fields = ['buyer_open', 'buyer_stock', 'buyer_use', 'buyer_fee', 'ds', 'flex_price',
              'nd', 'nw', 'yb', 'pb', 'output', 'y0', 'queue_shadow', 'raw_bond_sum', 'next_bonds']
    values = [z[k] for k in fields]
    faces = [z['ds'].real > m.c0.flexible]
    if leaf:
        eq = [b.residual(x, v, None, scaled) for scaled in (False, True)]
    else:
        y = b.move(x, z)
        children = trials[:, 61:].reshape(n*8, 33)
        future = b.allocation(y.reshape(n*8, 28), children)
        gap = b.raw_gap(z, future)
        faces.extend([future['ds'].real.reshape(n, 8) > m.c0.flexible,
                      z['buyer_stock'].real/m.qref < gap.real/m.pref])
        values.extend((y.reshape(n, -1), gap))
        eq = [b.equations(x, z, future, scaled) for scaled in (False, True)]
    # Keep original debt, position, inventory and route projection faces fixed.
    native = active._layer(b.core, x[:, :27].real, v[:, :32].real,
                           {k: a.real for k, a in z.items()},
                           None if leaf else {k: a.real for k, a in future.items()})
    faces.extend(native.values())
    return np.column_stack([*values, *eq]), np.column_stack(faces)


def local_test(b, name, state, v, children):
    """The two extra probes change allocations only for derivative testing."""
    x, control = state.copy(), v.copy()
    leaf = children is None
    m, p = b.m, b.m.p
    if name in ('interior', 'terminal'):
        x[27] = .02*m.qref
    if name == 'interior':
        control[32] = .02
    z = b.allocation(x[None], control[None])
    cash = _ledger(b, x[None], z)
    point = np.r_[x, control]
    if not leaf:
        child = children.copy()
        y = b.move(x[None], z)[0]
        # A complex perturbation in the new control alone must propagate
        # into legacy inherited bonds even with a real parent state.
        mixed = control.astype(complex)
        mixed[32] += 1.e-30j
        alt = b.allocation(x[None], mixed[None])
        dy = b.move(x[None], alt).imag/1.e-30
        next_debt = alt['next_bonds'][0, 2].imag/1.e-30
        require(abs(next_debt) > TOL, 'Nontrivial inherited buyer debt derivative')
        cash = max(cash, peak(dy[:, :, 13]-next_debt, dy[:, :, 27]-m.qref))
        if name == 'interior':
            # Off-solution probe on the price face: choose the same log shift in
            # all eight D consumption controls to put the physical Euler at zero.
            earlier = b.allocation(y, child)
            cost = z['flex_price']+p.storage_linear+p.storage_quadratic*z['buyer_stock']
            child[:, 9] += np.log1p(-b.raw_gap(z, earlier)[0]/cost[0])/p.gamma[2]
        future = b.allocation(y, child)
        cash = max(cash, _ledger(b, y, future))
        gap = float(b.raw_gap(z, future)[0])
        require((name == 'trigger' and gap < -TOL) or (name == 'corner' and gap > TOL)
                or (name == 'interior' and abs(gap) <= TOL and control[32] > 0.),
                'Strict zero-stock controls or a positive local Euler probe')
        point = np.r_[point, child.ravel()]
    derivative, result = jacobian(lambda v: _local(b, leaf, v), point)
    # Additional checks in level units. Holding current controls fixed, the
    # buyer state is usable with survival; the marginal fee is paid only on exit.
    stock = z['buyer_stock'][0]
    price = z['flex_price'][0]
    marginal = p.storage_linear+p.storage_quadratic*stock
    buyer_slope = (1.-p.labor_share)*price/p.alpha_s
    j, u = derivative[27], derivative[60]
    result['cash'] = cash
    result['analytic'] = peak(j[2]-m.loss, u[2]+m.qref, j[3], u[3]-m.qref*marginal,
                              j[16]-m.loss*buyer_slope/z['bond_price'][0],
                              u[16]+(buyer_slope+marginal)*m.qref/z['bond_price'][0])
    if leaf or name == 'corner':
        result['last_row'] = peak(u[-34]-m.qref, u[-1]-1., j[-34], j[-1])
    else:
        result['last_row'] = peak(u[-34]-m.qref*p.storage_quadratic,
                                  u[-1]-m.qref*p.storage_quadratic/m.pref, j[-34], j[-1])
    return result


def audit(b, x, v, expected):
    require(expected.shape == (585,) and np.isfinite(expected).all() and expected[0] < -TOL,
            'Original signed #770 trigger')
    zero = embedding(b, x, v, expected)
    X, V = _extend(x), _extend(v)
    candidates = np.flatnonzero(expected > TOL)
    require(len(candidates) > 0, 'Need a strict quantity-face control')
    corner = int(candidates[0])
    k, j = int(source.LAYER[corner]), int(source.INDEX[corner])
    checks = {}
    for label, layer, row in (('trigger', 0, 0), ('corner', k, j), ('interior', 0, 0), ('terminal', 4, 0)):
        child = V[layer+1][8*row:8*row+8] if layer < 4 else None
        checks[label] = dict(layer=layer, index=row,
                             **local_test(b, label, X[layer][row], V[layer][row], child))
    return dict(zero=zero, probes=checks)


def frozen(lab, edition):
    study = lab.parent.parent
    prior = read(source.PUBLIC)
    source.verify(prior)
    path = lab/'buffer770'/f'nodes{edition}.npz'
    require(digest(path) == prior['private_sha'], 'Original #770 all-node panel')
    sequence = source.legacy.inputs.stream(study/'交付与存量_20261226', study/'交付与货权_20261227',
                                           edition, PAIR, 8)
    for day, pair, layer, t, (x, v), seal, _, _ in sequence:
        if day != DAY:
            continue
        require(pair == PAIR and layer == 1, 'One prespecified trigger tree')
        with np.load(path, allow_pickle=False) as saved:
            i, = np.flatnonzero((saved['day'] == day) & (saved['pair'] == pair))
            require(saved['input_seals'][i] == canonical(seal) and
                    np.array_equal(saved['layer'], source.LAYER) and
                    np.array_equal(saved['index'], source.INDEX), 'Signed pair and dynamic address order')
            expected = saved['g'][i, :, 0]
        initial = t.s
        try:
            t.s = x[0][0].copy()
            with source.legacy.model.installed(t, 'both'):
                details = audit(model.Buffer(t), x, v, expected)
        finally:
            t.s = initial
        return dict(control=canonical(seal), panel=prior['private_sha'], **details)
    raise ValueError('Missing #772 control tree')


def run(lab, edition):
    lab = Path(lab).resolve()
    folder = lab/'linear772'
    require(edition in ('A', 'B') and not folder.resolve().is_relative_to(ROOT)
            and folder.resolve() == folder and read(model.REG)['id'] == 772, 'Dedicated private evidence')
    stamp = canonical(fingerprints(FILES))
    body = dict(id=772, day=DAY, pair=PAIR, tol=TOL, source=stamp, **frozen(lab, edition))
    require(stamp == canonical(fingerprints(FILES)), 'Stable sources across the derivative check')
    signed = dict(body=body, sha256=canonical(body))
    if edition == 'B':
        require(read(folder/'checkA.json') == signed, 'Same Jacobian controls in two original archives')
    path = folder/f'check{edition}.json'
    if not path.exists():
        write_json(path, signed)
    require(read(path) == signed, 'Exact private #772 receipt')
    print('Verified #772', signed['sha256'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--lab', type=Path, required=True)
    parser.add_argument('--edition', choices=('A', 'B'), required=True)
    run(**vars(parser.parse_args()))

