"""Check signed moment bounds in the original units. Never rerun a contrast search.

For temporally uncorrelated innovations with a common contemporaneous covariance S,
the expected centered sample cross-product is tr(G @ S). The normalization is the
ratio of two expectations, not the expectation of the ratio in an individual path.
Changing S here holds the selected portfolio fixed and need not describe a new equilibrium.
"""
from itertools import product
from pathlib import Path
import sys
import unittest

import numpy as np
from scipy.linalg import eigh

from model.dsge import linear_re
from scripts.lc_evidence import moment_span as ms
from scripts.lc_evidence.record import digest, read, require, rows

NAMES = 'pp qq pq bb bp bq ip iq ib i_q_next p_p_next q_q_next b_p_next'.split()
# p, q and i are log changes. b is the contemporaneous log price ratio.
PAIRS = [(0, 0), (1, 1), (0, 1), (3, 3), (3, 0), (3, 1), (2, 0), (2, 1), (2, 3),
         (2, 1), (0, 0), (1, 1), (3, 0)]
WIDTH = dict(real=2, quotes=5, goods=9, dynamic=12)
SIZES = dict(primary=1, clock=28, envelope=644)
STARTS = [20, 42, 64, 86]
CORNERS = list(product([0, 1], repeat=2))
VARIANTS = list(product([4, 1], ['separate', 'plus', 'minus']))
KEY = ('any', 'envelope', 'goods')


def panel_moments(panel, dropped=-1):
    """Remove original levels before selecting pairs. Never close a gap after a deletion."""
    keep = [i for i in range(21) if dropped not in (i, i+1)]
    adjacent = [i for i in keep if i+1 in keep]
    values = []
    for k, (u, v) in enumerate(PAIRS):
        ix = np.asarray(keep if k < 9 else adjacent)
        a, b = panel[ix, u], panel[ix+(k >= 9), v]
        values.append(np.cov(a, b, ddof=1)[0, 1])
    return np.array(values)


def empirical(fields):
    full, all_rows = [], []
    for q in fields.values():
        for gap in range(-1, 22):
            v = panel_moments(q, gap)
            require(v[0] > 0., 'Price variation')
            all_rows.append(v/v[0])
            if gap == -1:
                full.append(all_rows[-1])
    return dict(primary=np.array(full[18:19]), clock=np.array(full), envelope=np.array(all_rows))


def operator(irf, start):
    """Sum over separate impulse dates, using the pairwise-difference covariance identity."""
    T = start + 22
    levels = np.zeros((22, T, 4, 3))
    for t in range(22):
        date = start+t
        levels[t, :date+1] = irf[date::-1]
    y = np.diff(levels, axis=0)
    y[:, :, 3] = levels[1:, :, 3]
    matrices = []
    for k, (u, v) in enumerate(PAIRS):
        lag = int(k >= 9)
        n = 21-lag
        i, j = np.triu_indices(n, 1)
        left = (y[i, :, u]-y[j, :, u]).reshape(-1, 3)
        right = (y[i+lag, :, v]-y[j+lag, :, v]).reshape(-1, 3)
        g = left.T @ right / (n*(n-1))
        matrices.append((g+g.T)/2)
    return np.stack(matrices)


def lower(raw, weights, mode):
    """Use original generalized eigenvalues, without any whitening or active cuts."""
    p = raw[:, 0]
    h = np.einsum('j,njab->nab', weights, raw[:, 1:len(weights)+1])
    if mode == 'diagonal':
        return (np.diagonal(h, axis1=1, axis2=2)/np.diagonal(p, axis1=1, axis2=2)).min(1)
    require(mode == 'any', 'Covariance class')
    minima = np.array([eigh(a, b, eigvals_only=True)[0] for a, b in zip(h, p, strict=True)])
    # Each pencil must support the claim for every PSD matrix, including rank one.
    slack = h - minima[:, None, None]*p
    require(np.linalg.eigvalsh(slack).min() >= -1.e-11*abs(p).max(), 'PSD separation')
    return minima


def signed_record():
    rec = ms.validate(read(ms.OUT))
    plan = rec['plan']
    require(plan['terms'] == NAMES and plan['blocks'] == {k: list(range(1, d+1)) for k, d in WIDTH.items()}
            and plan['months'] == 21 and plan['starts'] == STARTS and plan['cover'] == list(map(list, CORNERS))
            and list(product(plan['factors'], plan['arms'])) == VARIANTS, 'Design and term order')
    require(rec['rows'] == SIZES and rec['dimensions'] == [96, 13, 3, 3], 'Sample sizes')
    expected = list(product(['diagonal', 'any'], SIZES, WIDTH))
    for r, key in zip(rec['cases'], expected, strict=True):
        require((r['mode'], r['market'], r['block']) == key, 'Missing or duplicated contrast')
        norm = np.linalg.norm(r['weight'], 1)
        require(norm <= 1+1.e-12 and r['lower'] >= 0 and r['separated'] == (r['lower'] > 1.e-7),
                'L1 normalization and threshold')
        require(0 <= r['iteration'] <= r['iterations'] <= 36 and
                (r['iteration'] > 0) == (r['lower'] > 0), 'Best recorded lower bound')
        if not r['iteration']:
            require(norm == 0, 'No certificate is not a proof of feasibility')
        if key == KEY:
            np.testing.assert_allclose([r['sim'], r['emp'], r['lower']],
                [.129612462958697, .084586486855720, .045025976102977], atol=1.e-12, rtol=0)
    return rec


class MomentSpan(unittest.TestCase):
    def test_public(self):
        signed_record()

    def test_rank_one_impulses(self):
        rng = np.random.default_rng(25001)
        irf = rng.normal(size=(28, 4, 3))
        v = np.array([.2, -1., .7])
        total = np.zeros(13)
        for t in range(28):
            response = np.zeros((28, 4))
            response[t:] = irf[:28-t] @ v
            panel = np.diff(response[6:], axis=0)
            panel[:, 3] = response[7:, 3]
            total += panel_moments(panel)
        g = ms.operators(irf, 6)
        np.testing.assert_allclose(v @ g @ v, total, atol=1.e-11, rtol=0.)
        np.testing.assert_allclose(g, operator(irf, 6), atol=1.e-11, rtol=0.)

    def test_native_diagonal_and_unrestricted(self):
        rng = np.random.default_rng(25002)
        x = rng.normal(size=(12, 13, 3, 3))
        raw = x+x.transpose(0, 1, 3, 2)
        raw[:, 0] = x[:, 0] @ x[:, 0].transpose(0, 2, 1) + np.eye(3)
        w = rng.normal(size=9)
        any_score = lower(raw, w, 'any')
        diag_score = lower(raw, w, 'diagonal')
        for m, ref in [(ms.diagonal(raw), diag_score), (ms.standardize(raw), any_score)]:
            h = np.einsum('j,njab->nab', w, m[:, 1:10])
            np.testing.assert_allclose(np.linalg.eigvalsh(h)[:, 0], ref, atol=1.e-11, rtol=0)
        self.assertTrue((any_score <= diag_score+1.e-11).all())

    def test_gapped_lags(self):
        rng = np.random.default_rng(25003)
        y = {f'{k}_{q}': rng.normal(size=(21, 4)) for k in range(1, 15) for q in ('close', 'settlement')}
        direct = empirical(y)
        for key, value in ms.market(y).items():
            np.testing.assert_allclose(value, direct[key], atol=1.e-12, rtol=0.)


def panels(base, night):
    """Only the already verified monthly quantities, inventory and paired quotation ledgers."""
    rm = ms.rm
    early, late = rm.ls.inputs(base/'续期联合_20261223/市场核验B', night/'后期核验A')
    inv = rows(night/'调查扩展A/月度/late.csv', read(rm.se.OUT)['local_sha256']['late.csv'])
    links = rows(night/'报价时点E/links.csv', read(rm.qc.OUT)['local_sha256']['links.csv'])
    dates = [r['month'] for r in early+late]
    require(dates == rm.PLAN['months'] and len(dates) == 22 and
            [r['month'] for r in inv] == dates[16:], 'Reported months')
    qty = np.array([float(r['q']) for r in early+late])
    stock = np.array([float(r['mysteel']) for r in early]+[float(r['stock_mysteel']) for r in inv])
    cpi = np.array([float(r['cpi']) for r in early+late])
    fields = {}
    for rank, quote in product(range(1, 15), ('close', 'settlement')):
        prices = [r for r in links if r['kind'] == 'rank' and int(r['key']) == rank and r['quote'] == quote
                  and r['month'] in dates[1:]]
        require([r['month'] for r in prices] == dates[1:] and
                [r['previous'][:7] for r in prices] == dates[:-1], 'Calendar links')
        spot = np.array([float(prices[0]['old_spot'])]+[float(r['spot']) for r in prices])
        np.testing.assert_array_equal(spot[:-1], [float(r['old_spot']) for r in prices])
        future = np.array([float(r['future']) for r in prices])
        fields[f'{rank}_{quote}'] = np.column_stack([np.diff(spot-np.log(cpi)), np.log(qty[1:]/qty[:-1]),
                                                    np.log(stock[1:]/stock[:-1]), future-spot[1:]])
    require(list(fields)[18] == '10_close', 'Primary quote')
    return fields


def physical(base, night, s, label):
    """Full 27-state tangent, using only saved steady holdings and solve_linear (no optimization)."""
    if label == 'separate':
        path = ms.ja.sr.key_of(s)
        case = (base/'夜间推进_20261223/原料随机' if s == 4 else
                base/'库存与交货核验_20261224/G6A/series') / path
    else:
        case = night/'交互A/series'/f's{s}_{label}'
    record = read(case/'order2.json')
    require(record['order'] == 2 and record['policy_sha256'] == digest(case/'order2.npz'), 'Saved anchor')
    with np.load(case/'order2.npz', allow_pickle=False) as f:
        center = f['base']
    m = ms.ja.Joint(dict(s=s, label=label))
    sol = linear_re.solve_linear(m, center[m.hslice])
    holdings = sol['holdings']
    anchor = m.center.copy()
    anchor[m.hslice] = holdings[:2]
    np.testing.assert_array_equal(anchor, center)
    err = linear_re.portfolio_conditions(m, sol)['differences']/(m.risk_scale**2*m.c0.spot)
    require(abs(err).max() < 1.e-7 and sol['linear_equation_max_residual'] < 1.e-8
            and m.ns == 27 and m.npositive == 24 and m.c0.inventory > 0, 'Fixed leading portfolio')
    # No reduced coordinates, no impulse tables and no prepared high-order arrays.
    signals = [np.eye(4, m.ns)*(np.array(m.p.shock_scales)/m.scale[:4])[:, None]]
    for _ in range(107):
        signals.append(signals[-1] @ sol['transition'].T)
    dx = np.vstack(signals)
    h = 1.e-22
    x = center + 1j*h*m.scale*dx
    y = m.positive_anchor * np.exp(1j*h*(dx @ sol['policy'].T))
    a = m.recover(x, y, np.broadcast_to(holdings, (len(x), 3)))
    following = m.successors(x, a)
    np.testing.assert_allclose(following.imag.mean(1)/(h*m.scale), dx @ sol['transition'].T,
                               rtol=0, atol=1.e-10)

    def verify(lhs, rhs):
        np.testing.assert_allclose(np.real(lhs), np.real(rhs), atol=1.e-12, rtol=0)
        np.testing.assert_allclose(np.imag(lhs)/h, np.imag(rhs)/h, atol=1.e-12, rtol=0)

    verify(a['q'], a['q_sc'] + a['q_mica'] + a['q_salt'])
    verify(a['inv'], y[:, 17] - m.qref)
    verify(a['physical'], a['inv']+a['earmarked']+a['client'])
    verify(a['physical'], a['inv']+(.75*a['c']+.25*x[:, 5])*.25/.99)
    prior = x[:, 5].imag.reshape(108, 4)/h
    np.testing.assert_allclose(prior[1:], a['c'].imag.reshape(108, 4)[:-1]/h, atol=1.e-12, rtol=0)

    def impulse(current, earlier):
        stock = a['inv'] + (.75*current*a['c'] + .25*earlier*x[:, 5])*.25/.99
        obs = np.column_stack([a['spot'], a['q'], stock, a['forward']/a['spot']])
        response = (np.log(obs).imag/h).reshape(108, 4, 4).transpose(0, 2, 1)
        require(abs(response[:, :, 3]).max() < 1.e-12, 'Slack collateral impulse')
        np.testing.assert_allclose(response[1:, 0], response[:-1, 0]+response[:-1, 3], atol=1.e-11, rtol=0)
        return response[:, :, :3], stock[0].real

    irfs, levels = zip(*(impulse(a0, b0) for a0, b0 in CORNERS))
    # Interior survey weights: all stock terms are linear in the stock tangent (no ii).
    x1, x2 = .37, .61
    mix, _ = impulse(x1, x2)
    w = np.array([(x1 if a0 else 1-x1)*(x2 if b0 else 1-x2) for a0, b0 in CORNERS]) * levels
    np.testing.assert_allclose(mix, np.einsum('i,itjk->tjk', w/w.sum(), irfs), atol=1.e-12, rtol=0)
    return irfs


def check_weights(rec, raw, observed, search):
    require(np.linalg.eigvalsh(raw[:, 0]).min() > 1.e-19 and np.linalg.cond(raw[:, 0]).max() < 1.e9,
            'Positive price denominator on the active shock space')
    ptr = 0
    for case in rec['cases']:
        mode, sample, block = key = tuple(case[k] for k in ('mode', 'market', 'block'))
        w = np.array(case['weight'])
        sim = lower(raw, w, mode)
        empirical_score = observed[sample][:, 1:1+len(w)] @ w
        lo, hi = sim.min(), empirical_score.max()
        np.testing.assert_allclose([lo, hi, lo-hi], [case[k] for k in ('sim', 'emp', 'lower')],
                                   atol=2.e-10, rtol=0)
        require(case['separated'] == (lo-hi > 1.e-7), 'Checked lower bound')
        steps = search[ptr:ptr+case['iterations']]
        ptr += case['iterations']
        require(len(steps) == case['iterations'] and all(
            (d['mode'], d['market'], d['block'], int(d['iteration'])) == (*key, i)
            for i, d in enumerate(steps, 1)), 'Iteration trace')
        scores = [0.] + [float(r['checked']) for r in steps]
        require(int(np.argmax(scores)) == case['iteration'] and abs(max(scores)-(lo-hi)) < 2.e-10,
                'Best checked value, not LP objective')
        if key == KEY:
            print(key, 'model minimum', lo, 'market maximum', hi, 'separation', lo-hi,
                  'support indices within 1e-12', np.flatnonzero(sim-lo <= 1.e-12).tolist(),
                  np.flatnonzero(hi-empirical_score <= 1.e-12).tolist(), flush=True)
    require(ptr == len(search), 'Extra search rows')


def local(base, night):
    base, night = Path(base), Path(night)
    folder = night/'矩约束B'
    rec = signed_record()
    require(rec == read(folder/'audit.json') and digest(folder/'operators.npz') == rec['operators'],
            'Signed operators')
    trace = rows(folder/'search.csv', rec['local_sha256']['search.csv'])
    actual = empirical(panels(base, night))
    with np.load(folder/'operators.npz', allow_pickle=False) as tr:
        require(set(tr.files) == {'raw', *SIZES}, 'Panel keys')
        raw = tr['raw']
        require(raw.shape == (96, 13, 3, 3) and np.isfinite(raw).all(), 'Finite raw matrices')
        np.testing.assert_array_equal(raw, raw.swapaxes(-1, -2))
        observed = {k: tr[k] for k in SIZES}
    for k, n in SIZES.items():
        require(observed[k].shape == (n, 13), 'Target count')
        np.testing.assert_allclose(actual[k], observed[k], atol=2.e-11, rtol=0)
    check_weights(rec, raw, observed, trace)
    original = []
    for s, label in VARIANTS:
        pulses = physical(base, night, s, label)
        original.extend(operator(h, start) for h in pulses for start in STARTS)
    computed = np.stack(original)
    np.testing.assert_allclose(computed, raw, atol=1.e-16, rtol=1.e-10)
    check_weights(rec, computed, actual, trace)
    print('Verified all 96 operators, 24 contrasts and archived targets. Maximum matrix gap',
          float(abs(computed-raw).max()))


if __name__ == '__main__':
    if sys.argv[1:2] == ['--local']:
        require(len(sys.argv) == 4, 'Use --local BASE NIGHT')
        local(*map(Path, sys.argv[2:]))
    else:
        unittest.main()
