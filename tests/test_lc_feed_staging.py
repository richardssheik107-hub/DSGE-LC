"""Readiness timing. Independent budgets, finite shifts and public LP certificates."""
from unittest import TestCase

import numpy as np
from scipy.linalg import toeplitz

from scripts.lc_evidence import feed_staging as st
from scripts.lc_evidence.record import read, check_hashes

fr, ff = st.fr, st.ff
close = np.testing.assert_allclose


def ledger(m, x, z, d):
    """Rebuild the four budgets without using a fictitious delivery or its recovery ratio."""
    p = m.p
    e, lag = m.e + d.T
    L = x[:, 19]
    due = (1-m.late)*z['c'] + m.late*x[:, 5]
    E = e*due/p.inventory_survival
    fresh = (1-lag)*L
    close(z['due'], L, atol=1.e-13, rtol=0.)
    close(z['due_next'], due, atol=1.e-13, rtol=0.)
    close(z['batch_new'], E+fresh, atol=1.e-13, rtol=0.)
    close(z['toll'], m.tau*(E+fresh), atol=1.e-13, rtol=0.)
    close(z['client'], m.tau*E, atol=1.e-13, rtol=0.)
    close(z['earmarked'], (1-m.tau)*E, atol=1.e-13, rtol=0.)
    close(z['physical'], z['inv']+E, atol=1.e-13, rtol=0.)
    close(z['physical_delivery'], z['ds']+L, atol=1.e-13, rtol=0.)
    close(z['physical']+z['physical_delivery'], z['q']+p.inventory_survival*x[:, 18]+lag*L,
          atol=1.e-13, rtol=0.)
    sales = z['pb']*z['yb']
    close(z['w']*z['nd'], p.labor_share*sales, atol=1.e-13, rtol=0.)
    close(z['yb'], p.ab*p.fixed_factor**p.phi*z['ds']**p.alpha_s*z['nd']**p.labor_share*L**p.alpha_c,
          atol=1.e-13, rtol=0.)
    close(z['yb'], z['omega']*z['output']*z['pb']**-p.epsilon, atol=1.e-13, rtol=0.)
    close(z['nw'], z['nd']+z['q']/p.al+z['y0']/p.a0, atol=1.e-13, rtol=0.)
    invoice = z['spot']*z['ds']+fresh*z['point_price']+E*z['advance_price']
    transfer = invoice-E*p.storage_linear
    bonds = np.c_[x[:, 11:14], -x[:, 11:14].sum(1)]
    positions = np.c_[x[:, 14:16], -x[:, 14:16].sum(1)]
    cost = sum(z[k] for k in ('cq', 'cj', 'extra', 'storage', 'adjustment'))
    wage, price = z['w'], z['bond_price']
    inc = np.column_stack([wage*z['nw'], transfer-wage*z['q']/p.al-cost,
                           sales-wage*z['nd']-invoice-z['ac'], np.zeros(len(x))])
    inc[:, 1:] += positions*(z['spot']-x[:, 16])[:, None]
    close(z['next_bonds'].sum(1), 0., atol=1.e-13)
    cash = z['consumption']+price[:, None]*z['next_bonds']-inc-bonds
    # Off solution the financial agent clears the book. Keep the actual gap.
    close(cash[:, :3], 0., atol=1.e-13)
    close(cash[:, 3]+price*z['raw_bond_sum'], 0., atol=1.e-13)
    resource = wage*z['n0']+sales-cost-z['ac']-E*p.storage_linear-z['consumption'].sum(1)
    close(resource-price*z['raw_bond_sum'], 0., atol=1.e-13)


def original_rows(m, x, z, future, due_gap, order):
    """Unscaled equations at a deterministic next state. One-payoff relative rows vanish."""
    p = m.p
    sdf = p.beta*(future['consumption']/z['consumption'])**-np.asarray(p.gamma)
    wi = sdf[:, 1]
    q, j, active = z['q'], z['j'], np.stack([z['a_'+i] for i in ('sc','mica','salt')], axis=1)
    marginal = m.mc0 + m.slopes*(z['raw_rate']-m.r0) + (z['m']-p.m_bar)[:, None]*m.expo
    marginal[:, :2] += z['raw_rho']
    close(marginal[:, :2], np.tile(marginal[:, 2, None], (1, 2)), atol=1.e-13, rtol=0.)
    cost = p.m_bar + marginal[:, 2] - m.theta*m.xi*(z['toll']-m.theta*q)
    production = (z['spot']-z['w']/p.al-cost-m.share*z['U']-m.k*(q-x[:, 17])
                  + p.adjustment_q*(wi*(future['q']-q)-(q-x[:, 4])))
    dj = m.change*(j-x[:, 8])
    investment = z['pj']+p.chi_j*j+p.congestion*x[:, 7:9].sum(1)+dj-wi*future['shadow'][:, 2]
    size = active/z['capacity'][:, None]
    step = (active-x[:, 20:23])/z['capacity'][:, None]
    rent = (m.cscale*(1-1/m.eta)*size**m.eta+.5*m.chi*step**2)@m.shares
    shadow = z['shadow'].copy()-(1-p.depreciation)*wi[:, None]*future['shadow'][:, [0,3,1,4,0]]
    shadow[:, 1:3] += p.congestion*j[:, None]-p.depreciation*wi[:, None]*future['shadow'][:, [3,1]]
    shadow[:, 2] -= dj
    shadow[:, [0,3,4]] -= rent[:, None]*np.r_[1.,p.ramp_weights]
    gap = (z['spot']-m.share*z['U']+p.storage_linear+p.storage_quadratic*z['inv']+z['adjust_deriv']
           -wi*(p.inventory_survival*(future['spot']+(1-m.share)*future['U'])+future['adjust_deriv']))
    activation = [z['entry_'+k]-wi*future['change_'+k] for k in ('sc','mica','salt')]
    raw = z['raw_rho']-m.kR*(z['raw_use']-1.)
    if m.storage:
        raw = z['raw_rho']+m.kB*z['raw_end']-wi[:, None]*future['raw_rho']
    price = (1-z['omega'])*z['p0']**(1-p.epsilon)+z['omega']*z['pb']**(1-p.epsilon)-1.
    labor = z['w']-p.labor_weight*z['nw']**p.labor_elasticity_power*z['consumption'][:, 0]**p.gamma[0]
    payoff = wi*(future['spot']-z['forward'])
    return np.column_stack([price, labor, z['raw_bond_sum'], production, investment, order,
                            z['bond_price'][:, None]-sdf, payoff, 0.*payoff, 0.*payoff, shadow,
                            wi*(z['planned']-future['q']), gap, due_gap, *activation, raw])

class Readiness(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cases = {k: fr.fa.Access(*fr.CASES[k])
                     for k in ('same_all_peak_1_plants_direct', '214_buffer_peak_4_joint_buffer')}

    def test_separate_shares_and_four_budgets(self):
        rng = np.random.default_rng(101)
        d = np.array([[.015, -.01], [-.006, .025], [.02, 0.], [0., -.017]])
        for a in self.cases.values():
            m = a.m
            v = rng.uniform(-.001, .001, size=(4, a.width))
            x, z = st.decode(a, v, d)
            ledger(m, x, z, d)
            self.assertGreater(abs(z['raw_bond_sum']).max(), 1.e-5)
            base = np.zeros_like(d)
            _, nominal = a.decode(v, base)
            _, unchanged = st.decode(a, v, base)
            for key, value in nominal.items():
                close(unchanged[key], value, atol=1.e-13, rtol=0.)
            self.assertEqual(m.e, .25)

    def test_due_envelope_from_finite_changes_in_payoff(self):
        for a in self.cases.values():
            m, p = a.m, a.m.p
            d = np.array([[.02, -.03], [-.01, .03]])
            v = np.random.default_rng(17).uniform(-.001, .001, size=(2, a.width))
            x, z = st.decode(a, v, d)
            next_v = np.c_[a.transition(x, z), -v[:, m.ns:]]
            _, f = st.decode(a, next_v, np.c_[[-.04, .02], d[:, 0]])
            eq = st.conditions(a, x, z, f, False)
            L = f['due']
            close(L, z['due_next'], rtol=0., atol=1.e-13)
            sdf = p.beta*(f['consumption'][:, 2]/z['consumption'][:, 2])**(-p.gamma[2])
            e = m.e+d[:, 0]
            def payoff(q):
                # Price taking: keep flexible input, labor, prices and discount factor fixed.
                revenue = f['pb']*f['yb']*(q/L)**p.alpha_c
                return sdf*(revenue-(1-e)*q*f['point_price'])-e*q*z['advance_price']/m.loss
            h = 1.e-5*L
            marginal = (payoff(L+h)-payoff(L-h))/(2*h)
            close(eq[:, 20], z['shadow_due']-marginal, atol=1.e-9, rtol=0.)
            order = p.adjustment_c*((z['c']-x[:, 5])-sdf*(f['c']-z['c']))
            order -= (1-m.late)*z['shadow_due']+m.late*sdf*f['shadow_due']
            close(eq[:, 5], order, atol=1.e-13, rtol=0.)
            expected = original_rows(m, x, z, f, z['shadow_due']-marginal, order)
            close(eq, expected, atol=1.e-9, rtol=0.)

    def test_one_delayed_pulse_without_native_impulses(self):
        public = read(st.OUT)['cases']
        d = np.zeros((69, 2))
        d[1:4, 0], d[2:5, 1] = .01, .01
        col = st.SC.index((1, 3))
        np.testing.assert_array_equal(st.calendar()[:, col], d)
        for key, a in self.cases.items():
            m, h = a.m, 1.e-3
            def force(scale):
                rhs = np.zeros((69, a.width))
                x, z = st.decode(a, rhs, scale*d)
                before, after = ({k:r[t] for k,r in z.items()} for t in [slice(None, -1), slice(1, None)])
                rhs[1:, :m.ns] = a.transition(x, z)[:-1]
                rhs[:-1, m.ns:] = -st.conditions(a, x[:-1], before, after, True)[:, a.keep]
                return rhs
            rhs = (force(h)-force(-h))/(2*h)
            vec = a.factor(68).solve(rhs.ravel()).reshape(69, a.width)
            close(vec[0, :m.ns], 0., atol=1.e-12)
            def observed(step):
                _, z = st.decode(a, step*vec, step*d)
                return fr.fa.observables(z)[:, fr.KEEP]
            expected = (observed(h)-observed(-h))/(2*h)
            close(expected, public[key]['responses'][col], atol=1.e-9, rtol=0.)


def products(paths, dates, labels):
    """Independent causal convolution. One shock at each possible date, then center in time."""
    keys = ('spot', 'q', 'physical', 'forward', 'q_mica', 'q_sc')
    t = np.arange(*dates)
    products = []
    for path in paths:
        p, q, s, f, mica, sc = [toeplitz(path[:, labels.index(k)], np.zeros(69)) for k in keys]
        def delta(x, lag=0):
            return x[t+lag]-x[t+lag-1]
        cells = np.stack([delta(p), delta(q), delta(s), (f-p)[t], delta(p, 1), delta(p, -1), delta(mica-sc)])
        cells = (cells-cells.mean(1, keepdims=True)).reshape(7, -1)
        gram = cells @ cells.T / (len(t)-1)
        order = 'pqsbflr'
        products.append([gram[order.index(x), order.index(y)] for x,y in fr.am.TERMS])
    return np.array(products)


def check_lp(record, D, book, variance, cap=None, floor=False):
    """Independent primal and dual bounds. No optimization or re-selection of histories."""
    dense = np.zeros(D.shape[1]+1)
    for i, q in record['x'].items():
        dense[int(i)] = q
    weights, val = dense[:-1], dense[-1]
    dual, equal = np.asarray(record['u']), np.asarray(record['w'])
    if floor:
        # Exact moment match. Normalize by unexpected one-month price variance.
        close(variance@weights, 1., atol=2.e-8, rtol=0.)
        close(D@weights, 0., atol=2.e-8)
        gradient = (book.T @ (dual[:3]-dual[3:]) + equal[0]*variance + D.T@equal[1:])
        slack = 1.+dual.sum()
        obj = max(abs(book@weights))
    else:
        # Minimax moment error. Normalize by expected centered price variation.
        close(weights.sum(), 1., atol=2.e-8, rtol=0.)
        size = len(D)
        gradient = D.T @ (dual[:size]-dual[size:2*size]) + equal[0]
        slack = 1.+dual[:2*size].sum()
        obj = max(abs(D@weights))
        if cap is not None:
            z = dual[2*size:]
            gradient += book.T @ (z[:3]-z[3:]) - cap*variance*z.sum()
            np.testing.assert_array_less(max(abs(book@weights)), cap*(variance@weights) + 2.e-8)
    np.testing.assert_array_less(max(-dense.min(), dual.max(), gradient.max(), -slack), 2.e-8)
    close([equal[0], val, record['value']], obj, atol=2.e-8, rtol=0.)


class StagingRecords(TestCase):
    def test_schedule_calendar(self):
        plan = [(t, n) for t in range(4) for n in (1, 3, 6, 12)]
        self.assertEqual(st.SC, plan)
        table = st.calendar()
        self.assertEqual(table.shape, (69, 16, 2))
        for j, (date, n) in enumerate(plan):
            for lag in (0, 1):
                mask = np.arange(69)-date-lag
                np.testing.assert_array_equal(table[:, j, lag], .01*((mask >= 0) & (mask < n)))

    def test_public_moments_and_certificates(self):
        report, old = read(st.OUT), read(ff.OUT)
        check_hashes(report, st.FILES)
        check_hashes(old, ff.FILES)
        self.assertEqual(report['plan'], st.PLAN)
        self.assertEqual(set(report['cases']), set(fr.CASES))
        self.assertEqual(len(fr.CASES), 16)
        targets, base, caps = ff.sources()
        self.assertEqual(set(st.PLAN['dates']), {'short', 'extended'})
        labels = report['plan']['points']
        for name, r in report['cases'].items():
            with self.subTest(design=name):
                self.assertLess(max(r['checks'].values()), 1.e-8)
                self.assertEqual(set(r['windows']), set(st.PLAN['dates']))
                ref = old['cases'][name]
                paths = np.asarray(r['responses'])
                self.assertEqual(paths.shape, (16, 69, len(labels)))
                close(paths[:, :-1, labels.index('forward')], paths[:, 1:, labels.index('spot')], atol=1.e-10)
                H = np.column_stack([ref['H'], r['H']])
                close(H.sum(0), 0., atol=1.e-12)
                for w, dates in st.PLAN['dates'].items():
                    scores = r['windows'][w]
                    extra = products(paths, dates, labels)
                    close(scores['moments'], extra, atol=1.e-13, rtol=1.e-11)
                    gram = np.vstack([base['cases'][name]['windows'][w]['moments'], extra])
                    self.assertEqual(gram.shape, (99, 15))
                    book, var = H/gram[:, 0], np.array(ref['r']+r['r'])/gram[:, 0]
                    self.assertGreater(var.min(), 0.)
                    outcomes = scores['bounds']
                    self.assertEqual(set(outcomes), {'routes','warehouse','basis','joint','monthly_joint'})
                    for target, group in outcomes.items():
                        source = 'monthly' if target == 'monthly_joint' else 'common_last'
                        data = np.asarray(targets['sessions'][w][source][-1])
                        qq, ss, bb, rr = data[[1, 2, 3, 6]]
                        widths = {1:qq, 7:np.sqrt(qq), 6:rr, 8:np.sqrt(ss), 9:np.sqrt(bb), 12:np.sqrt(qq*ss)}
                        indices = [1, 7, 6] + {'routes':[], 'warehouse':[8], 'basis':[9]}.get(target, [8,9,12])
                        scales = np.array([widths[i] for i in indices])
                        D = ((gram[:, indices]/gram[:, :1]-data[indices])/scales).T
                        for key, cap in caps.items():
                            check_lp(group[key], D, book, var, cap)
                        exact = target == 'routes' and group['free']['value'] < 1.e-9
                        self.assertEqual('floor' in group, exact)
                        if exact:
                            check_lp(group['floor'], D, book, var, floor=True)
