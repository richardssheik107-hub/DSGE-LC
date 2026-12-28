"""Synthetic buyer envelopes with different exercise faces across 16 signs."""
from copy import deepcopy
from types import SimpleNamespace
import unittest

import numpy as np
from numpy.testing import assert_array_equal

from scripts.lc_evidence import dispatch_advance_envelope as env, dispatch_model as model


def sample(no_right=False):
    p = SimpleNamespace(alpha_c=.15, alpha_s=.21, adjustment_c=.31, storage_linear=.047,
                        gamma=(1.1, .8, 1.7, 1.2), beta=.96, inventory_survival=.89,
                        labor_share=.45, ab=1.1, fixed_factor=.87, phi=.1, epsilon=1.4, a0=1., al=1.)
    m = SimpleNamespace(nu=26, late=.25, e=.25, loss=p.inventory_survival, tau=.5, share=.27,
                        pref=.87, qref=1.36, c0=SimpleNamespace(spot=1.21, flexible=1.), p=p,
                        pickup_r=.09375, flex_k=.7, prob=np.full(16, 1./16.))
    t = SimpleNamespace(m=m)

    def date(first, second, shock, move):
        n = len(first)
        x = np.zeros((n, 27))
        x[:, 5], x[:, 19] = first, .75*first+.25*second
        spot, ds = 1.05+.08*shock, 1.+.12*shock
        charge, rush = .15-.06*shock, .22+.06*shock
        point = spot+m.tau*charge
        c = .87+.22*shock
        ones = np.ones(n)
        revenue = spot*ds/p.alpha_s
        z = dict(spot=spot, ds=ds, c=c, q=1.8*ones, due=x[:, 19]-move, nd=p.labor_share*revenue,
                 w=ones, nw=2.*ones, pb=ones, yb=revenue, p0=ones, omega=.4*ones, bond_price=.97*ones,
                 next_bonds=np.zeros((n, 4)), raw_bond_sum=np.zeros(n), physical=.2*ones,
                 consumption=np.column_stack([ones, 1.+.08*shock, 1.12-.17*shock, 1.+.07*shock]),
                 shadow_due=.23*shock, charge=charge, U=rush, ac=.5*p.adjustment_c*(c-first)**2,
                 point_price=point, advance_price=point-m.share*rush+p.storage_linear)
        model.adapt(m, x, z)
        z.update(defer=move, backlog=np.zeros(n), due=x[:, 19], physical_delivery=ds+x[:, 19]-move)
        return x, z

    x, z = date(np.array([.4, .92, 1.15]), np.array([1.02, .83, .64]),
                np.array([-1., 0., 1.]), np.zeros(3))
    first = np.repeat(z['c'], 16)
    cap = .5625*first
    fraction = np.tile([0., 0., .1, .4, .7, 1., 1., 1.], 6)
    upper = np.tile([0., 0., 0., 0., 0., 0., .13, .32], 6)
    lower = np.tile([.17, 0., 0., 0., 0., 0., 0., 0.], 6)
    if no_right:
        fraction.fill(0.)
        upper.fill(0.)
    shock = np.tile(np.linspace(-1., 1., 16), 3)+.2*first
    _, f = date(first, np.repeat(x[:, 5], 16), shock, fraction*cap)
    f.update(mu_upper=upper, mu_lower=lower, xi=fraction*cap/m.qref+(upper-lower)/m.pref)
    # Generate the unmodified #605 rows independently of the envelope audit.
    full = {k:v.reshape(3, 16, *v.shape[1:]) for k,v in f.items()}
    sdf = p.beta*(full['consumption'][:, :, 2]/z['consumption'][:, None, 2])**-p.gamma[2]
    correction = .5625*((full['mu_upper']*sdf)@m.prob)

    def equations(scaled):
        eq = np.zeros((3, 32))
        rows = model.conditions(m, lambda *_:np.zeros(3*26), x, z, full, scaled, m.prob)
        eq[:, :26] = rows.reshape(3, 26)
        eq[:, 5] -= correction/(m.c0.spot if scaled else 1.)
        return eq

    return t, x, z, f, equations(False), equations(True)


class EnvelopeTests(unittest.TestCase):
    def test_three_faces_and_lower_only_nesting(self):
        for off in (True, False):
            args = sample(off)
            before = deepcopy(args)
            errors = env.audit(*args)
            self.assertTrue(all(0. <= v < 5.e-14 for v in errors.values()), errors)
            for i in (2, 3):
                for k, v in args[i].items():
                    assert_array_equal(v, before[i][k])

    def test_both_rows_and_distinct_price_scalers(self):
        for index, label in ((4, 'raw'), (5, 'scaled')):
            for row, name in ((5, 'order'), (20, 'queue')):
                args = sample()
                args[index][1, row] -= .17
                errors = env.audit(*args)
                self.assertAlmostEqual(errors['advance_'+name+'_'+label], .17)

    def test_wrong_sign_wrong_discount_or_direct_due_effect(self):
        t, x, z, f, raw, scaled = sample()
        p = t.m.p
        sdf = p.beta*(z['consumption'][:, None, 2]/f['consumption'][:, 2].reshape(3, 16))**p.gamma[2]
        mu = f['mu_upper'].reshape(3, 16)
        term = .5625*(sdf*mu).mean(1)
        for delta in (term, 2.*term, term-.5625*p.beta*mu.mean(1), term-.5625*sdf.mean(1)*mu.mean(1)):
            bad = raw.copy()
            bad[:, 5] += delta
            self.assertGreater(env.audit(t, x, z, f, bad, scaled)['advance_order_raw'], 1.e-4)
        bad = raw.copy()
        bad[:, 20] -= term
        self.assertGreater(env.audit(t, x, z, f, bad, scaled)['advance_queue_raw'], .01)

    def test_projection_corruption_and_one_bad_child(self):
        for field, check in (('xi', 'projection'), ('mu_lower', 'projection'),
                             ('mu_upper', 'projection'), ('defer', 'projection'),
                             ('backlog', 'timing'), ('physical_delivery', 'clock'),
                             ('due', 'clock'), ('held_old', 'pickup'), ('picked', 'pickup'),
                             ('gate_out', 'pickup'), ('queue_shadow', 'shadow'),
                             ('ac', 'costs'), ('dispatch_bill', 'costs'), ('nd', 'inputs'),
                             ('advance_price', 'prices'), ('point_price', 'prices')):
            with self.subTest(field=field):
                args = sample()
                args[3][field][-1] += .1
                self.assertGreater(env.audit(*args)['advance_'+check], .001)

    def test_wrong_pairing_and_missing_signs(self):
        t, x, z, f, raw, scaled = sample()
        bad = {k:np.roll(v, 16, axis=0) for k,v in f.items()}
        self.assertGreater(env.audit(t, x, z, bad, raw, scaled)['advance_clock'], .01)
        for malformed in ({k:v[::2] for k,v in f.items()}, dict(f, mu_lower=f['mu_lower'][:-1])):
            with self.assertRaises(ValueError):
                env.audit(t, x, z, malformed, raw, scaled)
        with self.assertRaises(ValueError):
            env.audit(t, x, z, f, raw[:, :26], scaled)
        t.m.prob[0] += .01
        with self.assertRaises(ValueError):
            env.audit(t, x, z, f, raw, scaled)
