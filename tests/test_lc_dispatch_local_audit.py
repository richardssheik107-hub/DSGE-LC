"""Public, small-fixture checks for #736. No historical control arrays."""
from dataclasses import asdict, replace
from types import SimpleNamespace
from unittest.mock import patch
import unittest

import numpy as np

from model.dsge.parameters import Parameters
from scripts.lc_evidence import dispatch_local_audit as audit


def fixture():
    p = Parameters()
    b = SimpleNamespace(p=p, primitive=p.shock_scales, k=2., chi=3., charge_store=p.storage_linear)
    m = SimpleNamespace(base_model=b, c0=SimpleNamespace(q=.2), e=.25, late=.25, loss=.99,
                        pickup_r=.09375, p=p, charge_store=p.storage_linear, primitive=p.shock_scales)
    t = SimpleNamespace(m=m)
    key = dict(sign=9, cover=.4)
    x = np.zeros(27)
    x[:6] = [.13, -.17, .01, p.shock_scales[3], .2, .08]
    x[19] = .09
    x = audit._opening(m,key,x)
    low = x.copy()
    low[3] *= -1.
    t.s = x.copy()
    frozen = dict(starts=[x,low], key=key.copy(), fixed='base', params=asdict(p),
                  primitive=p.shock_scales, base=dict(adjustment_q=p.adjustment_q, k=b.k, chi=b.chi,
                  storage_linear=p.storage_linear,pickup_r=m.pickup_r,demand_rho=p.shock_persistence[0],
                  ore_sigma=p.shock_scales[1],gamma_F=p.gamma[3]))
    return t, key, frozen


def propagate(t, v):
    states = []
    for j, controls in enumerate(v):
        state = np.tile(t.s,(len(controls), 1))
        state[:,3] *= t.m.p.shock_persistence[3]**j
        states.append(state)
    return states


class LocalParameterAudit(unittest.TestCase):
    def test_same_opening_stock_prior_cohort_and_fixed_history(self):
        t, key, f = fixture()
        start = f['starts'][0]
        t.m.pickup_r += .01
        x = audit._opening(t.m,key,start)
        # (.09-.75*.08)/.25 = .12 from the older order, not .08.
        self.assertAlmostEqual(x[18]-start[18], -.0012)
        self.assertAlmostEqual(x[18]+.25*.09/.99+.12*t.m.pickup_r, .08)
        np.testing.assert_array_equal(np.delete(x,18), np.delete(start,18))
        with self.assertRaisesRegex(ValueError, 'Funded'):
            audit._opening(t.m,dict(key,cover=.01),start)

    def test_reject_second_parameter_changed_or_old_units_lost(self):
        t, _, f = fixture()
        t.m.base_model._local_dispatch_shift = 'chi'
        with patch.object(audit.par, 'values', return_value=f['base']), patch.object(
                audit, '_fixed', return_value='base') as units:
            audit._check_parameter(t,f,'chi',0.)
            p = t.m.p
            t.m.p = replace(p, beta=p.beta-.001)
            with self.assertRaisesRegex(ValueError, 'Unexpected'):
                audit._check_parameter(t,f,'chi',0.)
            t.m.p = p
            units.return_value = 'different'
            with self.assertRaisesRegex(ValueError, 'Unexpected'):
                audit._check_parameter(t,f,'chi',0.)

    def test_sigma_targets_future_kernel_and_both_cached_loadings(self):
        t, _, f = fixture()
        name = 'ore_sigma'
        t.m.base_model._local_dispatch_shift = name
        new = f['base'][name]*audit.exp(.001)
        p = t.m.p
        vector = (p.shock_scales[0],new,*p.shock_scales[2:])
        t.m.p = replace(p,shock_scales=vector)
        with patch.object(audit.par,'values',return_value=dict(f['base'],ore_sigma=new)), patch.object(
                audit,'_fixed',return_value='base'):
            with self.assertRaisesRegex(ValueError, 'Unexpected'):
                audit._check_parameter(t,f,name,.001)
            t.m.primitive = vector
            audit._check_parameter(t,f,name,.001)
            self.assertEqual(audit._opening(t.m,f['key'],t.s)[1], -.17)

    def test_two_sign_replay_restores_root_even_after_rejection(self):
        t, key, f = fixture()
        v = [np.zeros((8**j,32)) for j in range(5)]
        x = propagate(t,v)
        saved = t.s
        def verdict(tree, state, controls, info, sign, expected):
            np.testing.assert_array_equal(state[0][0],expected)
            self.assertEqual(state[1][0,3],expected[3]*t.m.p.shock_persistence[3])
            return dict(sign=sign,passed=True)
        with patch.object(audit,'_check_parameter'), patch.object(
                audit.arrival.b,'states',side_effect=propagate), patch.object(
                audit,'_sign',side_effect=verdict):
            rows = audit.verify(t,x,v,key,f,'demand_rho',.001)
            self.assertEqual([a['sign'] for a in rows],[9,8])
            self.assertIs(t.s,saved)
            x[0][0,1] += .001
            with self.assertRaisesRegex(ValueError,'historical'):
                audit.verify(t,x,v,key,f,'ore_sigma',.001)
            self.assertIs(t.s,saved)
            x[0][0,1] -= .001
            x[3][18,3] += .01
            with self.assertRaises((ValueError,AssertionError)):
                audit.verify(t,x,v,key,f,'demand_rho',.001)
            self.assertIs(t.s,saved)
