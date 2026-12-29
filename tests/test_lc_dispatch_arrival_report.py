"""Synthetic #815 signed receipts and two consecutive physical panels. No solver."""
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal

from scripts.lc_evidence import dispatch_arrival_report as report

flows = report.flows


def receipts():
    def audit(sign):
        return dict(sign=sign, fraction=1., branches=9360, orders=73, passed=True, limit=2.e-10,
                    failed={}, bad={}, maxima=dict(lock_raw=1.e-12, cross_raw=2.e-12,
                                                  raw=4.e-10, scaled=3.e-10, settlement=1.e-14),
                    minima=dict(posted_sc=.96, inherited_sc=.95, strict=.2),
                    margins=[dict(month=j, n=8**j, nonpositive=0, over=0, binding=0,
                                  min_debt=.2, net=.3, gross=.5, zero=0) for j in range(5)])

    return {(d,k):dict(input=dict(date=d, pair=k, layer=2 if d == '2026-03' else 1,
                                   control='a'*64, source='b'*64, probe='c'*64,
                                   embedding=dict(states=0., allocation=0., limit=0.)),
                       solve='d'*64, policy='e'*64, achieved=1., passed=True,
                       checks=[audit(2*k+1), audit(2*k)])
            for d in report.DAYS for k in range(8)}


class TestReceipts(unittest.TestCase):
    def setUp(self):
        self.key = report.DAYS[-1], 7

    def test_full_and_partial(self):
        book = receipts()
        self.assertEqual(report.validate_set(book),
                         dict(pairs=40, accepted=40, signed=80, edges=748800, peak=4.e-10))
        record = book[self.key]
        record.update(passed=False, achieved=.5, reason='No completed solution')
        del record['checks'], record['policy']
        self.assertEqual(report.validate_set(book),
                         dict(pairs=40, accepted=39, signed=78, edges=78*9360, peak=4.e-10))

    def test_no_dropped_or_reassigned_address(self):
        for action in ('drop', 'extra', 'pair', 'day', 'one_sign', 'partial'):
            book = receipts()
            row = book[self.key]
            if action == 'drop':
                del book[self.key]
            elif action == 'extra':
                book[self.key[0],8] = row
            elif action == 'pair':
                row['input']['pair'] = 0
            elif action == 'day':
                row['input']['date'] = report.DAYS[0]
            elif action == 'one_sign':
                row['checks'].pop()
            else:
                row['achieved'] = .99
            with self.subTest(action=action), self.assertRaises(ValueError):
                report.validate_set(book)

    def test_signs_belong_to_the_parent(self):
        for signs in ((99,98), (1,0), (14,13), (14,15), (15,15)):
            book = receipts()
            for entry, sign in zip(book[self.key]['checks'], signs, strict=True):
                entry['sign'] = sign
            with self.subTest(signs=signs), self.assertRaises(ValueError):
                report.validate_set(book)

    def test_reject_unearned_success_on_either_sign(self):
        for key, value in (('orders',72), ('branches',9359), ('passed',False), ('fraction',.9),
                           ('limit',report.T*1.01), ('limit',-1.), ('failed',{'raw':.01}),
                           ('bad',{'posted_sc':0.})):
            for j in range(2):
                book = receipts()
                book[self.key]['checks'][j][key] = value
                with self.subTest(key=key,j=j), self.assertRaises(ValueError):
                    report.validate_set(book)

    def test_gates_and_layers(self):
        for key, value in (('posted_sc',0.), ('inherited_sc',-.001), ('strict',0.),
                           ('raw',report.T*1.01), ('cross_raw',report.T*1.01),
                           ('settlement',1.e-10), ('over',1), ('nonpositive',1), ('month',1), ('n',1)):
            book = receipts()
            row = book[self.key]['checks'][1]
            target = (row['maxima'] if key in row['maxima'] else row['minima']
                      if key in row['minima'] else row['margins'][3])
            target[key] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                report.validate_set(book)
        for key in ('lock_raw', 'cross_raw', 'raw', 'scaled', 'posted_sc', 'inherited_sc', 'margins'):
            book = receipts()
            row = book[self.key]['checks'][0]
            if key == 'margins':
                row['margins'].pop()
            else:
                del (row['maxima'] if key in row['maxima'] else row['minima'])[key]
            with self.subTest(key=key), self.assertRaises(ValueError):
                report.validate_set(book)

    def test_solver_digest_and_probe_checked_before_loading(self):
        for action in ('source', 'probe', 'solve'):
            row = receipts()[report.DAYS[0], 0]
            stamp = dict(source='b'*64, probe='c'*64)
            if action == 'solve':
                row['solve'] = 'f'*64
            else:
                row['input'][action] = 'f'*64
            with (self.subTest(action=action), patch.object(report, 'read', return_value=row),
                  patch.object(report, 'digest', return_value='d'*64),
                  patch.object(report.fit, 'load') as load, self.assertRaises(ValueError)):
                report.ledger(report.ROOT, stamp)
            load.assert_not_called()

    def test_policy_and_completed_level_match_frozen_receipt(self):
        row = receipts()[report.DAYS[0], 0]
        stamp = dict(source='b'*64, probe='c'*64)
        for achieved, sha in ((.5,row['policy']), (1.,'f'*64)):
            loaded = dict(achieved=achieved, levels=[1.]), (None, sha)
            with (self.subTest(achieved=achieved), patch.object(report, 'read', return_value=row),
                  patch.object(report, 'digest', return_value=row['solve']),
                  patch.object(report.fit, 'load', return_value=loaded) as load,
                  self.assertRaises(ValueError)):
                report.ledger(report.ROOT, stamp)
            load.assert_called_once()


def panel(posted, shift=0.):
    """Construct level accounts directly, with separate ore, toll and custody lots."""
    m = SimpleNamespace(loss=.99, pickup_r=.09375, e=.25, mix=np.array([.3,.3,.4]),
                        feed0=np.array([.35,.35]))
    X, V, nodes = [], [], []
    for j in range(5):
        n = 8**j
        ix = np.arange(n, dtype=float)
        x = np.zeros((n,28 if posted and 1 <= j <= 3 else 27))
        v = np.zeros((n,33 if posted and j < 3 else 32))
        X.append(x)
        V.append(v)
        c = 1.+.002*j+.0001*(ix % 8)
        inv = .2+.01*(j % 2)+.0003*(ix % 8)
        if j:
            def prev(key):
                return np.repeat(nodes[-1][key], 8)
            x[:,4], x[:,5], x[:,18], x[:,19] = prev('q'), prev('c'), prev('inv'), prev('due_next')
            prior = prev('plant_stock')
            lag_held = prev('held')
            start = np.repeat(nodes[-1]['raw_end'], 8, axis=0)
        else:
            x[:,5] = x[:,19] = 1.
            lag_held = np.full(n, m.pickup_r)
            prior = inv+lag_held+m.e/m.loss
            start = np.zeros((n,2))
        held = m.pickup_r*x[:,5]
        picked = x[:,19]-held+m.loss*lag_held
        due = .75*c+.25*x[:,5]
        stock = inv+held+m.e*due/m.loss
        flex = .42+.001*(ix % 8)
        gate = flex+picked
        q = gate+stock-m.loss*prior
        free_q = flex+inv-m.loss*x[:,18]
        toll = .5*(q-free_q)
        own = (q-toll)[:,None]*np.array([.36,.34,.30])
        use = own[:,:2]/m.feed0
        buy = np.column_stack([.956+.001*(ix % 8), 1.12+.003*(ix % 8)])
        if x.shape[1] == 28:
            x[:,27] = buy[:,0] = prev('posted_sc')
        end = start+buy-use
        spot = .8+.02*j+.001*(ix % 8)
        z = dict(q=q, spot=spot, forward=spot+.012, c=c, planned=1.1+.002*ix,
                 held=held, picked=picked, inv=inv, plant_stock=stock, due_next=due, ds=flex,
                 gate_out=gate, unassigned=free_q, toll=toll, own=own.sum(1),
                 raw_start=start, raw_buy=buy, raw_use=use, raw_end=end,
                 raw_cost=.01+.0001*ix, raw_rho=np.column_stack([.04+.0001*ix, -.03+.0001*ix]))
        if v.shape[1] == 33:
            v[:,32] = .96+.0004*ix+shift
            z['posted_sc'] = v[:,32].copy()
        for i,k in enumerate(('sc','mica','salt')):
            z['toll_'+k] = toll*m.mix[i]
            z['q_'+k] = own[:,i]+z['toll_'+k]
        nodes.append(z)
    index = {id(x):i for i,x in enumerate(X)}
    return SimpleNamespace(m=m, allocation=lambda x,v:nodes[index[id(x)]]), X, V, nodes


class TestFlows(unittest.TestCase):
    def test_levels_and_shared_successors(self):
        for posted in (False,True):
            t, X, V, nodes = panel(posted)
            for j in (1,2):
                data = flows.physical(t, X, V, j)
                self.assertEqual(tuple(data), flows.FIELDS)
                self.assertTrue(all(v.shape == (8**(j+1),2) for v in data.values()))
                for col in range(2):
                    a,b,c = nodes[j+col-1:j+col+2]
                    def dated(name, values):
                        expected = np.repeat(values, 8) if col == 0 else values
                        assert_allclose(data[name][:,col], expected, atol=1.e-13, rtol=0.)
                    for name, key, offset in (('mine_start','raw_start',1), ('mine_end','raw_end',1),
                                              ('mine_deviation','raw_end',0), ('mine_pressure','raw_rho',0),
                                              ('mine_use','raw_use',0), ('mine_receipt','raw_buy',0)):
                        dated(name, b[key][:,0]+offset)
                    dated('order_dated', np.repeat(a['posted_sc'],8) if posted else b['raw_buy'][:,0])
                    dated('shadow_parent', np.repeat(a['raw_rho'][:,0],8))
                    dated('old_order', np.repeat(a['c'],8))
                    dated('plan', np.repeat(a['planned'],8))
                    dated('bill', b['raw_cost'])
                    dated('reserve', b['due_next']*.25/.99)
                    dated('held', b['held'])
                    dated('P', b['spot'])
                    dated('F', b['forward'])
                    price = c['spot'].reshape(-1,8).mean(1)
                    dated('E_next_p', price)
                    dated('premium', price-b['forward'])
                    dated('basis', np.log(b['forward']/b['spot']))
                assert_array_equal(data['mine_start'][:,1], data['mine_end'][:,0])

    def test_wrong_posting_or_balance(self):
        for key in ('missing','control','posted_sc','raw_buy','raw_end','raw_use','held','toll_sc'):
            t, X, V, nodes = panel(True)
            if key == 'missing':
                del nodes[1]['posted_sc']
            elif key == 'control':
                V[1][-1,32] += .001
            elif key == 'posted_sc':
                nodes[1][key][-1] += .001
            else:
                nodes[2][key][-1] += .001
            with self.subTest(key=key), self.assertRaises(ValueError):
                flows.physical(t, X, V, 1)

    def test_balanced_zero_opening_is_not_interior(self):
        t, X, V, nodes = panel(True)
        # Keep both inter-month links and all ore balances intact.
        nodes[0]['raw_end'][:,0] -= 1.
        for z in nodes[1:3]:
            z['raw_start'][:,0] -= 1.
            z['raw_end'][:,0] -= 1.
        with self.assertRaisesRegex(ValueError, 'Physical feed units'):
            flows.physical(t, X, V, 1)

    def test_paired_flow_and_pooled_minimum(self):
        def extract(shift):
            t, X, V, _ = panel(True, shift)
            return flows.physical(t, X, V, 1)
        base, low, high = extract(0.), extract(-.01), extract(.01)
        down, up = flows.compare(base,low), flows.compare(base,high)
        pooled = flows.pooled([down, up])
        assert_allclose(pooled['mine_receipt']['mean'], [0.,0.], atol=1.e-14)
        assert_allclose(pooled['mine_end']['absolute'], [.01,.02])
        assert_array_equal(pooled['new']['minimum'], low['mine_end'].min(axis=0))
        for key in ('mine_use','gate','stock_change','q_sc','physical'):
            high[key][-1,1] += .1
            with self.subTest(key=key), self.assertRaises(ValueError):
                flows.compare(base, high)
            high[key][-1,1] -= .1


if __name__ == '__main__':
    unittest.main()
