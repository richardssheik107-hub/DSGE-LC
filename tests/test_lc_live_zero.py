"""Portable #383 checks and an independent quantitative replay from raw stored controls."""
import argparse
from itertools import product
from pathlib import Path
import unittest

import numpy as np

from scripts.lc_evidence import live_zero as zero
from scripts.lc_evidence import emp_supply
from scripts.lc_evidence.record import check_hashes, digest, read, require, rows


class ZeroInventoryTests(unittest.TestCase):
    def test_calendar_counterparts(self):
        labels = np.array(list(product([-1, 1], repeat=3)))
        days = zero.histories(labels, 4)
        np.testing.assert_array_equal(days.reshape(-1, 12), list(product([-1, 1], repeat=12)))
        for j, k in product(range(4), range(3)):
            toggled = days.copy()
            toggled[:, j, k] *= -1
            np.testing.assert_array_equal(toggled, days[np.arange(4096) ^ zero.flip(j, k)])

    def test_partial_threshold(self):
        pay = np.full((4, 2), .45)
        selected = np.array([[0, 0], [1, 1], [1, 0], [0, 1]], dtype=bool)
        r = np.ones_like(pay)
        sales = np.ones_like(pay)
        sales[2, 0] = .005
        answer = zero.partial_threshold(np.full(4, .009), pay, selected, 1., r, sales, .25)
        self.assertTrue(np.isnan(answer[[0, 2]]).all())
        np.testing.assert_allclose(answer[[1, 3]], [.01, .02])
        r[1, 0] = 1.e-5
        self.assertTrue(np.isnan(zero.partial_threshold(
            np.full(4, .009), pay, selected, 1., r, sales, .25)[1]))

    def test_certificate(self):
        result = read(zero.OUT)
        check_hashes(result, zero.FILES)
        self.assertEqual(len(result['cases']), 5)
        for key, row in result['cases'].items():
            self.assertEqual(row['nodes'], 8**4)
            self.assertEqual(sum(row['demand_material'].values()), row['zero'])
            self.assertEqual(sum(row['comparison'].values()), 8**4)
            self.assertAlmostEqual(row['probability'], row['zero']/4096)
            if key.endswith('5'):
                self.assertEqual(row['kernel'], 16*(8**5-1)//7)
                self.assertEqual(row['zero'], row['strict'])
                self.assertEqual(row['zero']+sum(row['previous_zeros']), row['interior_zeros'])
                self.assertEqual(sum(row['children'].values()), row['zero'])
                self.assertGreater(row['ranges']['gross'][0], 0.)
                self.assertGreater(row['ranges']['gap'][0], 0.)
                self.assertLess(row['kkt_max'], 1.e-8)
                self.assertLess(row['quote_max'], 1.e-8)
            else:
                self.assertEqual(row['comparison']['first_only']+row['comparison']['second_only'], 0)


def local(live, output):
    """Read coefficients directly, with no calls to allocation, transition or valuation."""
    cert = read(output/'audit.json')
    check_hashes(cert, zero.FILES)
    require(cert == read(zero.OUT), 'Private and public aggregate records')
    m = emp_supply.Local(0).core
    a, d = m.p.inventory_survival, m.share
    arrays = {}
    for key, rec in cert['cases'].items():
        folder = (live/'限仓树A/c006/near/worker/d4' if key == 'near4' else
                  live/f'库存底线A/c006/{key[:-1]}/d{key[-1]}/direct')
        source = folder/'solution.npz'
        require(digest(source) == rec['artifact'] and digest(folder/'audit.json') == rec['record'],
                'Raw tree version')
        tab = rows(output/(key+'.csv'), cert['local_sha256'][key+'.csv'])
        def column(name):
            return np.array([float(r[name]) if r[name] else np.nan for r in tab])
        def check(name, value):
            np.testing.assert_allclose(column(name), value, atol=1.e-12, rtol=0., err_msg=name)
        with np.load(source, allow_pickle=False) as file:
            state = file['x4']
            controls = file['v4']
            y = m.positive_anchor*np.exp(controls[:, :m.npositive])
            inv = y[:, 17]-m.qref
            output_q = y[:, 0]
            price = y[:, 4]
            protected = m.e*((1-m.late)*y[:, 2]+m.late*state[:, 5])/a
            check('free', inv/output_q)
            check('gross', (inv+protected)/output_q)
            check('pledged', (1.-m.tau)*protected/output_q)
            check('client', m.tau*protected/output_q)
            check('survived', a*state[:, 18]/output_q)
            check('basis', y[:, 5]/price-1.)
            for i, name in enumerate(('producer', 'downstream')):
                check(name, controls[:, m.npositive+i]/output_q)
            check('financial', -controls[:, m.npositive:m.npositive+2].sum(1)/output_q)
            require(np.max(abs(column('producer')+column('downstream')+column('financial'))) < 1.e-11,
                    'Clearing by owner')
            for i, route in enumerate(['sc', 'mica']):
                arrivals = 1.+controls[:, i+22]
                check('arrival_'+route, arrivals)
                check('final_'+route, state[:, i+25]+1.+arrivals-column('ore_use_'+route))
            # Recover each dated sign from changes in the actual exogenous states.
            for j in range(1, 5):
                earlier, now = file[f'x{j-1}'], file[f'x{j}']
                shocks = now[:, :3]-np.repeat(earlier[:, :3], 8, axis=0)*m.p.shock_persistence[:3]
                shocks[:, 0] = now[:, 0]-now[:, 23]
                for i, field in enumerate(zero.SIGNS):
                    signs = np.where(shocks[:, i] > 0, '+', '-')
                    np.testing.assert_array_equal(np.repeat(signs, 8**(4-j)), [q[field][j-1] for q in tab])
            empty = abs(inv) <= 1.e-8
            check('zero', empty)
            arrays[key] = empty
            require(int(empty.sum()) == rec['zero'], 'Historical support')
            if not key.endswith('5'):
                continue
            following = file['v5'].reshape(4096, 8, -1)
            y1 = m.positive_anchor*np.exp(following[:, :, :m.npositive])
            x1 = file['x5'].reshape(4096, 8, -1)
            inv1 = y1[:, :, 17]-m.qref
            fee1 = m.e*((1.-m.late)*y1[:, :, 2]+m.late*x1[:, :, 5])/a
            early = m.u*np.maximum(0., d*(output_q+a*state[:, 18]-inv-protected)-a*state[:, 18])
            next_early = m.u*np.maximum(0., d*(y1[:, :, 0]+a*x1[:, :, 18]-inv1-fee1)-a*x1[:, :, 18])
            kernel = m.p.beta*np.exp(m.p.gamma[1]*(controls[:, 8, None]-following[:, :, 8]))
            benefit = a*(y1[:, :, 4]+(1.-d)*next_early)+m.kI*(inv1-inv[:, None])
            gap = (price+m.p.storage_linear+m.p.storage_quadratic*inv-d*early+
                   m.kI*(inv-state[:, 18])-(kernel*benefit).mean(1))
            check('gap', gap)
            check('gap_over_price', gap/price)
            check('children_zero', 2*(abs(inv1) <= 1.e-8).sum(1))
            check('expected_free', (kernel*inv1).mean(1)/kernel.mean(1)/output_q)
            check('gap_over_price', sum(column(t) for t in ('carry', 'expedite', 'adjust', 'storage')))
            require(np.all(gap[empty] > 1.e-8) and np.max(abs(gap[~empty])) < 1.e-8, 'Strict corner')
            for name, select in [('all_step_over_q', np.ones_like(inv1, dtype=bool)),
                                 ('zero_step_over_q', abs(inv1) <= 1.e-8)]:
                qty = column(name)*output_q
                ok = np.isfinite(qty)
                increment = select[ok]*qty[ok, None]
                change = (m.kI-a*(1.-d)*d*m.u)*increment
                np.testing.assert_allclose((kernel[ok]*change).mean(1), gap[ok], atol=1.e-13, rtol=0.)
    for key, matched in cert['matched'].items():
        for alt, report in matched.items():
            require(int(arrays[key][arrays[alt]].sum()) == report['sets']['both'], 'Shock path overlap')
    print('Checked all five 4096-history files incl. two original 8-child Euler calculations')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--local', nargs=2, type=Path)
    args, rest = parser.parse_known_args()
    if args.local:
        local(*args.local)
    else:
        unittest.main(argv=[__file__, *rest])
