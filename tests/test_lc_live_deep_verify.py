"""#387. Synthetic checks and local replay, without extracting the six-step archive."""
import argparse
from io import BytesIO
import json
from pathlib import Path
import unittest
from zipfile import ZipFile

import numpy as np

from scripts.lc_evidence import live_deep_verify as v
from scripts.lc_evidence.record import read, require


class DeepTests(unittest.TestCase):
    def test_streaming_and_integrity(self):
        data = BytesIO()
        arrays = {f'{name}{j}': np.arange(8**j*n, dtype=float).reshape(8**j, n)
                  for j in range(4) for name, n in [('x', 27), ('v', 32)]}
        np.savez_compressed(data, **arrays)
        with ZipFile(data, 'r') as source:
            count = 0
            for j, x, c, y, u in v.batches(source, 3):
                self.assertFalse(x.flags.writeable)
                for name, a, offset in [('x', x, 0), ('v', c, 0), ('x', y, 1), ('v', u, 1)]:
                    np.testing.assert_array_equal(a, arrays[f'{name}{j+offset}'])
                count += len(x)
            self.assertEqual(count, 73)
            with self.assertRaises(ValueError):
                with v.matrix(source, 'x2', (64, 27)) as block:
                    block(32)

    def test_full_payoff_and_interior(self):
        consumption = np.ones((1, 4))
        future = np.ones((16, 4))
        price = 100.+v.SIGNS@np.array([1., 2., 3., 4.])
        quote = np.array([100.])
        m, bond, gain, values = v.reprice(consumption, future, quote, price, .98, [1., 2., 2., 2.])
        np.testing.assert_allclose(bond, .98)
        np.testing.assert_allclose(values, 100.)
        self.assertLess(max(v.price_errors(quote, np.zeros((1, 3)), gain, values).values()), 1.e-12)
        # An omitted collateral sign changes the valuation for this synthetic input.
        self.assertNotAlmostEqual((m[:, 1::2, 0]*price[1::2]).mean(), 98.)
        future[:, 2] = np.sqrt(100./price)
        _, _, changed, respective = v.reprice(consumption, future, quote, price, .98, [1., 2., 2., 2.])
        self.assertGreater(v.price_errors(quote, np.zeros((1, 3)), changed, respective)['price'], .1)

    def test_equal_caps_median(self):
        value = np.array([[3., 7., 4.], [4., 4., 3.]])
        quote = np.array([4., 4.])
        h = np.array([[-.5, .5, 0.], [.1, .4, -.5]])
        gain = .98*(value-quote[:, None])
        self.assertLess(max(v.price_errors(quote, h, gain, value, .5).values()), 1.e-12)
        self.assertGreater(v.price_errors(quote, -h, gain, value, .5)['regret'], 0.)
        self.assertGreater(v.price_errors(quote+.1, h, gain, value, .5)['median_quote'], 0.)
        self.assertGreater(v.price_errors(quote, 2.*h, gain, value, .5)['headroom'], 0.)

    def test_boundary_and_contacts(self):
        self.assertEqual(v.comp(np.array([0., 1.]), np.array([2., 0.])), 0.)
        self.assertGreater(v.comp(np.array([0., 1.]), np.array([-2., 0.])), 0.)
        self.assertGreater(v.comp(np.array([1., 1.]), np.array([2., 0.])), 0.)
        z = dict(inv=np.array([0., 1., 1.]), margins=dict(net_fee=np.array([0., -.1, 1.]),
                 net_spot=np.array([.1, -.1, .1])), fee=np.array([.01, -.01, 1.]),
                 margin=np.ones(3), floor=-.1, q=np.ones(3), reserve=np.ones(3),
                 tight=np.zeros((3, 6), dtype=bool), h=np.zeros((3, 3)))
        result = v.layer(6, 6)
        v.update(result, z, None, dict(one=0.))
        self.assertEqual(result['failures'], {'net_fee': 2, 'net_spot': 1})
        self.assertEqual((result['bad'], result['fee_only'], result['gross_fee_nonpositive']), (2, 1, 1))
        self.assertEqual(result['zero_and_bad'], 1)
        self.assertIsNone(result['strict'])


def local(run, live, mode, term, depth):
    from scripts.lc_evidence import live_deep as src
    t = src.system((run, live/'双标尺A', live/'仓量A', mode, term))
    if depth in (3, 4, 5):
        folder = (live/f'库存底线A/c006/{term}/d{depth}/direct' if mode == 'free' else
                  live/f'限仓树A/c006/near/{term}/d{depth}')
    else:
        folder = live/f'六期A/{mode}_{term}'
    audit = read(folder/'audit.json')
    result = v.verify(t, folder)
    json.dumps(result, allow_nan=False)
    n = (8**depth-1)//7
    require(result['parents'] == n and result['branches'] == 16*n and result['nodes'] == n+8**depth,
            'All nodes')
    require(result['agrees'], 'Independent verdict differs')
    if depth == 6:
        for a, b in zip(result['layers'], audit['stock'], strict=True):
            require(a['zero'] == b['zero'] and a['bad'] == b['bad'] and
                    abs(a['positive_floor']-b['minimum']) < 1.e-10, 'Layer mismatch')
    print(mode, term, depth, 'independent economic pass', result['economic'],
          'raw', result['raw'], 'settle', result['settlement'], 'branches', result['branches'])
    for row in result['layers']:
        print(row['layer'], 'zero', row['zero'], 'strict', row['strict'], 'failed', row['bad'],
              row['failures'], 'first', row['first_bad'], 'overlap', row['zero_and_bad'],
              'gross fee nonpositive', row['gross_fee_nonpositive'], 'min fee', row['gross_fee_min'],
              'min after credit', row['minima']['net_fee'])
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--local', nargs=2, type=Path)
    parser.add_argument('--mode', choices=('free', 'near'), default='free')
    parser.add_argument('--term', choices=('worker', 'shared'), default='worker')
    parser.add_argument('--depth', type=int, choices=(3, 4, 5, 6), default=3)
    args, others = parser.parse_known_args()
    if args.local:
        local(*args.local, args.mode, args.term, args.depth)
    else:
        unittest.main(argv=[__file__, *others])
