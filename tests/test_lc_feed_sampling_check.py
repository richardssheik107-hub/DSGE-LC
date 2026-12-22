"""Independent checks of finite-history convolution and stock-coverage geometry."""
import unittest

import numpy as np
from scipy.optimize import linprog

from scripts.lc_evidence import feed_sampling as fs


def in_book(points, goal):
    """A nonnegative mixture with total <= 1 leaves the balance to fixed stock."""
    result = linprog(np.zeros(len(points)), A_eq=points.T, b_eq=goal,
                     A_ub=np.ones((1, len(points))), b_ub=[1.], method='highs-ipm',
                     options={'primal_feasibility_tolerance': 1.e-9,
                              'dual_feasibility_tolerance': 1.e-9})
    if result.status not in (0, 2):
        raise AssertionError(result.message)
    return result.success


def manual(path):
    """Build stock levels first. No changes before the first innovation."""
    p, q, s, f, free, locked, toll, own = path.T
    series = [free, locked, np.r_[0., free[:-1]], np.r_[0., locked[:-1]]]
    for age in range(1, 69):
        for issue in [toll, own]:
            series.append(np.convolve(issue, np.ones(age)/age)[:68])
    change = np.diff(np.stack([p, q, s, *series])[:, 52:], axis=1)
    z = np.vstack([change, (f-p)[53:]])
    gram = np.cov(z)
    scaled = gram/gram[0,0]
    scores = np.stack([scaled[1,2:-1], scaled[1,2:-1]+.5*scaled[0,2:-1]], axis=-1)
    return scores[0], scores[1:], scaled[0,1], scaled[0,-1]


class SamplingCheck(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        ref = fs.read(fs.ff.OUT)
        cls.witness, cls.data = fs.responses(ref)
        cls.k = fs.kernel(cls.data)
        cls.exact = ref['cases'][cls.witness['key']]['windows']['extended']['all']['routes']['exact']

    def test_shares_and_timing(self):
        self.assertEqual(self.k.shape, (272, 68, 8))
        # Each row represents one shock on one date. Independent unit-variance
        # signs imply addition of centered products, not addition of ratios.
        dp, dq = np.diff(self.k[:,52:,:2], axis=1).transpose(2,0,1)
        p = dp - dp.mean(axis=1, keepdims=True)
        q = dq - dq.mean(axis=1, keepdims=True)
        v = np.square(p).sum()
        self.assertAlmostEqual(v/14., 1., places=10)
        target = fs.read(fs.qa.OUT)['sessions']['extended']['common_last'][-1]
        self.assertAlmostEqual(np.square(q).sum()/v, target[fs.qa.Q], places=10)
        self.assertAlmostEqual((p*q).sum()/v, target[fs.qa.PQ], places=10)
        impact = np.square(self.data[0,:,0])
        by_news = np.square(p).reshape(68,4,15).sum((0,2))
        for name, values in [('news', impact), ('centered', by_news)]:
            shares = self.exact[name]
            expected = [shares[str(fs.ff.TYPES.index(k))] for k in self.witness['news']]
            np.testing.assert_allclose(values/values.sum(), expected, atol=1.e-10, rtol=0.)

    def test_convolution_and_feasible_weights(self):
        targets = fs.read(fs.fb.OUT)['target']
        for seed in fs.PLAN['seeds']:
            gen = np.random.default_rng(seed)
            signs = 2.*gen.integers(0, 2, size=(12,68,4), dtype=np.int8)-1.
            aggregate = np.einsum('ri,itk->rtk', signs.reshape(12,-1), self.k)
            values = fs.projected(aggregate)
            for i, u in enumerate(signs):
                direct = np.column_stack([sum(np.convolve(u[:,j], response)[:68]
                                            for j, response in enumerate(outputs))
                                          for outputs in self.data.transpose(2,1,0)])
                np.testing.assert_allclose(direct, aggregate[i], atol=1.e-11, rtol=0.)
                for computed, reference in zip(values, manual(direct), strict=True):
                    np.testing.assert_allclose(computed[i], reference, atol=1.e-10, rtol=0.)
            for ages in (0, 6, 68):
                points = values[1][:,:4+2*ages,:]
                for goal in targets.values():
                    answer = fs.hull(points, goal, fs.PLAN['epsilon'])
                    expected = [in_book(one, goal) for one in points]
                    np.testing.assert_array_equal(answer, expected)

    def test_edges_and_omissions(self):
        # A collinear duplicate, an edge, a vertex and a point only reachable
        # because the reporting rule can mix in an inert balance.
        cases = np.array([[[1.,0.], [1.,0.]], [[1.,0.], [0.,1.]],
                          [[.5,.5], [1.,0.]], [[2.,0.], [0.,2.]]])
        np.testing.assert_array_equal(fs.hull(cases, [.5,.5], fs.PLAN['epsilon']),
                                      [False, True, True, True])
        omitted = [(tag, set(range(15))-set(keep)) for tag, keep in fs.masks(15)]
        self.assertEqual(omitted, [('full', set())] + [('change', {i}) for i in range(15)]
                         + [('level', {i, i+1}) for i in range(14)])


if __name__=='__main__':
    unittest.main()
