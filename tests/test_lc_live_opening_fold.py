"""#399. Portable continuation checks and optional independent local readback."""
import argparse
import copy
from pathlib import Path
import unittest

import numpy as np

from scripts.lc_evidence import live_opening_fold as arc
from scripts.lc_evidence.record import check_hashes, digest, read, require


class TestOpeningFold(unittest.TestCase):
    def test_bordered_matrix_keeps_all_equations(self):
        # dF/dv loses rank exactly, but dF/da closes the system.
        jac = np.eye(5, 6)
        jac[4, [4, 5]] = [0., 2.]
        rhs = np.arange(1., 6.)
        normal = np.array([1., 0.])
        step = arc.border(jac, rhs, normal, .4)
        np.testing.assert_allclose(jac@step, rhs, rtol=0., atol=1.e-14)
        np.testing.assert_allclose(step[-2:], [-.4, 2.5], atol=1.e-14)
        with self.assertRaises(np.linalg.LinAlgError):
            arc.border(jac, rhs, np.array([0., 1.]), 0.)

    def test_secant_and_repin(self):
        a = np.array([0., .9]), [np.array([[1., 2., 3., 4., 0.]])]
        b = np.array([.3, .5]), [np.array([[2., 3., 4., 5., .3]])]
        direction, target, seed = arc.predictor(a, b, .1)
        np.testing.assert_allclose(direction, [.6, -.8], rtol=0., atol=1.e-14)
        np.testing.assert_allclose(arc.point(.42, seed), target, rtol=0., atol=1.e-14)
        normal, target, seed = arc.bracket(a, b, .7)
        np.testing.assert_array_equal(normal, [0., 1.])
        np.testing.assert_allclose(arc.point(.7, seed), [.15, .7], rtol=0., atol=1.e-14)
        self.assertEqual(target[1], .7)
        with self.assertRaises(ValueError):
            arc.bracket(a, b, .4)
        with self.assertRaises(ValueError):
            arc.predictor(a, a, .1)

    def test_certificate(self):
        record = read(arc.OUT)
        check_hashes(record, arc.FILES)
        self.assertFalse(record['estimated'])
        self.assertEqual(record['design'], arc.P)
        self.assertEqual([r['term'] for r in record['reports']], arc.P['terms'])
        for result in record['reports']:
            arc.check(result)
            self.assertTrue(any(not row['passed'] for row in result['source']))
            self.assertEqual([row['path'] for row in result['source']],
                             [f'r{i:03}' for i in range(len(result['source']))])
            stages = [r for r in result['attempts'] if r['passed'] and r['tag']=='arc']
            coverage = [r['cover'] for r in [*result['seeds'], *stages]]
            self.assertEqual(result['max_attained'], max(coverage))
            for row in [*result['seeds'], *result['attempts']]:
                if not row['passed']:
                    continue
                self.assertEqual(row['branches'], 16*(1+8+64))
                self.assertGreater(row['floor'], 0.)
                self.assertLessEqual(max(row['raw'], row['verification']), 1.e-8)
                self.assertTrue(np.isfinite(row['fd']))
                self.assertGreaterEqual(row['augmented']+1.e-12, row['min_sv'])
            # Regression checks for the observed record, not economic acceptance rules.
            lost = [r['path'] for r in result['attempts'] if not r['passed']]
            self.assertEqual(lost, ['p001'] if result['term']=='worker' else ['p001', 'p003'])
            self.assertFalse(result['april_attempt'])
            self.assertIsNotNone(result['exact'])
            self.assertTrue(result['exact']['distinct'])
            if result['exact']:
                left, right = result['seeds'][1], result['attempts'][-1]
                self.assertGreater(left['cover_tangent'], 0.)
                self.assertLess(right['cover_tangent'], 0.)
                self.assertEqual(result['exact']['initial_gap'], 0.)
                for state in (left, right):
                    self.assertEqual([state['inactive'], state['zeros'], state['tight']], [585, 0, 0])
                self.assertGreater(stages[-2]['cover'], left['cover'])
                self.assertLessEqual(stages[-1]['cover'], left['cover'])
                self.assertAlmostEqual(abs(np.log(left['initial'][0]/right['initial'][0])),
                                       result['exact']['log_spot_gap'], places=12)
                bad = copy.deepcopy(result)
                bad['attempts'][-1]['cover'] += 1.e-7
                with self.assertRaises(ValueError):
                    arc.check(bad)
            bad = copy.deepcopy(result)
            bad['seeds'][0]['branches'] = 584
            with self.assertRaises(ValueError):
                arc.check(bad)


def directional(t, x, v):
    """All node equations, recomputed with real perturbations and no affine correction."""
    descendants = arc.eliminate(t, x, v)
    jac, _, _ = arc.root(t, x, v, descendants)
    tangent = np.linalg.svd(jac)[2][-1]
    tangent *= np.sign(tangent[4])
    require(abs(tangent[4]) > 1.e-12, 'Price parameter orientation')
    def perturb(delta):
        s = t.center.copy()
        s[18] = (t.opening+delta*tangent[-1])*t.m.c0.q-t.protected
        y, u = [s[None]], [v[0]+delta*tangent[:-1]]
        values = []
        for level in (1, 2, 3):
            z = t.allocation(y[-1], u[-1])
            # Independently form both collateral signs, then select the stored sign.
            y.append(t.m.successors(y[-1], z)[:, 1::2].reshape(-1, t.ns))
            u.append(v[level]+np.einsum('nas,ns->na', descendants[level][1], y[-1]-x[level]))
            child = t.allocation(y[-1], u[-1])
            values.append(t.equations(y[-2], z, child, True))
        values.append(t.residual(y[-1], u[-1], scaled=True))
        return np.concatenate(values)
    plus, minus = perturb(1.e-6), perturb(-1.e-6)
    require(len(plus) == len(minus) == 585, 'Tangent check on every node')
    return float(abs(plus-minus).max()/2.e-6), tangent[-1]


def local(study, dest):
    public = read(arc.OUT)
    require(arc.bundle(dest) == public, 'Frozen summary')
    for r in public['reports']:
        term = r['term']
        t, _ = arc.src.build(study, 'A', 'near', term, 3)
        base = study/'实据校核_20261225/期初B/near'/term/'d3'
        current = dest/term
        require([d.parent.name for d in sorted(base.glob('r*/audit.json'))] ==
                [a['path'] for a in r['source']], 'Original attempts')
        require([d.parent.name for d in sorted(current.glob('p*/audit.json'))] ==
                [a['path'] for a in r['attempts']], 'New attempts')
        for a in r['source']:
            entry = base/a['path']/'audit.json'
            info = read(entry)
            require(a['archive']==digest(entry) and (info['opening'], info['passed']) ==
                    (a['cover'], a['passed']), 'Original failures and roots')
        first = None
        worst = count = 0
        turning, arc_gap = [], 0.
        previous, step = [], arc.S['start']
        for a in [*r['seeds'], *r['attempts']]:
            new = a['path'].startswith('p')
            directory = (current if new else base)/a['path']
            info = read(directory/'audit.json')
            if new:
                require(read(directory/'result.json') == a and digest(directory/'audit.json') == a['archive']
                        and info['fold_sha256_lf'] == r['sha256_lf'], 'New run provenance')
                trace = info['trace']
                require(len(trace)==a['trials'] and info['tag']==a['tag'], 'Full trial history')
                accepted = [e['merit'] for e in trace if e['accepted']]
                require(all(y<x for x, y in zip(accepted, accepted[1:])), 'Merit descent')
            if a.get('artifact'):
                require(digest(directory/'solution.npz') == a['artifact'], 'Control archive')
            if new and a['tag']=='arc':
                old, last = previous[-2][0], previous[-1][0]
                secant = (last-old)/np.linalg.norm(last-old)
                np.testing.assert_allclose(secant, info['normal'], atol=1.e-14, rtol=0.)
                np.testing.assert_allclose(last+secant*step, info['target'], atol=1.e-14, rtol=0.)
                if not a['passed']:
                    step *= .5
                elif a['iterations']<=4:
                    step = min(step*1.5, arc.S['max'])
            if not a['passed']:
                continue
            count += 1
            t.opening = a['cover']
            test = arc.audit.verify(t, directory)
            require(test['verified'] and test['branches']==1168 and
                    sum(row['n'] for row in test['levels'])==585, 'Economic and branch checks')
            require(a['verification']==max(test['maxima'].values()) and
                    a['floor']==min(test['minima'].values()), 'Reported bounds')
            with np.load(directory/'solution.npz', allow_pickle=False) as data:
                x, v = [[data[f'{key}{j}'] for j in range(4)] for key in ('x', 'v')]
            start = t.center.copy()
            start[18] = t.opening*t.m.c0.q-t.m.e*start[19]/t.m.p.inventory_survival
            np.testing.assert_allclose(x[0][0], start, rtol=0., atol=1.e-12)
            z = t.allocation(x[0], v[0])
            names = ['spot', 'forward', 'q', 'physical', 'inv', 'j', 'c']
            np.testing.assert_allclose([z[k][0] for k in names], a['initial'], rtol=0., atol=1.e-13)
            require(float(v[0][0,4])==a['logp'], 'Log price')
            if new:
                distance = np.array([a['logp'], t.opening])-info['target']
                require(abs(distance@info['normal'])<=arc.S['arc_tolerance'], 'Corrected point')
            if not new or a['tag']=='arc':
                point = np.array([v[0][0,4], t.opening])
                vec = np.concatenate([*[u.ravel()/np.sqrt(len(u)) for u in v], [t.opening]])
                if new:
                    arc_gap = max(arc_gap, abs(distance@secant))
                    u = previous[-1][1]-previous[-2][1]
                    w = vec-previous[-1][1]
                    turning.append(float((u@w)/(np.linalg.norm(u)*np.linalg.norm(w))))
                previous.append((point, vec))
            if a['path']=='r007':
                first = x[0].copy()
                require(test['levels'][1]['binding']==[8, 4, 0], 'Active positions before return')
            if a['tag']=='repeat':
                np.testing.assert_array_equal(first, x[0])
                require(test['levels'][1]['binding']==[8, 2, 0], 'Active positions after return')
            error, slope = directional(t, x, v)
            require(np.isfinite(error) and abs(slope-a['cover_tangent'])<1.e-9, 'Recorded tangent')
            worst = max(error, worst)
        print(term, 'verified', count, 'branches', count*1168,
              'centered directional max', worst, 'arc gap', arc_gap, 'control path cosines', turning,
              flush=True)


if __name__ == '__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('--study', type=Path, required=True)
    cli.add_argument('--dest', type=Path, required=True)
    args = cli.parse_args()
    local(args.study, args.dest)
